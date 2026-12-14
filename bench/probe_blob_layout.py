"""blob 里到底装了什么：是不是「代码段 + 原样权重」。

如果能证明权重在 blob 里是连续、可定位、未经二次变换的，
那"每层都重新翻译一遍"就是纯浪费——同一拓扑只需编一张，其余直接换权重即可。
"""
import os
import struct
import sys

import numpy as np
import onnx

from npuforge import gguf_weights as gw, vcl
from npuforge.formats import gguf_fmt
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

TPL_DIR = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"
GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"


def build(name, g):
    m = onnx.load(os.path.join(TPL_DIR, name + ".onnx"), load_external_data=False)
    for i in m.graph.initializer:
        nb = int(np.prod(i.dims)) * onnx.helper.tensor_dtype_to_np_dtype(i.data_type).itemsize
        if nb >= 64 * 1024:
            i.raw_data = b""
    layer = int(name.split("_L")[1].split("_")[0])
    family = "prefix" if "prefix" in name else "suffix" if "suffix" in name else "full"
    slots = {"prefix": gw.LINEAR_PREFIX, "full": gw.FULL}.get(family) or gw.suffix_slots(m)
    by = {i.name: i for i in m.graph.initializer}
    injected = {}
    for nm, key in slots.items():
        init = by.get(nm)
        if init is None:
            continue
        arr = gw._hf_layout(g, key, layer)
        if key in gw.MINUS_ONE:
            arr = arr - 1.0
        dt = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
        arr = gw._fit(arr, init.dims, dt)
        injected[nm] = arr
        m.graph.initializer.remove(init)
        m.graph.initializer.append(onnx.numpy_helper.from_array(arr, nm))
    gr = OnnxFrontend().load_proto(m, name)
    xml, wbin = export_ir(gr, weight_dtype="float32")
    return gr, xml, wbin, injected


def elf_sections(blob):
    """极简 ELF64 解析：只看节表，够判断布局。"""
    if blob[:4] != b"\x7fELF":
        return None
    is64 = blob[4] == 2
    if not is64:
        return "ELF32"
    e_shoff = struct.unpack_from("<Q", blob, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", blob, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", blob, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", blob, 0x3E)[0]
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        name_i, typ, flags, addr, offset, size = struct.unpack_from("<IIQQQQ", blob, off)
        secs.append([name_i, typ, flag_str(flags), addr, offset, size])
    # 节名表
    if e_shstrndx < len(secs):
        so = secs[e_shstrndx][4]
        for s in secs:
            end = blob.find(b"\x00", so + s[0])
            s.append(blob[so + s[0]:end].decode(errors="replace"))
    return secs


def flag_str(f):
    s = "W" if f & 1 else ""
    s += "A" if f & 2 else ""
    s += "X" if f & 4 else ""
    return s or "-"


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "dec_prefix_L0"
    g = gguf_fmt.GGUFFile(GGUF)
    gr, xml, wbin, injected = build(name, g)
    g.close()
    ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.inputs)]
    outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.outputs)]
    blob = vcl.Compiler().compile(xml, wbin, ins, outs)

    print(f"{name}: blob {len(blob)/2**20:.1f} MB，权重(wbin) {len(wbin)/2**20:.1f} MB，"
          f"注入张量 {len(injected)} 个 合计 {sum(a.nbytes for a in injected.values())/2**20:.1f} MB")
    print()

    secs = elf_sections(blob)
    if isinstance(secs, list):
        print("ELF 节表：")
        for s in sorted(secs, key=lambda x: -x[5])[:12]:
            nm = s[6] if len(s) > 6 else f"#{s[0]}"
            print(f"  {nm:<24} off={s[4]:<12} size={s[5]/2**20:>8.3f} MB  {s[2]}")
    else:
        print("不是 ELF 或解析失败：", secs)

    print()
    print("权重逐张在 blob 里原样查找：")
    hit_contig = 0
    total = 0
    for nm, arr in injected.items():
        a = np.ascontiguousarray(arr, dtype=np.float32).ravel()
        if a.size < 256:
            continue
        total += 1
        probe = a[:1024].tobytes()
        pos = blob.find(probe)
        if pos < 0 and arr.dtype != np.float32:
            probe = np.ascontiguousarray(arr).astype(np.float16).ravel()[:1024].tobytes()
            pos = blob.find(probe)
        # 再试转置版本
        tag = "原样"
        if pos < 0 and arr.ndim == 2:
            t = np.ascontiguousarray(arr.T).astype(np.float32).ravel()
            pos = blob.find(t[:1024].tobytes())
            tag = "转置"
        if pos >= 0:
            hit_contig += 1
            print(f"  ✓ {nm:<28} {arr.shape} 命中 off=0x{pos:X} ({tag})")
        else:
            print(f"  ✗ {nm:<28} {arr.shape} 未命中（被重新排布或压缩）")
    print(f"\n命中 {hit_contig}/{total}")

    # 若命中，看整块是否连续：命中点往后 nbytes 应与原数组一致
    for nm, arr in list(injected.items()):
        a = np.ascontiguousarray(arr, dtype=np.float32).ravel()
        if a.size < 4096:
            continue
        pos = blob.find(a[:1024].tobytes())
        if pos >= 0:
            seg = blob[pos:pos + a.nbytes]
            same = seg == a.tobytes()
            print(f"连续校验 {nm}: {'整块连续且完全一致' if same else '仅开头一致，后面被改写'} "
                  f"({a.nbytes/2**20:.1f} MB)")
            break


if __name__ == "__main__":
    main()
"""差分定位：编两张只差 26 个元素的图，逐字节对比数据段。

变了的位置一定就是这 26 个元素的落点，不受"值在别处也出现"的干扰。
读回该位置的值即可知道是哪个元素，从而拿到精确的坐标→偏移表。
"""
import os
import struct

import numpy as np
import onnx

from npuforge import gguf_weights as gw, vcl
from npuforge.formats import gguf_fmt
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

TPL_DIR = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"
GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"


def sec_range(blob, name):
    shoff = struct.unpack_from("<Q", blob, 0x28)[0]
    es = struct.unpack_from("<H", blob, 0x3A)[0]
    n = struct.unpack_from("<H", blob, 0x3C)[0]
    si = struct.unpack_from("<H", blob, 0x3E)[0]
    S = []
    for i in range(n):
        o = shoff + i * es
        ni, ty, fl, ad, off, sz = struct.unpack_from("<IIQQQQ", blob, o)
        S.append([ni, off, sz])
    so = S[si][1]
    for s in S:
        e = blob.find(b"\x00", so + s[0])
        s.append(blob[so + s[0]:e].decode(errors="replace"))
    for s in S:
        if s[3] == name:
            return s[1], s[2]
    raise KeyError(name)


def compile_with(weights, name="dec_prefix_L0"):
    m = onnx.load(os.path.join(TPL_DIR, name + ".onnx"), load_external_data=False)
    by = {i.name: i for i in m.graph.initializer}
    for nm, arr in weights.items():
        init = by.get(nm)
        if init is None:
            continue
        dt = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
        m.graph.initializer.remove(init)
        m.graph.initializer.append(onnx.numpy_helper.from_array(arr.astype(dt), nm))
    gr = OnnxFrontend().load_proto(m, name)
    xml, wbin = export_ir(gr, weight_dtype="float32")
    ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.inputs)]
    outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.outputs)]
    return vcl.Compiler().compile(xml, wbin, ins, outs)


def main():
    target = "w_z"
    m0 = onnx.load(os.path.join(TPL_DIR, "dec_prefix_L0.onnx"), load_external_data=False)
    dims = {i.name: (list(i.dims), onnx.helper.tensor_dtype_to_np_dtype(i.data_type))
            for i in m0.graph.initializer if i.name in gw.LINEAR_PREFIX}
    g = gguf_fmt.GGUFFile(GGUF)
    real = {}
    for nm, key in gw.LINEAR_PREFIX.items():
        if nm not in dims:
            continue
        a = gw._hf_layout(g, key, 0)
        if key in gw.MINUS_ONE:
            a = a - 1.0
        real[nm] = gw._fit(a, dims[nm][0], dims[nm][1])
    g.close()

    W = real[target].copy()
    R, C = W.shape
    print(f"目标 {target} {(R, C)}")

    probes = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 7), (0, 8), (0, 15), (0, 16),
              (1, 0), (2, 0), (0, 31), (0, 32), (0, 63), (0, 64), (0, 127), (0, 128),
              (0, 255), (0, 256), (0, 511), (0, 512), (0, 1023), (0, 1024),
              (0, 2047), (0, 2048), (5, 5), (100, 100)]
    vals = [65504.0 - 32.0 * k for k in range(len(probes))]
    Wp = W.copy()
    for (r, c), v in zip(probes, vals):
        Wp[r, c] = v

    bA = compile_with(dict(real))
    wp = dict(real)
    wp[target] = Wp
    bB = compile_with(wp)
    o, s = sec_range(bA, ".data.ConstIO")
    o2, s2 = sec_range(bB, ".data.ConstIO")
    assert s == s2
    A = np.frombuffer(bA[o:o + s], np.uint16)
    B = np.frombuffer(bB[o2:o2 + s2], np.uint16)
    diff = np.flatnonzero(A != B)
    print(f"数据段 {s/2**20:.1f} MB / {A.size} 个 f16；差异位置 {diff.size} 个")

    val2coord = {np.float16(v).view(np.uint16): p for p, v in zip(probes, vals)}
    table = {}
    for p in diff:
        u = int(B[p])
        if u in val2coord:
            table.setdefault(val2coord[u], []).append(int(p))
        else:
            print(f"  未匹配的差异位置 {p}: A={A[p]:04X} B={u:04X}")
    print(f"\n{'坐标':<12}{'落在数据段的位置'}")
    for p in probes:
        print(f"{str(p):<12}{table.get(p, '无')}")

    print("\n=== 结构 ===")
    for p in probes:
        if p in table:
            pass
    def off(p, k=0):
        v = table.get(p)
        return v[k] if v else None
    base = min(x for v in table.values() for x in v)
    print(f"最小落点 {base}")
    print("c 方向 (r=0): " + "  ".join(
        f"c{c}={off((0,c)) and off((0,c))-base}" for c in
        [0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512, 1023, 1024, 2047, 2048]))
    print("r 方向 (c=0): " + "  ".join(f"r{r}={off((r,0)) and off((r,0))-base}" for r in [0, 1, 2]))


if __name__ == "__main__":
    main()
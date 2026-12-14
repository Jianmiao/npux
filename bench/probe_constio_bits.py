"""反解 .data.ConstIO 落位规则（位模式编码版）。

模板里的权重是 f16，f32 的整型编码塞不进去。改用更狠的办法：
把第 i 个元素写成「原始 16 位 = i+1」的 f16 位模式 —— 不看数值，只看比特。
这样每个元素在数据段里的位置可以被唯一、无歧义地找到，
再用真实权重去验证推出来的规则。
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


def compile_graph(template, name="dec_prefix_L0", dtype=np.float16):
    """把模板里的大权重替换成给定数组（不注入 GGUF），编成 blob。"""
    m = onnx.load(os.path.join(TPL_DIR, name + ".onnx"), load_external_data=False)
    by = {i.name: i for i in m.graph.initializer}
    for nm, arr in template.items():
        init = by.get(nm)
        if init is None:
            continue
        m.graph.initializer.remove(init)
        m.graph.initializer.append(onnx.numpy_helper.from_array(arr.astype(dtype), nm))
    gr = OnnxFrontend().load_proto(m, name)
    xml, wbin = export_ir(gr, weight_dtype="float32")
    ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.inputs)]
    outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.outputs)]
    return vcl.Compiler().compile(xml, wbin, ins, outs)


def bits_of(idx):
    """下标 → f16 位模式（跳过 NaN/Inf 区间）。"""
    pat = idx + 1
    pat = np.where(pat >= 0x7C00, pat + 0x0400, pat).astype(np.uint16)
    return pat.view(np.float16)


def map_tensor(target, shape, real=None):
    n = int(np.prod(shape))
    tmpl = {k: np.zeros(v.shape, np.float16) for k, v in real.items()}
    tmpl[target] = bits_of(np.arange(n)).reshape(shape)
    blob = compile_graph(tmpl)
    off, size = sec_range(blob, ".data.ConstIO")
    u16 = np.frombuffer(blob[off:off + size], np.uint16)

    pat = np.arange(n, dtype=np.int64) + 1
    pat = np.where(pat >= 0x7C00, pat + 0x0400, pat).astype(np.uint16)
    order = np.argsort(pat)
    sorted_pat = pat[order]

    pos = np.searchsorted(sorted_pat, u16)
    pos_c = np.clip(pos, 0, n - 1)
    hit = sorted_pat[pos_c] == u16
    idx_at = np.full(u16.size, -1, np.int64)
    idx_at[hit] = order[pos_c[hit]]

    found = idx_at >= 0
    print(f"\n=== {target} {shape} N={n} ===")
    print(f"数据段 {size/2**20:.1f} MB = {u16.size} 个 f16；命中 {found.sum()}")
    if found.sum() != n:
        print("!! 命中数不等于 N，可能被拆分或压缩")
        return None, blob

    start = int(np.flatnonzero(found).min())
    table = np.full(n, -1, np.int64)
    table[idx_at[found]] = np.flatnonzero(found)
    if (table < 0).any():
        print("!! 有下标缺失")
        return None, blob
    table -= start
    print(f"段内起始 {start} 个 f16；占用 [{table.min()},{table.max()}] 跨度 {table.max()+1}")
    print(f"前 16 个下标的位置: {table[:16].tolist()}")
    d = np.diff(table)
    u, c = np.unique(d, return_counts=True)
    o = np.argsort(-c)[:6]
    print("相邻步长 top6:", [(int(u[i]), int(c[i])) for i in o])
    if len(shape) == 2:
        R, C = shape
        t2 = table.reshape(R, C)
        print(f"  行0前8: {t2[0,:8].tolist()}")
        print(f"  列0前8: {t2[:8,0].tolist()}")
        print(f"  (1,0)={t2[1,0]}  (0,1)={t2[0,1]}  (0,C-1)={t2[0,C-1]}")
    return table, blob


def main():
    g = gguf_fmt.GGUFFile(GGUF)
    real = {}
    for nm, key in gw.LINEAR_PREFIX.items():
        real[nm] = gw._hf_layout(g, key, 0).astype(np.float16)
    g.close()

    which = sys.argv[1] if len(sys.argv) > 1 else "w_ln"
    shape = {"w_ln": (2560,), "w_b": (2560, 32), "w_a": (2560, 32),
             "w_z": (2560, 4096), "w_qkv": (2560, 8192)}[which]
    if int(np.prod(shape)) > 0x7BFF:
        print(f"{which} 元素数 {int(np.prod(shape))} 超过位模式可编码上限 31743，跳过")
        return
    map_tensor(which, shape, real)


if __name__ == "__main__":
    main()
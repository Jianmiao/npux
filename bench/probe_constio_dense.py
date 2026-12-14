"""密集哨兵：一次编译塞进上百个互不相同的极端值，把落位结构整块照出来。

f16 在 65504 附近步长正好是 32，所以 65504 - 32k 能给出约一千个互不相同的值，
足够把一个小区域铺满。同一个值会出现多份（驱动按 tile 复制常量），
所以取「最靠近该张量主区」的那一份。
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
    target = sys.argv[1] if len(sys.argv) > 1 else "w_z"
    m0 = onnx.load(os.path.join(TPL_DIR, "dec_prefix_L0.onnx"), load_external_data=False)
    dims = {i.name: (list(i.dims), onnx.helper.tensor_dtype_to_np_dtype(i.data_type))
            for i in m0.graph.initializer if i.name in gw.LINEAR_PREFIX}

    g = gguf_fmt.GGUFFile(GGUF)
    real = {}
    for nm, key in gw.LINEAR_PREFIX.items():
        if nm not in dims:
            continue
        arr = gw._hf_layout(g, key, 0)
        if key in gw.MINUS_ONE:
            arr = arr - 1.0
        real[nm] = gw._fit(arr, dims[nm][0], np.float32)
    g.close()

    W = real[target].copy()
    R, C = W.shape
    print(f"目标 {target} {(R, C)}")

    probes = []
    for c in range(0, 40):
        probes.append((0, c))
    for r in range(1, 12):
        probes.append((r, 0))
    for (r, c) in [(1, 1), (2, 2), (3, 3), (1, 17), (1, 16), (5, 33), (10, 39)]:
        if r < R and c < C:
            probes.append((r, c))
    probes = sorted(set(probes))
    vals = [65504.0 - 32.0 * k for k in range(len(probes))]
    for (r, c), v in zip(probes, vals):
        W[r, c] = v
    weights = dict(real)
    weights[target] = W
    blob = compile_with(weights)
    off, size = sec_range(blob, ".data.ConstIO")
    f16 = np.frombuffer(blob[off:off + size], np.float16)

    # 先把 (0,0) 的落点当锚，再按「同一份拷贝」的距离挑选取值
    pos00 = np.flatnonzero(f16 == np.float16(vals[0]))
    print(f"(0,0) 命中 {pos00.size} 处: {pos00.tolist()}")
    anchor = int(pos00[-1]) if pos00.size else 0
    print(f"以 {anchor} 为锚（最后一个拷贝）\n")
    print(f"{'坐标':<10}{'命中份数':<8}{'锚内偏移':<12}{'其他拷贝偏移'}")
    rows = {}
    for (r, c), v in zip(probes, vals):
        pos = np.flatnonzero(f16 == np.float16(v))
        if pos.size == 0:
            print(f"({r},{c})".ljust(10) + "未找到")
            continue
        # 取离 anchor 最近的一份
        p = int(pos[np.argmin(np.abs(pos - anchor))])
        rows[(r, c)] = p - anchor
        others = [int(x - pos[0]) for x in pos[1:]]
        print(f"({r},{c})".ljust(10) + f"{pos.size:<8}{p-anchor:<12}{[int(x) for x in pos]}")

    print("\nc 方向（r=0）：")
    print("  " + "  ".join(f"c{c}={rows.get((0,c), 'NA')}" for c in range(0, 20)))
    print("r 方向（c=0）：")
    print("  " + "  ".join(f"r{r}={rows.get((r,0), 'NA')}" for r in range(0, 12)))


if __name__ == "__main__":
    main()
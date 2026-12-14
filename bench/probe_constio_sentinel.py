"""用哨兵法反解大张量的落位步长。

大 f16 张量没法用"值=下标"整型编码（f16 只能精确表示到 2048）。
改成一个更省的办法：一次编译里，只把十几个精心挑的坐标写成互不相同的哨兵值，
其余保持真实权重。哨兵在数据段里的位置就是这些坐标的真实落点，
由这些点就能反推出步长/分块结构。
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
        s.append(blob[so + s[0]:s[1] and (so + s[0]) + 200].decode(errors="replace") if False else blob[so + s[0]:e].decode(errors="replace"))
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
    shape = W.shape
    print(f"目标 {target} {shape}")

    probes = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 7), (0, 8), (0, 15), (0, 16),
              (1, 0), (2, 0), (3, 0), (7, 0), (8, 0), (0, 63), (0, 64), (0, 1023)]
    probes = [p for p in probes if p[0] < shape[0] and p[1] < shape[1]]
    # 哨兵必须极端，否则会和真实权重里的值撞车（1000.0 这种值真的有）
    cand = [65504.0, 61440.0, 57344.0, 53248.0, 49152.0, 45056.0, 40960.0, 36864.0,
            32768.0, 28672.0, 24576.0, 20480.0, 16384.0, 12288.0, 8192.0, 4096.0]
    sentinels = cand[:len(probes)]
    for (r, c), v in zip(probes, sentinels):
        W[r, c] = v

    weights = {k: v for k, v in real.items()}
    weights[target] = W
    blob = compile_with(weights)
    off, size = sec_range(blob, ".data.ConstIO")
    f16 = np.frombuffer(blob[off:off + size], np.float16)

    print(f"数据段 {size/2**20:.1f} MB / {f16.size} 个 f16")
    print(f"{'坐标':<12}{'哨兵值':<10}{'数据段位置':<14}{'相对首个':<10}")
    hits = {}
    for (r, c), v in zip(probes, sentinels):
        pos = np.flatnonzero(f16 == np.float16(v))
        if pos.size == 0:
            print(f"({r},{c})".ljust(12) + f"{v:<10.0f}未找到")
            continue
        show = pos[:6].tolist()
        print(f"({r},{c})".ljust(12) + f"{v:<10.0f}命中 {pos.size} 处: {show}")
        hits[(r, c)] = int(pos[0])

    def rel(a, b):
        return hits.get(b, 0) - hits.get(a, 0) if a in hits and b in hits else None

    print()
    print(f"c 方向步长: c0→c1={rel((0,0),(0,1))}  c0→c2={rel((0,0),(0,2))}  "
          f"c0→c8={rel((0,0),(0,8))}  c0→c16={rel((0,0),(0,16))}  c0→c64={rel((0,0),(0,64))}")
    print(f"r 方向步长: r0→r1={rel((0,0),(1,0))}  r0→r2={rel((0,0),(2,0))}  "
          f"r0→r8={rel((0,0),(8,0))}")


if __name__ == "__main__":
    main()
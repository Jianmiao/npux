"""padding 无关性复核：同一段 8 token，用 seq8 图（无 pad）与 seq16 图（8 真实 + 8 pad）比，
pad 位置在 key 维被 -inf 屏蔽后，真实 token 的输出应完全一致。
"""
import argparse
import os

import numpy as np
import onnx
import openvino as ov
from onnx import numpy_helper

OUT = r"bench\artifacts\qwen35_4b"
NEG = -65504.0
FULL = [3, 7, 11, 15, 19, 23, 27, 31]


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def mask_input_name(li, seq):
    m = onnx.load(os.path.join(OUT, f"chain_L{li}_seq{seq}_mask.onnx"))
    for i in m.graph.input:
        if list(d.dim_value for d in i.type.tensor_type.shape.dim) == [1, 1, seq, seq]:
            return i.name
    raise KeyError("mask input not found")


def causal(seq_rows, seq_cols, real=None, neg=NEG):
    """query 行 0..seq_rows-1，key 列 0..seq_cols-1；real 指定真实 token 数（其余当 pad 屏蔽）。"""
    real = seq_rows if real is None else real
    m = np.full((1, 1, seq_rows, seq_cols), neg, np.float16)
    for i in range(real):
        m[0, 0, i, : i + 1] = 0.0
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,7,11,15,19,23,27,31")
    ap.add_argument("--real", type=int, default=8)
    ap.add_argument("--dev", default="CPU")
    a = ap.parse_args()
    core = ov.Core()

    for li in [int(x) for x in a.layers.split(",")]:
        n8 = mask_input_name(li, 8)
        n16 = mask_input_name(li, 16)
        m8 = core.compile_model(core.read_model(os.path.join(OUT, f"chain_L{li}_seq8_mask.onnx")), a.dev)
        m16 = core.compile_model(core.read_model(os.path.join(OUT, f"chain_L{li}_seq16_mask.onnx")), a.dev)

        rng = np.random.default_rng(li * 7 + 1)
        h8 = (rng.standard_normal((1, a.real, 2560)) * 0.5).astype(np.float16)
        pad = np.zeros((1, 16 - a.real, 2560), np.float16)
        h16 = np.concatenate([h8, pad], axis=1)

        out8 = np.asarray(m8({0: h8, n8: causal(8, 8, a.real)})[m8.outputs[0]]).astype(np.float32)
        out16 = np.asarray(m16({0: h16, n16: causal(16, 16, a.real)})[m16.outputs[0]]).astype(np.float32)

        per = [cos(out8[:, t], out16[:, t]) for t in range(a.real)]
        # 对照：不屏蔽 pad（旧行为）
        bad = np.zeros((1, 1, 16, 16), np.float16)
        for i in range(16):
            bad[0, 0, i, : i + 1] = 0.0
        out16_bad = np.asarray(m16({0: h16, n16: bad})[m16.outputs[0]]).astype(np.float32)
        per_bad = [cos(out8[:, t], out16_bad[:, t]) for t in range(a.real)]

        print(f"L{li:02d} 屏蔽pad: min={min(per):.6f} 全8位={[round(x,5) for x in per]}", flush=True)
        print(f"      不屏蔽: min={min(per_bad):.6f} 全8位={[round(x,5) for x in per_bad]}", flush=True)


if __name__ == "__main__":
    main()
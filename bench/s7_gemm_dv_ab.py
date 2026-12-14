"""S7-19 A/B：gemm_d（16x16 标量） vs gemm_dv（64x64 向量化）。

整图绝对耗时在这台机器上会漂 2-3 倍，只能同轮交错比。每个形状交替跑多次取最小。
"""
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.ir import GraphBuilder

rng = np.random.RandomState(0)

SHAPES = [
    ((1, 12, 128, 64), (1, 12, 64, 128), "bert QK^T"),
    ((1, 12, 128, 128), (1, 12, 128, 64), "bert AV"),
    ((1, 12, 1500, 64), (1, 12, 64, 1500), "whisper QK^T"),
    ((1, 12, 1500, 1500), (1, 12, 1500, 64), "whisper AV"),
    ((1, 12, 128, 64), (1, 12, 64, 768), "qwen proj"),
]


def build(sa, sb):
    a = rng.randn(*sa).astype(np.float32)
    b = rng.randn(*sb).astype(np.float32)
    so = tuple(np.matmul(a, b).shape)
    gb = GraphBuilder("c")
    gb.add_input("a", sa, dtype="float32")
    gb.add_input("b", sb, dtype="float32")
    gb.add_op("MatMul", ["a", "b"], ["y"])
    gb.add_output("y", so, dtype="float32")
    gb.set_shape("y", so, "float32")
    return gb.build(), {"a": a, "b": b}


for sa, sb, tag in SHAPES:
    g, feeds = build(sa, sb)
    res = {}
    for flag in (False, True):
        DevExec.GEMM_DV = flag
        ex = DevExec(g)
        ex.run(feeds)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            ex.run(feeds)
            ts.append((time.perf_counter() - t0) * 1e6)
        res[flag] = min(ts)
    r = res[False] / res[True]
    print(f"{tag:14s} {sa} x {sb}: 标量 {res[False]:9.1f}us  向量 {res[True]:9.1f}us  加速 {r:.2f}x")

DevExec.GEMM_DV = True

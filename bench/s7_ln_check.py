"""S7-16c：LayerNormalization 单测（对齐 numpy）。"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.ir import GraphBuilder

rng = np.random.RandomState(0)
for rows, D in ((128, 768), (17, 1024), (1, 384)):
    x = rng.randn(rows, D).astype(np.float32) * 2 + 0.5
    g = rng.randn(D).astype(np.float32)
    b = rng.randn(D).astype(np.float32)
    gb = GraphBuilder("ln")
    gb.add_input("x", (rows, D), dtype="float32")
    gb.add_weight("g", g)
    gb.add_weight("b", b)
    gb.add_op("LayerNormalization", ["x", "g", "b"], ["y"], epsilon=1e-5)
    gb.add_output("y", (rows, D), dtype="float32")
    gb.set_shape("y", (rows, D), "float32")
    y = DevExec(gb.build()).run({"x": x})["y"]

    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    ref = (x - mu) / np.sqrt(var + 1e-5) * g + b
    cos = float(np.dot(y.ravel(), ref.ravel()) /
                (np.linalg.norm(y) * np.linalg.norm(ref) + 1e-12))
    print(f"rows={rows:4d} D={D:4d}  cos={cos:.8f}  max_abs={float(np.abs(y - ref).max()):.2e}")

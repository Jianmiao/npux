"""S7-18f：Transpose 的 perm 覆盖。

之前只测过 [0,2,1,3] 和 [0,2,1]，bert 里第一个出错的是 perm=[2,0,1,3]，
说明覆盖不全。这里把常见的 3/4/5 维 perm 全过一遍。
"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.ir import GraphBuilder

rng = np.random.RandomState(0)

CASES = [
    ((1, 12, 128, 64), [2, 0, 1, 3]),   # bert: seq 提前
    ((1, 12, 128, 64), [0, 2, 1, 3]),   # 常见的头重排
    ((1, 128, 12, 64), [0, 2, 1, 3]),
    ((2, 3, 4, 5), [1, 0, 3, 2]),
    ((2, 3, 4, 5), [3, 2, 1, 0]),
    ((1, 1, 12, 128, 64), [3, 1, 2, 0, 4]),   # 5 维
    ((2, 3, 4), [2, 0, 1]),
]

bad = []
for shape, perm in CASES:
    x = rng.randn(*shape).astype(np.float32)
    ref = np.transpose(x, perm)
    gb = GraphBuilder("c")
    gb.add_input("x", shape, dtype="float32")
    gb.add_op("Transpose", ["x"], ["y"], perm=perm)
    gb.add_output("y", ref.shape, dtype="float32")
    gb.set_shape("y", tuple(ref.shape), "float32")
    y = DevExec(gb.build()).run({"x": x})["y"]
    cos = float((y.ravel() @ ref.ravel()) / (np.linalg.norm(y) * np.linalg.norm(ref) + 1e-12))
    tag = f"{shape} perm {perm}"
    print(f"{tag:42s} cos={cos:.9f} max_abs={float(np.abs(y - ref).max()):.2e}")
    if cos < 0.99999:
        bad.append(tag)

print("FAILED:", bad if bad else "none")

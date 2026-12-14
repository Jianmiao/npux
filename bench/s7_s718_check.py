"""S7-18：Transpose / Gather / Erf / Div 四个新内核逐个对拍 numpy。

不跑整图先跑单算子，是因为整图错了没法定位；这四个都是纯搬数/逐元素，
对拍不上就是坐标算错（rank/index/广播），一眼能看出是哪一支。
"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.ir import GraphBuilder

rng = np.random.RandomState(0)


def one(op, ins, out, out_shape, attrs=None, weights=None):
    gb = GraphBuilder("c")
    for n, a in ins.items():
        gb.add_input(n, a.shape, dtype="float32")
    for n, a in (weights or {}).items():
        gb.add_weight(n, a)
    gb.add_op(op, list(ins) + list(weights or {}), ["y"], **(attrs or {}))
    gb.add_output("y", out_shape, dtype="float32")
    gb.set_shape("y", out_shape, "float32")
    feeds = {n: a.astype(np.float32) for n, a in ins.items()}
    y = DevExec(gb.build()).run(feeds)["y"]
    return y, np.asarray(out, np.float32)


def chk(tag, y, ref):
    cos = float(np.dot(y.ravel().astype(np.float64), ref.ravel().astype(np.float64)) /
                (np.linalg.norm(y) * np.linalg.norm(ref) + 1e-12))
    print(f"{tag:26s} cos={cos:.9f} max_abs={float(np.abs(y - ref).max()):.2e}")
    return cos > 0.99999


ok = True

# 1) Transpose：(1,128,12,64) -> (1,12,128,64)
x = rng.randn(1, 128, 12, 64)
y, ref = one("Transpose", {"x": x}, x.transpose(0, 2, 1, 3), (1, 12, 128, 64),
             {"perm": [0, 2, 1, 3]})
ok &= chk("Transpose 0,2,1,3", y, ref)

# 2) Transpose 三维尾置：(12,128,64) -> (12,64,128)
x = rng.randn(12, 128, 64)
y, ref = one("Transpose", {"x": x}, x.transpose(0, 2, 1), (12, 64, 128),
             {"perm": [0, 2, 1]})
ok &= chk("Transpose 0,2,1", y, ref)

# 3) Gather axis=0：embedding 型
x = rng.randn(16, 8)
idx = np.array([3, 0, 15, 7], np.float32)
y, ref = one("Gather", {"x": x}, x[idx.astype(int)], (4, 8),
             {"axis": 0}, {"i": idx})
ok &= chk("Gather axis0", y, ref)

# 4) Gather axis=1
x = rng.randn(4, 20)
idx = np.array([1, 18, 5], np.float32)
y, ref = one("Gather", {"x": x}, x[:, idx.astype(int)], (4, 3),
             {"axis": 1}, {"i": idx})
ok &= chk("Gather axis1", y, ref)

# 5) Erf（GELU 用）
import math

x = rng.randn(1, 64) * 2
ref = np.vectorize(math.erf)(x)
y, _ = one("Erf", {"x": x}, ref, x.shape)
ok &= chk("Erf", y, ref)

# 6) Div 同形
a, b = rng.randn(48, 64), rng.rand(48, 64) + 0.5
y, ref = one("Div", {"a": a, "b": b}, a / b, a.shape)
ok &= chk("Div same-shape", y, ref)

# 7) Div 按行广播：x(48,64) / w(64,)
w = rng.rand(64) + 0.5
y, ref = one("Div", {"x": a}, a / w, a.shape, None, {"b": w})
ok &= chk("Div row-broadcast", y, ref)

# 8) Div 标量分子：const / x
y, ref = one("Div", {"s": np.array([1.0], np.float32), "x": a}, 1.0 / a, a.shape)
ok &= chk("Div scalar-num", y, ref)

print("ALL OK" if ok else "FAILED")


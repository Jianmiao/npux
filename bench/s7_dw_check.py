"""S7-16：mobilenetv2 的 cos 只有 0.20，先隔离深度可分离与 1x1 两条路径。"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.ir import GraphBuilder

rng = np.random.RandomState(0)

# (name, Cin, Cout, H, k, stride, pad, group)
CASES = [
    ("dw3x3", 32, 32, 14, 3, 1, 1, 32),
    ("dw3x3_s2", 96, 96, 56, 3, 2, 1, 96),
    ("pw1x1", 32, 32, 14, 1, 1, 0, 1),
    ("pw1x1_wide", 320, 1280, 7, 1, 1, 0, 1),
    ("conv3x3_c32", 32, 32, 14, 3, 1, 1, 1),
]


def run(name, Cin, Cout, H, k, stride, pad, group, fp16=True):
    DevExec.FP16_CONV = fp16
    x = rng.randn(1, Cin, H, H).astype(np.float32)
    Cin2 = Cin // group
    w = (rng.randn(Cout, Cin2, k, k) * 0.2).astype(np.float32)
    b = rng.randn(Cout).astype(np.float32)
    OH = (H + 2 * pad - k) // stride + 1
    gb = GraphBuilder("c")
    gb.add_input("x", x.shape, dtype="float32")
    gb.add_weight("w", w)
    gb.add_weight("b", b)
    kw = {"pads": [pad] * 4, "strides": [stride, stride]}
    if group > 1:
        kw["group"] = group
    gb.add_op("Conv", ["x", "w", "b"], ["y"], **kw)
    gb.add_output("y", (1, Cout, OH, OH), dtype="float32")
    gb.set_shape("y", (1, Cout, OH, OH), "float32")
    y = DevExec(gb.build()).run({"x": x})["y"]

    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ref = np.zeros_like(y)
    for g in range(group):
        co = Cout // group
        for i in range(OH):
            for j in range(OH):
                patch = xp[:, g * Cin2:(g + 1) * Cin2,
                           i * stride:i * stride + k, j * stride:j * stride + k]
                ref[:, g * co:(g + 1) * co, i, j] = np.tensordot(
                    patch, w[g * co:(g + 1) * co], axes=([1, 2, 3], [1, 2, 3]))
    ref += b.reshape(1, -1, 1, 1)
    cos = float(np.dot(y.ravel(), ref.ravel()) /
                (np.linalg.norm(y) * np.linalg.norm(ref) + 1e-12))
    print(f"{name:12s} Cin={Cin:4d} Cout={Cout:4d} H={H:3d} k={k} s={stride} g={group:3d} "
          f"| fp16 cos={cos:.8f} max_abs={float(np.abs(y - ref).max()):.2e}")


for c in CASES:
    run(*c)

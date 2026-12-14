"""最小图：x -(Conv 3x3)-> c ; c + x -> A ; relu -> Y。验证 residual 融合是否算错。"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.ir import GraphBuilder

rng = np.random.RandomState(0)
x = rng.randn(1, 64, 14, 14).astype(np.float32)
w = (rng.randn(64, 64, 3, 3) * 0.05).astype(np.float32)
b = rng.randn(64).astype(np.float32)

gb = GraphBuilder("tiny")
gb.add_input("x", (1, 64, 14, 14), dtype="float32")
gb.add_weight("w", w)
gb.add_weight("b", b)
gb.add_op("Conv", ["x", "w", "b"], ["c"], pads=[1, 1, 1, 1], strides=[1, 1])
gb.add_op("Add", ["c", "x"], ["a"])
gb.add_op("Relu", ["a"], ["y"])
gb.add_output("y", (1, 64, 14, 14), dtype="float32")
gb.set_shape("c", (1, 64, 14, 14), "float32")
gb.set_shape("a", (1, 64, 14, 14), "float32")
g = gb.build()

ex = DevExec(g)
print("fuse:", ex._fuse, "skip:", ex._skip)
y = ex.run({"x": x})["y"]


def ref_conv(x, w, b):
    C = x.shape[1]
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    out = np.zeros((1, C, 14, 14), np.float32)
    for i in range(14):
        for j in range(14):
            out[0, :, i, j] = np.tensordot(xp[0, :, i:i + 3, j:j + 3], w,
                                           axes=([0, 1, 2], [1, 2, 3]))
    return out + b.reshape(1, -1, 1, 1)


c_ref = ref_conv(x, w, b)
ref = np.maximum(c_ref + x, 0)
DevExec.FUSE_RES, DevExec.FUSE_RELU = False, False
ex0 = DevExec(g)
y0 = ex0.run({"x": x})["y"]
print("plain conv out[0,0,:2,:3]:\n", y0[0, 0, :2, :3])
print("ref conv[0,0,:2,:3]:\n", c_ref[0, 0, :2, :3])
print("x[0,0,:2,:3]:\n", x[0, 0, :2, :3])
DevExec.FUSE_RES, DevExec.FUSE_RELU = True, True
print("cos:", float(np.dot(y.ravel(), ref.ravel()) / (np.linalg.norm(y) * np.linalg.norm(ref))))
print("max_abs:", float(np.abs(y - ref).max()))
print("y[0,0,:2,:3]:\n", y[0, 0, :2, :3])
print("ref[0,0,:2,:3]:\n", ref[0, 0, :2, :3])
print("conv only ref:\n", (ref_conv(x, w, b) + x)[0, 0, :2, :3])

"""S7-16b：单测 Clip(relu6) 与 GlobalAveragePool。"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.ir import GraphBuilder

rng = np.random.RandomState(0)
x = (rng.randn(1, 8, 5, 5) * 3).astype(np.float32)

# Clip：min/max 走 initializer（mobilenetv2 就是这个形态）
gb = GraphBuilder("clip")
gb.add_input("x", x.shape, dtype="float32")
gb.add_weight("lo", np.array(0.0, np.float32))
gb.add_weight("hi", np.array(6.0, np.float32))
gb.add_op("Clip", ["x", "lo", "hi"], ["y"])
gb.add_output("y", x.shape, dtype="float32")
gb.set_shape("y", x.shape, "float32")
y = DevExec(gb.build()).run({"x": x})["y"]
ref = np.clip(x, 0.0, 6.0)
print("Clip  cos", round(float(np.dot(y.ravel(), ref.ravel()) /
                                (np.linalg.norm(y) * np.linalg.norm(ref))), 8),
      "max_abs", float(np.abs(y - ref).max()), " ref_max", float(ref.max()),
      " got_max", float(y.max()))

# GlobalAveragePool
gb = GraphBuilder("gap")
gb.add_input("x", x.shape, dtype="float32")
gb.add_op("GlobalAveragePool", ["x"], ["y"])
gb.add_output("y", (1, 8, 1, 1), dtype="float32")
gb.set_shape("y", (1, 8, 1, 1), "float32")
y = DevExec(gb.build()).run({"x": x})["y"]
ref = x.mean(axis=(2, 3), keepdims=True)
print("GAP   cos", round(float(np.dot(y.ravel(), ref.ravel()) /
                               (np.linalg.norm(y) * np.linalg.norm(ref))), 8),
      "max_abs", float(np.abs(y - ref).max()))

"""S7-2 验证：ClExecutor 跑两节点链（MatMul -> Softmax）与 numpy 对拍。"""
import sys

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.backends.gpu.cl_ops import ClExecutor
from npuforge.ir import GraphBuilder

rng = np.random.default_rng(21)
M, Kd, N = 32, 64, 100
x = (rng.standard_normal((M, Kd)) * 0.1).astype(np.float32)
B = (rng.standard_normal((Kd, N)) * 0.1).astype(np.float32)

b = GraphBuilder("mm_softmax")
b.add_input("x", (M, Kd), "float32")
b.add_weight("B", B)
b.add_op("MatMul", ["x", "B"], ["h"])
b.set_shape("h", (M, N), "float32")
b.add_op("Softmax", ["h"], ["y"], axis=-1)
b.set_shape("y", (M, N), "float32")
b.add_output("y", (M, N), "float32")
g = b.build()

ex = ClExecutor(g)
assert ex.supported(), "两节点链应当全部可执行"
out = ex.run({"x": x})["y"]

h = x @ B
e = np.exp(h - h.max(-1, keepdims=True))
ref = e / e.sum(-1, keepdims=True)
err = float(np.abs(out - ref).max())
cos = float((out.ravel() @ ref.ravel()) / (np.linalg.norm(out) * np.linalg.norm(ref)))
print(f"shape={out.shape} max_abs={err:.3e} cos={cos:.9f}")
print(f"row_sum 偏差={float(np.abs(out.sum(-1) - 1).max()):.2e}")
ex.close()
sys.exit(0 if err < 1e-5 else 1)

"""S7-2 最小链路自检：MatMul→Add(bias)→MatMul→Add(bias)，DevExec 直接对 numpy。

不经过 Engine / OV，只验证「段内多算子 + 显存常驻 + 广播加」这条链本身对不对。
"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.ir import GraphBuilder

rng = np.random.RandomState(0)
M, K1, N1 = 128, 768, 768
W1 = rng.randn(K1, N1).astype(np.float32)
b1 = rng.randn(N1).astype(np.float32)
W2 = rng.randn(N1, 512).astype(np.float32)
b2 = rng.randn(512).astype(np.float32)
x = rng.randn(M, K1).astype(np.float32)

gb = GraphBuilder("chain")
gb.add_input("x", (M, K1), "float32")
gb.add_weight("W1", W1)
gb.add_weight("b1", b1)
gb.add_weight("W2", W2)
gb.add_weight("b2", b2)
gb.add_op("MatMul", ["x", "W1"], ["h1"])
gb.add_op("Add", ["h1", "b1"], ["h2"])
gb.add_op("MatMul", ["h2", "W2"], ["h3"])
gb.add_op("Add", ["h3", "b2"], ["y"])
gb.add_output("y", (M, 512), "float32")
g = gb.build()
# GraphBuilder 不做形状推导，手工补（ONNX 前端的图本来就有）
g.shapes.update({"h1": (M, N1), "h2": (M, N1), "h3": (M, 512)})

ref = (x @ W1 + b1) @ W2 + b2
ex = DevExec(g)
out = ex.run({"x": x})["y"]
cos = float((out.ravel() @ ref.ravel()) / (np.linalg.norm(out) * np.linalg.norm(ref)))
print(f"DevExec: max_abs={np.abs(out-ref).max():.3e} cos={cos:.8f}")

# 同一张图走 Engine(gpu_cl) 也验一遍，确认 CompiledGraph 封装没错
from npuforge.backends.gpu.cl_backend import ClGpuBackend
from npuforge.engine import Engine

ClGpuBackend.CLAIM = ("MatMul", "Gemm", "Add")   # 只在这个脚本里放开 Add
eng = Engine(enable=("gpu_cl",))
pl = eng.plan(g)
print("segments:", [s.backend for s in pl.segments])
cg = eng.compile(g)
o2 = cg.run({"x": x})["y"]
cos2 = float((o2.ravel() @ ref.ravel()) / (np.linalg.norm(o2) * np.linalg.norm(ref)))
print(f"Engine : max_abs={np.abs(o2-ref).max():.3e} cos={cos2:.8f}")

# ---- 真混合：gpu_cl 抢 MatMul，gpu 拿 Relu，看段间拼接对不对 ----
gb2 = GraphBuilder("mix")
gb2.add_input("x", (M, K1), "float32")
gb2.add_weight("W1", W1)
gb2.add_weight("W2", W2)
gb2.add_op("MatMul", ["x", "W1"], ["m1"])
gb2.add_op("Relu", ["m1"], ["r1"])
gb2.add_op("MatMul", ["r1", "W2"], ["m2"])
gb2.add_op("Relu", ["m2"], ["y"], name="out_relu")
gb2.add_output("y", (M, 512), "float32")
g2 = gb2.build()
g2.shapes.update({"m1": (M, N1), "r1": (M, N1), "m2": (M, 512)})

eng2 = Engine(enable=("gpu_cl", "gpu", "cpu"))
pl2 = eng2.plan(g2)
print("mix segments:", [(s.backend, len(s.ops)) for s in pl2.segments])
cg2 = eng2.compile(g2)
o3 = cg2.run({"x": x})["y"]
ref2 = np.maximum(np.maximum(x @ W1, 0) @ W2, 0)
cos3 = float((o3.ravel() @ ref2.ravel()) / (np.linalg.norm(o3) * np.linalg.norm(ref2)))
print(f"Mixed  : max_abs={np.abs(o3-ref2).max():.3e} cos={cos3:.8f}")

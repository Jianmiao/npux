"""S7-11 A/B：DevExec.GEMM_O 开/关，resnet18 整图同进程交错。"""
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_backend import ClGpuBackend
from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.backends.gpu.cl_ops import _OPS
from npuforge.engine import Engine
from npuforge.frontend.onnx_frontend import OnnxFrontend

ClGpuBackend.CLAIM = tuple(_OPS)
ClGpuBackend.ALLOW_CONV = True
ClGpuBackend.CLAIM_VIEWS = True

graph = OnnxFrontend().load(r"models\resnet18.onnx")
iname = graph.inputs[0].name
x = np.random.RandomState(0).randn(*graph.shape_of(iname)).astype(np.float32)

eng = Engine(enable=("gpu_cl",))
DevExec.GEMM_O = False
g_off = eng.compile(graph)
DevExec.GEMM_O = True
g_on = eng.compile(graph)

y_off = list(g_off.run({iname: x}).values())[0]
y_on = list(g_on.run({iname: x}).values())[0]
cos = float(np.dot(y_off.ravel(), y_on.ravel()) /
            (np.linalg.norm(y_off) * np.linalg.norm(y_on)))
print(f"cos(off vs on) = {cos:.8f}  max_abs={float(np.abs(y_off - y_on).max()):.2e}")

t_off, t_on, ratios = [], [], []
for _ in range(6):
    t0 = time.perf_counter()
    g_off.run({iname: x})
    a = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    g_on.run({iname: x})
    b = (time.perf_counter() - t0) * 1e3
    t_off.append(a)
    t_on.append(b)
    ratios.append(a / b)

print(f"gemm_h 基线: {statistics.median(t_off):.2f} ms")
print(f"gemm_o     : {statistics.median(t_on):.2f} ms")
print("per-round:", [round(r, 3) for r in ratios], "中位数", round(statistics.median(ratios), 3))

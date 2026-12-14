"""S7-13 A/B：列 tile 加宽（CONV_TN8）开/关，resnet18 整图交错。"""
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

DevExec.CONV_TN8 = False
g_off = eng.compile(graph)
DevExec.CONV_TN8 = True
g_on = eng.compile(graph)

y0 = list(g_off.run({iname: x}).values())[0]
y1 = list(g_on.run({iname: x}).values())[0]
cos = float(np.dot(y0.ravel(), y1.ravel()) / (np.linalg.norm(y0) * np.linalg.norm(y1)))
print(f"cos(tn4 vs tn8) = {cos:.8f}  max_abs={float(np.abs(y0 - y1).max()):.2e}")

t0s, t1s = [], []
for _ in range(8):
    t = time.perf_counter()
    g_off.run({iname: x})
    t0s.append((time.perf_counter() - t) * 1e3)
    t = time.perf_counter()
    g_on.run({iname: x})
    t1s.append((time.perf_counter() - t) * 1e3)
print(f"TN=4: {statistics.median(t0s):.2f} ms   TN=8(Cout>=256): {statistics.median(t1s):.2f} ms")
print("speedup", round(statistics.median(t0s) / statistics.median(t1s), 3),
      [round(a / b, 3) for a, b in zip(t0s, t1s)])

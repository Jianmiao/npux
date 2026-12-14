"""S7-7：Conv fp16（half 存储 + float 累加）vs fp32 im2col，同轮交错整图对比。

两套执行器在 compile 时各自快照开关，互不影响。
"""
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

DevExec.FP16_CONV = False
DevExec.FP16 = False
g32 = eng.compile(graph)

DevExec.FP16_CONV = True
DevExec.FP16 = True
g16 = eng.compile(graph)

y32 = list(g32.run({iname: x}).values())[0]
y16 = list(g16.run({iname: x}).values())[0]
cos = float(np.dot(y32.ravel(), y16.ravel()) /
            (np.linalg.norm(y32) * np.linalg.norm(y16)))
print(f"cos(fp32 pipeline vs fp16 pipeline) = {cos:.8f}  "
      f"max_abs={float(np.abs(y32 - y16).max()):.2e}")

ts32, ts16, ratios = [], [], []
for _ in range(6):
    t0 = time.perf_counter()
    g32.run({iname: x})
    a = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    g16.run({iname: x})
    b = (time.perf_counter() - t0) * 1e3
    ts32.append(a)
    ts16.append(b)
    ratios.append(a / b)

print(f"fp32 pipeline: {statistics.median(ts32):.2f} ms")
print(f"fp16 pipeline: {statistics.median(ts16):.2f} ms")
print(f"speedup (per-round): {[round(r, 3) for r in ratios]}  中位数 {statistics.median(ratios):.3f}")

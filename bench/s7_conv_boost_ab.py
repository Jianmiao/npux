"""S7-13 A/B：卷积 split 份数倍率 1x / 2x / 4x，resnet18 整图交错。"""
import json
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

boosts = [1, 2, 4]
runs = {}
for b in boosts:
    DevExec.CONV_SK_BOOST = b
    runs[b] = eng.compile(graph)

ref = list(runs[1].run({iname: x}).values())[0]
for b in boosts[1:]:
    y = list(runs[b].run({iname: x}).values())[0]
    cos = float(np.dot(ref.ravel(), y.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(y)))
    print(f"cos(boost{b} vs boost1) = {cos:.8f}")

ts = {b: [] for b in boosts}
for _ in range(7):
    for b in boosts:
        t = time.perf_counter()
        runs[b].run({iname: x})
        ts[b].append((time.perf_counter() - t) * 1e3)
for b in boosts:
    med = statistics.median(ts[b])
    print(f"boost {b}x: {med:.2f} ms   rounds={[round(v,2) for v in ts[b]]}")
print("1x/2x", round(statistics.median(ts[1]) / statistics.median(ts[2]), 3),
      " 1x/4x", round(statistics.median(ts[1]) / statistics.median(ts[4]), 3))

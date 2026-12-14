"""S7-11 三档 A/B：全 gemm_h / 只 MatMul 用 gemm_o / 全部 gemm_o。"""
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

modes = {"base": (False, False), "mm_only": (True, False), "all": (True, True)}
runs = {}
for name, (o, c) in modes.items():
    DevExec.GEMM_O, DevExec.GEMM_O_CONV = o, c
    runs[name] = eng.compile(graph)

ys = {k: list(v.run({iname: x}).values())[0] for k, v in runs.items()}
for k in ys:
    if k != "base":
        cos = float(np.dot(ys[k].ravel(), ys["base"].ravel()) /
                    (np.linalg.norm(ys[k]) * np.linalg.norm(ys["base"])))
        print(f"cos({k} vs base) = {cos:.8f}")

ts = {k: [] for k in modes}
for _ in range(5):
    for k in modes:
        t0 = time.perf_counter()
        runs[k].run({iname: x})
        ts[k].append((time.perf_counter() - t0) * 1e3)
for k in modes:
    print(f"{k:8s} {statistics.median(ts[k]):.2f} ms")
print("mm_only/base", round(statistics.median(ts['base']) / statistics.median(ts['mm_only']), 3),
      " all/base", round(statistics.median(ts['base']) / statistics.median(ts['all']), 3))

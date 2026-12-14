"""二分：resnet 整图在 fp16 conv 阈值逐步放开时的 cos（对 OV）。"""
import sys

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

eng_ov = Engine(enable=("gpu",))
y_ov = list(eng_ov.compile(graph).run({iname: x}).values())[0]


def cos(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


eng = Engine(enable=("gpu_cl",))
for fp16, thr in ((False, 128), (True, 10_000), (True, 4608), (True, 2304), (True, 1152), (True, 128)):
    DevExec.FP16_CONV = fp16
    DevExec.FP16_CONV_MIN_KSZ = thr
    y = list(eng.compile(graph).run({iname: x}).values())[0]
    print(f"FP16_CONV={fp16!s:5s} ksz>={thr:5d}  cos_vs_ov={cos(y, y_ov):.8f} "
          f"max|y|={float(np.abs(y).max()):.3f}")

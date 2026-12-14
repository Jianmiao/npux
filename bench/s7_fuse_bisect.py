"""融合开关组合定位：relu 融合、residual 融合分别开/关，看数值什么时候恢复。"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.frontend.onnx_frontend import OnnxFrontend

graph = OnnxFrontend().load(r"models\resnet18.onnx")
x = np.random.RandomState(0).randn(*graph.shape_of(graph.inputs[0].name)).astype(np.float32)


def run_once(relu, res):
    DevExec.FUSE_RELU, DevExec.FUSE_RES = relu, res
    ex = DevExec(graph)
    y = list(ex.run({graph.inputs[0].name: x}).values())[0]
    plan = len(ex._fuse)
    ex.close()
    return y, plan


base, _ = run_once(False, False)
print(f"baseline: {np.abs(base).sum():.3f}")
for relu in (False, True):
    for res in (False, True):
        y, n = run_once(relu, res)
        cos = float(np.dot(y.ravel(), base.ravel()) / (np.linalg.norm(y) * np.linalg.norm(base)))
        print(f"relu={relu:d} res={res:d}  fused={n:2d}  cos={cos:.8f}  "
              f"max_abs={float(np.abs(y-base).max()):.3e}")

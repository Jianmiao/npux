"""定位 Conv epilogue 融合的数值错误：打印计划 + 逐层对拍（融合开/关）。"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.frontend.onnx_frontend import OnnxFrontend

graph = OnnxFrontend().load(r"models\resnet18.onnx")
x = np.random.RandomState(0).randn(*graph.shape_of(graph.inputs[0].name)).astype(np.float32)

ex = DevExec(graph)
print("fused:", len(ex._fuse), "skipped:", len(ex._skip))
for k, v in list(ex._fuse.items())[:8]:
    print("  ", k, "res=", v[0], "relu=", v[1])
print("  skipped ops:", list(ex._skip)[:6])

y_fused = list(ex.run({graph.inputs[0].name: x}).values())[0]

ex2 = DevExec(graph)
ex2._fuse.clear()
ex2._skip.clear()
# 关融合：重建 buffer 拓扑（别名已写入 _buf，需要还原）
ex2b = DevExec(graph)
ex2b._fuse = {}
ex2b._skip = set()
y_plain = list(ex2b.run({graph.inputs[0].name: x}).values())[0]

print("fused vs plain cos:", float(
    np.dot(y_fused.ravel(), y_plain.ravel()) /
    (np.linalg.norm(y_fused) * np.linalg.norm(y_plain))))
print("max_abs:", float(np.abs(y_fused - y_plain).max()))

# 逐层：两套执行器，按序比较每个张量
ex3 = DevExec(graph)
ex4 = DevExec(graph)
ex4._fuse, ex4._skip = {}, set()
ex3._buf[graph.inputs[0].name].write(x)
ex4._buf[graph.inputs[0].name].write(x)
bad = None
for op in graph.ops:
    if op.name not in ex3._skip:
        res, relu = ex3._fuse.get(op.name, (None, False))
        ex3._call(op, res=res, relu=relu)
    ex4._call(op)
    ex3.cl.finish()
    ex4.cl.finish()
    a = ex3._buf[op.outputs[0]].read()
    b = ex4._buf[op.outputs[0]].read()
    d = float(np.abs(a - b).max())
    if d > 1e-4 and bad is None:
        bad = op
        print(f"first bad: {op.type} {op.name} max_abs={d:.3e}")
        print("  inputs:", op.inputs)
        print("  fuse:", ex3._fuse.get(op.name))
        print("  shape:", graph.shape_of(op.outputs[0]))
if bad is None:
    print("no divergence")

"""把 mobilenetv2 的第一个 depthwise 卷积单独切出来，比较 f16/f32 在 NPU 上的精度。"""
import os
import sys

import numpy as np
import onnx
import onnx.utils
import openvino as ov

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.backends.npu import NpuBackend
from npuforge.frontend.onnx_frontend import OnnxFrontend

SRC = os.path.join(ROOT, "models", "mobilenetv2.onnx")
TMP = os.path.join(ROOT, "bench", "ir", "dw")
os.makedirs(TMP, exist_ok=True)

m = onnx.load(SRC)
nodes = list(m.graph.node)
dw_idx = []
for i, n in enumerate(nodes):
    if n.op_type == "Conv":
        g = [a for a in n.attribute if a.name == "group"]
        grp = onnx.helper.get_attribute_value(g[0]) if g else 1
        if grp > 1:
            dw_idx.append((i, n.name, grp))
print("depthwise 节点数:", len(dw_idx), "前 3:", dw_idx[:3])

core = ov.Core()
b = NpuBackend()
if not b.available():
    print("NPU 不可用", b._err)
    sys.exit(1)


def cos(a, c):
    a, c = np.asarray(a, np.float32).ravel(), np.asarray(c, np.float32).ravel()
    return float(a @ c / (np.linalg.norm(a) * np.linalg.norm(c) + 1e-12))


for idx, name, grp in dw_idx[:2]:
    out = nodes[idx].output[0]
    sub = os.path.join(TMP, f"dw{idx}.onnx")
    onnx.utils.extract_model(SRC, sub, [m.graph.input[0].name], [out])
    g = OnnxFrontend().load(sub)
    rng = np.random.default_rng(5)
    x = rng.standard_normal(g.inputs[0].shape).astype(np.float32)
    cm = core.compile_model(sub, "CPU")
    y_true = np.asarray(cm([x])[cm.output(0)])
    print(f"-- node {idx} {name} group={grp} out={y_true.shape}")
    for dt, npdt in (("float16", np.float16), ("float32", np.float32)):
        cg = b.compile(g, dtype=dt)
        y = list(cg.run({cg.inputs[0]: x.astype(npdt)}).values())[0].astype(np.float32)
        print(f"     {dt:<8} cos={cos(y, y_true):.8f} max_abs={np.abs(y - y_true).max():.3e}")
        cg.close()

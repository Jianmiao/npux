"""判定 conv1 的权威结果：ONNX 输出 vs torch 独立计算 vs 我们导出的 IR。"""
import os
import sys

import numpy as np
import onnx
import openvino as ov
import torch
import torch.nn.functional as F
from onnx import numpy_helper

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

SRC = os.path.join(ROOT, "models", "resnet18.onnx")
m = onnx.load(SRC)
node = m.graph.node[0]
inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
print("node0", node.op_type, "inputs", list(node.input))
print("attrs", [(a.name, onnx.helper.get_attribute_value(a)) for a in node.attribute])
for nm in node.input[1:]:
    print("  weight", nm, inits[nm].shape, inits[nm].dtype, "bias" if inits[nm].ndim == 1 else "")

w = inits[node.input[1]]
b = inits[node.input[2]] if len(node.input) > 2 else None

rng = np.random.default_rng(7)
x = rng.standard_normal((1, 3, 224, 224)).astype(np.float32)

y_torch = F.conv2d(torch.from_numpy(x), torch.from_numpy(w),
                   torch.from_numpy(b) if b is not None else None,
                   stride=2, padding=3).numpy()
print("torch out", y_torch.shape)

core = ov.Core()
cm = core.compile_model(SRC, "CPU")
# 截取到 conv1 输出
sub = os.path.join(ROOT, "bench", "ir", "trace", "conv1.onnx")
if not os.path.exists(sub):
    import onnx.utils
    onnx.utils.extract_model(SRC, sub, ["input"], [node.output[0]])
cm1 = core.compile_model(sub, "CPU")
y_onnx = np.asarray(cm1([x])[cm1.output(0)])

g = OnnxFrontend().load(sub)
xml, wbin = export_ir(g)
xp = os.path.join(ROOT, "bench", "ir", "trace", "conv1.xml")
open(xp, "wb").write(xml)
open(os.path.join(ROOT, "bench", "ir", "trace", "conv1.bin"), "wb").write(wbin)
cm2 = core.compile_model(core.read_model(xp), "CPU")
y_ir = np.asarray(cm2([x])[cm2.output(0)])


def cos(a, b):
    a, b = a.ravel().astype(np.float32), b.ravel().astype(np.float32)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


print("shapes", y_torch.shape, y_onnx.shape, y_ir.shape)
print("cos(torch,onnx) =", round(cos(y_torch, y_onnx), 8))
print("cos(torch,ir)   =", round(cos(y_torch, y_ir), 8))
print("cos(onnx,ir)    =", round(cos(y_onnx, y_ir), 8))
print("ir vs onnx 误差最大的 5 个位置：")
d = np.abs(y_onnx - y_ir).ravel()
idx = np.argsort(-d)[:5]
print("  idx", idx, "diff", d[idx])
print("  onnx", y_onnx.ravel()[idx])
print("  ir  ", y_ir.ravel()[idx])
print("3x3 角落对比 (h,w)=0")
print("  onnx", y_onnx[0, 0, :3, :3])
print("  ir  ", y_ir[0, 0, :3, :3])

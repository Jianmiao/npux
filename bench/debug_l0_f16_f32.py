"""L0 线性注意力层：f16 vs f32 ONNX，NPU vs OV CPU 数值对照。"""
import json
import os
import sys

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT
from npu_blob_cache import BlobCache

M = MODEL
idx = json.load(open(os.path.join(M, "model.safetensors.index.json"), encoding="utf-8"))
k = "model.language_model.embed_tokens.weight"
with safe_open(os.path.join(M, idx["weight_map"][k]), framework="pt") as f:
    w = f.get_tensor(k)
ids = torch.tensor([[109266, 3709, 113552, 111522, 248044, 248044, 248044, 248044]])
h16 = w[ids].half().numpy()
h32 = w[ids].float().numpy()


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def to_f32(src, dst):
    m = onnx.load(src)
    for init in m.graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr, init.name))
    # 图 IO 和所有 value_info 的 float16 也改成 float32
    for vi in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
        tt = vi.type.tensor_type
        if tt.elem_type == onnx.TensorProto.FLOAT16:
            tt.elem_type = onnx.TensorProto.FLOAT
    # 所有 f16 Cast / f16 常量都改成 f32，避免混合类型
    for node in m.graph.node:
        if node.op_type == "Cast":
            for a in node.attribute:
                if a.name == "to" and a.i == onnx.TensorProto.FLOAT16:
                    a.i = onnx.TensorProto.FLOAT
        for a in node.attribute:
            if a.type == onnx.AttributeProto.TENSOR and a.t.data_type == onnx.TensorProto.FLOAT16:
                arr = numpy_helper.to_array(a.t).astype(np.float32)
                a.t.CopyFrom(numpy_helper.from_array(arr, a.t.name))
    onnx.save(m, dst)
    return dst


def run_npu(path, x, tag):
    c = BlobCache(os.path.join(OUT, "blobs_f32"))
    n, _ = c.load(path, tag)
    y = np.asarray(next(iter(n.run({"hidden": x}).values())))
    n.close()
    return y


def run_ov(path, x):
    import openvino as ov
    core = ov.Core()
    cm = core.compile_model(core.read_model(path), "CPU")
    return np.asarray(cm({"hidden": x})[cm.output(0)])


p16 = os.path.join(OUT, "chain_L0_seq8_sim.onnx")
p32 = os.path.join(OUT, "chain_L0_seq8_f32.onnx")
to_f32(p16, p32)

y16n = run_npu(p16, h16, "L0_seq8_f16")
y16o = run_ov(p16, h16)
y32n = run_npu(p32, h32, "L0_seq8_f32v2")
y32o = run_ov(p32, h32)

for name, a, b in [("f16", y16n, y16o), ("f32", y32n, y32o)]:
    print(name, "cos", cos(a, b),
          "norms", float(np.linalg.norm(a.astype(np.float64))),
          float(np.linalg.norm(b.astype(np.float64))),
          "nan", int(np.isnan(a).sum()), int(np.isnan(b).sum()))
    for pos in range(4):
        print(" ", pos, cos(a[0, pos], b[0, pos]),
              float(np.linalg.norm(a[0, pos].astype(np.float64))),
              float(np.linalg.norm(b[0, pos].astype(np.float64))))

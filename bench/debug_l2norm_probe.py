"""隔离 l2norm 数值：f16 / f32 计算路径 NPU vs OV。"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import OUT
from npu_blob_cache import BlobCache

import openvino as ov

SRC = os.path.join(OUT, "stage_L0_3.onnx")
core = ov.Core()
cm = core.compile_model(core.read_model(SRC), "CPU")
# 从 L0 图里取 Reshape_5 的实际输入
import json
import torch
from safetensors import safe_open
M = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
idx = json.load(open(os.path.join(M, "model.safetensors.index.json"), encoding="utf-8"))
k = "model.language_model.embed_tokens.weight"
with safe_open(os.path.join(M, idx["weight_map"][k]), framework="pt") as f:
    w = f.get_tensor(k)
ids = torch.tensor([[109266, 3709, 113552, 111522, 248044, 248044, 248044, 248044]])
h = w[ids].half().numpy()
res = cm({"hidden": h})
for o in cm.outputs:
    if "Reshape_5" in o.get_any_name():
        x = np.asarray(res[o])
        break
else:
    raise RuntimeError([o.get_any_name() for o in cm.outputs])
np.save(os.path.join(OUT, "l2_in.npy"), x)
print("input", x.shape, x.dtype, float(np.min(x)), float(np.max(x)),
      float(np.linalg.norm(x.astype(np.float64))))


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def build(dtype, dst):
    np_dt = np.float16 if dtype == "f16" else np.float32
    onnx_dt = TensorProto.FLOAT16 if dtype == "f16" else TensorProto.FLOAT
    nodes = [
        helper.make_node("Mul", ["x", "x"], ["sq"]),
        helper.make_node("ReduceSum", ["sq", "axes"], ["sum"], keepdims=1),
        helper.make_node("Add", ["sum", "eps"], ["sum2"]),
        helper.make_node("Sqrt", ["sum2"], ["den"]),
        helper.make_node("Div", ["one", "den"], ["y"]),
    ]
    inits = [
        helper.make_tensor("axes", TensorProto.INT64, [1], [3]),
        helper.make_tensor("eps", onnx_dt, [], [1e-6]),
        helper.make_tensor("one", onnx_dt, [], [1.0]),
    ]
    graph = helper.make_graph(
        nodes, "l2", [helper.make_tensor_value_info("x", onnx_dt, [1, 8, 32, 128])],
        [helper.make_tensor_value_info("y", onnx_dt, [1, 8, 32, 1])], inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, dst)


for dt in ("f16", "f32"):
    p = os.path.join(OUT, f"l2_probe_{dt}.onnx")
    build(dt, p)
    xin = x.astype(np.float16 if dt == "f16" else np.float32)
    cache = BlobCache(os.path.join(OUT, "blobs_l2"))
    net, hit = cache.load(p, f"l2_{dt}")
    yn = np.asarray(next(iter(net.run({"x": xin}).values())))
    net.close()
    cm2 = core.compile_model(core.read_model(p), "CPU")
    yo = np.asarray(cm2({"x": xin})[cm2.outputs[-1]])
    print(dt, "cos", cos(yn, yo), "norm", np.linalg.norm(yn.astype(np.float64)),
          np.linalg.norm(yo.astype(np.float64)), "min", float(np.min(yn)),
          float(np.min(yo)), "max", float(np.max(yn)), float(np.max(yo)), "hit", hit)

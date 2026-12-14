"""隔离 out_proj / gate_proj MatMul 的 NPU vs OV 数值。"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from safetensors import safe_open
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT
from npu_blob_cache import BlobCache
import openvino as ov

core = ov.Core()
orig_path = os.path.join(OUT, "chain_L0_seq8_sim.onnx")
orig = onnx.load(orig_path)
inits = {i.name: i for i in orig.graph.initializer}
idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))
key = "model.language_model.embed_tokens.weight"
with safe_open(os.path.join(MODEL, idx["weight_map"][key]), framework="pt") as f:
    wt = f.get_tensor(key)
ids = torch.tensor([[109266, 3709, 113552, 111522, 248044, 248044, 248044, 248044]])
h = wt[ids].half().numpy()


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def tensor_value(name):
    m = onnx.load(orig_path)
    vis = {v.name: v for v in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input)}
    vi = onnx.ValueInfoProto()
    vi.CopyFrom(vis[name]); vi.name = name
    m.graph.output.append(vi)
    p = os.path.join(OUT, "tmp_stage.onnx")
    onnx.save(m, p)
    cm = core.compile_model(core.read_model(p), "CPU")
    return np.asarray(cm({"hidden": h})[cm.outputs[-1]])


def probe(x, wname, tag):
    W = numpy_helper.to_array(inits[wname])
    print(tag, "input", x.shape, "W", W.shape)
    nd = helper.make_node("MatMul", ["x", "w"], ["y"])
    g = helper.make_graph([nd], tag,
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT16, list(x.shape))],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT16, None)],
                          [numpy_helper.from_array(W, "w")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    p = os.path.join(OUT, f"mm_{tag}.onnx")
    onnx.save(m, p)
    cache = BlobCache(os.path.join(OUT, "blobs_mm"))
    net, hit = cache.load(p, f"mm2_{tag}")
    yn = np.asarray(next(iter(net.run({"x": x.astype(np.float16)}).values())))
    net.close()
    cm2 = core.compile_model(core.read_model(p), "CPU")
    yo = np.asarray(cm2({"x": x.astype(np.float16)})[cm2.outputs[-1]])
    print(tag, "cos", cos(yn, yo), "norm", np.linalg.norm(yn.astype(np.float64)),
          np.linalg.norm(yo.astype(np.float64)), "hit", hit)


probe(tensor_value("/layer/linear_attn/Reshape_16_output_0"), "onnx::MatMul_952", "outproj")
probe(tensor_value("/layer/post_attention_layernorm/Mul_1_output_0"), "onnx::MatMul_955", "gateproj")

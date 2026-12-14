"""逐段对比 L0 的 NPU / OV 输出，定位线性注意力误差来源。"""
import json
import os
import sys

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT
from npu_blob_cache import BlobCache

STAGES = [
    "/layer/input_layernorm/Mul_1_output_0",
    "/layer/linear_attn/conv1d/Slice_output_0",
    "/layer/linear_attn/Sigmoid_1_output_0",
    "/layer/linear_attn/Reshape_5_output_0",
    "/layer/linear_attn/Mul_4_output_0",
    "/layer/linear_attn/ReduceSum_1_output_0",
    "/layer/linear_attn/Sqrt_1_output_0",
    "/layer/linear_attn/Div_1_output_0",
    "/layer/linear_attn/ScatterND_output_0",
    "/layer/linear_attn/ScatterND_3_output_0",
    "/layer/linear_attn/norm/Mul_1_output_0",
    "/layer/Add_output_0",
    "/layer/post_attention_layernorm/Mul_1_output_0",
    "/layer/mlp/gate_proj/MatMul_output_0",
    "/layer/mlp/act_fn/Mul_output_0",
    "/layer/mlp/up_proj/MatMul_output_0",
    "/layer/mlp/Mul_output_0",
    "/layer/mlp/down_proj/MatMul_output_0",
    "/layer/Add_1_output_0",
]

M = MODEL
idx = json.load(open(os.path.join(M, "model.safetensors.index.json"), encoding="utf-8"))
k = "model.language_model.embed_tokens.weight"
with safe_open(os.path.join(M, idx["weight_map"][k]), framework="pt") as f:
    w = f.get_tensor(k)
ids = torch.tensor([[109266, 3709, 113552, 111522, 248044, 248044, 248044, 248044]])
h = w[ids].half().numpy()


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def make_stage(src, tensor, dst):
    m = onnx.load(src)
    vis = {v.name: v for v in list(m.graph.value_info) + list(m.graph.output)}
    if tensor not in vis:
        raise RuntimeError(f"缺少 value_info: {tensor}")
    vi = onnx.ValueInfoProto()
    vi.CopyFrom(vis[tensor])
    vi.name = tensor
    m.graph.output.append(vi)
    onnx.save(m, dst)


def _norm_name(s):
    return str(s).replace("_output_0", "")


def _pick_np(d, name):
    base = _norm_name(name)
    for k, v in d.items():
        if _norm_name(k) == base:
            return v
    raise KeyError((name, list(d.keys())))


def _pick_ov(cm, res, name):
    base = _norm_name(name)
    for o in cm.outputs:
        if _norm_name(o.get_any_name()) == base:
            return res[o]
    raise KeyError((name, [o.get_any_name() for o in cm.outputs]))


def run(path, tag, st):
    cache = BlobCache(os.path.join(OUT, "blobs_stage"))
    net, hit = cache.load(path, tag)
    out = net.run({"hidden": h})
    y = np.asarray(list(out.values())[-1])
    net.close()
    import openvino as ov
    core = ov.Core()
    cm = core.compile_model(core.read_model(path), "CPU")
    res = cm({"hidden": h})
    yo = np.asarray(res[cm.outputs[-1]])
    return y, yo, hit


src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "chain_L0_seq8_sim.onnx")
suffix = "patch" if "scaled" in src else "orig"
for i, st in enumerate(STAGES):
    dst = os.path.join(OUT, f"stage_L0_{i}.onnx")
    try:
        make_stage(src, st, dst)
    except Exception as e:
        print(i, st, "SKIP", e)
        continue
    y, yo, hit = run(dst, f"stage_{suffix}_{i}_{abs(hash(st))}", st)
    print(i, st.split("/")[-2] if "/" in st else st, "cos", cos(y, yo),
          "norm", np.linalg.norm(y.astype(np.float64)), np.linalg.norm(yo.astype(np.float64)),
          "stats", float(np.min(y)), float(np.max(y)), float(np.mean(y)),
          float(np.min(yo)), float(np.max(yo)), float(np.mean(yo)),
          "hit", hit)

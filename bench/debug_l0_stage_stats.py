"""看 recurrence 各 token 的偏差分布。"""
import json
import os
import sys

import numpy as np
import onnx
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT
from npu_blob_cache import BlobCache
import openvino as ov

SRC = os.path.join(OUT, "chain_L0_seq8_scaled.onnx")
STAGES = [
    "/layer/linear_attn/ScatterND_output_0",
    "/layer/linear_attn/ScatterND_3_output_0",
    "/layer/linear_attn/norm/Mul_1_output_0",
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


def make(src, tensor, dst):
    m = onnx.load(src)
    vis = {v.name: v for v in list(m.graph.value_info) + list(m.graph.output)}
    vi = onnx.ValueInfoProto(); vi.CopyFrom(vis[tensor]); vi.name = tensor
    m.graph.output.append(vi)
    onnx.save(m, dst)


core = ov.Core()
for i, st in enumerate(STAGES):
    p = os.path.join(OUT, f"stats_{i}.onnx")
    make(SRC, st, p)
    cache = BlobCache(os.path.join(OUT, "blobs_stats"))
    net, hit = cache.load(p, f"stats_{i}")
    yn = np.asarray(list(net.run({"hidden": h}).values())[-1])
    net.close()
    cm = core.compile_model(core.read_model(p), "CPU")
    yo = np.asarray(cm({"hidden": h})[cm.outputs[-1]])
    print(st, "shape", yn.shape, "cos", cos(yn, yo), "hit", hit)
    a = yn.reshape(8, -1); b = yo.reshape(8, -1)
    for t in range(8):
        print(" tok", t, "cos", cos(a[t], b[t]), "norm", np.linalg.norm(a[t].astype(np.float64)),
              np.linalg.norm(b[t].astype(np.float64)), "mean", float(np.mean(a[t])), float(np.mean(b[t])))

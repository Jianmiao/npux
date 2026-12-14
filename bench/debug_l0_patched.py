"""验证 l2norm 缩放补丁后的 L0 数值。"""
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT
from npu_blob_cache import BlobCache
import openvino as ov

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


p_orig = os.path.join(OUT, "chain_L0_seq8_sim.onnx")
p_patch = os.path.join(OUT, "chain_L0_seq8_scaled.onnx")
core = ov.Core()
cm0 = core.compile_model(core.read_model(p_orig), "CPU")
cm1 = core.compile_model(core.read_model(p_patch), "CPU")
y0 = np.asarray(cm0({"hidden": h})[cm0.outputs[-1]])
y1 = np.asarray(cm1({"hidden": h})[cm1.outputs[-1]])

cache = BlobCache(os.path.join(OUT, "blobs"))
net, hit = cache.load(p_patch, "L0_seq8_scaled")
yn = np.asarray(list(net.run({"hidden": h}).values())[-1])
net.close()
print("OV patched vs orig cos", cos(y0, y1), "norm", np.linalg.norm(y0.astype(np.float64)), np.linalg.norm(y1.astype(np.float64)))
print("NPU patched vs OV orig cos", cos(yn, y0), "norm", np.linalg.norm(yn.astype(np.float64)), np.linalg.norm(y0.astype(np.float64)), "hit", hit)
for pos in range(8):
    print(pos, cos(yn[0, pos], y0[0, pos]), np.linalg.norm(yn[0, pos].astype(np.float64)), np.linalg.norm(y0[0, pos].astype(np.float64)))

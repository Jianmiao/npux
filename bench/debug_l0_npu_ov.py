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

M = MODEL
idx = json.load(open(os.path.join(M, "model.safetensors.index.json"), encoding="utf-8"))
k = "model.language_model.embed_tokens.weight"
with safe_open(os.path.join(M, idx["weight_map"][k]), framework="pt") as f:
    w = f.get_tensor(k)
ids = torch.tensor([[109266, 3709, 113552, 111522, 248044, 248044, 248044, 248044]])
h = w[ids].half().numpy()

p = os.path.join(OUT, "chain_L0_seq8_sim.onnx")
cache = BlobCache(os.path.join(OUT, "blobs"))
net, _ = cache.load(p, "L0_seq8")
yn = np.asarray(next(iter(net.run({"hidden": h}).values())))
net.close()

import openvino as ov
core = ov.Core()
cm = core.compile_model(core.read_model(p), "CPU")
yo = np.asarray(cm({"hidden": h})[cm.output(0)])


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


for pos in range(8):
    print(pos, "cos", cos(yn[0, pos], yo[0, pos]),
          "npu_norm", float(np.linalg.norm(yn[0, pos].astype(np.float64))),
          "ov_norm", float(np.linalg.norm(yo[0, pos].astype(np.float64))))
print("nan", np.isnan(yn).sum(), np.isnan(yo).sum(),
      "inf", np.isinf(yn).sum(), np.isinf(yo).sum())

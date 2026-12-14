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
h_real = w[ids].half().numpy()

p = os.path.join(OUT, "chain_L0_seq8_sim.onnx")
cache = BlobCache(os.path.join(OUT, "blobs"))
net, _ = cache.load(p, "L0_seq8")
import openvino as ov
core = ov.Core()
cm = core.compile_model(core.read_model(p), "CPU")


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


cases = {
    "real": h_real,
    "rand_std0096": (torch.randn(1, 8, 2560) * 0.0096).half().numpy(),
    "rand_std02": (torch.randn(1, 8, 2560) * 0.02).half().numpy(),
    "real_pad_random": h_real.copy(),
}
cases["real_pad_random"][:, 4:] = (torch.randn(1, 4, 2560) * 0.0096).half().numpy()
for name, x in cases.items():
    y1 = np.asarray(next(iter(net.run({"hidden": x}).values())))
    y2 = np.asarray(cm({"hidden": x})[cm.output(0)])
    print(name, "cos", cos(y1, y2), "norm", np.linalg.norm(y1.astype(np.float64)),
          np.linalg.norm(y2.astype(np.float64)))
net.close()

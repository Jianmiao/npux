"""对比 seq16 桶的 OV 参考与三段切分输出，并检查 pad 长度对 logits 的影响。"""
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT
import bf16_embed
import openvino as ov

SEQ = 32
tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok("你好，介绍一下你自己", return_tensors="pt").input_ids
n = int(ids.shape[1])
if n < SEQ:
    ids = torch.cat([ids, torch.full((1, SEQ - n), tok.pad_token_id or 248044, dtype=ids.dtype)], dim=1)
h = torch.from_numpy(bf16_embed.rows(ids).astype(np.float16))
print("ids", ids.tolist(), "n", n, flush=True)

idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))
with safe_open(os.path.join(MODEL, idx["weight_map"]["model.language_model.norm.weight"]), framework="pt") as f:
    norm_w = f.get_tensor("model.language_model.norm.weight").float().numpy()

core = ov.Core()
t0 = time.time()
for li in range(32):
    p = os.path.join(OUT, f"chain_L{li}_seq{SEQ}_sim.onnx")
    cm = core.compile_model(core.read_model(p), "CPU")
    y = np.asarray(cm({"hidden": h.numpy()})[cm.outputs[-1]])
    h = torch.from_numpy(y.astype(np.float16))
    del cm
    print("ov", li, f"{time.time()-t0:.1f}s", flush=True)

x = h[0, n - 1].float().numpy()
x = x / np.sqrt(np.mean(x * x, keepdims=True) + 1e-6) * norm_w
logits = bf16_embed.logits(x)
np.save(os.path.join(OUT, "ov_seq32_logits.npy"), logits)

split = np.load(os.path.join(OUT, "bucket_split_logits_seq32.npy"))
ref8 = np.asarray(json.load(open(os.path.join(OUT, "hybrid_logits.json"), encoding="utf-8"))["ov"], np.float32)


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


print("split16 vs ov16", cos(split, logits), flush=True)
print("ov16 vs ov8", cos(logits, ref8), flush=True)
for name, v in (("ov16", logits), ("split16", split)):
    top = np.argsort(v)[-5:][::-1]
    print(name, [(int(i), tok.decode([int(i)]), float(v[i])) for i in top], flush=True)

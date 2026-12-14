"""混合预填：线性注意力层走 OV CPU，全注意力层走 NPU；再与全 OV / 全 NPU 对比。"""
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3_5Config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT
from npu_blob_cache import BlobCache
import bf16_embed
import openvino as ov

SEQ = 8
cfg = Qwen3_5Config.from_pretrained(MODEL).text_config
types = cfg.layer_types
print("layer types", types, flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
text = "你好，介绍一下你自己"
ids = tok.encode(text)
print("tokens", ids, tok.convert_ids_to_tokens(ids), len(ids), flush=True)
if len(ids) > SEQ:
    ids = ids[:SEQ]
n_real = len(ids)
ids = ids + [tok.eos_token_id] * (SEQ - n_real)
ids = torch.tensor([ids])

idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))


def get_small(name):
    with safe_open(os.path.join(MODEL, idx["weight_map"][name]), framework="pt") as f:
        return f.get_tensor(name).float()


norm_w = get_small("model.language_model.norm.weight")
hidden0 = bf16_embed.rows(ids).astype(np.float16)
print("hidden", hidden0.shape, hidden0.dtype, flush=True)

cache = BlobCache(os.path.join(OUT, "blobs"))
core = ov.Core()


def ov_model(li):
    p = os.path.join(OUT, f"chain_L{li}_seq8_sim.onnx")
    t = time.time()
    cm = core.compile_model(core.read_model(p), "CPU")
    print(f"[ov compile] L{li} {time.time()-t:.1f}s", flush=True)
    return cm


def npu_model(li):
    p = os.path.join(OUT, f"chain_L{li}_seq8_sim.onnx")
    net, hit = cache.load(p, f"L{li}_seq8")
    return net


def run_layer_ov(li, h):
    cm = ov_model(li)
    y = np.asarray(cm({"hidden": h})[cm.outputs[-1]])
    del cm
    return y


def run_layer_npu(net, h):
    return np.asarray(list(net.run({"hidden": h}).values())[-1])


def pipeline(mode):
    h = hidden0
    nets = {}
    if mode in ("npu", "hybrid"):
        for li in range(32):
            if mode == "npu" or types[li] == "full_attention":
                nets[li] = npu_model(li)
    t0 = time.time()
    for li in range(32):
        if mode == "ov" or (mode == "hybrid" and types[li] == "linear_attention"):
            h = run_layer_ov(li, h)
        else:
            h = run_layer_npu(nets[li], h)
        print(mode, li, types[li], "done", f"{time.time()-t0:.1f}s", flush=True)
    for n in nets.values():
        n.close()
    hf = h.astype(np.float32)
    ms = np.mean(hf * hf, axis=-1, keepdims=True)
    hf = hf / np.sqrt(ms + 1e-6) * norm_w.numpy()
    return bf16_embed.logits(hf[0, n_real - 1])


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


res = {}
for mode in ("ov", "npu", "hybrid"):
    res[mode] = pipeline(mode)
    print(mode, "logits top", flush=True)
    top = np.argsort(res[mode])[-8:][::-1]
    print(mode, [(int(i), tok.decode([int(i)]), float(res[mode][i])) for i in top], flush=True)
print("cos npu-ov", cos(res["npu"], res["ov"]), "hybrid-ov", cos(res["hybrid"], res["ov"]))
json.dump({k: v.tolist() for k, v in res.items()}, open(os.path.join(OUT, "hybrid_logits.json"), "w"))

"""Qwen3.5-4B NPU 三段切分贪心生成：每次前向重算整段（无 KV/state cache 的基线）。"""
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
from split_linear_recurrence import CUT_IN
import bf16_embed
import openvino as ov

BUCKETS = [8, 16, 32]
N_NEW = 16
PROMPT = "你好，介绍一下你自己"


def pick_bucket(n):
    for b in BUCKETS:
        if b >= n:
            return b
    raise ValueError(f"长度 {n} 超过最大桶 {BUCKETS[-1]}")

cfg = Qwen3_5Config.from_pretrained(MODEL).text_config
types = cfg.layer_types
tok = AutoTokenizer.from_pretrained(MODEL)
text = tok.apply_chat_template(
    [{"role": "user", "content": PROMPT}], tokenize=False,
    add_generation_prompt=True, enable_thinking=False)
ids = tok.encode(text)
print("prompt tokens", len(ids), flush=True)

idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))
def get_small(name):
    with safe_open(os.path.join(MODEL, idx["weight_map"][name]), framework="pt") as f:
        return f.get_tensor(name).float()
norm_w = get_small("model.language_model.norm.weight").numpy()

cache_split = BlobCache(os.path.join(OUT, "blobs_split"))
cache_full = BlobCache(os.path.join(OUT, "blobs"))
core = ov.Core()

def npu_run(net, arrs):
    return list(net.run({a.name: v for a, v in zip(net.graph.inputs, arrs)}).values())

loaded = {}
cur_bucket = None


def close_bucket():
    for obj in loaded.values():
        if isinstance(obj, tuple):
            obj[0].close(); obj[1].close()
        else:
            obj.close()
    loaded.clear()


def ensure_bucket(bucket):
    global cur_bucket
    if bucket == cur_bucket:
        return
    close_bucket()
    t0 = time.time()
    for li in range(32):
        if types[li] == "linear_attention":
            pp = os.path.join(OUT, f"split_L{li}_seq{bucket}", "prefix.onnx")
            cp = os.path.join(OUT, f"split_L{li}_seq{bucket}", "recur.onnx")
            sp = os.path.join(OUT, f"split_L{li}_seq{bucket}", "suffix.onnx")
            loaded[li] = (cache_split.load(pp, f"L{li}_seq{bucket}_pre")[0],
                          cache_split.load(sp, f"L{li}_seq{bucket}_suf")[0],
                          core.compile_model(core.read_model(cp), "CPU"))
        else:
            p = os.path.join(OUT, f"chain_L{li}_seq{bucket}_mask.onnx")
            loaded[li] = cache_full.load(p, f"L{li}_seq{bucket}_mask")[0]
    cur_bucket = bucket
    print("preload bucket", bucket, round(time.time() - t0, 1), flush=True)


def make_mask(bucket, n):
    m = np.zeros((1, 1, bucket, bucket), np.float16)
    for i in range(n):
        m[0, 0, i, : i + 1] = 1
    return m


def forward_last(token_ids):
    n = len(token_ids)
    bucket = pick_bucket(n)
    ensure_bucket(bucket)
    padded = token_ids + [tok.eos_token_id] * (bucket - n)
    h = bf16_embed.rows(torch.tensor([padded])).astype(np.float16)
    for li in range(32):
        if types[li] == "linear_attention":
            pre, suf, cm = loaded[li]
            po = npu_run(pre, [h])
            y = np.asarray(cm({k: v for k, v in zip(CUT_IN, po)})[cm.outputs[0]])
            h = npu_run(suf, [h, y])[0].astype(np.float16)
        else:
            h = npu_run(loaded[li], [h, make_mask(bucket, n)])[0].astype(np.float16)
    x = h[0, n - 1].astype(np.float32)
    ms = np.mean(x * x, keepdims=True)
    x = x / np.sqrt(ms + 1e-6) * norm_w
    return bf16_embed.logits(x)


gen = list(ids)
steps = []
for step in range(N_NEW):
    t = time.time()
    logits = forward_last(gen)
    nxt = int(np.argmax(logits))
    gen.append(nxt)
    steps.append({"step": step, "token": nxt, "text": tok.decode([nxt]), "secs": round(time.time() - t, 2)})
    print("gen", steps[-1], flush=True)
    if nxt == tok.eos_token_id:
        break

close_bucket()

rec = {"prompt": PROMPT, "prompt_ids": ids, "buckets": BUCKETS,
       "gen_ids": gen, "gen_text": tok.decode(gen[len(ids):]),
       "steps": steps, "no_cache": True}
json.dump(rec, open(os.path.join(OUT, "generate_nocache.json"), "w"), ensure_ascii=False, indent=2)
print("OUTPUT", tok.decode(gen[len(ids):]), flush=True)

"""Qwen3.5 4B 预填：线性层走 NPU 前缀 + CPU recurrent + NPU 后缀，全注意力层走 NPU。

这是比“整层线性注意力回退 CPU”更细的混合：NPU 仍然承担线性层的 qkv/z/b/a
投影、conv1d、q/k l2norm、out_proj 和整个 MLP；只有 gated delta rule 的逐
token recurrent 段在 CPU 上执行。
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3_5Config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT
from npu_blob_cache import BlobCache
from split_linear_recurrence import build_split, CUT_IN
import bf16_embed
import openvino as ov
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

RECUR_TORCH = os.environ.get("RECUR_TORCH", "0") == "1"
RECUR_NUMPY = os.environ.get("RECUR_NUMPY", "0") == "1"

SEQ = 8
cfg = Qwen3_5Config.from_pretrained(MODEL).text_config
types = cfg.layer_types
print("layer types", types, flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok.encode("你好，介绍一下你自己")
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


_norm_cache = {}


def gated_norm_weight(li):
    if li not in _norm_cache:
        _norm_cache[li] = get_small(
            f"model.language_model.layers.{li}.linear_attn.norm.weight").to(torch.float32)
    return _norm_cache[li]


def silu(x):
    return x / (1.0 + np.exp(-x))


def numpy_recurrent(li, po):
    """逐 token 实现 gated delta rule + gated RMSNorm，输出 [1,S,V] f16。"""
    q, k, v, beta, g, z = po
    q = q.transpose(0, 2, 1, 3).astype(np.float32) * (q.shape[-1] ** -0.5)
    k = k.transpose(0, 2, 1, 3).astype(np.float32)
    v = v.transpose(0, 2, 1, 3).astype(np.float32)
    beta = beta.transpose(0, 2, 1).astype(np.float32)
    g = np.exp(g.transpose(0, 2, 1).astype(np.float32))
    b, s, h, d = q.shape
    state = np.zeros((b, h, d, v.shape[-1]), np.float32)
    out = np.empty((b, s, h, v.shape[-1]), np.float32)
    for t in range(s):
        q_t, k_t, v_t, g_t, beta_t = q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t]
        state *= g_t[..., None, None]
        kv = (state * k_t[..., None]).sum(-2)
        delta = (v_t - kv) * beta_t[..., None]
        state += k_t[..., None] * delta[..., None, :]
        out[:, t] = (state * q_t[..., None]).sum(-2)
    raw = out.reshape(-1, v.shape[-1])
    var = (raw * raw).mean(-1, keepdims=True)
    y = raw / np.sqrt(var + 1e-6) * gated_norm_weight(li).numpy()
    y = y * silu(z.reshape(-1, v.shape[-1]).astype(np.float32))
    return y.reshape(1, s, -1).astype(np.float16)


norm_w = get_small("model.language_model.norm.weight")
hidden0 = bf16_embed.rows(ids).astype(np.float16)
print("hidden", hidden0.shape, hidden0.dtype, flush=True)

cache_split = BlobCache(os.path.join(OUT, "blobs_split"))
cache_full = BlobCache(os.path.join(OUT, "blobs"))
core = ov.Core()


def npu_run(net, arrs):
    feeds = {a.name: v for a, v in zip(net.graph.inputs, arrs)}
    return list(net.run(feeds).values())


def run_linear(li, h, pre, suf, cm):
    po = npu_run(pre, [h])
    if RECUR_TORCH:
        q, k, v, beta, g, z = [torch.from_numpy(np.asarray(a)) for a in po]
        # prefix 输出是 [B,H,S,D] / [B,H,S]，torch 逐 token 实现要 [B,S,H,D]
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
        beta, g = [x.transpose(1, 2) for x in (beta, g)]
        y, _ = torch_recurrent_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=None,
            output_final_state=False, use_qk_l2norm_in_kernel=False)
        # recurrent 只给原始 core_attn_out；CPU 子图还含 gated RMSNorm，这里一并补上
        raw = y.reshape(-1, v.shape[-1]).float()
        var = raw.pow(2).mean(-1, keepdim=True)
        y = (raw * torch.rsqrt(var + 1e-6) * gated_norm_weight(li)
             * F.silu(torch.from_numpy(np.asarray(z)).reshape(-1, v.shape[-1]).float()))
        y = y.reshape(1, SEQ, -1).to(torch.float16).numpy()  # [1,S,V] 对齐子图输出
    elif RECUR_NUMPY:
        y = numpy_recurrent(li, po)
    else:
        y = np.asarray(cm({n: a for n, a in zip(CUT_IN, po)})[cm.outputs[0]])
    return npu_run(suf, [h, y])[0]


def run_full(li, h, net):
    return npu_run(net, [h])[0]


# 预加载全部 NPU 段和 CPU recurrent 段，避免逐层重新读 blob 把耗时算进执行
t_load = time.time()
loaded = {}
for li in range(32):
    if types[li] == "linear_attention":
        pp, cp, sp = build_split(li)
        pre = cache_split.load(pp, f"L{li}_seq{SEQ}_pre")[0]
        suf = cache_split.load(sp, f"L{li}_seq{SEQ}_suf")[0]
        cm = None
        if not RECUR_TORCH and not RECUR_NUMPY:
            cm = core.compile_model(core.read_model(cp), "CPU")
        loaded[li] = (pre, suf, cm)
    else:
        p = os.path.join(OUT, f"chain_L{li}_seq{SEQ}_sim.onnx")
        loaded[li] = cache_full.load(p, f"L{li}_seq{SEQ}")[0]
print("preload", f"{time.time()-t_load:.1f}s", flush=True)

h = hidden0
times = []
t_all = time.time()
for li in range(32):
    if types[li] == "linear_attention":
        pre, suf, cm = loaded[li]
        h, dt = run_linear(li, h, pre, suf, cm), 0
    else:
        h, dt = run_full(li, h, loaded[li]), 0
    # 逐层计时
    times.append(dt)
    print("split", li, types[li], "total", f"{time.time()-t_all:.2f}s", flush=True)
    time.sleep(float(os.environ.get("LAYER_SLEEP", "0")))

for li, obj in loaded.items():
    if isinstance(obj, tuple):
        obj[0].close()
        obj[1].close()
    else:
        obj.close()

hf = h.astype(np.float32)
ms = np.mean(hf * hf, axis=-1, keepdims=True)
hf = hf / np.sqrt(ms + 1e-6) * norm_w.numpy()
logits = bf16_embed.logits(hf[0, n_real - 1])

ref = json.load(open(os.path.join(OUT, "hybrid_logits.json"), encoding="utf-8"))
ov_logits = np.asarray(ref["ov"], dtype=np.float32)


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


print("split vs ov cos", cos(logits, ov_logits), flush=True)
top = np.argsort(logits)[-8:][::-1]
print("split top", [(int(i), tok.decode([int(i)]), float(logits[i])) for i in top], flush=True)
json.dump(logits.tolist(), open(os.path.join(OUT, "split_logits.json"), "w"))
json.dump({
    "seq": SEQ,
    "n_real": n_real,
    "split_vs_ov_cos": cos(logits, ov_logits),
    "times": times,
    "total_s": time.time() - t_all,
    "top8": [[int(i), tok.decode([int(i)]), float(logits[i])] for i in top],
}, open(os.path.join(OUT, "split_summary.json"), "w"), ensure_ascii=False, indent=2)

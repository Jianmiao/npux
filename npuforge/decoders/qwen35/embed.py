"""直接 memmap BF16 embedding，避免整表加载。"""
import json
import os
import struct

import numpy as np

MODEL = os.environ.get("NPUFORGE_MODEL") or r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
SHARD = os.path.join(MODEL, "model.safetensors-00001-of-00002.safetensors")
NAME = "model.language_model.embed_tokens.weight"


def set_model(model_dir, shard=None):
    """切到另一个权重目录（同一份分片命名约定）。"""
    global MODEL, SHARD
    MODEL = model_dir
    SHARD = shard or os.path.join(model_dir, "model.safetensors-00001-of-00002.safetensors")
    reset_weight_cache()
    return SHARD


def _header():
    with open(SHARD, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))


def embed_memmap():
    n, h = _header()
    info = h[NAME]
    return np.memmap(SHARD, dtype=np.uint16, mode="r", offset=8 + n + info["data_offsets"][0],
                     shape=tuple(info["shape"]))


def bf16_to_f32(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


_W32 = None


def reset_weight_cache():
    """换权重目录后必须丢掉常驻的 f32 词表，否则还在用旧表。"""
    global _W32
    _W32 = None


def logits_weight():
    """把 248320×4096 的 BF16 词表权重缓存成 f32，避免每次 logits 都读 2GB 磁盘。"""
    global _W32
    if _W32 is None:
        w = embed_memmap()
        out = np.empty(w.shape, dtype=np.float32)
        for s in range(0, w.shape[0], 8192):
            e = min(s + 8192, w.shape[0])
            out[s:e] = bf16_to_f32(np.asarray(w[s:e]))
        _W32 = out
    return _W32


def rows(ids):
    return bf16_to_f32(np.asarray(embed_memmap()[ids]))


def logits(h, chunk=8192, cached=True):
    """h: [hidden] float32；cached=True 时用常驻 f32 权重做一次 matmul。"""
    if cached:
        return logits_weight() @ np.asarray(h, np.float32)
    w = embed_memmap()
    out = np.empty(w.shape[0], dtype=np.float32)
    for s in range(0, w.shape[0], chunk):
        e = min(s + chunk, w.shape[0])
        out[s:e] = bf16_to_f32(np.asarray(w[s:e])) @ h
    return out

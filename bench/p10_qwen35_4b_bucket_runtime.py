"""Qwen3.5-4B 桶化运行时：按输入长度选桶、补齐、32 层 NPU 执行、裁回。

首次运行逐层编译并落 blob；同桶第二次运行直接装 blob。
用法：
  .venv\\Scripts\\python.exe bench\\p10_qwen35_4b_bucket_runtime.py --prompts "你好|请用一句话介绍你自己，并说明你能做什么。"
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT  # noqa: E402
from npu_blob_cache import BlobCache  # noqa: E402

BUCKETS = [8, 16, 32]
BLOBS = os.path.join(OUT, "blobs")


def load_key(key):
    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))
    fn = idx["weight_map"][key]
    with safe_open(os.path.join(MODEL, fn), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def pick_bucket(n: int) -> int:
    for b in BUCKETS:
        if b >= n:
            return b
    raise ValueError(f"长度 {n} 超过最大桶 {BUCKETS[-1]}")


class BucketRunner:
    def __init__(self, max_layers=32):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.emb = load_key("model.language_model.embed_tokens.weight").to(torch.float16)
        self.norm_w = load_key("model.language_model.norm.weight").to(torch.float32)
        self.cache = BlobCache(BLOBS)
        self.max_layers = max_layers
        self.runs = {}

    def head(self, h):
        x = h.float()
        x = torch.nn.functional.rms_norm(x, (x.shape[-1],), self.norm_w, 1e-6)
        return x.to(torch.float16) @ self.emb.T

    def run_text(self, text: str):
        ids = self.tok(text, return_tensors="pt").input_ids
        n = int(ids.shape[1])
        bucket = pick_bucket(n)
        if n < bucket:
            pad = torch.full((1, bucket - n), self.tok.pad_token_id or 248044,
                             dtype=ids.dtype)
            ids = torch.cat([ids, pad], dim=1)
        h = self.emb[ids].to(torch.float16)
        hit = miss = 0
        t0 = time.time()
        for li in range(self.max_layers):
            p = os.path.join(OUT, f"chain_L{li}_seq{bucket}_sim.onnx")
            if not os.path.exists(p):
                raise FileNotFoundError(p)
            net, cached = self.cache.load(p, f"L{li}_seq{bucket}")
            if cached:
                hit += 1
            else:
                miss += 1
            y = np.asarray(next(iter(net.run({"hidden": h.numpy()}).values())))
            net.close()
            h = torch.from_numpy(y.astype(np.float16))
        secs = time.time() - t0
        logits = self.head(h)[:, :n]
        top = torch.topk(logits[0, -1].float(), 5).indices.tolist()
        rec = {"text": text, "tokens": n, "bucket": bucket, "hit": hit, "miss": miss,
               "secs": round(secs, 2), "top5": [(i, self.tok.decode([i])) for i in top]}
        self.runs.setdefault(bucket, []).append(rec)
        print(f"[run] tokens={n} bucket={bucket} hit={hit} miss={miss} {secs:.1f}s "
              f"top5={rec['top5']}", flush=True)
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="你好|请用一句话介绍你自己，并说明你能做什么。")
    ap.add_argument("--layers", type=int, default=32)
    args = ap.parse_args()
    prompts = [x for x in args.prompts.split("|") if x]
    r = BucketRunner(max_layers=args.layers)
    out = []
    # 每条跑两遍：第一遍可能编译，第二遍同桶应全命中
    for text in prompts:
        out.append(r.run_text(text))
        out.append(r.run_text(text))
    with open(os.path.join(OUT, "bucket_runtime.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("[out]", os.path.join(OUT, "bucket_runtime.json"), flush=True)


if __name__ == "__main__":
    main()

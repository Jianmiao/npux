"""三段切分版桶运行时：按 token 数选 seq 桶，线性层 NPU 前缀 + CPU recurrent + NPU 后缀。"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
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
LINEAR = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30]


def pick_bucket(n):
    for b in BUCKETS:
        if b >= n:
            return b
    raise ValueError(f"长度 {n} 超过最大桶 {BUCKETS[-1]}")


def npu_run(net, arrs):
    feeds = {a.name: v for a, v in zip(net.graph.inputs, arrs)}
    return list(net.run(feeds).values())


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="你好，介绍一下你自己")
    ap.add_argument("--bucket", type=int, default=0)
    ap.add_argument("--out", default="bucket_split_runtime.json")
    args = ap.parse_args()

    cfg = Qwen3_5Config.from_pretrained(MODEL).text_config
    types = cfg.layer_types
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok(args.text, return_tensors="pt").input_ids
    n = int(ids.shape[1])
    bucket = args.bucket or pick_bucket(n)
    if n > bucket:
        raise ValueError(f"text 长度 {n} 超过桶 {bucket}")
    if n < bucket:
        pad = torch.full((1, bucket - n), tok.pad_token_id or 248044, dtype=ids.dtype)
        ids = torch.cat([ids, pad], dim=1)
    print("text", args.text, "tokens", n, "bucket", bucket, flush=True)

    h = torch.from_numpy(bf16_embed.rows(ids).astype(np.float16))
    cache_split = BlobCache(os.path.join(OUT, "blobs_split"))
    cache_full = BlobCache(os.path.join(OUT, "blobs"))
    core = ov.Core()

    t0 = time.time()
    loaded = {}
    for li in range(32):
        if li in LINEAR:
            pp = os.path.join(OUT, f"split_L{li}_seq{bucket}", "prefix.onnx")
            cp = os.path.join(OUT, f"split_L{li}_seq{bucket}", "recur.onnx")
            sp = os.path.join(OUT, f"split_L{li}_seq{bucket}", "suffix.onnx")
            for p in (pp, cp, sp):
                if not os.path.exists(p):
                    raise FileNotFoundError(p)
            pre = cache_split.load(pp, f"L{li}_seq{bucket}_pre")[0]
            suf = cache_split.load(sp, f"L{li}_seq{bucket}_suf")[0]
            cm = core.compile_model(core.read_model(cp), "CPU")
            loaded[li] = (pre, suf, cm)
        else:
            p = os.path.join(OUT, f"chain_L{li}_seq{bucket}_sim.onnx")
            loaded[li] = cache_full.load(p, f"L{li}_seq{bucket}")[0]
    print("preload", f"{time.time()-t0:.1f}s", flush=True)
    preload_s = time.time() - t0

    t0 = time.time()
    for li in range(32):
        if li in LINEAR:
            pre, suf, cm = loaded[li]
            po = npu_run(pre, [h.numpy()])
            y = np.asarray(cm({k: v for k, v in zip(CUT_IN, po)})[cm.outputs[0]])
            out = npu_run(suf, [h.numpy(), y])[0]
            h = torch.from_numpy(out.astype(np.float16))
        else:
            out = npu_run(loaded[li], [h.numpy()])[0]
            h = torch.from_numpy(out.astype(np.float16))
        print("layer", li, types[li], f"{time.time()-t0:.2f}s", flush=True)
    secs = time.time() - t0

    for obj in loaded.values():
        if isinstance(obj, tuple):
            obj[0].close()
            obj[1].close()
        else:
            obj.close()

    x = h[0, n - 1].float().numpy()
    norm_w = None
    # 复用 hybrid 脚本里的 norm 权重读取
    from safetensors import safe_open
    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))
    with safe_open(os.path.join(MODEL, idx["weight_map"]["model.language_model.norm.weight"]), framework="pt") as f:
        norm_w = f.get_tensor("model.language_model.norm.weight").float().numpy()
    ms = np.mean(x * x, keepdims=True)
    x = x / np.sqrt(ms + 1e-6) * norm_w
    logits = bf16_embed.logits(x)
    top = np.argsort(logits)[-5:][::-1]
    rec = {
        "text": args.text,
        "tokens": n,
        "bucket": bucket,
        "secs": round(secs, 2),
        "preload_s": round(preload_s, 2),
        "top5": [[int(i), tok.decode([int(i)]), float(logits[i])] for i in top],
    }
    print("run", rec, flush=True)
    np.save(os.path.join(OUT, f"bucket_split_logits_seq{bucket}.npy"), logits)

    # 同一段文本如果 <=8 token，可与 seq8 三段切分的 logits 对比
    if n <= 8:
        p8 = os.path.join(OUT, "split_logits.json")
        if os.path.exists(p8):
            ref = np.asarray(json.load(open(p8)), np.float32)
            rec["cos_vs_seq8"] = cos(logits, ref)
            print("cos vs seq8", rec["cos_vs_seq8"], flush=True)
    json.dump(rec, open(os.path.join(OUT, args.out), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

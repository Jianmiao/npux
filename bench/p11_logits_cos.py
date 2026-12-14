"""对 32 层最终 hidden 做 final norm + lm_head，比较 logits（D3 口径）。"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import gguf  # noqa: E402
from bench.p11_qwen35_9b_stream import deq, GGUF  # noqa: E402


def logits(hidden, norm_w, out_w):
    h = torch.from_numpy(np.asarray(hidden, np.float32)).reshape(-1, 4096)
    h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * torch.from_numpy(norm_w)
    return (h @ torch.from_numpy(out_w).T).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("npu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    reader = gguf.GGUFReader(GGUF)
    norm_w = deq(reader, "output_norm.weight")
    out_w = deq(reader, "output.weight").astype(np.float32)
    print("lm_head", out_w.shape, out_w.dtype, flush=True)
    ref = np.load(args.ref)
    npu = np.load(args.npu)
    lr = logits(ref, norm_w, out_w)
    ln = logits(npu, norm_w, out_w)
    a = lr.reshape(lr.shape[0], -1).astype(np.float64)
    b = ln.reshape(ln.shape[0], -1).astype(np.float64)
    cos_tok = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    agree = (lr.argmax(1) == ln.argmax(1)).mean()
    d = {
        "tokens": int(lr.shape[0]),
        "logits_cos_mean": round(float(cos_tok.mean()), 7),
        "logits_cos_min": round(float(cos_tok.min()), 7),
        "top1_agree": round(float(agree), 4),
        "per_token_cos": [round(float(x), 7) for x in cos_tok],
        "ref_std": round(float(lr.std()), 6),
        "npu_std": round(float(ln.std()), 6),
    }
    print(json.dumps(d, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

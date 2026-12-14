"""Qwen3.5-4B 逐层链：NPU vs OpenVINO CPU 同输入对拍（不加载完整 4B 模型）。

初始 embedding、final norm、lm_head 直接从 safetensors 取；lm_head 与 embedding 共享权重。
用法：
  .venv\\Scripts\\python.exe bench\\p10_qwen35_4b_npu_vs_ov.py --seq 8
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT  # noqa: E402


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def load_key(key):
    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))
    fn = idx["weight_map"][key]
    with safe_open(os.path.join(MODEL, fn), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=8)
    args = ap.parse_args()
    seq = args.seq

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    text = "你好，介绍一下你自己"
    ids = tok(text, return_tensors="pt").input_ids
    n_real = int(ids.shape[1])
    if ids.shape[1] > seq:
        ids = ids[:, :seq]
        n_real = seq
    else:
        pad = torch.full((1, seq - ids.shape[1]), tok.pad_token_id or 0, dtype=ids.dtype)
        ids = torch.cat([ids, pad], dim=1)
    print("[ids]", ids.tolist(), "real", n_real, flush=True)

    emb = load_key("model.language_model.embed_tokens.weight").to(torch.float16)
    norm_w = load_key("model.language_model.norm.weight").to(torch.float32)
    print("[weights] embed", tuple(emb.shape), "norm", tuple(norm_w.shape), flush=True)

    h0 = emb[ids].to(torch.float16)
    h_npu = h0.clone()
    h_ov = h0.clone()

    import openvino as ov
    from npu_blob_cache import BlobCache

    cache = BlobCache(os.path.join(OUT, "blobs"))
    core = ov.Core()
    per = []
    for li in range(32):
        p = os.path.join(OUT, f"chain_L{li}_seq{seq}_sim.onnx")
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        typ = "full_attention" if (li + 1) % 4 == 0 else "linear_attention"

        t0 = time.time()
        net, _ = cache.load(p, f"L{li}_seq{seq}")
        yn = np.asarray(next(iter(net.run({"hidden": h_npu.numpy()}).values())))
        net.close()
        del net
        gc.collect()
        h_npu = torch.from_numpy(yn.astype(np.float16))
        tn = time.time() - t0

        t0 = time.time()
        om = core.read_model(p)
        cm = core.compile_model(om, "CPU")
        yo = np.asarray(cm({"hidden": h_ov.numpy()})[cm.output(0)])
        del cm, om
        gc.collect()
        h_ov = torch.from_numpy(yo.astype(np.float16))
        to = time.time() - t0

        c = cos(h_npu.float().numpy(), h_ov.float().numpy())
        c_real = cos(h_npu[:, :n_real].float().numpy(), h_ov[:, :n_real].float().numpy())
        per.append({"layer": li, "type": typ, "cos": c, "cos_real": c_real,
                    "npu_sec": tn, "ov_sec": to})
        if li % 4 == 0 or li == 31:
            print(f"L{li:02d} {typ} cos={c:.6f} cos_real={c_real:.6f} "
                  f"npu={tn:.1f}s ov={to:.1f}s", flush=True)

    def head(h):
        x = h.float()
        x = torch.nn.functional.rms_norm(x, (x.shape[-1],), norm_w, 1e-6)
        return x.to(torch.float16) @ emb.T

    logits_n = head(h_npu)
    logits_o = head(h_ov)
    lc = cos(logits_n[:, :n_real].float().numpy(), logits_o[:, :n_real].float().numpy())
    top = torch.topk(logits_n[0, n_real - 1].float(), 8).indices.tolist()
    print("[logits] cos_real", lc, "max_abs", float(torch.max(torch.abs(
        logits_n[:, :n_real] - logits_o[:, :n_real]))), flush=True)
    print("[top8]", [(i, tok.decode([i])) for i in top], flush=True)
    out = os.path.join(OUT, f"npu_vs_ov_seq{seq}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"text": text, "ids": ids.tolist(), "real": n_real, "layers": per,
                   "logits_cos": lc, "top8": top}, f, ensure_ascii=False, indent=1)
    print("[out]", out, flush=True)


if __name__ == "__main__":
    main()

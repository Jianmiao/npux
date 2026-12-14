"""CPU 侧模拟 per-column int8 QDQ，比较不同 abs 分位裁剪对 MLP 输出的影响。"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench.p11_qwen35_9b_stream import load_layer, cfg_9b_32  # noqa: E402


def quant_sim(w, pct):
    w = w.detach().float().numpy()
    qmax = 127
    a = np.abs(w)
    amax = np.percentile(a, pct, axis=0) if pct < 100 else a.max(axis=0)
    s = np.maximum(amax / qmax, 1e-12)
    q = np.clip(np.round(w / s.reshape(1, -1)), -128, 127)
    return torch.from_numpy((q * s.reshape(1, -1)).astype(np.float32))


def quant_group(w, group):
    w = w.detach().float().numpy()
    qmax = 127
    inp, out = w.shape
    g = group
    wr = w.reshape(inp // g, g, out)
    amax = np.abs(wr).max(axis=1)  # [in/g, out]
    s = np.maximum(amax / qmax, 1e-12)
    q = np.clip(np.round(wr / s[:, None, :]), -128, 127)
    deq = (q * s[:, None, :]).reshape(inp, out)
    return torch.from_numpy(deq.astype(np.float32))


def cos(a, b):
    x, y = a.detach().float().numpy().ravel(), b.detach().float().numpy().ravel()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def main():
    torch.manual_seed(20261214)
    seq = 16
    hidden = torch.randn(1, seq, 4096) * 0.02
    attn = torch.randn(1, seq, 4096) * 0.02
    for li in [0, 3]:
        layer = load_layer(li, dtype=torch.float32)
        norm = layer.post_attention_layernorm
        mlp = layer.mlp
        ref = hidden + attn
        ref_out = ref + mlp(norm(ref))
        orig = {n: p.detach().clone() for n, p in mlp.named_parameters()}
        print(f"L{li} ref", flush=True)
        for pct in [100.0, 99.9, 99.5, 99.0]:
            for n, p in mlp.named_parameters():
                p.data.copy_(quant_sim(orig[n], pct))
            out = ref + mlp(norm(ref))
            print(f"  pct={pct:5.1f} out_cos={cos(out, ref_out):.7f}", flush=True)
        for g in [128, 64, 32]:
            for n, p in mlp.named_parameters():
                p.data.copy_(quant_group(orig[n], g))
            out = ref + mlp(norm(ref))
            print(f"  group={g:4d} out_cos={cos(out, ref_out):.7f}", flush=True)
        for n, p in mlp.named_parameters():
            p.data.copy_(orig[n])
        del layer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


if __name__ == "__main__":
    main()

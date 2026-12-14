"""真实 SDXL UNet 下行段的激活范围探针（真权重，不是人造块）。

按 checkpoint 里的键名还原 down 路径：
    conv_in → ResBlock(320) ×2 → down
            → [ResBlock(640) + SpatialTransformer] ×2 → down
            → [ResBlock(1280) + SpatialTransformer] ×2

逐算子记录 absmax，看真实激活到底有多陡、离 f16 上限（65504）还有多远。

    python bench/probe_unet_down.py --size 96 --device xpu
"""
import argparse
import collections
import math
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
PREFIX = "model.diffusion_model."
F16_MAX = 65504.0
CTX_DIM = 2048
CTX_LEN = 77


class Weights:
    """按前缀懒加载，权重常驻目标设备，不落盘。"""

    def __init__(self, dev, dtype=torch.float32):
        self.dev, self.dtype = dev, dtype
        self._f = safe_open(CKPT, framework="pt")
        self._cache = {}

    def __call__(self, name):
        if name not in self._cache:
            self._cache[name] = self._f.get_tensor(PREFIX + name).to(self.dev, self.dtype)
        return self._cache[name]

    def has(self, name):
        try:
            self._f.get_tensor(PREFIX + name)
            return True
        except Exception:
            return False


class Probe:
    def __init__(self, w, dev):
        self.w, self.dev = w, dev
        self.range = {}
        self.crest = {}

    def rec(self, name, t):
        a = float(t.abs().max()) if t.numel() else 0.0
        mean = float(t.abs().mean()) if t.numel() else 0.0
        if a > self.range.get(name, -1.0):
            self.range[name] = a
            self.crest[name] = a / mean if mean > 0 else 0.0
        return t

    def group_norm(self, x, name, groups=32, eps=1e-5):
        w = self.w(name + ".weight") if self.w.has(name + ".weight") else None
        b = self.w(name + ".bias") if self.w.has(name + ".bias") else None
        return F.group_norm(x, groups, w, b, eps)

    def layernorm(self, x, name, eps=1e-5):
        w = self.w(name + ".weight") if self.w.has(name + ".weight") else None
        b = self.w(name + ".bias") if self.w.has(name + ".bias") else None
        return F.layer_norm(x, (x.shape[-1],), w, b, eps)

    # --- ResBlock ------------------------------------------------------
    def resblock(self, x, emb, p):
        h = self.rec(p + ".in", x)
        h = self.group_norm(h, p + ".in_layers.0")
        self.rec(p + ".in_layers.0", h)
        h = F.silu(h)
        self.rec(p + ".in_silu", h)
        h = F.conv2d(h, self.w(p + ".in_layers.2.weight"), self.w(p + ".in_layers.2.bias"), padding=1)
        self.rec(p + ".in_layers.2", h)
        e = F.silu(emb)
        e = F.linear(e, self.w(p + ".emb_layers.1.weight"), self.w(p + ".emb_layers.1.bias"))
        self.rec(p + ".emb_layers.1", e)
        h = h + e[:, :, None, None]
        self.rec(p + ".plus_emb", h)
        h = self.group_norm(h, p + ".out_layers.0")
        self.rec(p + ".out_layers.0", h)
        h = F.silu(h)
        # 这条 checkpoint 的 out_layers 里插了 Dropout，卷积落在索引 3；标准布局是 2
        oi = 3 if self.w.has(p + ".out_layers.3.weight") else 2
        h = F.conv2d(h, self.w(f"{p}.out_layers.{oi}.weight"),
                     self.w(f"{p}.out_layers.{oi}.bias"), padding=1)
        self.rec(p + f".out_layers.{oi}", h)
        if self.w.has(p + ".skip_connection.weight"):
            x = F.conv2d(x, self.w(p + ".skip_connection.weight"),
                         self.w(p + ".skip_connection.bias"))
        y = (x + h)
        return self.rec(p + ".out", y)

    # --- SpatialTransformer --------------------------------------------
    def lin(self, x, name):
        """线性层，bias 缺失时按无 bias 处理（这条 checkpoint 的注意力投影没有 bias）。"""
        b = self.w(name + ".bias") if self.w.has(name + ".bias") else None
        return F.linear(x, self.w(name + ".weight"), b)

    def attn(self, x, ctx, p, heads):
        b, n, c = x.shape
        d = c // heads
        q = self.lin(x, p + ".to_q").view(b, n, heads, d).transpose(1, 2)
        k = self.lin(ctx, p + ".to_k").view(b, -1, heads, d).transpose(1, 2)
        v = self.lin(ctx, p + ".to_v").view(b, -1, heads, d).transpose(1, 2)
        self.rec(p + ".q", q)
        logits = torch.matmul(q, k.transpose(-1, -2)) * (d ** -0.5)
        self.rec(p + ".logits", logits)
        o = torch.matmul(torch.softmax(logits, dim=-1), v)
        o = o.transpose(1, 2).reshape(b, n, c)
        o = self.lin(o, p + ".to_out.0")
        return self.rec(p + ".to_out", o)

    def transformer(self, x, ctx, p, heads, layers):
        b, c, h_, w_ = x.shape
        h = self.group_norm(x, p + ".norm")
        self.rec(p + ".norm", h)
        # 这条 checkpoint 用 linear 投影（proj_in 是 Linear，不是 1x1 conv）
        h = h.flatten(2).transpose(1, 2)
        h = F.linear(h, self.w(p + ".proj_in.weight"), self.w(p + ".proj_in.bias"))
        self.rec(p + ".proj_in", h)
        for i in range(layers):
            q = f"{p}.transformer_blocks.{i}"
            h = h + self.attn(self.layernorm(h, q + ".norm1"), h, q + ".attn1", heads)
            h = h + self.attn(self.layernorm(h, q + ".norm2"), ctx, q + ".attn2", heads)
            n3 = self.layernorm(h, q + ".norm3")
            f = self.lin(n3, q + ".ff.net.0.proj")
            self.rec(q + ".ff.proj", f)
            a, g = f.chunk(2, dim=-1)
            f = a * F.gelu(g)
            self.rec(q + ".ff.geglu", f)
            h = h + self.lin(f, q + ".ff.net.2")
            self.rec(q + ".block_out", h)
        h = F.linear(h, self.w(p + ".proj_out.weight"), self.w(p + ".proj_out.bias"))
        h = h.transpose(1, 2).reshape(b, c, h_, w_)
        return self.rec(p + ".out", x + h)

    # --- 时间嵌入 ------------------------------------------------------
    def time_embed(self, t, added):
        half = 160
        exponent = -math.log(10000.0) * torch.arange(half, device=self.dev, dtype=torch.float32) / half
        emb = t.float().view(1, 1) * torch.exp(exponent).view(1, -1)
        emb = torch.cat([torch.cos(emb), torch.sin(emb)], dim=1)   # flip_sin_to_cos
        e = F.linear(emb, self.w("time_embed.0.weight"), self.w("time_embed.0.bias"))
        e = F.linear(F.silu(e), self.w("time_embed.2.weight"), self.w("time_embed.2.bias"))
        a = F.linear(added, self.w("label_emb.0.0.weight"), self.w("label_emb.0.0.bias"))
        a = F.linear(F.silu(a), self.w("label_emb.0.2.weight"), self.w("label_emb.0.2.bias"))
        e = e + a
        return self.rec("time_embed.out", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="96", help="latent 边长，或 WxH")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--t", type=float, default=800.0)
    ap.add_argument("--layers", type=int, default=2, help="每个 transformer 的层数")
    args = ap.parse_args()

    if "x" in args.size:
        w, h = (int(v) for v in args.size.split("x"))
    else:
        w = h = int(args.size)
    dev = args.device if (args.device != "xpu" or torch.xpu.is_available()) else "cpu"

    w_ = Weights(dev)
    p = Probe(w_, dev)
    torch.manual_seed(20261215)

    x = torch.randn(1, 4, h, w, device=dev) * 1.2      # 采样中的 latent
    ctx = torch.randn(1, CTX_LEN, CTX_DIM, device=dev) * 0.5   # 文本 context
    added = torch.randn(1, 2816, device=dev) * 2.0     # SDXL added_cond

    emb = p.time_embed(torch.tensor([args.t], device=dev), added)
    print(f"=== latent {w}x{h}  t={args.t}  device={dev} ===")

    hs = []
    h = F.conv2d(x, w_("input_blocks.0.0.weight"), w_("input_blocks.0.0.bias"), padding=1)
    h = p.rec("input_blocks.0.0", h)
    hs.append(h)

    plan = [(1, 320, 0), (2, 320, 0),
            (4, 640, 10), (5, 640, 10),
            (7, 1280, 20), (8, 1280, 20)]
    heads = {320: 5, 640: 10, 1280: 20}
    for idx, ch, _ in plan:
        h = p.resblock(h, emb, f"input_blocks.{idx}.0")
        if w_.has(f"input_blocks.{idx}.1.proj_in.weight"):
            h = p.transformer(h, ctx, f"input_blocks.{idx}.1", heads[ch], args.layers)
        hs.append(h)
        # 3 和 6 是下采样
        if idx in (2, 5):
            d = 3 if idx == 2 else 6
            nn = f"input_blocks.{d}.0.op"
            if w_.has(nn + ".weight"):
                h = F.conv2d(F.pad(h, (0, 1, 0, 1)), w_(nn + ".weight"), w_(nn + ".bias"), stride=2)
                h = p.rec(nn, h)
                hs.append(h)

    top = sorted(p.range.items(), key=lambda kv: -kv[1])
    print(f"  记录 {len(p.range)} 个张量，absmax 前十：")
    for k, v in top[:10]:
        flag = "  ← 超 f16" if v > F16_MAX else ""
        print(f"    {k:<34} {v:>10.3f}  峰均比 {p.crest[k]:>6.1f}{flag}")
    over = [(k, v) for k, v in p.range.items() if v > F16_MAX]
    print(f"  超 65504 的张量: {len(over)}/{len(p.range)}")
    vals = sorted(p.range.values())
    print(f"  absmax 中位数 {vals[len(vals)//2]:.2f}  最大 {vals[-1]:.2f}  "
          f"离上限还有 {F16_MAX/vals[-1]:.1f}×")
    print(f"  输出形状 {tuple(h.shape)}  absmax {float(h.abs().max()):.2f}")


if __name__ == "__main__":
    main()

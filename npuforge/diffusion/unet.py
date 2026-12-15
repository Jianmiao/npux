"""SDXL UNet 的 torch 侧实现，按「星」旗舰 checkpoint 的真实键名与通道构造。

存在的理由：要上 NPU 对拍、要切图并行，都得先有一个能跑在任意 device 上的
同一份定义。这里不做通用化，只认这一条 checkpoint 的几个反常识约定：

  1. 320 那一级没有 attention（attention 从 640 起）
  2. ResBlock 内的 norm 是 LayerNorm（不是 GroupNorm）
  3. 注意力投影不带 bias（to_q/k/v）
  4. transformer 的 proj_in/proj_out 是 Linear（use_linear_projection）
  5. ResBlock 的 out conv 落在 out_layers.3（中间夹了 Dropout）

实测通道（来自 checkpoint，不是猜的）：

    down: 320,320,↓,320→640,640,↓,640→1280,1280
    up:   2560→1280, 2560→1280, 1920→1280+↑, 1920→640, 1280→640,
          960→640+↑, 960→320, 640→320, 640→320

torch 的 GroupNorm 会被 ONNX 拆成 InstanceNorm + 动态 Reshape，静态图上必炸，
所以这里统一用 StaticGN（Python 整数 reshape）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EMB = 1280
CTX_DIM = 2048
ADM = 2816


class StaticGN(nn.Module):
    """GroupNorm 的静态写法：不走 torch 的动态 reshape。"""

    def __init__(self, ch, groups=32, eps=1e-5):
        super().__init__()
        self.g, self.eps = groups, eps
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))

    def forward(self, x):
        b, c, h, w = (int(v) for v in x.shape)
        y = x.reshape(b, self.g, c // self.g * h * w)
        y = (y - y.mean(-1, keepdim=True)) / torch.sqrt(y.var(-1, keepdim=True) + self.eps)
        y = y.reshape(b, c, h, w)
        return y * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, ci, co, emb=EMB, groups=32):
        super().__init__()
        self.n1 = StaticGN(ci, groups)
        self.c1 = nn.Conv2d(ci, co, 3, padding=1)
        self.emb = nn.Linear(emb, co)
        self.n2 = StaticGN(co, groups)
        self.c2 = nn.Conv2d(co, co, 3, padding=1)
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else None

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return (self.skip(x) if self.skip is not None else x) + h


class Attn(nn.Module):
    """mode="div" 时，key 长度 > 512 走「算后除」写法（长行精度，见文档十四节）。"""

    def __init__(self, dim, ctx_dim, heads, mode="prenorm"):
        super().__init__()
        self.h, self.d = heads, dim // heads
        self.mode = mode
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(ctx_dim, dim, bias=False)
        self.v = nn.Linear(ctx_dim, dim, bias=False)
        self.o = nn.Linear(dim, dim)

    def forward(self, x, ctx):
        b, n, c = (int(v) for v in x.shape)
        keys = int(ctx.shape[1])
        q = self.q(x).view(b, n, self.h, self.d).transpose(1, 2)
        k = self.k(ctx).view(b, keys, self.h, self.d).transpose(1, 2)
        v = self.v(ctx).view(b, keys, self.h, self.d).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-1, -2)) * (self.d ** -0.5)
        if self.mode == "div" and keys > 512:
            p = torch.exp(logits - logits.max(dim=-1, keepdim=True).values)
            o = torch.matmul(p, v) / p.sum(dim=-1, keepdim=True)
        else:
            o = torch.matmul(torch.softmax(logits, dim=-1), v)
        return self.o(o.transpose(1, 2).reshape(b, n, c))


class BasicBlock(nn.Module):
    def __init__(self, dim, ctx_dim, heads, mode="prenorm"):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, eps=1e-5)
        self.a1 = Attn(dim, dim, heads, mode)
        self.n2 = nn.LayerNorm(dim, eps=1e-5)
        self.a2 = Attn(dim, ctx_dim, heads)
        self.n3 = nn.LayerNorm(dim, eps=1e-5)
        self.proj = nn.Linear(dim, dim * 8)
        self.ff = nn.Linear(dim * 4, dim)

    def forward(self, x, ctx):
        h = self.n1(x)
        x = x + self.a1(h, h)      # self-attn 的 q/k/v 都来自归一化后的 n1(x)
        x = x + self.a2(self.n2(x), ctx)
        h = self.proj(self.n3(x))
        a, g = h.chunk(2, dim=-1)
        return x + self.ff(a * F.gelu(g))


class SpatialTransformer(nn.Module):
    def __init__(self, dim, ctx_dim, heads, layers=2, mode="prenorm"):
        super().__init__()
        self.norm = StaticGN(dim, 32)
        self.pin = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([BasicBlock(dim, ctx_dim, heads, mode) for _ in range(layers)])
        self.pout = nn.Linear(dim, dim)

    def forward(self, x, ctx):
        b, c, hh, ww = (int(v) for v in x.shape)
        h = self.pin(self.norm(x).flatten(2).transpose(1, 2))
        for blk in self.blocks:
            h = blk(h, ctx)
        h = self.pout(h).transpose(1, 2).reshape(b, c, hh, ww)
        return x + h


class Downsample(nn.Module):
    """ComfyUI：conv 3x3 stride2 padding=1（对称补零），不是「右下补边 + 无 pad」。"""

    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class DownBlock(nn.Module):
    def __init__(self, ci, co, downsample=False, heads=0, layers=2, mode="prenorm"):
        super().__init__()
        self.res = ResBlock(ci, co)
        self.tr = SpatialTransformer(co, CTX_DIM, heads, layers, mode=mode) if heads else None
        self.down = Downsample(co) if downsample else None

    def forward(self, x, emb, ctx):
        h = self.tr(self.res(x, emb), ctx) if self.tr is not None else self.res(x, emb)
        return self.down(h) if self.down is not None else h


class UpBlock(nn.Module):
    def __init__(self, ci, co, heads=0, layers=2, upsample=False, mode="prenorm"):
        super().__init__()
        self.res = ResBlock(ci, co)
        self.tr = SpatialTransformer(co, CTX_DIM, heads, layers, mode=mode) if heads else None
        self.up = Upsample(co) if upsample else None

    def forward(self, x, emb, ctx, skip):
        h = self.res(torch.cat([x, skip], 1), emb)
        if self.tr is not None:
            h = self.tr(h, ctx)
        return self.up(h) if self.up is not None else h


def timestep_embedding(t, dim=320, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimestepEmb(nn.Module):
    def __init__(self):
        super().__init__()
        self.l0 = nn.Linear(320, EMB)
        self.l2 = nn.Linear(EMB, EMB)

    def forward(self, t):
        return self.l2(F.silu(self.l0(timestep_embedding(t))))


class LabelEmb(nn.Module):
    def __init__(self):
        super().__init__()
        self.l0 = nn.Linear(ADM, EMB)
        self.l2 = nn.Linear(EMB, EMB)

    def forward(self, y):
        return self.l2(F.silu(self.l0(y)))


def _up_specs():
    """(ci, co, heads, layers, upsample)，与 checkpoint 的 output_blocks 0..8 一一对应。

    注意：1280 那一级的 transformer 是 10 层，640 是 2 层，320 没有 attention。
    """
    return [
        (2560, 1280, 20, 10, False),
        (2560, 1280, 20, 10, False),
        (1920, 1280, 20, 10, True),
        (1920, 640, 10, 2, False),
        (1280, 640, 10, 2, False),
        (960, 640, 10, 2, True),
        (960, 320, 0, 2, False),
        (640, 320, 0, 2, False),
        (640, 320, 0, 2, False),
    ]


class SDXLUNet(nn.Module):
    """整条 UNet。head / middle / tail 可分开调用，方便分段上 NPU。"""

    def __init__(self, mode="prenorm"):
        super().__init__()
        self.mode = mode
        self.conv_in = nn.Conv2d(4, 320, 3, padding=1)
        self.time_embed = TimestepEmb()
        self.label_emb = LabelEmb()

        self.in_blocks = nn.ModuleList([
            DownBlock(320, 320),
            DownBlock(320, 320),
            Downsample(320),
            DownBlock(320, 640, heads=10, mode=mode),
            DownBlock(640, 640, heads=10, mode=mode),
            Downsample(640),
            DownBlock(640, 1280, heads=20, layers=10, mode=mode),
            DownBlock(1280, 1280, heads=20, layers=10, mode=mode),
        ])

        self.mid = nn.ModuleList([
            ResBlock(1280, 1280),
            SpatialTransformer(1280, CTX_DIM, 20, layers=10, mode=mode),
            ResBlock(1280, 1280),
        ])

        self.out_blocks = nn.ModuleList([UpBlock(*s, mode=mode) for s in _up_specs()])
        self.n_out = StaticGN(320, 32)
        self.conv_out = nn.Conv2d(320, 4, 3, padding=1)

    def head(self, x, emb, ctx):
        hs = [self.conv_in(x)]
        for blk in self.in_blocks:
            h = blk(hs[-1]) if isinstance(blk, Downsample) else blk(hs[-1], emb, ctx)
            hs.append(h)
        return hs

    def middle(self, h, emb, ctx):
        h = self.mid[0](h, emb)
        h = self.mid[1](h, ctx)
        return self.mid[2](h, emb)

    def tail(self, h, emb, ctx, skips):
        """skips 是 head 输出的倒序（共 9 个）。"""
        for blk, s in zip(self.out_blocks, skips):
            h = blk(h, emb, ctx, s)
        return self.conv_out(F.silu(self.n_out(h)))

    def encode_cond(self, t, y):
        return self.time_embed(t) + self.label_emb(y)

    def forward(self, x, t, ctx, y):
        emb = self.encode_cond(t, y)
        hs = self.head(x, emb, ctx)          # 9 个 skip，含 conv_in 的输出
        h = self.middle(hs[-1], emb, ctx)    # middle 不吃 skip，直接接最后一个
        return self.tail(h, emb, ctx, list(reversed(hs)))


# --- 权重装载（按这条 checkpoint 的键名） ---

def _res(g, pre):
    r = ResBlock(1, 1) if False else None
    return None


def _load_res(res, g, pre):
    res.n1.weight.data, res.n1.bias.data = g(pre + "in_layers.0.weight"), g(pre + "in_layers.0.bias")
    res.c1.weight.data, res.c1.bias.data = g(pre + "in_layers.2.weight"), g(pre + "in_layers.2.bias")
    res.emb.weight.data, res.emb.bias.data = g(pre + "emb_layers.1.weight"), g(pre + "emb_layers.1.bias")
    res.n2.weight.data, res.n2.bias.data = g(pre + "out_layers.0.weight"), g(pre + "out_layers.0.bias")
    res.c2.weight.data, res.c2.bias.data = g(pre + "out_layers.3.weight"), g(pre + "out_layers.3.bias")
    if res.skip is not None:
        res.skip.weight.data, res.skip.bias.data = g(pre + "skip_connection.weight"), g(pre + "skip_connection.bias")


def _load_tr(tr, g, pre):
    tr.norm.weight.data, tr.norm.bias.data = g(pre + "norm.weight"), g(pre + "norm.bias")
    tr.pin.weight.data, tr.pin.bias.data = g(pre + "proj_in.weight"), g(pre + "proj_in.bias")
    tr.pout.weight.data, tr.pout.bias.data = g(pre + "proj_out.weight"), g(pre + "proj_out.bias")
    for i, b in enumerate(tr.blocks):
        q = f"{pre}transformer_blocks.{i}."
        for nm, key in (("n1", "norm1"), ("n2", "norm2"), ("n3", "norm3")):
            getattr(b, nm).weight.data, getattr(b, nm).bias.data = g(q + key + ".weight"), g(q + key + ".bias")
        for an in ("a1", "a2"):
            a = getattr(b, an)
            src = "attn1." if an == "a1" else "attn2."
            a.q.weight.data = g(q + src + "to_q.weight")
            a.k.weight.data = g(q + src + "to_k.weight")
            a.v.weight.data = g(q + src + "to_v.weight")
            a.o.weight.data, a.o.bias.data = g(q + src + "to_out.0.weight"), g(q + src + "to_out.0.bias")
        b.proj.weight.data, b.proj.bias.data = g(q + "ff.net.0.proj.weight"), g(q + "ff.net.0.proj.bias")
        b.ff.weight.data, b.ff.bias.data = g(q + "ff.net.2.weight"), g(q + "ff.net.2.bias")


def load_sdxl_unet(f, prefix="model.diffusion_model.", mode="prenorm"):
    """f 是已打开的 safetensors 句柄；只用它取需要的键，不整份读进内存。"""
    def g(n):
        return f.get_tensor(prefix + n).float()

    m = SDXLUNet(mode=mode)
    m.conv_in.weight.data, m.conv_in.bias.data = g("input_blocks.0.0.weight"), g("input_blocks.0.0.bias")
    m.time_embed.l0.weight.data, m.time_embed.l0.bias.data = g("time_embed.0.weight"), g("time_embed.0.bias")
    m.time_embed.l2.weight.data, m.time_embed.l2.bias.data = g("time_embed.2.weight"), g("time_embed.2.bias")
    m.label_emb.l0.weight.data, m.label_emb.l0.bias.data = g("label_emb.0.0.weight"), g("label_emb.0.0.bias")
    m.label_emb.l2.weight.data, m.label_emb.l2.bias.data = g("label_emb.0.2.weight"), g("label_emb.0.2.bias")

    for i, blk in enumerate(m.in_blocks):
        pre = f"input_blocks.{i + 1}."
        if isinstance(blk, Downsample):
            blk.op.weight.data, blk.op.bias.data = g(pre + "0.op.weight"), g(pre + "0.op.bias")
            continue
        _load_res(blk.res, g, pre + "0.")
        if blk.tr is not None:
            _load_tr(blk.tr, g, pre + "1.")

    _load_res(m.mid[0], g, "middle_block.0.")
    _load_tr(m.mid[1], g, "middle_block.1.")
    _load_res(m.mid[2], g, "middle_block.2.")

    for i, blk in enumerate(m.out_blocks):
        pre = f"output_blocks.{i}."
        _load_res(blk.res, g, pre + "0.")
        if blk.tr is not None:
            _load_tr(blk.tr, g, pre + "1.")
        if blk.up is not None:
            blk.up.conv.weight.data, blk.up.conv.bias.data = g(pre + "2.conv.weight"), g(pre + "2.conv.bias")

    m.n_out.weight.data, m.n_out.bias.data = g("out.0.weight"), g("out.0.bias")
    m.conv_out.weight.data, m.conv_out.bias.data = g("out.2.weight"), g("out.2.bias")
    return m.eval()


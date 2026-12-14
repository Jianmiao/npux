"""整个 down level 送 NPU：ResBlock + SpatialTransformer + 下采样。

比单块更接近真实负载——注意力（softmax）第一次进 NPU 图。

    python bench/probe_unet_level.py --level 4 --ch 640 --heads 10 --size 32
"""
import argparse
import io
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, "E:/Intel NPU推理后端自建")

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
PREFIX = "model.diffusion_model."


class StaticGN(nn.Module):
    """静态 GroupNorm：把 NCHW 用 Python 整数 reshape，导出的 Reshape 目标是常量。

    torch 自带的 GroupNorm 会导出成 InstanceNorm + 动态 Reshape（目标来自 Shape 链），
    静态图里那条链推不出目标形状，vpux 会判成零尺寸。这里用具体整数绕开。
    """

    def __init__(self, ch, groups=32, eps=1e-5):
        super().__init__()
        self.g, self.eps = groups, eps
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))

    def forward(self, x):
        n, c, h, w = (int(v) for v in x.shape)
        y = x.reshape(n, self.g, (c // self.g) * h * w)
        m = y.mean(dim=2, keepdim=True)
        v = (y - m).pow(2).mean(dim=2, keepdim=True)
        y = (y - m) / torch.sqrt(v + self.eps)
        y = y.reshape(n, c, h, w)
        return y * self.weight.view(1, c, 1, 1) + self.bias.view(1, c, 1, 1)

class ResBlock(nn.Module):
    def __init__(self, ci, co, groups=32):
        super().__init__()
        self.n1 = StaticGN(ci, groups)
        self.c1 = nn.Conv2d(ci, co, 3, padding=1)
        self.emb = nn.Linear(1280, co)
        self.n2 = StaticGN(co, groups)
        self.c2 = nn.Conv2d(co, co, 3, padding=1)
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else None

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return (self.skip(x) if self.skip is not None else x) + h


ATTN_SCALE = 1.0
ATTN_MODE = "prenorm"


class Attn(nn.Module):
    def __init__(self, dim, ctx_dim, heads):
        super().__init__()
        self.h, self.d = heads, dim // heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(ctx_dim, dim, bias=False)
        self.v = nn.Linear(ctx_dim, dim, bias=False)
        self.o = nn.Linear(dim, dim)

    def forward(self, x, ctx):
        b, n, c = (int(v) for v in x.shape)
        q = self.q(x).view(b, n, self.h, self.d).transpose(1, 2)
        k = self.k(ctx).view(b, -1, self.h, self.d).transpose(1, 2)
        v = self.v(ctx).view(b, -1, self.h, self.d).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-1, -2)) * (self.d ** -0.5)
        if ATTN_MODE == "div":
            # 不预先归一化：p 保持在 [0,1]，把 1/sum 挪到 matmul 之后只除一次
            p = torch.exp(logits - logits.max(dim=-1, keepdim=True).values)
            o = torch.matmul(p, v) / p.sum(dim=-1, keepdim=True)
            return self.o(o.transpose(1, 2).reshape(b, n, c))
        p = torch.softmax(logits, dim=-1)
        if ATTN_SCALE != 1.0:
            # 概率量级 1/N，长序列下会掉进 f16 非规格化区；
            # 乘 2^k 只是搬指数（f16/f32 上都精确），乘完再除回来
            o = torch.matmul(p * ATTN_SCALE, v) / ATTN_SCALE
        else:
            o = torch.matmul(p, v)
        return self.o(o.transpose(1, 2).reshape(b, n, c))


class BasicBlock(nn.Module):
    def __init__(self, dim, ctx_dim, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, eps=1e-5)
        self.a1 = Attn(dim, dim, heads)
        self.n2 = nn.LayerNorm(dim, eps=1e-5)
        self.a2 = Attn(dim, ctx_dim, heads)
        self.n3 = nn.LayerNorm(dim, eps=1e-5)
        self.proj = nn.Linear(dim, dim * 8)
        self.ff = nn.Linear(dim * 4, dim)

    def forward(self, x, ctx):
        x = x + self.a1(self.n1(x), x)
        x = x + self.a2(self.n2(x), ctx)
        h = self.proj(self.n3(x))
        a, g = h.chunk(2, dim=-1)
        return x + self.ff(a * F.gelu(g))


class SpatialTransformer(nn.Module):
    def __init__(self, dim, ctx_dim, heads, layers=2, groups=32):
        super().__init__()
        self.norm = StaticGN(dim, groups, 1e-6)
        self.pin = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([BasicBlock(dim, ctx_dim, heads) for _ in range(layers)])
        self.pout = nn.Linear(dim, dim)

    def forward(self, x, ctx):
        b, c, hh, ww = (int(v) for v in x.shape)
        h = self.pin(self.norm(x).flatten(2).transpose(1, 2))
        for blk in self.blocks:
            h = blk(h, ctx)
        h = self.pout(h).transpose(1, 2).reshape(b, c, hh, ww)
        return x + h


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2)

    def forward(self, x):
        return self.op(F.pad(x, (0, 1, 0, 1)))


class Level(nn.Module):
    def __init__(self, ci, co, ctx_dim, heads, layers, down):
        super().__init__()
        self.res = ResBlock(ci, co)
        self.tr = SpatialTransformer(co, ctx_dim, heads, layers)
        self.down = Downsample(co) if down else None

    def forward(self, x, emb, ctx):
        h = self.tr(self.res(x, emb), ctx)
        return self.down(h) if self.down is not None else h


class ResOnly(nn.Module):
    def __init__(self, lv):
        super().__init__()
        self.lv = lv

    def forward(self, x, emb):
        return self.lv.res(x, emb)


class TrOnly(nn.Module):
    def __init__(self, lv):
        super().__init__()
        self.lv = lv

    def forward(self, x, ctx):
        return self.lv.tr(x, ctx)


class DownOnly(nn.Module):
    def __init__(self, lv):
        super().__init__()
        self.lv = lv

    def forward(self, x):
        return self.lv.down(x)


class GnPin(nn.Module):
    """transformer 入口的 GroupNorm + proj_in + proj_out。"""

    def __init__(self, lv):
        super().__init__()
        self.tr = lv.tr

    def forward(self, x):
        b, c, hh, ww = (int(v) for v in x.shape)
        h = self.tr.pin(self.tr.norm(x).flatten(2).transpose(1, 2))
        return self.tr.pout(h).transpose(1, 2).reshape(b, c, hh, ww)


class A1(nn.Module):
    """self-attention 支路（含前置 LayerNorm 与残差）。"""

    def __init__(self, blk):
        super().__init__()
        self.b = blk

    def forward(self, x):
        return x + self.b.a1(self.b.n1(x), x)


class A2(nn.Module):
    """cross-attention 支路。"""

    def __init__(self, blk):
        super().__init__()
        self.b = blk

    def forward(self, x, ctx):
        return x + self.b.a2(self.b.n2(x), ctx)


class Ffn(nn.Module):
    """GeGLU 前馈支路。"""

    def __init__(self, blk):
        super().__init__()
        self.b = blk

    def forward(self, x):
        h = self.b.proj(self.b.n3(x))
        a, g = h.chunk(2, dim=-1)
        return x + self.b.ff(a * F.gelu(g))


def build_part(level_module, part):
    """返回 (模块, 输入元组, 输入名)。part 用于逐段定位精度。"""
    lv = level_module
    blk = lv.tr.blocks[0]
    if part == "res":
        return ResOnly(lv), "emb"
    if part == "tr":
        return TrOnly(lv), "ctx"
    if part == "down":
        return DownOnly(lv), None
    if part == "gn":
        return GnPin(lv), None
    if part == "a1":
        return A1(blk), None
    if part == "a2":
        return A2(blk), "ctx"
    if part == "ffn":
        return Ffn(blk), None
    return lv, "full"


def _g(f, name):
    k = PREFIX + name
    if k not in f.keys():
        return None
    return f.get_tensor(k).float()


def load_level(f, idx, ci, co, heads, layers, down) -> Level:
    m = Level(ci, co, 2048, heads, layers, down)
    p = f"input_blocks.{idx}.0."
    m.res.n1.weight.data, m.res.n1.bias.data = _g(f, p + "in_layers.0.weight"), _g(f, p + "in_layers.0.bias")
    m.res.c1.weight.data, m.res.c1.bias.data = _g(f, p + "in_layers.2.weight"), _g(f, p + "in_layers.2.bias")
    m.res.emb.weight.data, m.res.emb.bias.data = _g(f, p + "emb_layers.1.weight"), _g(f, p + "emb_layers.1.bias")
    m.res.n2.weight.data, m.res.n2.bias.data = _g(f, p + "out_layers.0.weight"), _g(f, p + "out_layers.0.bias")
    oi = 3 if _g(f, p + "out_layers.3.weight") is not None else 2
    m.res.c2.weight.data, m.res.c2.bias.data = _g(f, f"{p}out_layers.{oi}.weight"), _g(f, f"{p}out_layers.{oi}.bias")
    if m.res.skip is not None:
        m.res.skip.weight.data, m.res.skip.bias.data = _g(f, p + "skip_connection.weight"), _g(f, p + "skip_connection.bias")

    t = f"input_blocks.{idx}.1."
    m.tr.norm.weight.data, m.tr.norm.bias.data = _g(f, t + "norm.weight"), _g(f, t + "norm.bias")
    m.tr.pin.weight.data, m.tr.pin.bias.data = _g(f, t + "proj_in.weight"), _g(f, t + "proj_in.bias")
    m.tr.pout.weight.data, m.tr.pout.bias.data = _g(f, t + "proj_out.weight"), _g(f, t + "proj_out.bias")
    for i, blk in enumerate(m.tr.blocks):
        q = f"{t}transformer_blocks.{i}."
        for nm in ("n1", "n2", "n3"):
            key = "norm" + nm[1:]
            blk.__getattr__(nm).weight.data = _g(f, q + f"{key}.weight")
            blk.__getattr__(nm).bias.data = _g(f, q + f"{key}.bias")
        blk.a1.q.weight.data = _g(f, q + "attn1.to_q.weight")
        blk.a1.k.weight.data = _g(f, q + "attn1.to_k.weight")
        blk.a1.v.weight.data = _g(f, q + "attn1.to_v.weight")
        blk.a1.o.weight.data, blk.a1.o.bias.data = _g(f, q + "attn1.to_out.0.weight"), _g(f, q + "attn1.to_out.0.bias")
        blk.a2.q.weight.data = _g(f, q + "attn2.to_q.weight")
        blk.a2.k.weight.data = _g(f, q + "attn2.to_k.weight")
        blk.a2.v.weight.data = _g(f, q + "attn2.to_v.weight")
        blk.a2.o.weight.data, blk.a2.o.bias.data = _g(f, q + "attn2.to_out.0.weight"), _g(f, q + "attn2.to_out.0.bias")
        blk.proj.weight.data, blk.proj.bias.data = _g(f, q + "ff.net.0.proj.weight"), _g(f, q + "ff.net.0.proj.bias")
        blk.ff.weight.data, blk.ff.bias.data = _g(f, q + "ff.net.2.weight"), _g(f, q + "ff.net.2.bias")

    if down:
        down_idx = {1: 3, 2: 3, 4: 6, 5: 6, 7: 9, 8: 9}[idx]
        d = f"input_blocks.{down_idx}.0.op."
        m.down.op.weight.data, m.down.op.bias.data = _g(f, d + "weight"), _g(f, d + "bias")
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--ch-in", type=int, default=320)
    ap.add_argument("--ch", type=int, default=640)
    ap.add_argument("--heads", type=int, default=10)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--no-down", action="store_true")
    ap.add_argument("--part", choices=["full", "res", "tr", "down", "gn", "a1", "a2", "ffn"], default="full",
                    help="只跑其中一段，用来逐段定位精度")
    ap.add_argument('--attn-mode', choices=['prenorm', 'div'], default='prenorm')
    ap.add_argument('--attn-scale', type=float, default=0.0, help='softmax 概率的放大 2^k 的 k')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    global ATTN_SCALE, ATTN_MODE
    ATTN_MODE = args.attn_mode
    if args.attn_scale:
        ATTN_SCALE = 2.0 ** args.attn_scale
        print(f"attention 概率放大 2^{args.attn_scale:g} = {ATTN_SCALE:g}")
    dev = args.device if (args.device != "xpu" or torch.xpu.is_available()) else "cpu"
    with safe_open(CKPT, framework="pt") as f:
        m = load_level(f, args.level, args.ch_in, args.ch, args.heads, args.layers, not args.no_down).to(dev)

    torch.manual_seed(0)
    ci = args.ch_in if args.part in ("full", "res") else args.ch
    if args.part in ("a1", "a2", "ffn"):   # 这几个吃 token 布局 (1, N, C)
        x = torch.randn(1, args.size * args.size, ci, device=dev)
    else:
        x = torch.randn(1, ci, args.size, args.size, device=dev)
    emb = torch.randn(1, 1280, device=dev) * 2
    ctx = torch.randn(1, 77, 2048, device=dev) * 0.5

    net, extra = build_part(m, args.part)
    if extra == "full":
        inputs, inames = (x, emb, ctx), ["x", "emb", "ctx"]
    elif extra == "emb":
        inputs, inames = (x, emb), ["x", "emb"]
    elif extra == "ctx":
        inputs, inames = (x, ctx), ["x", "ctx"]
    else:
        inputs, inames = (x,), ["x"]

    with torch.no_grad():
        ref = net(*inputs)
    print(f"[{args.part}] torch 输出 {tuple(ref.shape)}  absmax {float(ref.abs().max()):.3f}")

    buf = io.BytesIO()
    t0 = time.perf_counter()
    torch.onnx.export(net, inputs, buf, input_names=inames,
                      output_names=["y"], opset_version=17, do_constant_folding=True, dynamo=False)
    print(f"ONNX {len(buf.getvalue())/1024/1024:.1f} MB  导出 {time.perf_counter()-t0:.2f}s（内存内）")

    import onnx
    from npuforge.backends.npu import NpuBackend
    from npuforge.frontend.onnx_frontend import OnnxFrontend

    graph = OnnxFrontend().load_proto(onnx.load_from_string(buf.getvalue()), name=f"level{args.level}")
    ops = Counter(o.type for o in graph.ops)
    print(f"IR 节点 {len(graph.ops)}：{dict(ops)}")

    be = NpuBackend()
    if not be.available():
        print("NPU 不可用")
        return
    t0 = time.perf_counter()
    comp = be.compile(graph)
    print(f"编译 {time.perf_counter()-t0:.1f}s")

    feeds = {nm: t.detach().cpu().numpy().astype(np.float32) for nm, t in zip(inames, inputs)}
    comp.run(feeds)
    t0 = time.perf_counter()
    for _ in range(5):
        out = comp.run(feeds)
    ms = (time.perf_counter() - t0) / 5 * 1000
    y = torch.from_numpy(np.asarray(out["y"])).to(dev).float()
    d = (y - ref).abs()
    print(f"NPU {tuple(y.shape)} absmax {float(y.abs().max()):.3f}  "
          f"最大误差 {float(d.max()):.4e} 相对 {float(d.max())/float(ref.abs().max()):.3e}  {ms:.1f} ms")
    comp.close()


if __name__ == "__main__":
    main()








"""段级并行编译：结构从 checkpoint 的键名反推，权重由每个 worker 自己 mmap 读。

为什么不复用父进程里的整条模型：
  * 整条 SDXL UNet 是 2.567B 参数，f32 常驻就是 10.3 GB，8 个 worker 各拷一份必爆；
  * 把 800 MB 的段权重 pickle 过去，序列化开销比编译本身还大。

所以每个 worker 只做两件事：按段名从 safetensors 里 mmap 出这一段要的键，
就地造出对应子模块（随机初始化，立刻被真权重覆盖），编成 blob 回传。
父进程只持结构表 + 回来的 blob，全程不持权重。
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import torch
import torch.nn as nn

from .segments import compile_segment
from .unet import CTX_DIM, Downsample, ResBlock, SpatialTransformer, StaticGN, Upsample, _load_res, _load_tr

PREFIX = "model.diffusion_model."


def shape(f, key):
    return tuple(f.get_slice(key).get_shape())


def scan(f, prefix=PREFIX):
    """[(名字, kind, 前缀, 输入通道, 空间 level, 输出通道, 输入名, 是否产出 skip)]。"""
    ks = set(f.keys())

    def has(k):
        return (prefix + k) in ks

    segs = [("conv_in", "conv_in", f"{prefix}input_blocks.0.0.", 4, 0, 320, ["x"], True, 4)]
    lvl, ch = 0, 320

    def res_ci(pre):
        return shape(f, pre + "in_layers.2.weight")[1]

    def res_co(pre):
        return shape(f, pre + "in_layers.2.weight")[0]

    i = 1
    while has(f"input_blocks.{i}.0.op.weight") or has(f"input_blocks.{i}.0.in_layers.0.weight"):
        pre = f"{prefix}input_blocks.{i}."
        if has(f"input_blocks.{i}.0.op.weight"):
            segs.append((f"in{i}_down", "down", pre + "0.", ch, lvl, ch, ["x"], True, ch))
            lvl += 1
            i += 1
            continue
        ci, co = res_ci(pre + "0."), res_co(pre + "0.")
        has_tr = has(f"input_blocks.{i}.1.proj_in.weight")
        segs.append((f"in{i}_res", "res", pre + "0.", ci, lvl, co, ["x", "emb"], not has_tr, ci))
        if has_tr:
            segs.append((f"in{i}_tr", "tr", pre + "1.", co, lvl, co, ["x", "ctx"], True, co))
        ch = co
        i += 1

    segs.append(("mid", "mid", f"{prefix}middle_block.", 1280, lvl, 1280, ["x", "emb", "ctx"], False, 1280))
    prev_co = 1280

    i = 0
    while has(f"output_blocks.{i}.0.in_layers.0.weight"):
        pre = f"{prefix}output_blocks.{i}."
        ci, co = res_ci(pre + "0."), res_co(pre + "0.")
        segs.append((f"out{i}", "up", pre, ci, lvl, co, ["x", "skip", "emb", "ctx"], False, prev_co))
        prev_co = co
        if has(f"output_blocks.{i}.2.conv.weight"):
            lvl -= 1
        i += 1

    segs.append(("out", "out", f"{prefix}out.", 320, 0, 4, ["x"], False, 320))
    return segs


def _heads(dim):
    # SDXL 全部是 64 维一头：1280→20、640→10
    return dim // 64


def _depth(f, pre):
    n = 0
    while n < 64:
        try:
            f.get_slice(pre + f"transformer_blocks.{n}.norm1.weight")
            n += 1
        except Exception:
            break
    return n


class UpSeg(nn.Module):
    def __init__(self, res, tr, up):
        super().__init__()
        self.res, self.tr, self.up = res, tr, up

    def forward(self, x, skip, emb, ctx):
        h = self.res(torch.cat([x, skip], 1), emb)
        if self.tr is not None:
            h = self.tr(h, ctx)
        return self.up(h) if self.up is not None else h


class MidSeg(nn.Module):
    def __init__(self, res0, tr, res1):
        super().__init__()
        self.res0, self.tr, self.res1 = res0, tr, res1

    def forward(self, x, emb, ctx):
        h = self.res1(self.tr(self.res0(x, emb), ctx), emb)
        return h


class OutSeg(nn.Module):
    def __init__(self, gn, conv):
        super().__init__()
        self.gn, self.conv = gn, conv

    def forward(self, x):
        import torch.nn.functional as F
        return self.conv(F.silu(self.gn(x)))


def build(f, seg):
    """worker 内：造模块 + 装权重。返回 (module, inames)。"""
    _name, kind, pre, ci, _lvl, co, inames, _emit, _xch = seg
    g = lambda n: f.get_tensor(pre + n).float()  # noqa: E731

    if kind == "conv_in":
        m = nn.Conv2d(4, 320, 3, padding=1)
        m.weight.data, m.bias.data = g("weight"), g("bias")
        return m, inames

    if kind == "res":
        m = ResBlock(ci, co)
        _load_res(m, g, "")
        return m, inames

    if kind == "tr":
        dim = co
        m = SpatialTransformer(dim, CTX_DIM, _heads(dim), _depth(f, pre))
        _load_tr(m, g, "")
        return m, inames

    if kind == "down":
        m = Downsample(ci)
        m.op.weight.data, m.op.bias.data = g("op.weight"), g("op.bias")
        return m, inames

    if kind == "mid":
        res0 = ResBlock(1280, 1280)
        _load_res(res0, g, "0.")
        tr = SpatialTransformer(1280, CTX_DIM, 20, _depth(f, pre + "1."))
        _load_tr(tr, g, "1.")
        res1 = ResBlock(1280, 1280)
        _load_res(res1, g, "2.")
        return MidSeg(res0, tr, res1), inames

    if kind == "up":
        res = ResBlock(ci, co)
        _load_res(res, g, "0.")
        tr = None
        try:
            f.get_slice(pre + "1.proj_in.weight")
            tr = SpatialTransformer(co, CTX_DIM, _heads(co), _depth(f, pre + "1."))
            _load_tr(tr, g, "1.")
        except Exception:
            tr = None
        up = None
        try:
            f.get_slice(pre + "2.conv.weight")
            up = Upsample(co)
            up.conv.weight.data = g("2.conv.weight")
            up.conv.bias.data = g("2.conv.bias")
        except Exception:
            up = None
        return UpSeg(res, tr, up), inames

    if kind == "out":
        gn = StaticGN(320, 32)
        gn.weight.data, gn.bias.data = g("0.weight"), g("0.bias")
        conv = nn.Conv2d(320, 4, 3, padding=1)
        conv.weight.data, conv.bias.data = g("2.weight"), g("2.bias")
        return OutSeg(gn, conv), inames

    raise ValueError(kind)


def make_samples(inames, seg, latent):
    from .segments import seg_samples
    _n, _k, _p, ci, lvl, co, _i, _e, xch = seg
    return seg_samples(inames, ci, lvl, co, xch, latent)


def _job(task):
    ckpt, seg, latent, dtype = task
    from safetensors import safe_open

    with safe_open(ckpt, framework="pt") as f:
        mod, inames = build(f, seg)
    mod.eval()
    blob, onnx_bytes = compile_segment(mod, inames, make_samples(inames, seg, latent), dtype)
    return seg[0], blob, onnx_bytes


def _cost(seg):
    kind, ci = seg[1], seg[3]
    return {"tr": 3000, "mid": 3000, "up": ci * 2, "res": ci, "down": 10}.get(kind, 1)


def compile_parallel(ckpt, segs, latent, dtype="float16", workers=4, log=print):
    """按段并行编译：大的先发，返回 ({名字: blob}, 记录, 墙钟秒)。"""
    order = sorted(segs, key=_cost, reverse=True)
    t0 = time.perf_counter()
    blobs, report = {}, []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [(ex.submit(_job, (ckpt, seg, latent, dtype)), seg[0]) for seg in order]
        for fut, name in futs:
            n, blob, onnx_bytes = fut.result()
            blobs[n] = blob
            report.append({"name": n, "onnx_mb": onnx_bytes / 2**20, "blob_mb": len(blob) / 2**20})
            log(f"  {n:<10} ONNX {onnx_bytes/2**20:7.1f} MB  blob {len(blob)/2**20:6.0f} MB  "
                f"累计 {time.perf_counter()-t0:5.1f}s")
    return blobs, report, time.perf_counter() - t0
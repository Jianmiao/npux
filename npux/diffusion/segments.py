"""把 SDXL UNet 切成段，逐段编成 NPU blob 并常驻内存。

为什么按段而不是整图：
  * 整图 ONNX 约 5 GB（f16 权重），一次编不出来，也超出单个 blob 的实用体积；
  * 段是并行的最小单位——NPU/GPU 切图、blob 复用、失败隔离都靠它。

每段的输入形状不是猜的：通道从模块自己的 conv 读，空间尺寸靠一个随 in/out
顺序推进的 level 计数推（每过一次下采样 +1，每过一次上采样 -1）。

up 段的通道是这里最容易错的一处，记清楚：
  x 是**上一段的输出**（prev_co），skip 是 ci - prev_co，二者拼起来才是 ci。
  按 co 或 ci-co 去填都会把 x 和 skip 喂反，端口形状对不上。
"""

from __future__ import annotations

import io
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..frontend.ir_export import export_ir
from ..frontend.onnx_frontend import OnnxFrontend


class _ConvIn(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.c = m.conv_in

    def forward(self, x):
        return self.c(x)


class _Res(nn.Module):
    def __init__(self, res):
        super().__init__()
        self.r = res

    def forward(self, x, emb):
        return self.r(x, emb)


class _Tr(nn.Module):
    def __init__(self, tr):
        super().__init__()
        self.t = tr

    def forward(self, x, ctx):
        return self.t(x, ctx)


class _Down(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x):
        return self.d(x)


class _Mid(nn.Module):
    def __init__(self, mid):
        super().__init__()
        self.m = mid

    def forward(self, x, emb, ctx):
        h = self.m[0](x, emb)
        h = self.m[1](h, ctx)
        return self.m[2](h, emb)


class _Up(nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.b = blk

    def forward(self, x, skip, emb, ctx):
        return self.b(x, emb, ctx, skip)


class _Out(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.n = m.n_out
        self.c = m.conv_out

    def forward(self, x):
        return self.c(F.silu(self.n(x)))


def build_segments(m):
    """[(名字, 模块, 输入名, 所属段, ci, 空间 level, co, 是否产出 skip, x 的通道)]。

    第 8 位：一个 DownBlock 拆成 res / tr 两段，只有整块的**最后一段**才是真 skip。
    第 9 位：x 的输入通道；up 段等于上一段的 co，其它段等于 ci。
    """
    segs = [("conv_in", _ConvIn(m), ["x"], "head", 4, 0, 320, True, 4)]
    lvl, ch = 0, 320
    for i, blk in enumerate(m.in_blocks):
        if isinstance(blk, nn.Module) and type(blk).__name__ == "Downsample":
            segs.append((f"in{i}_down", _Down(blk), ["x"], "head", ch, lvl, ch, True, ch))
            lvl += 1
            continue
        ci = int(blk.res.c1.in_channels)
        co = int(blk.res.c2.out_channels)
        segs.append((f"in{i}_res", _Res(blk.res), ["x", "emb"], "head", ci, lvl, co,
                     blk.tr is None, ci))
        if blk.tr is not None:
            segs.append((f"in{i}_tr", _Tr(blk.tr), ["x", "ctx"], "head", co, lvl, co, True, co))
        ch = co
    segs.append(("mid", _Mid(m.mid), ["x", "emb", "ctx"], "mid", 1280, lvl, 1280, False, 1280))

    prev_co = 1280
    for i, blk in enumerate(m.out_blocks):
        ci = int(blk.res.c1.in_channels)
        co = int(blk.res.c2.out_channels)
        segs.append((f"out{i}", _Up(blk), ["x", "skip", "emb", "ctx"], "tail", ci, lvl, co,
                     False, prev_co))
        prev_co = co
        if blk.up is not None:
            lvl -= 1
    segs.append(("out", _Out(m), ["x"], "tail", 320, 0, 4, False, 320))
    return segs


def export_onnx(mod, inames, samples):
    """只做 ONNX 导出，返回字节。调用方随后可以立刻把 torch 模块放掉。"""
    buf = io.BytesIO()
    torch.onnx.export(mod, tuple(samples), buf, input_names=list(inames), output_names=["y"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    return buf.getvalue()


def compile_onnx_bytes(data, weight_dtype="float32"):
    """字节 → IR → blob。每步都把上一步的大对象放掉，峰值只留一份权重。"""
    import gc

    import onnx
    from .. import vcl

    n = len(data)
    proto = onnx.load_from_string(data)
    del data
    gc.collect()
    g = OnnxFrontend().load_proto(proto, name="seg")
    del proto
    gc.collect()
    xml, wbin = export_ir(g, weight_dtype=weight_dtype)
    ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(g.inputs)]
    outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(g.outputs)]
    del g
    gc.collect()
    blob = vcl.Compiler().compile(xml, wbin, ins, outs)
    del xml, wbin
    gc.collect()
    return blob, n


def compile_segment(mod, inames, samples, weight_dtype="float32"):
    """导出 ONNX（内存）→ IR → blob。返回 (blob, ONNX 字节数)。"""
    return compile_onnx_bytes(export_onnx(mod, inames, samples), weight_dtype)


def seg_samples(inames, ci, lvl, co, xch, latent):
    """按段规格造一份示例输入。latent 可以是整数或 (h, w)。"""
    h, w = latent if isinstance(latent, (tuple, list)) else (latent, latent)
    sh, sw = max(1, h >> lvl), max(1, w >> lvl)
    x = torch.zeros(1, xch, sh, sw)
    out = []
    for nm in inames:
        if nm == "x":
            out.append(x)
        elif nm == "skip":
            out.append(torch.zeros(1, ci - xch, sh, sw))
        elif nm == "emb":
            out.append(torch.zeros(1, 1280))
        else:
            out.append(torch.zeros(1, 77, 2048))
    return out


class NpuPipeline:
    """段级串行编译 + 常驻 + 顺序执行（并行编译见 seg_compile.py）。"""

    def __init__(self, model, latent=8, weight_dtype="float32"):
        from .. import zero

        self.m = model
        self.latent = latent
        self.weight_dtype = weight_dtype
        self.segs = build_segments(model)
        self.nets = {}
        self.rt = zero.Runtime()
        self.report = []

    def compile_all(self, log=print):
        t_all = time.perf_counter()
        for name, mod, inames, _part, ci, lvl, co, _emit, xch in self.segs:
            mod.eval()
            t0 = time.perf_counter()
            blob, onnx_bytes = compile_segment(mod, inames,
                                               seg_samples(inames, ci, lvl, co, xch, self.latent),
                                               self.weight_dtype)
            t1 = time.perf_counter()
            self.nets[name] = self.rt.load(blob)
            t2 = time.perf_counter()
            self.report.append({"name": name, "compile": t1 - t0, "load": t2 - t1,
                                "onnx_mb": onnx_bytes / 2**20, "blob_mb": len(blob) / 2**20})
            log(f"  {name:<10} ONNX {onnx_bytes/2**20:7.1f} MB  编 {t1-t0:6.1f}s  "
                f"载 {t2-t1:5.2f}s  blob {len(blob)/2**20:6.0f} MB")
        return time.perf_counter() - t_all

    def run(self, x, emb, ctx):
        def call(name, **kw):
            # 图只有一个输出，名字被 IR 改写过，不按名字取；没被用到的输入会被
            # ONNX 剪掉（320 级没有 attention 就没有 ctx），所以先按图上的名字过滤
            net = self.nets[name]
            names = {a.name for a in net.inputs}
            return next(iter(net.run({k: v for k, v in kw.items() if k in names}).values()))

        h = call("conv_in", x=x)
        hs = [h]
        for name, _mod, _in, part, _ci, _lvl, _co, emit, _xch in self.segs:
            if part != "head" or name == "conv_in":
                continue
            if name.endswith("_res"):
                h = call(name, x=h, emb=emb)
            elif name.endswith("_tr"):
                h = call(name, x=h, ctx=ctx)
            else:
                h = call(name, x=h)
            if emit:
                hs.append(h)

        h = call("mid", x=h, emb=emb, ctx=ctx)
        skips = list(reversed(hs))
        for i in range(len(self.m.out_blocks)):
            h = call(f"out{i}", x=h, skip=skips[i], emb=emb, ctx=ctx)
        return call("out", x=h)
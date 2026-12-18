"""B4 模板常驻运行时：模板 blob + SegMap + 任意权重在内存里重打包。

不调用 vcl.Compiler。权重可以来自原 checkpoint，也可以叠加 LoRA 增量
（LoRA 合并口径复用 seg_compile._make_getter，与直接编译路径逐位一致）。
"""
from __future__ import annotations

import gc
import os
import time

import numpy as np
import torch
from safetensors import safe_open

from .. import zero
from . import seg_compile as SC
from .constio import get_section, patch_section
from .layout import SegMap
from .lora import LoraSet
from .swap import repack_constio


class TemplateUNetRuntime:
    def __init__(self, ckpt, tpl_dir, lay_dir, shape, loras=None, log=print,
                 transpose=False, cache_dir=None):
        self.ckpt = ckpt
        self.tpl_dir = tpl_dir
        self.lay_dir = lay_dir
        self.H, self.W = int(shape[0]), int(shape[1])
        self.loras = loras
        self.log = log
        self.transpose = transpose
        self.cache_dir = cache_dir
        self.rt = zero.Runtime()
        self.nets = {}
        self.segs = None
        self.load_time = 0.0

    def load(self, skip_names=(), post_load=None):
        t_all = time.perf_counter()
        with safe_open(self.ckpt, framework="pt") as f:
            self.segs = SC.scan(f)
            ls = None
            if self.loras:
                stems = [k[len(SC.PREFIX):-len(".weight")] for k in f.keys()
                         if k.startswith(SC.PREFIX) and k.endswith(".weight")]
                ls = LoraSet(self.loras, stems)
                self.log("LoRA 命中权重 %d 个: %s" % (
                    len(ls), [(os.path.basename(p), s) for p, s in self.loras]))
        # 先关闭 checkpoint 的 safe_open：6.5GB mmap 若在逐段加载/预热期间一直打开，
        # 会把进程私有内存峰值抬高 ~7GB，和 ComfyUI XPU 客户端并发时直接 OOM。
        for sg in self.segs:
            name = sg[0]
            if name in skip_names:
                self.log("  skip %-8s (lazy)" % name)
                continue
            t0 = time.perf_counter()
            cpath = None
            if self.cache_dir:
                cpath = os.path.join(self.cache_dir, name + ".blob")
                if os.path.exists(cpath) and os.path.getsize(cpath) > 0:
                    blob2 = open(cpath, "rb").read()
                    net2 = self.rt.load(blob2)
                    del blob2
                    self.nets[name] = net2
                    if post_load is not None:
                        post_load(name, net2)
                        del net2
                    gc.collect()
                    self.log("  load %-8s %.2fs (cached)" % (
                        name, time.perf_counter() - t0))
                    continue
            with safe_open(self.ckpt, framework="pt") as f:
                mod, _ = SC.build(f, sg, ls, torch.float16)
            P = {k: v.detach().numpy() for k, v in mod.named_parameters()}
            del mod
            if self.transpose:
                # UNet 对空间转置近似严格等变：输入 H/W 互换 + 所有 3x3 卷积核空间转置。
                # 1x1 conv / Linear / GroupNorm 与 token 顺序无关，不用动。
                for k, v in list(P.items()):
                    if v.ndim == 4 and tuple(v.shape[2:]) == (3, 3):
                        P[k] = np.ascontiguousarray(v.transpose(0, 1, 3, 2))
            tpl = open(os.path.join(self.tpl_dir, name + ".blob"), "rb").read()
            ci0 = get_section(tpl, ".data.ConstIO")
            sm = SegMap.from_json(os.path.join(
                self.lay_dir, "%s_segmap_%dx%d.json" % (name, self.H, self.W)))
            ci1 = repack_constio(ci0, sm, P)
            blob2 = patch_section(tpl, ".data.ConstIO", ci1)
            del tpl, ci0, ci1, P
            if cpath:
                os.makedirs(self.cache_dir, exist_ok=True)
                tmp = cpath + ".tmp"
                with open(tmp, "wb") as wf:
                    wf.write(blob2)
                os.replace(tmp, cpath)
            net2 = self.rt.load(blob2)
            del blob2
            self.nets[name] = net2
            if post_load is not None:
                post_load(name, net2)
                del net2
            gc.collect()
            self.log("  load %-8s %.2fs" % (name, time.perf_counter() - t0))
        self.load_time = time.perf_counter() - t_all
        return self

    def call(self, name, **kw):
        net = self.nets[name]
        names = {a.name for a in net.inputs}
        feeds = {}
        for k, v in kw.items():
            if k not in names:
                continue
            if hasattr(v, "detach"):
                v = v.detach().float().cpu().numpy()
            feeds[k] = np.ascontiguousarray(v, dtype=np.float32)
        out = next(iter(net.run(feeds).values()))
        return np.asarray(out, dtype=np.float32)

    def run(self, x, t, ctx, emb=None):
        """跑完整条 UNet 一次；x/ctx 可为 numpy 或 torch，返回 numpy f32。"""
        if emb is None:
            raise ValueError("emb is required")
        hh = self.call("conv_in", x=x)
        hs = [hh]
        for sg in self.segs:
            name, kind, _p, _ci, _lvl, _co, _inames, emit, _xch = sg
            if kind == "conv_in" or kind in ("mid", "up", "out"):
                continue
            if kind == "res":
                hh = self.call(name, x=hh, emb=emb)
            elif kind == "tr":
                hh = self.call(name, x=hh, ctx=ctx)
            else:
                hh = self.call(name, x=hh)
            if emit:
                hs.append(hh)
        hh = self.call("mid", x=hh, emb=emb, ctx=ctx)
        skips = list(reversed(hs))
        nup = sum(1 for s in self.segs if s[1] == "up")
        for i in range(nup):
            hh = self.call(f"out{i}", x=hh, skip=skips[i], emb=emb, ctx=ctx)
        return self.call("out", x=hh)

    def close(self):
        for net in self.nets.values():
            try:
                net.close()
            except Exception:
                pass
        self.nets.clear()
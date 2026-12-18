"""滚动流式 UNet 运行时：只保留少量常驻段，其余段每步从缓存 blob 现场建图执行。

设计对应 B 方案「翻译/排序器」的过渡形态：
  - 驱动在 GraphInitialize 时固化权重，初始化后的 graph 不能原位换权；
  - 因此每段用前现建 graph、用完 close，常驻内存只保留 1~2 张图 + 可选常驻小集合；
  - 下一段的 blob 读取 + GraphCreate + GraphInitialize 在后台线程做，与当前段
    NPU 执行重叠；close 也可与下一段执行重叠（async_close）。
  - keep_names 里的段启动时预热后常驻，用来换回最关键的延迟（默认 in7_tr,in8_tr）。
"""
from __future__ import annotations

import gc
import os
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from . import seg_compile as SC
from .constio import get_section, patch_section, sections
from .layout import SegMap
from .lora import LoraSet
from .raw_translate import fast_repack_constio, fast_repack_constio_into
from .skeleton import SkeletonStore
from .swap import repack_constio


class _Prefetch:
    """后台加载一张图；线程目标用静态函数避免 Thread->bound method->self 引用环。"""

    def __init__(self, loader, name):
        self.name = name
        self.g = None
        self.err = None
        self.t0 = time.perf_counter()
        self._loader = loader
        self.thread = threading.Thread(target=_prefetch_main, args=(self,), daemon=True)
        self.thread.start()

    def join(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.err is not None:
            raise self.err
        return self.g, time.perf_counter() - self.t0


def _prefetch_main(pf: _Prefetch):
    try:
        pf.g = pf._loader(pf.name)
    except BaseException as e:  # 传回主线程抛出
        pf.err = e


def _run_graph(g, kw):
    names = {a.name for a in g.inputs}
    feeds = {}
    for k, v in kw.items():
        if k not in names:
            continue
        if hasattr(v, "detach"):
            v = v.detach().float().cpu().numpy()
        feeds[k] = np.ascontiguousarray(v, dtype=np.float32)
    out = next(iter(g.run(feeds).values()))
    return np.asarray(out, dtype=np.float32)


class RollingUNetRuntime:
    def __init__(self, rt, cache_dir, keep_names=("in7_tr", "in8_tr"),
                 prefetch_depth=1, async_close=True, realtime=False, fast=False,
                 skeleton_dir=None, log=print):
        """rt: 已 scan 但未加载任何图的 TemplateUNetRuntime（rt.segs 可用）。

        realtime=True 时不读缓存 .blob，而是每段执行前从原始 checkpoint
        现场构建权重、按 SegMap 重打包进模板 blob（即“实时翻译器”路径）。
        """
        self.rt = rt
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.keep_names = tuple(n for n in keep_names if n)
        self.prefetch_depth = max(1, int(prefetch_depth))
        self.async_close = bool(async_close)
        self.realtime = bool(realtime)
        self.fast = bool(fast) and self.realtime
        self.skeleton = SkeletonStore(skeleton_dir) if (self.fast and skeleton_dir) else None
        self.log = log
        self.plan = self._make_plan(rt.segs)
        self._seg_by_name = {sg[0]: sg for sg in rt.segs}
        self._ls = None
        if self.realtime and getattr(rt, "loras", None):
            with safe_open(rt.ckpt, framework="pt") as f:
                stems = [k[len(SC.PREFIX):-len(".weight")] for k in f.keys()
                         if k.startswith(SC.PREFIX) and k.endswith(".weight")]
            self._ls = LoraSet(rt.loras, stems)
        self.resident = {}
        t0 = time.perf_counter()
        for nm in self.keep_names:
            tp = time.perf_counter()
            g = self._load(nm)
            self._warm(g)
            self.resident[nm] = g
            self.log("  rolling keep %-8s warm %.2fs" % (nm, time.perf_counter() - tp))
        self.log("rolling runtime ready (%d resident, rest streamed, prefetch=%d%s) in %.2fs" %
                 (len(self.resident), self.prefetch_depth,
                  ", REALTIME" if self.realtime else "", time.perf_counter() - t0))

    def _make_plan(self, segs):
        plan = [("conv_in", "conv_in", None)]
        for sg in segs:
            name, kind, _p, _ci, _lvl, _co, _inames, emit, _xch = sg
            if kind == "conv_in" or kind in ("mid", "up", "out"):
                continue
            plan.append((name, kind, bool(emit)))
        plan.append(("mid", "mid", None))
        nup = sum(1 for s in segs if s[1] == "up")
        for i in range(nup):
            plan.append(("out%d" % i, "up", i))
        plan.append(("out", "out", None))
        return plan

    def _translate_load(self, name):
        """实时翻译路径：原始 checkpoint(+LoRA) → 模板 ConstIO → 可执行图。"""
        r = self.rt
        sg = self._seg_by_name[name]
        if self.fast:
            # 稀疏 skeleton 缓存重建零初始化 blob（省 5.2GB 模板读盘）→ 原地
            # 重打包 ConstIO → Graph 零拷贝接管；未配 skeleton 时退回读模板。
            if self.skeleton is not None:
                buf = self.skeleton.build_buffer(name)
            else:
                tpl_path = os.path.join(r.tpl_dir, name + ".blob")
                buf = bytearray(os.path.getsize(tpl_path))
                with open(tpl_path, "rb") as tf:
                    nread = tf.readinto(buf)
                    if nread != len(buf):
                        raise IOError("short read template %s: %d/%d" % (tpl_path, nread, len(buf)))
            _p, off, size = sections(buf)[".data.ConstIO"]
            sm = SegMap.from_json(os.path.join(
                r.lay_dir, "%s_segmap_%dx%d.json" % (name, r.H, r.W)))
            with safe_open(r.ckpt, framework="pt") as f:
                fast_repack_constio_into(buf, off, size, sm, f, sg, r.transpose,
                                         lora=self._ls, prefix=SC.PREFIX)
            del sm
            net = r.rt.load_buffer(buf)
            del buf
            return net
        with safe_open(r.ckpt, framework="pt") as f:
            mod, _ = SC.build(f, sg, self._ls, torch.float16)
        P = {k: v.detach().numpy() for k, v in mod.named_parameters()}
        del mod
        if r.transpose:
            for k, v in list(P.items()):
                if v.ndim == 4 and tuple(v.shape[2:]) == (3, 3):
                    P[k] = np.ascontiguousarray(v.transpose(0, 1, 3, 2))
        tpl = open(os.path.join(r.tpl_dir, name + ".blob"), "rb").read()
        ci0 = get_section(tpl, ".data.ConstIO")
        sm = SegMap.from_json(os.path.join(
            r.lay_dir, "%s_segmap_%dx%d.json" % (name, r.H, r.W)))
        ci1 = repack_constio(ci0, sm, P)
        blob2 = patch_section(tpl, ".data.ConstIO", ci1)
        del tpl, ci0, ci1, P
        net = r.rt.load(blob2)
        del blob2
        return net

    def _load(self, name):
        if self.realtime:
            return self._translate_load(name)
        return self.rt.rt.load_file(str(self.cache_dir / (name + ".blob")))

    @staticmethod
    def _warm(g):
        feeds = {a.name: np.zeros(a.shape, dtype=np.float32) for a in g.inputs}
        g.run(feeds)
        g._blob_buf = None  # 预热后释放 blob 拷贝，和 server 的 warm+free 一致
        if hasattr(g, "_blob_bytes"):
            g._blob_bytes = None

    def run(self, x, t, ctx, emb=None):
        """跑完整条 UNet 一次；x 为已 transpose+pad 后的 numpy/tensor f32。"""
        if emb is None:
            raise ValueError("emb is required")
        roll_names = [p[0] for p in self.plan if p[0] not in self.resident]
        roll_iter = iter(roll_names)
        pending = deque()

        def fill_prefetch():
            while len(pending) < self.prefetch_depth:
                nm = next(roll_iter, None)
                if nm is None:
                    break
                pending.append((nm, _Prefetch(self._load, nm)))

        fill_prefetch()
        hs = []
        up_i = 0
        closing = None
        try:
            for name, kind, extra in self.plan:
                if name in self.resident:
                    g = self.resident[name]
                    is_res = True
                else:
                    if not pending or pending[0][0] != name:
                        raise RuntimeError("rolling plan mismatch: want %s, pending %s" %
                                           (name, pending[0][0] if pending else None))
                    _nm, pf = pending.popleft()
                    fill_prefetch()  # 尽早开始后续段加载，与当前段执行重叠
                    g, _dt_load = pf.join()
                    is_res = False

                if kind == "conv_in":
                    h = _run_graph(g, {"x": x})
                    hs = [h]
                elif kind == "res":
                    h = _run_graph(g, {"x": h, "emb": emb})
                    if extra:
                        hs.append(h)
                elif kind == "tr":
                    h = _run_graph(g, {"x": h, "ctx": ctx})
                    if extra:
                        hs.append(h)
                elif kind == "down":
                    h = _run_graph(g, {"x": h})
                    if extra:
                        hs.append(h)
                elif kind == "mid":
                    h = _run_graph(g, {"x": h, "emb": emb, "ctx": ctx})
                    skips = list(reversed(hs))
                elif kind == "up":
                    h = _run_graph(g, {"x": h, "skip": skips[up_i], "emb": emb, "ctx": ctx})
                    up_i += 1
                elif kind == "out":
                    y = _run_graph(g, {"x": h})

                if not is_res:
                    if closing is not None:
                        closing.join()
                        closing = None
                    if self.async_close:
                        closing = threading.Thread(target=g.close, daemon=True)
                        closing.start()
                        del g
                    else:
                        g.close()
                        del g
            if closing is not None:
                closing.join()
                closing = None
            return y
        finally:
            # 中途异常也把后台预取结果收干净，避免残留图泄漏
            for _nm, pf in pending:
                try:
                    pf.join()
                    if pf.g is not None:
                        pf.g.close()
                except Exception:
                    pass
            if closing is not None:
                closing.join()

    def close(self):
        for g in self.resident.values():
            try:
                g.close()
            except Exception:
                pass
        self.resident.clear()
        gc.collect()
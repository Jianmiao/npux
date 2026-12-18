"""滚动双缓冲 forward：执行当前段时后台加载下一段图；用完 close，验证内存/耗时。

对照默认常驻20+4懒：
  - 不常驻任何图，每个 segment 用前现 load，后台预取，最多同时 2 张图
  - 输入取 _sample_trace_lora.b64 的 step0/1，输出 eps_absmax 应与全懒日志一致
"""
from __future__ import annotations
import argparse, base64, gc, io, os, sys, threading, time
from pathlib import Path

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NPUX_RSS_MB", "14000")

import numpy as np
import psutil
import torch
from safetensors import safe_open

from npux.diffusion.tpl_runtime import TemplateUNetRuntime
from npux.diffusion.unet import LabelEmb, TimestepEmb

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LORA_HYPER = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors"
LORA_TSUKI = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\tsukifox_v3_step1200.safetensors"
CACHE_DIR = ROOT / "artifacts" / "blobs" / "136x240_tpl_lora08_T"


def pad8(x):
    _b, _c, h, w = x.shape
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    if (ph, pw) == (h, w):
        return x
    return torch.nn.functional.pad(x, (0, pw - w, 0, ph - h))


PEAK_RSS = 0


def mem_str():
    global PEAK_RSS
    mi = psutil.Process().memory_info()
    PEAK_RSS = max(PEAK_RSS, mi.rss)
    return "RSS=%.0fMB private=%.0fMB" % (mi.rss / 1048576, mi.private / 1048576)


def make_plan(segs):
    """和 TemplateUNetRuntime.run 相同的调用顺序。"""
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


def load_graph(rt, name):
    return rt.rt.load_file(str(CACHE_DIR / (name + ".blob")))


def run_graph(g, kw):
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


SERIAL_PREFETCH = False


class Prefetch:
    def __init__(self, rt, name):
        self.rt, self.name = rt, name
        self.g = None
        self.err = None
        self.t0 = time.perf_counter()
        if SERIAL_PREFETCH:
            self.thread = None
            self._run()
        else:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def _run(self):
        try:
            self.g = load_graph(self.rt, self.name)
        except BaseException as e:
            self.err = e

    def join(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None  # 断开 Thread->bound method->self 引用环，否则旧 Prefetch 会拖住下一张图直到 GC
        if self.err is not None:
            raise self.err
        return self.g, time.perf_counter() - self.t0


def warm_resident(g):
    feeds = {}
    for a in g.inputs:
        feeds[a.name] = np.zeros(a.shape, dtype=np.float32)
    g.run(feeds)
    g._blob_buf = None  # 和 server 的 warm+free 一致：预热后释放 blob 拷贝


def roll_forward(rt, plan, x, t, ctx, emb, verbose=True, async_close=False, resident=None,
                 prefetch_depth=1):
    """resident: {name: 已预热并常驻的 Graph}；其余段每步流式 load+执行+close。"""
    from collections import deque
    t_all = time.perf_counter()
    stop_sampler = threading.Event()

    def _sample():
        while not stop_sampler.is_set():
            mem_str()
            time.sleep(0.05)

    sampler = threading.Thread(target=_sample, daemon=True)
    sampler.start()
    resident = resident or {}
    roll_names = [p[0] for p in plan if p[0] not in resident]
    roll_iter = iter(roll_names)
    pending = deque()

    def fill_prefetch():
        while len(pending) < prefetch_depth:
            nm = next(roll_iter, None)
            if nm is None:
                break
            pending.append((nm, Prefetch(rt, nm)))

    fill_prefetch()
    hs = []
    up_i = 0
    closing = None
    for idx, (name, kind, extra) in enumerate(plan):
        if name in resident:
            g = resident[name]
            is_res = True
        else:
            assert pending and pending[0][0] == name, (pending[0][0] if pending else None, name)
            _nm, pf = pending.popleft()
            fill_prefetch()  # 尽早启动后续段 load，让它和当前执行重叠
            g, dt_load = pf.join()
            is_res = False

        if kind == "conv_in":
            h = run_graph(g, {"x": x})
            hs = [h]
        elif kind == "res":
            h = run_graph(g, {"x": h, "emb": emb})
            if extra:
                hs.append(h)
        elif kind == "tr":
            h = run_graph(g, {"x": h, "ctx": ctx})
            if extra:
                hs.append(h)
        elif kind == "down":
            h = run_graph(g, {"x": h})
            if extra:
                hs.append(h)
        elif kind == "mid":
            h = run_graph(g, {"x": h, "emb": emb, "ctx": ctx})
            skips = list(reversed(hs))
        elif kind == "up":
            h = run_graph(g, {"x": h, "skip": skips[up_i], "emb": emb, "ctx": ctx})
            up_i += 1
        elif kind == "out":
            y = run_graph(g, {"x": h})

        if not is_res:
            if closing is not None:
                closing.join()
                closing = None
            if async_close:
                closing = threading.Thread(target=g.close, daemon=True)
                closing.start()
                del g
            else:
                g.close()
                del g
        if verbose:
            print("  %-8s done %s" % (name, mem_str()), flush=True)
        else:
            mem_str()
    if closing is not None:
        closing.join()
    stop_sampler.set()
    sampler.join()
    return y, time.perf_counter() - t_all, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--async-close", action="store_true")
    ap.add_argument("--keep", default="", help="常驻段名，逗号分隔；其余段滚动")
    ap.add_argument("--prefetch-depth", type=int, default=1)
    a = ap.parse_args()
    global SERIAL_PREFETCH
    SERIAL_PREFETCH = a.serial
    print("baseline:", mem_str(), flush=True)

    raw = (ROOT / "artifacts/layout/_sample_trace_lora.b64").read_text(encoding="utf-8").strip()
    z = np.load(io.BytesIO(base64.b64decode(raw)))
    xs = z["xs"].astype(np.float32)
    ts = z["t"].astype(np.float32)
    ctx_pos_np = z["ctx_pos"].astype(np.float32)
    y_pos_t = torch.from_numpy(z["y_pos"].astype(np.float32))

    rt = TemplateUNetRuntime(CKPT, str(ROOT / "artifacts" / "blobs" / "136x240_tpl"),
                             str(ROOT / "artifacts" / "layout"), (136, 240),
                             loras=[(LORA_HYPER, 0.8), (LORA_TSUKI, 0.8)], transpose=True,
                             cache_dir=str(CACHE_DIR))
    all_names = [p.stem for p in sorted(CACHE_DIR.glob("*.blob"))]
    t0 = time.perf_counter()
    rt.load(skip_names=all_names, post_load=None)
    print("scan/segs loaded %.2fs, %d segs; %s" % (time.perf_counter() - t0, len(rt.segs), mem_str()), flush=True)

    te, le = TimestepEmb(), LabelEmb()
    with safe_open(CKPT, framework="pt") as f:
        g = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()
        te.l0.weight.data, te.l0.bias.data = g("time_embed.0.weight"), g("time_embed.0.bias")
        te.l2.weight.data, te.l2.bias.data = g("time_embed.2.weight"), g("time_embed.2.bias")
        le.l0.weight.data, le.l0.bias.data = g("label_emb.0.0.weight"), g("label_emb.0.0.bias")
        le.l2.weight.data, le.l2.bias.data = g("label_emb.0.2.weight"), g("label_emb.0.2.bias")

    plan = make_plan(rt.segs)
    keep_names = [s.strip() for s in a.keep.split(",") if s.strip()]
    resident = {}
    for nm in keep_names:
        t1 = time.perf_counter()
        g0 = load_graph(rt, nm)
        warm_resident(g0)
        resident[nm] = g0
        print("keep %-8s warm %.2fs %s" % (nm, time.perf_counter() - t1, mem_str()), flush=True)
    print("plan %d steps: %s" % (len(plan), ",".join(p[0] for p in plan)), flush=True)
    global PEAK_RSS
    PEAK_RSS = psutil.Process().memory_info().rss
    for step in range(a.steps):
        xc_t = torch.from_numpy(np.ascontiguousarray(xs[step], dtype=np.float32))
        with torch.no_grad():
            emb_t = te(torch.tensor([float(ts[step])])) + le(y_pos_t)
        xp = pad8(xc_t.transpose(-1, -2)).contiguous().numpy()
        emb = emb_t.detach().float().numpy().astype(np.float32)
        y, dt, tl0 = roll_forward(rt, plan, xp, 0.0, ctx_pos_np, emb,
                                  verbose=not a.quiet, async_close=a.async_close,
                                  resident=resident, prefetch_depth=a.prefetch_depth)
        y = torch.from_numpy(y)[:, :, :240, :135].transpose(-1, -2).contiguous().numpy()
        print("step %d %.2fs eps_absmax=%.3f peakRSS=%.0fMB %s" %
              (step, dt, float(np.abs(y).max()), PEAK_RSS / 1048576, mem_str()), flush=True)
    for g0 in resident.values():
        g0.close()
    gc.collect()
    print("done", mem_str(), flush=True)


if __name__ == "__main__":
    main()
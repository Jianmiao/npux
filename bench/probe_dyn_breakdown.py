"""打印 DynamicUNetRuntime 单步逐段时间与重图/scratch 成本（优化诊断用）。"""
import base64
import io
import os
import sys
import time
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("NPUX_RSS_MB", "14000")
import numpy as np
import torch
from safetensors import safe_open
from npux.diffusion.dyn_runtime import DynamicUNetRuntime
from npux.diffusion.unet import LabelEmb, TimestepEmb

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LORA_HYPER = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors"
LORA_TSUKI = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\tsukifox_v3_step1200.safetensors"
INDEX = os.path.join(ROOT, "artifacts", "blobs", "136x240_dyn", "index.json")

raw = open(os.path.join(ROOT, "artifacts/layout/_sample_trace_lora.b64"), encoding="utf-8").read().strip()
z = np.load(io.BytesIO(base64.b64decode(raw)))
xs = z["xs"].astype(np.float32)
ts = z["t"].astype(np.float32)
ctx = z["ctx_pos"].astype(np.float32)
y_pos_t = torch.from_numpy(z["y_pos"].astype(np.float32))

rt = DynamicUNetRuntime(CKPT, INDEX, loras=[(LORA_HYPER, 0.8), (LORA_TSUKI, 0.8)],
                        log=lambda *a: print(*a, flush=True),
                        keep_heavy=os.environ.get("NPUX_KEEP_HEAVY", "0") == "1")

events = []
step_t0 = [time.perf_counter()]
open_events = []


def timed(label, fn):
    t0 = time.perf_counter()
    try:
        return fn()
    finally:
        events.append((time.perf_counter() - t0, label))


_orig_open = rt._open_graph


def logged_open(name):
    ts = time.perf_counter() - step_t0[0]
    g = _orig_open(name)
    open_events.append((ts, time.perf_counter() - step_t0[0], name,
                        threading.current_thread().name))
    return g


rt._open_graph = logged_open
_orig_finish = rt._finish_heavy_close


def logged_finish(net, name):
    ts = time.perf_counter() - step_t0[0]
    out = _orig_finish(net, name)
    open_events.append((ts, time.perf_counter() - step_t0[0], "finish:" + name,
                        threading.current_thread().name))
    return out


rt._finish_heavy_close = logged_finish


_orig_call = rt.call


def logged_call(name, **kw):
    return timed("call:" + name, lambda: _orig_call(name, **kw))


rt.call = logged_call
_orig_run = rt.run
te, le = TimestepEmb(), LabelEmb()
with safe_open(CKPT, framework="pt") as f:
    g = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()
    te.l0.weight.data, te.l0.bias.data = g("time_embed.0.weight"), g("time_embed.0.bias")
    te.l2.weight.data, te.l2.bias.data = g("time_embed.2.weight"), g("time_embed.2.bias")
    le.l0.weight.data, le.l0.bias.data = g("label_emb.0.0.weight"), g("label_emb.0.0.bias")
    le.l2.weight.data, le.l2.bias.data = g("label_emb.0.2.weight"), g("label_emb.0.2.bias")

for step in range(2):
    events.clear()
    open_events.clear()
    xc_t = torch.from_numpy(np.ascontiguousarray(xs[step], dtype=np.float32))
    with torch.no_grad():
        emb_t = te(torch.tensor([float(ts[step])])) + le(y_pos_t)
    xp = torch.nn.functional.pad(xc_t.transpose(-1, -2), (0, 0, 0, 240 - 135),
                                 value=0) if False else None
    # 与 bench_dyn_unet.pad8 一致
    x4 = xc_t.transpose(-1, -2)
    _b, _c, h, w = x4.shape
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    if (ph, pw) != (h, w):
        x4 = torch.nn.functional.pad(x4, (0, pw - w, 0, ph - h))
    xp = x4.contiguous().numpy()
    emb = emb_t.detach().float().numpy().astype(np.float32)
    t0 = time.perf_counter()
    step_t0[0] = t0
    try:
        rt.run(xp, 0.0, ctx, emb=emb)
    except Exception as e:
        import psutil
        mi = psutil.Process().memory_info()
        vm = psutil.virtual_memory()
        print(f"!!! step {step} failed: {e} rss={mi.rss/1048576:.0f}MB avail={vm.available/1048576:.0f}MB", flush=True)
        for a, b, nm, th in open_events:
            print(f"  [{a:6.2f}->{b:6.2f}] {nm:<14} {th}", flush=True)
        for dt, lb in events:
            print(f"  {dt:6.2f}s  {lb}", flush=True)
        raise
    total = time.perf_counter() - t0
    print(f"=== step {step} total {total:.2f}s ===", flush=True)
    for a, b, nm, th in open_events:
        print(f"  [{a:6.2f}->{b:6.2f}] {nm:<14} {th}", flush=True)
    for dt, lb in events:
        print(f"  {dt:6.2f}s  {lb}", flush=True)
rt.close()
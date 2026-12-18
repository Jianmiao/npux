"""DynamicUNetRuntime 端到端基准（方案2：动态权重 + 共享 DRAM 池零拷贝绑定）。

用法：
  python bench/bench_dyn_unet.py --steps 2 --no-lora
  python bench/bench_dyn_unet.py --steps 2
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("NPUX_RSS_MB", "14000")

import numpy as np
import psutil
import torch
from safetensors import safe_open

from npux.diffusion.dyn_runtime import DynamicUNetRuntime
from npux.diffusion.unet import LabelEmb, TimestepEmb

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LORA_HYPER = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors"
LORA_TSUKI = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\tsukifox_v3_step1200.safetensors"
INDEX = os.path.join(ROOT, "artifacts", "blobs", "136x240_dyn", "index.json")
LAY_DIR = os.path.join(ROOT, "artifacts", "layout")


def pad8(x):
    _b, _c, h, w = x.shape
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    if (ph, pw) == (h, w):
        return x
    return torch.nn.functional.pad(x, (0, pw - w, 0, ph - h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--tag", default="dyn")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--keep-heavy", action="store_true")
    a = ap.parse_args()

    raw = open(os.path.join(ROOT, "artifacts/layout/_sample_trace_lora.b64"),
               encoding="utf-8").read().strip()
    z = np.load(io.BytesIO(base64.b64decode(raw)))
    xs = z["xs"].astype(np.float32)
    ts = z["t"].astype(np.float32)
    ctx_pos_np = z["ctx_pos"].astype(np.float32)
    y_pos_t = torch.from_numpy(z["y_pos"].astype(np.float32))

    loras = [] if a.no_lora else [(LORA_HYPER, 0.8), (LORA_TSUKI, 0.8)]
    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            try:
                peak[0] = max(peak[0], proc.memory_info().rss)
            except Exception:
                pass
            stop.wait(0.05)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.perf_counter()
    rt = DynamicUNetRuntime(CKPT, INDEX, loras=loras, log=lambda *x: print(*x, flush=True),
                            keep_heavy=a.keep_heavy)
    print("runtime init %.2fs (pool_fill=%.2fs graph_load=%.2fs) rss=%.0fMB peak=%.0fMB" % (
        time.perf_counter() - t0, rt.pool_fill_time, rt.graph_load_time,
        proc.memory_info().rss / 1048576, peak[0] / 1048576), flush=True)

    te, le = TimestepEmb(), LabelEmb()
    with safe_open(CKPT, framework="pt") as f:
        g = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()
        te.l0.weight.data, te.l0.bias.data = g("time_embed.0.weight"), g("time_embed.0.bias")
        te.l2.weight.data, te.l2.bias.data = g("time_embed.2.weight"), g("time_embed.2.bias")
        le.l0.weight.data, le.l0.bias.data = g("label_emb.0.0.weight"), g("label_emb.0.0.bias")
        le.l2.weight.data, le.l2.bias.data = g("label_emb.0.2.weight"), g("label_emb.0.2.bias")

    for step in range(a.steps):
        xc_t = torch.from_numpy(np.ascontiguousarray(xs[step], dtype=np.float32))
        with torch.no_grad():
            emb_t = te(torch.tensor([float(ts[step])])) + le(y_pos_t)
        xp = pad8(xc_t.transpose(-1, -2)).contiguous().numpy()
        emb = emb_t.detach().float().numpy().astype(np.float32)
        t1 = time.perf_counter()
        y = rt.run(xp, 0.0, ctx_pos_np, emb)
        dt = time.perf_counter() - t1
        y = torch.from_numpy(y)[:, :, :240, :135].transpose(-1, -2).contiguous().numpy()
        mi = proc.memory_info()
        print("step %d %.2fs eps_absmax=%.3f rss=%.0fMB peak=%.0fMB" % (
            step, dt, float(np.abs(y).max()), mi.rss / 1048576, peak[0] / 1048576),
            flush=True)
        np.save(os.path.join(LAY_DIR, f"_dyn_{a.tag}_step{step}.npy"), y)
    stop.set()
    th.join()
    rt.close()


if __name__ == "__main__":
    main()
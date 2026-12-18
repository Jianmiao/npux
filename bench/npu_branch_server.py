"""独立进程 NPU 分支服务：通过 multiprocessing pipe 接收 xc/t，返回 positive eps。

用项目 venv（Python 3.10 + torch CPU）运行，与 ComfyUI XPU 进程隔离；
对应 p12 第十三节验证过的 NPU/GPU 双进程真并发形态。
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import os
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\Intel NPU推理后端自建")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors import safe_open
from multiprocessing.connection import Listener

from npux.diffusion.tpl_runtime import TemplateUNetRuntime
from npux.diffusion.roll_runtime import RollingUNetRuntime
from npux.diffusion.dyn_runtime import DynamicUNetRuntime
from npux.diffusion.unet import LabelEmb, TimestepEmb

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LORA_HYPER = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors"
LORA_TSUKI = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\tsukifox_v3_step1200.safetensors"


def pad8(x):
    _b, _c, h, w = x.shape
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    if (ph, pw) == (h, w):
        return x
    return torch.nn.functional.pad(x, (0, pw - w, 0, ph - h))


CACHE_DIR = ROOT / "artifacts" / "blobs" / "136x240_tpl_lora08_T"
# 这些 attention 段在 driver 里各占 ~1.45GB 内部内存（即使 blob 只有 75~110MB）。
# 全部 24 段常驻 = 12.8GB，与 ComfyUI XPU 客户端 ~17GB 叠加会超过 32GB 物理内存，
# 导致 NPU 掉卡 DEVICE_LOST。改为执行时从缓存 blob 临时加载、用完 close 释放。
RELOAD_SEGS = tuple(s for s in os.environ.get("NPUX_RELOAD_SEGS", "in4_tr,in5_tr,out4,out5").split(",") if s)
WARM_FREE = os.environ.get("NPUX_WARM_FREE", "1") != "0"


def _warm_and_free(name, net):
    """先用零输入跑一次该段图，让驱动消费完 blob，再释放 _blob_buf。
    直接释放在第一次执行前会因内存被复用而 DEVICE_LOST；预热后再释放实测安全。"""
    feeds = {}
    for a in net.inputs:
        sh = a.shape if a.shape else ()
        feeds[a.name] = np.zeros(sh, dtype=np.float32)
    t1 = time.perf_counter()
    net.run(feeds)
    dt = time.perf_counter() - t1
    net._blob_buf = None
    gc.collect()
    print(f"  warm+free {name:<8} {dt:.2f}s", flush=True)


def _trim_ws():
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
        psapi.EmptyWorkingSet.restype = ctypes.c_int
        return psapi.EmptyWorkingSet(k32.GetCurrentProcess())
    return 0


def _mem():
    try:
        import psutil
        p = psutil.Process().memory_info().rss / 1048576
        avail = psutil.virtual_memory().available / 1048576
        return f"rss={p:.0f}MB avail={avail:.0f}MB"
    except Exception:
        return ""


def main():
    global RELOAD_SEGS, WARM_FREE
    ap = argparse.ArgumentParser()
    ap.add_argument("--address", default=r"\\.\pipe\npux_parallel")
    ap.add_argument("--authkey", default="npux-parallel")
    args = ap.parse_args()

    raw = (ROOT / "artifacts" / "layout" / "_sample_trace_lora.b64").read_text(encoding="utf-8").strip()
    z = np.load(io.BytesIO(base64.b64decode(raw)))
    ctx_pos_np = z["ctx_pos"].astype(np.float32)
    y_pos_t = torch.from_numpy(z["y_pos"].astype(np.float32))

    use_dyn = os.environ.get("NPUX_RUNTIME", "tpl") == "dyn"
    runner = None
    if use_dyn:
        keep_segs = [s.strip() for s in os.environ.get("NPUX_DYN_KEEP", "").split(",") if s.strip()]
        rt = DynamicUNetRuntime(
            CKPT, str(ROOT / "artifacts" / "blobs" / "136x240_dyn" / "index.json"),
            loras=[(LORA_HYPER, 0.8), (LORA_TSUKI, 0.8)], log=print, load_graphs=False,
            keep_heavy=os.environ.get("NPUX_KEEP_HEAVY", "0") == "1",
            keep_segs=keep_segs)
        t0 = time.perf_counter()
        rt.load()
        n_pre = 0
        for nm, net in rt.nets.items():
            if net is None:
                continue
            net._ensure_pipeline()
            net._exec_list()
            n_pre += 1
        print(f"NPU server dyn ready {time.perf_counter()-t0:.1f}s "
              f"(pool_fill={rt.pool_fill_time:.1f}s graph_load={rt.graph_load_time:.1f}s) "
              f"resident={n_pre} lazy={sum(1 for g in rt.nets.values() if g is None)} "
              f"| {_mem()}", flush=True)
        if os.environ.get("NPUX_SERVER_TRIM", "0") == "1":
            ok = _trim_ws()
            print(f"trimmed server working set ok={ok} | {_mem()}", flush=True)
    else:
        rt = TemplateUNetRuntime(CKPT, str(ROOT / "artifacts" / "blobs" / "136x240_tpl"),
                                 str(ROOT / "artifacts" / "layout"), (136, 240),
                                 loras=[(LORA_HYPER, 0.8), (LORA_TSUKI, 0.8)], transpose=True,
                                 cache_dir=str(CACHE_DIR))
    if not use_dyn and os.environ.get("NPUX_ROLLING", "0") == "1":
        keep = tuple(s.strip() for s in
                     os.environ.get("NPUX_KEEP_SEGS", "in7_tr,in8_tr").split(",") if s.strip())
        all_names = {p.stem for p in CACHE_DIR.glob("*.blob")}
        realtime = os.environ.get("NPUX_REALTIME", "0") == "1"
        fast = os.environ.get("NPUX_FAST", "0") == "1"
        skel_dir = None
        if fast and os.environ.get("NPUX_SKELETON", "1") == "1":
            cand = ROOT / "artifacts" / "blobs" / "136x240_skeleton"
            if (cand / "index.json").exists():
                skel_dir = str(cand)
        t0 = time.perf_counter()
        rt.load(skip_names=all_names, post_load=None)  # 只扫描 segs，不加载任何图
        runner = RollingUNetRuntime(
            rt, CACHE_DIR, keep_names=keep,
            prefetch_depth=int(os.environ.get("NPUX_PREFETCH_DEPTH", "1")),
            realtime=realtime, fast=fast, skeleton_dir=skel_dir,
            log=print)
        print(f"NPU server rolling ready {time.perf_counter()-t0:.1f}s keep={keep} "
              f"realtime={realtime} fast={fast} skeleton={bool(skel_dir)}", flush=True)
        if os.name == "nt" and os.environ.get("NPUX_TRIM_WS", "1") != "0":
            ok = _trim_ws()
            print(f"trimmed server working set ok={ok}", flush=True)
    elif not use_dyn:
        t0 = time.perf_counter()
        rt.load(skip_names=RELOAD_SEGS, post_load=_warm_and_free if WARM_FREE else None)
        print(f"NPU server templates loaded {time.perf_counter()-t0:.1f}s", flush=True)
        # 注意：不要释放常驻图的 _blob_buf！驱动仍可能引用 blob 内存；释放后
        # 后续 numpy/驱动分配会复用该地址，导致 out6 等段 DEVICE_LOST(0x70000001)。
        gc.collect()
        for nm in RELOAD_SEGS:
            net = rt.nets.pop(nm, None)
            if net is not None:
                net.close()
        print("NPU server heavy attention segs evicted (lazy reload); resident=%d" % len(rt.nets), flush=True)
        for nm, net in rt.nets.items():
            net._ensure_pipeline()
            net._exec_list()
        print("NPU server queues precreated", flush=True)
        if os.name == "nt" and os.environ.get("NPUX_TRIM_WS", "1") != "0":
            ok = _trim_ws()
            print(f"trimmed server working set ok={ok}", flush=True)

        def load_cached(name):
            blob = open(CACHE_DIR / (name + ".blob"), "rb").read()
            g = rt.rt.load(blob)
            del blob
            g._ensure_pipeline()
            g._exec_list()
            return g

        if __import__("os").environ.get("NPUX_SEG_LOG", "1") != "0":
            _orig_call = rt.call

            def _logged_call(name, **kw):
                tl = 0.0
                g = None
                if name in RELOAD_SEGS:
                    tl0 = time.perf_counter()
                    g = load_cached(name)
                    rt.nets[name] = g
                    tl = time.perf_counter() - tl0
                t0 = time.perf_counter()
                try:
                    o = _orig_call(name, **kw)
                finally:
                    if g is not None:
                        rt.nets.pop(name, None)
                        g.close()
                        del g
                print(f"    seg {name:<8} {time.perf_counter()-t0:5.2f}s"
                      + (f" (+load {tl:.2f}s)" if tl else ""), flush=True)
                return o

            rt.call = _logged_call

        if os.environ.get("NPUX_PREWARM_LAZY", "0") != "0" and RELOAD_SEGS:
            # 让驱动缓存懒加载段的执行图元数据/编排行，避免采样前几步每次重建图都慢一截。
            for nm in RELOAD_SEGS:
                tp0 = time.perf_counter()
                g = load_cached(nm)
                feeds = {}
                for a in g.inputs:
                    sh = a.shape if a.shape else ()
                    feeds[a.name] = np.zeros(sh, dtype=np.float32)
                t_run = time.perf_counter()
                g.run(feeds)
                g.close()
                del g, feeds
                gc.collect()
                print(f"  prewarm lazy {nm:<8} run {time.perf_counter()-t_run:.2f}s total {time.perf_counter()-tp0:.2f}s", flush=True)

    te, le = TimestepEmb(), LabelEmb()
    with safe_open(CKPT, framework="pt") as f:
        g = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()  # noqa: E731
        te.l0.weight.data, te.l0.bias.data = g("time_embed.0.weight"), g("time_embed.0.bias")
        te.l2.weight.data, te.l2.bias.data = g("time_embed.2.weight"), g("time_embed.2.bias")
        le.l0.weight.data, le.l0.bias.data = g("label_emb.0.0.weight"), g("label_emb.0.0.bias")
        le.l2.weight.data, le.l2.bias.data = g("label_emb.0.2.weight"), g("label_emb.0.2.bias")

    h, w = 240, 135
    listener = Listener(args.address, authkey=args.authkey.encode())
    print("NPU server listening", args.address, flush=True)
    (ROOT / "artifacts" / "layout" / "_npu_server_ready.txt").write_text(str(__import__("os").getpid()), encoding="utf-8")
    conn = listener.accept()
    print("NPU server client connected", flush=True)
    conn.send(("ready", None))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg == "quit":
            break
        step, xc_np, t_val = msg
        xc_t = torch.from_numpy(np.ascontiguousarray(xc_np, dtype=np.float32))
        with torch.no_grad():
            emb_t = te(torch.tensor([float(t_val)])) + le(y_pos_t)
        xp = pad8(xc_t.transpose(-1, -2)).contiguous()
        emb_np = emb_t.detach().float().numpy().astype(np.float32)
        t0 = time.perf_counter()
        if runner is not None:
            out = runner.run(xp.numpy(), 0.0, ctx_pos_np, emb=emb_np)
        else:
            out = rt.run(xp.numpy(), 0.0, ctx_pos_np, emb=emb_np)
        dt = time.perf_counter() - t0
        eps = torch.from_numpy(out)[:, :, :w, :h].transpose(-1, -2).contiguous().numpy().astype(np.float32)
        conn.send((eps, dt))
        print(f"  server step {step} npu {dt:.2f}s eps_absmax {np.abs(eps).max():.3f} | {_mem()}",
              flush=True)
        gc.collect()
        trim_default = "0" if use_dyn else "1"
        if os.environ.get("NPUX_TRIM_EACH", trim_default) != "0":
            _trim_ws()
    conn.close()
    listener.close()
    if runner is not None:
        runner.close()
    rt.close()


if __name__ == "__main__":
    main()

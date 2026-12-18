"""整条 SDXL UNet 分段上 NPU：并行编译 + 常驻 + 顺序驱动。

  .venv\\Scripts\\python.exe bench\\probe_unet_seg.py --latent 8 --workers 4

与 probe_unet_npu_full.py 的区别：不构造整条 f32 模型，权重由 worker 自己 mmap，
所以峰值内存只有「回来的 blob + 一个参考模型」。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npux import zero  # noqa: E402
from npux.diffusion import seg_compile as SC  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ref", action="store_true", help="另外跑一遍 torch CPU 参考（大分辨率会非常慢）")
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()

    latent = (args.height // 8, args.width // 8) if args.height else args.latent
    # 三次下采样要求 latent 边长是 8 的倍数；1080x1920 -> 135x240，135 要补到 136。
    # 补边用零，跑完再裁回真尺寸（ComfyUI 也是这么干的）。
    raw = (latent, latent) if isinstance(latent, int) else latent
    latent = tuple(((v + 7) // 8) * 8 for v in raw)
    with safe_open(CKPT, framework="pt") as f:
        segs = SC.scan(f)
    print(f"{len(segs)} 段：{[s[0] for s in segs]}")

    blobs, report, wall = SC.compile_parallel(CKPT, segs, latent, args.dtype, args.workers)
    print(f"并行编译墙钟 {wall:.0f}s  blob 合计 {sum(len(b) for b in blobs.values())/2**20:.0f} MB")

    rt = zero.Runtime()
    nets = {}
    for name, blob in blobs.items():
        nets[name] = rt.load(blob)
    del blobs
    print("全部常驻")

    def call(name, **kw):
        net = nets[name]
        names = {a.name for a in net.inputs}
        feeds = {k: v for k, v in kw.items() if k in names}
        if args.trace:
            print(f"    {name:<10} " + " ".join(f"{k}{tuple(v.shape)}" for k, v in feeds.items()))
        return next(iter(net.run(feeds).values()))

    torch.manual_seed(0)
    lh, lw = latent if isinstance(latent, tuple) else (latent, latent)
    x = torch.randn(1, 4, lh, lw)
    ctx = torch.randn(1, 77, 2048) * 0.5
    y = torch.randn(1, 2816)

    if args.ref:
        from npux.diffusion.unet import load_sdxl_unet
        with safe_open(CKPT, framework="pt") as f:
            m = load_sdxl_unet(f)
        with torch.no_grad():
            emb = m.encode_cond(torch.tensor([800.0]), y)
        t0 = time.perf_counter()
        with torch.no_grad():
            ref = m(x, torch.tensor([800.0]), ctx, y).numpy()
        print(f"torch f32 参考 {time.perf_counter()-t0:.0f}s")
        del m

    emb_t = torch.zeros(1, 1280)
    h = call("conv_in", x=x.numpy())
    hs = [h]
    t0 = time.perf_counter()
    for name, kind, _p, _ci, _lvl, _co, inames, emit, _xch in segs:
        if kind == "conv_in" or kind in ("mid", "up", "out"):
            continue
        if kind == "res":
            h = call(name, x=h, emb=emb_t.numpy())
        elif kind == "tr":
            h = call(name, x=h, ctx=ctx.numpy())
        else:
            h = call(name, x=h)
        if emit:
            hs.append(h)

    h = call("mid", x=h, emb=emb_t.numpy(), ctx=ctx.numpy())
    skips = list(reversed(hs))
    n_up = sum(1 for s in segs if s[1] == "up")
    for i in range(n_up):
        h = call(f"out{i}", x=h, skip=skips[i], emb=emb_t.numpy(), ctx=ctx.numpy())
    out = call("out", x=h)
    print(f"整条 UNet {time.perf_counter()-t0:.1f}s  输出 {out.shape}（未裁）  absmax {np.abs(out).max():.3f}")
    rh, rw = raw if len(raw) == 2 else (raw[0], raw[0])
    if rh != latent[0] or rw != latent[1]:
        old = out
        out = out[:, :, :rh, :rw]
        print(f"裁回 {out.shape}  边缘差 {np.abs(old[:, :, :rh, :rw] - out).max():.1e}")

    if args.ref:
        d = np.abs(out - ref)
        print(f"最大误差 {d.max():.4e}  相对 {d.max()/np.abs(ref).max():.3e}  平均 {d.mean():.4e}")


if __name__ == "__main__":
    main()
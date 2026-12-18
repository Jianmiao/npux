"""逐段对拍：同一段、同一输入，NPU 与 torch 各自跑一遍，找出第一个 NaN/误差爆点。

  .venv\\Scripts\\python.exe bench\\diag_unet_seg.py --latent 8 --workers 4
"""

import argparse
import sys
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
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--no-ref", action="store_true")
    args = ap.parse_args()

    latent = (args.height // 8, args.width // 8) if args.height else args.latent
    raw = (latent, latent) if isinstance(latent, int) else latent
    latent = tuple(((v + 7) // 8) * 8 for v in raw)
    with safe_open(CKPT, framework="pt") as f:
        segs = SC.scan(f)

    blobs, report, wall = SC.compile_parallel(CKPT, segs, latent, args.dtype, args.workers)
    print(f"编译 {wall:.0f}s  blob {sum(len(b) for b in blobs.values())/2**20:.0f} MB")
    rt = zero.Runtime()
    nets = {n: rt.load(b) for n, b in blobs.items()}
    del blobs

    torch.manual_seed(0)
    lh, lw = latent if isinstance(latent, tuple) else (latent, latent)
    x = torch.randn(1, 4, lh, lw)
    ctx = torch.randn(1, 77, 2048) * 0.5
    emb = torch.zeros(1, 1280)

    h = x
    hs = []
    for seg in segs:
        name, kind, _p, ci, lvl, co, inames, emit, xch = seg
        kw = {"x": h}
        if "emb" in inames:
            kw["emb"] = emb
        if "ctx" in inames:
            kw["ctx"] = ctx
        if "skip" in inames:
            kw["skip"] = hs.pop()
        net = nets[name]
        names = {a.name for a in net.inputs}
        feeds = {k: v.numpy() for k, v in kw.items() if k in names}
        out = torch.from_numpy(next(iter(net.run(feeds).values()))).float()

        if args.no_ref:
            print(f"{name:<10} in {tuple(h.shape)} out {tuple(out.shape)}  "
                  f"npu max {out.abs().max():10.2f} inf {int(torch.isinf(out).sum())} "
                  f"nan {int(torch.isnan(out).sum())}")
            ref = None
            d = None
        else:
            with safe_open(CKPT, framework="pt") as f:
                mod, _ = SC.build(f, seg)
            with torch.no_grad():
                ref = mod(*[kw[k].float() for k in inames])
            d = (out - ref).abs()
            rel = (d.max() / ref.abs().max()).item() if ref.abs().max() > 0 else float("nan")
            print(f"{name:<10} in {tuple(h.shape)} out {tuple(out.shape)}  "
                  f"npu max {out.abs().max():10.2f} nan {int(torch.isnan(out).sum())}  "
                  f"torch max {ref.abs().max():10.2f}  差 {d.max():.3e} 相对 {rel:.2e}")
        if torch.isnan(out).any():
            print("   ↑ 第一个 NaN 出现在这一段，停")
            return
        h = out
        if emit:
            hs.append(h)
        if kind == "up":
            pass
    print("全段无 NaN")


if __name__ == "__main__":
    main()
"""真尺寸下 NPU(f16) 与 GPU(f16) 的整条 UNet 对拍。

stdin：comfy_unet_golden.py 打出的 base64(npz)，含 x / ctx / y / out。
GPU 侧是 ComfyUI 原生 UNet 在 xpu 上 fp16 跑出来的 out；这边用同一份 x/ctx/y 在真 NPU 上跑 24 段。
"""

import argparse
import base64
import io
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
from npux.diffusion.unet import LabelEmb, TimestepEmb  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def encode_emb(t, y):
    te, le = TimestepEmb(), LabelEmb()
    with safe_open(CKPT, framework="pt") as f:
        g_ = lambda n: f.get_tensor("model.diffusion_model." + n).float()  # noqa: E731
        te.l0.weight.data, te.l0.bias.data = g_("time_embed.0.weight"), g_("time_embed.0.bias")
        te.l2.weight.data, te.l2.bias.data = g_("time_embed.2.weight"), g_("time_embed.2.bias")
        le.l0.weight.data, le.l0.bias.data = g_("label_emb.0.0.weight"), g_("label_emb.0.0.bias")
        le.l2.weight.data, le.l2.bias.data = g_("label_emb.0.2.weight"), g_("label_emb.0.2.bias")
    with torch.no_grad():
        return (te(t) + le(y)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--lora", default="", help="path@strength,path@strength")
    args = ap.parse_args()

    z = np.load(io.BytesIO(base64.b64decode(sys.stdin.read().strip())))
    x = torch.from_numpy(z["x"]).float()
    ctx = torch.from_numpy(z["ctx"]).float()
    y = torch.from_numpy(z["y"]).float()
    ref = z["out"].astype(np.float32)
    print(f"x {tuple(x.shape)} ctx {tuple(ctx.shape)} y {tuple(y.shape)} golden out max {np.abs(ref).max():.3f}")

    emb = encode_emb(torch.tensor([800.0]), y)
    latent = (int(x.shape[2]), int(x.shape[3]))

    with safe_open(CKPT, framework="pt") as f:
        segs = SC.scan(f)
    loras = None
    if args.lora:
        loras = []
        for spec in args.lora.split(","):
            p, s = spec.rsplit("@", 1)
            loras.append((p, float(s)))
        print(f"LoRA {[(p.split(chr(92))[-1], s) for p, s in loras]}")
    blobs, _report, wall = SC.compile_parallel(CKPT, segs, latent, "float16", args.workers, loras=loras)
    print(f"编译 {wall:.0f}s  blob {sum(len(b) for b in blobs.values()) / 2**20:.0f} MB")
    rt = zero.Runtime()
    nets = {n: rt.load(b) for n, b in blobs.items()}
    del blobs

    def call(name, **kw):
        net = nets[name]
        names = {a.name for a in net.inputs}
        feeds = {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in kw.items() if k in names}
        return torch.from_numpy(next(iter(net.run(feeds).values())))

    t0 = time.perf_counter()
    h = call("conv_in", x=x)
    hs = [h]
    for name, kind, _p, _ci, _lvl, _co, inames, emit, _xch in segs:
        if kind == "conv_in" or kind in ("mid", "up", "out"):
            continue
        if kind == "res":
            h = call(name, x=h, emb=emb)
        elif kind == "tr":
            h = call(name, x=h, ctx=ctx)
        else:
            h = call(name, x=h)
        if emit:
            hs.append(h)
    h = call("mid", x=h, emb=emb, ctx=ctx)
    skips = list(reversed(hs))
    for i in range(sum(1 for s in segs if s[1] == "up")):
        h = call(f"out{i}", x=h, skip=skips[i], emb=emb, ctx=ctx)
    out = call("out", x=h)
    dt = time.perf_counter() - t0

    o = out.float().numpy()
    d = np.abs(o - ref)
    scale = max(float(np.abs(ref).max()), 1e-9)
    print(f"UNet 一次 {dt:.1f}s  输出 max {np.abs(o).max():.3f}  nan {int(np.isnan(o).sum())}")
    print(f"对 GPU：最大差 {d.max():.4e}  相对 {d.max() / scale:.3e}  平均 {d.mean():.4e}  "
          f"RMS {np.sqrt((d ** 2).mean()):.4e}")


if __name__ == "__main__":
    main()
"""用真实提示词条件在真 NPU 上跑一遍整条 UNet，逐段打印量级与 NaN。

  ... | .venv\\Scripts\\python.exe bench\\npu_unet_real.py --height 1080 --width 1920

stdin 是 comfy_encode.py 打出来的 base64(npz)。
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


def load_cond(path_or_stdin="stdin"):
    raw = sys.stdin.read().strip()
    if not raw:
        raise SystemExit("stdin 没有条件数据")
    buf = io.BytesIO(base64.b64decode(raw))
    z = np.load(buf)
    return {k: z[k] for k in z.files}


def encode_emb(t, y):
    te, le = TimestepEmb(), LabelEmb()
    with safe_open(CKPT, framework="pt") as f:
        # checkpoint 里是 f16，直接 .data 赋过去不会转 dtype，这里显式 float()
        g_ = lambda n: f.get_tensor("model.diffusion_model." + n).float()  # noqa: E731
        te.l0.weight.data, te.l0.bias.data = g_("time_embed.0.weight"), g_("time_embed.0.bias")
        te.l2.weight.data, te.l2.bias.data = g_("time_embed.2.weight"), g_("time_embed.2.bias")
        le.l0.weight.data, le.l0.bias.data = g_("label_emb.0.0.weight"), g_("label_emb.0.0.bias")
        le.l2.weight.data, le.l2.bias.data = g_("label_emb.0.2.weight"), g_("label_emb.0.2.bias")
    with torch.no_grad():
        return (te(t) + le(y)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--timestep", type=float, default=999.0)
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    cond = load_cond()
    for k, v in cond.items():
        print(f"  {k} {v.shape} absmax {np.abs(v).max():.3f}")

    latent = ((args.height // 8 + 7) // 8 * 8, (args.width // 8 + 7) // 8 * 8)
    print(f"latent {latent}")

    g = torch.Generator().manual_seed(args.seed)
    x = torch.randn(1, 4, *latent, generator=g)
    emb = encode_emb(torch.tensor([args.timestep]), torch.from_numpy(cond["y_cond"]))
    ctx = torch.from_numpy(cond["ctx_cond"])
    print(f"latent absmax {x.abs().max():.2f}  emb absmax {np.abs(emb).max():.2f}  ctx absmax {ctx.abs().max():.2f}")

    with safe_open(CKPT, framework="pt") as f:
        segs = SC.scan(f)
    blobs, _report, wall = SC.compile_parallel(CKPT, segs, latent, "float16", args.workers)
    print(f"编译 {wall:.0f}s  blob {sum(len(b) for b in blobs.values())/2**20:.0f} MB")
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
        print(f"  {name:<10} max {h.abs().max():10.1f} nan {int(torch.isnan(h).sum())}")
        if torch.isnan(h).any():
            print("   ↑ NaN 起于此段")
            return
        if emit:
            hs.append(h)

    h = call("mid", x=h, emb=emb, ctx=ctx)
    print(f"  mid        max {h.abs().max():10.1f} nan {int(torch.isnan(h).sum())}")
    skips = list(reversed(hs))
    for i in range(sum(1 for s in segs if s[1] == "up")):
        h = call(f"out{i}", x=h, skip=skips[i], emb=emb, ctx=ctx)
        print(f"  out{i:<8} max {h.abs().max():10.1f} nan {int(torch.isnan(h).sum())}")
        if torch.isnan(h).any():
            print("   ↑ NaN 起于此段")
            return
    out = call("out", x=h)
    dt = time.perf_counter() - t0
    print(f"UNet 一次 {dt:.1f}s  输出 max {out.abs().max():.3f} nan {int(torch.isnan(out).sum())}")
    out_np = out.numpy()
    print("SUM64", base64.b64encode(np.float64(out_np.sum()).tobytes()).decode())
    np.save(io.BytesIO(), out_np)


if __name__ == "__main__":
    main()
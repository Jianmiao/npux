"""在真 NPU 上重放 ComfyUI 的采样轨迹，出一张图。

stdin 是 comfy_sample_trace.py 打出的 base64(npz)：每步进 UNet 的 latent、sigma、
每步附加的噪声、cond/uncond 的上下文、adm、以及 ComfyUI 自己跑出的最终 latent。

采样算术完全照抄 k_diffusion 的 sample_euler_ancestral（所以不需要复现 RNG），
只把 UNet 前向换成真 NPU。跑完用 bf16 VAE 解码落 PNG。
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

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def pad8(x):
    """右/下补零到 8 的倍数（comfy 自己按奇数跑，我们 NPU 要静态 8 倍数）。"""
    _b, _c, h, w = x.shape
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    if (ph, pw) == (h, w):
        return x
    return torch.nn.functional.pad(x, (0, pw - w, 0, ph - h))


def ancestral(sigma_from, sigma_to, eta=1.0):
    if not eta:
        return sigma_to, 0.0
    up = min(sigma_to, eta * (sigma_to ** 2 * (sigma_from ** 2 - sigma_to ** 2) / sigma_from ** 2) ** 0.5)
    down = (sigma_to ** 2 - up ** 2) ** 0.5
    return down, up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--lora", default="")
    ap.add_argument("--cfg", type=float, default=1.8)
    ap.add_argument("--steps", type=int, default=0, help="只跑前 N 步（调试）")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "npu_sample.png"))
    ap.add_argument("--vae", default="bfloat16")
    ap.add_argument("--stop-after-sample", action="store_true")
    args = ap.parse_args()

    z = np.load(io.BytesIO(base64.b64decode(sys.stdin.read().strip())))
    xs = z["xs"].astype(np.float32)
    sigmas = z["sigmas"].astype(np.float64)
    noises = z["noises"].astype(np.float32)
    ctx_pos = torch.from_numpy(z["ctx_pos"])
    ctx_neg = torch.from_numpy(z["ctx_neg"])
    y = torch.from_numpy(z["y"])
    ts = z["t"].astype(np.float32)
    final_ref = z["final"].astype(np.float32)
    n = min(len(xs), args.steps or len(xs))
    print(f"轨迹 {len(xs)} 步，本次跑 {n} 步；latent {tuple(xs.shape[2:])}；sigma {sigmas[:3]} ...")

    h, w = xs.shape[2], xs.shape[3]
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8

    loras = None
    if args.lora:
        loras = []
        for spec in args.lora.split(","):
            p, s = spec.rsplit("@", 1)
            loras.append((p, float(s)))
        print(f"LoRA {[(Path(p).name, s) for p, s in loras]}")

    with safe_open(CKPT, framework="pt") as f:
        segs = SC.scan(f)
    t_compile = time.perf_counter()
    blobs, report, wall = SC.compile_parallel(CKPT, segs, (ph, pw), "float16", args.workers, loras=loras)
    print(f"编译 {wall:.0f}s（墙钟，含缓存命中）  blob {sum(len(b) for b in blobs.values())/2**20:.0f} MB")

    rt = zero.Runtime()
    nets = {k: rt.load(b) for k, b in blobs.items()}
    del blobs

    def run(x, t, ctx):
        """跑完整条 UNet 一次，返回 eps 预测（已裁回原尺寸）。"""
        hh = call("conv_in", x=x)
        hs = [hh]
        for name, kind, _p, _ci, _lvl, _co, inames, emit, _xch in segs:
            if kind == "conv_in" or kind in ("mid", "up", "out"):
                continue
            if kind == "res":
                hh = call(name, x=hh, emb=emb)
            elif kind == "tr":
                hh = call(name, x=hh, ctx=ctx)
            else:
                hh = call(name, x=hh)
            if emit:
                hs.append(hh)
        hh = call("mid", x=hh, emb=emb, ctx=ctx)
        skips = list(reversed(hs))
        nup = sum(1 for s in segs if s[1] == "up")
        for i in range(nup):
            hh = call(f"out{i}", x=hh, skip=skips[i], emb=emb, ctx=ctx)
        o = call("out", x=hh)
        return o[:, :, :h, :w]

    def call(name, **kw):
        net = nets[name]
        names = {a.name for a in net.inputs}
        feeds = {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in kw.items() if k in names}
        return torch.from_numpy(next(iter(net.run(feeds).values())))

    # adm：t 走 TimestepEmb，y 走 LabelEmb，与 golden 一致
    from npux.diffusion.unet import LabelEmb, TimestepEmb
    te, le = TimestepEmb(), LabelEmb()
    with safe_open(CKPT, framework="pt") as f:
        g_ = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()  # noqa: E731
        te.l0.weight.data, te.l0.bias.data = g_("time_embed.0.weight"), g_("time_embed.0.bias")
        te.l2.weight.data, te.l2.bias.data = g_("time_embed.2.weight"), g_("time_embed.2.bias")
        le.l0.weight.data, le.l0.bias.data = g_("label_emb.0.0.weight"), g_("label_emb.0.0.bias")
        le.l2.weight.data, le.l2.bias.data = g_("label_emb.0.2.weight"), g_("label_emb.0.2.bias")

    x = torch.from_numpy(xs[0])
    t_all = time.perf_counter()
    for i in range(n):
        t0 = time.perf_counter()
        with torch.no_grad():
            emb = (te(torch.tensor([ts[i]])) + le(y)).numpy()
        xp = pad8(x)
        sig = float(sigmas[i])
        eps_p = run(xp, torch.tensor([ts[i]]), ctx_pos)
        eps_n = run(xp, torch.tensor([ts[i]]), ctx_neg)
        eps = eps_n + args.cfg * (eps_p - eps_n)
        denoised = x - eps * sig
        sd, su = ancestral(sig, float(sigmas[i + 1]))
        d = (x - denoised) / sig
        noise = torch.from_numpy(noises[i])
        x = x + d * (sd - sig) + noise * su
        if i + 1 < n:
            # 下一步的 x 对齐轨迹：只做诊断，不覆盖
            pass
        print(f"  step {i+1}/{n} sigma {sig:7.3f}→{sigmas[i+1]:7.3f} x_absmax {float(x.abs().max()):6.3f} "
              f"{time.perf_counter()-t0:5.1f}s")
    print(f"采样 {n} 步共 {time.perf_counter()-t_all:.0f}s")

    if n == len(xs):
        d = (x.numpy() - final_ref)
        print(f"与 ComfyUI 最终 latent：最大差 {np.abs(d).max():.4e}  "
              f"相对 {np.abs(d).max()/np.abs(final_ref).max():.3e}  RMS {np.sqrt((d**2).mean()):.4e}")
    else:
        print("（未跑满步数，不做最终对拍）")
    if args.stop_after_sample:
        return

    from npux.diffusion.vae import VaeDecoder
    t0 = time.perf_counter()
    dec = VaeDecoder(dtype=args.vae)
    with torch.no_grad():
        img = dec.decode(x)
    img = (img.float() / 2 + 0.5).clamp(0, 1)
    print(f"VAE({args.vae}) 解码 {time.perf_counter()-t0:.1f}s  输出 {tuple(img.shape)}")

    from PIL import Image
    arr = (img[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(out)
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
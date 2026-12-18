"""用 B4 模板常驻 + 零编译换权重跑 ComfyUI 采样轨迹，出 1080×1920 图。

输入与 npu_sample.py 相同：comfy_sample_trace.py 导出的 base64(npz)（也支持 --trace-file）。
差别：UNet 24 段全部读取 artifacts/blobs/136x240_tpl 的模板 blob，按 SegMap 在内存里
重打包 ConstIO；全程不调用 vcl.Compiler。
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npux.diffusion.tpl_runtime import TemplateUNetRuntime  # noqa: E402
from npux.diffusion.unet import LabelEmb, TimestepEmb  # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def pad8(x):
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


def load_trace(args):
    if args.trace_file:
        raw = Path(args.trace_file).read_text(encoding="utf-8").strip()
    else:
        raw = sys.stdin.read().strip()
    return np.load(io.BytesIO(base64.b64decode(raw)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-file", default="")
    ap.add_argument("--lora", default="")
    ap.add_argument("--cfg", type=float, default=1.8)
    ap.add_argument("--steps", type=int, default=0, help="只跑前 N 步（调试）")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "npu_sample_tpl.png"))
    ap.add_argument("--ref-out", default="")
    ap.add_argument("--vae", default="bfloat16")
    ap.add_argument("--stop-after-sample", action="store_true")
    ap.add_argument("--save-latent", default="")
    args = ap.parse_args()

    z = load_trace(args)
    xs = z["xs"].astype(np.float32)
    sigmas = z["sigmas"].astype(np.float64)
    noises = z["noises"].astype(np.float32)
    ctx_pos = torch.from_numpy(z["ctx_pos"])
    ctx_neg = torch.from_numpy(z["ctx_neg"])
    y_pos = torch.from_numpy(z["y_pos"])
    y_neg = torch.from_numpy(z["y_neg"])
    ts = z["t"].astype(np.float32)
    final_ref = z["final"].astype(np.float32)
    n = min(len(xs), args.steps or len(xs))
    print(f"轨迹 {len(xs)} 步，本次跑 {n} 步；latent {tuple(xs.shape[3:])}；sigma {sigmas[:3]} ...", flush=True)

    h, w = xs.shape[3], xs.shape[4]
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    tpl_dir = ROOT / "artifacts" / "blobs" / f"{ph}x{pw}_tpl"
    transpose = False
    if not tpl_dir.exists():
        tdir2 = ROOT / "artifacts" / "blobs" / f"{pw}x{ph}_tpl"
        if tdir2.exists():
            transpose = True
            tpl_dir = tdir2
            tpl_shape = (pw, ph)
        else:
            raise SystemExit(f"缺少模板目录: {tpl_dir} / {tdir2}")
    else:
        tpl_shape = (ph, pw)
    lay_dir = ROOT / "artifacts" / "layout"
    print(f"模板 {tpl_dir.name} shape={tpl_shape} transpose={transpose}", flush=True)
    loras = None
    if args.lora:
        loras = []
        for spec in args.lora.split(","):
            p, s = spec.rsplit("@", 1)
            loras.append((p, float(s)))
        print("LoRA %s" % [(Path(p).name, s) for p, s in loras], flush=True)

    rt = TemplateUNetRuntime(CKPT, str(tpl_dir), str(lay_dir), tpl_shape, loras=loras,
                             transpose=transpose)
    rt.load()
    print("24 段模板重写+加载 %.1fs（零 VCL 编译）" % rt.load_time, flush=True)

    # adm：t 走 TimestepEmb，y 走 LabelEmb，与 golden/ComfyUI 一致
    te, le = TimestepEmb(), LabelEmb()
    with safe_open(CKPT, framework="pt") as f:
        g = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()  # noqa: E731
        te.l0.weight.data, te.l0.bias.data = g("time_embed.0.weight"), g("time_embed.0.bias")
        te.l2.weight.data, te.l2.bias.data = g("time_embed.2.weight"), g("time_embed.2.bias")
        le.l0.weight.data, le.l0.bias.data = g("label_emb.0.0.weight"), g("label_emb.0.0.bias")
        le.l2.weight.data, le.l2.bias.data = g("label_emb.0.2.weight"), g("label_emb.0.2.bias")

    def run_unet(x, ctx, emb):
        if transpose:
            xp = pad8(x.transpose(-1, -2))
            out = rt.run(xp, 0.0, ctx.numpy(), emb=emb.numpy())
            o = torch.from_numpy(out)[:, :, :w, :h].transpose(-1, -2)
        else:
            out = rt.run(pad8(x), 0.0, ctx.numpy(), emb=emb.numpy())
            o = torch.from_numpy(out)[:, :, :h, :w]
        return o

    # ComfyUI 的 xs 记录的是 UNet 实际输入 xc = x_sampler / sqrt(sigma^2+1)
    # （EPS 模型 sigma_data=1）；采样算术必须在还原后的 x_sampler 上做。
    x = torch.from_numpy(xs[0]) * (float(sigmas[0]) ** 2 + 1.0) ** 0.5
    t_all = time.perf_counter()
    for i in range(n):
        t0 = time.perf_counter()
        sig = float(sigmas[i])
        sig_next = float(sigmas[i + 1])
        xc = x / (sig * sig + 1.0) ** 0.5
        with torch.no_grad():
            tt = te(torch.tensor([ts[i]]))
            emb_p = tt + le(y_pos)
            emb_n = tt + le(y_neg)
        t1 = time.perf_counter()
        eps_p = run_unet(xc, ctx_pos, emb_p)
        t2 = time.perf_counter()
        eps_n = run_unet(xc, ctx_neg, emb_n)
        t3 = time.perf_counter()
        eps = eps_n + args.cfg * (eps_p - eps_n)
        denoised = x - eps * sig
        sd, su = ancestral(sig, sig_next)
        if sd == 0.0:
            x = denoised
        else:
            d = (x - denoised) / sig
            noise = torch.from_numpy(noises[i]) if i < len(noises) else torch.zeros_like(x)
            x = x + d * (sd - sig) + noise * su
        diag = ""
        if i + 1 < len(xs):
            xc_next = x / (sig_next * sig_next + 1.0) ** 0.5
            nxt = torch.from_numpy(xs[i + 1])
            diag = f" next_xc_diff {float((xc_next - nxt).abs().max()):.4g}"
        print(f"  step {i+1}/{n} sigma {sig:7.3f}→{sig_next:7.3f} "
              f"epsp {t2-t1:5.1f}s epsn {t3-t2:5.1f}s total {time.perf_counter()-t0:5.1f}s "
              f"eps_absmax {float(eps.abs().max()):6.3f}{diag}", flush=True)
    sample_time = time.perf_counter() - t_all
    print(f"采样 {n} 步共 {sample_time:.1f}s（UNet 调用 {2*n} 次）", flush=True)

    out_latent = x / 0.13025
    if n == len(xs):
        d = out_latent.numpy() - final_ref
        print(f"与 ComfyUI 最终 latent：最大差 {np.abs(d).max():.4e}  "
              f"相对 {np.abs(d).max()/max(np.abs(final_ref).max(),1e-9):.3e}  "
              f"RMS {np.sqrt((d**2).mean()):.4e}", flush=True)
    else:
        print("（未跑满步数，不做最终对拍）", flush=True)
    if args.save_latent:
        np.save(args.save_latent, out_latent.numpy().astype(np.float32))
        print("latent saved", args.save_latent, flush=True)
    if args.stop_after_sample:
        rt.close()
        return

    from npux.diffusion.vae import VaeDecoder
    from PIL import Image

    def decode_and_save(lat, out_path, label):
        t0 = time.perf_counter()
        dec = VaeDecoder(dtype=args.vae)
        with torch.no_grad():
            img = dec.decode(lat)
        img = (img.float() / 2 + 0.5).clamp(0, 1)
        print(f"{label} VAE({args.vae}) 解码 {time.perf_counter()-t0:.1f}s  输出 {tuple(img.shape)}", flush=True)
        arr = (img[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(out)
        print(f"已保存 {out}", flush=True)
        return img

    img = decode_and_save(out_latent, args.out, "NPU")
    if args.ref_out:
        decode_and_save(torch.from_numpy(final_ref), args.ref_out, "REF")
    rt.close()


if __name__ == "__main__":
    main()
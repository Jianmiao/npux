"""用 ComfyUI 自己的采样路径跑一遍基线出图，把每一步的中间量导出来当「神谕」。

导出内容（base64 npz 走 stdout，不落盘）：
  xs      (steps,1,4,H,W) 每步进 UNet 的 latent
  sigmas  (steps+1,)      KSampler 用的 sigma 序列
  noises  (steps,1,4,H,W) 每步 euler_ancestral 附加的噪声
  ctx_pos / ctx_neg (1,77,2048)
  y       (1,2816)
  final   (1,4,H,W)       采样结束的 latent

有了它，NPU 侧只需要替换 UNet 前向，采样算术完全照抄，噪声序列不用复现 RNG。
"""
import argparse
import base64
import io
import sys

sys.path.insert(0, r"D:\ComfyUI_windows_portable_intel\ComfyUI")

import numpy as np
import torch
import comfy.sd
import comfy.utils
import comfy.sample
import comfy.samplers
import comfy.k_diffusion.sampling as KS
import comfy.model_management as mm
import folder_paths

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
LDIR = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras"
POS = ("tsukifox, 1girl, fox ears, animal ear fluff, white hair, very long hair, purple eyes, "
       "hair ornament, star hair ornament, white dress, standing on rooftop, city skyline at dusk, "
       "dramatic clouds, cinematic lighting, masterpiece, best quality, very aesthetic")
NEG = "lowres, worst quality, bad anatomy, bad hands, extra fingers, watermark, text"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1920)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--lora", default="")
    args = ap.parse_args()

    mm.unload_all_models()
    cfg = comfy.sd.load_checkpoint_guess_config(
        CKPT, output_vae=False, output_clip=True,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
    )
    model, clip = cfg[0], cfg[1]

    loras = []
    if args.lora:
        for spec in args.lora.split(","):
            p, s = spec.rsplit("@", 1)
            loras.append((p, float(s)))
    for p, s in loras:
        model, clip = comfy.sd.load_lora_for_models(
            model, clip, comfy.utils.load_torch_file(p, safe_load=True), s, s)

    def enc(text):
        toks = clip.tokenize(text)
        cond, pooled = clip.encode_from_tokens(toks, return_pooled=True)
        return [[cond, {"pooled_output": pooled}]]

    positive, negative = enc(POS), enc(NEG)

    lat = {"samples": torch.zeros((1, 4, args.height // 8, args.width // 8))}
    noise = comfy.sample.prepare_noise(lat["samples"], args.seed)
    lat_samples = lat["samples"]

    unet = model.model.diffusion_model
    rec = {"xs": [], "ctx": [], "y": [], "noises": []}
    orig_fwd = unet.forward

    def fwd(x, timestep, context, y=None, control=None, transformer_options={}, **kw):
        rec["xs"].append(x.detach().float().cpu().numpy().copy())
        rec["ctx"].append(context.detach().float().cpu().numpy().copy())
        rec["y"].append(y.detach().float().cpu().numpy().copy())
        rec.setdefault("t", []).append(float(timestep.reshape(-1)[0]) if hasattr(timestep, "reshape") else float(timestep))
        return orig_fwd(x, timestep, context, y=y, control=control,
                        transformer_options=transformer_options, **kw)

    unet.forward = fwd

    orig_dns = KS.default_noise_sampler

    def dns(x, seed=None):
        f = orig_dns(x, seed=seed)

        def g(sigma, sigma_next):
            n = f(sigma, sigma_next)
            rec["noises"].append(n.detach().float().cpu().numpy().copy())
            return n

        return g

    KS.default_noise_sampler = dns

    out = comfy.sample.sample(
        model, noise, args.steps, args.cfg, "euler_ancestral", "normal",
        positive, negative, lat_samples, denoise=1.0, seed=args.seed, disable_pbar=True,
    )

    KS.default_noise_sampler = orig_dns
    unet.forward = orig_fwd

    xs = np.stack(rec["xs"])          # (steps, 2, 4, H, W) 这一步 ComfyUI 把 cond/uncond 并成一个 batch
    ctxs = rec["ctx"]
    assert xs.shape[1] == 2, xs.shape
    x_step = xs[:, :1]
    # ComfyUI calc_cond_batch 的批顺序是 [uncond, cond]，不是 [cond, uncond]。
    y_all = rec["y"][0]
    assert ctxs[0].shape[0] == 2 and y_all.shape[0] == 2
    ctx_neg = ctxs[0][:1]
    ctx_pos = ctxs[0][1:2]
    y_neg = y_all[:1]
    y_pos = y_all[1:2]

    # sigma 序列直接从 KSampler 取
    ks = comfy.samplers.KSampler(model, steps=args.steps, device=mm.get_torch_device(),
                                 sampler="euler_ancestral", scheduler="normal", denoise=1.0)
    sigmas = ks.sigmas.detach().cpu().numpy().astype(np.float32)

    buf = io.BytesIO()
    np.savez(
        buf,
        xs=x_step.astype(np.float32),
        sigmas=sigmas,
        noises=np.stack(rec["noises"]).astype(np.float32),
        ctx_pos=ctx_pos.astype(np.float32),
        ctx_neg=ctx_neg.astype(np.float32),
        y_pos=y_pos.astype(np.float32),
        y_neg=y_neg.astype(np.float32),
        t=np.array(rec["t"], dtype=np.float32),
        final=out.detach().float().cpu().numpy().astype(np.float32),
    )
    sys.stdout.write(base64.b64encode(buf.getvalue()).decode())
    sys.stderr.write(f"steps {x_step.shape[0]} sigmas {len(sigmas)} latent {tuple(out.shape)} "
                     f"max {float(out.abs().max()):.3f}\n")


if __name__ == "__main__":
    main()
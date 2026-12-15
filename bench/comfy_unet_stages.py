"""自己驱动 ComfyUI 的 UNet（绕开 ModelPatcher），逐段记录 absmax，用于定位与库里实现的差异。

输出（stdout）：每行 "段名 absmax"，最后一行 "驱动一致性 <diff> / ref_max <v>"。
权重保持 checkpoint 原始 dtype（fp16），跑在模型所在设备上（xpu）。
"""

import argparse
import sys

sys.path.insert(0, r"D:\ComfyUI_windows_portable_intel\ComfyUI")

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--t", type=float, default=800.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import comfy.sd
    import folder_paths
    import torch
    from comfy.ldm.modules.diffusionmodules.util import timestep_embedding
    from comfy.model_base import Timestep

    cfg = comfy.sd.load_checkpoint_guess_config(CKPT, output_vae=False, output_clip=True,
                                                embedding_directory=folder_paths.get_folder_paths("embeddings"))
    model, clip = cfg[0], cfg[1]
    unet = model.model.diffusion_model.eval()
    dev = next(unet.parameters()).device
    dt = next(unet.parameters()).dtype
    print(f"# 设备 {dev} dtype {dt}")

    prompt = "1girl, fox ears, purple eyes, white dress, masterpiece, best quality"
    ctx, extra = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))[0]
    pooled = extra["pooled_output"]
    emb_t = Timestep(256)
    flat = torch.flatten(torch.cat([emb_t(torch.Tensor([v])) for v in [512, 512, 0, 0, 512, 512]])).unsqueeze(0)
    y = torch.cat([pooled.cpu(), flat], dim=1).to(dev, dt)
    ctx = ctx.to(dev, dt)

    torch.manual_seed(args.seed)
    x = torch.randn(1, 4, args.latent, args.latent).to(dev, dt)

    def stat(tag, t):
        print(f"{tag} {float(t.abs().max()):.6f}")

    with torch.no_grad():
        emb = unet.time_embed(timestep_embedding(torch.tensor([args.t], device=dev), unet.model_channels).to(dt))
        stat("time_embed", emb)
        emb = emb + unet.label_emb(y)
        stat("emb_total", emb)

        hs = []
        h = x
        for i, module in enumerate(unet.input_blocks):
            h = module(h, emb, ctx)
            stat(f"in{i}", h)
            hs.append(h)
        h = unet.middle_block(h, emb, ctx)
        stat("mid", h)
        for i, module in enumerate(unet.output_blocks):
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, emb, ctx)
            stat(f"out{i}", h)
        final = unet.out(h)
        stat("FINAL", final)

    with torch.no_grad():
        ref = unet(x, torch.tensor([args.t], device=dev, dtype=dt), ctx, y)
    print(f"驱动一致性 {float((final - ref).abs().max()):.3e} / ref_max {float(ref.abs().max()):.6f}")


if __name__ == "__main__":
    main()
"""导出 ComfyUI 关键段的张量（in2/in3/in6/in7），stdin/stdout 只走 base64，不落盘。"""

import argparse
import base64
import io
import sys

sys.path.insert(0, r"D:\ComfyUI_windows_portable_intel\ComfyUI")

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
WANT = {"in4": 4, "in5": 5, "in6": 6, "in7": 7}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--t", type=float, default=800.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import comfy.sd
    import folder_paths
    import numpy as np
    import torch
    from comfy.ldm.modules.diffusionmodules.util import timestep_embedding
    from comfy.model_base import Timestep

    cfg = comfy.sd.load_checkpoint_guess_config(CKPT, output_vae=False, output_clip=True,
                                                embedding_directory=folder_paths.get_folder_paths("embeddings"))
    model, clip = cfg[0], cfg[1]
    unet = model.model.diffusion_model.eval()
    dev = next(unet.parameters()).device
    dt = next(unet.parameters()).dtype

    prompt = "1girl, fox ears, purple eyes, white dress, masterpiece, best quality"
    ctx, extra = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))[0]
    pooled = extra["pooled_output"]
    emb_t = Timestep(256)
    flat = torch.flatten(torch.cat([emb_t(torch.Tensor([v])) for v in [512, 512, 0, 0, 512, 512]])).unsqueeze(0)
    y = torch.cat([pooled.cpu(), flat], dim=1).to(dev, dt)
    ctx = ctx.to(dev, dt)

    torch.manual_seed(args.seed)
    x = torch.randn(1, 4, args.latent, args.latent).to(dev, dt)

    out = {"x": x.float().cpu().numpy(), "ctx": ctx.float().cpu().numpy(),
           "y": y.float().cpu().numpy()}
    with torch.no_grad():
        emb = unet.time_embed(timestep_embedding(torch.tensor([args.t], device=dev), unet.model_channels).to(dt))
        emb = emb + unet.label_emb(y)
        h = x
        for i, module in enumerate(unet.input_blocks):
            if i in (4, 7):
                # 拆开看：先 ResBlock，再 SpatialTransformer
                prev = h
                r = module[0](prev, emb)
                out[f"in{i}_res"] = r.float().cpu().numpy()
                t_ = module[1](r, ctx)
                out[f"in{i}_tr"] = t_.float().cpu().numpy()
            h = module(h, emb, ctx)
            if i in WANT.values():
                out[[k for k, v in WANT.items() if v == i][0]] = h.float().cpu().numpy()

    buf = io.BytesIO()
    np.savez(buf, **out)
    print(base64.b64encode(buf.getvalue()).decode())


if __name__ == "__main__":
    main()
"""8x8 上把 ComfyUI 的 UNet 与库里的 SDXLUNet 逐位对拍（同一份权重、同一份输入）。

ComfyUI 侧：  D:\\...\\python_embeded\\python.exe -s bench\\comfy_unet_golden.py
项目侧：      .venv\\Scripts\\python.exe bench\\unet_vs_golden.py
"""

import argparse
import base64
import io
import sys

sys.path.insert(0, r"D:\ComfyUI_windows_portable_intel\ComfyUI")

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--latent-h", type=int, default=0, help="非方图时给高（已按 8 的倍数补好）")
    ap.add_argument("--latent-w", type=int, default=0, help="非方图时给宽")
    ap.add_argument("--lora", default="", help="path@strength,path@strength")
    args = ap.parse_args()

    import numpy as np
    import torch
    import comfy.sd
    import folder_paths
    from comfy.model_base import Timestep

    cfg = comfy.sd.load_checkpoint_guess_config(CKPT, output_vae=False, output_clip=True,
                                                embedding_directory=folder_paths.get_folder_paths("embeddings"))
    model, clip = cfg[0], cfg[1]
    if args.lora:
        import comfy.utils
        for spec in args.lora.split(","):
            path, s = spec.split("@")
            lora = comfy.utils.load_torch_file(path, safe_load=True)
            model, clip = comfy.sd.load_lora_for_models(model, clip, lora, float(s), float(s))
            print(f"# 已挂 LoRA {path.split(chr(92))[-1]} @ {s}", file=sys.stderr)
    unet = model.model.diffusion_model

    prompt = "1girl, fox ears, purple eyes, white dress, masterpiece, best quality"
    ctx, extra = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))[0]
    pooled = extra["pooled_output"]
    emb_t = Timestep(256)
    flat = torch.flatten(torch.cat([emb_t(torch.Tensor([v])) for v in [512, 512, 0, 0, 512, 512]])).unsqueeze(0)
    y = torch.cat([pooled.cpu(), flat], dim=1).float()

    torch.manual_seed(0)
    lh = args.latent_h or args.latent
    lw = args.latent_w or args.latent
    x = torch.randn(1, 4, lh, lw)

    # 逐块量级：ComfyUI 的执行走的是「原始模块」，实例钩子抓不到，
    # 所以直接类级替换 TimestepEmbedSequential.forward
    import comfy.ldm.modules.diffusionmodules.openaimodel as oa
    logs = []
    _orig = oa.TimestepEmbedSequential.forward

    def _patched(self, x, emb, context=None, *a, **kw):
        out = _orig(self, x, emb, context, *a, **kw)
        t = out[0] if isinstance(out, (tuple, list)) else out
        logs.append((tuple(t.shape), float(t.abs().max())))
        return out

    oa.TimestepEmbedSequential.forward = _patched

    dev = model.load_device
    dt = next(unet.parameters()).dtype
    print(f"权重 dtype {dt}", file=sys.stderr)
    with torch.no_grad():
        out = unet(x.to(dev, dt), torch.tensor([800.0], device=dev, dtype=dt),
                   ctx.to(dev, dt), y.to(dev, dt))
    out = out.float().cpu()
    for i, (shp, mx) in enumerate(logs):
        print(f"  #{i:<3} {str(shp):<22} max {mx:10.2f}", file=sys.stderr)

    buf = io.BytesIO()
    np.savez(buf,
             x=x.numpy(),
             ctx=ctx.float().cpu().numpy(),
             y=y.numpy(),
             out=out.numpy(),
             x_absmax=np.array([float(x.abs().max())]),
             out_absmax=np.array([float(out.abs().max())]))
    print(base64.b64encode(buf.getvalue()).decode())


if __name__ == "__main__":
    main()
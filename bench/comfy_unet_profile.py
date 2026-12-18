"""在 GPU(bf16) 上跑一次真尺寸 UNet，逐块记录 absmax——用来判定 NPU 的 f16 到底卡在哪。

  D:\\ComfyUI_windows_portable_intel\\python_embeded\\python.exe -s bench\\comfy_unet_profile.py
"""

import argparse
import sys

sys.path.insert(0, r"D:\ComfyUI_windows_portable_intel\ComfyUI")

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=1088)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--dtype", default="bf16")
    args = ap.parse_args()

    import torch
    import comfy.sd
    import folder_paths
    from comfy.model_base import Timestep

    cfg = comfy.sd.load_checkpoint_guess_config(
        CKPT, output_vae=False, output_clip=True,
        embedding_directory=folder_paths.get_folder_paths("embeddings"))
    model, clip = cfg[0], cfg[1]
    unet = model.model.diffusion_model
    dev = model.load_device
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    unet = unet.to(dev)
    if args.dtype == "bf16":
        unet = unet.to(torch.bfloat16)

    prompt = "1girl, fox ears, purple eyes, white dress, masterpiece, best quality"
    toks = clip.tokenize(prompt)
    ctx, extra = clip.encode_from_tokens_scheduled(toks)[0]
    pooled = extra["pooled_output"]

    emb = Timestep(256)
    vals = [args.height, args.width, 0.0, 0.0, args.height, args.width]
    flat = torch.flatten(torch.cat([emb(torch.Tensor([v])) for v in vals])).unsqueeze(0)
    y = torch.cat([pooled.cpu(), flat], dim=1)

    lh, lw = args.height // 8, args.width // 8
    lh, lw = (lh + 7) // 8 * 8, (lw + 7) // 8 * 8
    g = torch.Generator().manual_seed(20261214)
    x = torch.randn(1, 4, lh, lw, generator=g)

    x = x.to(dev, dtype=dtype)
    ctx = ctx.to(dev, dtype=dtype)
    y = y.to(dev, dtype=dtype)

    logs = []

    def hook(name):
        def f(mod, inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            logs.append((name, float(t.abs().max()), bool(torch.isnan(t).any())))
        return f

    for i, m in enumerate(unet.input_blocks):
        m.register_forward_hook(hook(f"in{i}"))
    for i, m in enumerate(unet.middle_block if isinstance(unet.middle_block, torch.nn.ModuleList) else [unet.middle_block]):
        m.register_forward_hook(hook(f"mid{i}"))
    for i, m in enumerate(unet.output_blocks):
        m.register_forward_hook(hook(f"out{i}"))

    with torch.no_grad():
        out = unet(x, torch.tensor([999.0], device=dev, dtype=dtype), ctx, y)

    print(f"hooks fired {len(logs)}")
    for name, mx, nan in logs:
        print(f"  {name:<8} max {mx:12.1f} nan {nan}")
    print(f"最终 max {float(out.abs().max()):.2f} nan {bool(torch.isnan(out).any())}")


if __name__ == "__main__":
    main()
"""GPU(Intel Arc XPU) SDXL UNet 单次前向基准（Hyper-SDXL-8steps LoRA@0.8，原生 bf16 / fp16）。

用 ComfyUI 自带 UNet 与 LoRA 合并路径，测稳态 GPU 前向耗时，作为 zero 后端 NPU 对比；
运行：D:\\ComfyUI_windows_portable_intel\\python_embeded\\python.exe -s bench\\bench_gpu_unet_bf16.py
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, r"D:\ComfyUI_windows_portable_intel\ComfyUI")

CKPT = r"H:\Stablediffusion模型\checkpoint\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
LORA = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=1088)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    ap.add_argument("--lora", default=f"{LORA}@0.8")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts", "_z15_gpu_unet.json"))
    args = ap.parse_args()

    import torch
    import comfy.sd
    import comfy.utils
    import folder_paths
    from comfy.model_base import Timestep

    dev = torch.device("xpu")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    print(f"[gpu] dev={torch.xpu.get_device_name(0)} dtype={args.dtype} {args.height}x{args.width}", flush=True)

    t_all = time.perf_counter()
    cfg = comfy.sd.load_checkpoint_guess_config(
        CKPT, output_vae=False, output_clip=True,
        embedding_directory=folder_paths.get_folder_paths("embeddings"))
    model, clip = cfg[0], cfg[1]
    if args.lora:
        for spec in args.lora.split(","):
            p, s = spec.rsplit("@", 1)
            lora = comfy.utils.load_torch_file(p, safe_load=True)
            model, clip = comfy.sd.load_lora_for_models(model, clip, lora, float(s), float(s))
            print(f"[gpu] LoRA {os.path.basename(p)} @ {s}", flush=True)

    patched = model.patch_model()
    unet = patched.diffusion_model
    unet = unet.to(device=dev, dtype=dtype)
    t_load = time.perf_counter() - t_all
    print(f"[gpu] load+patch {t_load:.2f}s", flush=True)

    prompt = "1girl, fox ears, purple eyes, white dress, masterpiece, best quality"
    ctx, extra = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))[0]
    pooled = extra["pooled_output"]
    emb_t = Timestep(256)
    vals = [args.height, args.width, 0, 0, args.height, args.width]
    flat = torch.flatten(torch.cat([emb_t(torch.Tensor([v])) for v in vals])).unsqueeze(0)
    y = torch.cat([pooled.cpu(), flat], dim=1).float()

    lh, lw = args.height // 8, args.width // 8
    g = torch.Generator().manual_seed(20261222)
    x = torch.randn(1, 4, lh, lw, generator=g) * 0.5
    x = x.to(dev, dtype=dtype)
    ctx = ctx.to(dev, dtype=dtype)
    y = y.to(dev, dtype=dtype)
    ts = torch.tensor([800.0], device=dev, dtype=dtype)
    print(f"[gpu] latent={(lh, lw)} ctx={tuple(ctx.shape)} y={tuple(y.shape)}", flush=True)

    times = []
    with torch.no_grad():
        for i in range(args.warmup + args.runs):
            torch.xpu.synchronize()
            t0 = time.perf_counter()
            out = unet(x, ts, ctx, y)
            torch.xpu.synchronize()
            dt = time.perf_counter() - t0
            if i < args.warmup:
                print(f"[gpu] warmup {i+1}: {dt:.3f}s", flush=True)
            else:
                times.append(round(dt, 4))
                print(f"[gpu] run {i-args.warmup+1}/{args.runs}: {dt:.3f}s "
                      f"finite={bool(torch.isfinite(out).all())}", flush=True)

    data = {
        "stage": "Z15-GPU",
        "device": torch.xpu.get_device_name(0),
        "torch": torch.__version__,
        "dtype": args.dtype,
        "height": args.height,
        "width": args.width,
        "latent": [1, 4, lh, lw],
        "lora": os.path.basename(args.lora) if args.lora else None,
        "lora_strength": float(args.lora.rsplit("@", 1)[1]) if args.lora and "@" in args.lora else None,
        "load_s": round(t_load, 3),
        "run_times_s": times,
        "steady_run_s": min(times) if times else None,
        "peak_alloc_mb": round(torch.xpu.max_memory_allocated() / (1024 * 1024), 1),
        "peak_reserved_mb": round(torch.xpu.max_memory_reserved() / (1024 * 1024), 1),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[gpu] SAVED {args.out} steady={data['steady_run_s']}s", flush=True)


if __name__ == "__main__":
    main()
"""把已保存的 latent .npy 用 XPU VAE 解码成 PNG（用于动态权重并行采样离线成图）。"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"E:\Intel NPU推理后端自建")
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--latent", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ref", default="")
a = ap.parse_args()

from npux.diffusion.vae import VaeDecoder
from PIL import Image

lat = np.load(a.latent).astype(np.float32)
t0 = time.perf_counter()
dec = VaeDecoder(dtype="bfloat16", device="xpu")
with torch.no_grad():
    img = dec.decode(torch.from_numpy(lat))
img = (img.float() / 2 + 0.5).clamp(0, 1)
print(f"VAE decode {time.perf_counter()-t0:.1f}s out {tuple(img.shape)}", flush=True)
arr = (img[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(arr).save(a.out)
print("saved", a.out, flush=True)
if a.ref and Path(a.ref).exists():
    ref = np.asarray(Image.open(a.ref).convert("RGB"), dtype=np.float32)
    g = np.asarray(Image.open(a.out).convert("RGB"), dtype=np.float32)
    mae = float(np.abs(g - ref).mean())
    mse = float(((g - ref) ** 2).mean())
    psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-12))
    print(f"vs {a.ref}: MAE {mae:.2f}  PSNR {psnr:.2f} dB", flush=True)
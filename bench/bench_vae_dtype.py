"""VAE 解码按精度分档的性能/精度基准。

回答一个问题：把 VAE 放 GPU、并且用 bf16，到底要付多少代价。

    python bench/bench_vae_dtype.py --size 1080x1920
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from npuforge.diffusion.vae import VaeDecoder, DTYPES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out-dir", default=None, help="给定时导出一张 bf16 PNG 做肉眼检查")
    args = ap.parse_args()

    w, h = (int(v) for v in args.size.split("x")) if "x" in args.size else (int(args.size),) * 2
    lw, lh = w // 8, h // 8
    dev = args.device if (args.device != "xpu" or torch.xpu.is_available()) else "cpu"
    torch.manual_seed(20261215)
    z = torch.randn(1, 4, lh, lw, dtype=torch.float32) * 1.2

    print(f"=== {w}x{h}  潜空间 {lw}x{lh}  设备 {dev} ===")
    print(f"  latent 字节数: {z.numel() * 2 / 1024:.0f} KB (bf16)")

    results = {}
    ref = None
    for name in ("float32", "float16", "bfloat16"):
        dec = VaeDecoder(device=dev, dtype=name)
        for _ in range(args.repeat):
            y, t = dec.timed_decode(z)
        arr = ((y.clamp(-1, 1) + 1) / 2)[0].permute(1, 2, 0).float().cpu().numpy()
        px = (arr * 255).round().astype(np.uint8)
        if ref is None:
            ref = px.astype(np.float32)
        d = np.abs(px.astype(np.float32) - ref)
        mse = float(np.mean((px.astype(np.float32) / 255 - ref / 255) ** 2))
        psnr = 10 * np.log10(1 / max(mse, 1e-12))
        results[name] = (t.seconds, t.peak_gb, d.max(), d.mean(), psnr)
        print(f"  {name:<9} {t.seconds:6.2f}s  峰值 {t.peak_gb:5.2f} GB  "
              f"对拍 f32: 最大 {d.max():.0f}/255 平均 {d.mean():.3f} PSNR {psnr:.2f} dB")
        del dec
        if args.out_dir and name == "bfloat16":
            os.makedirs(args.out_dir, exist_ok=True)
            p = os.path.join(args.out_dir, "vae_gpu_bf16.png")
            Image.fromarray(px).save(p)
            print(f"  导出 -> {p}")

    f32 = results["float32"][0]
    print("\n  相对 f32 的耗时:")
    for k in ("float16", "bfloat16"):
        print(f"    {k:<9} {results[k][0] / f32:.2f}×   "
              f"比 f16 多 {results[k][0] - results['float16'][0]:+.2f}s")

    # 只传 latent 的开销：NPU→GPU 一次拷贝的真实量级
    t0 = time.perf_counter()
    for _ in range(50):
        _ = z.to(dev)
    torch.xpu.synchronize() if dev == "xpu" else None
    print(f"  latent 单次搬运 {((time.perf_counter() - t0) / 50) * 1000:.2f} ms")


if __name__ == "__main__":
    main()
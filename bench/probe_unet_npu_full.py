"""整条 UNet 走段级 NPU：编译 → 常驻 → 端到端对拍。

  .venv\\Scripts\\python.exe bench\\probe_unet_npu_full.py --latent 8 --dtype float16
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npuforge.diffusion.segments import NpuPipeline  # noqa: E402
from npuforge.diffusion.unet import load_sdxl_unet  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--skip-torch-ref", action="store_true")
    args = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        m = load_sdxl_unet(f)
    print(f"装载完成，latent {args.latent}")

    torch.manual_seed(0)
    x = torch.randn(1, 4, args.latent, args.latent)
    ctx = torch.randn(1, 77, 2048) * 0.5
    y = torch.randn(1, 2816)
    t = torch.tensor([800.0])
    with torch.no_grad():
        emb = m.encode_cond(t, y)

    pipe = NpuPipeline(m, latent=args.latent, weight_dtype=args.dtype)
    print(f"共 {len(pipe.segs)} 段")
    wall = pipe.compile_all()
    tot_c = sum(r["compile"] for r in pipe.report)
    print(f"编译总墙钟 {wall:.0f}s（逐段累加 {tot_c:.0f}s）  "
          f"blob 合计 {sum(r['blob_mb'] for r in pipe.report):.0f} MB")

    feeds = {"x": x.numpy(), "emb": emb.numpy(), "ctx": ctx.numpy()}
    t0 = time.perf_counter()
    out = pipe.run(feeds["x"], feeds["emb"], feeds["ctx"])
    print(f"整条 UNet 跑完 {time.perf_counter() - t0:.1f}s  输出 {out.shape}  absmax {np.abs(out).max():.3f}")

    if args.skip_torch_ref:
        return
    t0 = time.perf_counter()
    with torch.no_grad():
        ref = m(x, t, ctx, y).numpy()
    print(f"torch f32 参考 {time.perf_counter() - t0:.1f}s")
    d = np.abs(out - ref)
    print(f"最大误差 {d.max():.4e}  相对 {d.max() / np.abs(ref).max():.3e}  "
          f"平均 {d.mean():.4e}")


if __name__ == "__main__":
    main()
"""单段定位：in8_tr（10 层 1280 transformer）在 f16 下为什么会 NaN，以及
给 GroupNorm 做「预缩放」能不能救。

  .venv\\Scripts\\python.exe bench\\probe_tr_overflow.py --gn-scale 64 --compile
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npux import zero  # noqa: E402
from npux.diffusion import seg_compile as SC  # noqa: E402
from npux.diffusion.segments import compile_segment  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gn-scale", type=float, default=1.0, help="GroupNorm 预缩放倍数（2 的幂）")
    ap.add_argument("--xmax", type=float, default=6500.0)
    ap.add_argument("--ctxmax", type=float, default=124.0)
    args = ap.parse_args()

    import torch.nn as nn
    from safetensors import safe_open
    from npux.diffusion.unet import SDXLUNet

    with safe_open(CKPT, framework="pt") as f:
        segs = SC.scan(f)
        seg = [s for s in segs if s[0] == "in8_tr"][0]
        tr, inames = SC.build(f, seg)

    if args.gn_scale != 1.0:
        s = 1.0 / args.gn_scale
        # StaticGN 是尺度不变的（除 eps 那一项），先缩小再算，平方就不会溢出
        tr.norm.pre_scale = s
        tr.norm.forward = _scaled_gn_forward.__get__(tr.norm, type(tr.norm))

    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 1280, 34, 60, generator=g)
    x = x / x.abs().max() * args.xmax
    ctx = torch.randn(1, 77, 2048, generator=g)
    ctx = ctx / ctx.abs().max() * args.ctxmax
    print(f"x absmax {x.abs().max():.1f}  ctx absmax {ctx.abs().max():.1f}")

    with torch.no_grad():
        ref = tr(x, ctx)
    print(f"torch f32  max {ref.abs().max():10.1f}  nan {int(torch.isnan(ref).sum())}")

    blob, onnx_mb = compile_segment(tr.eval(), inames, [x, ctx], "float16")
    print(f"编译 {onnx_mb/2**20:.0f} MB ONNX -> blob {len(blob)/2**20:.0f} MB")
    net = zero.Runtime().load(blob)
    out = torch.from_numpy(next(iter(net.run({"x": x.numpy(), "ctx": ctx.numpy()}).values())))
    print(f"npu  f16  max {out.abs().max():10.1f}  nan {int(torch.isnan(out).sum())}  "
          f"与 torch 差 {(out - ref).abs().max():.3e}  相对 {(out-ref).abs().max()/ref.abs().max():.2e}")


def _scaled_gn_forward(self, x):
    b, c, h, w = x.shape
    xs = x * self.pre_scale
    y = xs.reshape(b, self.g, c // self.g * h * w)
    y = (y - y.mean(-1, keepdim=True)) / torch.sqrt(y.var(-1, keepdim=True) + self.eps)
    y = y.reshape(b, c, h, w)
    return y * self.weight[None, :, None, None] + self.bias[None, :, None, None]


if __name__ == "__main__":
    main()
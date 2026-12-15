"""拿 ComfyUI 的 golden（stdin base64 npz）与库里的 SDXLUNet 对拍。"""

import base64
import io
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npuforge.diffusion.unet import load_sdxl_unet  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def main():
    z = np.load(io.BytesIO(base64.b64decode(sys.stdin.read().strip())))
    x, ctx, y, out = z["x"], z["ctx"], z["y"], z["out"]
    print(f"golden x {x.shape} ctx {ctx.shape} y {y.shape} out {out.shape} "
          f"x_max {z['x_absmax'][0]:.3f} out_max {z['out_absmax'][0]:.3f}")

    with safe_open(CKPT, framework="pt") as f:
        m = load_sdxl_unet(f)
    with torch.no_grad():
        mine = m(torch.from_numpy(x), torch.tensor([800.0]),
                 torch.from_numpy(ctx), torch.from_numpy(y)).numpy()

    d = np.abs(mine - out)
    print(f"mine out {mine.shape} max {np.abs(mine).max():.3f}")
    print(f"最大差 {d.max():.4e}  相对 {d.max()/np.abs(out).max():.3e}  平均 {d.mean():.4e}")


if __name__ == "__main__":
    main()
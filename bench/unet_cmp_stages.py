"""读 ComfyUI 的段张量，逐段与库里实现对比，定位第一个真正发散的模块。"""

import base64
import io
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from npuforge.diffusion.unet import load_sdxl_unet  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def main():
    z = np.load(io.BytesIO(base64.b64decode(sys.stdin.read().strip())))
    x = torch.from_numpy(z["x"]).float()
    ctx = torch.from_numpy(z["ctx"]).float()
    y = torch.from_numpy(z["y"]).float()

    with safe_open(CKPT, framework="pt") as f:
        m = load_sdxl_unet(f).float()

    with torch.no_grad():
        emb = m.encode_cond(torch.tensor([800.0]), y)
        hs = m.head(x, emb, ctx)      # hs[0]=conv_in, hs[i]=in{i}
        mine = {f"in{i}": hs[i] for i in range(len(hs))}
        for i in (4, 7):
            blk = m.in_blocks[i - 1]      # in_blocks[0] 对应 in1
            r = blk.res(hs[i - 1], emb)
            mine[f"in{i}_res"] = r
            mine[f"in{i}_tr"] = blk.tr(r, ctx)

    for name in ["in4", "in4_res", "in4_tr", "in5", "in6", "in7", "in7_res", "in7_tr"]:
        if name not in z:
            continue
        a, b = mine[name], torch.from_numpy(z[name])
        d = (a - b).abs()
        print(f"{name}: 形状 {tuple(a.shape)} vs {tuple(b.shape)}  "
              f"absmax {float(a.abs().max()):.4f} vs {float(b.abs().max()):.4f}  "
              f"最大差 {float(d.max()):.4e} 相对 {float(d.max() / b.abs().max()):.3e} 平均 {float(d.mean()):.4e}")


if __name__ == "__main__":
    main()
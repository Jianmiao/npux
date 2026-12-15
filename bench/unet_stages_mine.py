"""项目侧逐段 absmax（读 stdin 的 golden npz：x/ctx/y），用于和 ComfyUI 的逐段表比对。"""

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
    t = torch.tensor([800.0])
    print(f"# x {tuple(x.shape)} ctx {tuple(ctx.shape)} y {tuple(y.shape)}")

    with safe_open(CKPT, framework="pt") as f:
        m = load_sdxl_unet(f).float()

    def stat(tag, v):
        print(f"{tag} {float(v.abs().max()):.6f}")

    with torch.no_grad():
        emb = m.encode_cond(t, y)
        stat("time_embed", m.time_embed(t))
        stat("emb_total", emb)

        hs = m.head(x, emb, ctx)
        for i, h in enumerate(hs):
            stat(f"in{i}", h)
        h = m.middle(hs[-1], emb, ctx)
        stat("mid", h)

        skips = list(reversed(hs))
        for i, (blk, s) in enumerate(zip(m.out_blocks, skips)):
            h = blk(h, emb, ctx, s)
            stat(f"out{i}", h)
        final = m.conv_out(torch.nn.functional.silu(m.n_out(h)))
        stat("FINAL", final)


if __name__ == "__main__":
    main()
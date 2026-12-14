"""产出 VAE 精度 A/B 对照图：同一个 latent，分别用 f16 / bf16 / f32 解码。

流程：读一张真实出图 → 用编码器（f32）压成 latent → 三条路径解码 → 存 PNG。
这样差异只来自解码精度，不掺采样噪声。

    python bench/make_vae_ab.py --src <png> --out-dir <dir> --size 1080x1920
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_vae_encode import Enc
from probe_vae_range import Probe


def to_png(y, path):
    img = ((y.clamp(-1, 1) + 1) / 2).clamp(0, 1)
    arr = (img[0].permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--device", default="xpu")
    args = ap.parse_args()

    w, h = (int(v) for v in args.size.split("x"))
    dev = args.device if (args.device != "xpu" or torch.xpu.is_available()) else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    arr = np.asarray(Image.open(args.src).convert("RGB").resize((w, h), Image.LANCZOS),
                     np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)[None].to(dev) * 2 - 1

    enc = Enc(dev, emu="none")
    with torch.no_grad():
        z, _ = enc.encode(x)
    print(f"latent {tuple(z.shape)}  |z|max={z.abs().max().item():.3f}")

    outs = {}
    for tag in ("none", "f16", "bf16"):
        dec = Probe(dev, emu=tag)
        with torch.no_grad():
            y = dec.decode(z)
        name = {"none": "f32", "f16": "f16", "bf16": "bf16"}[tag]
        p = os.path.join(args.out_dir, f"vae_ab_{name}.png")
        outs[name] = to_png(y, p)
        print(f"  {name:<5} -> {p}")

    base = outs["f32"].astype(np.float32)
    for k in ("f16", "bf16"):
        d = np.abs(outs[k].astype(np.float32) - base)
        print(f"  {k:<5} vs f32: 最大差 {d.max():.1f}/255  平均差 {d.mean():.3f}")
    d = np.abs(outs["bf16"].astype(np.float32) - outs["f16"].astype(np.float32))
    print(f"  f16 vs bf16: 最大差 {d.max():.1f}/255  平均差 {d.mean():.3f}  "
          f">2 的像素 {(d > 2).mean() * 100:.3f}%")

    # 差异热图：放大 12 倍，方便看结构差在哪
    heat = np.clip(np.abs(outs["bf16"].astype(np.float32) - outs["f16"].astype(np.float32)) * 12,
                   0, 255).astype(np.uint8)
    hp = os.path.join(args.out_dir, "vae_ab_diff_x12.png")
    Image.fromarray(heat).save(hp)
    print(f"  差异热图（×12）-> {hp}")


if __name__ == "__main__":
    main()
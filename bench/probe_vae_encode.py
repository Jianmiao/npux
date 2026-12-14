"""探针：VAE 编码器在 f16 / bf16 下产出的 latent 差多少。

训练时（kohya mixed_precision=bf16）VAE 是按 bf16 加载的，所以训练用的 latent
是 bf16 编码的产物。这个探针量的是：同一张图，bf16 编码和 f16 编码的 latent
到底差多少，以及相对 latent 本身的标准差是什么量级。

    python bench/probe_vae_encode.py --size 1024
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
EP = "first_stage_model.encoder."
QP = "first_stage_model.quant_conv."
GN_EPS = 1e-6
F16_MAX = 65504.0


class Enc:
    def __init__(self, device="cpu", emu="none"):
        self.dev = torch.device(device)
        self.emu = emu
        self.tdtype = {"none": torch.float32, "f16": torch.float16,
                       "bf16": torch.bfloat16}[emu]
        self.w = {}
        with safe_open(CKPT, framework="pt") as f:
            for k in f.keys():
                if k.startswith(EP):
                    self.w[k[len(EP):]] = f.get_tensor(k).to(self.dev, torch.float32)
                elif k.startswith(QP):
                    self.w["quant_conv." + k[len(QP):]] = f.get_tensor(k).to(self.dev, torch.float32)
        self.range = {}

    def q(self, t):
        return t.to(self.tdtype).float() if self.emu != "none" else t

    def rec(self, name, t):
        self.range[name] = max(self.range.get(name, -1.0), float(t.abs().max()))
        return t

    def conv(self, x, name, pad=1, stride=1):
        y = F.conv2d(x, self.w[name + ".weight"], self.w[name + ".bias"], stride=stride, padding=pad)
        y = self.q(y)
        return self.rec(name, y)

    def gn(self, x, name, groups=32):
        return self.q(F.group_norm(x, groups, self.w[name + ".weight"],
                                   self.w[name + ".bias"], GN_EPS))

    def silu(self, x):
        return self.q(F.silu(x))

    def resnet(self, x, p):
        h = self.conv(self.silu(self.gn(x, p + ".norm1")), p + ".conv1")
        h = self.conv(self.silu(self.gn(h, p + ".norm2")), p + ".conv2")
        self.rec(p + ".conv2", h)
        if p + ".nin_shortcut.weight" in self.w:
            x = self.conv(x, p + ".nin_shortcut", pad=0)
        return self.rec(p + ".out", self.q(x + h))

    def attn(self, x, p, chunk=2048):
        h = self.gn(x, p + ".norm")
        q = self.conv(h, p + ".q", pad=0)
        k = self.conv(h, p + ".k", pad=0)
        v = self.conv(h, p + ".v", pad=0)
        b, c, hh, ww = q.shape
        q = q.reshape(b, c, -1).permute(0, 2, 1)
        k = k.reshape(b, c, -1)
        v = v.reshape(b, c, -1).permute(0, 2, 1)
        scale = c ** -0.5
        outs = []
        for i in range(0, q.shape[1], chunk):
            logits = torch.bmm(q[:, i:i + chunk], k) * scale
            outs.append(torch.bmm(torch.softmax(logits, dim=2), v))
        h_ = torch.cat(outs, 1).permute(0, 2, 1).reshape(b, c, hh, ww)
        h_ = self.conv(h_, p + ".proj_out", pad=0)
        return self.rec(p + ".out", self.q(x + h_))

    def encode(self, img):
        h = self.conv(img, "conv_in")
        for blk in ("down.0", "down.1", "down.2", "down.3"):
            for i in (0, 1):
                h = self.resnet(h, f"{blk}.block.{i}")
            if f"{blk}.downsample.conv.weight" in self.w:
                # LDM 的下采样：右下补一行一列再 stride=2 卷积
                h = F.pad(h, (0, 1, 0, 1), mode="constant", value=0)
                h = self.conv(h, f"{blk}.downsample.conv", pad=0, stride=2)
        h = self.resnet(h, "mid.block_1")
        h = self.attn(h, "mid.attn_1")
        h = self.resnet(h, "mid.block_2")
        h = self.silu(self.gn(h, "norm_out"))
        h = self.conv(h, "conv_out")
        h = self.conv(h, "quant_conv", pad=0)
        return h[:, :4], h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="1024")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--mode", default="none", choices=["none", "f16", "bf16"])
    ap.add_argument("--img", default="", help="可选：读一张真实 PNG，不给就用合成图")
    args = ap.parse_args()

    if "x" in args.size:
        w, h = (int(v) for v in args.size.split("x"))
    else:
        w = h = int(args.size)
    dev = args.device if (args.device != "xpu" or torch.xpu.is_available()) else "cpu"

    if args.img and os.path.exists(args.img):
        from PIL import Image
        arr = np.asarray(Image.open(args.img).convert("RGB").resize((w, h)), np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1)[None].to(dev)
    else:
        g = torch.Generator(device="cpu").manual_seed(20261215)
        base = torch.rand(1, 3, 32, 32, generator=g)
        x = F.interpolate(base, size=(h, w), mode="bicubic").clamp(0, 1).to(dev)
    x = (x * 2 - 1)

    e = Enc(dev, emu=args.mode)
    with torch.no_grad():
        z, full = e.encode(x)

    out = os.path.join(os.path.dirname(__file__), f"_lat_{args.mode}.npy")
    np.save(out, z.detach().cpu().numpy())
    m = z.abs().max().item()
    print(f"=== {w}x{h}  {args.mode}  潜空间 {tuple(z.shape[2:])}  "
          f"|z|max={m:.3f}  std={z.std().item():.4f}  超 f16: {m > F16_MAX}")

    if args.mode == "none":
        top = sorted(e.range.items(), key=lambda kv: -kv[1])[:6]
        print("  编码器 absmax 前六: " + ", ".join(f"{k}={v:.3g}" for k, v in top))
        return

    ref = os.path.join(os.path.dirname(__file__), "_lat_none.npy")
    if os.path.exists(ref):
        a = np.load(ref).astype(np.float32)
        d = np.abs(z.detach().cpu().numpy().astype(np.float32) - a)
        print(f"  与 f32 latent 比: 最大差 {d.max():.5f}  平均差 {d.mean():.5f}  "
              f"相对 std {d.mean() / max(a.std(), 1e-9) * 100:.3f}%")


if __name__ == "__main__":
    main()
"""探针：真实 SDXL VAE 解码器的激活范围，以及 f16 会不会溢出。

权重直接从 checkpoint 里读 `first_stage_model.decoder.*`，不落任何中间文件。
跑 f32 全精度，逐层记录 absmax，对照 f16 的上限 65504；
再跑一遍「每层压回 f16」的模拟，看解码结果和 f32 差多少、有没有死平块。

    python bench/probe_vae_range.py --size 512 --device xpu
    python bench/probe_vae_range.py --size 1080x1920 --device xpu --emu16
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
PREFIX = "first_stage_model.decoder."
F16_MAX = 65504.0
GN_EPS = 1e-6      # LDM 的 VAE 用的是 1e-6，不是 1e-5


class Probe:
    def __init__(self, device="cpu", emu="none"):
        self.dev = torch.device(device)
        self.emu = emu
        self.tdtype = {"none": torch.float32, "f16": torch.float16,
                       "bf16": torch.bfloat16}[emu]
        self.w = {}
        with safe_open(CKPT, framework="pt") as f:
            for k in f.keys():
                if k.startswith(PREFIX):
                    self.w[k[len(PREFIX):]] = f.get_tensor(k).to(self.dev, torch.float32)
        self.range = {}

    # --- 基础件 ---------------------------------------------------------
    def q16(self, t):
        """模拟低精度数据通路：每步都把张量压回目标精度再抬起来。"""
        return t.to(self.tdtype).float() if self.emu != "none" else t

    def rec(self, name, t):
        m = float(t.abs().max())
        if m > self.range.get(name, -1.0):
            self.range[name] = m
        return t

    def conv(self, x, name, pad=1):
        w = self.w[name + ".weight"]
        b = self.w[name + ".bias"]
        y = F.conv2d(x, w, b, stride=1, padding=pad)
        return self.q16(y)

    def gn(self, x, name, groups=32):
        y = F.group_norm(x, groups, self.w[name + ".weight"], self.w[name + ".bias"], GN_EPS)
        return self.q16(y)

    def silu(self, x):
        return self.q16(F.silu(x))

    # --- 结构 -----------------------------------------------------------
    def resnet(self, x, p):
        h = self.conv(self.silu(self.gn(x, p + ".norm1")), p + ".conv1")
        h = self.conv(self.silu(self.gn(h, p + ".norm2")), p + ".conv2")
        self.rec(p + ".conv2", h)
        if p + ".nin_shortcut.weight" in self.w:
            x = self.conv(x, p + ".nin_shortcut", pad=0)
        y = self.q16(x + h)
        return self.rec(p + ".out", y)

    def attn(self, x, p, chunk=1024):
        h = self.gn(x, p + ".norm")
        q = self.conv(h, p + ".q", pad=0)
        k = self.conv(h, p + ".k", pad=0)
        v = self.conv(h, p + ".v", pad=0)
        b, c, hh, ww = q.shape
        q = q.reshape(b, c, -1).permute(0, 2, 1)     # b, hw, c
        k = k.reshape(b, c, -1)                      # b, c, hw
        v = v.reshape(b, c, -1).permute(0, 2, 1)     # b, hw, c
        scale = c ** -0.5
        outs = []
        for i in range(0, q.shape[1], chunk):
            qi = q[:, i:i + chunk]
            logits = torch.bmm(qi, k) * scale
            self.rec(p + ".logits", logits)
            w_ = torch.softmax(logits, dim=2)
            outs.append(torch.bmm(w_, v))
        h_ = torch.cat(outs, dim=1).permute(0, 2, 1).reshape(b, c, hh, ww)
        h_ = self.conv(h_, p + ".proj_out", pad=0)
        y = self.q16(x + h_)
        return self.rec(p + ".out", y)

    def upsample(self, x, p):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x, p + ".conv")

    def decode(self, z):
        h = self.conv(z, "conv_in")
        self.rec("conv_in", h)
        h = self.resnet(h, "mid.block_1")
        h = self.attn(h, "mid.attn_1")
        h = self.resnet(h, "mid.block_2")
        for blk in ("up.3", "up.2", "up.1", "up.0"):
            for i in (0, 1, 2):
                h = self.resnet(h, f"{blk}.block.{i}")
            if f"{blk}.upsample.conv.weight" in self.w:
                h = self.upsample(h, f"{blk}.upsample")
                self.rec(f"{blk}.upsample", h)
        h = self.silu(self.gn(h, "norm_out"))
        self.rec("norm_out+silu", h)
        y = self.conv(h, "conv_out")
        return self.rec("conv_out", y)


def dead_blocks(img, block=8):
    """8×8 分块里像素全一样的比例，用来量化"死色块"。"""
    b, c, h, w = img.shape
    h2, w2 = h // block * block, w // block * block
    x = img[:, :, :h2, :w2].reshape(b, c, h2 // block, block, w2 // block, block)
    var = x.var(dim=(3, 5))
    return float((var < 1e-12).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="512", help="512 或 1080x1920")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--emu", default="none", choices=["none", "f16", "bf16"])
    ap.add_argument("--compare", action="store_true", help="和 _vae_ref.npy 对比")
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    if "x" in args.size:
        w, h = (int(v) for v in args.size.split("x"))
    else:
        w = h = int(args.size)
    lw, lh = w // 8, h // 8
    torch.manual_seed(args.seed)
    z = torch.randn(1, 4, lh, lw, device=args.device, dtype=torch.float32) * 1.2

    dev = args.device if (args.device != "xpu" or torch.xpu.is_available()) else "cpu"
    p = Probe(dev, emu=args.emu)
    t0 = time.time()
    with torch.no_grad():
        y = p.decode(z)
    img = (y.clamp(-1, 1) + 1) / 2
    dt = time.time() - t0

    tag = {"none": "f32", "f16": "f16 模拟", "bf16": "bf16 模拟"}[args.emu]
    print(f"\n=== {w}x{h}  潜空间 {lw}x{lh}  {tag}  {dev}  {dt:.1f}s  峰值显存 "
          f"{torch.xpu.max_memory_allocated()/2**30:.2f} GB" if dev == "xpu" else
          f"\n=== {w}x{h}  {tag}  {dt:.1f}s")

    top = sorted(p.range.items(), key=lambda kv: -kv[1])
    print("  absmax 前十:")
    for k, v in top[:10]:
        flag = "  ← 超 f16!" if v > F16_MAX else ""
        print(f"    {k:<34} {v:>12.4g}{flag}")
    over = [(k, v) for k, v in p.range.items() if v > F16_MAX]
    print(f"  超 65504 的张量: {len(over)}/{len(p.range)}")
    print(f"  输出: 范围 [{float(img.min()):.4f}, {float(img.max()):.4f}]  "
          f"均值 {float(img.mean()):.4f}  死平块 {dead_blocks(y)*100:.3f}%")

    ref_path = os.path.join(os.path.dirname(__file__), "_vae_ref.npy")
    cur = img.detach().cpu().numpy().astype(np.float16)
    if args.emu == "none":
        np.save(ref_path, cur)
        print("  参考图已存 bench/_vae_ref.npy（临时，对比完删）")
    elif args.compare and os.path.exists(ref_path):
        ref = np.load(ref_path).astype(np.float32)
        a = cur.astype(np.float32)
        d = np.abs(a - ref) * 255.0
        mse = float(np.mean((a - ref) ** 2))
        psnr = 10 * np.log10(1.0 / max(mse, 1e-12))
        print(f"  对比 f32 参考: 最大差 {d.max():.2f}/255  平均差 {d.mean():.3f}  "
              f">2 的像素 {(d > 2).mean()*100:.3f}%  PSNR {psnr:.2f} dB")


if __name__ == "__main__":
    main()

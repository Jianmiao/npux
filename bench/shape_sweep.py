"""尺寸扫描：invocation 条数 / ConstIO / KernelParams 随 H,W 怎么长。"""
from __future__ import annotations

import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from npux.diffusion import seg_compile as SC       # noqa: E402
from npux.diffusion.elf import Elf                 # noqa: E402
from npux.diffusion.segments import compile_segment  # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")

SHAPES = [(8, 8), (16, 16), (32, 32), (64, 64), (64, 128),
          (128, 128), (135, 240)]


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()

    print("%-10s %6s %8s %10s %10s %10s %10s"
          % ("shape", "inv", "inv/16", "KernelParams", "ConstIO", "dma0", "DPUInv"))
    prev = None
    for h, w in SHAPES:
        torch.manual_seed(0)
        blob = compile_segment(mod, inames,
                               [torch.randn(1, 320, h, w), torch.randn(1, 1280)],
                               "float16")[0]
        e = Elf(blob)
        inv = len(e.data(".text.ActKernelInvocations")) // 64
        kp = len(e.data(".text.KernelParams"))
        cio = len(e.data(".data.ConstIO"))
        dma0 = len(e.data(".text.dmaTasks0"))
        dpu = len(e.data(".text.DPUInvariants"))
        print("%-10s %6d %8.3f %10d %10d %10d %10d"
              % ("%dx%d" % (h, w), inv, inv / 32, kp, cio, dma0, dpu))
        prev = inv


if __name__ == "__main__":
    main()
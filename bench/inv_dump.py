"""把 ActKernelInvocations 的 64 B 记录按 u32 展开，两个 shape 对照。"""
from __future__ import annotations

import os
import struct
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from npux.diffusion import seg_compile as SC       # noqa: E402
from npux.diffusion.elf import Elf                 # noqa: E402
from npux.diffusion.segments import compile_segment  # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def build(h, w):
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    return compile_segment(mod, inames,
                           [torch.randn(1, 320, h, w), torch.randn(1, 1280)],
                           "float16")[0]


def dump(tag, buf, count):
    n = len(buf) // 64
    print("--- %s  共 %d 条 ---" % (tag, n))
    print("idx | " + " ".join("w%-2d" % i for i in range(16)))
    for i in range(min(count, n)):
        w = struct.unpack_from("<16I", buf, i * 64)
        print("%3d | " % i + " ".join("%-4d" % v if v < 100000 else "%-#4x" % v
                                      for v in w))


def main():
    a = Elf(build(8, 8)).data(".text.ActKernelInvocations")
    b = Elf(build(135, 240)).data(".text.ActKernelInvocations")
    dump("8x8", a, 8)
    dump("135x240 前 20 条", b, 20)
    print("\n135x240 尾部 6 条:")
    n = len(b) // 64
    for i in range(n - 6, n):
        w = struct.unpack_from("<16I", b, i * 64)
        print("%3d | " % i + " ".join("%-4d" % v if v < 100000 else "%-#4x" % v
                                      for v in w))


if __name__ == "__main__":
    main()
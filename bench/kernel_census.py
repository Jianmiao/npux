"""KernelText 内部结构普查：是否内含 ELF / 是否有内核目录表。"""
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


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    blob = compile_segment(mod, inames,
                           [torch.randn(1, 320, 8, 8), torch.randn(1, 1280)],
                           "float16")[0]
    e = Elf(blob)
    kt = e.data(".text.KernelText")
    print("KernelText %d B" % len(kt))
    for b in range(0, 128, 32):
        chunk = kt[b:b + 32]
        print("%4d  %s  %s" % (b, " ".join("%02x" % c for c in chunk),
                               "".join(chr(c) if 32 <= c < 127 else "." for c in chunk)))
    magic = b"\x7fELF"
    pos, hits = 0, []
    while True:
        i = kt.find(magic, pos)
        if i < 0:
            break
        hits.append(i)
        pos = i + 1
    print("\n内部 ELF magic 命中 %d 处：%s" % (len(hits), hits[:40]))

    print("\nKernelParams %d B 头 96 B:" % len(e.data(".text.KernelParams")))
    kp = e.data(".text.KernelParams")
    for b in range(0, 96, 16):
        print("  %s" % " ".join("%02x" % c for c in kp[b:b + 16]))

    for name in (".text.ActKernelRanges", ".text.ActKernelInvocations",
                 ".text.DPUVariants", ".text.DPUIinvariants"):
        d = e.data(name)
        print("\n%s %d B" % (name, len(d)))
        for b in range(0, min(64, len(d)), 16):
            print("  %s" % " ".join("%02x" % c for c in d[b:b + 16]))


if __name__ == "__main__":
    main()
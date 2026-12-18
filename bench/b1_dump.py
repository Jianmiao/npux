"""B1：解 ActKernelRanges / dmaTasks0 / KernelParams 的记录结构。"""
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


def u32s(buf, n=None, off=0):
    n = (len(buf) - off) // 4 if n is None else n
    return list(struct.unpack_from("<%dI" % n, buf, off))


def main():
    ea = Elf(build(8, 8))
    eb = Elf(build(135, 240))

    # 1) ActKernelRanges: 16 B 记录
    print("=== ActKernelRanges 16B 记录")
    for tag, e in (("8x8", ea), ("135x240", eb)):
        d = e.data(".text.ActKernelRanges")
        recs = [struct.unpack_from("<4I", d, i * 16) for i in range(len(d) // 16)]
        print("%-8s 共 %d 条" % (tag, len(recs)))
        for r in recs[:6]:
            print("   %s" % (r,))
        keys = sorted(set(r[3] for r in recs))
        print("   w3(第三字段)唯一值 %d 个: %s" % (len(keys), keys[:12]))
        if tag == "8x8":
            small = recs
    sb = {struct.unpack_from("<4I", eb.data(".text.ActKernelRanges"), i * 16)
          for i in range(len(eb.data(".text.ActKernelRanges")) // 16)}
    miss = [r for r in small if r not in sb]
    print("   小图 48 条里，大图缺 %d 条: %s" % (len(miss), miss[:6]))

    # 2) dmaTasks0: 128 B 记录
    print("\n=== dmaTasks0 128B 记录（前 3 条）")
    for tag, e in (("8x8", ea), ("135x240", eb)):
        d = e.data(".text.dmaTasks0")
        print("%s 共 %d 条" % (tag, len(d) // 128))
        for i in range(3):
            w = u32s(d, 32, i * 128)
            print("  rec%d: %s" % (i, " ".join(str(v) for v in w[:16])))
            print("        %s" % " ".join(str(v) for v in w[16:]))

    # 3) KernelParams
    print("\n=== KernelParams")
    for tag, e in (("8x8", ea), ("135x240", eb)):
        d = e.data(".text.KernelParams")
        w = u32s(d)
        print("%s %d B = %d 个 u32；0x4321 出现 %d 次；非零占比 %.2f"
              % (tag, len(d), len(w), w.count(0x4321),
                 sum(1 for v in w if v) / len(w)))
        for i in range(0, 60, 10):
            print("   %3d: %s" % (i, " ".join("%-6d" % v for v in w[i:i + 10])))


if __name__ == "__main__":
    main()
"""记录探针：自动找各调度段的记录步长与索引字段。

对每个候选步长 s 与字段偏移 o，检查该列是否等于 0..n-1（连续索引），
或是否严格非降且取值个数=n。用来给 B1 的字段解码开个头。
"""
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

SEGS = [".text.ActKernelRanges", ".text.ActKernelInvocations",
        ".text.dmaTasks0", ".text.dmaTasks1", ".text.BarrierConfigs",
        ".text.DPUVariants", ".text.DPUInvariants", ".text.KernelParams"]


def build(h, w):
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    return compile_segment(mod, inames,
                           [torch.randn(1, 320, h, w), torch.randn(1, 1280)],
                           "float16")[0]


def column_ok(vals):
    n = len(vals)
    if n < 2:
        return False
    if vals == list(range(n)):
        return True
    return all(vals[i] <= vals[i + 1] for i in range(n - 1)) and len(set(vals)) == n


def probe(name, buf, strides=range(8, 65, 4)):
    out = []
    for s in strides:
        if len(buf) % s:
            continue
        n = len(buf) // s
        if n < 4 or n > 100000:
            continue
        for o in range(0, s - 3, 4):
            col = [struct.unpack_from("<I", buf, i * s + o)[0] for i in range(n)]
            if column_ok(col):
                out.append((s, o, n, col[:3], col[-1]))
    return out


def main():
    a = Elf(build(8, 8))
    b = Elf(build(135, 240))
    for name in SEGS:
        da, db = a.data(name), b.data(name)
        ra, rb = probe(name, da), probe(name, db)
        print("\n=== %s  8x8=%d  135x240=%d" % (name, len(da), len(db)))
        if not ra:
            print("  小图: 未找到索引列")
        for s, o, n, head, tail in ra[:6]:
            n2 = [x for x in rb if x[0] == s and x[1] == o]
            print("  小图 stride=%d off=%d n=%d %s..%s | 大图同 stride 命中 %s"
                  % (s, o, n, head, tail,
                     ("n=%d %s..%s" % (n2[0][2], n2[0][3], n2[0][4])) if n2 else "无"))


if __name__ == "__main__":
    main()
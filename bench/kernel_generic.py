"""判定：blob 里的 kernel 代码是否按 shape 特化。

同一段（in1_res）在两个分辨率各编一次，逐段比 md5：
  * 若 .text.* 的 kernel 段逐字节相同 → kernel 通用，只是调度/参数不同 → 路线 B 可行
  * 若 kernel 段每次不同 → kernel 按 shape 特化 → B 需要自带 kernel 库
"""
from __future__ import annotations

import hashlib
import os
import sys
import time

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
    x = [torch.randn(1, 320, h, w), torch.randn(1, 1280)]
    t0 = time.perf_counter()
    blob = compile_segment(mod, inames, x, "float16")[0]
    return blob, time.perf_counter() - t0


def md5(b):
    return hashlib.md5(b).hexdigest()[:12]


def main():
    a, ta = build(8, 8)
    print("8x8 编译 %.1fs  blob %.1f MB" % (ta, len(a) / 2**20), flush=True)
    b, tb = build(135, 240)
    print("135x240 编译 %.1fs  blob %.1f MB" % (tb, len(b) / 2**20), flush=True)

    ea, eb = Elf(a), Elf(b)
    sa = {s.name: s.size for s in ea.sections}
    sb = {s.name: s.size for s in eb.sections}
    print("\n%-28s %10s %10s %s" % ("段", "8x8", "135x240", "结论"))
    for name in sa:
        if name not in sb:
            print("%-28s %10d %10s 仅小图有" % (name, sa[name], "-"))
            continue
        da, db = ea.data(name), eb.data(name)
        same = da == db
        print("%-28s %10d %10d %s" % (name, len(da), len(db),
                                      "逐字节相同" if same else "不同"))
    only = [n for n in sb if n not in sa]
    if only:
        print("仅大图有的段:", only)


if __name__ == "__main__":
    main()
"""验证 in1_res.c2（同为 320->320 3x3）：锚点是否可用、能否复用 c1 的相对布局。

用法：
    python bench\probe_conv2.py anchors   # 只探 c2 的 320 个锚点，写 json
    python bench\probe_conv2.py verify    # 用 c1 的 exact_maps + c2 锚点重打，比重编
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
import probe_conv_layout as P
from npux.diffusion import constio as C
from npux.diffusion.segments import compile_segment


def main(mode):
    mod, inames, x = P.load()
    base = mod.c2.weight.detach().clone()
    if mode == "anchors":
        w = base.clone()
        for o in range(320):
            w[o, 0, 0, 0] = 2048.0 + 2.0 * o
        mod.c2.weight.data = w
        ci = compile_segment(mod, inames, x, "float16")
        ci = C.get_section(ci[0], ".data.ConstIO")
        an = []
        for o in range(320):
            hit = P.find(ci, 2048.0 + 2.0 * o, 0, len(ci))
            an.append(hit[0] if hit else None)
        print("c2 锚点命中 %d/320" % sum(1 for a in an if a is not None))
        d = P.loadjson()
        d["anchors_c2"] = an
        P.save(d)
        print("首尾锚点", an[0], an[-1])
        return

    d = P.loadjson()
    an = d["anchors_c2"]
    lay = C.ConvLayout(an, d["exact_maps"])
    blob0 = compile_segment(mod, inames, x, "float16")[0]
    wn = (base * 1.05 - 0.003).clone()
    mod.c2.weight.data = wn
    blob1 = compile_segment(mod, inames, x, "float16")[0]
    mod.c2.weight.data = base
    patched = C.patch_conv320(blob0, wn.numpy(), lay)
    diff = sum(1 for i in range(len(blob1)) if patched[i] != blob1[i])
    print("c2 复用 c1 布局：差异字节 %d（blob %d B）" % (diff, len(blob1)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "verify")
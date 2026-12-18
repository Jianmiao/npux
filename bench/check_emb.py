"""核对 emb.weight 两个半区的真实内容：行基址处的 1280 值到底对应哪一行。"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section                   # noqa: E402
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    blob = compile_segment(mod, inames,
                           [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)],
                           "float16")[0]
    ci = np.frombuffer(get_section(blob, ".data.ConstIO"), "<f2").view(np.uint16)
    w = np.float16(dict(mod.named_parameters())["emb.weight"].detach().numpy())
    wb = w.view(np.uint16)

    for base, tag in ((219376, "B 区(行 0 起点)"), (14576, "A 区(行 160 起点)")):
        seg_ = ci[base:base + 1280]
        eq = seg_ == wb[0]
        print("%s base=%d：与 row0 逐值命中 %d/1280" % (tag, base, int(eq.sum())))
        for r in (0, 1, 160, 161):
            print("   与 row%-4d 命中 %d" % (r, int((ci[base:base + 1280] == wb[r]).sum())))
        # 是否只是列旋转
        best = max(((int((ci[base:base + 1280] == np.roll(wb[0], s)).sum()), s)
                    for s in range(0, 1280, 16)))
        print("   列旋转最佳：命中 %d（shift=%d）" % (best[0], best[1]))

    # 整块统计：A 区 204800 值对应哪些行
    A = ci[14576:14576 + 204800].reshape(160, 1280)
    hits = []
    for r in range(0, 320, 20):
        hits.append((r, int((A[:160] == wb[r][None, :]).all(1).sum())))
    print("A 区 160 行逐行完全匹配到的 row 号：%s" % hits)


if __name__ == "__main__":
    main()
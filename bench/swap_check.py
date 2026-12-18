"""功能级换权重：把 c1/c2 的权重换成另一套（通道错位），不重编译直接跑 NPU。

判据：NPU 输出 == torch 用同一套新权重的输出（不是和原图比）。
这一关过了，才说明布局资产在「跑起来」的意义上是对的。
"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux import zero                                      # noqa: E402
from npux.diffusion import seg_compile as SC                # noqa: E402
from npux.diffusion.constio import ConvLayout, patch_conv320  # noqa: E402
from npux.diffusion.segments import compile_segment          # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LAY_C1 = os.path.join(ROOT, "artifacts", "layout", "in1_res.json")
LAY_C2 = os.path.join(ROOT, "artifacts", "layout", "in1_res_c2_weight.json")


def cmp(tag, ref, y):
    r, q = ref.reshape(-1), np.asarray(y, np.float32).reshape(-1)
    n = min(r.size, q.size)
    r, q = r[:n], q[:n]
    cos = float(r @ q / (np.linalg.norm(r) * np.linalg.norm(q) + 1e-12))
    rel = float(np.linalg.norm(r - q) / (np.linalg.norm(r) + 1e-12))
    print("%s: max|Δ|=%.4g  cos=%.6f  相对L2=%.3e" % (tag, float(np.abs(r - q).max()), cos, rel))
    return cos, rel


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()

    x1 = torch.randn(1, 320, 8, 8)
    x2 = torch.randn(1, 1280)

    # 新权重：out 通道整体错位 11，纯结构改变，不是数值扰动
    mod2 = copy.deepcopy(mod)
    perm = torch.roll(torch.arange(320), 11)
    with torch.no_grad():
        mod2.c1.weight.copy_(mod.c1.weight[perm])
        mod2.c2.weight.copy_(mod.c2.weight[perm])
    new_c1 = mod2.c1.weight.detach().numpy()
    new_c2 = mod2.c2.weight.detach().numpy()

    blob = compile_segment(mod, inames, [x1, x2], "float16")[0]
    lay1 = ConvLayout.from_json(LAY_C1)
    lay2 = ConvLayout.from_json(LAY_C2, key_maps="rel")
    print("布局: c1 anchors=%d rel=%d  c2 anchors=%d rel=%d"
          % (len(lay1.anchors), len(lay1.rel), len(lay2.anchors), len(lay2.rel)))

    swapped = patch_conv320(blob, new_c1, lay1)
    swapped = patch_conv320(swapped, new_c2, lay2)

    rt = zero.Runtime()
    with torch.no_grad():
        ref_old = mod(x1, x2)
        ref_new = mod2(x1, x2)
    ref_old = (ref_old if isinstance(ref_old, torch.Tensor) else ref_old[0]).numpy()
    ref_new = (ref_new if isinstance(ref_new, torch.Tensor) else ref_new[0]).numpy()
    print("换权重前后 torch 自身差异（应明显非零）: max|Δ|=%.4g"
          % float(np.abs(ref_old - ref_new).max()))

    g = rt.load(blob)
    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, [x1, x2])}
    out = g.run(feeds)
    cmp("原始 blob（原权重）", ref_old, list(out.values())[0])
    g.close()

    g = rt.load(swapped)
    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, [x1, x2])}
    out = g.run(feeds)
    cmp("重打后 blob（新权重）", ref_new, list(out.values())[0])
    g.close()


if __name__ == "__main__":
    main()
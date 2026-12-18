"""哪些参数真正参与计算？逐个扰动，看 NPU 输出是否改变。

对 segmap 未覆盖的参数：把它们整体加一个大偏移后重新编译并运行，
输出若完全不变 → 说明这些参数被编译器折叠/忽略，换权重时不必管。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux import zero                                          # noqa: E402
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
TARGETS = ["n1.weight", "c1.bias", "emb.weight", "emb.bias", "c2.bias", "n2.weight"]


def run(blob, x1, x2):
    rt = zero.Runtime()
    g = rt.load(blob)
    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, [x1, x2])}
    out = list(g.run(feeds).values())[0]
    g.close()
    return np.asarray(out, np.float32).reshape(-1)


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x1 = torch.randn(1, 320, 135, 240)
    x2 = torch.randn(1, 1280)

    base = compile_segment(mod, inames, [x1, x2], "float16")[0]
    y0 = run(base, x1, x2)
    print("基线输出 %d 值，mean %.5f" % (y0.size, y0.mean()))

    for name in TARGETS:
        mod2 = type(mod)(*[]) if False else mod
        # 复制一份模块，扰动目标参数
        import copy
        m2 = copy.deepcopy(mod)
        with torch.no_grad():
            t = m2.get_parameter(name)
            t.add_(3.0)
        blob = compile_segment(m2, inames, [x1, x2], "float16")[0]
        y1 = run(blob, x1, x2)
        d = float(np.abs(y1 - y0).max())
        rel = float(np.linalg.norm(y1 - y0) / (np.linalg.norm(y0) + 1e-12))
        print("  扰动 %-12s → max|Δ|=%.4g  相对变化=%.3e  %s"
              % (name, d, rel, "参与计算" if rel > 1e-6 else "似乎被忽略"))


if __name__ == "__main__":
    main()
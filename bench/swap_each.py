"""逐个参数单独换权对拍：定位是哪个参数的布局还有偏差。"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux import zero                                             # noqa: E402
from npux.diffusion import seg_compile as SC                     # noqa: E402
from npux.diffusion.constio import get_section, patch_section     # noqa: E402
from npux.diffusion.layout import SegMap                         # noqa: E402
from npux.diffusion.segments import compile_segment              # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
SEG = os.path.join(ROOT, "artifacts", "layout", "in1_res_segmap_v2_135x240.json")


def run(blob, feeds):
    rt = zero.Runtime()
    g = rt.load(blob)
    f = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, feeds)}
    out = list(g.run(f).values())[0]
    g.close()
    return np.asarray(out, np.float32).reshape(-1)


def score(y, ref):
    n = min(y.size, ref.size)
    y, ref = y[:n], ref[:n]
    cos = float(y @ ref / (np.linalg.norm(y) * np.linalg.norm(ref) + 1e-12))
    rel = float(np.linalg.norm(y - ref) / (np.linalg.norm(ref) + 1e-12))
    return cos, rel


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x1 = torch.randn(1, 320, 135, 240)
    x2 = torch.randn(1, 1280)
    blob = compile_segment(mod, inames, [x1, x2], "float16")[0]
    ci = get_section(blob, ".data.ConstIO")
    sm = SegMap.from_json(SEG)
    gen = torch.Generator().manual_seed(11)
    mode = sys.argv[1] if len(sys.argv) > 1 else "random"
    print("模式：%s" % mode)
    print("%-12s %-9s %-9s" % ("参数", "cos", "相对L2"))
    for name in sm.items:
        mB = copy.deepcopy(mod)
        with torch.no_grad():
            p = mB.get_parameter(name)
            if mode == "scale":        # 小幅缩放：只改一点点，检验是否放大误差
                p.mul_(1.02)
            elif mode == "noise":      # 同尺度微扰：幅度与原始相当
                p.add_(torch.randn(p.shape, generator=gen) * 0.01 * float(p.std()))
            else:
                p.copy_(torch.randn(p.shape, generator=gen) * float(p.std())
                        + float(p.mean()))
        with torch.no_grad():
            yref = mB(x1, x2)
        if isinstance(yref, tuple):
            yref = yref[0]
        buf = bytearray(ci)
        sm.items[name].pack(buf if name.endswith("bias") and sm.items[name].kind == "bias"
                            else np.frombuffer(buf, "<f2"),
                            {name: mB.get_parameter(name).detach().numpy()}[name])
        y = run(patch_section(blob, ".data.ConstIO", bytes(buf)), [x1, x2])
        cos, rel = score(y, yref.numpy().reshape(-1))
        print("%-12s %-9.7f %-9.4e" % (name, cos, rel))


if __name__ == "__main__":
    main()
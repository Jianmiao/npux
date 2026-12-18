"""真尺寸功能换权重：c1（有按通道映射时也含 c2）换一套权重，不重编译跑 NPU。

python bench/swap_check_135.py --h 135 --w 240 [--with-c2]
"""
from __future__ import annotations

import argparse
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
from npux.diffusion.constio import PerChanLayout, patch_conv320  # noqa: E402
from npux.diffusion.segments import compile_segment          # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def chan_json(seg, tensor, h, w):
    return os.path.join(ROOT, "artifacts", "layout",
                        "%s_%s_chan_%dx%d.json" % (seg, tensor.replace(".", "_"), h, w))


def cmp(tag, ref, y):
    r, q = ref.reshape(-1), np.asarray(y, np.float32).reshape(-1)
    n = min(r.size, q.size)
    r, q = r[:n], q[:n]
    cos = float(r @ q / (np.linalg.norm(r) * np.linalg.norm(q) + 1e-12))
    rel = float(np.linalg.norm(r - q) / (np.linalg.norm(r) + 1e-12))
    print("%s: max|Δ|=%.4g  cos=%.6f  相对L2=%.3e"
          % (tag, float(np.abs(r - q).max()), cos, rel))
    return cos, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--with-c2", action="store_true")
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x1 = torch.randn(1, 320, a.h, a.w)
    x2 = torch.randn(1, 1280)

    mod2 = copy.deepcopy(mod)
    perm = torch.roll(torch.arange(320), 11)
    with torch.no_grad():
        mod2.c1.weight.copy_(mod.c1.weight[perm])
        if a.with_c2:
            mod2.c2.weight.copy_(mod.c2.weight[perm])

    blob = compile_segment(mod, inames, [x1, x2], "float16")[0]
    out_blob = patch_conv320(blob, mod2.c1.weight.detach().numpy(),
                             PerChanLayout.from_json(chan_json("in1_res", "c1.weight", a.h, a.w)))
    if a.with_c2:
        out_blob = patch_conv320(out_blob, mod2.c2.weight.detach().numpy(),
                                 PerChanLayout.from_json(chan_json("in1_res", "c2.weight", a.h, a.w)))

    with torch.no_grad():
        r_new = mod2(x1, x2)
    r_new = (r_new if isinstance(r_new, torch.Tensor) else r_new[0]).numpy()

    rt = zero.Runtime()
    g = rt.load(out_blob)
    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, [x1, x2])}
    cmp("真尺寸换权重 %s" % ("c1+c2" if a.with_c2 else "c1"), r_new, list(g.run(feeds).values())[0])
    g.close()


if __name__ == "__main__":
    main()
"""对已探好的布局做剪枝 + 重打验证，并把剪枝结果写回 JSON。

python bench/layout_prune_verify.py --seg in1_res --tensor c1.weight --h 135 --w 240
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import constio as C               # noqa: E402
from npux.diffusion import seg_compile as SC           # noqa: E402
from npux.diffusion.segments import compile_segment    # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def jpath(seg, tensor, h, w):
    p = os.path.join(ROOT, "artifacts", "layout",
                     "%s_%s.json" % (seg, tensor.replace(".", "_")))
    return p if (h, w) == (8, 8) else p[:-5] + "_%dx%d.json" % (h, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--tensor", default="c1.weight")
    ap.add_argument("--h", type=int, default=8)
    ap.add_argument("--w", type=int, default=8)
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x = [torch.randn(1, 320, a.h, a.w), torch.randn(1, 1280)]

    def get(name):
        p = mod
        for part in name.split("."):
            p = getattr(p, part)
        return p

    w = get(a.tensor)
    base = w.detach().clone()
    path = jpath(a.seg, a.tensor, a.h, a.w)
    d = json.load(open(path, encoding="utf8"))
    lay = C.ConvLayout(d["anchors"], d["rel"])

    blob0 = compile_segment(mod, inames, x, "float16")[0]
    ci = C.get_section(blob0, ".data.ConstIO")
    removed = lay.prune(ci, base.numpy())
    print("剪枝去掉 %d 个多余落点" % removed)

    wn = (base * 1.03 + 0.004).clone()
    w.data = wn
    blob1 = compile_segment(mod, inames, x, "float16")[0]
    w.data = base

    ci2 = bytearray(ci)
    lay.pack_into(ci2, wn.numpy())
    patched = C.patch_section(blob0, ".data.ConstIO", bytes(ci2))
    diff = [i for i in range(len(blob1)) if patched[i] != blob1[i]]
    print("重打 vs 重编 差异 %d 字节 / %d" % (len(diff), len(blob1)))
    if diff:
        print("  首个差异 @%d，末个 @%d" % (diff[0], diff[-1]))

    json.dump({"seg": d["seg"], "tensor": d["tensor"], "shape": d["shape"],
               "anchors": lay.anchors, "rel": {str(k): v for k, v in lay.rel.items()},
               "period": lay.period},
              open(path, "w", encoding="utf8"), ensure_ascii=False)
    print("已写回", path)


if __name__ == "__main__":
    main()
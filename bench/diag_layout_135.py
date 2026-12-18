"""诊断：真尺寸 c1 布局里，哪些 out 通道的映射是错的。

对每个 o，检查 2880 个映射位置里有多少在「重编 blob」中确实是新权重的值。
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--tensor", default="c1.weight")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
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
    p = os.path.join(ROOT, "artifacts", "layout",
                     "%s_%s_%dx%d.json" % (a.seg, a.tensor.replace(".", "_"), a.h, a.w))
    d = json.load(open(p, encoding="utf8"))
    lay = C.ConvLayout(d["anchors"], d["rel"])

    wn = (base * 1.03 + 0.004).clone()
    w.data = wn
    blob1 = compile_segment(mod, inames, x, "float16")[0]
    w.data = base
    arr = np.frombuffer(C.get_section(blob1, ".data.ConstIO"), dtype="<f2")
    f16n = wn.numpy().astype(np.float16)

    bad, good = [], 0
    for o in range(f16n.shape[0]):
        ok = tot = 0
        for pi in range(9):
            kh, kw = divmod(pi, 3)
            for k in range(f16n.shape[1]):
                tgt = f16n[o, k, kh, kw]
                for off in lay.offsets(o, pi, k):
                    tot += 1
                    if off // 2 < len(arr) and arr[off // 2] == tgt:
                        ok += 1
        if ok == tot:
            good += 1
        else:
            bad.append((o, ok, tot, lay.anchors[o]))
    print("完全正确通道 %d/320，异常通道 %d" % (good, len(bad)))
    from collections import Counter
    bset = {b[0] for b in bad}
    for mod in (64, 128, 512, 1024):
        gb = Counter(lay.anchors[o] % mod for o in range(320) if o not in bset)
        bb = Counter(lay.anchors[o] % mod for o in range(320) if o in bset)
        print("anchor%%%d 正常通道 %s | 异常通道 %s"
              % (mod, sorted(gb.items()), sorted(bb.items())))
    for o, ok, tot, an in bad[:8]:
        print("  o=%-3d 命中 %d/%d  anchor=%d  anchor%%64=%d" % (o, ok, tot, an, an % 64))
    if bad:
        print("异常通道 o 的取值:", [b[0] for b in bad][:40])
        print("异常通道 anchor 范围:", min(b[3] for b in bad), max(b[3] for b in bad))
        goods = [lay.anchors[o] for o in range(320) if o not in {b[0] for b in bad}]
        print("正常通道 anchor 范围:", min(goods), max(goods))


if __name__ == "__main__":
    main()
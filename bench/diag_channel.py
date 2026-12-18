"""定位真尺寸 c1 里某个错通道的失败模式：哪些 (p,k) 错、真实落点在哪。"""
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
    ap.add_argument("--o", type=int, default=80)
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x = [torch.randn(1, 320, a.h, a.w), torch.randn(1, 1280)]
    base = mod.c1.weight.detach().clone()
    p = os.path.join(ROOT, "artifacts", "layout", "in1_res_c1_weight_%dx%d.json" % (a.h, a.w))
    d = json.load(open(p, encoding="utf8"))
    lay = C.ConvLayout(d["anchors"], d["rel"])

    wn = (base * 1.03 + 0.004).clone()
    mod.c1.weight.data = wn
    blob1 = compile_segment(mod, inames, x, "float16")[0]
    mod.c1.weight.data = base
    ci = C.get_section(blob1, ".data.ConstIO")
    arr = np.frombuffer(ci, dtype="<f2")
    f16n = wn.numpy().astype(np.float16)

    o = a.o
    per_plane = {pi: [0, 0] for pi in range(9)}
    misses = []
    for pi in range(9):
        kh, kw = divmod(pi, 3)
        for k in range(320):
            tgt = f16n[o, k, kh, kw]
            offs = lay.offsets(o, pi, k)
            ok = any(off // 2 < len(arr) and arr[off // 2] == tgt for off in offs)
            per_plane[pi][0 if ok else 1] += 1
            if not ok:
                misses.append((pi, k, offs))
    print("通道 o=%d anchor=%d" % (o, lay.anchors[o]))
    for pi in range(9):
        ok, bad = per_plane[pi]
        print("  平面 p=%d: 命中 %d  失败 %d" % (pi, ok, bad))
    print("失败样例（值在 ConstIO 里的真实落点）:")
    for pi, k, offs in misses[:6]:
        kh, kw = divmod(pi, 3)
        tgt = f16n[o, k, kh, kw]
        hit = np.flatnonzero(arr == tgt)
        print("  p=%d k=%-3d 映射=%s  真实命中=%s" %
              (pi, k, [hex(v) for v in offs], [int(v) * 2 for v in hit[:6]]))
    ks = sorted(k for pi, k, _ in misses if pi == 0)
    print("平面 0 失败 k 区间:", (ks[0], ks[-1], len(ks)) if ks else "无")


if __name__ == "__main__":
    main()
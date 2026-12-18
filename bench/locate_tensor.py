"""定位某张量在 ConstIO 里的真实副本基址：用生成式布局做验证，不靠锚点猜测。

python bench/locate_tensor.py --tensor c2.weight
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                 # noqa: E402
from npux.diffusion.constio import PhaseLayout, get_section  # noqa: E402
from npux.diffusion.segments import compile_segment          # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--tensor", default="c2.weight")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--rho", type=int, default=160)
    ap.add_argument("--sample", type=int, default=256)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=460800)
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x1 = torch.randn(1, 320, a.h, a.w)
    x2 = torch.randn(1, 1280)
    blob = compile_segment(mod, inames, [x1, x2], "float16")[0]
    ci = get_section(blob, ".data.ConstIO")
    arr = np.frombuffer(ci, dtype="<f2")

    w = getattr(mod, a.tensor.split(".")[0]).weight.detach().numpy().astype(np.float16)
    O, I = w.shape[0], w.shape[1]
    lay = PhaseLayout(O, I, 9, rho=a.rho, chunk_values=a.chunk)
    slots = lay.slots()                       # [O, 9*I] 相对值

    rng = np.random.default_rng(0)
    os_ = np.concatenate([[0], rng.integers(0, O, a.sample)])
    ps = np.concatenate([[0], rng.integers(0, 9, a.sample)])
    ks = np.concatenate([[0], rng.integers(0, I, a.sample)])
    rel = slots[os_, ps * I + ks]
    vals = w[os_, ks, ps // 3, ps % 3]
    rel0 = int(slots[0, 0])
    print("种子元素 (0,0,0,0) 的槽位 = %d（相对区起点）" % rel0)

    seed_val = w[0, 0, 0, 0]
    cand = np.flatnonzero(arr == seed_val)
    print("张量 %s %s  种子值 %r 在 ConstIO 出现 %d 次" % (a.tensor, w.shape, float(seed_val), cand.size))

    hits = []
    for c in cand:
        base = int(c) - rel0
        if base < 0 or base + int(slots.max()) + 1 >= arr.size:
            continue
        m = int((arr[base + rel] == vals).sum())
        if m >= a.sample * 0.98:
            hits.append((base, m))
    # 去重（相邻 base 会一起命中）
    uniq = []
    for b, m in sorted(hits, key=lambda t: -t[1]):
        if all(abs(b - u) > 4096 for u, _ in uniq):
            uniq.append((b, m))
    print("命中基址（≥98%% 采样一致），前 %d 个：" % a.top)
    for b, m in uniq[:a.top]:
        print("  base=%d (%d B)  采样命中 %d/%d" % (b, b * 2, m, a.sample))
    print("张量总字节 = %d（%d 值）" % (slots.size * 2, slots.size))


if __name__ == "__main__":
    main()

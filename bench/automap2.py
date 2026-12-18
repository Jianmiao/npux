"""按通道解基址：处理「分组 + 多副本」这类结构（c2 就是）。

算法
----
1. 对每个 out 通道，用该通道内的采样元素投票出它落在哪些基址上（通道内假设为自然序）。
2. 把「主基址」序列切成若干等差数列段（公差 = 每通道字节数），每段 = 一个分组。
3. 每个通道除主基址外的其余基址 = 副本偏移。
输出机器可读描述：groups=[{ch0, base, stride}], copies=[偏移...]

python bench/automap2.py --seg in1_res --tensor c2.weight
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section                   # noqa: E402
from npux.diffusion.segments import compile_segment              # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--tensor", default="c2.weight")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    p0 = next(iter(mod.parameters()))
    cin = p0.shape[1] if p0.dim() == 4 else 320
    torch.manual_seed(0)
    blob = compile_segment(mod, inames,
                           [torch.randn(1, cin, a.h, a.w), torch.randn(1, 1280)], "float16")[0]
    arr = np.frombuffer(get_section(blob, ".data.ConstIO"), dtype="<f2")
    bits = arr.view(np.uint16)

    w = getattr(mod, a.tensor.split(".")[0]).weight.detach().numpy().astype(np.float16)
    O, I = w.shape[0], w.shape[1]
    planes = int(np.prod(w.shape[2:]))
    per = planes * I
    wv = w.transpose(0, 2, 3, 1).reshape(O, per).view(np.uint16)     # OHWI

    cands = []
    for o in range(O):
        votes = Counter()
        for j in range(0, per, max(1, per // 24)):
            pos = np.flatnonzero(bits == wv[o, j])
            q = pos - j
            q = q[(q >= 0) & (q < arr.size)]
            for x in q:
                votes[int(x)] += 1
        if not votes:
            cands.append([])
            continue
        top = votes.most_common(6)
        hi = top[0][1]
        cands.append(sorted([b for b, c in top if c >= 0.6 * hi]))

    # 主基址序列 → 等差数列分段
    prim = [c[0] if c else -1 for c in cands]
    groups = []
    start = 0
    for o in range(1, O + 1):
        if o == O or prim[o] - prim[o - 1] != per:
            groups.append({"ch0": start, "n": o - start, "base": prim[start]})
            start = o
    copies = Counter()
    for o in range(O):
        for b in cands[o]:
            if b != prim[o]:
                copies[b - prim[o]] += 1
    print("张量 %s %s：%d 通道，每通道 %d 值" % (a.tensor, w.shape, O, per))
    print("  分组：", [(g["ch0"], g["n"], g["base"]) for g in groups])
    print("  副本偏移（出现次数）：", copies.most_common(6))

    dst = os.path.join(ROOT, "artifacts", "layout",
                       "%s_auto2_%dx%d.json" % (a.seg, a.h, a.w))
    old = {}
    if os.path.exists(dst):
        old = json.load(open(dst, encoding="utf8"))
    old[a.tensor] = {"shape": list(w.shape), "groups": groups,
                     "copies": sorted(copies.keys())}
    json.dump(old, open(dst, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print("  已写", dst)


if __name__ == "__main__":
    main()
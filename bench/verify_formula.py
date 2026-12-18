"""验证生成公式：每 256 值块按 (8*块号 mod 256) 右旋，通道整体旋转 rho。

python bench/verify_formula.py --rho 160
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--tensor", default="c1.weight")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--rho", type=int, default=160)
    ap.add_argument("--step", type=int, default=8)
    a = ap.parse_args()

    p = os.path.join(ROOT, "artifacts", "layout",
                     "%s_%s_chan_%dx%d.json" % (a.seg, a.tensor.replace(".", "_"), a.h, a.w))
    d = json.load(open(p, encoding="utf8"))
    anchors, chans = d["anchors"], d["chans"]
    O = len(anchors)
    C = 2880
    N = O * C
    slot = [0] * N
    for o in range(O):
        m = chans[str(o)]
        base = anchors[o]
        for pl in range(9):
            for k in range(320):
                v = m["%d,%d" % (pl, k)]
                slot[o * C + pl * 320 + k] = base + (v[0] if isinstance(v, list) else v)
    lo = min(slot)
    meas = [(x - lo) // 2 for x in slot]

    # 预测
    order = [(o * C + i, o) for o in range(O) for i in range(C)]
    order = [(o * C + i) for o in [(o + a.rho) % O for o in range(O)] for i in range(C)]
    pred = [0] * N
    for j, val in enumerate(order):
        b, p_in = divmod(j, 256)
        r = (a.step * (b % 32)) % 256
        slot_p = b * 256 + (p_in + r) % 256
        pred[val] = slot_p

    diff = [i for i in range(N) if pred[i] != meas[i]]
    print("ρ=%d step=%d：不一致 %d / %d（%.3f%%）"
          % (a.rho, a.step, len(diff), N, 100 * len(diff) / N))
    if diff:
        print("前几个不一致:", [(i, pred[i], meas[i]) for i in diff[:8]])
        print("不一致值的块号分布:", sorted({i // 256 for i in diff})[:12])
    else:
        print("公式完全命中：布局 = 通道旋转 + 每 512B 按 8 槽右旋")


if __name__ == "__main__":
    main()
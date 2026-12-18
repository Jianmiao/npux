"""从数据反推每个 256 值块的实际旋转量 r_b，看它的节奏与重置点。"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--tensor", default="c1.weight")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--max", type=int, default=40)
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

    rot = next(r for r in range(O) if meas[r * C] == 0)
    order = [(o + rot) % O for o in range(O)]
    j_of = [o * C + i for o in order for i in range(C)]   # j -> 自然值序号
    # 反查：值序号 -> j
    pos_of = [0] * N
    for j, val in enumerate(j_of):
        pos_of[val] = j

    rs = []
    nb = N // 256
    for b in range(nb):
        # 取该块内 p=0 的值
        val = j_of[b * 256]
        s = meas[val]
        rs.append((s - b * 256) % 256)
    print("块数 %d，旋转序列前 %d 个：" % (nb, a.max))
    print(" ", rs[:a.max])
    # 找相邻变化
    chg = [(i, rs[i - 1], rs[i]) for i in range(1, nb) if rs[i] != rs[i - 1]]
    print("变化点 %d 个，前 12:" % len(chg), chg[:12])
    print("旋转值集合:", sorted(set(rs)))
    # 检查是否每 32 块回到 0
    print("每 32 块取一个:", [rs[i] for i in range(0, nb, 32)][:16])


if __name__ == "__main__":
    main()
"""看置换边界处的细节：值序号 i 与它实际占的槽位。"""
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
    ap.add_argument("--lo", type=int, default=8128)
    ap.add_argument("--hi", type=int, default=8480)
    a = ap.parse_args()

    p = os.path.join(ROOT, "artifacts", "layout",
                     "%s_%s_chan_%dx%d.json" % (a.seg, a.tensor.replace(".", "_"), a.h, a.w))
    d = json.load(open(p, encoding="utf8"))
    anchors, chans = d["anchors"], d["chans"]
    O = len(anchors)
    N = O * 2880
    slot = [None] * N
    for o in range(O):
        m = chans[str(o)]
        base = anchors[o]
        for pl in range(9):
            for k in range(320):
                v = m["%d,%d" % (pl, k)]
                slot[o * 2880 + pl * 320 + k] = base + (v[0] if isinstance(v, list) else v)
    lo = min(x for x in slot if x is not None)
    norm = [(x - lo) // 2 for x in slot]
    rot = next(r for r in range(O) if norm[r * 2880] == 0)
    jj = lambda i: (i - rot * 2880) % N   # noqa: E731

    print("窗口 %d..%d" % (a.lo, a.hi))
    for i in range(a.lo, a.hi):
        j = jj(i)
        mark = "  <<<" if norm[i] != j else ""
        if a.hi - a.lo <= 60 or norm[i] != j or i % 64 == 0:
            print("  值 %-6d 自然槽 %-6d 实槽 %-6d 位移 %+d%s"
                  % (i, j, norm[i], norm[i] - j, mark))

    # 位移序列的游程压缩（前 200 段）
    runs = []
    cur = None
    for i in range(N):
        v = norm[i] - jj(i)
        if cur and cur[2] == v:
            cur[1] = i
        else:
            cur = [i, i, v]
            runs.append(cur)
    print("\n位移游程共 %d 段，前 12 段：" % len(runs))
    for s, e, v in runs[:12]:
        print("  值 %d..%d 位移 %+d" % (s, e, v))


if __name__ == "__main__":
    main()
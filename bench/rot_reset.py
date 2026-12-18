"""找出旋转序列的真实重置点：rs[b] 与 8*(b%32) 的偏离位置。"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG, T, H, W = "in1_res", "c1_weight", 135, 240

p = os.path.join(ROOT, "artifacts", "layout", "%s_%s_chan_%dx%d.json" % (SEG, T, H, W))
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
j_of = [(o * C + i) for o in [(o + rot) % O for o in range(O)] for i in range(C)]
nb = N // 256
rs = []
for b in range(nb):
    rs.append((meas[j_of[b * 256]] - b * 256) % 256)
print("rot(通道旋转起点) =", rot)
exp = [(8 * (b % 32)) % 256 for b in range(nb)]
bad = [b for b in range(nb) if rs[b] != exp[b]]
print("偏离 8*(b%%32) 的块数 %d / %d" % (len(bad), nb))
if bad:
    print("首个偏离块:", bad[0], " rs:", rs[bad[0] - 2:bad[0] + 6])
    gaps = [bad[i] - bad[i - 1] for i in range(1, len(bad))]
    from collections import Counter
    print("偏离块间隔分布:", Counter(gaps).most_common(8))
    print("偏离块号前 20:", bad[:20])
    print("偏离块号 %% 180 分布:", Counter([b % 180 for b in bad]).most_common(6))
    print("偏离块号 %% 225 分布:", Counter([b % 225 for b in bad]).most_common(6))
print("rs 前 12:", rs[:12])
print("rs[1790:1810]:", rs[1790:1810])
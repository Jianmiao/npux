"""最终公式验证：通道分两段（160..319, 0..159），每段内 256 值块按 8*(块号%32) 右旋。"""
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


def predict(rot, half):
    order = []
    for o in [(o + rot) % O for o in range(O)]:
        order += [o * C + i for i in range(C)]
    pred = [0] * N
    for j, val in enumerate(order):
        grp, jj = divmod(j, half)
        b, pi = divmod(jj, 256)
        r = (8 * (b % 32)) % 256
        pred[val] = grp * half + b * 256 + (pi + r) % 256
    return pred


for rot in (160,):
    for half in (460800, 1800 * 256, N):
        pred = predict(rot, half)
        diff = [i for i in range(N) if pred[i] != meas[i]]
        print("rot=%d half=%d：不一致 %d / %d" % (rot, half, len(diff), N))
        if diff and len(diff) < 50:
            print("  样例:", [(i, pred[i], meas[i]) for i in diff[:6]])
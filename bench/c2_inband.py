"""用「带内候选」重建 c2 单通道的真实槽位映射，判断内在顺序。"""
from __future__ import annotations

import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(ROOT, "artifacts", "layout",
                                "in1_res_c2_weight_chan_135x240.json"), encoding="utf8"))
a, chans = d["anchors"], d["chans"]


def flat(v):
    return v[0] if isinstance(v, list) else v


for ch in (0, 1, 160):
    m = chans[str(ch)]
    band = []
    miss = 0
    for pl in range(9):
        for k in range(320):
            v = m["%d,%d" % (pl, k)]
            lst = v if isinstance(v, list) else [v]
            inb = [x for x in lst if 0 <= x < 5760]
            if len(inb) != 1:
                miss += 1
                inb = inb[:1]
            band.append((pl, k, inb[0] if inb else None))
    ok = [x for x in band if x[2] is not None]
    slots = [x[2] for x in ok]
    print("ch%-4d 带内唯一命中 %d/2880  覆盖槽位 %d/2880  %s"
          % (ch, len(ok), len(set(slots)),
             "连续" if sorted(slots) == list(range(0, 2 * len(slots), 2)) else "有空洞"))
    # 前 12 个 (p,k) -> slot
    print("   前 10:", [(p, k, s) for p, k, s in ok[:10]])
    # 是否 natural：slot == (p*320 + k)*2
    nat = sum(1 for p, k, s in ok if s == (p * 320 + k) * 2)
    print("   自然序吻合 %d/%d" % (nat, len(ok)))
    # 是否 (k,p) 展开：slot == (k*9 + p)*2
    kp = sum(1 for p, k, s in ok if s == (k * 9 + p) * 2)
    print("   (k,p) 序吻合 %d/%d" % (kp, len(ok)))
    # 是否通道内 320 值一段连续
    seg = Counter(s // 640 for _, _, s in ok)
    print("   640B 段分布:", seg.most_common(4))
    print()
"""分析 γ 的落点序列（从 map_delta 的 JSON 读），尝试闭合成公式。"""
from __future__ import annotations

import json
import sys

import numpy as np


def main(path):
    m = json.load(open(path))
    pos = {int(k): v for k, v in m.items()}
    i = np.arange(320)
    p = np.array([pos[k] for k in i], np.int64)
    rel = p - p[0]
    # 用 16 B 为单位看
    s = rel // 16
    print("i : s(16B 单位)  前 80 个")
    print(" ".join("%d:%d" % (k, s[k]) for k in range(80)))
    # 尝试 pos = 32*i + 16*f(i)
    f = (rel - 32 * i) // 16
    print("\nf(i) = (rel-32i)/16，前 80：")
    print(" ".join("%d:%d" % (k, f[k]) for k in range(80)))
    uniq = np.unique(f)
    print("\nf 取值 %d 种：%s ..." % (uniq.size, uniq[:12].tolist()))
    # 检查 f 是否等于某个 (i//16)*k 之类
    for name, g in [("i//16", i // 16), ("i%16", i % 16),
                    ("(i//16)*3", (i // 16) * 3), ("(i//16)*2", (i // 16) * 2),
                    ("(i//8)*3", (i // 8) * 3)]:
        print("  f == %-12s ? %s" % (name, np.array_equal(f, g)))
    # 直接看置换：槽位序（按 pos 排序后对应的 i）
    order = np.argsort(p)
    print("\n按落点顺序的元素号（前 80）：")
    print(" ".join(str(x) for x in order[:80]))
    print("\n落点最大 %d 最小 %d，跨度 %d B" % (p.max(), p.min(), p.max() - p.min()))


if __name__ == "__main__":
    main(sys.argv[1])
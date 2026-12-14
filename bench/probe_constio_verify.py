"""差分定位（验证）：3000 个随机坐标，用公式预测，一次编译全验。

公式（w_z (2560, 4096) 实测）：
    off(r,c) = 2560*c + (80*c) % 256 + g(r)
    g(r) = 528*(r//512) + (r%512 按 0..255 / 256..503 / 504..511 三段平移)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_constio_diff import sec_range, compile_with  # noqa: E402
from probe_constio_dense_map import load_real, probe_map  # noqa: E402


def g(r):
    q, r0 = divmod(r, 512)
    if r0 < 256:
        d = r0
    elif r0 < 504:
        d = r0 + 8
    else:
        d = r0 - 248
    return 528 * q + d


def off(r, c):
    return 2560 * c + (80 * c) % 256 + g(r)


def sentinels_n(n):
    """8192 起、步长 8，全部可被 f16 精确保留。"""
    return [float(8192 + 8 * i) for i in range(n)]


def main():
    target = "w_z"
    real = load_real()
    R, C = real[target].shape
    print(f"矩阵 {R} x {C} = {R * C}，公式最大偏移 {off(R - 1, C - 1)}")

    rng_ = np.random.default_rng(20261214)
    n = 3000
    rs = rng_.integers(1, R, n)   # 避开 (0,0)，它用来当原点
    cs = rng_.integers(1, C, n)
    probes = [(0, 0)] + [(int(a), int(b)) for a, b in zip(rs, cs)]
    vals = [65504.0] + sentinels_n(n)

    W = real[target].copy()
    Wp = W.copy()
    for (r, c), v in zip(probes, vals):
        Wp[r, c] = v

    bA = compile_with(dict(real))
    o, s = sec_range(bA, ".data.ConstIO")
    wp = dict(real)
    wp[target] = Wp
    bB = compile_with(wp)
    A = np.frombuffer(bA[o:o + s], np.uint16)
    B = np.frombuffer(bB[o:o + s], np.uint16)
    diff = np.flatnonzero(A != B)
    print(f"差异位置 {diff.size}（预期 {n}）")

    base_region = None
    val2coord = {np.float16(v).view(np.uint16): p for p, v in zip(probes, vals) if v > 0}
    for p in diff:
        if val2coord.get(int(B[p])) == (0, 0):
            base_region = int(p)
            break
    if base_region is None:
        print("没找到原点 (0,0)，无法归一化")
        return
    print(f"w_z 起点 = {base_region}（段内偏移）")
    hits = 0
    bad = []
    for p in diff:
        u = int(B[p])
        coord = val2coord.get(u)
        if coord is None:
            continue
        if off(*coord) == int(p) - base_region:
            hits += 1
        else:
            bad.append((coord, int(p) - base_region, off(*coord)))

    print(f"\n公式命中 {hits} / {n}")
    if bad:
        print(f"不符 {len(bad)} 个，前 10:")
        for coord, got, pred in bad[:10]:
            print(f"  {coord}: 实测 {got}, 预测 {pred}, 差 {got - pred}")
    else:
        print("全部命中 —— (r,c) → 数据段偏移 映射已完全解开")


if __name__ == "__main__":
    main()
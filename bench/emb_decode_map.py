"""从已保存的位累加结果解码 emb.weight 全量坐标映射，并归纳结构。"""
from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
acc = np.load(os.path.join(ROOT, "artifacts", "layout", "acc_emb_weight.npy"))
R, C, NRB = 320, 1280, 9
half = acc.reshape(-1, 2)
ok = half[:, 0] == half[:, 1]
bits = half[:, 0]
vals = np.flatnonzero(ok & (bits > 0))
print("可解析槽 %d / %d" % (vals.size, R * C))

mask = (1 << NRB) - 1
pos = np.full((R, C), -1, np.int32)
for v in vals:
    b = int(bits[v])
    r = b & mask
    c = b >> NRB
    if r < R and c < C:
        pos[r, c] = int(v)
print("填图后未知 %d 个" % int((pos < 0).sum()))
np.save(os.path.join(ROOT, "artifacts", "layout", "emb_map.npy"), pos)

rr, cc = np.nonzero(pos >= 0)
p = pos[rr, cc]
base = p.min()
print("落点范围 %d..%d（%d 值）" % (base, p.max(), p.max() - base + 1))
print("行0 前 6 列落点：%s" % pos[0, :6].tolist())
print("行0 第 250..258 列落点：%s" % pos[0, 250:258].tolist())
print("行0 第 1270..1280 列：%s" % pos[0, -10:].tolist())

# 列方向步长分布（行 0）
d0 = np.diff(pos[0])
print("行0 列步长分布：%s" % Counter(d0.tolist()).most_common(10))

# 行方向：同一列不同行的落点差
dcol0 = np.diff(pos[:, 0])
print("列0 行步长分布：%s" % Counter(dcol0.tolist()).most_common(10))

# 用 (r,c) → 位置 的线性模型尝试：pos = a*r + b*c + k*(c//256) + ...
A = np.stack([rr, cc // 256, cc % 256], 1).astype(np.float64)
sol, *_ = np.linalg.lstsq(A, p.astype(np.float64), rcond=None)
pred = A @ sol
print("线性模型 pos ≈ %.3f*r + %.3f*(c//256) + %.3f*(c%%256) + const"
      % (sol[0], sol[1], sol[2]))
res = p - pred
print("残差：均值 %.2f 标准差 %.2f 最大 %.0f" % (res.mean(), res.std(), np.abs(res).max()))
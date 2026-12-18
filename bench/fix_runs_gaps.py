"""补齐 Runs 条目里被对齐阶段漏掉的源元素（重复值导致的 source gap）。

VCL 的 runs 布局常是 256 元素块内的循环旋转（不同块旋转量可能不同）。align 对齐时
若某些源值在原权重里恰好重复，可能漏配成 source gap，对应 dst 槽位也没写进 segs。
原权重回填仍 0 B，但换任意权重时这些槽位不会更新。

本脚本对每个 Runs 条目：
  1) 在源块内用已知 segs 拟合「块内循环旋转」 (r, dst_block_base)；
  2) 把缺失源元素映射到对应 dst 槽（要求原权重 f16 与模板该槽逐字节一致）；
  3) 合并成新 seg，整体验证原权重回填仍逐字节 0 B 后写回。

用法：
  python bench/fix_runs_gaps.py --seg in4_res [--write] [--block 256]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC              # noqa: E402
from npux.diffusion.constio import get_section            # noqa: E402
from npux.diffusion.layout import SegMap, Runs            # noqa: E402
from bench import learn_seg as LS                             # noqa: E402


def ordered_weight(w, order):
    w = np.float16(w)
    if order == "ohwc":
        w = w.transpose(0, 2, 3, 1)
    elif order == "hwco":
        w = w.transpose(2, 3, 1, 0)
    elif order == "hwoc":
        w = w.transpose(2, 3, 0, 1)
    return w.reshape(-1)


def src_gaps(segs, N):
    arr = sorted((int(i), int(c), int(L)) for i, c, L in segs)
    gaps = []
    overlaps = []
    pos = 0
    for i, c, L in arr:
        if i > pos:
            gaps.append((pos, i - pos))
        elif i < pos:
            overlaps.append((i, pos - i))
        pos = max(pos, i + L)
    if pos < N:
        gaps.append((pos, N - pos))
    return arr, gaps, overlaps


def merge_dst(segs):
    dsts = sorted((int(c), int(c + L)) for _, c, L in segs)
    merged = []
    for a, b in dsts:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def dst_used(merged, p):
    lo, hi = 0, len(merged)
    while lo < hi:
        mid = (lo + hi) // 2
        if merged[mid][1] <= p:
            lo = mid + 1
        else:
            hi = mid
    return lo < len(merged) and merged[lo][0] <= p < merged[lo][1]


def fit_block(idx, arr, B):
    """在源块 idx//B 内用已知 segs 拟合旋转 (r, base)；返回候选列表。"""
    sb = idx // B
    s0, s1 = sb * B, (sb + 1) * B
    subs = []
    for i, c, L in arr:
        a = max(i, s0)
        b = min(i + L, s1)
        if a < b:
            subs.append((a - s0, c + (a - i), b - a))
    if not subs:
        return []
    so0, d0, L0 = subs[0]
    cands = []
    for r in range(B):
        base = d0 - ((so0 + r) % B)
        if base < 0:
            continue
        ok = True
        for so, ds, L in subs:
            if ds != base + ((so + r) % B):
                ok = False
                break
            if ds + L - 1 != base + ((so + L - 1 + r) % B):
                ok = False
                break
        if ok:
            cands.append((r, base))
    return cands


def process(seg, h=136, w=240, write=False, B=256, debug=False):
    lay = os.path.join(ROOT, "artifacts", "layout")
    td = os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl" % (h, w))
    smp = os.path.join(lay, "%s_segmap_%dx%d.json" % (seg, h, w))
    tplp = os.path.join(td, "%s.blob" % seg)
    sm = SegMap.from_json(smp)
    with safe_open(LS.CKPT, framework="pt") as f:
        sg = next(s for s in SC.scan(f) if s[0] == seg)
        mod, _ = SC.build(f, sg, None, torch.float32)
    P = {k: v.detach().numpy() for k, v in mod.named_parameters()}
    raw = open(tplp, "rb").read()
    ci_bytes = get_section(raw, ".data.ConstIO")
    del raw
    ci_u16 = np.frombuffer(ci_bytes, "<u2")

    ok_all = True
    changed = []
    for nm, e in list(sm.items.items()):
        if e.kind != "runs":
            continue
        if nm not in P:
            print("  !! %s 缺少参数" % nm)
            ok_all = False
            continue
        w = ordered_weight(P[nm], e.order)
        w_u16 = w.view(np.uint16)
        N = int(w.size)
        arr, gaps, ov = src_gaps(e.segs, N)
        if not gaps and not ov:
            continue
        merged = merge_dst(e.segs)
        pairs = {}
        failed_blocks = []
        gaps_by_block = {}
        for gs, gL in gaps:
            for x in range(gs, gs + gL):
                sb = x // B
                if sb not in gaps_by_block:
                    gaps_by_block[sb] = []
                gaps_by_block[sb].append(x)
        for sb, miss in gaps_by_block.items():
            miss = sorted(set(miss))
            cands = fit_block(miss[0], arr, B)
            good = []
            for r, base in cands:
                match = True
                for y in miss:
                    off = y - sb * B
                    d = base + ((off + r) % B)
                    if d >= ci_u16.size or dst_used(merged, d):
                        match = False
                        break
                    if int(ci_u16[d]) != int(w_u16[y]):
                        match = False
                        break
                    # 同一批新增的 dst 也不能重复
                    if d in pairs.values():
                        match = False
                        break
                if match:
                    good.append((r, base))
            if len(good) != 1:
                failed_blocks.append((sb, len(cands), len(good), len(miss)))
                continue
            r, base = good[0]
            for y in miss:
                d = base + (((y - sb * B) + r) % B)
                pairs[y] = d

        xs = sorted(pairs)
        newsegs = []
        i = 0
        while i < len(xs):
            j = i + 1
            while (j < len(xs) and xs[j] == xs[j - 1] + 1
                   and pairs[xs[j]] == pairs[xs[j - 1]] + 1):
                j += 1
            newsegs.append((xs[i], pairs[xs[i]], j - i))
            i = j

        print("  %s runs: order=%s N=%d segs=%d src_gaps=%d(%d elems) ov=%d added_segs=%d added_elems=%d failed=%d"
              % (nm, e.order, N, len(e.segs), len(gaps), sum(L for _, L in gaps), len(ov),
                 len(newsegs), len(pairs), len(failed_blocks)))
        if failed_blocks or ov:
            if debug:
                print("     failed_blocks", failed_blocks[:8], "ov", ov[:5])
            ok_all = False
            continue
        if not newsegs:
            continue
        # 检查新 dst 不与旧 dst 重叠
        old_dst = merge_dst(e.segs)
        conflict = False
        for a, c, L in newsegs:
            for k in range(L):
                if dst_used(old_dst, c + k):
                    conflict = True
                    break
            if conflict:
                break
        if conflict:
            print("    !! newsegs 与旧 dst 重叠")
            ok_all = False
            continue
        all_segs = [[int(a), int(c), int(L)] for a, c, L in e.segs] + \
                   [[int(a), int(c), int(L)] for a, c, L in newsegs]
        changed.append((nm, e.order, all_segs, N))

    if not ok_all:
        return 2
    if not changed:
        print("[%s] 所有 Runs 均已完整覆盖" % seg)
        return 0

    # 整体原权重回填校验：更新临时 segmap 并 pack，与模板 ConstIO 比较
    for nm, order, all_segs, N in changed:
        sm.items[nm] = Runs(order, all_segs, N)
    # 用 swap.repack_constio 验证整份 ConstIO 原权重回填
    from npux.diffusion import swap
    ci_new = swap.repack_constio(ci_bytes, sm, P)
    nd = int((np.frombuffer(ci_new, np.uint8) !=
              np.frombuffer(ci_bytes, np.uint8)).sum())
    print("[%s] 补齐后原权重回填差异 = %d B" % (seg, nd))
    if nd != 0:
        return 2
    if write:
        bak = smp + ".pre_runsgap.bak"
        if not os.path.exists(bak):
            shutil.copy2(smp, bak)
        sm.to_json(smp)
        print("  写回", smp, "（备份 %s）" % bak)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    sys.exit(process(a.seg, a.h, a.w, a.write, a.block, a.debug))


if __name__ == "__main__":
    main()
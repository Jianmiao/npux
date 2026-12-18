"""用 256 元素块循环旋转模型，规范化重建 Runs 条目的完整双射。

背景：旧 align 在按值匹配时会受重复值影响，产生：
  - source gap（漏源元素）
  - dst 1 元素重叠 + 相邻 dst 1 元素空洞（把某条边界的源元素写错槽）
原权重回填仍 0 B，但换任意权重时错槽不会更新。

实测 VCL 的 runs 布局是：每个 256 源元素块内，dst 槽位 = base + ((off + r) % 256)，
不同块 (r, base) 不同。本脚本对每个源块从已有 segs 稳健拟合 (r, base)
（容许旧 segs 中极少数错槽 outlier），然后用模型生成整块 256 个映射并合并为 segs。
写回前校验：模板原权重逐字节一致、整段 ConstIO 原权重回填 0 B、新 dst 双射无冲突。

用法：
  python bench/fix_runs_rot.py --seg in4_res [--write] [--debug]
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
from npux.diffusion import swap                           # noqa: E402
from bench import learn_seg as LS                             # noqa: E402


def ordered_weight(w, order):
    w = np.float16(w)
    if order == "ohwc":
        w = w.transpose(0, 2, 3, 1)
    elif order == "hwco":
        w = w.transpose(2, 3, 1, 0)
    elif order == "hwoc":
        w = w.transpose(2, 3, 0, 1)
    return np.ascontiguousarray(w).reshape(-1)


def split_blocks(arr, B):
    perblock = {}
    for a, c, L in arr:
        pos, d = a, c
        while pos < a + L:
            sb = pos // B
            end = min(a + L, (sb + 1) * B)
            perblock.setdefault(sb, []).append((pos - sb * B, d, end - pos))
            d += end - pos
            pos = end
    return perblock


def fit_block(subs, w_u16, ci_u16, sb, B, N, w2_u16=None, ref_u16=None):
    best_score = -1
    best = []
    total = sum(L for _, _, L in subs)
    # 用最长子段作为旋转锚点，避免被旧 segs 中 1 元素错槽 outlier 带偏
    anchor = max(subs, key=lambda s: s[2])
    for r in range(B):
        base = anchor[1] - ((anchor[0] + r) % B)
        if base < 0:
            continue
        score = 0
        for so, ds, L in subs:
            if (ds == base + ((so + r) % B)
                    and ds + L - 1 == base + ((so + L - 1 + r) % B)):
                score += L
        if score > best_score:
            best_score = score
            best = [(r, base)]
        elif score == best_score:
            best.append((r, base))
    # 只用 best_score 的候选；若旧 segs 有少量错槽，best_score 会低于 total（按 outlier 处理）
    cand0 = [c for c in best]
    # 用模板原权重值过滤候选：生成映射必须逐元素命中模板槽的值
    valid = []
    nvalid = min(B, N - sb * B)
    for r, base in cand0:
        ok = True
        for off in range(nvalid):
            dst = base + ((off + r) % B)
            if dst >= ci_u16.size or ci_u16[dst] != w_u16[sb * B + off]:
                ok = False
                break
        if ok:
            valid.append((r, base))
    if len(valid) > 1 and w2_u16 is not None and ref_u16 is not None:
        # 用扰动权重的 VCL 现编 ConstIO 消歧
        v2 = []
        for r, base in valid:
            ok = True
            for off in range(nvalid):
                dst = base + ((off + r) % B)
                if dst >= ref_u16.size or ref_u16[dst] != w2_u16[sb * B + off]:
                    ok = False
                    break
            if ok:
                v2.append((r, base))
        if v2:
            valid = v2
    return best_score, total, best, valid


def process(seg, h=136, w=240, write=False, B=8, debug=False, ref_ci=None):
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
    ref_u16 = None
    P2 = None
    if ref_ci:
        ref_u16 = np.frombuffer(open(ref_ci, "rb").read(), "<u2")
        from bench.verify_weight_equiv import make_perturbed
        P2 = {}
        for k, v in P.items():
            b = make_perturbed(v)
            P2[k] = b.reshape(v.shape)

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
        w2_u16 = None
        if P2 is not None:
            w2_u16 = ordered_weight(P2[nm], e.order).view(np.uint16)
        N = int(w.size)
        arr = sorted((int(a), int(c), int(L)) for a, c, L in e.segs)
        nblocks = (N + B - 1) // B
        # 先把旧 segs 展开成 source -> dst 的密集映射（int32），
        # 绝大多数块本身已满足 B 循环旋转模型，向量化直检后跳过；
        # 只有含 gap/重叠/错槽的少数块才走逐块拟合。
        dst = np.full(nblocks * B, -1, np.int32)
        for a, c, L in arr:
            dst[a:a + L] = np.arange(c, c + L, dtype=np.int32)
        dview = dst.reshape(nblocks, B)
        bad = []
        step = 200000
        off_grid = np.arange(B, dtype=np.int64)[None, :]
        for lo in range(0, nblocks, step):
            hi = min(nblocks, lo + step)
            dd = dview[lo:hi].astype(np.int64)
            obs = np.all(dd >= 0, axis=1)
            safe = np.where(dd >= 0, dd, 0)
            base = safe.min(axis=1)
            rr = safe[:, 0] - base
            pred = base[:, None] + ((off_grid + rr[:, None]) % B)
            clean = obs & np.all(safe == pred, axis=1)
            bad.extend((np.flatnonzero(~clean) + lo).tolist())
        bad_set = set(bad)
        perbad = {}
        for a, c, L in arr:
            pos, d0 = a, c
            while pos < a + L:
                sb = pos // B
                end = min(a + L, (sb + 1) * B)
                if sb in bad_set:
                    perbad.setdefault(sb, []).append((pos - sb * B, d0, end - pos))
                d0 += end - pos
                pos = end
        n_amb = n_unfit = n_outlier = 0
        outliers = []
        for sb in bad:
            subs = perbad.get(sb, [])
            if not subs:
                print("    !! block %d 完全无 segs" % sb)
                n_unfit += 1
                continue
            best_score, total, best, valid = fit_block(subs, w_u16, ci_u16, sb, B, N, w2_u16, ref_u16)
            if not valid:
                n_unfit += 1
                if debug and n_unfit <= 6:
                    print("    block", sb, "unfit best=", best[:4], "best_score", best_score, "total", total,
                          "subs", subs[:6])
                continue
            if len(valid) > 1:
                n_amb += 1
                if debug and n_amb <= 6:
                    print("    block", sb, "amb", valid[:4])
                continue
            if best_score < total:
                n_outlier += 1
                outliers.append((sb, total - best_score))
            r, base = valid[0]
            nvalid = min(B, N - sb * B)
            for off in range(nvalid):
                dst[sb * B + off] = base + ((off + r) % B)
        print("  %s runs: order=%s N=%d blocks=%d old_segs=%d unfit=%d amb=%d outlier_blocks=%d outlier_elems=%d"
              % (nm, e.order, N, nblocks, len(arr), n_unfit, n_amb, n_outlier,
                 sum(x[1] for x in outliers)))
        if n_unfit or n_amb:
            ok_all = False
            continue
        # 由密集 dst 直接合并连续 segs（source 与 dst 同步 +1）
        dflat = dst[:N]
        brk = np.flatnonzero(dflat[1:] != dflat[:-1] + 1) + 1
        starts = np.concatenate(([0], brk))
        ends = np.concatenate((brk, [N]))
        newsegs = [[int(s), int(dflat[s]), int(t - s)]
                   for s, t in zip(starts.tolist(), ends.tolist())]
        # dst 双射检查
        if np.unique(dflat).size != N:
            print("    !! 生成的 dst 非双射 size=%d uniq=%d" % (N, np.unique(dflat).size))
            ok_all = False
            continue
        # 模板逐槽值检查（应对全部元素都成立）
        if not np.array_equal(ci_u16[dflat], w_u16):
            badn = int(np.sum(ci_u16[dflat] != w_u16))
            print("    !! 模板槽值校验失败 %d/%d" % (badn, N))
            ok_all = False
            continue
        print("    新 segs=%d（旧 %d）" % (len(newsegs), len(arr)))
        changed.append((nm, e.order, newsegs, e.size))
        del dst, dview, dflat

    if not ok_all:
        return 2
    if not changed:
        print("[%s] Runs 无需变化" % seg)
        return 0
    for nm, order, newsegs, size in changed:
        sm.items[nm] = Runs(order, newsegs, size)
    ci_new = swap.repack_constio(ci_bytes, sm, P)
    nd = int((np.frombuffer(ci_new, np.uint8) != np.frombuffer(ci_bytes, np.uint8)).sum())
    print("[%s] 规范化后原权重回填差异 = %d B" % (seg, nd))
    if nd != 0:
        return 2
    if write:
        bak = smp + ".pre_runsrot.bak"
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
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--ref-ci", default=None)
    a = ap.parse_args()
    sys.exit(process(a.seg, a.h, a.w, a.write, a.block, a.debug, a.ref_ci))


if __name__ == "__main__":
    main()
"""结构性重学 1D bias 记录表（16B/条，f32@+12），正确建立「通道 -> 记录」映射。

背景：旧 find_bias_recs/逐值配对只用数值相等做匹配，遇到重复值或跨参数同值时
会把不同通道的记录张冠李戴；原权重回填仍能 0 B 通过，但任意权重换权会漏写/错写。

实测布局有两类：
  1) 整段连续切片：如 in4_res 的 n1/n2.bias 按 80 条一组、组序倒置、组内自然序；
  2) 32 条记录块 + 块内循环旋转（旋转量按块位置变化），可带多副本/跨表拼接。
本脚本按「整段身份切片」优先、否则按 32 条块 multiset+旋转精确匹配来学习记录映射。

用法：
  python bench/fix_bias_struct.py --seg in1_res [--write] [--debug]
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC              # noqa: E402
from npux.diffusion.constio import get_section            # noqa: E402
from npux.diffusion.layout import SegMap, BiasTable       # noqa: E402
from bench import learn_seg as LS                             # noqa: E402


def canonical_bits(a):
    """f32 array -> uint32 bits，-0.0 归一到 +0.0。"""
    b = np.asarray(a, dtype=np.float32).view(np.uint32).copy()
    b[b == 0x80000000] = 0
    return b


def find_records(ci, allowed_bits, exclude=None):
    """找出所有 16B bias 记录（scale==1.0 且 bias bits 在 allowed 内）。

    记录 = {u32 u0, u32 flag, f32 1.0, f32 bias}。Conv bias 等表的 flag
    不一定是 0xFFFFFF（按 tile/通道变化，如 0x0100008f），故只锁 +8==1.0。
    """
    uu = np.frombuffer(ci[: len(ci) // 4 * 4], "<u4")
    n = len(uu)
    sw = np.flatnonzero(uu == 0x3F800000)
    sw = sw[(sw >= 2) & (sw + 1 < n)]
    if sw.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.uint32)
    idx = sw - 2
    recs0 = idx.astype(np.int64) * 4
    bv = uu[idx + 3]
    keys = np.fromiter(allowed_bits.keys(), dtype=np.uint64, count=len(allowed_bits))
    ks = np.sort(keys)
    pos = np.searchsorted(ks, bv.astype(np.uint64))
    pos[pos >= ks.size] = 0
    keep = ks[pos] == bv.astype(np.uint64)
    if exclude:
        ex = np.fromiter(exclude, dtype=np.int64, count=len(exclude))
        keep &= ~np.isin(recs0, ex)
    recs = recs0[keep].astype(np.int64)
    vals = bv[keep]
    order = np.argsort(recs)
    return recs[order], vals[order]


def get_runs(recs, vals):
    runs = []
    i = 0
    n = recs.size
    while i < n:
        j = i + 1
        while j < n and recs[j] == recs[j - 1] + 16:
            j += 1
        runs.append((int(recs[i]), vals[i:j].copy(), recs[i:j].copy()))
        i = j
    return runs


def find_identity_matches(vals, VB):
    """整段连续切片身份匹配：返回 [(name, p0)]。"""
    L = vals.size
    matches = []
    v0 = vals[0]
    for nm, vb in VB.items():
        if vb.size < L:
            continue
        p0s = np.flatnonzero(vb == v0)
        for p0 in p0s.tolist():
            if p0 + L <= vb.size and np.array_equal(vb[p0:p0 + L], vals):
                matches.append((nm, int(p0)))
    return matches


def build_block_pool(VB):
    """按 (32, 排序值) 建参数 32 通道块索引。"""
    by_key = defaultdict(list)
    for nm, vb in VB.items():
        if not nm.endswith("bias"):
            continue
        nb = vb.size // 32
        for pb in range(nb):
            blk = vb[pb * 32:(pb + 1) * 32]
            key = (32, tuple(np.sort(blk).tolist()))
            by_key[key].append((nm, pb, blk))
    return by_key


def match_block(blk, by_key):
    L = blk.size
    key = (int(L), tuple(np.sort(blk).tolist()))
    cands = []
    for nm, pb, pblk in by_key.get(key, []):
        for s in range(L):
            if np.array_equal(blk, np.roll(pblk, s)):
                cands.append((nm, pb, s, L))
    return cands


def build_u0_model(name, pairs, uu, size):
    """由高置信通道记录学习 u0(ch) 的周期规律：u0 = f(ch % T)。

    返回 (T, res_map)，res_map: residue -> set(u0)。找不到一致周期返回 None。
    """
    chs = np.array([ch for _, ch in pairs], dtype=np.int64)
    u0s = np.array([int(uu[r // 16 * 4]) for r, _ in pairs], dtype=np.uint64)
    # 同一通道若出现多个不同 u0 先视为不一致（副本表需另行处理）
    bych = defaultdict(set)
    for ch, u0 in zip(chs.tolist(), u0s.tolist()):
        bych[ch].add(u0)
    if any(len(v) > 1 for v in bych.values()):
        return None
    # 候选周期：n 的约数（含 n 本身）
    divs = [t for t in range(1, size + 1) if size % t == 0]
    # 先大后小？要最小周期即可预测；升序取第一个一致的
    for T in divs:
        m = {}
        ok = True
        for ch, sset in bych.items():
            u0 = next(iter(sset))
            r = ch % T
            if r in m and m[r] != u0:
                ok = False
                break
            m[r] = u0
        if ok:
            return T, {k: {v} for k, v in m.items()}
    return None


def u0_ok(model, ch, u0):
    if model is None:
        return False
    T, mp = model
    s = mp.get(ch % T)
    return bool(s and int(u0) in s)


def process(seg, h=136, w=240, write=False, debug=False):
    lay = os.path.join(ROOT, "artifacts", "layout")
    td = os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl" % (h, w))
    smp = os.path.join(lay, "%s_segmap_%dx%d.json" % (seg, h, w))
    tplp = os.path.join(td, "%s.blob" % seg)
    sm = SegMap.from_json(smp)
    with safe_open(LS.CKPT, framework="pt") as f:
        sg = next(s for s in SC.scan(f) if s[0] == seg)
        mod, _ = SC.build(f, sg, None, torch.float32)
    P = {k: v.detach().numpy() for k, v in mod.named_parameters()}
    blob = open(tplp, "rb").read()
    ci = get_section(blob, ".data.ConstIO")
    del blob

    # 旧 SegMap 中部分 Conv bias（res.c1.bias/res.c2.bias）曾被误判为 slotvec，
    # 实际可能落在 flag 变化的 16B 记录表；一起纳入结构重学（若真为 slotvec 会因
    # 覆盖不全/结构不一致而失败暴露，不会静默写回）。
    bias_names = [nm for nm, p in P.items() if p.ndim == 1
                  and nm in sm.items and (
                      sm.items[nm].kind == "bias"
                      or (sm.items[nm].kind == "slotvec"
                          and nm.endswith((".c1.bias", ".c2.bias"))))]
    VB = {}
    allowed = {}
    for nm in bias_names:
        vb = canonical_bits(np.float16(P[nm]).reshape(-1).astype(np.float32))
        VB[nm] = vb
        for b in vb.tolist():
            allowed[int(b)] = None

    # phasevec 也用 16B 槽且 +8==1.0、+12 为 f32 值，扫描 bias 记录时须排除其槽位
    exclude_pv = set()
    for nm, e in sm.items.items():
        if e.kind == "phasevec":
            for s in e.slots().reshape(-1).tolist():
                exclude_pv.add(int(e.base) - 12 + int(e.stride) * int(s))
    recs, vals = find_records(ci, allowed, exclude_pv)
    uu = np.frombuffer(ci[: len(ci) // 4 * 4], "<u4")
    runs = get_runs(recs, vals)
    by_key = build_block_pool(VB)
    pairs = defaultdict(list)       # name -> [(rec, elem)]
    counts = Counter()              # (nm, pb) -> 已分配块数
    unmatched_runs = []
    ambiguous = []
    shift_amb = []
    deferred = []                   # 待 u0 结构验证的歧义/单条 run
    rejected = 0
    zero_pad_runs = 0

    def commit_identity(nm, p0, rr):
        for j in range(len(rr)):
            pairs[nm].append((int(rr[j]), int(p0 + j)))
        counts[(nm, p0 // 32)] += 1

    def commit_block(nm, pb, s, rr_blk):
        counts[(nm, pb)] += 1
        for j in range(len(rr_blk)):
            pairs[nm].append((int(rr_blk[j]), int(pb * 32 + ((j - s) % 32))))

    # 第一遍：只接受高置信匹配（唯一身份切片、唯一 32 块）
    for st, rv, rr in runs:
        L = int(rv.size)
        im = find_identity_matches(rv, VB)
        if im:
            if len(im) == 1 and L > 1:
                nm, p0 = im[0]
                commit_identity(nm, p0, rr)
            else:
                deferred.append(("id", st, rv, rr, im))
            continue
        if L % 32 == 0:
            csall = [match_block(rv[b * 32:(b + 1) * 32], by_key)
                     for b in range(L // 32)]
            if any(not cs for cs in csall):
                if np.all(rv == 0):
                    zero_pad_runs += 1
                else:
                    unmatched_runs.append((st, L, "partial32"))
                continue
            if all(len(cs) == 1 for cs in csall):
                for b, cs in enumerate(csall):
                    nm, pb, s, blen = cs[0]
                    commit_block(nm, pb, s, rr[b * 32:(b + 1) * 32])
            else:
                deferred.append(("blk", st, rv, rr, csall))
            continue
        if np.all(rv == 0):
            zero_pad_runs += 1
        else:
            deferred.append(("other", st, rv, rr, []))

    # 由高置信记录学习每个参数的 u0(ch) 周期规律（u0 是记录输出偏移字段）
    models = {nm: build_u0_model(nm, pairs[nm], uu, P[nm].size)
              for nm in bias_names}
    # 用 u0 规律再校验高置信对，剔除碰巧满足 16B 结构的其它表记录
    for nm in bias_names:
        m = models[nm]
        kept = []
        for r, ch in pairs[nm]:
            if u0_ok(m, ch, uu[r // 16 * 4]):
                kept.append((r, ch))
            else:
                rejected += 1
        pairs[nm] = kept
    if rejected:
        models = {nm: build_u0_model(nm, pairs[nm], uu, P[nm].size)
                  for nm in bias_names}

    # 第二遍：用 u0 结构验证消除歧义（或拒绝其它表的伪记录）
    covered = {nm: {ch for _, ch in pairs[nm]} for nm in bias_names}
    for kind, st, rv, rr, extra in deferred:
        L = int(rv.size)
        if kind == "id":
            u0s = [int(uu[int(r) // 16 * 4]) for r in rr]
            surv = []
            for nm, p0 in extra:
                m = models.get(nm)
                if m is None:
                    continue
                if all(u0_ok(m, p0 + j, u0s[j]) for j in range(L)):
                    surv.append((nm, p0))
            if len(surv) == 1:
                nm, p0 = surv[0]
                for j in range(L):
                    ch = p0 + j
                    if ch in covered[nm]:
                        rejected += 1
                        continue
                    pairs[nm].append((int(rr[j]), int(ch)))
                    covered[nm].add(ch)
                counts[(nm, p0 // 32)] += 1
            elif len(surv) == 0:
                rejected += 1
            else:
                ambiguous.append((st, L, surv[:4]))
        elif kind == "blk":
            csall = extra
            block_pick = []
            for b, cs in enumerate(csall):
                blk_rr = rr[b * 32:(b + 1) * 32]
                u0s = [int(uu[int(r) // 16 * 4]) for r in blk_rr]
                surv = []
                for nm, pb, s, blen in cs:
                    m = models.get(nm)
                    if m is None:
                        continue
                    if all(u0_ok(m, pb * 32 + ((j - s) % 32), u0s[j])
                           for j in range(len(blk_rr))):
                        surv.append((nm, pb, s, blen))
                if len(surv) == 1:
                    block_pick.append(surv[0])
                elif len(surv) == 0:
                    block_pick.append(None)
                else:
                    surv.sort(key=lambda t: (counts[(t[0], t[1])], t[0], t[1], t[2]))
                    block_pick.append(surv[0])
                    ambiguous.append((st + b * 32 * 16, 32, surv[:4]))
                    shifts = sorted({t[2] for t in surv if t[0] == surv[0][0]
                                     and t[1] == surv[0][1]})
                    if len(shifts) > 1:
                        shift_amb.append((st + b * 32 * 16, surv[0][0],
                                          surv[0][1], shifts))
            if any(a is None for a in block_pick):
                rejected += 1
            else:
                for b, a in enumerate(block_pick):
                    nm, pb, s, blen = a
                    blk_rr = rr[b * 32:(b + 1) * 32]
                    counts[(nm, pb)] += 1
                    for j in range(len(blk_rr)):
                        ch = pb * 32 + ((j - s) % 32)
                        if ch in covered[nm]:
                            rejected += 1
                            continue
                        pairs[nm].append((int(blk_rr[j]), int(ch)))
                        covered[nm].add(ch)
        else:
            unmatched_runs.append((st, L, "unmatched"))

    items = {}
    missing = []
    for nm in bias_names:
        prs = sorted(set(pairs.get(nm) or []), key=lambda t: t[0])
        if not prs:
            missing.append(nm + "(none)")
            continue
        recs_l = [r for r, _ in prs]
        bidx = [e for _, e in prs]
        seen = set(bidx)
        if len(seen) != P[nm].size:
            missing.append("%s(cover %d/%d)" % (nm, len(seen), P[nm].size))
        elif len(recs_l) != P[nm].size or len(set(recs_l)) != len(recs_l):
            missing.append("%s(badcnt %d n=%d uniqrec=%d)" %
                           (nm, len(recs_l), P[nm].size, len(set(recs_l))))
        items[nm] = BiasTable(recs_l[0], len(recs_l), recs=recs_l, bias_index=bidx)

    print("[%s] recs=%d runs=%d unmatched_runs=%d amb_identity=%d shift_amb=%d rejected=%d"
          % (seg, len(recs), len(runs), len(unmatched_runs), len(ambiguous), len(shift_amb), rejected))
    for nm in bias_names:
        e = items.get(nm)
        if e is None:
            print("  !! %s 未解析 (size=%d)" % (nm, P[nm].size))
        else:
            print("  %-16s n=%d recs=%d uniq_elem=%d" %
                  (nm, P[nm].size, len(e.recs), len(set(e.bias_index))))
    if unmatched_runs:
        print("  UNMATCHED_RUNS:", unmatched_runs[:10])
    if ambiguous:
        print("  AMB_IDENTITY:", ambiguous[:5])
    if shift_amb:
        print("  SHIFT_AMB:", shift_amb[:5])

    if debug and not missing:
        buf = bytearray(ci)
        for nm, e in items.items():
            e.pack(buf, P[nm])
        nd = int((np.frombuffer(bytes(buf), np.uint8) !=
                  np.frombuffer(bytes(ci), np.uint8)).sum())
        print("  orig repack diff bytes = %d" % nd)

    ok = (not missing and not unmatched_runs and not ambiguous and not shift_amb)
    if write and ok:
        bak = smp + ".pre_biasstruct.bak"
        if not os.path.exists(bak):
            import shutil
            shutil.copy2(smp, bak)
        for nm, e in items.items():
            sm.items[nm] = e
        sm.to_json(smp)
        print("  写回", smp)
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    sys.exit(process(a.seg, a.h, a.w, a.write, a.debug))


if __name__ == "__main__":
    main()
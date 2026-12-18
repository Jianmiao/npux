"""用唯一 f16 探针权重现编，精确学习 1D 参数（bias / slotvec / phasevec）布局。

思路：给模型的所有 1D 参数每个元素分配互不相同的有限 f16 值，VCL 现编后从
ConstIO 读取这些唯一值出现的位置：
  - 16B bias 记录（+4==0xFFFFFF, +8==1.0f, +12 为 f32 值）：直接按值唯一反查 (参数, 通道)；
  - slotvec（f16 落点）：按 f16 位型反查；
  - phasevec（f32 落点）：按 f32 位型反查。
这样彻底绕开原权重重复值导致的配对歧义，且 probe 重打包可与 VCL probe ConstIO 逐字节对拍。

用法：
  python bench/probe_1d.py --seg out5 [--write]
"""
from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC              # noqa: E402
from npux.diffusion.constio import get_section            # noqa: E402
from npux.diffusion.layout import (SegMap, BiasTable, SlotVec, PhaseVec)  # noqa: E402
from npux.diffusion import swap                           # noqa: E402
from bench import learn_seg as LS                             # noqa: E402


def unique_f16_bits(n):
    pos = np.arange(0x0400, 0x7C00, dtype=np.uint32)           # 30720 个正有限 normal f16
    neg = pos | 0x8000
    allb = np.concatenate([pos, neg]).astype(np.uint16)
    if n > allb.size:
        raise RuntimeError("1D 参数元素数 %d 超过可分配唯一 f16 值数 %d" % (n, allb.size))
    return allb[:n]


def run(seg, h=136, w=240, write=False, save_ci=None, use_ci=None):
    t0 = time.time()
    lay = os.path.join(ROOT, "artifacts", "layout")
    td = os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl" % (h, w))
    smp = os.path.join(lay, "%s_segmap_%dx%d.json" % (seg, h, w))
    tplp = os.path.join(td, "%s.blob" % seg)
    sm = SegMap.from_json(smp)

    with safe_open(LS.CKPT, framework="pt") as f:
        sg = next(s for s in SC.scan(f) if s[0] == seg)
        mod, inames = SC.build(f, sg, None, torch.float32)
    mod.eval()
    lvl = int(sg[4])
    sh, sw = h, w
    for _ in range(lvl):
        sh, sw = -(-sh // 2), -(-sw // 2)
    torch.manual_seed(0)
    xs = LS.inputs_for(mod, inames, sh, sw, ci=sg[3], xch=sg[8])

    p1d = [(k, p) for k, p in mod.named_parameters() if p.ndim == 1]
    total = sum(int(p.numel()) for _, p in p1d)
    bits = unique_f16_bits(total)
    vals = bits.view(np.float16).astype(np.float32)
    print("[%s] 1D 参数 %d 个，元素 %d，分配唯一 f16 探针" % (seg, len(p1d), total), flush=True)

    P_probe = {}
    bit_map = {}
    cursor = 0
    with torch.no_grad():
        for k, p in p1d:
            n = int(p.numel())
            b = bits[cursor:cursor + n]
            v = vals[cursor:cursor + n]
            p.copy_(torch.from_numpy(v.reshape(tuple(p.shape))))
            P_probe[k] = np.float16(v.reshape(tuple(p.shape)))
            for i, bb in enumerate(b.tolist()):
                bit_map[int(bb)] = (k, i)
            cursor += n
        # 非 1D 权重保持原值（f16 形状）
        for k, p in mod.named_parameters():
            if p.ndim != 1:
                P_probe[k] = np.float16(p.detach().numpy())

    blob = None
    if use_ci and os.path.exists(use_ci):
        ci_probe = open(use_ci, "rb").read()
        print("[%s] 复用 probe ConstIO 缓存 %s (%d B)" % (seg, use_ci, len(ci_probe)), flush=True)
    else:
        blob = LS.compile_tpl(mod, inames, xs)
        ci_probe = get_section(bytes(blob), ".data.ConstIO")
        if save_ci:
            open(save_ci, "wb").write(ci_probe)
        del blob
    gc.collect()
    print("[%s] probe VCL 现编完成 %.1fs, ConstIO %d B" % (seg, time.time() - t0, len(ci_probe)), flush=True)

    # f32 bits (float(f16)) -> (param, channel)
    f32arr = bits.view(np.float16).astype(np.float32).view(np.uint32)
    f32_to_param = {}
    for fb, bb in zip(f32arr.tolist(), bits.tolist()):
        f32_to_param[int(fb)] = bit_map[int(bb)]

    uu = np.frombuffer(ci_probe[: len(ci_probe) // 4 * 4], "<u4")
    nU = len(uu)
    # 记录布局 16 B：{u32 u0, u32 flag, f32 1.0, f32 val}。
    # flag 不一定是 0xFFFFFF（Conv bias 等表按 tile 周期变化，如 0x0100008f），
    # 因此只锁定 +8 == 1.0f，再用唯一探针值反查 (参数, 通道)。
    one_idx = np.flatnonzero(uu == 0x3F800000)
    one_idx = one_idx[(one_idx >= 2) & (one_idx + 1 < nU)]
    recs = (one_idx.astype(np.int64) - 2) * 4
    bvals = uu[one_idx + 1]

    # 建立快速查表数组？直接用 dict lookup 数量约 2-30 万，Python 可接受
    rec_by_param = {}
    unmatched = 0
    for r, bv in zip(recs.tolist(), bvals.tolist()):
        hit = f32_to_param.get(bv)
        if hit is None:
            unmatched += 1
            continue
        k, i = hit
        rec_by_param.setdefault(k, []).append((r, i))
    print("[%s] metadata 记录 %d 条，未命中探针值 %d 条" % (seg, len(recs), unmatched), flush=True)

    new_items = {}
    missing_any = False
    bias_done = set()
    for k, p in p1d:
        e = sm.items.get(k)
        if e is None:
            continue
        n = int(p.numel())
        lst = sorted(rec_by_param.get(k, []))
        cov = set(i for _, i in lst)
        miss = [i for i in range(n) if i not in cov]
        has_bias = (len(miss) == 0 and len(lst) > 0)
        if has_bias or e.kind == "bias":
            extra = len(lst) - len(cov)
            print("  %-28s bias  n=%d recs=%d uniq=%d dup=%d miss=%d%s"
                  % (k, n, len(lst), len(cov), max(0, extra), len(miss),
                     ("" if e.kind == "bias" else "  → 旧 %s 改判 bias" % e.kind) if not miss else " !! " + str(miss[:8])),
                  flush=True)
            if miss:
                missing_any = True
            else:
                recs_l = [r for r, _ in lst]
                bidx = [i for _, i in lst]
                new_items[k] = BiasTable(recs_l[0], len(recs_l), recs=recs_l, bias_index=bidx)
                bias_done.add(k)

    # 检查非 bias 1D：slotvec / phasevec 在 probe ConstIO 中是否一致；
    # 若旧 positions 是通道排列错位（值集合仍完整），用 probe 唯一值重建通道→位置映射。
    ci_u16 = np.frombuffer(ci_probe, "<u2")
    ci_u32 = uu
    bit_to_param = bit_map  # f16 bits -> (param, channel)
    nonbias_changed = {}
    for k, p in p1d:
        e = sm.items.get(k)
        if e is None:
            continue
        if k in bias_done or e.kind == "bias":
            continue
        n = int(p.numel())
        off = 0
        for kk, pp in p1d:
            if kk == k:
                break
            off += int(pp.numel())
        pb = bits[off:off + n]
        if e.kind == "slotvec":
            pos = np.array(e.positions, dtype=np.int64)
            posw = pos // 2
            got = ci_u16[posw]
            matched = int((got == pb).sum())
            print("  %-28s slotvec pos=%d match_probe=%d%s"
                  % (k, pos.size, matched, "" if matched == n else "  → 用 probe 重建公式"), flush=True)
            if matched != n:
                from collections import Counter
                idxs = np.arange(n, dtype=np.int64)
                good_i = np.flatnonzero(got == pb)
                found = None
                if n % 16 == 0:
                    # VCL SlotVec 真实排布（probe 实证）：
                    # 每 16 通道一组 g，块内步长 16 word，块起点 pitch=256*g + 8*(g%2)；
                    # 块内按 (g//2) 做循环旋转：通道 c 落在槽 ((c + g//2) % 16)。
                    def _slot_off(g, c):
                        return 256 * g + 8 * (g & 1) + 16 * ((c + (g // 2)) % 16)
                    votes = Counter()
                    for i in good_i.tolist():
                        g, c = i // 16, i % 16
                        votes[int(posw[i]) - _slot_off(g, c)] += 1
                    for base0, cnt in votes.most_common(4):
                        genw = np.array([base0 + _slot_off(i // 16, i % 16) for i in range(n)], dtype=np.int64)
                        if genw.min() < 0 or genw.max() >= ci_u16.size:
                            continue
                        # 槽位必须一一映射到本参数的通道
                        bits_here = ci_u16[genw]
                        if int((bits_here == pb).sum()) == n:
                            found = (256, base0, cnt, genw)
                            break
                if found:
                    P, base0, cnt, genw = found
                    print("     公式命中: pitch_words=%d base=%d votes=%d/%d"
                          % (P, base0, cnt, n), flush=True)
                    nonbias_changed[k] = SlotVec([int(x) * 2 for x in genw.tolist()], dtype=e.dtype)
                else:
                    print("     !! 未找到槽位公式, good=%d" % len(good_i), flush=True)
                    gi = good_i[:40]
                    print("     good_i head:", gi.tolist(), flush=True)
                    print("     good_posw head:", posw[gi].tolist(), flush=True)
                    print("     good diff head:", (posw[gi][1:] - posw[gi][:-1]).tolist(), flush=True)
        elif e.kind == "phasevec":
            sl = e.slots().reshape(-1)
            pos = int(e.base) + int(e.stride) * sl.astype(np.int64)
            got = ci_u32[pos // 4] if pos.size else np.zeros(0, np.uint32)
            exp32 = np.float16(pb.view(np.float16)).astype(np.float32).view(np.uint32)
            ok = int((got == exp32).sum()) if pos.size else 0
            print("  %-28s phasevec slots=%d match_probe=%d%s"
                  % (k, pos.size, ok, "" if ok == n else " !! NOT ALL"), flush=True)
            if ok != n:
                # 诊断：读出的 f32 探针值属于哪些通道
                by_ch = {}
                other = 0
                for pp, gv in zip(pos.tolist(), got.tolist()):
                    hit = f32_to_param.get(int(gv))
                    if hit is None or hit[0] != k:
                        other += 1
                        continue
                    by_ch.setdefault(hit[1], []).append(pp)
                miss = [i for i in range(n) if i not in by_ch]
                dup = sum(len(v) - 1 for v in by_ch.values())
                print("      probe 诊断: cov=%d/%d miss=%d dup=%d other=%d"
                      % (len(by_ch), n, len(miss), dup, other), flush=True)

    if missing_any:
        print("[%s] 有 bias 参数未完全覆盖，不写回" % seg)
        return 2

    for k, it in new_items.items():
        sm.items[k] = it
    for k, it in nonbias_changed.items():
        sm.items[k] = it

    tpl = open(tplp, "rb").read()
    ci0 = get_section(tpl, ".data.ConstIO")
    del tpl
    ci_new = swap.repack_constio(ci0, sm, P_probe)
    del ci0
    a = np.frombuffer(ci_probe, np.uint8)
    b = np.frombuffer(ci_new, np.uint8)
    nd = int((a != b).sum()) if a.size == b.size else -1
    print("[%s] probe 重打包 vs VCL probe ConstIO 差异 = %d B" % (seg, nd), flush=True)
    if nd != 0:
        if nd > 0:
            dif = np.nonzero(a != b)[0]
            print("  首个差异:", [(int(x), a[int(x)]) for x in dif[:8]], flush=True)
        return 2
    if write:
        bak = smp + ".pre_probe1d.bak"
        if not os.path.exists(bak):
            shutil.copy2(smp, bak)
        sm.to_json(smp)
        print("  写回", smp, "（备份 %s）" % bak, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--save-ci", default=None)
    ap.add_argument("--use-ci", default=None)
    a = ap.parse_args()
    sys.exit(run(a.seg, a.h, a.w, a.write, a.save_ci, a.use_ci))


if __name__ == "__main__":
    main()
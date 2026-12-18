"""自动构建一个段的 SegMap（布局描述）：卷积 / 线性 / bias 表全部识别。

python bench/build_segmap.py --seg in1_res --h 135 --w 240
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
from collections import Counter

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                      # noqa: E402
from npux.diffusion.constio import get_section                     # noqa: E402
from npux.diffusion.layout import (BiasTable, GroupedConv,         # noqa: E402
                                       LinearNatural, PhaseConv, SegMap)
from npux.diffusion.segments import compile_segment                # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def build_index(bits):
    # int32 位置索引：350M 词的 ConstIO 下 int64 order 要 2.8 GB，int32 省一半。
    # 注意别用 np.unique(return_index)：它内部再排一次 int64 序，峰值会把 15 GB 上限打爆；
    # 排好序后改扫边界（uint16 最多 65536 个唯一值，starts 很小）。
    order = np.argsort(bits, kind="stable")
    sb = bits[order]
    ch = np.empty(sb.size, dtype=bool)
    ch[0] = True
    np.not_equal(sb[1:], sb[:-1], out=ch[1:])
    starts = np.flatnonzero(ch)
    del ch
    uniq = sb[starts]
    ends = np.empty(starts.size, dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = sb.size
    o32 = order.astype(np.int32)
    del order, sb
    return {int(u): o32[s:e] for u, s, e in zip(uniq, starts, ends)}


def vote_base(index, fb, ids, slots, n):
    votes = Counter()
    for i, s in zip(ids, slots):
        pos = index.get(int(fb[i]))
        if pos is None:
            continue
        q = pos - int(s)
        q = q[(q >= 0) & (q < n)]
        for x in q:
            votes[int(x)] += 1
    return votes


def phase_slots_oihw(O, I, planes, rho, chunk):
    """按 OIHW 展平顺序返回槽位数组。"""
    s = PhaseConv(O, I, planes, rho, chunk, 0).slots()      # [O, planes*I] ＝ OHWI
    return s.reshape(O, planes, I).transpose(0, 2, 1).reshape(-1)


def phase_slots_at(shp, rho, chunk, idx, block=256, step=8, period=32):
    """只对给定的 OIHW 展平下标算相位槽位（避免为 96 个采样点算整张表）。

    等价于 phase_slots_oihw(O, I, planes, rho, chunk)[idx]，其中 chunk 与
    PhaseConv.block/step/period 用默认值。
    """
    O, I = int(shp[0]), int(shp[1])
    planes = int(np.prod(shp[2:]))
    per = planes * I
    ii = np.asarray(idx, dtype=np.int64)
    o, rem = np.divmod(ii, per)
    c, pl = np.divmod(rem, planes)
    k = pl * I + c
    j = ((o - rho) % O) * per + k
    g, jj = np.divmod(j, chunk)
    b, pi = np.divmod(jj, block)
    r = (step * (b % period)) % block
    return g * chunk + b * block + (pi + r) % block


def try_phase(index, fb, shp, n, rng):
    """c1 型：通道旋转 + 相位漂移。"""
    O, I = shp[0], shp[1]
    planes = int(np.prod(shp[2:]))
    tot = int(np.prod(shp))
    smp = np.sort(rng.choice(tot, min(96, tot), replace=False))
    best = None
    for rho in range(O):
        sl = phase_slots_at(shp, rho, 460800, smp)
        v = vote_base(index, fb, smp, sl, n)
        if not v:
            continue
        b, hit = v.most_common(1)[0]
        if best is None or hit > best[0]:
            best = (hit, rho, b)
    if best is None or best[0] < 0.9 * smp.size:
        return None
    _, rho, b = best
    chk = np.sort(rng.choice(tot, min(1500, tot), replace=False))
    sl = phase_slots_at(shp, rho, 460800, chk)
    ok = 0
    for i, s in zip(chk, sl):
        pos = index.get(int(fb[i]))
        if pos is not None and int(b + s) in pos:
            ok += 1
    rate = ok / chk.size
    if rate < 0.999:
        return None
    return PhaseConv(O, I, planes, rho, 460800, b), rate


def try_grouped(index, fb, shp, n, rng, bits):
    """c2 型：按通道分组 + 多副本。"""
    O, I = shp[0], shp[1]
    planes = int(np.prod(shp[2:]))
    per = planes * I
    wv = fb.reshape(O, planes, I)          # fb 是 OIHW 序

    per_chan = []
    for o in range(O):
        cand = []
        for k in range(0, I, max(1, I // 12)):
            for pl in range(planes):
                i = (o * I + k) * planes + pl
                pos = index.get(int(fb[i]))
                if pos is None:
                    continue
                q = pos - (pl * I + k)
                q = q[(q >= 0) & (q < n)]
                if q.size:
                    cand.append(q)
        if not cand:
            per_chan.append([])
            continue
        # numpy 计数（旧写法 Counter 里逐个 x 累加，单值上千候选时是 10^8 级 Python 循环）
        allq = np.concatenate(cand)
        uq, cnt = np.unique(allq, return_counts=True)
        if uq.size > 8:
            sel = np.argpartition(-cnt, 8)[:8]
        else:
            sel = np.arange(uq.size)
        sel = sel[np.argsort(-cnt[sel], kind="stable")]
        top = [(int(uq[j]), int(cnt[j])) for j in sel]
        hi = top[0][1]
        per_chan.append(sorted(b for b, c in top if c >= 0.7 * hi))

    prim = [c[0] if c else -1 for c in per_chan]
    if sum(1 for p in prim if p < 0) > 0:
        return None
    groups, start = [], 0
    for o in range(1, O + 1):
        if o == O or prim[o] - prim[o - 1] != per:
            groups.append({"ch0": start, "n": o - start, "base": prim[start]})
            start = o
    copies = Counter()
    for o in range(O):
        for b in per_chan[o][1:]:
            copies[b - prim[o]] += 1
    copies = sorted(c for c, cnt in copies.items() if cnt >= O * 0.9)
    g = GroupedConv(O, I, planes, groups, copies)
    # 复核：按描述推算若干元素的位置，核对内容
    chk = np.sort(rng.choice(int(np.prod(shp)), min(1500, int(np.prod(shp))), replace=False))
    pos_list = []
    for gg in groups:
        per_g = [gg["base"] + i * per for i in range(gg["n"])]
        pos_list.append((gg["ch0"], per_g))
    ok = 0
    for i in chk:
        o = i // (I * planes)
        rest = i % (I * planes)
        k, pl = rest // planes, rest % planes
        base = None
        for ch0, plist in pos_list:
            if ch0 <= o < ch0 + len(plist):
                base = plist[o - ch0]
                break
        if base is None:
            continue
        p = base + pl * I + k
        if p < n and bits[p] == fb[i]:
            ok += 1
    rate = ok / chk.size
    if rate < 0.999:
        return None
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    p0 = next(iter(mod.parameters()))
    cin = p0.shape[1] if p0.dim() == 4 else 320
    torch.manual_seed(0)
    blob = compile_segment(mod, inames,
                           [torch.randn(1, cin, a.h, a.w), torch.randn(1, 1280)], "float16")[0]
    ci = get_section(blob, ".data.ConstIO")
    arr = np.frombuffer(ci, dtype="<f2")
    bits = arr.view(np.uint16)
    index = build_index(bits)
    print("ConstIO %d 值" % arr.size)

    items, unmapped = {}, []
    rng = np.random.default_rng(0)
    for name, p in mod.named_parameters():
        w = p.detach().numpy().astype(np.float16)
        shp = tuple(int(x) for x in w.shape)
        fb = w.reshape(-1).view(np.uint16)
        if len(shp) == 4:
            got = try_phase(index, fb, shp, arr.size, rng)
            if got:
                items[name] = got[0]
                print("  %-24s phase rho=%d base=%d" % (name, got[0].rho, got[0].base))
                continue
            g = try_grouped(index, fb, shp, arr.size, rng, bits)
            if g:
                items[name] = g
                print("  %-24s grouped groups=%s copies=%s"
                      % (name, [(x["ch0"], x["n"], x["base"]) for x in g.groups], g.copies))
                continue
        unmapped.append(name)
    print("已映射 %d，未映射 %s" % (len(items), unmapped))

    # bias 表匹配
    tbls = []
    for i in range(0, len(ci) - 15, 16):
        a0, b0, c0 = struct.unpack_from("<IIf", ci, i)
        if b0 == 0x00FFFFFF and c0 == 1.0:
            bf = struct.unpack_from("<f", ci, i + 12)[0]
            tbls.append((i, a0, bf))
    runs, cur = [], []
    for e in tbls:
        if cur and e[0] == cur[-1][0] + 16:
            cur.append(e)
        else:
            if len(cur) >= 32:
                runs.append(cur)
            cur = [e]
    if len(cur) >= 32:
        runs.append(cur)
    print("bias 表 %d 个：%s" % (len(runs), [len(r) for r in runs]))

    names_bias = {n: p for n, p in mod.named_parameters()
                  if p.dim() == 1 and n not in items}
    for r in runs:
        vals = np.array([x[2] for x in r], np.float32)
        ok = True
        cands = []
        for n, p in names_bias.items():
            v = np.float16(p.detach().numpy().reshape(-1)).astype(np.float32)
            if v.size == vals.size:
                # 按值配对，允许表内顺序不同
                used = {}
                perm = []
                for idx, vv in enumerate(v):
                    used.setdefault(float(vv), []).append(idx)
                good = True
                for av in vals:
                    key = float(np.float16(av))
                    lst = used.get(key)
                    if not lst:
                        good = False
                        break
                    perm.append(lst.pop(0))
                if good and len(perm) == len(vals):
                    cands.append((n, perm))
        if cands:
            n, perm = cands[0]
            items[n] = BiasTable(r[0][0], len(r), bias_index=perm)
            print("  %-24s bias 表 @%d（%d 条，顺序%s）"
                  % (n, r[0][0], len(r), "一致" if perm == list(range(len(perm))) else "有置换"))
            names_bias.pop(n, None)

    os.makedirs(os.path.join(ROOT, "artifacts", "layout"), exist_ok=True)
    dst = os.path.join(ROOT, "artifacts", "layout",
                       "%s_segmap_%dx%d.json" % (a.seg, a.h, a.w))
    SegMap(a.seg, a.h, a.w, items).to_json(dst)
    print("已写", dst)


if __name__ == "__main__":
    main()


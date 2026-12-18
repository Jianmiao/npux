"""字节级落点对齐：不逆分配器，直接从「模板 ConstIO + 模板权重」求出
(权重偏移, 落点偏移, 长度) 段表。

布局只与 shape 有关、与数值无关，所以段表对同 shape 的任何权重都成立。
这就是 B 路线「任意权重即插即跑」的底层机制。

对外接口：
    build_window_index(reg, w=8)   → dict, 8 槽窗口 → 落点列表
    align_runs(reg, w, idx)        → [[w_off, blob_off, len], ...]（主匹配）
    second_pass(reg, w, segs, positions, counts, N) → 补碎片
    best_order(reg, arr, idx, positions, counts)    → (order_tag, segs, cov)
    apply_runs(blob_f16, arr, order, segs)          → 写入并返回槽数
"""
from __future__ import annotations

import ctypes
import os
import numpy as np

_FASTPACK = None
_FASTPACK_TRIED = False


def _get_fastpack():
    """懒加载 native/_fastpack.dll 的 OpenMP 多线程 scatter；缺失则回退 NumPy。"""
    global _FASTPACK, _FASTPACK_TRIED
    if _FASTPACK_TRIED:
        return _FASTPACK
    _FASTPACK_TRIED = True
    try:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_fastpack.dll")
        lib = ctypes.CDLL(p)
        fn = lib.fast_scatter_runs
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        fn.restype = ctypes.c_int64
        _FASTPACK = fn
    except Exception:
        _FASTPACK = None
    return _FASTPACK

W = 8


def _bits(reg: np.ndarray) -> np.ndarray:
    """取原始位模式（f16→uint16）。布局匹配要的是逐字节相同，
    按浮点值哈希会把 -0.0/+0.0 与各种 NaN 混成一类，这里一律走整数位。"""
    if reg.dtype == np.float16:
        return reg.view(np.uint16)
    if reg.dtype == np.float32:
        return reg.view(np.uint32)
    return reg.astype(np.uint64)


def _hash32(bits: np.ndarray, w: int, M: int) -> np.ndarray:
    """滚动多项式哈希，全程 uint32 模 2^32：索引体积减半、二分快一倍多。

    32 位空间在 6.6M 窗口下有少数碰撞，靠后续逐字节校验兜底（只会让
    个别 run 变短，不会写错）。
    """
    base = np.uint32(1000003)
    b32 = bits.astype(np.uint32, copy=False)
    if b32.dtype != np.uint32:
        b32 = bits.astype(np.uint32)
    h = np.zeros(M, dtype=np.uint32)
    with np.errstate(over="ignore"):
        for k in range(w):
            h *= base
            h += b32[k:k + M]
    return h


class WindowIndex:
    """8 槽窗口的哈希索引（uint32，约 80 MB）。

    之前用 dict{16 字节 → 位置列表}，6.6M 槽的 ConstIO 要吃掉 1 GB 以上，
    在 32 GB 机器上叠加编译峰值会把内存打满。这里改成哈希 + 排序 + 二分。
    窗口按 **步长 1** 采样（不是非重叠），这样任意偏移都能命中，
    向量化对齐才能直接落到每个窗口的候选槽位。
    """

    def __init__(self, reg: np.ndarray, w: int = W):
        self.w = w
        N = reg.size
        M = max(0, N - w + 1)
        bits = _bits(reg)                        # 视图，不拷贝
        h = np.zeros(M, dtype=np.uint32)
        base = np.uint32(1000003)
        with np.errstate(over="ignore"):
            for k in range(w):
                h *= base
                h += bits[k:k + M]               # uint16 按安全转换加进 uint32，免去 1.4 GB 的 uint32 副本
        # 排序不必稳定：同哈希的落点任何顺序都行（后续逐字节校验兜底）。
        # 实测 40M uint32：stable（radix argsort）42.9 s，默认快排 6.5 s，353M 省约 10 分钟/段。
        o64 = np.argsort(h)
        self.order = o64.astype(np.int32)
        del o64
        self.sorted_h = h[self.order]
        del h                                    # lookup 只用 sorted_h/order
        self.M = M

    def lookup(self, wslice: np.ndarray) -> np.ndarray:
        """返回该 8 槽窗口在 ConstIO 里的全部起始槽位。"""
        sb = _bits(np.ascontiguousarray(wslice[:self.w])).astype(np.uint64)
        h = _hash32(sb, self.w, 1)
        lo = int(np.searchsorted(self.sorted_h, h[0], "left"))
        hi = int(np.searchsorted(self.sorted_h, h[0], "right"))
        return self.order[lo:hi]

    def lookup_many(self, bits: np.ndarray):
        """批量版 lookup：给定权重位串，返回每个窗口的 (lo, hi)。"""
        w = self.w
        M = max(0, bits.size - w + 1)
        h = _hash32(bits, w, M)
        lo = np.searchsorted(self.sorted_h, h, "left")
        hi = np.searchsorted(self.sorted_h, h, "right")
        return lo, hi


def build_window_index(reg: np.ndarray, w: int = W):
    return WindowIndex(reg, w)


def _positions_fn(reg: np.ndarray):
    """值 → 全部落点。按位模式索引（-0.0/NaN 不会和张成同一类）。"""
    b = _bits(reg)
    order = np.argsort(b, kind="stable")
    sb = b[order]
    vals, cnts = np.unique(b, return_counts=True)
    counts = {int(v): int(c) for v, c in zip(vals, cnts)}
    o32 = order.astype(np.int32)
    del order

    def positions(v):
        lo = int(np.searchsorted(sb, v, "left"))
        hi = int(np.searchsorted(sb, v, "right"))
        return o32[lo:hi]

    return positions, counts


def align_runs(reg: np.ndarray, w: np.ndarray, idx: dict, minlen: int = 64):
    n, N = w.size, reg.size
    segs, i, prev_end = [], 0, None
    while i <= n - W:
        best = None
        if (prev_end is not None and prev_end + W <= N
                and np.array_equal(reg[prev_end:prev_end + W], w[i:i + W])):
            L = W
            while i + L < n and prev_end + L < N and reg[prev_end + L] == w[i + L]:
                L += 1
            best = (prev_end, L)
        if best is None:
            for c in idx.lookup(w[i:i + W])[:16]:
                L = W
                while i + L < n and c + L < N and reg[c + L] == w[i + L]:
                    L += 1
                if best is None or L > best[1]:
                    best = (c, L)
        if best is None:
            i += 1
            continue
        c, L = best
        if segs and segs[-1][0] + segs[-1][2] == i and segs[-1][1] + segs[-1][2] == c:
            segs[-1][2] += L
        else:
            segs.append([int(i), int(c), int(L)])
        i += L
        prev_end = c + L
    return [s for s in segs if s[2] >= minlen]


def _bulk_match(rb, fb, ps, chunk: int = 262144):
    """在候选起点集里批量找「整段字节相同」的位置（分块向量化）。

    分块大小必须随段长自适应：chunk*L 超过千万元素就会把内存和缓存打爆
    （5120 长的 proj.weight 片段曾因此卡住十几分钟）。
    """
    L = int(fb.size)
    off = np.arange(L, dtype=np.int64)
    step = int(max(1, min(chunk, 4_000_000 // max(1, L))))
    for a in range(0, int(ps.size), step):
        p = ps[a:a + step]
        p = p[(p >= 0) & (p + L <= rb.size)]
        if p.size == 0:
            continue
        m = rb[p[:, None] + off[None, :]] == fb[None, :]
        rows = np.flatnonzero(m.all(axis=1))
        if rows.size:
            return int(p[rows[0]])
    return None


def second_pass(reg, w, segs, positions, counts, N, k: int = 64):
    """补缝：优先在「邻居斜线附近」找落点，只在附近没有时才全量扫候选。

    直接取最稀有值的全部候选会让常见值（0 等）返回上百万位置，
    逐条 array_equal 是 100 s 级的开销；这里用二分取最近的 k 个候选。
    """
    n = w.size
    cov = np.zeros(n, bool)
    for (i, c, L) in segs:
        cov[i:i + L] = True
    miss = np.flatnonzero(~cov)
    if miss.size == 0:
        return segs, 0
    starts = miss[np.r_[True, np.diff(miss) > 1]]
    segs_sorted = sorted(segs)
    seg_starts = np.array([s[0] for s in segs_sorted], dtype=np.int64)
    sb_all = _bits(w)
    extra, fail = [], 0
    frags = []
    for st in starts.tolist():
        e = st
        while e < n and not cov[e]:
            e += 1
        frags.append((st, int(e)))
    while frags:
        s, e = frags.pop()
        L = e - s
        if L < 1 or cov[s]:
            continue
        fbits = sb_all[s:e]
        if not fbits.any():                    # 全零缝隙：模板槽本来就是 0，跳过
            continue
        e0 = None
        k2 = int(np.searchsorted(seg_starts, s)) - 1
        if k2 >= 0:
            pi, pc, pL = segs_sorted[k2]
            if pi + pL == s:
                e0 = int(pc - pi + s)
        if e0 is None and k2 + 1 < len(segs_sorted):
            nj, nc, nL = segs_sorted[k2 + 1]
            if nj == e:
                e0 = int(nc - nj + s)
        j = int(np.argmin([counts.get(int(v), N) for v in fbits]))
        ps_all = positions(int(fbits[j])) - j
        found = None
        if ps_all.size:
            if e0 is not None:
                t = int(np.searchsorted(ps_all, e0))
                lo = max(0, t - k // 2)
                ps = ps_all[lo:min(ps_all.size, lo + k)]
            else:
                ps = ps_all[:k]
            ps = ps[(ps >= 0) & (ps + L <= N)]
            for p in ps:
                if np.array_equal(reg[p:p + L], w[s:e]):
                    found = int(p)
                    break
            if found is None:
                cand = ps_all[(ps_all >= 0) & (ps_all + L <= N)]
                found = _bulk_match(_bits(reg), fbits, cand)
        if found is not None:
            extra.append([int(s), found, L])
            cov[s:e] = True
        elif L == 1:
            fail += 1
        else:                                  # 整段放不下（跨槽空洞）→ 二分继续拆
            m = (s + e) // 2
            frags.append((m, e))
            frags.append((s, m))
    return sorted(segs + extra, key=lambda x: x[0]), fail


def order_candidates(arr: np.ndarray):
    out = [("flat", np.float16(arr).reshape(-1))]
    if arr.ndim == 4:
        out.append(("ohwc", np.float16(arr).transpose(0, 2, 3, 1).reshape(-1)))
        out.append(("hwco", np.float16(arr).transpose(2, 3, 1, 0).reshape(-1)))
        out.append(("hwoc", np.float16(arr).transpose(2, 3, 0, 1).reshape(-1)))
    return out


def align_fast(reg, w, idx, minlen: int = 8):
    """向量化对齐：一次求出全部窗口的唯一候选，再按「对角线连续」切成 run。

    相比 align_runs 的逐窗口 Python 循环（3.28M 元素要十几分钟），
    这里全部是 numpy 数组运算，千万级元素也是秒级。
    只接受**唯一命中**的窗口（hi-lo==1）做锚点，多义窗口留给 second_pass 逐字节校验。
    """
    w = np.ascontiguousarray(w, dtype=np.float16)
    n, N, W_ = w.size, reg.size, idx.w
    if n < W_:
        return []
    bits = _bits(w).astype(np.uint64)
    import os
    import time
    dbg = os.environ.get("NPUX_ALIGN_TIME") == "2"
    _t0 = time.time()
    lo, hi = idx.lookup_many(bits)
    if dbg:
        print("        lookup_many %.2fs" % (time.time() - _t0), flush=True)
    uniq = (hi - lo) == 1
    if not uniq.any():
        return []
    M = lo.size
    pos = np.full(M, -1, dtype=np.int64)
    pos[uniq] = idx.order[lo[uniq]]
    ok = pos >= 0
    d = np.where(ok, pos - np.arange(M, dtype=np.int64), np.int64(-1))
    if dbg:
        print("        anchor %.2fs 唯一命中 %d/%d" % (time.time() - _t0, int(uniq.sum()), M), flush=True)

    idxv = np.flatnonzero(ok)
    if idxv.size == 0:
        return []
    dv = d[idxv]
    brk = np.ones(idxv.size, dtype=bool)
    brk[1:] = (np.diff(idxv) != 1) | (dv[1:] != dv[:-1])
    starts = idxv[brk]
    ends = np.r_[starts[1:], idxv[-1] + 1]
    segs = []
    w_end = 0
    for s, e in zip(starts.tolist(), ends.tolist()):
        dd = int(d[s])
        c0 = s + dd
        if s < w_end:                           # 与前一段重叠：从重叠处截断，避免重复计覆盖
            shift = w_end - s
            s += shift
            c0 += shift
        if s >= e:
            continue
        L = (e - s) + W_ - 1                    # 最后一个窗口覆盖到 e-1+W
        L = int(min(L, n - s, N - c0))
        if L <= 0:
            continue
        if not np.array_equal(reg[c0:c0 + L], w[s:s + L]):
            # 锚点连续但尾部字节不符（多义窗口混入），回退成逐窗口校验
            k = W_
            while k < L and reg[c0 + k] == w[s + k]:
                k += 1
            L = k
        if segs and segs[-1][0] + segs[-1][2] == s and segs[-1][1] + segs[-1][2] == c0:
            segs[-1][2] += L
        else:
            segs.append([int(s), int(c0), int(L)])
        w_end = s + L
    return [s for s in segs if s[2] >= minlen]


def screen_order(w, idx, k: int = 128) -> float:
    """抽样估命中率：随机取 k 个窗口查索引，唯一命中占比。

    全量对齐一个 3.7M 元素的权重约 5~10 s，四个候选顺序就是几十秒。
    先花 1 ms 抽 128 个窗口打分，只全量跑分数靠前的那一两个顺序。
    """
    n = w.size
    if n < idx.w:
        return 0.0
    m = n - idx.w
    pos = np.linspace(0, m, num=min(k, m + 1)).astype(np.int64)
    bits = _bits(np.ascontiguousarray(w, dtype=np.float16)).astype(np.uint64)
    hit = 0
    for i in pos.tolist():
        h = _hash32(bits[i:i + idx.w], idx.w, 1)
        lo = int(np.searchsorted(idx.sorted_h, h[0], "left"))
        hi = int(np.searchsorted(idx.sorted_h, h[0], "right"))
        if hi - lo == 1:
            hit += 1
    return hit / max(1, pos.size)


def align_sampled(reg, w, idx, stride: int = 16, minlen: int = 8):
    """抽样锚点对齐：只对每 stride 个窗口查索引，再把同对角线的锚点连成 run。

    全量二分是随机访存（3.7M 查询 ≈ 20 s），而布局里的 run 平均有上百元素长，
    stride=16 的锚点足以覆盖，代价降到 1/16；剩余 <stride 的空隙交给 second_pass。
    """
    w_ = idx.w
    n, N = w.size, reg.size
    if n < w_:
        return []
    bu = _bits(np.ascontiguousarray(w, dtype=np.float16)).astype(np.uint32)
    starts = np.arange(0, n - w_ + 1, stride, dtype=np.int64)
    coef = np.array([pow(1000003, w_ - 1 - k, 1 << 32) for k in range(w_)],
                    dtype=np.uint32)
    buf = bu[starts[:, None] + np.arange(w_, dtype=np.int64)[None, :]]
    with np.errstate(over="ignore"):
        h32 = (buf * coef[None, :]).sum(axis=1, dtype=np.uint32)
    lo = np.searchsorted(idx.sorted_h, h32, "left")
    hi = np.searchsorted(idx.sorted_h, h32, "right")
    uniq = (hi - lo) == 1
    if not uniq.any():
        return []
    ii = starts[uniq]
    cc = idx.order[lo[uniq]]
    dd = cc - ii
    o = np.lexsort((ii, dd))
    ii, cc, dd = ii[o], cc[o], dd[o]
    brk = np.ones(ii.size, dtype=bool)
    brk[1:] = (dd[1:] != dd[:-1]) | (ii[1:] != ii[:-1] + stride)
    gs = np.flatnonzero(brk)
    ge = np.r_[gs[1:], ii.size]

    segs, w_end = [], 0
    groups = []
    for a, bnd in zip(gs.tolist(), ge.tolist()):
        groups.append((int(ii[a]), int(cc[a]), int(min(int(ii[bnd - 1]) + stride, n))))
    groups.sort()                                   # 按权重偏移处理，重叠截断才有意义
    for i0, c0, anchor_end in groups:
        if i0 < w_end:                              # 与前一段重叠，截断
            sh = w_end - i0
            i0 += sh
            c0 += sh
            if i0 >= anchor_end:
                continue
        L = int(min(anchor_end - i0, N - c0))
        if L <= 0:
            continue
        if not np.array_equal(reg[c0:c0 + L], w[i0:i0 + L]):
            bad = np.flatnonzero(reg[c0:c0 + L] != w[i0:i0 + L])
            L = int(bad[0])
            if L <= 0:
                continue
        Lmax = int(min(n - i0, N - c0))
        k = L
        while k < Lmax:                             # 块比较向右扩展
            step = int(min(4096, Lmax - k))
            eq = reg[c0 + k:c0 + k + step] == w[i0 + k:i0 + k + step]
            if bool(eq.all()):
                k += step
                continue
            k += int(np.argmax(~eq))
            break
        L = k
        if segs and segs[-1][0] + segs[-1][2] == i0 and segs[-1][1] + segs[-1][2] == c0:
            segs[-1][2] += L
        else:
            segs.append([int(i0), int(c0), int(L)])
        w_end = i0 + L
    return _stitch(reg, w, segs, n, N, minlen)


def _stitch(reg, w, segs, n, N, minlen: int = 8, rounds: int = 3):
    """把相邻 run 之间的小缝隙按两侧的对角线补上（逐字节校验）。

    抽样锚点只能保证每 stride 个位置有一个锚点，缝隙通常十几元素；
    顺着前一段或后一段的 d 试探即可，比逐值反查便宜几个数量级。
    """
    if not segs:
        return []
    segs = [list(map(int, s)) for s in sorted(segs)]
    for _ in range(rounds):
        for k in range(len(segs) - 1):
            i, c, L = segs[k]
            j, cj, Lj = segs[k + 1]
            s, e = i + L, j
            gap = e - s
            if gap <= 0 or gap > 4096:
                continue
            done, done_d = 0, None
            for d in (c - i, cj - j):
                c0 = s + d
                if c0 < 0 or c0 + gap > N:
                    continue
                eq = reg[c0:c0 + gap] == w[s:s + gap]
                k2 = 0
                while k2 < gap and bool(eq[k2]):
                    k2 += 1
                if k2 > done:
                    done, done_d = k2, d
            if done:
                # 只有和「前一段」同对角线时才能并入前一段；
                # 若是后一段的对角线，必须并入后一段（否则槽位整体错位）。
                if done_d == c - i:
                    segs[k][2] = L + done
                elif done_d == cj - j:
                    segs[k + 1] = [j - done, cj - done, Lj + done]
        # 合并已连上的段
        merged = [segs[0]]
        for i, c, L in segs[1:]:
            if merged[-1][0] + merged[-1][2] == i and merged[-1][1] + merged[-1][2] == c:
                merged[-1][2] += L
            else:
                merged.append([i, c, L])
        if len(merged) == len(segs):
            segs = merged
            break
        segs = merged
    return [s for s in segs if s[2] >= minlen]


def best_order(reg, arr, idx, positions, counts, minlen: int = 8):
    import os
    import time
    dbg = os.environ.get("NPUX_ALIGN_TIME") == "1"
    cands = order_candidates(arr)
    if len(cands) > 1:
        scored = [(screen_order(w, idx), i) for i, (_t, w) in enumerate(cands)]
        scored.sort(reverse=True)
        top = scored[0][0]
        keep = [cands[i] for sc, i in scored if sc >= max(0.02, 0.4 * top)][:2]
        if not keep:
            keep = [cands[scored[0][1]]]
        if dbg:
            print("      预筛 %s → 保留 %s"
                  % (["%.2f" % s for s, _ in scored], [k for k, _ in keep]), flush=True)
        cands = keep
    best = None
    for tag, w in cands:
        n_size = int(w.size)
        t0 = time.time()
        if w.size >= 65536:
            segs = align_sampled(reg, w, idx, 16, minlen)
        else:
            segs = align_fast(reg, w, idx, minlen)
        t1 = time.time()
        cov0 = int(sum(s[2] for s in segs))
        segs, fail = second_pass(reg, w, segs, positions, counts, reg.size)
        t2 = time.time()
        segs = [s for s in segs if s[2] >= 4]
        cov = int(sum(s[2] for s in segs))
        if dbg:
            print("      [%s] fast %.1fs second %.1fs 段 %d 覆盖 %d→%d"
                  % (tag, t1 - t0, t2 - t1, len(segs), cov0, cov), flush=True)
        if best is None or cov > best[2]:
            best = (tag, segs, cov, int(w.size))
        if best[2] >= 0.9999 * n_size:          # 第一个顺序就够好，省掉后续候选
            break
    return best


def apply_runs(dst: np.ndarray, arr: np.ndarray, order: str, segs) -> int:
    if order == "flat":
        # 权重本来就是 f16 时不要 np.float16() 再拷一份整矩阵；直接复用视图。
        w = np.asarray(arr)
        if w.dtype != np.float16:
            w = w.astype(np.float16)
        if not w.flags.c_contiguous:
            w = np.ascontiguousarray(w)
        w = w.reshape(-1)
    else:
        w = np.float16(arr)
        if order == "ohwc":
            w = w.transpose(0, 2, 3, 1)
        elif order == "hwco":
            w = w.transpose(2, 3, 1, 0)
        elif order == "hwoc":
            w = w.transpose(2, 3, 0, 1)
        w = w.reshape(-1)

    s = segs if isinstance(segs, np.ndarray) else np.asarray(segs, dtype=np.int64)
    if len(s) and s.ndim == 2 and (int(s[0, 2]) and w.size % 8 == 0 and dst.size % 8 == 0
                                   and not (s % 8).any()):
        s = s.astype(np.int64, copy=False)
        nb = s[:, 2] // 8
        total = int(nb.sum())
        if total:
            dst_b = dst.reshape(-1, 8)
            src_b = w.reshape(-1, 8)
            cum = np.cumsum(nb) - nb
            block_off = np.arange(total, dtype=np.int64)
            if total == w.size // 8 and int(s[0, 0]) == 0 and bool(
                    np.all(s[1:, 0] == s[:-1, 0] + s[:-1, 2])):
                # runs 的源区间按顺序完整平铺整个权重：源是连续整块，
                # 只需一次按目标块索引的 scatter（比通用 gather+scatter 快约 2 倍）。
                # 每个 run 的目标块区间连续：起始块 = c//8，长度 nb。
                fp = _get_fastpack()
                if fp is not None and len(s) >= 256:
                    sc = s if s.flags.c_contiguous else np.ascontiguousarray(s)
                    fp(dst.ctypes.data, w.ctypes.data, sc.ctypes.data, len(sc))
                    return total * 8
                dst_idx = np.repeat(s[:, 1] // 8 - cum, nb) + block_off
                dst_b[dst_idx] = src_b[:total]
                return total * 8
            # 其余情况：8 元素块 gather/scatter 通用路径
            starts = s[:, 0] // 8
            src_idx = np.repeat(starts - cum, nb) + block_off
            dst_idx = np.repeat(s[:, 1] // 8 - cum, nb) + block_off
            dst_b[dst_idx] = src_b[src_idx]
            return total * 8
    n = 0
    for (i, c, L) in s:
        dst[int(c):int(c) + int(L)] = w[int(i):int(i) + int(L)]
        n += int(L)
    return n
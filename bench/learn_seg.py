"""通用段布局学习器：任意段、任意 shape → SegMap（机器可读）+ 逐字节回填校验。

流程：
  1. 编译一次模板 → ConstIO
  2. 4D 参数：先试 phase（遍历 rho），再试 grouped
  3. 2D 参数：试 phase(planes=1)
  4. 1D 参数：先按值匹配 16 B 记录表（bias），否则用位编码探针解 slotvec
  5. 全部回填 → 与原 blob 逐字节比较

用法：
  python bench/learn_seg.py --seg in1_res --h 135 --w 240
  python bench/learn_seg.py --all --h 135 --w 240
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bench.memguard  # noqa: E402,F401  RSS 看门狗：超阈值主动退出，防止整机内存打满
from collections import Counter

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                             # noqa: E402
from npux.diffusion.constio import get_section, scan_tables               # noqa: E402
from npux.diffusion.layout import (BiasTable, GroupedConv, PhaseConv,     # noqa: E402
                                       PhaseVec, LinearNatural, Runs, SegMap, SlotVec)
from npux.diffusion.segments import compile_segment                      # noqa: E402
from bench.build_segmap import build_index, try_grouped, try_phase, phase_slots_at  # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LAY = os.path.join(ROOT, "artifacts", "layout")


def _install_timing():
    """NPUX_TIME=1：给各探测步骤套计时打印（>0.2 s 才出声），用于找耗时大户。"""
    import functools
    import time as _time
    import npux.diffusion.align as AL

    def _wrap(fn, name):
        @functools.wraps(fn)
        def g(*a, **k):
            t = _time.time()
            r = fn(*a, **k)
            dt = _time.time() - t
            if dt > 0.2:
                print("      [t] %s %.1fs" % (name, dt), flush=True)
            return r
        return g

    for _n in ("try_contig", "try_phase_gen", "try_phase", "try_grouped",
               "find_bias_recs", "find_phasevec", "find_slotvec_rule",
               "find_slotvec_runs", "bit_map", "compile_tpl"):
        if _n in globals():
            globals()[_n] = _wrap(globals()[_n], _n)
    for _n in ("best_order", "build_window_index", "_positions_fn",
               "align_sampled", "second_pass", "_stitch"):
        if hasattr(AL, _n):
            setattr(AL, _n, _wrap(getattr(AL, _n), "align." + _n))


def inputs_for(mod, inames, sh, sw, ci=None, xch=None):
    """按段的输入名构造 feeds。sh/sw 必须是该段真实空间尺寸（调用方按 lvl 折好），不再猜。"""
    torch.manual_seed(0)
    split = ("skip" in inames) and (ci is not None) and (xch is not None)
    last = None
    if ci is not None and "skip" not in inames:
        xcs = [int(xch) if xch is not None else int(ci)]
    elif ci is not None:
        xcs = [int(xch)]
    else:  # 兼容旧诊断脚本：没给通道就按首参数和常用候选猜
        p0 = next(iter(mod.parameters()))
        c0 = [p0.shape[1]] if p0.dim() == 4 else []
        xcs = list(dict.fromkeys(int(c) for c in
                                 (c0 + [320, 640, 1280, 4, int(p0.shape[0])])))
    for cin in xcs:
        xs = []
        for nm in inames:
            if nm == "emb":
                xs.append(torch.randn(1, 1280))
            elif nm == "ctx":
                xs.append(torch.randn(1, 77, 2048))
            elif split and nm == "skip":
                xs.append(torch.randn(1, int(ci) - int(xch), sh, sw))
            else:
                xs.append(torch.randn(1, int(cin), sh, sw))
        try:
            mod(*xs)
            return xs
        except Exception as e:                              # noqa: BLE001
            last = e
    raise RuntimeError("输入构造失败 %s: %s"
                       % ([tuple(x.shape) for x in xs], last))


def compile_tpl(mod, inames, xs):
    return compile_segment(mod, inames, xs, "float16")[0]


def bit_map(mod, inames, xs, ref: bytes, name: str) -> list[int]:
    """位编码探针：返回每个元素对应的字节位置。"""
    n = mod.get_parameter(name).numel()
    nbit = max(1, int(np.ceil(np.log2(max(n, 2)))))
    acc = np.zeros(len(ref), np.int64)
    for b in range(nbit):
        m2 = copy.deepcopy(mod)
        with torch.no_grad():
            flat = m2.get_parameter(name).reshape(-1)
            idx = [i for i in range(n) if (i >> b) & 1]
            if idx:
                flat[torch.tensor(idx, dtype=torch.long)] += 3.0
        ci = np.frombuffer(get_section(compile_tpl(m2, inames, xs), ".data.ConstIO"),
                           np.uint8)
        if ci.size != len(ref):
            raise RuntimeError("ConstIO 长度变化：%s 位 %d" % (name, b))
        acc += (ci != np.frombuffer(ref, np.uint8)).astype(np.int64) << b
    half = acc.reshape(-1, 2)
    ok = half[:, 0] == half[:, 1]
    slot = half[:, 0]
    pos = [None] * n
    for v in np.flatnonzero(ok & (slot > 0)):
        x = int(slot[v])
        if x < n and pos[x] is None:
            pos[x] = int(v) * 2
    miss = [i for i in range(n) if pos[i] is None]
    if miss:
        # 元素 0 永远不被扰动：用邻近元素的步长外推，再用数值反查确认
        w16 = np.float16(mod.get_parameter(name).detach().numpy()).reshape(-1)
        bits = w16.view(np.uint16)
        got = [i for i in range(n) if pos[i] is not None]
        for i in miss:
            if not got:
                raise RuntimeError("%s 全未解析" % name)
            j = min(got, key=lambda k: abs(k - i))
            stride = 32
            if j + 1 < n and pos[j + 1] is not None:
                stride = pos[j + 1] - pos[j]
            elif j - 1 >= 0 and pos[j - 1] is not None:
                stride = pos[j] - pos[j - 1]
            cand = pos[j] + (i - j) * stride
            if not (0 <= cand < len(ref) and
                    np.frombuffer(ref, "<f2", 1, cand)[0].view(np.uint16) == bits[i]):
                # 兜底：在所有同值位置里找与步长最吻合的
                allp = [int(v) * 2 for v in np.flatnonzero(
                    np.frombuffer(ref, "<f2").view(np.uint16) == bits[i])]
                if not allp:
                    raise RuntimeError("%s 元素 %d 值在 ConstIO 中不存在" % (name, i))
                cand = min(allp, key=lambda p: abs(p - pos[j]))
            pos[i] = int(cand)
    return pos


def find_bias_recs(ci, v):
    """按值找 16 B 记录表（记录 = {u32 a, u32 标志位, f32 1.0, f32 bias}）。

    跨 shape 实测：标志位不一定是 0x00FFFFFF，记录顺序也有置换、还会按块重置 a，
    所以不靠表头字段，直接扫「f32@+8 == 1.0 且 f32@+12 落在 bias 取值集合里」的记录，
    再按值一一配对（同值记录可互换：写入的是同一个值）。
    """
    n = int(v.size)
    if n == 0:
        return None
    bits = np.asarray(v, dtype=np.float32).view(np.uint32)
    want: dict[int, list[int]] = {}
    for i in range(n):
        want.setdefault(int(bits[i]), []).append(i)
    # 向量化扫表：旧写法逐 4 B 循环 np.frombuffer，350M 词 ConstIO 下一次 ~4 分钟
    uu = np.frombuffer(ci[:len(ci) // 4 * 4], "<u4")
    js = np.flatnonzero(uu[2:] == 0x3F800000)        # 记录起点 s=4j，f32@+8 是 1.0
    js = js[js <= (len(ci) - 16) // 4]               # 原扫描条件 s + 16 <= len(ci)
    if js.size == 0:
        return None
    dv = uu[js + 3]
    keys = np.fromiter(want.keys(), dtype=np.int64, count=len(want))
    # 只保留落在 want 键集合里的候选记录
    keys_s = np.sort(keys.astype(np.uint64))
    k2 = np.searchsorted(keys_s, dv.astype(np.uint64))
    k2[k2 >= keys_s.size] = 0
    keep = keys_s[k2] == dv.astype(np.uint64)
    js, dv = js[keep], dv[keep]
    if js.size == 0:
        return None
    # 按 (值, 记录偏移) 稳定排序后分组，保持与原按 s 升序扫描一致的配对顺序
    o = np.argsort(dv.astype(np.uint64), kind="stable")
    dv_s = dv[o].astype(np.uint64)
    js_s = js[o]
    recs = [None] * n
    for b, idxs in want.items():
        bu = np.uint64(b)
        lo = int(np.searchsorted(dv_s, bu))
        hi = int(np.searchsorted(dv_s, bu, side="right"))
        if hi - lo != len(idxs):
            return None
        rs = js_s[lo:hi] * 4
        for i, r in zip(idxs, rs):
            recs[i] = int(r)
    return recs


def _phase_base(index, fb, smp, sl, n):
    """从样本里选「出现次数最少」的那个值的所有可能基址做候选，其余样本按 membership 打分。
    返回 (base, hit)；找不到返回 (None, 0)。避免常见值（出现几千万次）把票箱撑爆。"""
    lists = [index.get(int(fb[i])) for i in smp]
    order = sorted(range(len(smp)),
                   key=lambda k: (lists[k] is None, 0 if lists[k] is None else int(lists[k].size)))
    k0 = order[0]
    lst0 = lists[k0]
    if lst0 is None or lst0.size == 0:
        return None, 0
    b0 = lst0 - int(sl[k0])
    b0 = b0[(b0 >= 0) & (b0 < n)]
    if b0.size > 4096:
        b0 = b0[:4096]
    best_hit, best_base = 0, None
    for base in b0.tolist():
        hit = 0
        for k in range(len(smp)):
            lst = lists[k]
            if lst is None:
                continue
            p = base + int(sl[k])
            j = int(np.searchsorted(lst, p))
            if j < lst.size and int(lst[j]) == p:
                hit += 1
        if hit > best_hit:
            best_hit, best_base = hit, base
    return best_base, best_hit


def try_phase_gen(index, fb, shp, n, rng):
    """通用 phase 探测：rho ∈ {out//2, 0}，chunk ∈ {(out//2)*per, out*per}。"""
    out, cin = shp[0], shp[1]
    planes = int(np.prod(shp[2:]))
    per = planes * cin
    tot = out * cin * planes
    smp = np.sort(rng.choice(tot, min(96, tot), replace=False))
    for rho in (out // 2, 160, cin // 2, out // 4, cin, out, 0):
        for chunk in ((out // 2) * per, out * per, per, cin * per):
            sl = phase_slots_at(shp, rho, chunk, smp)
            base, hitc = _phase_base(index, fb, smp, sl, n)
            if base is None or hitc < 0.9 * smp.size:
                continue
            return PhaseConv(out, cin, planes, rho, chunk, base)
    return None


def try_contig(index, fb, n, rng):
    """整块连续布局：pos(i) = base + i（行主序平铺）。

    640 通道的 c1/c2/emb 实测都是这种形态（ConstIO 里一大段连续槽）。
    """
    tot = int(fb.size)
    if tot < 32:
        return None
    smp = np.sort(rng.choice(tot, min(64, tot), replace=False))
    cand = index.get(int(fb[0]))
    if cand is None:
        return None
    cand = cand[(cand >= 0) & (cand + tot <= n)]
    for b in cand[:512]:
        ok = True
        for i in smp:
            lst = index.get(int(fb[i]))
            if lst is None or int(b + i) not in lst:
                ok = False
                break
        if ok:
            return int(b)
    return None


def find_phasevec(ci, v):
    """检测 1D 参数的 f32 相位槽布局（如 blocks.*.ff.bias）：返回 PhaseVec 或 None。

    模型：值和 PhaseConv(cin=1, planes=1) 同款相位置换（rho/chunk/block/step/period），
    写到 base + 16*slot 的 f32 槽里，值为 f32(f16(w))。
    """
    n = int(np.size(v))
    if n < 16:
        return None
    sf = np.float32(np.float16(v).reshape(-1))
    f4 = np.frombuffer(ci, "<f4")
    vals, cnt = np.unique(sf, return_counts=True)
    if vals.size == 0:
        return None
    u = vals[int(np.argmin(cnt))]
    k = int(np.flatnonzero(sf == u)[0])
    cands = [int(c) for c in np.flatnonzero(f4 == u) * 4]
    if not cands:
        return None
    nbytes = len(ci)
    blocks = [b for b in (8, 16, 32, 64) if n % b == 0]
    for block in blocks:
        nb = n // block
        pers = []
        for x in (nb, nb // 2, 10, 16, 8, 20, 32, 4, 5, 64, 40):
            if 1 <= x <= nb and x not in pers:
                pers.append(x)
        for rho in (n // 2, 0):
            j0 = (np.arange(n) - rho) % n
            b0, pi0 = np.divmod(j0, block)
            for step in range(1, block):
                for per in pers:
                    r = (step * (b0 % per)) % block
                    sl = b0 * block + (pi0 + r) % block
                    sk = int(sl[k])
                    for c in cands:
                        base = c - 16 * sk
                        if base < 0 or base + 16 * n > nbytes or base % 4:
                            continue
                        got = f4[(base + 16 * sl) // 4]
                        if np.array_equal(got, sf):
                            return PhaseVec(n, rho, n, block, step, per, base)
    return None


def find_slotvec_rule(index, fb, nbytes, rng):
    """免编译找 γ 型槽位阵列：pos = base + pitch*(i//16) + 32*(i%16)。

    pitch 试 528/544/512/576/560（不同段/通道数下分配器对齐可能不同）。
    """
    n = fb.size
    if n < 64:
        return None
    cnt = Counter(fb.tolist())
    order = sorted(range(n), key=lambda i: cnt[int(fb[i])])
    picks = order[:min(16, n)]
    for pitch in (528, 544, 512, 576, 560, 520, 536):
        votes = Counter()
        for i in picks:
            lst = index.get(int(fb[i]))
            if lst is None:
                continue
            off = pitch * (i // 16) + 32 * (i % 16)
            q = lst - off
            q = q[(q >= 0) & (q < nbytes)]
            for v in q:
                votes[int(v)] += 1
        for base, hit in votes.most_common(3):
            if hit < 0.5 * len(picks):
                continue
            smp = rng.choice(n, min(96, n), replace=False)
            ok = True
            for i in smp:
                p = base + pitch * (i // 16) + 32 * (i % 16)
                lst = index.get(int(fb[i]))
                if p + 2 > nbytes or lst is None or p not in lst:
                    ok = False
                    break
            if ok:
                return [base + pitch * (i // 16) + 32 * (i % 16) for i in range(n)]
    return None


def find_slotvec_runs(index, fb, nbytes):
    """免编译找 γ 型槽位阵列（run 贪心版，比 pitch 规则更通用）。

    136×240 各段实测：γ 的落点是一串「16 槽（=32 B）步距的连续 run」——
    index 是词（u16）索引，run 内 pos_word[i] = base + 16*i，run 长 80 或 16、base 跳变。
    从 i 起用 fb[i] 的全部出现位置推候选 base，向后逐元素验证取最长 run。
    返回字节偏移（= 词索引×2）。
    """
    n = fb.size
    pos = np.full(n, -1, np.int64)
    i = 0
    while i < n:
        lst = index.get(int(fb[i]))
        if lst is None or lst.size == 0:
            return None
        cset = set()
        for p in lst.tolist():
            cset.add(int(p) - 16 * i)
        best = (0, 0)
        for base in cset:
            j = i
            while j < n:
                p = base + 16 * j
                if p < 0 or p >= nbytes:
                    break
                l2 = index.get(int(fb[j]))
                if l2 is None or l2.size == 0:
                    break
                k = int(np.searchsorted(l2, p))
                if k >= l2.size or int(l2[k]) != p:
                    break
                j += 1
            if j - i > best[0]:
                best = (j - i, base)
        if best[0] == 0:
            return None
        length, base = best
        pos[i:i + length] = base + 16 * np.arange(i, i + length)
        i += length
    return [int(x) * 2 for x in pos.tolist()]


def slotvec_ok(ci, fb, pos):
    """自检：把 fb 写到 pos 后必须逐字节复现原值（同值互换也算过）。"""
    if pos is None or len(pos) != fb.size:
        return False
    arr = np.frombuffer(ci, "<u2")
    for k, p in enumerate(pos):
        w = int(p) // 2
        if w < 0 or w >= arr.size or int(arr[w]) != int(fb[k]):
            return False
    return True


def fix_runs_overlap(segs):
    """runs 段 dst 去重：按 dst 排序，后段与前面的 dst 重叠时裁掉重叠前缀。

    align_sampled/_stitch/second_pass 可能产出 dst 重叠 1~若干元素的段，
    apply_runs 顺序写时后段覆盖前段，导致回填差 2 B/处。裁掉后段前缀即可。
    """
    arr = sorted(((int(i), int(c), int(L)) for i, c, L in segs), key=lambda x: (x[1], x[0]))
    out, end = [], -1
    for i, c, L in arr:
        if c < end:
            sh = end - c
            if sh >= L:
                continue
            c += sh
            i += sh
            L -= sh
        out.append([i, c, L])
        end = c + L
    return out


def learn(seg_name, h, w, verbose=True, a=None):
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == seg_name)
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    lvl = int(seg[4])
    sh, sw = h, w
    for _ in range(lvl):                     # 每次 /2 向上取整，与 stride2 pad1 conv 一致
        sh, sw = -(-sh // 2), -(-sw // 2)
    xs = inputs_for(mod, inames, sh, sw, ci=seg[3], xch=seg[8])
    if verbose:
        print("   [%s] lvl=%d 空间 %dx%d 输入 %s"
              % (seg_name, lvl, sh, sw, [tuple(x.shape) for x in xs]), flush=True)
    td = os.path.join(ROOT, "artifacts", "blobs", "136x240_tpl")
    os.makedirs(td, exist_ok=True)
    tp = os.path.join(td, "%s.blob" % seg_name)
    if not os.path.exists(tp):
        # 编译放子进程：VCL 编译峰值 ~13 GB 且进程内不归还；本进程只读回 blob
        import subprocess
        print("   [tpl] 子进程编译模板 → %s" % tp, flush=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "bench", "make_tpl.py"),
                        "--seg", seg_name, "--h", str(h), "--w", str(w)], check=True)
    with open(tp, "rb") as rf:
        blob = rf.read()
    print("   [tpl] 复用模板 %s (%.1f MB)" % (tp, len(blob) / 1048576), flush=True)
    ci = get_section(blob, ".data.ConstIO")
    del blob
    arr = np.frombuffer(ci, "<f2")
    index = build_index(arr.view(np.uint16))
    n = arr.size
    rng = np.random.default_rng(0)

    tables = [t for t in scan_tables(ci, 8) if t.start + len(t) * 16 <= len(ci)]
    # 每张表的 f32@+12（bias 槽）strided 只读视图：旧代码逐记录 np.frombuffer 构数组太慢
    _tb = []
    for t in tables:
        L = len(t)
        if L <= 0:
            continue
        vals = np.ndarray(shape=(L,), dtype="<f4", buffer=ci,
                          offset=int(t.start) + 12, strides=(16,))
        _tb.append((int(t.start), L, vals))
    areg = np.frombuffer(ci, "<f2")            # 视图只读，不再拷贝 0.7 GB
    _st = {}

    def align_try(p):
        from npux.diffusion import align as AL
        if "idx" not in _st:
            _st["idx"] = AL.build_window_index(areg)
            # 落点表复用 build_index 的倒排索引（值→int32 位置数组），
            # 不再跑 AL._positions_fn（它内部 argsort+unique 再吃 5-6 GB）
            _empty = np.zeros(0, dtype=np.int32)
            def _pos(v, _ix=index, _e=_empty):
                r = _ix.get(int(v))
                return r if r is not None else _e
            _st["pos"] = _pos
            _st["cnt"] = {k: int(v.size) for k, v in index.items()}
        arr = p.detach().numpy() if hasattr(p, "detach") else np.asarray(p)
        tag, segs, cov, size = AL.best_order(areg, arr, _st["idx"],
                                             _st["pos"], _st["cnt"])
        if cov < 0.999 * size:
            return None
        return Runs(tag, fix_runs_overlap(segs), size)
    P = {k: v.detach().numpy() for k, v in mod.named_parameters()}
    items, unmapped, notes = {}, [], []

    focus = set(a.only.split(",")) if getattr(a, "only", None) else None
    for name, p in P.items():
        if focus and name not in focus:
            continue
        print("   > %s %s" % (name, tuple(int(x) for x in p.shape)), flush=True)
        shp = tuple(int(x) for x in p.shape)
        w16 = np.float16(p).reshape(-1)
        fb = w16.view(np.uint16)
        if len(shp) >= 2:
            b = try_contig(index, fb, n, rng)
            if b is not None:
                items[name] = LinearNatural(1, int(fb.size), b)
                notes.append("%s contig base=%d" % (name, b))
                continue
        if len(shp) == 4:
            got = try_phase_gen(index, fb, shp, n, rng)
            if got:
                items[name] = got
                continue
            # try_phase 暴力版太慢（mid 实测 3743 s 返回 None），跳过
            g = try_grouped(index, fb, shp, n, rng, arr.view(np.uint16))
            if g:
                items[name] = g
                continue
        elif len(shp) == 2:
            out, cin = shp
            for rho in (out // 2, 0):
                for chunk in ((out // 2) * cin, out * cin, cin):
                    e = PhaseConv(out, cin, 1, rho, chunk, 0)
                    sl = (e.slots()).reshape(-1)
                    smp = rng.choice(out * cin, min(64, out * cin), replace=False)
                    base, hitc = _phase_base(index, fb, smp, sl, n)
                    if base is not None and hitc == smp.size:
                        items[name] = PhaseConv(out, cin, 1, rho, chunk, base)
                        notes.append("%s phase2d rho=%d base=%d" % (name, rho, base))
                        break
                if name in items:
                    break
        if name in items:
            continue

        # 1D：先试记录表（bias）
        if w16.size and len(shp) == 1:
            v = np.float16(p).astype(np.float32)
            vbits = np.where(v == 0, 0, v.view(np.uint32)).astype(np.uint64)
            # 先按值直接找 16 B 记录表（不依赖表头魔数，跨 shape 更稳）
            rrecs = find_bias_recs(ci, v)
            if rrecs is not None:
                items[name] = BiasTable(rrecs[0], len(rrecs), recs=rrecs)
                notes.append("%s bias recs via value-chain (rec0=%d)" % (name, rrecs[0]))
                continue
            matched = False
            for st, L, stored in _tb:
                if L != v.size:
                    continue
                if np.array_equal(np.array(stored), v):
                    items[name] = BiasTable(st, L)
                    matched = True
                    break
            if matched:
                continue
            # 多表拼接（c2.bias 型）：先按「整表 == 参数某连续切片」匹配，再退化为逐值配对
            recs = [None] * v.size
            used_slices = set()
            for st, L, stored in sorted(_tb, key=lambda z: z[0]):
                if L > v.size:
                    continue
                stored_a = np.asarray(stored)
                for off in range(0, v.size - L + 1, L):
                    if off in used_slices:
                        continue
                    if np.array_equal(stored_a, v[off:off + L]):
                        for k in range(L):
                            recs[off + k] = st + k * 16
                        used_slices.add(off)
                        break
            if all(r is not None for r in recs):
                items[name] = BiasTable(recs[0], len(recs), recs=recs)
                continue

            # 逐值配对（旧双循环逐记录 np.frombuffer，10240 元素 × 上千记录要跑小时级）
            # 向量化：建「值 → 记录队列」，队列顺序 =（表顺序, k 升序），取时即为首个未占用记录
            okall = True
            recs = [None] * v.size
            qbits, qrec = [], []
            for st, L, stored in _tb:
                a = np.array(stored, dtype=np.float32)
                bits = a.view(np.uint32).copy()
                bits[a == 0] = 0                       # -0.0 视同 +0.0（与 float == 一致）
                bits[np.isnan(a)] = 0xFFFFFFFF          # NaN 永不相等，占位后过滤
                qbits.append(bits)
                qrec.append(st + 16 * np.arange(L, dtype=np.int64))
            keys = {}
            if qbits:
                ab = np.concatenate(qbits).astype(np.uint64)
                ar = np.concatenate(qrec)
                keep = ab != 0xFFFFFFFF
                ab, ar = ab[keep], ar[keep]
                o = np.argsort(ab, kind="stable")
                sb, sr = ab[o], ar[o]
                ub, ustart, ucnt = np.unique(sb, return_index=True, return_counts=True)
                keys = {int(b): [int(s), int(c)]
                        for b, s, c in zip(ub.tolist(), ustart.tolist(), ucnt.tolist())}
                for i in range(v.size):
                    if v[i] != v[i]:                    # NaN
                        okall = False
                        break
                    e = keys.get(int(vbits[i]))
                    if e is None or e[1] == 0:
                        okall = False
                        break
                    recs[i] = int(sr[e[0]])
                    e[0] += 1
                    e[1] -= 1
            else:
                okall = False
            if okall:
                items[name] = BiasTable(recs[0], len(recs), recs=recs)
                continue

        if len(shp) >= 2:
            r = align_try(p)
            if r is not None:
                items[name] = r
                notes.append("%s runs(%s) %d 段覆盖 %d" % (name, r.order, len(r.segs), r.coverage()))
                continue

        unmapped.append(name)

    # 未映射的 1D → 先试 γ 型槽位规则（免编译），再退位探针
    for name in list(unmapped):
        p = P[name]
        if p.ndim != 1:
            continue
        pv = find_phasevec(ci, p)
        if pv is not None:
            items[name] = pv
            unmapped.remove(name)
            notes.append("%s phasevec(base=%d rho=%d block=%d step=%d per=%d)"
                         % (name, pv.base, pv.rho, pv.block, pv.step, pv.period))
            continue
        fb = np.float16(p).reshape(-1).view(np.uint16)
        pos = find_slotvec_rule(index, fb, len(ci), rng)
        if pos and slotvec_ok(ci, fb, pos):
            items[name] = SlotVec(pos)
            unmapped.remove(name)
            notes.append("%s slotvec via rule(base=%d)" % (name, pos[0]))
            continue
        pos = find_slotvec_runs(index, fb, arr.size)      # 词索引空间，返回字节偏移
        if slotvec_ok(ci, fb, pos):
            items[name] = SlotVec(pos)
            unmapped.remove(name)
            notes.append("%s slotvec via runs-rule(rec0=%d)" % (name, pos[0]))
            continue
        pos = bit_map(mod, inames, xs, ci, name)
        items[name] = SlotVec(pos)
        unmapped.remove(name)
        notes.append("%s slotvec via bit-probe" % name)

    sm = SegMap(seg_name, h, w, items)
    dst = os.path.join(LAY, "%s_segmap_%dx%d.json" % (seg_name, h, w))
    sm.to_json(dst)

    # 回填校验
    buf = bytearray(ci)
    for name, e in sm.items.items():
        view = buf if e.kind in ("bias", "phasevec") else np.frombuffer(buf, "<f2")
        e.pack(view, P[name])
    same = bytes(buf) == ci and not unmapped
    diff = int((np.frombuffer(bytes(buf), np.uint8)
                != np.frombuffer(ci, np.uint8)).sum())
    if verbose:
        print("[%s] 参数 %d，已映射 %d，未映射 %s"
              % (seg_name, len(P), len(items), unmapped))
        for t in notes:
            print("   " + t)
        print("   回填：%s（差异 %d B）→ %s"
              % ("逐字节一致" if same else "不一致", diff, dst))
    return dict(seg=seg_name, ok=same, diff=diff, mapped=len(items),
                total=len(P), unmapped=unmapped, dst=dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    a = ap.parse_args()
    names = None
    if a.all:
        with safe_open(CKPT, framework="pt") as f:
            names = [s[0] for s in SC.scan(f)]
    else:
        names = [a.seg or "in1_res"]
    res = []
    for nm in names:
        try:
            res.append(learn(nm, a.h, a.w, a=a))
        except Exception as e:                              # noqa: BLE001
            print("[%s] 失败：%s: %s" % (nm, type(e).__name__, e))
            res.append(dict(seg=nm, ok=False, diff=-1, mapped=0, total=0,
                            unmapped=[], dst=""))
    okn = sum(1 for r in res if r["ok"])
    print("\n汇总：%d/%d 段逐字节回填一致" % (okn, len(res)))
    for r in res:
        if not r["ok"]:
            print("  未通过：%s 差异 %s 未映射 %s"
                  % (r["seg"], r["diff"], r["unmapped"]))
    rp = os.path.join(LAY, "learn_report_%dx%d.json" % (a.h, a.w))
    merged = {}
    if os.path.exists(rp):                      # 单段运行不许把别的段记录冲掉
        try:
            for r in json.load(open(rp, encoding="utf8")):
                merged[r.get("seg")] = r
        except Exception:                       # noqa: BLE001
            pass
    for r in res:
        merged[r.get("seg")] = r
    json.dump(list(merged.values()), open(rp, "w", encoding="utf8"),
              ensure_ascii=False, indent=1)


if os.environ.get("NPUX_TIME") == "1":   # 须在所有函数定义之后安装
    _install_timing()


if __name__ == "__main__":
    main()
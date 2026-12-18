"""in1_res 段 320→320 3x3 卷积：ConstIO 布局探针（分组法）。

背景（已验证的事实）：
  * ConstIO 布局与权重**值无关**：base 与 base*1.1 两次编译的唯一差异落在
    856064..2702334，区外逐字节相同；
  * 单通道（out=0）用「九平面探针」得到的映射，把新权重写回 base blob 的 ConstIO，
    与重新编译的输出**逐字节相同**；
  * 但各通道内部布局不同（通道步长在 5424/5936/5952/6464/5888/8960 之间变），
    所以必须按步长分组，每组取一个代表通道各自探一次。

三种子命令（每次只编 1~2 次，便于分段跑）：
  anchors  : 探 320 个通道的 (0,0,0) 落点 → 求通道步长 → 分组，写 json
  group G  : 探第 G 组的代表通道的 9 个平面 → 写该类通道的内部相对布局
  verify   : 用新权重按映射重打 ConstIO，与重新编译的结果逐字节比对

产物：artifacts/layout/in1_res.json（机器可读的布局描述）
"""

from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np
import torch
from safetensors import safe_open

from npux.diffusion import seg_compile as SC
from npux.diffusion.segments import compile_segment
from npux.diffusion.elf import Elf

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "artifacts", "layout", "in1_res.json")
LO, HI = 856064, 2702334          # conv1 权重区（实测）
SHAPE = (320, 320, 3, 3)
# 九个平面各用一段互不重叠、f16 精确的稀有区间 (base, step)
RANGES = [(1024, 1), (2048, 2), (4096, 4), (8192, 8), (16384, 16),
          (32768, 32), (-1024, -1), (-2048, -2), (-4096, -4)]


def load():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x = [torch.randn(1, 320, 8, 8), torch.randn(1, 1280)]
    return mod, inames, x


def comp(mod, inames, x, w) -> bytes:
    mod.c1.weight.data = w
    blob = compile_segment(mod, inames, x, "float16")[0]
    return Elf(blob).data(".data.ConstIO")


def find(ci: bytes, v: float, lo=LO, hi=HI) -> list[int]:
    f16 = np.frombuffer(ci, dtype=np.float16)
    return [int(h) * 2 for h in np.flatnonzero(f16 == np.float16(v))
            if lo <= int(h) * 2 < hi]


def save(data):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def loadjson():
    with open(OUT, encoding="utf8") as f:
        return json.load(f)


def cmd_anchors():
    mod, inames, x = load()
    base = mod.c1.weight.detach().clone()
    w = base.clone()
    for o in range(320):
        w[o, 0, 0, 0] = 2048.0 + 2.0 * o
    ci = comp(mod, inames, x, w)
    anchors, miss = [], 0
    for o in range(320):
        c = find(ci, 2048.0 + 2.0 * o)
        if not c:
            miss += 1
        anchors.append(c[0] if c else None)
    ok = [a for a in anchors if a is not None]
    strides = [anchors[i + 1] - anchors[i] for i in range(319)
               if anchors[i] is not None and anchors[i + 1] is not None]
    groups = {}
    for i, s in enumerate(strides):
        groups.setdefault(str(s), []).append(i)
    order = sorted(groups, key=lambda k: -len(groups[k]))
    data = {"seg": "in1_res", "region": [LO, HI], "shape": SHAPE,
            "anchors": anchors, "groups": {k: groups[k] for k in order},
            "rel": {}}
    save(data)
    print("anchor 命中 %d/320  缺失 %d" % (len(ok), miss))
    print("通道步长种类 %d：" % len(groups))
    for k in order:
        print("  步长 %-6s 通道数 %-4d 代表 %d" % (k, len(groups[k]), groups[k][0]))
    print("写入", OUT)


def cmd_group(gid):
    data = loadjson()
    keys = list(data["groups"])
    if gid >= len(keys):
        raise SystemExit("组号越界，共 %d 组" % len(keys))
    stride = keys[gid]
    rep = data["groups"][stride][0]
    anchor = data["anchors"][rep]
    mod, inames, x = load()
    base = mod.c1.weight.detach().clone()
    w = base.clone()
    vals = {}
    for p, (b, st) in enumerate(RANGES):
        kh, kw = divmod(p, 3)
        for k in range(320):
            v = b + st * k
            vals[(p, k)] = v
            w[rep, k, kh, kw] = float(v)
    ci = comp(mod, inames, x, w)
    rel, miss = {}, 0
    for (p, k), v in vals.items():
        c = find(ci, v, anchor - 64, anchor + 9000)
        if len(c) != 1:
            miss += 1
        rel["%d,%d" % (p, k)] = (c[0] - anchor) if c else None
    data["rel"][str(rep)] = {"stride": stride, "rel": rel}
    save(data)
    print("代表通道 %d（步长 %s）相对布局命中 %d/2880 缺失 %d"
          % (rep, stride, sum(v is not None for v in rel.values()), miss))
    print("已记录组 %d/%d" % (len(data["rel"]), len(keys)))


def cmd_planes():
    """一次编译定位全部通道的 9 个平面起点。

    做法：把每个平面的 (in=0) 元素统一写成同一个稀有值（9 个平面各一个值），
    编完后每个值应出现 320 次；由于通道在段内是单调递增排列，**按位置升序
    第 o 个即通道 o 的该平面起点**。这比逐组探针省一个数量级的编译。
    """
    data = loadjson()
    anchors = data["anchors"]
    mod, inames, x = load()
    base = mod.c1.weight.detach().clone()
    w = base.clone()
    for p in range(9):
        kh, kw = divmod(p, 3)
        for o in range(320):
            w[o, 0, kh, kw] = 3050.0 + 2.0 * p
    ci = comp(mod, inames, x, w)
    starts, bad = {}, []
    for p in range(9):
        pos = sorted(find(ci, 3050.0 + 2.0 * p))
        if len(pos) != 320:
            bad.append((p, len(pos)))
        starts[p] = pos
    data["plane_start"] = {str(p): starts[p] for p in range(9)}
    save(data)
    print("平面起点：%d 个值各命中 320 次？" % 9,
          "全部正确" if not bad else ("异常 " + str(bad)))
    # 单调性/窗口自检
    okw = 0
    for o in range(320):
        a = anchors[o]
        nxt = anchors[o + 1] if o < 319 else a + 7000
        if all(a <= starts[p][o] < nxt + 200 for p in range(9)):
            okw += 1
    print("落点落在各自通道窗口内的通道数 %d/320" % okw)


def cmd_verify2():
    """用 plane_start + 通道 0 的平面内偏移重打，并与重编比对。"""
    data = loadjson()
    anchors = data["anchors"]
    starts = {int(k): v for k, v in data["plane_start"].items()}
    rep0 = data["rel"]["0"]["rel"]
    inplane = {}
    for p in range(9):
        base_rel = rep0["%d,0" % p]
        for k in range(320):
            inplane[(p, k)] = rep0["%d,%d" % (p, k)] - base_rel
    mod, inames, x = load()
    base = mod.c1.weight.detach().clone()
    c_base = comp(mod, inames, x, base)
    wn = base.clone() * 1.07 + 0.002
    c_new = comp(mod, inames, x, wn)
    out = bytearray(c_base)
    f16n = wn.numpy().astype(np.float16)
    for o in range(320):
        for p in range(9):
            kh, kw = divmod(p, 3)
            s = starts[p][o]
            for k in range(320):
                off = s + inplane[(p, k)]
                out[off:off + 2] = f16n[o, k, kh, kw].tobytes()
    same = bytes(out) == c_new
    print("重打 vs 重编 逐字节相同:", same)
    if not same:
        diff = [i for i in range(len(c_new)) if out[i] != c_new[i]]
        print("差异字节", len(diff), "首处", diff[:6])


def cmd_exact():
    """决定性探针：给单个通道的 2880 个权重各分配一个全局唯一的 f16 值，
    一次编译即可无歧义地得到该通道的精确映射（含所有平面内偏移）。"""
    data = loadjson()
    anchors = data["anchors"]
    sidx = 0
    vals, key = [], {}
    for base, step in ((1024.0, 1.0), (2048.0, 2.0), (4096.0, 4.0)):
        for i in range(1024):
            vals.append(base + i * step)
    for p in range(9):
        for k in range(320):
            key[np.float16(vals[sidx]).tobytes()] = (p, k)
            sidx += 1
    assert sidx == 2880 and len(key) == 2880, (sidx, len(key))

    mod, inames, x = load()
    base = mod.c1.weight.detach().clone()
    w = base.clone()
    sidx = 0
    for p in range(9):
        kh, kw = divmod(p, 3)
        for k in range(320):
            w[0, k, kh, kw] = vals[sidx]
            sidx += 1
    ci = comp(mod, inames, x, w)
    a = anchors[0]
    nxt = anchors[1]
    arr = np.frombuffer(ci, dtype=np.uint16, offset=a, count=(nxt - a + 4096) // 2 + 1)
    rel = {}
    for i in range(len(arr)):
        hit = key.get(arr[i:i + 1].tobytes())
        if hit is not None:
            rel["%d,%d" % hit] = i * 2
    print("精确命中 %d/2880" % len(rel))
    miss = [(p, k) for p in range(9) for k in range(320) if "%d,%d" % (p, k) not in rel]
    print("缺失样例", miss[:8])
    data["exact0"] = {"ch": 0, "anchor": a, "stride": nxt - a, "rel": rel}
    save(data)
    for p in range(9):
        row = [rel.get("%d,%d" % (p, k)) for k in range(320)]
        good = [v for v in row if v is not None]
        if not good:
            print("平面%d 全缺" % p)
            continue
        dl = collections.Counter(row[k] - row[k - 1] for k in range(1, 320)
                                 if row[k] is not None and row[k - 1] is not None)
        print("平面%d 起点%6d 终点%6d 跨度%5d 缺%3d 步长 %s"
              % (p, good[0], good[-1], good[-1] - good[0],
                 sum(1 for v in row if v is None), dl.most_common(4)))


def cmd_map80():
    """离线核对：通道 0 的精确映射平移到每个通道后，能与原始 ConstIO 对上多少元素。
    用来判断布局的周期性（是否 80 个输出通道一块）。"""
    data = loadjson()
    an = data["anchors"]
    rel0 = data["exact0"]["rel"]
    mod, inames, x = load()
    base = mod.c1.weight.detach().clone()
    ci = comp(mod, inames, x, base)
    arr = np.frombuffer(ci, dtype="<f2")
    f16b = base.numpy().astype(np.float16)
    pos = np.zeros((9, 320), dtype=np.int64)
    for p in range(9):
        for k in range(320):
            pos[p, k] = rel0["%d,%d" % (p, k)] // 2
    hits = []
    for o in range(320):
        a = an[o] // 2
        cnt = 0
        for p in range(9):
            kh, kw = divmod(p, 3)
            cnt += int((arr[a + pos[p]] == f16b[o, :, kh, kw]).sum())
        hits.append(cnt)
    print("平均命中 %.1f / 2880" % np.mean(hits))
    print("满命中通道:", [o for o in range(320) if hits[o] >= 2880])
    print("每 80 一组: " + " ".join("%d" % (max(hits[b:b + 80]) if hits[b:b + 80] else 0)
                                     for b in range(0, 320, 80)))
    print("命中分布(按 320 分档):", collections.Counter(h // 320 for h in hits).most_common())
    top = sorted(range(320), key=lambda o: -hits[o])[:12]
    print("最像的 12 个通道:", [(o, hits[o]) for o in top])


def _exact_one(ch):
    """在独立进程里对通道 ch 做唯一值探针，返回 {p,k: 相对偏移}。"""
    vals = []
    for base, step in ((1024.0, 1.0), (2048.0, 2.0), (4096.0, 4.0)):
        for i in range(1024):
            vals.append(base + i * step)
    key = {}
    sidx = 0
    for p in range(9):
        for k in range(320):
            key[np.float16(vals[sidx]).tobytes()] = (p, k)
            sidx += 1
    data = loadjson()
    an = data["anchors"]
    mod, inames, x = load()
    base = mod.c1.weight.detach().clone()
    w = base.clone()
    sidx = 0
    for p in range(9):
        kh, kw = divmod(p, 3)
        for k in range(320):
            w[ch, k, kh, kw] = vals[sidx]
            sidx += 1
    ci = comp(mod, inames, x, w)
    a = an[ch]
    nxt = an[ch + 1] if ch < 319 else an[ch] + 7000
    lo = max(LO, a - 4096)          # 平面尾部会“回跳”到通道锚点之前
    arr = np.frombuffer(ci, dtype=np.uint16, offset=lo,
                        count=((nxt - lo) + 8192) // 2)
    rel = {}
    for i in range(len(arr)):
        hit = key.get(arr[i:i + 1].tobytes())
        if hit is not None:
            rel.setdefault("%d,%d" % hit, (lo - a) + i * 2)
    return ch, rel


def cmd_exact_multi(chans, workers):
    import multiprocessing as mp
    data = loadjson()
    maps = data.get("exact_maps", {})
    todo = [c for c in chans if len(maps.get(str(c), {})) < 2880]
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(workers, len(todo)), maxtasksperchild=1) as pool:
            for ch, rel in pool.imap_unordered(_exact_one, todo):
                maps[str(ch)] = rel
                print("通道 %3d 完成 %d/2880" % (ch, len(rel)), flush=True)
                data["exact_maps"] = maps
                save(data)
    print("已有通道映射:", sorted(int(k) for k in maps))


def cmd_check():
    """零成本自检：在原始 ConstIO 里为每个 (通道, 平面) 搜索最佳对齐位置，
    与 plane_start 比较，判断「平面起点 + 平面内模板」是否成立。"""
    data = loadjson()
    starts = {int(k): v for k, v in data["plane_start"].items()}
    mod, inames, x = load()
    base = mod.c1.weight.detach().clone()
    ci = comp(mod, inames, x, base)
    f16b = base.numpy().astype(np.float16)
    arr = np.frombuffer(ci, dtype="<f2")
    offs = np.array([2 * k + (16 if k >= 256 else 0) for k in range(320)])
    sample = np.array([0, 32, 64, 128, 192, 255, 256, 319])

    def full(pos, p, o):
        kh, kw = divmod(p, 3)
        idx = pos // 2 + offs // 2
        return int((arr[idx] == f16b[o, :, kh, kw]).sum())

    res = {}
    span = 2048
    shift = np.arange(-span, span + 1, 2)
    for o in range(320):
        for p in range(9):
            kh, kw = divmod(p, 3)
            s = starts[p][o]
            pos = s + shift
            idx = pos[:, None] // 2 + offs[sample][None, :] // 2
            hs = (arr[idx] == f16b[o, sample, kh, kw][None, :]).sum(axis=1)
            top = np.argsort(-hs)[:3]
            cands = [(int(shift[t]), int(hs[t]), full(int(pos[t]), p, o)) for t in top]
            cands.sort(key=lambda z: -z[2])
            res[(o, p)] = cands[0]
    sc = [v[2] for v in res.values()]
    print("最佳对齐的平均命中元素 %.1f / 320" % np.mean(sc))
    print("完全命中 320 的组合 %d/2880" % sum(1 for v in sc if v == 320))
    print("偏差(最佳位置 - plane_start) 分布:",
          collections.Counter(v[0] for v in res.values()).most_common(8))
    for o in (0, 1, 3, 7, 159):
        print("通道 %3d:" % o, [res[(o, p)] for p in range(9)])


def cmd_verify4():
    """按 80 周期展开映射，重打 ConstIO 与重新编译逐字节比对。"""
    data = loadjson()
    an = data["anchors"]
    maps = {int(k): v for k, v in data["exact_maps"].items()}
    mod, inames, x = load()
    base = mod.c1.weight.detach().clone()
    c_base = comp(mod, inames, x, base)
    wn = base.clone() * 1.07 + 0.002
    c_new = comp(mod, inames, x, wn)
    out = bytearray(c_base)
    f16n = wn.numpy().astype(np.float16)
    for o in range(320):
        m = maps[o % 80]
        a = an[o]
        for p in range(9):
            kh, kw = divmod(p, 3)
            for k in range(320):
                off = a + m["%d,%d" % (p, k)]
                out[off:off + 2] = f16n[o, k, kh, kw].tobytes()
    bad = [i for i in range(len(c_new)) if out[i] != c_new[i]]
    print("重打 vs 重编 逐字节相同:", len(bad) == 0)
    print("差异字节 %d" % len(bad))
    if bad:
        print("首处", bad[:8])


def cmd_verify3():
    """用通道 0 的精确映射（exact0）平移到全部 320 通道，重打后逐字节比对。"""
    data = loadjson()
    anchors = data["anchors"]
    rel0 = data["exact0"]["rel"]
    mod, inames, x = load()
    base = mod.c1.weight.detach().clone()
    c_base = comp(mod, inames, x, base)
    wn = base.clone() * 1.07 + 0.002
    c_new = comp(mod, inames, x, wn)
    out = bytearray(c_base)
    f16n = wn.numpy().astype(np.float16)
    per_ch = []
    for o in range(320):
        a = anchors[o]
        hit = 0
        for p in range(9):
            kh, kw = divmod(p, 3)
            for k in range(320):
                off = a + rel0["%d,%d" % (p, k)]
                out[off:off + 2] = f16n[o, k, kh, kw].tobytes()
                hit += 1
        per_ch.append(hit)
    bad = [i for i in range(len(c_new)) if out[i] != c_new[i]]
    print("重打 vs 重编 逐字节相同:", len(bad) == 0)
    print("差异字节 %d" % len(bad))
    if bad:
        print("首处", bad[:6], "末处", bad[-4:])
        # 差异落在哪些通道窗口
        seg = collections.Counter()
        for i in bad:
            for o in range(319, -1, -1):
                if i >= anchors[o]:
                    seg[o] += 1
                    break
        print("差异最多的通道:", seg.most_common(6))


def cmd_verify_old2():
    data = loadjson()
    anchors = data["anchors"]
    rels = {int(k): v["rel"] for k, v in data["rel"].items()}
    stride2rep = {v["stride"]: int(k) for k, v in data["rel"].items()}
    mod, inames, x = load()
    base = mod.c1.weight.detach().clone()
    c_base = comp(mod, inames, x, base)
    wn = base.clone() * 1.07 + 0.002
    c_new = comp(mod, inames, x, wn)
    out = bytearray(c_base)
    f16n = wn.numpy().astype(np.float16)
    covered, missing = 0, 0
    for o in range(320):
        rep = None
        for s, r in stride2rep.items():
            if o == r or (o in data["groups"][s]):
                rep = r
                break
        if rep is None or anchors[o] is None:
            missing += 1
            continue
        rel = rels[rep]
        a = anchors[o]
        for p in range(9):
            kh, kw = divmod(p, 3)
            for k in range(320):
                r = rel.get("%d,%d" % (p, k))
                if r is None:
                    continue
                off = a + r
                out[off:off + 2] = f16n[o, k, kh, kw].tobytes()
        covered += 1
    same = bytes(out) == c_new
    print("覆盖通道 %d，缺布局通道 %d" % (covered, missing))
    print("重打 vs 重编 逐字节相同:", same)
    if not same:
        diff = [i for i in range(len(c_new)) if out[i] != c_new[i]]
        print("差异字节", len(diff), "首处", diff[:6])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["anchors", "group", "planes", "check", "exact", "exact_multi", "map80", "verify"])
    ap.add_argument("--gid", type=int, default=0)
    ap.add_argument("--chans", type=str, default="")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    if a.mode == "anchors":
        cmd_anchors()
    elif a.mode == "planes":
        cmd_planes()
    elif a.mode == "exact":
        cmd_exact()
    elif a.mode == "exact_multi":
        chans = [int(v) for v in a.chans.split(",") if v != ""]
        cmd_exact_multi(chans or list(range(80)), a.workers)
    elif a.mode == "map80":
        cmd_map80()
    elif a.mode == "check":
        cmd_check()
    elif a.mode == "group":
        cmd_group(a.gid)
    else:
        cmd_verify4()


if __name__ == "__main__":
    main()











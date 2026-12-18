"""通用 ConstIO 布局探针：对段内任意张量做「锚点 + 80 残基」探测，并做重打验证。

用法（每次只编 1 段 8x8，约 1.5 s，5 进程并行约 2 min/张量）：
    python bench\probe_tensor.py anchors --seg in1_res --tensor c2.weight
    python bench\probe_tensor.py res     --seg in1_res --tensor c2.weight --workers 5
    python bench\probe_tensor.py verify  --seg in1_res --tensor c2.weight

产物：artifacts/layout/<seg>_<tensor 去掉 .weight>.json
      结构 {seg, tensor, shape, anchors[O], rel{0..79: {"p,k": 相对偏移}}, period}
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from npux.diffusion import constio as C          # noqa: E402
from npux.diffusion import seg_compile as SC     # noqa: E402
from npux.diffusion.segments import compile_segment  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def jpath(seg, tensor):
    return os.path.join(ROOT, "artifacts", "layout",
                        "%s_%s.json" % (seg, tensor.replace(".", "_")))


def load(seg, h=8, w=8):
    with safe_open(CKPT, framework="pt") as f:
        s = next(s for s in SC.scan(f) if s[0] == seg)
        mod, inames = SC.build(f, s, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x = [torch.randn(1, 320, h, w), torch.randn(1, 1280)]
    return mod, inames, x


def get(mod, name):
    p = mod
    for part in name.split("."):
        p = getattr(p, part)
    return p


def _one(job):
    seg, name, ch, n, vals, anchors, h, w = job
    shape = None
    mod, inames, x = load(seg, h, w)
    w = get(mod, name)
    base = w.detach().clone()
    out = base.clone()
    if len(base.shape) == 4:
        _, cin, kh, kw = base.shape
        for p in range(kh * kw):
            a, b = divmod(p, kw)
            for k in range(cin):
                out[ch, k, a, b] = vals[p * cin + k]
    else:
        _, cin = base.shape
        for k in range(cin):
            out[ch, k] = vals[k]
    w.data = out
    ci = C.get_section(compile_segment(mod, inames, x, "float16")[0], ".data.ConstIO")
    a = anchors[ch]
    # 真尺寸下锚点不再单调（编译器重排），不能再用「下一个锚点」当上界；
    # 改成在整个权重区里搜。探针值是唯一 f16，落在区内的命中必然属于本通道。
    ok = [v for v in anchors if v is not None]
    lo = max(0, min(ok) - 4096)
    hi = min(len(ci), max(ok) + 16384)
    arr = np.frombuffer(ci, dtype=np.uint16, offset=lo, count=((hi - lo) // 2))
    key = {}
    idx = 0
    if len(base.shape) == 4:
        _, cin, kh, kw = base.shape
        for p in range(kh * kw):
            for k in range(cin):
                key[np.float16(vals[idx]).tobytes()] = "%d,%d" % (p, k)
                idx += 1
    else:
        for k in range(cin):
            key[np.float16(vals[k]).tobytes()] = "0,%d" % k
    rel = {}
    for i in range(len(arr)):
        hit = key.get(arr[i:i + 1].tobytes())
        if hit is not None:
            rel.setdefault(hit, []).append((lo - a) + i * 2)
    return ch, rel


def make_vals(n):
    v = []
    for base, step in ((1024.0, 1.0), (2048.0, 2.0), (4096.0, 4.0)):
        for i in range(1024):
            v.append(base + i * step)
    if n > len(v):
        raise SystemExit("元素数 %d 超过可用唯一 f16 值 %d" % (n, len(v)))
    return v[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["anchors", "res", "repair", "fix", "vec", "verify"])
    ap.add_argument("--seg", required=True)
    ap.add_argument("--tensor", required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--h", type=int, default=8)
    ap.add_argument("--w", type=int, default=8)
    a = ap.parse_args()

    path = jpath(a.seg, a.tensor)
    if (a.h, a.w) != (8, 8):          # 非默认尺寸单独存，避免覆盖 8x8 的资产
        path = path[:-5] + "_%dx%d.json" % (a.h, a.w)
    mod, inames, x = load(a.seg, a.h, a.w)
    w = get(mod, a.tensor)
    base = w.detach().clone()

    if a.mode == "anchors":
        out = base.clone()
        if len(base.shape) == 4:
            for o in range(base.shape[0]):
                out[o, 0, 0, 0] = 2048.0 + 4.0 * o       # in=0
                out[o, 1, 0, 0] = 2048.0 + 4.0 * o + 2.0  # in=1（与前者相邻 2 B）
        else:
            for o in range(base.shape[0]):
                out[o, 0] = 2048.0 + 4.0 * o
                out[o, 1] = 2048.0 + 4.0 * o + 2.0
        w.data = out
        ci = C.get_section(compile_segment(mod, inames, x, "float16")[0], ".data.ConstIO")
        f16 = np.frombuffer(ci, dtype=np.float16)
        an, nhit = [], []
        for o in range(base.shape[0]):
            v1 = np.float16(2048.0 + 4.0 * o)
            v2 = np.float16(2048.0 + 4.0 * o + 2.0)
            pos = np.flatnonzero(f16 == v1)
            # 只接受「下一个 f16 正好是 v2」的位置：k=0 与 k=1 在平面内相邻
            good = [int(p) for p in pos if p + 1 < len(f16) and f16[p + 1] == v2]
            nhit.append(len(good))
            an.append(good[0] * 2 if good else None)
        k = sum(1 for v in an if v is not None)
        print("锚点命中 %d/%d  首 %s 末 %s" % (k, len(an), an[0], an[-1]))
        from collections import Counter
        print("每通道锚点个数分布:", sorted(Counter(nhit).items())[:8])
        json.dump({"seg": a.seg, "tensor": a.tensor, "shape": list(base.shape),
                   "anchors": an, "rel": {}},
                  open(path, "w", encoding="utf8"), ensure_ascii=False)
        print("写入", path)
        return

    d = {} if a.mode == "vec" else json.load(open(path, encoding="utf8"))
    if a.mode == "res":
        import multiprocessing as mp
        n = int(np.prod(base.shape[1:]))
        vals = make_vals(n)
        an = d["anchors"]
        todo = [r for r in range(80) if len(d["rel"].get(str(r), {})) < base.shape[0] * n]
        jobs = [(a.seg, a.tensor, r, n, vals, an, a.h, a.w) for r in todo]
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(a.workers, len(jobs) or 1), maxtasksperchild=1) as pool:
            for ch, rel in pool.imap_unordered(_one, jobs):
                d["rel"][str(ch)] = rel
                print("残基 %2d %d/%d" % (ch, len(rel), base.shape[0] * n), flush=True)
                json.dump(d, open(path, "w", encoding="utf8"), ensure_ascii=False)
        print("完成，残基数", len(d["rel"]))
        return

    # repair：拿真实权重逐项核对，把少数歧义项在邻域里纠正
    if a.mode == "repair":
        ci = C.get_section(compile_segment(mod, inames, x, "float16")[0], ".data.ConstIO")
        arr = np.frombuffer(ci, dtype="<f2")
        f16b = base.numpy().astype(np.float16)
        an = d["anchors"]
        fixed = 0
        for o in range(base.shape[0]):
            m = d["rel"][str(o % 80)]
            bad = []
            for key, v in m.items():
                p, k = (int(t) for t in key.split(","))
                kh, kw = divmod(p, 3)
                if arr[(an[o] + v) // 2] != f16b[o, k, kh, kw]:
                    bad.append((key, p, k))
            for key, p, k in bad:
                kh, kw = divmod(p, 3)
                k0, k1 = max(0, k - 4), min(320, k + 5)
                tgt = f16b[o, k0:k1, kh, kw]
                best, bs = None, -1
                for sh in range(-2048, 2049, 2):
                    pos = (an[o] + m[key] + sh) // 2
                    if pos < 0 or pos + (k1 - k0) > len(arr):
                        continue
                    s = int((arr[pos:pos + (k1 - k0)] == tgt).sum())
                    if s > bs:
                        best, bs = m[key] + sh, s
                if bs == k1 - k0 and best is not None:
                    m[key] = best
                    fixed += 1
        json.dump(d, open(path, "w", encoding="utf8"), ensure_ascii=False)
        print("自愈修正 %d 项" % fixed)
        return

    # fix：拿「重打 vs 重编」的差异反查漏写位置，补进映射（基于真实权重，无歧义时直接补）
    if a.mode == "fix":
        lay = C.ConvLayout(d["anchors"], d["rel"])
        blob0 = compile_segment(mod, inames, x, "float16")[0]
        wn = (base * 1.03 + 0.004).clone()
        w.data = wn
        blob1 = compile_segment(mod, inames, x, "float16")[0]
        w.data = base
        ci = bytearray(C.get_section(blob0, ".data.ConstIO"))
        lay.pack_into(ci, wn.numpy())
        patched = C.patch_section(blob0, ".data.ConstIO", bytes(ci))
        diff = [i for i in range(len(blob1)) if patched[i] != blob1[i]]
        print("差异 %d 字节" % len(diff))
        f16n = wn.numpy().astype(np.float16)
        f16b = base.numpy().astype(np.float16)
        # 建索引：值 -> [(o, p, k)]
        idx_new, idx_old = {}, {}
        for o in range(base.shape[0]):
            for p in range(9):
                kh, kw = divmod(p, 3)
                for k in range(320):
                    idx_new.setdefault(f16n[o, k, kh, kw].tobytes(), []).append((o, p, k))
                    idx_old.setdefault(f16b[o, k, kh, kw].tobytes(), []).append((o, p, k))
        added = 0
        for i in range(0, len(diff) - 1, 2):
            d0 = diff[i] if diff[i] % 2 == 0 else diff[i] - 1
            cand = idx_new.get(bytes(blob1[d0:d0 + 2]), [])
            if len(cand) > 1:
                alt = idx_old.get(bytes(blob0[d0:d0 + 2]), [])
                cand = [c for c in alt if c in cand] or cand
            if len(cand) != 1:
                print("  跳过多义位置", d0, "候选", len(cand))
                continue
            o, p, k = cand[0]
            m = d["rel"][str(o % 80)]
            key = "%d,%d" % (p, k)
            cur = m[key] if isinstance(m[key], list) else [m[key]]
            rel_off = d0 - d["anchors"][o]
            if rel_off not in cur:
                m[key] = cur + [rel_off]
                added += 1
        json.dump(d, open(path, "w", encoding="utf8"), ensure_ascii=False)
        print("补写位置 %d 个" % added)
        return

    # vec：一维参数（GN gamma/beta、bias），一次编译给每个元素一个唯一值，直接读全部落点
    if a.mode == "vec":
        assert base.dim() == 1, "vec 只支持一维参数"
        n = base.shape[0]
        vals = [1024.0 + float(i) for i in range(n)]      # f16 在 [1024,2048) 步长 1，互不相同
        out = torch.tensor(vals, dtype=base.dtype)
        w.data = out
        ci = C.get_section(compile_segment(mod, inames, x, "float16")[0], ".data.ConstIO")
        w.data = base
        arr = np.frombuffer(ci, dtype="<f2")
        f16 = np.frombuffer(ci, dtype="<f2")
        pos = {}
        for i, v in enumerate(vals):
            hit = np.flatnonzero(f16 == np.float16(v))
            pos[i] = [int(h) * 2 for h in hit]
        json.dump({"seg": a.seg, "tensor": a.tensor, "shape": list(base.shape),
                   "vec": [pos[i] for i in range(n)]},
                  open(path, "w", encoding="utf8"), ensure_ascii=False)
        miss = sum(1 for i in range(n) if not pos[i])
        print("一维参数 %d 个元素，未命中 %d，重复落点 %d" %
              (n, miss, sum(1 for i in range(n) if len(pos[i]) > 1)))
        # 剪枝 + 验证
        f16b = base.numpy().astype(np.float16)
        vec = [p for p in (pos[i] for i in range(n))]
        keep = [[o for o in vec[i] if arr[o // 2] == f16b[i]] or vec[i] for i in range(n)]
        wn = (base * 1.03 + 0.004).clone()
        w.data = wn
        b1 = compile_segment(mod, inames, x, "float16")[0]
        w.data = base
        b0 = compile_segment(mod, inames, x, "float16")[0]
        cib = bytearray(C.get_section(b0, ".data.ConstIO"))
        f16n = wn.numpy().astype(np.float16)
        for i in range(n):
            for o in keep[i]:
                cib[o:o + 2] = f16n[i].tobytes()
        p = C.patch_section(b0, ".data.ConstIO", bytes(cib))
        diff = sum(1 for i in range(len(b1)) if p[i] != b1[i])
        print("重打 vs 重编 差异 %d 字节 / %d" % (diff, len(b1)))
        json.dump({"seg": a.seg, "tensor": a.tensor, "shape": list(base.shape), "vec": keep},
                  open(path, "w", encoding="utf8"), ensure_ascii=False)
        return

    # verify
    lay = C.ConvLayout(d["anchors"], d["rel"]) if len(base.shape) == 4 else None
    if lay is None:
        raise SystemExit("verify 目前只支持 4 维卷积")
    blob0 = compile_segment(mod, inames, x, "float16")[0]
    wn = (base * 1.03 + 0.004).clone()
    w.data = wn
    blob1 = compile_segment(mod, inames, x, "float16")[0]
    w.data = base
    ci = bytearray(C.get_section(blob0, ".data.ConstIO"))
    lay.pack_into(ci, wn.numpy())
    patched = C.patch_section(blob0, ".data.ConstIO", bytes(ci))
    diff = sum(1 for i in range(len(blob1)) if patched[i] != blob1[i])
    print("重打 vs 重编 差异字节 %d / %d" % (diff, len(blob1)))


if __name__ == "__main__":
    main()



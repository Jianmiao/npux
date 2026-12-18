"""离线校验：模板 blob + SegMap + 原始权重 → 回填 ConstIO，逐字节对比模板。

不重新编译，不跑 NPU。用法：
  python bench/verify_segmap.py --seg out0 [--h 136 --w 240] [--blob-dir ...]

输出：差异字节数；若有差异，列出每个差异字节落在哪个参数的哪个条目上。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC          # noqa: E402
from npux.diffusion.constio import get_section        # noqa: E402
from npux.diffusion.layout import SegMap              # noqa: E402
from npux.diffusion import swap                       # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def _covers(e, off):
    k = e.kind
    if k == "bias":
        recs = e.recs or [e.start + i * 16 for i in range(e.n)]
        for r in recs:
            if r + 12 <= off < r + 16:
                return True
        return False
    if k == "phasevec":
        if off < e.base or (off - e.base) % e.stride:
            return False
        slot = (off - e.base) // e.stride
        return slot in set(int(x) for x in e.slots())
    if k == "slotvec":
        return (off // 2) in set(p // 2 for p in e.positions)
    if k == "phase":
        if off % 2:
            return False
        el = off // 2 - int(e.base)
        return el in set(int(x) for x in e.slots().reshape(-1))
    if k == "grouped":
        if off % 2:
            return False
        per = e.planes * e.cin
        el = off // 2
        for ps in e.positions():
            for p in ps:
                if p <= el < p + per:
                    return True
        return False
    if k == "linear":
        if off % 2:
            return False
        el = off // 2
        w = e.out * e.cin
        for c in [0] + list(e.copies):
            if e.base + c <= el < e.base + c + w:
                return True
        return False
    if k == "rowrot":
        if off % 2:
            return False
        el = off // 2
        if not (e.base <= el < e.base + e.out * e.cin):
            return False
        return True
    if k == "runs":
        for (_, c, L) in e.segs:
            if c <= off // 2 < c + L:
                return True
        return False
    return False


def check(seg, h, w, blob_dir=None, verbose=True):
    lay = os.path.join(ROOT, "artifacts", "layout")
    dst = os.path.join(lay, "%s_segmap_%dx%d.json" % (seg, h, w))
    blob_dir = blob_dir or os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl" % (h, w))
    tp = os.path.join(blob_dir, "%s.blob" % seg)
    sm = SegMap.from_json(dst)
    with safe_open(CKPT, framework="pt") as f:
        sg = next(s for s in SC.scan(f) if s[0] == seg)
        mod, _ = SC.build(f, sg, None, torch.float32)
    mod.eval()
    P = {k: v.detach().numpy() for k, v in mod.named_parameters()}
    blob = open(tp, "rb").read()
    ci0 = get_section(blob, ".data.ConstIO")
    del blob
    ci1 = swap.repack_constio(ci0, sm, P)
    a = np.frombuffer(bytes(ci0), np.uint8)
    b = np.frombuffer(bytes(ci1), np.uint8)
    if a.size != b.size:
        print("size mismatch", a.size, b.size)
        return None
    dif = np.nonzero(a != b)[0]
    nd = int(dif.size)
    print("[%s] ConstIO %d B, 差异 %d B, 参数 %d" % (seg, a.size, nd, len(sm.items)))
    if nd:
        # 按参数定位
        for off in dif[:80]:
            hits = []
            for nm, e in sm.items.items():
                try:
                    if _covers(e, int(off)):
                        hits.append((nm, e.kind))
                except Exception:
                    pass
            lo = max(0, int(off) - 4)
            hi = min(a.size, int(off) + 8)
            print("  off=%d (el=%d.%d) tmpl=%s packed=%s hits=%s"
                  % (int(off), int(off) // 2, int(off) % 2,
                     a[lo:hi].tobytes().hex(), b[lo:hi].tobytes().hex(), hits))
            if len(hits) == 1:
                nm, kind = hits[0]
                e = sm.items[nm]
                wv = np.asarray(P[nm], dtype=np.float16)
                print("       param=%s shape=%s kind=%s" % (nm, wv.shape, kind))
    return nd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--blob-dir", default=None)
    a = ap.parse_args()
    t0 = time.time()
    nd = check(a.seg, a.h, a.w, a.blob_dir)
    print("用时 %.1fs" % (time.time() - t0))
    sys.exit(0 if nd == 0 else 2)


if __name__ == "__main__":
    main()
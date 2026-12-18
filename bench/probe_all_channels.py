"""逐通道全探：给每个 out 通道单独塞唯一值，读出全部落点。

产物 artifacts/layout/<seg>_<tensor>_chan_<h>x<w>.json：
  {seg, tensor, shape, anchors[O], chans{"o": {"p,k": [off_rel,...]}}}

用法：python bench/probe_all_channels.py --seg in1_res --tensor c1.weight --h 135 --w 240 --workers 5 --batch 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def out_path(seg, tensor, h, w):
    return os.path.join(ROOT, "artifacts", "layout",
                        "%s_%s_chan_%dx%d.json" % (seg, tensor.replace(".", "_"), h, w))


def vals_for(n):
    v = []
    for base, step in ((1024.0, 1.0), (2048.0, 2.0), (4096.0, 4.0)):
        for i in range(1024):
            v.append(base + i * step)
    return v[:n]


def _batch(job):
    seg_name, tensor, h, w, chans, lo, hi, anchors = job
    import torch
    from safetensors import safe_open
    from npux.diffusion import constio as C
    from npux.diffusion import seg_compile as SC
    from npux.diffusion.segments import compile_segment

    with safe_open(CKPT, framework="pt") as f:
        s = next(s for s in SC.scan(f) if s[0] == seg_name)
        mod, inames = SC.build(f, s, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x = [torch.randn(1, 320, h, w), torch.randn(1, 1280)]

    node = mod
    for part in tensor.split("."):
        node = getattr(node, part)
    base = node.detach().clone()
    vals = vals_for(2880)
    key = {}
    idx = 0
    for p in range(9):
        for k in range(320):
            key[np.float16(vals[idx]).tobytes()] = "%d,%d" % (p, k)
            idx += 1

    res = {}
    for ch in chans:
        outw = base.clone()
        idx = 0
        for p in range(9):
            kh, kw = divmod(p, 3)
            for k in range(320):
                outw[ch, k, kh, kw] = vals[idx]
                idx += 1
        node.data = outw
        ci = C.get_section(compile_segment(mod, inames, x, "float16")[0], ".data.ConstIO")
        node.data = base
        end = min(len(ci), hi)
        arr = np.frombuffer(ci, dtype=np.uint16, offset=lo, count=(end - lo) // 2)
        rel = {}
        for i in range(len(arr)):
            hit = key.get(arr[i:i + 1].tobytes())
            if hit is not None:
                rel.setdefault(hit, []).append((lo - anchors[ch]) + i * 2)
        res[ch] = rel
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--tensor", default="c1.weight")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    src = os.path.join(ROOT, "artifacts", "layout",
                       "%s_%s_%dx%d.json" % (a.seg, a.tensor.replace(".", "_"), a.h, a.w))
    d = json.load(open(src, encoding="utf8"))
    anchors = d["anchors"]
    ok = [v for v in anchors if v is not None]
    lo = max(0, min(ok) - 4096)
    hi = max(ok) + 16384

    path = out_path(a.seg, a.tensor, a.h, a.w)
    got = json.load(open(path, encoding="utf8")) if os.path.exists(path) else {}
    done = {int(k) for k in got.get("chans", {})}
    todo = [o for o in range(len(anchors)) if o not in done]
    print("待探通道 %d（已完成 %d）" % (len(todo), len(done)), flush=True)

    import multiprocessing as mp
    jobs = [(a.seg, a.tensor, a.h, a.w, todo[i:i + a.batch], lo, hi, anchors)
            for i in range(0, len(todo), a.batch)]
    chans = dict(got.get("chans", {}))
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(a.workers, len(jobs) or 1), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_batch, jobs):
            for ch, rel in r.items():
                chans[str(ch)] = rel
            print("  完成一批，累计 %d/%d" % (len(chans), len(anchors)), flush=True)
            json.dump({"seg": a.seg, "tensor": a.tensor, "shape": d["shape"],
                       "anchors": anchors, "chans": chans},
                      open(path, "w", encoding="utf8"), ensure_ascii=False)
    print("全部完成 ->", path)


if __name__ == "__main__":
    main()
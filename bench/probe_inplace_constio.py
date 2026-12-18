"""验证图形常驻后能否原地更新 ConstIO 权重区（不 zeGraphDestroy/Create）。

测试顺序：
  A. 原模板 graph 跑一次 -> y0
  B. 同 graph 直接改写 _blob_buf 内 ConstIO 区（不重新 initialize）再跑 -> y_post_init
  C. 同 graph 改写后重新 initialize() 再跑 -> y_reinit
  D. 新建 graph(init=False)，先改写 _blob_buf 再 initialize() 跑 -> y_pre_init
  E. 新建 graph(原始 blob) 后 load 修改后的完整 blob -> y_fresh
  F. 临时读回测试：如果 B/C 输出变化且接近 E，说明可复用 graph 句柄。
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux import zero                                      # noqa: E402
from npux.diffusion import seg_compile as SC               # noqa: E402
from npux.diffusion.constio import sections                # noqa: E402
from npux.diffusion.layout import SegMap                   # noqa: E402
from bench import learn_seg as LS                              # noqa: E402

CKPT = LS.CKPT


def cmp(tag, ref, y):
    r, q = np.asarray(ref, np.float32).reshape(-1), np.asarray(y, np.float32).reshape(-1)
    n = min(r.size, q.size)
    r, q = r[:n], q[:n]
    mx = float(np.abs(r - q).max())
    cos = float(r @ q / (np.linalg.norm(r) * np.linalg.norm(q) + 1e-12))
    rel = float(np.linalg.norm(r - q) / (np.linalg.norm(r) + 1e-12))
    print(f"{tag:38s} max|Δ|={mx:.6g} cos={cos:.8f} relL2={rel:.3e}", flush=True)
    return mx, cos, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--td", default=None, help="模板目录（默认 136x240_tpl_lora08_T）")
    a = ap.parse_args()

    lay = os.path.join(ROOT, "artifacts", "layout")
    td = a.td or os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl_lora08_T" % (a.h, a.w))
    tp = os.path.join(td, a.seg + ".blob")
    sm = SegMap.from_json(os.path.join(lay, "%s_segmap_%dx%d.json" % (a.seg, a.h, a.w)))
    print("seg=%s blob=%.1f MB" % (a.seg, os.path.getsize(tp) / 1048576), flush=True)

    with safe_open(CKPT, framework="pt") as f:
        sg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, inames = SC.build(f, sg, None, torch.float32)
    mod.eval()
    lvl = int(sg[4])
    sh, sw = a.h, a.w
    for _ in range(lvl):
        sh, sw = -(-sh // 2), -(-sw // 2)
    torch.manual_seed(a.seed)
    xs = LS.inputs_for(mod, inames, sh, sw, ci=sg[3], xch=sg[8])

    P2 = {}
    for k, p in mod.named_parameters():
        a0 = p.detach().numpy()
        b = np.float16(a0.astype(np.float32) * 0.875 + 0.00390625)
        P2[k] = b
    del mod
    gc.collect()

    with open(tp, "rb") as rf:
        orig = rf.read()
    p_ci, off, size = sections(orig)[".data.ConstIO"]
    buf = bytearray(orig)
    ci_view = memoryview(buf)[off:off + size]
    arr = np.frombuffer(ci_view, "<f2")
    unknown = [k for k in P2 if k not in sm.items]
    if unknown:
        raise KeyError("SegMap 缺参数: %s" % unknown)
    t0 = time.time()
    for name, e in sm.items.items():
        w = P2[name]
        if e.kind in ("bias", "phasevec"):
            e.pack(ci_view, w)
        else:
            e.pack(arr, w)
    del P2, ci_view, arr
    patched = bytes(buf)
    print("ConstIO patch %.2fs  section off=%d size=%.1f MB" % (time.time() - t0, off, size / 1048576), flush=True)
    print("ConstIO changed bytes=%d" % sum(x != y for x, y in zip(orig[off:off + size], patched[off:off + size])), flush=True)
    del buf

    rt = zero.Runtime()

    # A: original graph
    g = rt.load(orig)
    feeds = {arg.name: x.numpy().astype(np.float32) for arg, x in zip(g.inputs, xs)}
    y0 = np.asarray(list(g.run(feeds).values())[0], np.float32).copy()
    print("A: loaded orig graph, inputs=%s" % [x.name for x in g.inputs], flush=True)

    # E: fresh graph from patched blob
    gf = rt.load(patched)
    yfresh = np.asarray(list(gf.run(feeds).values())[0], np.float32).copy()
    cmp("A orig vs E fresh-patched", y0, yfresh)
    gf.close()

    # B: patch live _blob_buf after init
    ctypes.memmove(ctypes.addressof(g._blob_buf) + off, patched[off:off + size], size)
    yb = np.asarray(list(g.run(feeds).values())[0], np.float32).copy()
    cmp("B patch-after-init vs A orig", y0, yb)
    cmp("B patch-after-init vs E fresh", yfresh, yb)

    # C: re-init after patch
    try:
        g.initialize()
        yc = np.asarray(list(g.run(feeds).values())[0], np.float32).copy()
        cmp("C patch+reinit vs A orig", y0, yc)
        cmp("C patch+reinit vs E fresh", yfresh, yc)
    except Exception as e:
        print("C reinit failed:", repr(e), flush=True)
        yc = None
    g.close()

    # D: graph(init=False), patch, then initialize
    gd = zero.Graph(rt, orig, init=False)
    ctypes.memmove(ctypes.addressof(gd._blob_buf) + off, patched[off:off + size], size)
    try:
        gd.initialize()
        yd = np.asarray(list(gd.run(feeds).values())[0], np.float32).copy()
        cmp("D pre-init patch+init vs E fresh", yfresh, yd)
        cmp("D pre-init patch+init vs A orig", y0, yd)
    except Exception as e:
        print("D failed:", repr(e), flush=True)
    gd.close()

    # 测试内存占用/时间：当前仅单段，不需要

    print("done", flush=True)


if __name__ == "__main__":
    main()
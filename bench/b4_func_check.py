"""B4 功能对拍：模板 blob + SegMap 换权（不编译）→ NPU 输出 vs torch 参考。

用法：
  python bench/b4_func_check.py --seg out2 --h 136 --w 240 --mode orig
  python bench/b4_func_check.py --seg out2 --mode perturb

orig    : 原权重经 SegMap 重打包（应与模板 ConstIO 逐字节相同）→ 跑 NPU 对 torch。
perturb : 全部权重做 f16 可表示的确定性改动 w'=f16(0.875*w+0.00390625)，
          torch 与 NPU 用同一套 w'；检测布局是否对所有元素都正确（含 runs 遗漏/重叠）。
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
from npux import zero                                      # noqa: E402
from npux.diffusion import seg_compile as SC               # noqa: E402
from npux.diffusion.constio import sections                         # noqa: E402
from npux.diffusion.layout import SegMap                   # noqa: E402
from npux.diffusion import swap                            # noqa: E402
from bench import learn_seg as LS                            # noqa: E402

CKPT = LS.CKPT


def cmp(tag, ref, y):
    r, q = ref.reshape(-1), np.asarray(y, np.float32).reshape(-1)
    n = min(r.size, q.size)
    r, q = r[:n], q[:n]
    cos = float(r @ q / (np.linalg.norm(r) * np.linalg.norm(q) + 1e-12))
    rel = float(np.linalg.norm(r - q) / (np.linalg.norm(r) + 1e-12))
    print("%s: max|Δ|=%.4g  cos=%.6f  相对L2=%.3e  ref范围[%.3f,%.3f]"
          % (tag, float(np.abs(r - q).max()), cos, rel, float(r.min()), float(r.max())), flush=True)
    return cos, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--mode", choices=["orig", "perturb"], default="orig")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    lay = os.path.join(ROOT, "artifacts", "layout")
    td = os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl" % (a.h, a.w))
    sm = SegMap.from_json(os.path.join(lay, "%s_segmap_%dx%d.json" % (a.seg, a.h, a.w)))
    tp = os.path.join(td, "%s.blob" % a.seg)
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
    print("[%s] %s lvl=%d 空间 %dx%d 输入 %s"
          % (a.seg, a.mode, lvl, sh, sw, [tuple(x.shape) for x in xs]), flush=True)

    P2 = {}
    for k, p in mod.named_parameters():
        a0 = p.detach().numpy()
        if a.mode == "perturb":
            b = np.float16(a0.astype(np.float32) * 0.875 + 0.00390625)
            with torch.no_grad():
                p.copy_(torch.from_numpy(b.astype(np.float32)))
        else:
            b = np.float16(a0)
        P2[k] = b
    with torch.no_grad():
        ref = mod(*xs)
    ref = ref if isinstance(ref, torch.Tensor) else ref[0]
    ref = ref.detach().numpy().astype(np.float32).copy()
    del mod
    import gc
    gc.collect()
    print("torch 参考 %.1fs" % (time.time() - t0), flush=True)

    # 直接读模板 blob 为可写 bytearray，并只在 ConstIO 视图上原位重打包（不整份拷贝）
    import os as _os
    buf = bytearray(_os.path.getsize(tp))
    with open(tp, "rb") as rf:
        rf.readinto(buf)
    _p, off, size = sections(buf)[".data.ConstIO"]
    ci_view = memoryview(buf)[off:off + size]
    arr = np.frombuffer(ci_view, "<f2")
    unknown = [k for k in P2 if k not in sm.items]
    if unknown:
        raise KeyError("SegMap 里没有这些参数: %s" % unknown)
    for name, e in sm.items.items():
        w = P2[name]
        if e.kind in ("bias", "phasevec"):
            e.pack(ci_view, w)
        else:
            e.pack(arr, w)
    del P2, ci_view, arr
    print("SegMap 原位重打包完成 %.1fs" % (time.time() - t0), flush=True)

    rt = zero.Runtime()
    g = rt.load(buf)
    feeds = {}
    for p, x in zip(g.inputs, xs):
        feeds[p.name] = x.numpy().astype(np.float32)
    t1 = time.time()
    out = g.run(feeds)
    print("NPU 执行 %.3fs" % (time.time() - t1), flush=True)
    y = np.asarray(list(out.values())[0], dtype=np.float32)
    cmp("NPU(换权) vs torch(%s)" % a.mode, ref, y)
    g.close()
    print("总用时 %.1fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
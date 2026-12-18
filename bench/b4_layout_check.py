"""B4 布局隔离验证：同一套扰动权重，分别用「VCL 现编 blob」和「模板 blob + SegMap 换权」
跑 NPU，比较两者输出。两者运行期精度完全一致，因此差异只可能来自 SegMap 布局错误
（漏写、错位、重排、副本未更新等）。

用法：
  python bench/b4_layout_check.py --seg in7_res --h 136 --w 240
  python bench/b4_layout_check.py --seg out --mode perturb

--mode orig   : 参考=模板 blob，换权=模板+原权重（模板逐字节应一致）
--mode perturb: 参考=VCL 用扰动权重现编的 blob，换权=模板+扰动权重
"""
from __future__ import annotations

import argparse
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


def run_npu(blob_or_path, feeds):
    if isinstance(blob_or_path, str):
        with open(blob_or_path, "rb") as rf:
            buf = bytearray(os.path.getsize(blob_or_path))
            rf.readinto(buf)
    else:
        buf = blob_or_path
    rt = zero.Runtime()
    g = rt.load(buf)
    t0 = time.time()
    out = g.run(feeds)
    dt = time.time() - t0
    y = np.asarray(list(out.values())[0], dtype=np.float32).copy()
    g.close()
    return y, dt


def cmp(tag, ref, y):
    r, q = ref.reshape(-1), y.reshape(-1)
    n = min(r.size, q.size)
    r, q = r[:n], q[:n]
    cos = float(r @ q / (np.linalg.norm(r) * np.linalg.norm(q) + 1e-12))
    rel = float(np.linalg.norm(r - q) / (np.linalg.norm(r) + 1e-12))
    print("%s: max|Δ|=%.4g  cos=%.8f  相对L2=%.3e"
          % (tag, float(np.abs(r - q).max()), cos, rel), flush=True)
    return cos, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--mode", choices=["orig", "perturb"], default="perturb")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    lay = os.path.join(ROOT, "artifacts", "layout")
    td = os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl" % (a.h, a.w))
    tp = os.path.join(td, "%s.blob" % a.seg)
    sm = SegMap.from_json(os.path.join(lay, "%s_segmap_%dx%d.json" % (a.seg, a.h, a.w)))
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

    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip([], [])}  # 占位，稍后按图输入绑定
    if a.mode == "orig":
        # 参考直接用模板 blob；先跑装载得到输入名
        rt0 = zero.Runtime()
        g0 = rt0.load(bytearray(open(tp, "rb").read()))
        feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g0.inputs, xs)}
        out = g0.run(feeds)
        yref = np.asarray(list(out.values())[0], dtype=np.float32).copy()
        g0.close()
        del rt0
    else:
        blob_ref = bytes(LS.compile_tpl(mod, inames, xs))
        gc.collect()
        print("VCL 现编参考 blob %.1f MB (%.1fs)"
              % (len(blob_ref) / 1048576, time.time() - t0), flush=True)
        # 先用临时 Runtime 拿输入名
        rt0 = zero.Runtime()
        g0 = rt0.load(bytearray(blob_ref))
        feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g0.inputs, xs)}
        out = g0.run(feeds)
        yref = np.asarray(list(out.values())[0], dtype=np.float32).copy()
        g0.close()
        del rt0
    del mod
    gc.collect()

    # 模板 blob + SegMap 换权
    buf = bytearray(os.path.getsize(tp))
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
    ysw, dt = run_npu(buf, feeds)
    print("换权 blob NPU 执行 %.3fs" % dt, flush=True)
    cmp("同权重 NPU(现编) vs NPU(模板+SegMap)", yref, ysw)
    print("总用时 %.1fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
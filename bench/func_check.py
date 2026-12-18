"""单段功能对拍：blob 上 NPU 跑一遍，和 torch 参考比。

B 路线后续所有布局实验都用这个台子判「对不对」，不再靠逐字节比。
用法：python bench/func_check.py [--h 8 --w 8]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from npux import zero                                # noqa: E402
from npux.diffusion import seg_compile as SC          # noqa: E402
from npux.diffusion.segments import compile_segment   # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
SEG = "in1_res"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=8)
    ap.add_argument("--w", type=int, default=8)
    ap.add_argument("--seg", default=SEG)
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    print("段 %s 输入 %s" % (a.seg, inames))

    torch.manual_seed(0)
    xs = [torch.randn(1, 320, a.h, a.w), torch.randn(1, 1280)]
    with torch.no_grad():
        ref = mod(*xs)
    ref = ref if isinstance(ref, torch.Tensor) else ref[0]
    ref = ref.numpy().astype(np.float32)

    t0 = time.perf_counter()
    blob = compile_segment(mod, inames, xs, "float16")[0]
    print("编译 %.2fs  blob %.1f MB" % (time.perf_counter() - t0, len(blob) / 2**20))

    rt = zero.Runtime()
    g = rt.load(blob)
    print("端口 in=%s out=%s"
          % ([(p.name, p.shape, p.precision) for p in g.inputs],
             [(p.name, p.shape, p.precision) for p in g.outputs]))
    feeds = {}
    for p, x in zip(g.inputs, xs):
        feeds[p.name] = x.numpy().astype(np.float32)
    t0 = time.perf_counter()
    out = g.run(feeds)
    print("执行 %.3fs" % (time.perf_counter() - t0))
    y = np.asarray(list(out.values())[0], dtype=np.float32)

    r = ref.reshape(-1)
    q = y.reshape(-1)
    n = min(r.size, q.size)
    r, q = r[:n], q[:n]
    ma = float(np.abs(r - q).max())
    cos = float(r @ q / (np.linalg.norm(r) * np.linalg.norm(q) + 1e-12))
    rel = float(np.linalg.norm(r - q) / (np.linalg.norm(r) + 1e-12))
    print("max|Δ|=%.4g  cos=%.6f  相对L2=%.3e  参考范围[%.3f, %.3f]"
          % (ma, cos, rel, r.min(), r.max()))
    g.close()


if __name__ == "__main__":
    main()
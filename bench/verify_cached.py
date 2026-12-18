"""快速核对：SegMap + 原权重/扰动权重重打包 vs 模板/已编译的扰动参考 ConstIO。

前提：参考 ConstIO 必须由 verify_weight_equiv.py --save-ref 用当前 make_perturbed 生成。
用法：
  python bench/verify_cached.py --seg out4 --ref artifacts/layout/_weq_out4_ref.ci
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC              # noqa: E402
from npux.diffusion.constio import get_section            # noqa: E402
from npux.diffusion.layout import SegMap                  # noqa: E402
from npux.diffusion import swap                           # noqa: E402
from bench import learn_seg as LS                             # noqa: E402
from bench.verify_weight_equiv import make_perturbed          # noqa: E402


def check(seg, ref_path, h=136, w=240):
    lay = os.path.join(ROOT, "artifacts", "layout")
    smp = os.path.join(lay, "%s_segmap_%dx%d.json" % (seg, h, w))
    tplp = os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl" % (h, w), "%s.blob" % seg)
    sm = SegMap.from_json(smp)
    ci0 = get_section(open(tplp, "rb").read(), ".data.ConstIO")
    with safe_open(LS.CKPT, framework="pt") as f:
        sg = next(s for s in SC.scan(f) if s[0] == seg)
        mod, _ = SC.build(f, sg, None, torch.float32)
    P0 = {k: v.detach().numpy() for k, v in mod.named_parameters()}
    ci_orig = swap.repack_constio(ci0, sm, P0)
    a = np.frombuffer(open(ref_path, "rb").read(), np.uint8)
    if a.size != len(ci0):
        print("[%s] size mismatch ref=%d tpl=%d" % (seg, a.size, len(ci0)))
        return 2
    b0 = np.frombuffer(ci0, np.uint8)
    d0 = int((np.frombuffer(ci_orig, np.uint8) != b0).sum())
    P2 = {k: make_perturbed(v).reshape(v.shape) for k, v in P0.items()}
    ci1 = swap.repack_constio(ci0, sm, P2)
    b1 = np.frombuffer(ci1, np.uint8)
    d1 = int((a != b1).sum())
    print("[%s] original_diff=%d B  perturbed_vs_ref_diff=%d B" % (seg, d0, d1), flush=True)
    if d1:
        dif = np.flatnonzero(a != b1)
        print("  first diffs:", dif[:12].tolist())
    return 0 if d0 == 0 and d1 == 0 else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    a = ap.parse_args()
    sys.exit(check(a.seg, a.ref, a.h, a.w))


if __name__ == "__main__":
    main()
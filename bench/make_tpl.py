"""单独进程编译一段的模板 blob 并落盘（136x240），供 learn_seg 复用。

用法：python bench/make_tpl.py --seg in8_tr --h 136 --w 240
产物：artifacts/blobs/136x240_tpl/<seg>.blob

为什么单独进程：VCL 编译峰值 ~13 GB 且进程内不一定归还，学习阶段再叠
索引/对齐数组会被 memguard 杀；拆成子进程后学习进程从 ~1 GB 起步。
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

import bench.memguard  # noqa: E402,F401
from npux.diffusion import seg_compile as SC  # noqa: E402
import bench.learn_seg as LS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    a = ap.parse_args()
    with safe_open(LS.CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    lvl = int(seg[4])
    sh, sw = a.h, a.w
    for _ in range(lvl):
        sh, sw = -(-sh // 2), -(-sw // 2)
    xs = LS.inputs_for(mod, inames, sh, sw, ci=seg[3], xch=seg[8])
    print("[tpl] %s lvl=%d 空间 %dx%d 输入 %s"
          % (a.seg, lvl, sh, sw, [tuple(x.shape) for x in xs]), flush=True)
    blob = LS.compile_tpl(mod, inames, xs)
    td = os.path.join(ROOT, "artifacts", "blobs", "136x240_tpl")
    os.makedirs(td, exist_ok=True)
    tp = os.path.join(td, "%s.blob" % a.seg)
    with open(tp, "wb") as wf:
        wf.write(bytes(blob))
    print("[tpl] OK → %s (%.1f MB)" % (tp, len(blob) / 1048576), flush=True)


if __name__ == "__main__":
    main()
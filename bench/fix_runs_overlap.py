"""修复 SegMap 中 runs 条目的「落点重叠」：按 dst 排序后把后一段的重叠前缀裁掉。

背景：align_sampled/_stitch/second_pass 生成的 runs 段在个别位置 dst 重叠 1 元素，
apply_runs 顺序写入时后段覆盖前段，导致回填与模板差 2~8 B（每个重叠点 2 B）。
裁掉后段的 dst 重叠前缀（src 同步前移）即可恢复逐字节 0 差异。

用法：
  python bench/fix_runs_overlap.py --seg out0 [--write]
不传 --write 只诊断并打印修复前后差异。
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


def repair_runs_segs(segs):
    """把 dst 有重叠的段裁成 dst 两两不交；返回 (new_segs, n_trimmed, n_dropped)。"""
    arr = sorted(((int(i), int(c), int(L)) for i, c, L in segs), key=lambda x: (x[1], x[0]))
    out, end = [], -1
    n_trim = n_drop = 0
    for i, c, L in arr:
        if c < end:
            sh = end - c
            n_trim += 1
            if sh >= L:
                n_drop += 1
                continue
            c += sh
            i += sh
            L -= sh
        out.append([i, c, L])
        end = c + L
    return out, n_trim, n_drop


def fix(seg, h, w, write=False):
    lay = os.path.join(ROOT, "artifacts", "layout")
    dst = os.path.join(lay, "%s_segmap_%dx%d.json" % (seg, h, w))
    td = os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl" % (h, w))
    tp = os.path.join(td, "%s.blob" % seg)
    sm = SegMap.from_json(dst)
    with safe_open(CKPT, framework="pt") as f:
        sg = next(s for s in SC.scan(f) if s[0] == seg)
        mod, _ = SC.build(f, sg, None, torch.float32)
    mod.eval()
    P = {k: v.detach().numpy() for k, v in mod.named_parameters()}
    blob = open(tp, "rb").read()
    ci0 = get_section(blob, ".data.ConstIO")
    del blob
    a = np.frombuffer(bytes(ci0), np.uint8)

    ci1 = swap.repack_constio(ci0, sm, P)
    d0 = int(np.count_nonzero(a != np.frombuffer(bytes(ci1), np.uint8)))
    tot_trim = tot_drop = 0
    changed = []
    for nm, e in sm.items.items():
        if e.kind != "runs":
            continue
        # 只处理有重叠的条目
        srt = sorted((int(c), int(c + L)) for _, c, L in e.segs)
        has_ov = any(srt[k][1] > srt[k + 1][0] for k in range(len(srt) - 1)) if len(srt) > 1 else False
        if not has_ov:
            continue
        new, nt, nd = repair_runs_segs(e.segs)
        e.segs = new
        tot_trim += nt
        tot_drop += nd
        changed.append((nm, nt, nd, len(e.segs)))
    ci2 = swap.repack_constio(ci0, sm, P)
    d1 = int(np.count_nonzero(a != np.frombuffer(bytes(ci2), np.uint8)))
    print("[%s] 修复前差异 %d B → 修复后 %d B；重叠条目 %d 个，裁剪 %d 段（丢弃 %d）"
          % (seg, d0, d1, len(changed), tot_trim, tot_drop))
    for rec in changed[:20]:
        print("    %s trim=%d drop=%d segs=%d" % rec)
    if write and d1 == 0:
        bak = dst + ".pre_overlap.bak"
        if not os.path.exists(bak):
            open(bak, "wb").write(open(dst, "rb").read())
        sm.to_json(dst)
        print("    已写回 %s（备份 %s）" % (dst, bak))
    elif write:
        print("    修复后仍有差异，不写回！")
    return d0, d1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    fix(a.seg, a.h, a.w, a.write)
    print("用时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
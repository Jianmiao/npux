"""在 ConstIO 里按数值指纹定位任意参数向量（连续自然序，f16 精确）。

用法：python bench/locate_vec.py n1.weight c1.bias emb.bias n2.weight
若参数被折叠（γ 乘进卷积权重）则天然找不到，需要再改口径。
"""
from __future__ import annotations

import sys
from collections import Counter

import numpy as np
import torch
from safetensors import safe_open

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section                   # noqa: E402
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def main(names):
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    blob = compile_segment(mod, inames,
                           [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)], "float16")[0]
    ci16 = np.frombuffer(get_section(blob, ".data.ConstIO"), "<f2")
    bits = ci16.view(np.uint16)
    n = bits.size
    order = np.argsort(bits, kind="stable")
    sb = bits[order]
    uniq, st = np.unique(sb, return_index=True)
    en = np.append(st[1:], sb.size)
    pos = {int(u): order[s:e] for u, s, e in zip(uniq, st, en)}

    for name in names:
        p = dict(mod.named_parameters())[name]
        w = np.float16(p.detach().numpy().reshape(-1).astype(np.float32))
        wb = w.view(np.uint16)
        cnt = Counter(wb.tolist())
        order_idx = sorted(range(wb.size), key=lambda i: cnt[int(wb[i])])
        picks = order_idx[:12]
        votes = Counter()
        for i in picks:
            lst = pos.get(int(wb[i]))
            if lst is None:
                continue
            q = lst - i
            q = q[(q >= 0) & (q < n)]
            for s in q:
                votes[int(s)] += 1
        print("\n%s  size=%d  唯一值 %d" % (name, w.size, len(cnt)))
        if not votes:
            print("  指纹值在 ConstIO 中都不存在 → 该参数被折叠/未落盘")
            continue
        tot = 0
        for s, hit in votes.most_common(6):
            m = min(wb.size, n - s)
            eq = int((bits[s:s + m] == wb[:m]).sum())
            print("  候选 base=%d  票=%d  实际逐值命中 %d/%d  %s"
                  % (s, hit, eq, m, "★完整" if eq == m else ""))
            tot += eq
        print("  全部候选命中合计 %d / %d" % (tot, w.size))


if __name__ == "__main__":
    main(sys.argv[1:] or ["n1.weight", "n2.weight", "c1.bias", "emb.bias"])
"""二维位编码探针：20 次编译解出 emb.weight(320×1280) 的完整坐标映射。

位分配：0..8 → 行号 9 位；9..19 → 列号 11 位。
解完后按行汇总（行基址 / 行内是否连续 / 行距分布），并落盘结构摘要。
"""
from __future__ import annotations

import copy
import json
import os
import sys
from collections import Counter

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section                   # noqa: E402
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def main(name="emb.weight"):
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    xs = [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)]
    ref = np.frombuffer(get_section(compile_segment(mod, inames, xs, "float16")[0],
                                    ".data.ConstIO"), np.uint8)

    p0 = dict(mod.named_parameters())[name]
    R, C = p0.shape
    nrb = int(np.ceil(np.log2(R)))
    ncb = int(np.ceil(np.log2(C)))
    print("%s %dx%d，行位 %d + 列位 %d = %d 次编译"
          % (name, R, C, nrb, ncb, nrb + ncb))
    acc = np.zeros(ref.size, np.int64)
    for b in range(nrb + ncb):
        m2 = copy.deepcopy(mod)
        with torch.no_grad():
            q = m2.get_parameter(name)
            if b < nrb:
                idx = [r for r in range(R) if (r >> b) & 1]
                q[idx] += 3.0
            else:
                bb = b - nrb
                idx = [c for c in range(C) if (c >> bb) & 1]
                q[:, idx] += 3.0
        ci = np.frombuffer(get_section(compile_segment(m2, inames, xs, "float16")[0],
                                       ".data.ConstIO"), np.uint8)
        d = ci != ref
        acc += d.astype(np.int64) << b
        print("  位 %2d 变化 %d B" % (b, int(d.sum())))

    touched = np.flatnonzero(acc)
    np.save(os.path.join(ROOT, "artifacts", "layout", "acc_%s.npy"
                         % name.replace(".", "_")), acc)
    # 按 f16 值槽（2 B）解析：要求两字节位模式一致
    half = acc.reshape(-1, 2)
    ok_slot = half[:, 0] == half[:, 1]
    slot = half[:, 0]
    vals = np.flatnonzero(ok_slot & (slot > 0))
    print("解析出 %d 个 f16 槽（目标 %d），未解析 %d"
          % (vals.size, R * C, int((~ok_slot).sum())))

    both = (1 << nrb) - 1
    rows, cols = {}, Counter()
    for v in vals:
        x = int(slot[v])
        r = x & both
        c = x >> nrb
        if r >= R or c >= C:
            continue
        rows.setdefault(r, []).append(int(v))
        cols[c] += 1
    print("行数 %d，行命中数分布：%s"
          % (len(rows), Counter(len(v) for v in rows.values()).most_common(4)))
    print("列命中：最少 %d 最多 %d，10 列块命中 %s"
          % (min(cols.values()), max(cols.values()),
             [sum(cols.get(c, 0) for c in range(b, b + 128)) for b in range(0, C, 128)]))

    summ = {r: sorted(v) for r, v in rows.items()}
    firsts = {r: v[0] for r, v in summ.items()}
    diffs = {r: firsts[r] - firsts[r - 1] for r in firsts if r - 1 in firsts}
    print("行距分布：%s" % Counter(diffs.values()).most_common(6))
    contig = sum(1 for r, v in summ.items()
                 if len(v) == C and v == list(range(v[0], v[0] + C)))
    print("行内连续的列：%d/%d 行" % (contig, len(summ)))
    bad = [(r, len(v), v[:3]) for r, v in summ.items() if len(v) != C][:5]
    print("非满行样例：%s" % bad)
    print("行 0/1/2/159/160/161/319 起点：%s"
          % {r: firsts.get(r) for r in (0, 1, 2, 159, 160, 161, 319)})

    dst = os.path.join(ROOT, "artifacts", "layout", "bits_%s_2d.json"
                       % name.replace(".", "_"))
    json.dump({"firsts": {str(k): v for k, v in firsts.items()},
               "rows": {str(k): v[:6] for k, v in list(summ.items())[:40]}},
              open(dst, "w"))
    print("已存", dst)


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
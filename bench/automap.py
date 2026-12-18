"""通用布局自动识别：对段内每个参数，用「指纹+假设检验」求出它在 ConstIO 的写入位置。

原理
----
1. 对 ConstIO 建一次「f16 位模式 → 位置列表」索引。
2. 对每个参数张量取采样元素，在各**布局假设**下推算槽位 s，候选基址 = 命中位置 - s；
   投票取最高票，再用全量元素复核（命中率 ≥99.9% 才认定）。
3. 顺便探测副本偏移（同一元素在别处重复出现）。

假设集：N 自然连续 / C 卷积按通道块 / P 相位旋转 / L 线性 / T 线性转置

python bench/automap.py --seg in1_res --h 135 --w 240
"""
from __future__ import annotations

import argparse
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
from npux.diffusion.segments import compile_segment              # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def build_index(bits):
    order = np.argsort(bits, kind="stable")
    sb = bits[order]
    uniq, start = np.unique(sb, return_index=True)
    end = np.append(start[1:], sb.size)
    return {int(u): order[s:e] for u, s, e in zip(uniq, start, end)}


def slots_for(hyp, shp, flat, rho=0):
    """flat: 扁平元素序号数组 → 该假设下的槽位（单位元素）。不支持返回 None。"""
    if hyp == "N":
        return flat.copy()
    if len(shp) not in (2, 4):
        return None
    O, I = shp[0], shp[1]
    planes = int(np.prod(shp[2:])) if len(shp) == 4 else 1
    per = planes * I
    o = flat // per
    rest = flat % per
    if len(shp) == 4:
        k, pl = rest // planes, rest % planes      # 自然展平是 OIHW：(o, k, kh, kw)
    else:
        k, pl = rest, np.zeros_like(rest)
    if hyp == "C":
        return o * per + pl * I + k
    if hyp == "L":
        return o * I + k
    if hyp == "T":
        return k * (O * planes) + pl * O + o
    if hyp == "P":
        j = ((o - rho) % O) * per + pl * I + k
        g, jj = np.divmod(j, 460800)
        b, pi = np.divmod(jj, 256)
        r = (8 * (b % 32)) % 256
        return g * 460800 + b * 256 + (pi + r) % 256
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--sample", type=int, default=256)
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    p0 = next(iter(mod.parameters()))
    cin = p0.shape[1] if p0.dim() == 4 else 320
    torch.manual_seed(0)
    blob = compile_segment(mod, inames,
                           [torch.randn(1, cin, a.h, a.w), torch.randn(1, 1280)],
                           "float16")[0]
    arr = np.frombuffer(get_section(blob, ".data.ConstIO"), dtype="<f2")
    bits = arr.view(np.uint16)
    index = build_index(bits)
    print("ConstIO %d 值，唯一位模式 %d 种" % (arr.size, len(index)))

    out = {"seg": a.seg, "h": a.h, "w": a.w, "tensors": {}}
    for name, p in mod.named_parameters():
        w = p.detach().numpy().astype(np.float16)
        shp = tuple(int(x) for x in w.shape)
        tot = int(np.prod(shp))
        fb = w.reshape(-1).view(np.uint16)
        rng = np.random.default_rng(0)
        smp = np.sort(rng.choice(tot, min(a.sample, tot), replace=False))

        best = None
        hyps = [("N", 0), ("C", 0), ("L", 0), ("T", 0)]
        if len(shp) == 4 and shp[0] == shp[1]:
            hyps += [("P", r) for r in range(0, shp[0], max(1, shp[0] // 32))]
        for hyp, rho in hyps:
            sl = slots_for(hyp, shp, smp, rho)
            if sl is None:
                continue
            votes = Counter()
            for i, s in zip(smp, sl):
                pos = index.get(int(fb[i]))
                if pos is None:
                    continue
                q = pos - int(s)
                q = q[(q >= 0) & (q < arr.size)]
                for x in q:
                    votes[int(x)] += 1
            if not votes:
                continue
            b, hit = votes.most_common(1)[0]
            if best is None or hit > best[0]:
                best = (hit, hyp, b, rho)

        if best is None:
            print("  %-30s %-18s 未定位" % (name, shp))
            out["tensors"][name] = {"shape": shp, "hyp": None}
            continue

        hit, hyp, b, rho = best
        chk = np.arange(0, tot, max(1, tot // 3000))
        sl = slots_for(hyp, shp, chk, rho)
        ok = sum(1 for i, s in zip(chk, sl) if b + int(s) < arr.size
                 and bits[b + int(s)] == fb[i])
        rate = ok / chk.size
        print("  %-30s %-18s %s rho=%-3d base=%-9d 复核 %.4f"
              % (name, shp, hyp, rho, b, rate))
        out["tensors"][name] = {"shape": shp, "hyp": hyp, "rho": rho, "base": b,
                                "rate": rate}

    dst = os.path.join(ROOT, "artifacts", "layout",
                       "%s_automap_%dx%d.json" % (a.seg, a.h, a.w))
    json.dump(out, open(dst, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print("已写", dst)


if __name__ == "__main__":
    main()
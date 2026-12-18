"""提取 ConstIO 的完整写入映射：两趟「标记编译」+ CRT 反解。

思路
----
1. 把段内**所有**参数填成整数标记：第 k 个元素 → pool[k % 3072]（pass A）、
   pool[(4*t + k) % 3071]（pass B），t 是张量序号。标记都是 f16 精确整数，
   编译器原样搬运，所以读回来就能算出这个位置存的是「第 t 个张量的第 k 个元素」。
2. 两趟 CRT 唯一确定 (t, k)：同余 3072 与 3071 互素，乘积 9.4M > 任何单张量规模。
3. 得到的就是**机器可读布局描述**：位置 → (张量, 元素)。写入权重时按它 scatter 即可。

python bench/extract_map.py --seg in1_res --h 135 --w 240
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
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section                  # noqa: E402
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")

M1, M2 = 3072, 3071


def make_pool():
    return np.concatenate([np.arange(1024, 2048, 1),
                           np.arange(2048, 4096, 2),
                           np.arange(4096, 8192, 4)]).astype(np.float16)


POOL = make_pool()
assert POOL.size == M1


def fill(mod, mode, tmap):
    """按模式填标记值。mode='A' → pool[k%3072]；'B' → pool[(4t+k)%3071]。"""
    with torch.no_grad():
        for t, (name, p) in enumerate(tmap):
            n = p.numel()
            k = np.arange(n, dtype=np.int64)
            idx = (k % M1) if mode == "A" else ((4 * t + k) % M2)
            vals = POOL[idx].astype(np.float32)
            p.copy_(torch.from_numpy(vals).reshape(p.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    tmap = [(n, p) for n, p in mod.named_parameters()]
    print("张量 %d 个，元素合计 %d" % (len(tmap), sum(p.numel() for _, p in tmap)))

    torch.manual_seed(0)
    x1 = torch.randn(1, tmap[0][1].shape[1] if tmap[0][1].dim() == 4 else 320, a.h, a.w)
    x2 = torch.randn(1, 1280)

    ci = {}
    for mode in ("A", "B"):
        fill(mod, mode, tmap)
        blob = compile_segment(mod, inames, [x1, x2], "float16")[0]
        ci[mode] = np.frombuffer(get_section(blob, ".data.ConstIO"), dtype="<f2").copy()
        print("  pass %s: ConstIO %d B" % (mode, ci[mode].size * 2))

    lut = {int(v): i for i, v in enumerate(POOL.astype(np.int64))}
    A = np.array([lut.get(int(v), -1) for v in ci["A"]], np.int64)
    B = np.array([lut.get(int(v), -1) for v in ci["B"]], np.int64)
    hit = (A >= 0) & (B >= 0)
    print("两趟都命中标记的位置 %d / %d" % (hit.sum(), A.size))

    pos = np.flatnonzero(hit)
    aa, bb = A[pos], B[pos]
    tt = np.full(pos.size, -1, np.int64)
    kk = np.full(pos.size, -1, np.int64)
    for t in range(len(tmap)):
        need = (4 * t) % M2
        # i ≡ aa (mod 3072), (4t + i) ≡ bb (mod 3071)
        cand_i = aa + M1 * np.round((bb - need - aa) / M1).astype(np.int64)
        ok = ((4 * t + cand_i) % M2 == bb) & (cand_i >= 0) & (cand_i < tmap[t][1].numel())
        tt[ok] = t
        kk[ok] = cand_i[ok]
    good = tt >= 0
    print("成功定位 %d / %d（%.2f%%）" % (good.sum(), pos.size, 100 * good.sum() / pos.size))

    out = a.out or os.path.join(ROOT, "artifacts", "layout",
                                "%s_map_%dx%d.npz" % (a.seg, a.h, a.w))
    np.savez_compressed(out, pos=pos[good].astype(np.int32),
                        t=tt[good].astype(np.int16), k=kk[good].astype(np.int32),
                        names=np.array([n for n, _ in tmap]),
                        sizes=np.array([p.numel() for _, p in tmap]))
    print("已写:", out)


if __name__ == "__main__":
    main()
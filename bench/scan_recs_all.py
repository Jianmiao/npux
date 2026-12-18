"""宽扫全部 16B 记录（不限定 scale==1.0），定位 GN 的 γ/β 与 c1.bias / emb.bias。

记录 = {u32 偏移 | u32 0x00FFFFFF | f32 scale | f32 bias}
之前只扫 scale==1.0 的，漏掉了带缩放的表（GN 的 γ 很可能就在 scale 列）。
"""
from __future__ import annotations

import os
import struct
import sys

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
MAGIC = 0x00FFFFFF


def recs(ci: bytes):
    out = []
    for i in range(0, len(ci) - 15, 4):
        a, b = struct.unpack_from("<II", ci, i)
        if b != MAGIC:
            continue
        sc, bi = struct.unpack_from("<ff", ci, i + 8)
        out.append((i, a, sc, bi))
    return out


def group(rs, min_n=8):
    out, cur = [], []
    for e in rs:
        if cur and e[0] == cur[-1][0] + 16:
            cur.append(e)
        else:
            if len(cur) >= min_n:
                out.append(cur)
            cur = [e]
    if len(cur) >= min_n:
        out.append(cur)
    return out


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    p0 = next(iter(mod.parameters()))
    cin = p0.shape[1] if p0.dim() == 4 else 320
    torch.manual_seed(0)
    blob = compile_segment(mod, inames,
                           [torch.randn(1, cin, 135, 240), torch.randn(1, 1280)], "float16")[0]
    ci = get_section(blob, ".data.ConstIO")

    P = {n: p.detach().numpy().reshape(-1) for n, p in mod.named_parameters()}
    P16 = {k: np.float16(v).astype(np.float64) for k, v in P.items()}

    gs = group(recs(ci))
    print("记录表 %d 张，尺寸 %s" % (len(gs), [len(g) for g in gs]))
    for g in gs:
        sc = np.array([e[2] for e in g], np.float64)
        bi = np.array([e[3] for e in g], np.float64)
        off = np.array([e[1] for e in g])
        print("\n表 @%d  %d 条  偏移%d..%d  scale唯一%2d 种"
              % (g[0][0], len(g), off[0], off[-1], np.unique(np.float16(sc)).size))
        hits = []
        for col, arr in (("bias", bi), ("scale", sc)):
            n = arr.size
            for k, v in P16.items():
                if v.size < n:
                    continue
                for st in range(0, min(v.size - n + 1, 2048)):
                    if np.allclose(v[st:st + n], arr, rtol=0, atol=0):
                        hits.append("%s %s[%d:%d]" % (col, k, st, st + n))
                        break
        print("  命中：%s" % (hits if hits else "无"))
        print("  scale前4 %s | bias前4 %s"
              % (np.round(sc[:4], 6).tolist(), np.round(bi[:4], 6).tolist()))


if __name__ == "__main__":
    main()
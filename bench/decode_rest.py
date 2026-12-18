"""解码剩余参数的真实存放形态：GN γ（stride 32 的 f16 阵列）、emb.weight 区域、末尾 48 条记录。
"""
from __future__ import annotations

import os
import struct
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


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    blob = compile_segment(mod, inames,
                           [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)], "float16")[0]
    ci = get_section(blob, ".data.ConstIO")
    P = {n: p.detach().numpy() for n, p in mod.named_parameters()}

    # ---- GN γ：stride 32 ----
    for name, base in (("n1.weight", 7648), ("n2.weight", 2696672)):
        w = P[name].reshape(-1).astype(np.float32)
        for mode in ("f16@0", "f32@0", "f16@2", "f32@16"):
            got = np.empty(w.size, np.float32)
            for i in range(w.size):
                p = base + 32 * i
                if mode == "f16@0":
                    got[i] = struct.unpack_from("<e", ci, p)[0]
                elif mode == "f32@0":
                    got[i] = struct.unpack_from("<f", ci, p)[0]
                elif mode == "f16@2":
                    got[i] = struct.unpack_from("<e", ci, p + 2)[0]
                else:
                    got[i] = struct.unpack_from("<f", ci, p + 16)[0]
            eq = int((np.float16(got) == np.float16(w)).sum())
            print("%-10s %-7s 逐值命中 %d/%d" % (name, mode, eq, w.size))
        p0 = base
        print("  块首 32 B：%s" % ci[p0:p0 + 32].hex(" "))
        print("  γ[0:3]=%s" % np.round(w[:3], 6).tolist())

    # ---- 末尾 48 条记录 ----
    print("\n[28128..28896) 48 条记录：")
    for i in range(6):
        p = 28128 + 16 * i
        a, b = struct.unpack_from("<II", ci, p)
        c, d = struct.unpack_from("<ff", ci, p + 8)
        print("  @%d off=%d magic=%#x scale=%g bias=%g" % (p, a, b, c, d))

    # ---- emb.weight：找行指纹 ----
    ew = P["emb.weight"].astype(np.float32)
    print("\nemb.weight shape %s" % (ew.shape,))
    ci16 = np.frombuffer(ci, "<f2")
    bits = ci16.view(np.uint16)
    n = bits.size
    order = np.argsort(bits, kind="stable")
    sb = bits[order]
    uq, st = np.unique(sb, return_index=True)
    en = np.append(st[1:], sb.size)
    pos = {int(u): order[s:e] for u, s, e in zip(uq, st, en)}
    for ridx in (0, 1, 2):
        row = np.float16(ew[ridx]).view(np.uint16)
        cnt = Counter(row.tolist())
        picks = sorted(range(row.size), key=lambda i: cnt[int(row[i])])[:16]
        votes = Counter()
        for i in picks:
            lst = pos.get(int(row[i]))
            if lst is None:
                continue
            q = lst - i
            q = q[(q >= 0) & (q < n)]
            for s in q:
                votes[int(s)] += 1
        print(" 行 %d 候选：%s" % (ridx, votes.most_common(4)))
        for s, hit in votes.most_common(2):
            m = min(row.size, n - s)
            eq = int((bits[s:s + m] == row[:m]).sum())
            print("    base=%d 命中 %d/%d" % (s, eq, m))


if __name__ == "__main__":
    main()
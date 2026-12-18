"""c2 = 自然序假设的验收：找副本基址 + 功能换权重跑 NPU。

python bench/c2_natural.py
"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux import zero                                        # noqa: E402
from npux.diffusion import seg_compile as SC                  # noqa: E402
from npux.diffusion.constio import (PhaseLayout, get_section,  # noqa: E402
                                        patch_conv320)
from npux.diffusion.segments import compile_segment           # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
C1_BASE = 848352
NAT = dict(rho=0, chunk_values=None, step=0)


def cmp(tag, ref, y):
    r, q = ref.reshape(-1), np.asarray(y, np.float32).reshape(-1)
    n = min(r.size, q.size)
    r, q = r[:n], q[:n]
    cos = float(r @ q / (np.linalg.norm(r) * np.linalg.norm(q) + 1e-12))
    rel = float(np.linalg.norm(r - q) / (np.linalg.norm(r) + 1e-12))
    print("%s: max|Δ|=%.4g  cos=%.6f  相对L2=%.3e"
          % (tag, float(np.abs(r - q).max()), cos, rel))


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x1 = torch.randn(1, 320, 135, 240)
    x2 = torch.randn(1, 1280)
    blob = compile_segment(mod, inames, [x1, x2], "float16")[0]
    arr = np.frombuffer(get_section(blob, ".data.ConstIO"), dtype="<f2")

    w = mod.c2.weight.detach().numpy().astype(np.float16)
    lay = PhaseLayout(320, 320, 9, base=0, **NAT)
    slots = lay.slots()
    flat = slots.reshape(-1)                     # 自然序 → 就是 0..N-1

    # 找所有副本基址：用 12 个元素做指纹
    probe = [(0, 0, 0), (5, 1, 2), (77, 300, 8), (150, 40, 4), (200, 319, 7),
             (250, 100, 3), (300, 200, 5), (319, 319, 8), (33, 33, 3), (111, 222, 6),
             (64, 128, 1), (99, 7, 0)]
    pv = np.array([w[o, k, p // 3, p % 3] for o, k, p in probe], np.float16)
    ps = np.array([slots[o, p * 320 + k] for o, k, p in probe], np.int64)
    seed = int(np.flatnonzero(arr == pv[0])[0]) if pv[0] in arr else -1
    cand = np.flatnonzero(arr == pv[0])
    bases = []
    for c in cand:
        b = int(c) - int(ps[0])
        if b < 0 or b + flat.max() >= arr.size:
            continue
        if (arr[b + ps] == pv).all():
            bases.append(b)
    print("自然序副本基址（值单位）:", [(b, b * 2) for b in bases])

    mod2 = copy.deepcopy(mod)
    perm = torch.roll(torch.arange(320), 11)
    with torch.no_grad():
        mod2.c1.weight.copy_(mod.c1.weight[perm])
        mod2.c2.weight.copy_(mod.c2.weight[perm])
    out_blob = patch_conv320(blob, mod2.c1.weight.detach().numpy(),
                             PhaseLayout(320, 320, 9, rho=160, chunk_values=460800,
                                         base=C1_BASE))
    for b in bases:
        out_blob = patch_conv320(out_blob, mod2.c2.weight.detach().numpy(),
                                 PhaseLayout(320, 320, 9, base=b * 2, **NAT))
    with torch.no_grad():
        r = mod2(x1, x2)
    r = (r if isinstance(r, torch.Tensor) else r[0]).numpy()
    rt = zero.Runtime()
    g = rt.load(out_blob)
    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, [x1, x2])}
    cmp("c1(相位)+c2(自然序) 换权重", r, list(g.run(feeds).values())[0])
    g.close()


if __name__ == "__main__":
    main()
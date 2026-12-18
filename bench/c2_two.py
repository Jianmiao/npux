"""假设 c2 = 每通道自然序，共 2 份（副本间隔 1,843,200 B）。验证这个假设。"""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux import zero                                          # noqa: E402
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import (PhaseLayout, get_section,    # noqa: E402
                                        patch_section)
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
SPAN2 = 1843200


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

    anchors = json.load(open(os.path.join(ROOT, "artifacts", "layout",
                                        "in1_res_c2_weight_chan_135x240.json"),
                             encoding="utf8"))["anchors"]

    mod2 = copy.deepcopy(mod)
    perm = torch.roll(torch.arange(320), 11)
    with torch.no_grad():
        mod2.c1.weight.copy_(mod.c1.weight[perm])
        mod2.c2.weight.copy_(mod.c2.weight[perm])

    ci = bytearray(get_section(blob, ".data.ConstIO"))
    arr = np.frombuffer(ci, dtype="<f2")
    PhaseLayout(320, 320, 9, rho=160, chunk_values=460800, base=848352).pack_into(
        ci, mod2.c1.weight.detach().numpy())
    wv = mod2.c2.weight.detach().numpy().astype(np.float16).transpose(0, 2, 3, 1).reshape(320, -1)
    for o in range(320):
        for k in (0, 1):
            b = anchors[o] + k * SPAN2
            if b + 5760 <= len(ci):
                arr[b // 2: b // 2 + 2880] = wv[o]
    out_blob = patch_section(blob, ".data.ConstIO", bytes(ci))

    with torch.no_grad():
        r = mod2(x1, x2)
    r = (r if isinstance(r, torch.Tensor) else r[0]).numpy()
    rt = zero.Runtime()
    g = rt.load(out_blob)
    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, [x1, x2])}
    cmp("c1 相位 + c2 自然序×2 副本", r, list(g.run(feeds).values())[0])
    g.close()


if __name__ == "__main__":
    main()
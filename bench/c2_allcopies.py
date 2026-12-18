"""c2：把「所有副本」都写对——每通道按 (p,k) 自然序，但基址取全部候选。

python bench/c2_allcopies.py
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
from npux import zero                                          # noqa: E402
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import (PhaseLayout, get_section,    # noqa: E402
                                        patch_section)
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def cmp(tag, ref, y):
    r, q = ref.reshape(-1), np.asarray(y, np.float32).reshape(-1)
    n = min(r.size, q.size)
    r, q = r[:n], q[:n]
    cos = float(r @ q / (np.linalg.norm(r) * np.linalg.norm(q) + 1e-12))
    rel = float(np.linalg.norm(r - q) / (np.linalg.norm(r) + 1e-12))
    print("%s: max|Δ|=%.4g  cos=%.6f  相对L2=%.3e"
          % (tag, float(np.abs(r - q).max()), cos, rel))


def c2_copy_bases(path, out=320, plane=320, planes=9):
    """每个通道的副本基址 = 候选偏移 - 自然偏移，取众数集合。"""
    d = json.load(open(path, encoding="utf8"))
    res = {}
    for o in range(out):
        m = d["chans"][str(o)]
        base_cnt = Counter()
        for pl in range(planes):
            for k in range(plane):
                v = m["%d,%d" % (pl, k)]
                lst = v if isinstance(v, list) else [v]
                for x in lst:
                    base_cnt[x - (pl * plane + k) * 2] += 1
        # 每个元素至少 95% 覆盖才算一个副本
        need = planes * plane * 0.95
        res[o] = sorted(b for b, c in base_cnt.items() if c >= need)
    return res


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x1 = torch.randn(1, 320, 135, 240)
    x2 = torch.randn(1, 1280)
    blob = compile_segment(mod, inames, [x1, x2], "float16")[0]

    bases = c2_copy_bases(os.path.join(ROOT, "artifacts", "layout",
                                      "in1_res_c2_weight_chan_135x240.json"))
    print("通道副本数分布:", Counter(len(v) for v in bases.values()).most_common())
    print("通道 0 副本基址:", bases[0][:5])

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
    d0 = json.load(open(os.path.join(ROOT, "artifacts", "layout",
                                    "in1_res_c2_weight_chan_135x240.json"), encoding="utf8"))["anchors"]
    for o in range(320):
        for b in bases[o]:
            pos = d0[o] + b
            arr[pos // 2: pos // 2 + 2880] = wv[o]
    out_blob = patch_section(blob, ".data.ConstIO", bytes(ci))

    with torch.no_grad():
        r = mod2(x1, x2)
    r = (r if isinstance(r, torch.Tensor) else r[0]).numpy()
    rt = zero.Runtime()
    g = rt.load(out_blob)
    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, [x1, x2])}
    cmp("c1 相位 + c2 全副本自然序", r, list(g.run(feeds).values())[0])
    g.close()


if __name__ == "__main__":
    main()
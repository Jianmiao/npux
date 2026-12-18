"""生成式布局的两道验收：①与 921,600 个实测槽位逐一对齐 ②功能换权重跑 NPU。

python bench/gen_check_135.py [--gen-only]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux import zero                                       # noqa: E402
from npux.diffusion import seg_compile as SC                 # noqa: E402
from npux.diffusion.constio import PhaseLayout, patch_conv320  # noqa: E402
from npux.diffusion.segments import compile_segment          # noqa: E402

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
    return cos, rel


def check_against_probe(h, w, rho=160, chunk=460800):
    p = os.path.join(ROOT, "artifacts", "layout", "in1_res_c1_weight_chan_%dx%d.json" % (h, w))
    d = json.load(open(p, encoding="utf8"))
    anchors, chans = d["anchors"], d["chans"]
    O = len(anchors)
    lay = PhaseLayout(O, 320, 9, rho=rho, chunk_values=chunk)
    slots = lay.slots()
    lo = min(anchors[o] + (chans[str(o)]["0,0"][0] if isinstance(chans[str(o)]["0,0"], list)
                           else chans[str(o)]["0,0"]) for o in range(O))
    bad = 0
    for o in range(O):
        base = anchors[o]
        row = slots[o]
        for pl in range(9):
            for k in range(320):
                v = chans[str(o)]["%d,%d" % (pl, k)]
                meas = (base + (v[0] if isinstance(v, list) else v) - lo) // 2
                if int(row[pl * 320 + k]) != meas:
                    bad += 1
    print("① 生成式 vs 实测：%d / %d 不一致" % (bad, O * 2880))
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--gen-only", action="store_true")
    a = ap.parse_args()

    ok = check_against_probe(a.h, a.w)
    if a.gen_only:
        sys.exit(0 if ok else 1)

    t0 = time.time()
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x1 = torch.randn(1, 320, a.h, a.w)
    x2 = torch.randn(1, 1280)

    mod2 = copy.deepcopy(mod)
    perm = torch.roll(torch.arange(320), 11)
    with torch.no_grad():
        mod2.c1.weight.copy_(mod.c1.weight[perm])

    blob = compile_segment(mod, inames, [x1, x2], "float16")[0]
    t1 = time.time()
    lay = PhaseLayout(320, 320, 9, rho=160, chunk_values=460800, base=848352)
    out_blob = patch_conv320(blob, mod2.c1.weight.detach().numpy(), lay)
    t2 = time.time()

    with torch.no_grad():
        r_new = mod2(x1, x2)
    r_new = (r_new if isinstance(r_new, torch.Tensor) else r_new[0]).numpy()

    rt = zero.Runtime()
    g = rt.load(out_blob)
    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, [x1, x2])}
    cos, rel = cmp("② 生成式布局换权重", r_new, list(g.run(feeds).values())[0])
    g.close()
    print("耗时：编译 %.2fs  重打 %.3fs" % (t1 - t0, t2 - t1))


if __name__ == "__main__":
    main()
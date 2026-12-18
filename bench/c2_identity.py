"""零改动对照：用相同权重按同一路径重打 c2，若结果仍不对，说明写入破坏了别的数据。"""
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
from npux.diffusion.constio import get_section, patch_section   # noqa: E402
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


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x1 = torch.randn(1, 320, 135, 240)
    x2 = torch.randn(1, 1280)
    blob = compile_segment(mod, inames, [x1, x2], "float16")[0]

    ci = bytearray(get_section(blob, ".data.ConstIO"))
    arr = np.frombuffer(ci, dtype="<f2")
    wv = mod.c2.weight.detach().numpy().astype(np.float16).transpose(0, 2, 3, 1).reshape(320, -1)
    base = 2709472 // 2
    n_changed = 0
    for o in range(320):
        b = base + o * 2880
        n_changed += int((arr[b:b + 2880] != wv[o]).sum())
        arr[b:b + 2880] = wv[o]
    print("重打（相同权重）改变的值个数: %d" % n_changed)
    out_blob = patch_section(blob, ".data.ConstIO", bytes(ci))

    with torch.no_grad():
        r = mod(x1, x2)
    r = (r if isinstance(r, torch.Tensor) else r[0]).numpy()
    rt = zero.Runtime()
    g = rt.load(blob)
    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, [x1, x2])}
    cmp("原始 blob", r, list(g.run(feeds).values())[0])
    g.close()
    g = rt.load(out_blob)
    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, [x1, x2])}
    cmp("重打后 blob", r, list(g.run(feeds).values())[0])
    g.close()


if __name__ == "__main__":
    main()
"""逐个参数回填自检：单独写入一个参数，与原 blob 比较，定位哪一项描述错了。"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section                   # noqa: E402
from npux.diffusion.layout import SegMap                         # noqa: E402
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
SEG = os.path.join(ROOT, "artifacts", "layout", "in1_res_segmap_v2_135x240.json")


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    blob = compile_segment(mod, inames,
                           [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)],
                           "float16")[0]
    ci = get_section(blob, ".data.ConstIO")
    sm = SegMap.from_json(SEG)
    P = {n: p.detach().numpy() for n, p in mod.named_parameters()}

    for name, e in sm.items.items():
        arr = bytearray(ci)
        view = arr if e.kind == "bias" else np.frombuffer(arr, dtype="<f2")
        e.pack(view, P[name])
        d = np.frombuffer(bytes(arr), np.uint8) != np.frombuffer(ci, np.uint8)
        idx = np.flatnonzero(d)
        tag = "OK" if idx.size == 0 else "差异 %d B  范围 %s" % (
            idx.size, (int(idx[0]), int(idx[-1])) if idx.size else "")
        print("%-12s %-8s %s" % (name, e.kind, tag))


if __name__ == "__main__":
    main()
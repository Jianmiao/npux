"""把 ConstIO 里所有 16B 记录表整表 dump 出来，并和真实参数向量比对。

记录格式（已确认）：u32 偏移 | u32 0x00FFFFFF | f32 scale=1.0 | f32 bias
目标：一次弄清各表装的是哪个参数，尤其 n1.weight / n2.weight（GN γ）
     与 c1.bias / emb.bias / c2.bias。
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
from npux.diffusion.constio import get_section, scan_tables      # noqa: E402
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def f32(x: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(x)))[0]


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
    print("ConstIO %d 值 / %d B" % (len(ci) // 4, len(ci)))

    params = {n: p.detach().numpy().reshape(-1).astype(np.float64)
              for n, p in mod.named_parameters()}
    print("参数：" + ", ".join("%s(%d)" % (k, v.size) for k, v in params.items()))

    tb = scan_tables(ci, 8)
    print("\n共 %d 张表，尺寸 %s" % (len(tb), [len(t) for t in tb]))
    for t in tb:
        bias = np.array([f32(e[2]) for e in t.entries], np.float64)
        off = np.array(t.offsets())
        print("\n表 @%d  %d 条  偏移 %d..%d  步长%s"
              % (t.start, len(t), off[0], off[-1],
                 np.unique(np.diff(off))[:4].tolist() if len(off) > 1 else "-"))
        hits = []
        for key, v in params.items():
            n = bias.size
            if v.size < n:
                continue
            for st in range(0, min(v.size - n + 1, 8192)):
                if np.allclose(v[st:st + n], bias, rtol=1e-6, atol=1e-9):
                    hits.append("%s[%d:%d]" % (key, st, st + n))
                    break
        print("  bias 命中：%s" % (hits if hits else "无"))
        print("  bias 前 4：%s" % np.round(bias[:4], 7).tolist())


if __name__ == "__main__":
    main()
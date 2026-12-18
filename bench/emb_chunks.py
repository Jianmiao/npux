"""拆 emb.weight 每行的 5 个 256 块，看块顺序与块内顺序。"""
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
                           [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)],
                           "float16")[0]
    ci = np.frombuffer(get_section(blob, ".data.ConstIO"), "<f2").view(np.uint16)
    w = np.float16(dict(mod.named_parameters())["emb.weight"].detach().numpy())
    wb = w.view(np.uint16)

    for row, base in ((0, 219376), (1, 220656), (2, 221936), (159, 422896),
                      (160, 14576), (161, 15856)):
        st = ci[base:base + 1280]
        chunks = st.reshape(5, 256)
        order = []
        for k in range(5):
            hit = [j for j in range(5)
                   if np.array_equal(chunks[k], wb[row][j * 256:(j + 1) * 256])]
            if not hit:
                # 允许块内还有排列：看是否 128 段对齐
                hit2 = [j for j in range(10)
                        if np.array_equal(chunks[k], wb[row][j * 128:(j + 1) * 128].repeat(1))
                        and False]
                order.append(("?", ))
            else:
                order.append(hit[0])
        print("row %-4d base=%-7d 5 个 256 块依次来自参数块 %s" % (row, base, order))

    # 块内是否自然序：取 row0 第 0 块前 8 个与原值比
    st = ci[219376:219376 + 256]
    print("row0 块0 前 8：%s" % st[:8].tolist())
    print("原 row0 前 8：%s" % wb[0][:8].tolist())


if __name__ == "__main__":
    main()
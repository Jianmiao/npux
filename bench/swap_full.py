"""整段全量换权功能对拍：weights B → 只改 ConstIO → NPU 输出 vs torch 输出。

这是 B 路线的核心验收：不重新编译，只重写常量区，NPU 必须算出与新权重一致的结​果。
"""
from __future__ import annotations

import copy
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux import zero                                             # noqa: E402
from npux.diffusion import seg_compile as SC                     # noqa: E402
from npux.diffusion.constio import get_section, patch_section     # noqa: E402
from npux.diffusion.layout import SegMap                         # noqa: E402
from npux.diffusion.segments import compile_segment              # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
SEG = os.path.join(ROOT, "artifacts", "layout", "in1_res_segmap_v2_135x240.json")


def run(blob, feeds):
    rt = zero.Runtime()
    g = rt.load(blob)
    f = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, feeds)}
    out = list(g.run(f).values())[0]
    g.close()
    return np.asarray(out, np.float32).reshape(-1)


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x1 = torch.randn(1, 320, 135, 240)
    x2 = torch.randn(1, 1280)

    t0 = time.time()
    blob = compile_segment(mod, inames, [x1, x2], "float16")[0]
    print("模板编译 %.2f s，blob %d B" % (time.time() - t0, len(blob)))

    # 权重 B：同尺度随机权重（模拟另一套 LoRA/微调权重）
    mode = sys.argv[1] if len(sys.argv) > 1 else "random"
    g = torch.Generator().manual_seed(7)
    mB = copy.deepcopy(mod)
    with torch.no_grad():
        for n, p in mB.named_parameters():
            if mode == "mild":          # 现实场景：整套权重小幅变化（LoRA 合并量级）
                p.mul_(1.02)
                p.add_(torch.randn(p.shape, generator=g) * 0.01 * float(p.std()))
            else:
                std = float(p.std())
                p.copy_(torch.randn(p.shape, generator=g) * std + float(p.mean()))
    mB.eval()
    print("换权模式：%s" % mode)

    with torch.no_grad():
        y_ref = mB(x1, x2)
    if isinstance(y_ref, tuple):
        y_ref = y_ref[0]
    y_ref = y_ref.numpy().reshape(-1)

    sm = SegMap.from_json(SEG)
    t1 = time.time()
    ci = get_section(blob, ".data.ConstIO")
    buf = bytearray(ci)
    wrote = sm.pack(buf, {n: p.detach().numpy() for n, p in mB.named_parameters()})
    blob2 = patch_section(blob, ".data.ConstIO", bytes(buf))
    print("换权耗时 %.3f s，写入 %s B" % (time.time() - t1, sum(wrote.values())))
    print("blob 长度变化：%d → %d" % (len(blob), len(blob2)))

    y = run(blob2, [x1, x2])
    n = min(y.size, y_ref.size)
    y, y_ref = y[:n], y_ref[:n]
    cos = float(y @ y_ref / (np.linalg.norm(y) * np.linalg.norm(y_ref) + 1e-12))
    rel = float(np.linalg.norm(y - y_ref) / (np.linalg.norm(y_ref) + 1e-12))
    print("输出 %d 值  cos=%.7f  相对L2=%.4e  max|Δ|=%.4g"
          % (n, cos, rel, float(np.abs(y - y_ref).max())))
    print("结论：%s" % ("换权功能等价 ✓" if cos > 0.9999 else "未达等价 ✗"))


if __name__ == "__main__":
    main()
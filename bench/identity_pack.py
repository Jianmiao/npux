"""决定性实验：ConstIO 里 c1 的权重改成「纯自然序」，看内核是否还接受。

成立的话，B 路线就不需要复刻厂商的挪位规则，自建 ConstIO 直接顺序摆放即可。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux import zero                                    # noqa: E402
from npux.diffusion import constio as C                  # noqa: E402
from npux.diffusion import seg_compile as SC              # noqa: E402
from npux.diffusion.segments import compile_segment       # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x1 = torch.randn(1, 320, a.h, a.w)
    x2 = torch.randn(1, 1280)

    w = mod.c1.weight.detach()
    base = w.clone()
    perm = torch.roll(torch.arange(320), 11)
    new = base[perm].contiguous()

    blob = compile_segment(mod, inames, [x1, x2], "float16")[0]
    ci = bytearray(C.get_section(blob, ".data.ConstIO"))

    lay_path = os.path.join(ROOT, "artifacts", "layout",
                            "in1_res_c1_weight_chan_%dx%d.json" % (a.h, a.w))
    if not os.path.exists(lay_path):
        raise SystemExit("缺 %s，先跑 probe_all_channels" % lay_path)
    lay = C.PerChanLayout.from_json(lay_path)
    lo = min(lay.anchors)
    n = base.numel()
    region = bytes(ci[lo:lo + 2 * n])

    # 区域是否恰好只含 c1 的值（多重集比较）
    reg = np.frombuffer(region, dtype="<f2")
    src = np.sort(base.numpy().astype(np.float16).reshape(-1))
    same_multiset = np.array_equal(np.sort(reg), src)
    print("c1 区域 [%d,%d) 与权重多重集一致: %s" % (lo, lo + 2 * n, same_multiset))

    # 自然序写入
    ci[lo:lo + 2 * n] = new.numpy().astype(np.float16).tobytes()
    patched = C.patch_section(blob, ".data.ConstIO", bytes(ci))

    with torch.no_grad():
        r = mod(x1, x2)
    build_ref = (r if isinstance(r, torch.Tensor) else r[0]).numpy()

    mod.c1.weight.data = new
    with torch.no_grad():
        r2 = mod(x1, x2)
    ref_new = (r2 if isinstance(r2, torch.Tensor) else r2[0]).numpy()
    mod.c1.weight.data = base

    def cmp(tag, ref, y):
        r_, q_ = ref.reshape(-1), np.asarray(y, np.float32).reshape(-1)
        m = min(r_.size, q_.size)
        r_, q_ = r_[:m], q_[:m]
        print("%s: max|Δ|=%.4g  cos=%.6f  相对L2=%.3e"
              % (tag, float(np.abs(r_ - q_).max()),
                 float(r_ @ q_ / (np.linalg.norm(r_) * np.linalg.norm(q_) + 1e-12)),
                 float(np.linalg.norm(r_ - q_) / (np.linalg.norm(r_) + 1e-12))))

    rt = zero.Runtime()
    g = rt.load(patched)
    feeds = {p.name: x.numpy().astype(np.float32) for p, x in zip(g.inputs, [x1, x2])}
    cmp("自然序写入（应等于 torch 新权重）", ref_new, list(g.run(feeds).values())[0])
    g.close()
    print("（对照：原始 blob 与 torch 原权重应为 %.3e 量级）" % 5e-4)
    del build_ref


if __name__ == "__main__":
    main()
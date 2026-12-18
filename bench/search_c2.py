"""c2 布局参数搜索：rho × chunk × (是否相位) 全扫，报告最佳命中率。"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                 # noqa: E402
from npux.diffusion.constio import PhaseLayout, get_section  # noqa: E402
from npux.diffusion.segments import compile_segment          # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
H, W = 135, 240

with safe_open(CKPT, framework="pt") as f:
    seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
    mod, inames = SC.build(f, seg, None, torch.float32)
mod.eval()
torch.manual_seed(0)
blob = compile_segment(mod, inames, [torch.randn(1, 320, H, W), torch.randn(1, 1280)], "float16")[0]
arr = np.frombuffer(get_section(blob, ".data.ConstIO"), dtype="<f2")

w = mod.c2.weight.detach().numpy().astype(np.float16)
O, I = 320, 320
rng = np.random.default_rng(1)
os_ = np.concatenate([[0], rng.integers(0, O, 255)])
ps = np.concatenate([[0], rng.integers(0, 9, 255)])
ks = np.concatenate([[0], rng.integers(0, I, 255)])
vals = w[os_, ks, ps // 3, ps % 3]

cand = np.flatnonzero(arr == w[0, 0, 0, 0])
print("种子出现 %d 次，候选基址 %d 个" % (cand.size, cand.size))

best = []
for chunk in (460800, 921600, 230400, 307200):
    for rho in range(320):
        lay = PhaseLayout(O, I, 9, rho=rho, chunk_values=chunk)
        slots = lay.slots()
        rel = slots[os_, ps * I + ks]
        rel0 = int(slots[0, 0])
        base = cand - rel0
        ok = base >= 0
        base = base[ok]
        base = base[base + int(slots.max()) < arr.size]
        if not base.size:
            continue
        sub = arr[base[:, None] + rel[None, :]]
        m = (sub == vals[None, :]).sum(1)
        j = int(m.argmax())
        best.append((int(m[j]), chunk, rho, int(base[j])))

best.sort(reverse=True)
for b in best[:8]:
    print("命中 %d/256  chunk=%d rho=%d base=%d(%d B)" % (b[0], b[1], b[2], b[3], b[3] * 2))
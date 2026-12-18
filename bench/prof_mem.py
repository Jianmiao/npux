"""定位 in4_tr 内存峰值：分阶段打印 RSS。"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, r"E:\Intel NPU推理后端自建")
import bench.memguard  # noqa: F401
import psutil
import torch
from safetensors import safe_open

from npux.diffusion import seg_compile as SC
from bench.learn_seg import CKPT, compile_tpl, inputs_for

P = psutil.Process()


def mem(tag):
    print("  [%-22s] RSS %6.0f MB" % (tag, P.memory_info().rss / 2 ** 20), flush=True)


mem("start")
with safe_open(CKPT, framework="pt") as f:
    seg = next(s for s in SC.scan(f) if s[0] == "in4_tr")
    mem("scan")
    mod, inames = SC.build(f, seg, None, torch.float32)
    mem("build f32")
    n = sum(p.numel() for p in mod.parameters())
    print("   参数 %d 个，元素 %.1f M" % (len(list(mod.parameters())), n / 1e6), flush=True)
    xs = inputs_for(mod, inames, 135, 240)
    mem("inputs")
    blob = compile_tpl(mod, inames, xs)
    mem("compile")
    print("   blob %.1f MB" % (len(blob) / 2 ** 20), flush=True)
    from npux.diffusion.constio import get_section
    ci = get_section(blob, ".data.ConstIO")
    mem("constio")
    print("   ConstIO %.1f MB" % (len(ci) / 2 ** 20), flush=True)
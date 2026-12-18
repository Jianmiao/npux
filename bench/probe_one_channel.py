"""单通道直探：给指定 out 通道塞唯一值，读出它在 ConstIO 里的全部落点。

用来判断「布局是否只依赖 o%80」在真尺寸下是否还成立。
python bench/probe_one_channel.py --ch 0 80 160 240
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import constio as C               # noqa: E402
from npux.diffusion import seg_compile as SC           # noqa: E402
from npux.diffusion.segments import compile_segment    # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def vals_for(n):
    v = []
    for base, step in ((1024.0, 1.0), (2048.0, 2.0), (4096.0, 4.0)):
        for i in range(1024):
            v.append(base + i * step)
    return v[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ch", type=int, nargs="+", default=[0, 80, 160, 240])
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    x = [torch.randn(1, 320, a.h, a.w), torch.randn(1, 1280)]
    base = mod.c1.weight.detach().clone()

    lay_path = os.path.join(ROOT, "artifacts", "layout", "in1_res_c1_weight_%dx%d.json" % (a.h, a.w))
    d = json.load(open(lay_path, encoding="utf8"))
    anchors = d["anchors"]
    ok = [v for v in anchors if v is not None]
    lo = max(0, min(ok) - 4096)
    hi = max(ok) + 16384

    vals = vals_for(9 * 320)
    maps = {}
    for ch in a.ch:
        out = base.clone()
        idx = 0
        for p in range(9):
            kh, kw = divmod(p, 3)
            for k in range(320):
                out[ch, k, kh, kw] = vals[idx]
                idx += 1
        mod.c1.weight.data = out
        ci = C.get_section(compile_segment(mod, inames, x, "float16")[0], ".data.ConstIO")
        mod.c1.weight.data = base
        end = min(len(ci), hi)
        arr = np.frombuffer(ci, dtype=np.uint16, offset=lo, count=(end - lo) // 2)
        key = {}
        idx = 0
        for p in range(9):
            for k in range(320):
                key[np.float16(vals[idx]).tobytes()] = "%d,%d" % (p, k)
                idx += 1
        rel = {}
        for i in range(len(arr)):
            hit = key.get(arr[i:i + 1].tobytes())
            if hit is not None:
                rel.setdefault(hit, []).append((lo - anchors[ch]) + i * 2)
        maps[ch] = rel
        print("ch=%-3d anchor=%-8d 命中 key %d/2880  落点数 %d"
              % (ch, anchors[ch], len(rel), sum(len(v) for v in rel.values())), flush=True)

    cpath = os.path.join(ROOT, "artifacts", "layout",
                         "in1_res_c1_chan_%dx%d.json" % (a.h, a.w))
    old = json.load(open(cpath, encoding="utf8")) if os.path.exists(cpath) else {}
    old.update({str(k): v for k, v in maps.items()})
    json.dump(old, open(cpath, "w", encoding="utf8"), ensure_ascii=False)

    # 与已知模板比对（用 A=ch0、B=ch80 的实测映射）
    cpath = os.path.join(ROOT, "artifacts", "layout", "in1_res_c1_chan_%dx%d.json" % (a.h, a.w))
    tpls = {}
    if os.path.exists(cpath):
        ref = json.load(open(cpath, encoding="utf8"))
        for k in ("0", "80", "160", "240"):
            if k in ref:
                tpls["ch" + k] = ref[k]
    if not tpls:
        tpls["rel0"] = d["rel"]["0"]
    for ch in a.ch:
        row = []
        for tag, tpl in tpls.items():
            same = diffn = 0
            for key, v in maps[ch].items():
                t = tpl.get(key)
                if t is None:
                    continue
                ts = set(t if isinstance(t, list) else [t])
                if ts == set(v):
                    same += 1
                else:
                    diffn += 1
            row.append("%s: 同 %d 差 %d" % (tag, same, diffn))
        print("ch=%-3d (块%d) %s" % (ch, ch // 80, " | ".join(row)))


if __name__ == "__main__":
    main()
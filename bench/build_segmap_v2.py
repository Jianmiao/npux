"""组装 in1_res 的完整 SegMap v2：10 个参数全部有落点。

数据来源：
  c1.weight  → automap(phase) 结果已固化常量（rho=160, base=424176）
  c2.weight  → grouped（两组 + 2 副本）
  n1/n2.weight(γ) → artifacts/layout/delta_*_f16.json（逐元素字节位置）
  *bias → artifacts/layout/bits_*.json（记录位置；元素 0 用剩余记录补）
  emb.weight → rowrot（base=14576 值，rho=160，行距 1280）

用法：python bench/build_segmap_v2.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                             # noqa: E402
from npux.diffusion.constio import get_section                           # noqa: E402
from npux.diffusion.layout import (BiasTable, GroupedConv, PhaseConv,     # noqa: E402
                                       RowRotLinear, SegMap, SlotVec)
from npux.diffusion.segments import compile_segment                      # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LAY = os.path.join(ROOT, "artifacts", "layout")


def load(name):
    return json.load(open(os.path.join(LAY, name), encoding="utf8"))


def bias_recs(param, bits_name, n_expect):
    m = load(bits_name)
    per = {}
    for k, (st, en) in m.items():
        rec = (st // 16) * 16
        per.setdefault(int(k), []).append(rec)
    allrecs = sorted({r for v in per.values() for r in v})
    used = set(allrecs)
    # 剩下没被分配到的记录 → 元素 0（元素 0 没被任何位轮扰动过）
    return per, allrecs


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    xs = [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)]
    blob = compile_segment(mod, inames, xs, "float16")[0]
    ci = get_section(blob, ".data.ConstIO")
    print("ConstIO %d B" % len(ci))

    items = {}
    items["c1.weight"] = PhaseConv(320, 320, 9, 160, 460800, 424176)
    items["c2.weight"] = GroupedConv(320, 320, 9,
                                     [{"ch0": 0, "n": 160, "base": 1354736},
                                      {"ch0": 160, "n": 160, "base": 2740976}],
                                     [462080, 924160])

    for nm, js in (("n1.weight", "delta_n1_weight_f16.json"),
                   ("n2.weight", "delta_n2_weight_f16.json")):
        m = load(js)
        pos = [int(m[str(i)]) for i in range(320)]
        items[nm] = SlotVec(pos)
        print("%-10s slotvec 320 槽，首 %d 末 %d" % (nm, pos[0], pos[-1]))

    # bias 表：显式声明每张表的起点/条数/对应元素区间，按值匹配定序
    BIAS = {
        "n1.bias": [(2528, 320, 0)],
        "n2.bias": [(2691552, 320, 0)],
        "emb.bias": [(17888, 320, 0)],
        "c1.bias": [(23008, 320, 0)],
        "c2.bias": [(2706912 + k * 924160, 160, (k // 3) * 160) for k in range(6)],
    }
    P = {n: p.detach().numpy().reshape(-1) for n, p in mod.named_parameters()}
    for nm, spans in BIAS.items():
        b16 = np.float16(P[nm]).astype(np.float32)
        recs = [None] * len(b16)
        for start, cnt, off in spans:
            stored = np.array([np.frombuffer(ci, "<f4", 4, start + i * 16 + 12)[0]
                               for i in range(cnt)])
            used = set()
            for e in range(cnt):
                i = off + e
                cand = [k for k in range(cnt)
                        if k not in used and stored[k] == b16[i]]
                if not cand:
                    cand = [k for k in range(cnt) if k not in used]
                recs[i] = start + cand[0] * 16
                used.add(cand[0])
        ok = sum(1 for i, r in enumerate(recs)
                 if np.frombuffer(ci, "<f4", 4, r + 12)[0] == b16[i])
        items[nm] = BiasTable(recs[0], len(recs), recs=recs)
        print("%-10s 记录 %d 条（%d 张表），值校验 %d/%d"
              % (nm, len(recs), len(spans), ok, len(b16)))

    items["emb.weight"] = PhaseConv(320, 1280, 1, 160, 204800, 14576)
    print("emb.weight phase(rho=160, chunk=204800, base=14576)")

    sm = SegMap("in1_res", 135, 240, items)
    dst = os.path.join(LAY, "in1_res_segmap_v2_135x240.json")
    sm.to_json(dst)
    print("已写", dst)

    # 立即做一次「原权重回填自检」：把当前权重写回，应与原 blob 完全一致
    ci2 = bytearray(ci)
    sm.pack(ci2, {n: p.detach().numpy() for n, p in mod.named_parameters()})
    same = bytes(ci2) == ci
    d = np.frombuffer(bytes(ci2), np.uint8) != np.frombuffer(ci, np.uint8)
    print("原权重回填：完全一致 = %s，差异 %d B" % (same, int(d.sum())))
    if not same:
        idx = np.flatnonzero(d)
        print("  差异范围 %d..%d" % (idx[0], idx[-1]))


if __name__ == "__main__":
    main()
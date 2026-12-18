"""修复 out.conv.bias / in7_res.c2.bias 被误判为 slotvec 的布局条目。

背景：learn_seg 的 find_bias_recs 按「整值计数」匹配，遇到多副本或跨参数共享同值
记录时会返回 None，随后 1D 兜底把参数误标为 slotvec（落点正好压在 bias 记录的
高 2 字节上），导致回填 6 B / 2545 B 差异，且任意新权重语义错误。

本脚本为这两个已实测清楚的段写入正确的 BiasTable 描述，并立刻做逐字节回填校验。
用法：python bench/fix_bias_tables.py [--write]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC          # noqa: E402
from npux.diffusion import swap                       # noqa: E402
from npux.diffusion.constio import get_section        # noqa: E402
from npux.diffusion.layout import SegMap              # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def out_conv_bias_recs(ci, n, copies=7):
    """out.conv.bias：7 个副本，每副本 n 条连续 16 B 记录，副本间距 29184 B。"""
    stride = 29184
    return [k * stride + i * 16 for k in range(copies) for i in range(n)]


def in7_c2_bias_recs(ci):
    """in7_res.c2.bias：10 个 128 记录块，块内存基址递减，块内 64 值分两段并带 1 槽偏移。

    内存块 (记录起始字节): 42126304(B=1152), 42423264(1024), ..., 44798944(0)；
    每块内 128 条记录的值顺序为：
      [B+64..B+95](32), [B+127](1), [B+96..B+126](31),
      [B..B+31](32),  [B+63](1),  [B+32..B+62](31)
    """
    starts = [42126304, 42423264, 42720224, 43017184, 43314144,
              43611104, 43908064, 44205024, 44501984, 44798944]
    n = 1280
    recs = [None] * n
    for bi, st in enumerate(starts):
        B = (9 - bi) * 128
        order = (list(range(B + 64, B + 96)) + [B + 127] +
                 list(range(B + 96, B + 127)) +
                 list(range(B, B + 32)) + [B + 63] +
                 list(range(B + 32, B + 63)))
        assert len(order) == 128
        for k, idx in enumerate(order):
            recs[idx] = st + 16 * k
    assert all(r is not None for r in recs)
    return recs


def patch_item(seg, name, new_item):
    lay = os.path.join(ROOT, "artifacts", "layout")
    dst = os.path.join(lay, "%s_segmap_136x240.json" % seg)
    raw = json.load(open(dst, encoding="utf8"))
    old = raw["params"][name]
    raw["params"][name] = new_item
    return dst, raw, old


def check(seg, sm, ci, P):
    ci1 = swap.repack_constio(ci, sm, P)
    dif = int((np.frombuffer(ci, np.uint8) != np.frombuffer(ci1, np.uint8)).sum())
    return dif


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    lay = os.path.join(ROOT, "artifacts", "layout")
    tpl = os.path.join(ROOT, "artifacts", "blobs", "136x240_tpl")
    with safe_open(CKPT, framework="pt") as f:
        scans = {s[0]: s for s in SC.scan(f)}
        mods = {}
        for seg in ("out", "in7_res"):
            mods[seg] = SC.build(f, scans[seg], None, torch.float32)[0]
    fixed = {}

    # out.conv.bias
    seg = "out"
    ci = get_section(open(os.path.join(tpl, seg + ".blob"), "rb").read(), ".data.ConstIO")
    P = {k: v.detach().numpy() for k, v in mods[seg].named_parameters()}
    n = int(P["conv.bias"].size)
    recs = out_conv_bias_recs(ci, n)
    # 验证记录值全部等于 f32(f16(bias))
    b16 = P["conv.bias"].astype(np.float16).astype(np.float32)
    for k in range(7):
        for i in range(n):
            v = float(np.frombuffer(ci, "<f4", 1, recs[k * n + i] + 12)[0])
            assert v == float(b16[i]), (seg, k, i, v, b16[i])
    item = {"kind": "bias", "start": recs[0], "n": n,
            "scale_index": None, "bias_index": [i for _ in range(7) for i in range(n)],
            "recs": recs}
    dst, raw, old = patch_item(seg, "conv.bias", item)
    fixed[seg] = (dst, raw, old, ci, P)

    # in7_res.c2.bias
    seg = "in7_res"
    ci = get_section(open(os.path.join(tpl, seg + ".blob"), "rb").read(), ".data.ConstIO")
    P = {k: v.detach().numpy() for k, v in mods[seg].named_parameters()}
    n = int(P["c2.bias"].size)
    recs = in7_c2_bias_recs(ci)
    b16 = P["c2.bias"].astype(np.float16).astype(np.float32)
    bad = 0
    for i in range(n):
        v = float(np.frombuffer(ci, "<f4", 1, recs[i] + 12)[0])
        if v != float(b16[i]):
            bad += 1
    print("[in7_res] c2.bias recs 结构匹配 bad=%d / %d" % (bad, n))
    item = {"kind": "bias", "start": recs[0], "n": n,
            "scale_index": None, "bias_index": None, "recs": recs}
    dst, raw, old = patch_item(seg, "c2.bias", item)
    fixed[seg] = (dst, raw, old, ci, P)

    # 逐段验证
    allok = True
    for seg, (dst, raw, old, ci, P) in fixed.items():
        # 用临时 dict 覆盖：直接构造对象
        from npux.diffusion.layout import _KINDS
        items = {k: _KINDS[v["kind"]].from_dict(v) for k, v in raw["params"].items()}
        sm2 = SegMap(seg, raw["h"], raw["w"], items)
        dif = check(seg, sm2, ci, P)
        print("[%s] 回填差异 %d B" % (seg, dif))
        allok &= (dif == 0)
        if a.write and dif == 0:
            bak = dst + ".pre_biasfix.bak"
            if not os.path.exists(bak):
                shutil.copy2(dst, bak)
            json.dump(raw, open(dst, "w", encoding="utf8"), ensure_ascii=False, indent=1)
            print("   已写回 %s" % dst)
    sys.exit(0 if allok else 2)


if __name__ == "__main__":
    main()
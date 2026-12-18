"""B4 免编译换权核心：模板 blob + SegMap + 新权重 → 可直接 load 的新 blob（0 次编译）。

用法（单段）：
    tpl = open("artifacts/blobs/136x240_tpl/<seg>.blob", "rb").read()
    sm = SegMap.from_json("artifacts/layout/<seg>_segmap_136x240.json")
    blob2 = swap_weights(tpl, sm, {name: weight, ...})

模板 ConstIO 里的原权重之外区域（填充/其它常量）逐字节不动；
sm.items 覆盖模板 ConstIO 的全部权重字节（B3 回填 0 B 的意义）。
"""
from __future__ import annotations

import numpy as np

from .constio import get_section, patch_section
from .layout import SegMap


def _np(w):
    if hasattr(w, "detach"):
        return w.detach().cpu().numpy()
    return np.asarray(w)


def repack_constio(ci0: bytes, sm: SegMap, params: dict) -> bytes:
    """用 SegMap 把 params 打包进 ConstIO 的字节副本（模板 ci0 不变）。"""
    buf = bytearray(ci0)
    arr = np.frombuffer(buf, dtype="<f2")
    unknown = [k for k in params if k not in sm.items]
    if unknown:
        raise KeyError("SegMap 里没有这些参数: %s" % unknown)
    for name, e in sm.items.items():
        if name not in params:
            continue
        w = _np(params[name])
        if e.kind in ("bias", "phasevec"):
            e.pack(buf, w)
        else:
            e.pack(arr, w)
    return bytes(buf)


def swap_weights(tpl_blob: bytes, sm: SegMap, params: dict) -> bytes:
    """模板 blob + 新权重 → 新 blob（ConstIO 原位替换，其余段不动）。"""
    ci0 = get_section(tpl_blob, ".data.ConstIO")
    ci1 = repack_constio(ci0, sm, params)
    return patch_section(tpl_blob, ".data.ConstIO", ci1)
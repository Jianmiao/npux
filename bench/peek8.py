"""把 8x8 的 in1_res.json 还原成槽位表，测试同一生成公式是否能拟合（搜索 rot / chunk）。"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(ROOT, "artifacts", "layout", "in1_res.json")
d = json.load(open(p, encoding="utf8"))
print("keys:", list(d.keys()))
print("exact_maps type:", type(d["exact_maps"]), "len:", len(d["exact_maps"]))
if isinstance(d["exact_maps"], dict):
    ks = list(d["exact_maps"].keys())
    print("exact_maps keys[:6]:", ks[:6])
    v0 = d["exact_maps"][ks[0]]
    print("first value type/len:", type(v0), len(v0) if hasattr(v0, "__len__") else v0)
    if isinstance(v0, dict):
        print("  sub keys[:6]:", list(v0.keys())[:6])
        print("  sample:", list(v0.items())[:4])
print("exact0:", str(d.get("exact0"))[:200])
print("plane_start:", str(d.get("plane_start"))[:200])
print("anchors[:6]:", d["anchors"][:6])
print("groups strides:", list(d["groups"].keys()), {k: len(v) for k, v in d["groups"].items()})
print("rel strides:", list(d["rel"].keys()))
for k, v in d["rel"].items():
    print(" stride", k, "inner keys:", list(v.keys()), "n rel:", len(v["rel"]))
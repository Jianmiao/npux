"""SDXL 旧动态索引 → 通用 manifest 适配器测试（不依赖大 checkpoint）。"""
from __future__ import annotations

import json
import os

from npux.dynamic.manifest import load_manifest
from npux.dynamic.sdxl_adapter import (
    ckpt_weight_map, legacy_index_to_manifest, write_legacy_sdxl_manifest)


def _synthetic_index(tmp_path):
    base = os.path.join(str(tmp_path), "idx")
    os.makedirs(base)
    for nm in ("conv_in.blob", "in4_tr.blob", "in5_tr.blob"):
        with open(os.path.join(base, nm), "wb") as f:
            f.write(b"blob")
    idx = {
        "latent": [136, 240],
        "dtype": "float16",
        "align": 256,
        "total_bytes": 4096,
        "total_blob_bytes": 12,
        "segments": [
            {
                "name": "conv_in", "kind": "conv_in", "inames": ["x"],
                "blob": "conv_in.blob", "blob_bytes": 4,
                "weights": [
                    {"name": "weight", "shape": [320, 4, 3, 3], "offset": 0, "nbytes": 23040},
                    {"name": "bias", "shape": [320], "offset": 23040, "nbytes": 640},
                ],
            },
            {
                "name": "in4_tr", "kind": "tr", "inames": ["x", "ctx"],
                "blob": "in4_tr.blob", "blob_bytes": 4,
                "weights": [
                    {"name": "norm.weight", "shape": [1280], "offset": 23680, "nbytes": 2560},
                ],
            },
            {
                "name": "in5_tr", "kind": "tr", "inames": ["x", "ctx"],
                "blob": "in5_tr.blob", "blob_bytes": 4,
                "weights": [
                    {"name": "norm.weight", "shape": [1280], "offset": 26240, "nbytes": 2560},
                ],
            },
        ],
    }
    p = os.path.join(base, "index.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(idx, f)
    return p, base


def test_legacy_index_to_generic_manifest(tmp_path):
    index_path, base = _synthetic_index(tmp_path)
    out_path = os.path.join(base, "manifest.json")
    m = write_legacy_sdxl_manifest(index_path, out_path, ckpt_path=None)
    assert m["manifest_version"] == 1
    assert m["pool"] is None
    assert m["pool_bytes"] == 4096
    assert m["source"]["format"] == "sdxl_legacy_index"
    assert m["source"]["spatial_transpose_3x3"] is True
    assert [s["name"] for s in m["segments"]] == ["conv_in", "in4_tr", "in5_tr"]
    by = {s["name"]: s for s in m["segments"]}
    assert by["conv_in"]["lazy"] is False
    assert by["in4_tr"]["lazy"] is True and by["in5_tr"]["lazy"] is True
    w0 = by["conv_in"]["weights"][0]
    assert w0["name"] == "conv_in/weight"
    assert w0["input"] == "weight"
    assert w0["shape"] == [320, 4, 3, 3]
    assert w0["offset"] == 0 and w0["nbytes"] == 23040
    assert w0["ckpt"] is None
    assert by["in4_tr"]["weights"][0]["name"] == "in4_tr/norm.weight"
    assert by["in4_tr"]["inputs"][1]["name"] == "ctx"
    loaded = load_manifest(out_path)
    assert loaded["segments"][0]["blob"] == "conv_in.blob"


def test_legacy_manifest_weight_ckpt_map_and_roundtrip(tmp_path):
    index_path, _ = _synthetic_index(tmp_path)
    m = legacy_index_to_manifest(index_path, ckpt_path=None)
    # 手工塞入一个 ckpt 键，验证导出表
    m["segments"][0]["weights"][0]["ckpt"] = "model.diffusion_model.input_blocks.0.0.weight"
    cm = ckpt_weight_map(m)
    assert list(cm) == ["model.diffusion_model.input_blocks.0.0.weight"]
    rec = cm["model.diffusion_model.input_blocks.0.0.weight"]
    assert rec["segment"] == "conv_in" and rec["name"] == "conv_in/weight"
    assert rec["offset"] == 0 and rec["shape"] == [320, 4, 3, 3]
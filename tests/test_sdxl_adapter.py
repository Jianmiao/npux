"""SDXL 旧动态索引 → 通用 manifest 适配器测试（不依赖大 checkpoint）。"""
from __future__ import annotations

import json
import os

from npux.dynamic.manifest import load_manifest
from npux.dynamic.sdxl_adapter import (
    ckpt_weight_map, legacy_index_to_manifest, write_legacy_sdxl_manifest,
    write_legacy_sdxl_pack)
from npux.dynamic.sdxl_thin import SDXLSegmentExecutor, SDXLThinRuntime
from npux.dynamic.segment_graph import SegmentGraph
from npux.dynamic.weightpack import WeightPack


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


def _dag_index(tmp_path):
    """带 skip/up3/out 的最小 SDXL 拓扑索引。"""
    base = os.path.join(str(tmp_path), "dag_idx")
    os.makedirs(base)
    specs = [
        ("conv_in", "conv_in", ["x"]),
        ("in1_res", "res", ["x", "emb"]),
        ("in2_down", "down", ["x"]),
        ("mid", "mid", ["x", "emb", "ctx"]),
        ("out0", "up", ["x", "skip", "emb", "ctx"]),
        ("out1", "up3", ["x", "skip0", "skip1", "emb", "ctx"]),
        ("out", "out", ["x"]),
    ]
    segments = []
    off = 0
    for i, (name, kind, inames) in enumerate(specs):
        blob = f"{name}.blob"
        with open(os.path.join(base, blob), "wb") as f:
            f.write(b"blob")
        nbytes = 16
        segments.append({
            "name": name, "kind": kind, "inames": inames,
            "blob": blob, "blob_bytes": 4,
            "weights": [
                {"name": "weight", "shape": [4], "offset": off, "nbytes": nbytes},
            ],
        })
        off += nbytes
    idx = {
        "latent": [136, 240],
        "dtype": "float16",
        "align": 256,
        "total_bytes": 4096,
        "total_blob_bytes": 28,
        "segments": segments,
    }
    p = os.path.join(base, "index.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(idx, f)
    return p, base


def test_legacy_manifest_builds_valid_segment_dag(tmp_path):
    index_path, _ = _dag_index(tmp_path)
    m = legacy_index_to_manifest(index_path)
    g = SegmentGraph.from_manifest(m)
    assert g.inputs == ["x", "emb", "ctx"]
    assert g.outputs == ["out"]
    assert g.topo_order == ["conv_in", "in1_res", "in2_down", "mid",
                            "out0", "out1", "out"]
    skip_order = m["source"]["graph"]["skip_order"]
    assert skip_order == ["conv_in_out", "in1_res_out", "in2_down_out"]
    by = {s["name"]: s for s in m["segments"]}
    assert [(x["name"], x["port"]) for x in by["out0"]["inputs"]] == [
        ("mid_out", "x"), ("in2_down_out", "skip"), ("emb", "emb"), ("ctx", "ctx"),
    ]
    assert [(x["name"], x["port"]) for x in by["out1"]["inputs"]] == [
        ("out0_out", "x"), ("in1_res_out", "skip0"),
        ("conv_in_out", "skip1"), ("emb", "emb"), ("ctx", "ctx"),
    ]
    assert by["out"]["outputs"][0]["name"] == "out"
    assert by["out1"]["outputs"][0]["name"] == "out1_out"


def test_legacy_pack_build_and_graph(tmp_path):
    index_path, _ = _dag_index(tmp_path)
    out_dir = os.path.join(str(tmp_path), "pack_out")
    pack = write_legacy_sdxl_pack(index_path, out_dir, log=lambda _m: None)
    assert isinstance(pack, WeightPack)
    assert pack.runtime_filled is True
    info = pack.validate()
    assert info["segments"] == 7 and info["runtime_filled"] is True
    assert pack.pool_path is None
    g = SegmentGraph.from_pack(pack)
    assert g.outputs == ["out"] and len(g.seg_order) == 7
    for seg in pack.segments:
        assert seg["blob"].startswith("blobs/")
        assert os.path.isfile(os.path.join(out_dir, seg["blob"]))
    m = load_manifest(os.path.join(out_dir, "manifest.json"))
    assert m["segments"][0]["blob"].startswith("blobs/")


class _FakeLegacyRuntime:
    def __init__(self):
        self.calls = []

    def call(self, name, **kw):
        import numpy as np
        self.calls.append((name, {k: np.asarray(v).copy() for k, v in kw.items()}))
        x = kw["x"]
        if name == "conv_in":
            return x * 2
        if name == "in1_res":
            return x + kw["emb"]
        if name == "in2_down":
            return x + 3
        if name == "mid":
            return x + kw["emb"] + kw["ctx"]
        if name == "out0":
            return x + kw["skip"]
        if name == "out1":
            return x + kw["skip0"] * 10 + kw["skip1"] * 100
        if name == "out":
            return x + 1000
        raise KeyError(name)


def test_sdxl_thin_runtime_full_and_prefix(tmp_path):
    import numpy as np
    index_path, _ = _dag_index(tmp_path)
    m = legacy_index_to_manifest(index_path)
    rt = _FakeLegacyRuntime()
    thin = SDXLThinRuntime(manifest=m, runtime=rt)
    assert thin.inputs == ["x", "emb", "ctx"]
    assert thin.outputs == ["out"]
    rec = []
    out = thin.run(np.array([1.0]), 0.0, np.array([4.0]), emb=np.array([2.0]),
                   record=rec)
    assert out.tolist() == [1260.0]
    assert [c["segment"] for c in rec] == [
        "conv_in", "in1_res", "in2_down", "mid", "out0", "out1", "out"]
    # up3 段的 skip0/skip1 必须按旧运行时端口名传回 fake runtime
    out1_call = dict(rt.calls[-2][1])
    assert set(out1_call) == {"x", "skip0", "skip1", "emb", "ctx"}
    assert out1_call["skip0"].tolist() == [4.0]
    assert out1_call["skip1"].tolist() == [2.0]

    rt.calls.clear()
    h, remaining = thin.run_prefix(
        np.array([1.0]), np.array([4.0]), emb=np.array([2.0]), stop_after="mid")
    assert h.tolist() == [13.0]
    assert [a.tolist() for a in remaining] == [[2.0], [4.0], [7.0]]

    rt.calls.clear()
    h, remaining = thin.run_prefix(
        np.array([1.0]), np.array([4.0]), emb=np.array([2.0]), stop_after="out0")
    assert h.tolist() == [20.0]
    # out0 已消费最新 skip（7），剩余按早期→晚期排列，GPU pop 得到 4 对应 out1.skip0
    assert [a.tolist() for a in remaining] == [[2.0], [4.0]]


class _FakeModelRuntime:
    """模拟 DynamicModelRuntime：call 接收 manifest 语义输入名并返回 dict。"""
    _feed_args = object()

    def __init__(self):
        self.seen = []

    def call(self, name, **kw):
        import numpy as np
        self.seen.append((name, dict(kw)))
        if name == "conv_in":
            return {"conv_in_out": kw["x"] + 1}
        if name == "in4_tr":
            return {"in4_tr_out": kw["conv_in_out"] + kw["in1_res_out"] + kw["ctx"]}
        raise KeyError(name)


def test_sdxl_executor_supports_semantic_model_runtime(tmp_path):
    import numpy as np
    index_path, _ = _dag_index(tmp_path)
    m = legacy_index_to_manifest(index_path)
    g = SegmentGraph.from_manifest(m)
    mr = _FakeModelRuntime()
    ex = SDXLSegmentExecutor(mr)
    seg = g.seg_by_name["conv_in"]
    out = ex.run_segment(seg, {"x": np.array([1.0])})
    assert out["conv_in_out"].tolist() == [2.0]
    assert mr.seen[-1][1].keys() == {"x"}
    # 模拟一个接在 conv_in 之后的段，feeds 用全局张量名传入，runtime 收到同名语义输入
    seg2 = {"name": "in4_tr", "inputs": [
        {"name": "conv_in_out", "port": "x"},
        {"name": "in1_res_out", "port": "skip"},
        {"name": "ctx", "port": "ctx"},
    ], "outputs": [{"name": "in4_tr_out"}]}
    out2 = ex.run_segment(seg2, {
        "conv_in_out": np.array([2.0]),
        "in1_res_out": np.array([3.0]),
        "ctx": np.array([5.0]),
    })
    assert out2["in4_tr_out"].tolist() == [10.0]
    assert set(mr.seen[-1][1]) == {"conv_in_out", "in1_res_out", "ctx"}
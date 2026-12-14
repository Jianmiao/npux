"""S3-4：nf.load() 四格式分派 + shape bucketing 的回归测试。

只测机制（分派对不对、桶选得对不对、pad 后能不能裁回），
数值正确性由 bench/s3_loader.py 出数据表。
"""

import json
import os

import numpy as np
import pytest

import npuforge as nf
from npuforge.formats import gguf_fmt, safetensors_fmt, torch_fmt

H, HEADS, KV, I, LAY, HD = 32, 2, 1, 64, 1, 16


def _bert_sd(rng):
    sd = {}
    p = "L0."
    for n in ("q", "k", "v", "o"):
        sd[p + f"attn.{n}.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.1
        sd[p + f"attn.{n}.bias"] = np.zeros(H, np.float32)
    for ln in ("ln1", "ln2"):
        sd[p + ln + ".weight"] = np.ones(H, np.float32)
        sd[p + ln + ".bias"] = np.zeros(H, np.float32)
    sd[p + "ff1.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.1
    sd[p + "ff1.bias"] = np.zeros(I, np.float32)
    sd[p + "ff2.weight"] = rng.standard_normal((H, I)).astype(np.float32) * 0.1
    sd[p + "ff2.bias"] = np.zeros(H, np.float32)
    return sd


CFG = {"model_type": "bert", "hidden_size": H, "num_hidden_layers": LAY,
       "num_attention_heads": HEADS, "intermediate_size": I, "layer_norm_eps": 1e-12}


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    d = tmp_path_factory.mktemp("loader")
    rng = np.random.default_rng(5)
    sd = _bert_sd(rng)
    st = str(d / "t.safetensors")
    pth = str(d / "t.pth")
    safetensors_fmt.save(st, sd)
    torch_fmt.save(pth, sd)
    (d / "config.json").write_text(json.dumps(CFG), encoding="utf-8")
    return {"st": st, "pth": pth, "sd": sd, "dir": str(d)}


@pytest.mark.parametrize("fmt,key", [("safetensors", "st"), ("pth", "pth")])
def test_load_two_formats_same_result(assets, fmt, key):
    path = assets[key]
    x = np.random.default_rng(1).standard_normal((1, 16, H)).astype(np.float32)
    a = nf.load(path, device="cpu", buckets=[16]).run({"hidden": x})
    b = nf.load(assets["st"], device="cpu", buckets=[16]).run({"hidden": x})
    ka, kb = list(a)[0], list(b)[0]
    assert a[ka].shape == (1, 16, H)
    assert np.array_equal(a[ka], b[kb])


def test_bad_format_rejected():
    with pytest.raises(nf.LoadError):
        nf.detect_format("model.ckpt")


def test_missing_config_rejected(assets):
    os.remove(os.path.join(assets["dir"], "config.json"))
    try:
        with pytest.raises(nf.LoadError):
            nf.load(assets["st"], device="cpu")
    finally:
        open(os.path.join(assets["dir"], "config.json"), "w").write(json.dumps(CFG))


def test_bucket_pick():
    from npuforge.loader import Model

    m = Model(lambda b, s: None, "bert", [16, 32, 64])
    assert m.pick_bucket(1) == 16
    assert m.pick_bucket(16) == 16
    assert m.pick_bucket(17) == 32
    assert m.pick_bucket(64) == 64
    with pytest.raises(nf.LoadError):
        m.pick_bucket(65)


def test_bucketing_crops_and_reuses(assets):
    m = nf.load(assets["st"], device="cpu", buckets=[16, 32])
    for seq in (5, 9, 16):
        y = list(m.run({"hidden": np.zeros((1, seq, H), np.float32)}).values())[0]
        assert y.shape == (1, seq, H)
    assert m.stats["compiles"] == 1          # 三次都落 16 桶
    assert m.stats["bucket_hits"]["16"] == 3
    m.run({"hidden": np.zeros((1, 20, H), np.float32)})
    assert m.stats["compiles"] == 2          # 20 落 32 桶，新编译一次
    m.close()


def test_gguf_key_alias():
    from npuforge.loader import _gguf_cfg

    cfg = _gguf_cfg({"attention.head_count": 4, "attention.head_count_kv": 2,
                     "embedding_length": 64})
    assert cfg["head_count"] == 4 and cfg["head_count_kv"] == 2
    assert cfg["embedding_length"] == 64

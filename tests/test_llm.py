"""LLM 增量解码：prefill + decode 必须和全量前向逐位对齐；weight-only 量化往返。"""
import numpy as np
import pytest

from npuforge.backends.cpu import CpuCompiled
from npuforge.frontend.builders import llama
from npuforge.llm import LLMEngine, rope_row
from npuforge.quant import (dequantize, pack_int4, quantize_per_channel,
                            quantize_state_dict, unpack_int4)

CFG = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
           num_key_value_heads=2, intermediate_size=64, rms_norm_eps=1e-6, rope_theta=10000.0)


def _sd(seed=5):
    r = np.random.default_rng(seed)
    H, I, kv, hd = 32, 64, 2, 8
    sd = {}
    for L in range(2):
        p = f"model.layers.{L}."
        sd[p + "input_layernorm.weight"] = (r.standard_normal(H) * 0.1 + 1).astype(np.float32)
        sd[p + "post_attention_layernorm.weight"] = (r.standard_normal(H) * 0.1 + 1).astype(np.float32)
        for n, (o, i) in dict(q_proj=(H, H), k_proj=(kv * hd, H), v_proj=(kv * hd, H),
                              o_proj=(H, H)).items():
            sd[p + "self_attn." + n + ".weight"] = (r.standard_normal((o, i)) * 0.1).astype(np.float32)
            sd[p + "self_attn." + n + ".bias"] = (r.standard_normal(o) * 0.05).astype(np.float32)
        for n, (o, i) in dict(gate_proj=(I, H), up_proj=(I, H), down_proj=(H, I)).items():
            sd[p + "mlp." + n + ".weight"] = (r.standard_normal((o, i)) * 0.1).astype(np.float32)
    return sd


def _ref(cfg, sd, x):
    H, heads, kv = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    I, eps, theta = cfg["intermediate_size"], cfg["rms_norm_eps"], cfg["rope_theta"]
    hd, rep = H // heads, heads // kv
    B, S, _ = x.shape
    mask = np.triu(np.full((S, S), -1e9, np.float32), k=1)[None, None]
    cur = x.astype(np.float32)
    for L in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{L}."
        h = cur / np.sqrt((cur * cur).mean(-1, keepdims=True) + eps) * sd[p + "input_layernorm.weight"]
        q = h @ sd[p + "self_attn.q_proj.weight"].T + sd[p + "self_attn.q_proj.bias"]
        k = h @ sd[p + "self_attn.k_proj.weight"].T + sd[p + "self_attn.k_proj.bias"]
        v = h @ sd[p + "self_attn.v_proj.weight"].T + sd[p + "self_attn.v_proj.bias"]
        q = q.reshape(B, S, heads, hd).transpose(0, 2, 1, 3)
        k = k.reshape(B, S, kv, hd).transpose(0, 2, 1, 3)
        v = v.reshape(B, S, kv, hd).transpose(0, 2, 1, 3)
        half = hd // 2
        inv = 1.0 / (theta ** (np.arange(half, dtype=np.float64) / half))
        ang = np.arange(S, dtype=np.float64)[:, None] * inv[None, :]
        c = np.concatenate([np.cos(ang)] * 2, -1).astype(np.float32)[None, None]
        s = np.concatenate([np.sin(ang)] * 2, -1).astype(np.float32)[None, None]

        def rope(z):
            rot = np.concatenate([-z[..., half:], z[..., :half]], -1)
            return z * c + rot * s

        q, k = rope(q), rope(k)
        k, v = np.repeat(k, rep, 1), np.repeat(v, rep, 1)
        sc = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd) + mask
        pr = np.exp(sc - sc.max(-1, keepdims=True))
        pr /= pr.sum(-1, keepdims=True)
        o = (pr @ v).transpose(0, 2, 1, 3).reshape(B, S, H)
        o = o @ sd[p + "self_attn.o_proj.weight"].T + sd[p + "self_attn.o_proj.bias"]
        x1 = cur + o
        h2 = x1 / np.sqrt((x1 * x1).mean(-1, keepdims=True) + eps) * sd[p + "post_attention_layernorm.weight"]
        g = h2 @ sd[p + "mlp.gate_proj.weight"].T
        u = h2 @ sd[p + "mlp.up_proj.weight"].T
        cur = x1 + ((g / (1 + np.exp(-g))) * u) @ sd[p + "mlp.down_proj.weight"].T
    return cur


class _CPU:
    name = "cpu"

    @staticmethod
    def compile(g, shapes=None):
        return CpuCompiled(g, shapes or {})


def _cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_rope_row_matches_table():
    from npuforge.frontend.builders.common import rope_tables
    cos, sin = rope_tables(8, 16, 10000.0)
    c1, s1 = rope_row(3, 16, 10000.0)
    assert np.allclose(c1.reshape(16), np.concatenate([cos[3], cos[3]]), atol=1e-7)
    assert np.allclose(s1.reshape(16), np.concatenate([sin[3], sin[3]]), atol=1e-7)


def test_prefill_decode_matches_full_forward():
    sd, cfg = _sd(), CFG
    PRE, N = 6, 5
    x = np.random.default_rng(11).standard_normal((1, PRE + N, 32)).astype(np.float32)
    ref = _ref(cfg, sd, x)

    eng = LLMEngine(cfg, sd, _CPU, batch=1, buckets=(8, 16), with_qkv_bias=True, name="t")
    try:
        y = eng.prefill(x[:, :PRE])
        assert _cos(y, ref[:, :PRE]) > 0.9999999
        for i in range(N):
            pos = PRE + i
            o = eng.decode(x[:, pos:pos + 1])
            assert _cos(o, ref[:, pos:pos + 1]) > 0.9999999, f"第 {i} 步不一致"
        # 1 次 prefill 图 + 2 个 decode 桶（pos 6..7 落 8，8..10 落 16）；再往上不该重编译
        assert eng.stats["recompiles"] == 3, eng.stats
    finally:
        eng.close()


def test_decode_requires_prefill():
    eng = LLMEngine(CFG, _sd(), _CPU, buckets=(8,), with_qkv_bias=True)
    with pytest.raises(RuntimeError):
        eng.decode(np.zeros((1, 1, 32), np.float32))


def test_quant_int4_pack_roundtrip():
    q = np.array([[-8, 7, -1, 3], [0, -8, 5, -2]], np.int8)
    p = pack_int4(q)
    assert p.dtype == np.uint8 and p.shape == (2, 2)
    assert np.array_equal(unpack_int4(p, q.shape), q)


def test_quant_error_bounds():
    r = np.random.default_rng(7)
    w = (r.standard_normal((64, 128)) * 0.3).astype(np.float32)
    q8, s8 = quantize_per_channel(w, 8)
    e8 = np.abs(dequantize(q8, s8) - w).max() / np.abs(w).max()
    assert e8 < 5e-3
    _, meta = quantize_state_dict({"w": w}, bits=4)
    assert meta["ratio"] < 0.16
    assert meta["worst_rel"] < 0.1

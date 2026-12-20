"""LLM WeightPack 会话：分桶 prefill/decode + 显式 KV cache 张量接口（CPU IR 执行）。"""
import numpy as np
import pytest

from npux.backends.cpu import CpuCompiled
from npux.dynamic.weightpack import build_weightpack
from npux.llm import KVCache, LLMEngine, PackLLMSession, build_llm_pack

CFG = dict(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
           num_key_value_heads=1, intermediate_size=32, rms_norm_eps=1e-6,
           rope_theta=10000.0)


def _sd(seed=3):
    r = np.random.default_rng(seed)
    H, I, kv, hd = 16, 32, 1, 8
    p = "model.layers.0."
    sd = {
        p + "input_layernorm.weight": (r.standard_normal(H) * 0.1 + 1).astype(np.float32),
        p + "post_attention_layernorm.weight": (r.standard_normal(H) * 0.1 + 1).astype(np.float32),
    }
    for n, (o, i) in dict(q_proj=(H, H), k_proj=(kv * hd, H), v_proj=(kv * hd, H),
                          o_proj=(H, H)).items():
        sd[p + "self_attn." + n + ".weight"] = (r.standard_normal((o, i)) * 0.1).astype(np.float32)
        sd[p + "self_attn." + n + ".bias"] = (r.standard_normal(o) * 0.05).astype(np.float32)
    for n, (o, i) in dict(gate_proj=(I, H), up_proj=(I, H), down_proj=(H, I)).items():
        sd[p + "mlp." + n + ".weight"] = (r.standard_normal((o, i)) * 0.1).astype(np.float32)
    return sd


class _CPU:
    name = "cpu"

    @staticmethod
    def compile(g, shapes=None):
        return CpuCompiled(g, shapes or {})


def _cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@pytest.fixture(scope="module")
def llm_pack(tmp_path_factory):
    out = tmp_path_factory.mktemp("llm_pack")
    return build_llm_pack(
        CFG, _sd(), str(out), prefill_seqs=(4,), decode_buckets=(4, 8, 16),
        batch=1, with_qkv_bias=True, weight_dtype="float32", name="tiny",
    )


def test_pack_bucketed_prefill_decode_matches_engine(llm_pack):
    x = np.random.default_rng(9).standard_normal((1, 9, 16)).astype(np.float32)

    eng = LLMEngine(CFG, _sd(), _CPU, batch=1, buckets=(4, 8, 16), with_qkv_bias=True)
    ref_pre = eng.prefill(x[:, :3])
    ref_dec = [eng.decode(x[:, 3 + i:4 + i]) for i in range(6)]
    eng.close()

    with PackLLMSession(llm_pack, device="cpu") as ses:
        # 3 token 走容量 4 的 prefill 桶（尾部补零），输出应截回 3 token
        y = ses.prefill(x[:, :3])
        assert y.shape == (1, 3, 16)
        assert ses.stats["prefill_bucket"] == 4
        assert _cos(y, ref_pre) > 0.99999
        # 第 1 个 decode 用 bucket=4，之后跨到 8、16（cache.grow 换桶）
        outs, buckets = [], []
        for i in range(6):
            o = ses.decode(x[:, 3 + i:4 + i])
            outs.append(o)
            buckets.append(ses.stats["decode_bucket"])
        assert buckets == [4, 8, 8, 8, 8, 16], buckets
        for i in range(6):
            assert _cos(outs[i], ref_dec[i]) > 0.99999, f"decode 第 {i} 步不一致"
        assert ses.cache.pos == 9, ses.cache.pos


def test_explicit_kv_cache_export_import(llm_pack):
    x = np.random.default_rng(13).standard_normal((1, 10, 16)).astype(np.float32)
    ses = PackLLMSession(llm_pack, device="cpu")
    try:
        ses.prefill(x[:, :3])
        for i in range(2):
            ses.decode(x[:, 3 + i:4 + i])
        assert ses.cache.pos == 5
        tensors = ses.export_cache()
        assert set(tensors) == {"past_k.0", "past_v.0"}
        assert tensors["past_k.0"].shape == (1, 1, ses.cache.cap, 8)
        ref_out = ses.decode(x[:, 5:6])

        # 把显式张量交给全新的会话（模拟跨进程/服务端继续解码）
        tensors_copy = {k: v.copy() for k, v in tensors.items()}
        ses.reset()
        assert ses.export_cache() is None
        ses.import_cache(tensors_copy, pos=5)
        assert ses.cache.pos == 5
        out2 = ses.decode(x[:, 5:6])
        assert _cos(ref_out, out2) > 0.9999999
    finally:
        ses.close()


def test_kv_cache_tensor_dict_roundtrip():
    c = KVCache(2, 1, 1, 8, 8)
    c.k[0][:, :, :3] = 1.5
    c.v[1][:, :, :3] = -2.0
    c.pos = 3
    d = c.tensor_dict()
    d2 = {k: v.copy() for k, v in d.items()}
    c2 = KVCache.from_tensor_dict(d2, layers=2, batch=1, kv_heads=1, head_dim=8, pos=3)
    assert c2.cap == 8 and c2.pos == 3
    assert np.array_equal(c2.k[0], c.k[0]) and np.array_equal(c2.v[1], c.v[1])
    with pytest.raises(KeyError):
        KVCache.from_tensor_dict({"past_k.0": d["past_k.0"]}, layers=2, batch=1,
                                 kv_heads=1, head_dim=8, pos=1)
    with pytest.raises(ValueError):
        KVCache.from_tensor_dict(d, layers=2, batch=1, kv_heads=1, head_dim=8, pos=99)


def test_llm_pack_npu_refill_weights_zero_recompile(llm_pack):
    """同拓扑 LLM WeightPack 在 NPU 共享池原地换权重：零编译、不重建图。"""
    try:
        ses = PackLLMSession(llm_pack, device="npu")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"NPU 不可用：{e}")
    try:
        runtime = ses.executor.runtime
        graphs_before = {k: id(g) for k, g in runtime._graphs.items()}
        x = np.random.default_rng(21).standard_normal((1, 3, 16)).astype(np.float32)
        out_a = ses.prefill(x)
        assert ses.stats["prefill_bucket"] == 4
        sd_b = _sd(77)
        pool_before = bytes(runtime.pool.array)
        st = ses.refill_weights(sd_b)
        assert st["mapped_weights"] == 13, st
        assert st["generation"] == 1
        assert bytes(runtime.pool.array) != pool_before
        assert ses.cache is None  # 换权重默认清 KV cache

        out_b = ses.prefill(x)
        eng = LLMEngine(CFG, sd_b, _CPU, batch=1, buckets=(4, 8, 16), with_qkv_bias=True)
        ref_b = eng.prefill(x)
        eng.close()
        assert _cos(out_b, ref_b) > 0.99999
        assert _cos(out_a, out_b) < 0.99
        assert {k: id(g) for k, g in runtime._graphs.items()} == graphs_before
        # decode 桶照常可用
        d = ses.decode(np.random.default_rng(22).standard_normal((1, 1, 16)).astype(np.float32))
        assert d.shape == (1, 1, 16)

        # 坏 shape / 缺 key：校验失败不得改池
        snap = bytes(runtime.pool.array)
        bad = dict(sd_b)
        k2d = next(k for k, v in bad.items() if getattr(v, "ndim", 0) == 2)
        bad[k2d] = bad[k2d].reshape(-1)
        with pytest.raises(ValueError, match="shape"):
            ses.refill_weights(bad, reset_cache=False)
        assert bytes(runtime.pool.array) == snap
        missing = {k: v for i, (k, v) in enumerate(sd_b.items()) if i != 0}
        with pytest.raises(KeyError, match="缺少"):
            ses.refill_weights(missing, reset_cache=False)
        assert bytes(runtime.pool.array) == snap
    finally:
        ses.close()


def test_llm_pack_cpu_executor_rejects_refill(llm_pack):
    with PackLLMSession(llm_pack, device="cpu") as ses:
        with pytest.raises(RuntimeError, match="NPU"):
            ses.refill_weights(_sd(77))


def test_session_rejects_non_llm_pack(tmp_path):
    # 非 LLM pack 应在打开会话时给出明确错误
    root = tmp_path / "plain"
    root.mkdir()
    import json
    (root / "pack.json").write_text(json.dumps({
        "format": "npupack", "pack_version": 1, "manifest_version": 1,
        "name": "plain", "weight_dtype": "float16", "pool_bytes": 0,
        "pool": None, "segments": [{"name": "s", "blob": "s.blob", "weights": []}],
        "metadata": {},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="LLM"):
        PackLLMSession(str(root), device="cpu")
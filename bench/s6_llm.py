"""S6 验证：KV cache + 静态桶 + weight-only 量化 + prefill/decode 流水线。

对照组是「每步把整段前缀重算一遍」——那是不带 cache 的朴素做法。cache 的收益必须靠这个
对照才能看出来，因为绝对延迟受设备影响，比值才是可迁移的结论。
"""
import json
import os
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.backends.cpu import CpuCompiled
from npuforge.backends.gpu import GpuBackend
from npuforge.backends.npu import NpuBackend
from npuforge.frontend.builders import llama
from npuforge.frontend.builders import common as C
from npuforge.llm import LLMEngine

rng = np.random.default_rng(101)

CFG = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
           num_key_value_heads=2, intermediate_size=128, rms_norm_eps=1e-6, rope_theta=10000.0)


def make_sd(cfg, seed=7):
    r = np.random.default_rng(seed)
    H, I = cfg["hidden_size"], cfg["intermediate_size"]
    heads, kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = H // heads
    sd = {}
    for L in range(cfg["num_hidden_layers"]):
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


def _rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def _rope(x, pos0, theta, hd):
    """x: (B, heads, S, hd)，pos0 是这段的起始位置。"""
    S = x.shape[2]
    half = hd // 2
    inv = 1.0 / (theta ** (np.arange(half, dtype=np.float64) / half))
    ang = np.arange(pos0, pos0 + S, dtype=np.float64)[:, None] * inv[None, :]
    c = np.concatenate([np.cos(ang), np.cos(ang)], -1).astype(np.float32)[None, None]
    s = np.concatenate([np.sin(ang), np.sin(ang)], -1).astype(np.float32)[None, None]
    rot = np.concatenate([-x[..., half:], x[..., :half]], -1)
    return x * c + rot * s


def ref_forward(cfg, sd, x):
    """整段全量前向（无 cache），返回 (B,S,H)。"""
    H, heads, kv = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    I, eps, theta = cfg["intermediate_size"], cfg["rms_norm_eps"], cfg["rope_theta"]
    hd, rep = H // heads, heads // kv
    B, S, _ = x.shape
    mask = np.triu(np.full((S, S), -1e9, np.float32), k=1)[None, None]
    cur = x.astype(np.float32)
    for L in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{L}."
        h = _rms(cur, sd[p + "input_layernorm.weight"], eps)
        q = h @ sd[p + "self_attn.q_proj.weight"].T + sd[p + "self_attn.q_proj.bias"]
        k = h @ sd[p + "self_attn.k_proj.weight"].T + sd[p + "self_attn.k_proj.bias"]
        v = h @ sd[p + "self_attn.v_proj.weight"].T + sd[p + "self_attn.v_proj.bias"]
        q = q.reshape(B, S, heads, hd).transpose(0, 2, 1, 3)
        k = k.reshape(B, S, kv, hd).transpose(0, 2, 1, 3)
        v = v.reshape(B, S, kv, hd).transpose(0, 2, 1, 3)
        q = _rope(q, 0, theta, hd)
        k = _rope(k, 0, theta, hd)
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)
        sc = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd) + mask
        pr = np.exp(sc - sc.max(-1, keepdims=True))
        pr /= pr.sum(-1, keepdims=True)
        ctx = (pr @ v).transpose(0, 2, 1, 3).reshape(B, S, H)
        o = ctx @ sd[p + "self_attn.o_proj.weight"].T + sd[p + "self_attn.o_proj.bias"]
        x1 = cur + o
        h2 = _rms(x1, sd[p + "post_attention_layernorm.weight"], eps)
        g = h2 @ sd[p + "mlp.gate_proj.weight"].T
        u = h2 @ sd[p + "mlp.up_proj.weight"].T
        d = ((g / (1 + np.exp(-g))) * u) @ sd[p + "mlp.down_proj.weight"].T
        cur = x1 + d
    return cur


def cosine(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def maxabs(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


SD = make_sd(CFG)
H, BUCKETS = CFG["hidden_size"], (64, 128, 256)
PRE, N_DEC = 64, 48
FULL_SAMPLE = 6          # 全量重算基线只采样这么多点：每个点要重新建图+编译，太贵
X = rng.standard_normal((1, PRE + N_DEC, H)).astype(np.float32)
REF = ref_forward(CFG, SD, X)

BACKENDS = {"cpu": None, "gpu": GpuBackend(), "npu": NpuBackend()}
rep = {"cfg": CFG, "buckets": list(BUCKETS), "prefill_len": PRE, "decode_steps": N_DEC,
       "devices": {}}


class _Adapter:
    """把 CPU（只有 CpuCompiled）和其他后端统一成 compile(g) 一种调用。"""

    def __init__(self, dev, be):
        self.name, self.be = dev, be

    def compile(self, g, shapes=None):
        if self.dev_is_cpu:
            return CpuCompiled(g, shapes or {})
        return self.be.compile(g, shapes)

    @property
    def dev_is_cpu(self):
        return self.name == "cpu"


for dev, be in BACKENDS.items():
    if be is not None and not be.available():
        continue
    B = _Adapter(dev, be)

    rec = {"steps": []}
    eng = LLMEngine(CFG, SD, B, batch=1, buckets=BUCKETS, with_qkv_bias=True, name=f"t/{dev}")
    try:
        t0 = time.perf_counter()
        y = eng.prefill(X[:, :PRE])
        rec["prefill_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        rec["prefill_cos"] = round(cosine(y, REF[:, :PRE]), 9)
        rec["prefill_maxabs"] = round(maxabs(y, REF[:, :PRE]), 8)

        cos_all, ma_all = [], []
        dec_ms, dec_clean = [], []
        for i in range(N_DEC):
            pos = PRE + i
            r0 = eng.stats["recompiles"]
            t0 = time.perf_counter()
            out = eng.decode(X[:, pos:pos + 1])
            dt = (time.perf_counter() - t0) * 1e3
            dec_ms.append(dt)
            if eng.stats["recompiles"] == r0:   # 换桶重编译的那一步不能算进稳态延迟
                dec_clean.append(dt)
            cos_all.append(cosine(out, REF[:, pos:pos + 1]))
            ma_all.append(maxabs(out, REF[:, pos:pos + 1]))

        rec["decode_cos_min"] = round(min(cos_all), 9)
        rec["decode_maxabs_max"] = round(max(ma_all), 8)
        rec["decode_ms_mean"] = round(float(np.mean(dec_ms)), 3)
        rec["decode_ms_steady"] = round(float(np.mean(dec_clean)), 3) if dec_clean else None
        rec["decode_ms_last"] = round(float(dec_ms[-1]), 3)
        rec["decode_calls_timed"] = len(dec_clean)
        rec["stats"] = dict(eng.stats)
    finally:
        eng.close()

    # 对照组：每步全量重算（只采样几个长度，每个长度都要重新建图+编译）
    sample = sorted({PRE, PRE + N_DEC // 2, PRE + N_DEC - 1})
    full_ms = {}
    for pos in sample:
        g = llama.build_qwen2(CFG, SD, batch=1, seq=pos, name=f"full{pos}")
        cg = B.compile(g)
        try:
            for _ in range(2):
                cg.run({"hidden": X[:, :pos]})
            t = []
            for _ in range(3):
                t0 = time.perf_counter()
                cg.run({"hidden": X[:, :pos]})
                t.append((time.perf_counter() - t0) * 1e3)
            full_ms[pos] = round(sorted(t)[1], 3)
        finally:
            cg.close()
    rec["full_ms_at"] = full_ms
    steady = rec["decode_ms_steady"] or rec["decode_ms_mean"]
    rec["speedup_at"] = {str(p): round(v / steady, 2) for p, v in full_ms.items()}
    rep["devices"][dev] = rec
    print(f"{dev:<4} prefill {rec['prefill_ms']:8.2f}ms(含编译) cos={rec['prefill_cos']} | "
          f"decode steady {steady:7.3f}ms cos_min={rec['decode_cos_min']} | "
          f"full@seq {full_ms} | speedup {rec['speedup_at']} | "
          f"recompiles={rec['stats']['recompiles']}")

p = os.path.join(ROOT, "bench", "s6_llm.json")
json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved ->", p)

# ---------------- C. weight-only 量化 ----------------
from npuforge.quant import quantize_state_dict

qrep = {}
for bits in (8, 4):
    qsd, meta = quantize_state_dict(SD, bits=bits)
    gref = ref_forward(CFG, qsd, X[:, :PRE])
    g32 = ref_forward(CFG, SD, X[:, :PRE])
    qrep[f"int{bits}"] = {**meta,
                          "cos_vs_f32": round(cosine(gref, g32), 9),
                          "maxabs_vs_f32": round(maxabs(gref, g32), 6),
                          "bytes_per_token_note": "离线反量化，运行时仍是 f32"}
    print(f"int{bits}: 量化 {meta['quantized']} 个权重，磁盘 {meta['bytes_f32']/1024:.1f}KB → "
          f"{meta['bytes_q']/1024:.1f}KB ({meta['ratio']:.2f}x)，worst_rel={meta['worst_rel']:.2e}，"
          f"推理 cos={qrep[f'int{bits}']['cos_vs_f32']}")
rep["quant"] = qrep
json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved ->", p)

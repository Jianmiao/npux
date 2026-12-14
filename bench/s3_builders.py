"""S3-2 验证：bert / llama / qwen2 三个构造器，与独立 numpy 参考实现对拍。

参考实现是照着 transformer 公式另写的，不复用构造器的任何代码，
否则就是「自己验证自己」。

tiny 配置：hidden=64, layers=2, heads=4, kv_heads=2（GQA 2:1）, inter=128, seq=8
"""
import json
import os
import sys

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.backends.cpu import CpuCompiled
from npuforge.frontend.builders import bert as B
from npuforge.frontend.builders import llama as LM

rng = np.random.default_rng(7)
B_, S, H, HEADS, KV, I, LAY = 1, 8, 64, 4, 2, 128, 2
HD = H // HEADS

res = {}

_qn = json.load(open(os.path.join(ROOT, "bench", "s2_query_network.json"), encoding="utf-8"))
NPU_OPS = set(_qn.get("ops", {}).keys())
_probe_p = os.path.join(ROOT, "bench", "s3_op_probe.json")
if os.path.exists(_probe_p):
    # S3 补测的算子（Neg/Sigmoid/Tanh/ReduceMean 等）也要算进 NPU 能力
    NPU_OPS |= {k for k, v in json.load(open(_probe_p, encoding="utf-8")).items()
                if v.get("query_ok")}


def softmax(x):
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(-1, keepdims=True)


def layernorm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def rmsnorm(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def gelu(x):
    from scipy.special import erf as _erf  # scipy 不一定有，退化到 np 实现
    return 0.5 * x * (1 + _erf(x / np.sqrt(2)))


def _erf(x):
    # 用 numpy 的 vectorize 调 math.erf，避免依赖 scipy
    import math
    return np.vectorize(math.erf, otypes=[np.float32])(x)


def gelu_np(x):
    return 0.5 * x * (1 + _erf(x / np.sqrt(2)))


def rope_ref(x, seq, hd, theta):
    half = hd // 2
    inv = 1.0 / (theta ** (np.arange(0, half) / half))
    ang = np.arange(seq)[:, None] * inv[None, :]
    cos = np.cos(ang).astype(np.float32)
    sin = np.sin(ang).astype(np.float32)
    c = np.concatenate([cos, cos], -1)[None, None]
    s = np.concatenate([sin, sin], -1)[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    rot = np.concatenate([-x2, x1], -1)
    return x * c + rot * s


def mk_bert_sd():
    sd = {}
    for L in range(LAY):
        p = f"L{L}."
        sd[p + "attn.q.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        sd[p + "attn.k.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        sd[p + "attn.v.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        sd[p + "attn.o.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        sd[p + "attn.q.bias"] = rng.standard_normal(H).astype(np.float32) * 0.02
        sd[p + "attn.k.bias"] = rng.standard_normal(H).astype(np.float32) * 0.02
        sd[p + "attn.v.bias"] = rng.standard_normal(H).astype(np.float32) * 0.02
        sd[p + "attn.o.bias"] = rng.standard_normal(H).astype(np.float32) * 0.02
        sd[p + "ln1.weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
        sd[p + "ln1.bias"] = (rng.standard_normal(H) * 0.02).astype(np.float32)
        sd[p + "ln2.weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
        sd[p + "ln2.bias"] = (rng.standard_normal(H) * 0.02).astype(np.float32)
        sd[p + "ff1.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff1.bias"] = rng.standard_normal(I).astype(np.float32) * 0.02
        sd[p + "ff2.weight"] = rng.standard_normal((H, I)).astype(np.float32) * 0.08
        sd[p + "ff2.bias"] = rng.standard_normal(H).astype(np.float32) * 0.02
    return sd


def ref_bert(sd, x, eps=1e-12):
    cur = x
    for L in range(LAY):
        p = f"L{L}."
        q = cur @ sd[p + "attn.q.weight"].T + sd[p + "attn.q.bias"]
        k = cur @ sd[p + "attn.k.weight"].T + sd[p + "attn.k.bias"]
        v = cur @ sd[p + "attn.v.weight"].T + sd[p + "attn.v.bias"]
        qh = q.reshape(B_, S, HEADS, HD).transpose(0, 2, 1, 3)
        kh = k.reshape(B_, S, HEADS, HD).transpose(0, 2, 1, 3)
        vh = v.reshape(B_, S, HEADS, HD).transpose(0, 2, 1, 3)
        sc = qh @ kh.transpose(0, 1, 3, 2) / np.sqrt(HD)
        pr = softmax(sc)
        ctx = (pr @ vh).transpose(0, 2, 1, 3).reshape(B_, S, H)
        o = ctx @ sd[p + "attn.o.weight"].T + sd[p + "attn.o.bias"]
        x1 = layernorm(cur + o, sd[p + "ln1.weight"], sd[p + "ln1.bias"], eps)
        h1 = gelu_np(x1 @ sd[p + "ff1.weight"].T + sd[p + "ff1.bias"])
        h2 = h1 @ sd[p + "ff2.weight"].T + sd[p + "ff2.bias"]
        cur = layernorm(x1 + h2, sd[p + "ln2.weight"], sd[p + "ln2.bias"], eps)
    return cur


def mk_llama_sd(bias):
    sd = {}
    for L in range(LAY):
        p = f"L{L}."
        sd[p + "rn1.weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
        sd[p + "rn2.weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
        sd[p + "attn.q.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        sd[p + "attn.k.weight"] = rng.standard_normal((KV * HD, H)).astype(np.float32) * 0.08
        sd[p + "attn.v.weight"] = rng.standard_normal((KV * HD, H)).astype(np.float32) * 0.08
        sd[p + "attn.o.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        if bias:
            for n, sh in (("q", H), ("k", KV * HD), ("v", KV * HD), ("o", H)):
                sd[p + f"attn.{n}.bias"] = (rng.standard_normal(sh) * 0.02).astype(np.float32)
        sd[p + "ff.gate.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff.up.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff.down.weight"] = rng.standard_normal((H, I)).astype(np.float32) * 0.08
    return sd


def ref_llama(sd, x, bias, eps=1e-6, theta=10000.0):
    cur = x
    mask = np.triu(np.full((S, S), -1e9, np.float32), k=1)[None, None]
    for L in range(LAY):
        p = f"L{L}."
        h = rmsnorm(cur, sd[p + "rn1.weight"], eps)
        q = h @ sd[p + "attn.q.weight"].T + (sd[p + "attn.q.bias"] if bias else 0)
        k = h @ sd[p + "attn.k.weight"].T + (sd[p + "attn.k.bias"] if bias else 0)
        v = h @ sd[p + "attn.v.weight"].T + (sd[p + "attn.v.bias"] if bias else 0)
        qh = rope_ref(q.reshape(B_, S, HEADS, HD).transpose(0, 2, 1, 3), S, HD, theta)
        kh = rope_ref(k.reshape(B_, S, KV, HD).transpose(0, 2, 1, 3), S, HD, theta)
        vh = v.reshape(B_, S, KV, HD).transpose(0, 2, 1, 3)
        rep = HEADS // KV
        kh = np.repeat(kh, rep, axis=1)
        vh = np.repeat(vh, rep, axis=1)
        sc = qh @ kh.transpose(0, 1, 3, 2) / np.sqrt(HD) + mask
        pr = softmax(sc)
        ctx = (pr @ vh).transpose(0, 2, 1, 3).reshape(B_, S, H)
        o = ctx @ sd[p + "attn.o.weight"].T + (sd[p + "attn.o.bias"] if bias else 0)
        x1 = cur + o
        h2 = rmsnorm(x1, sd[p + "rn2.weight"], eps)
        g = h2 @ sd[p + "ff.gate.weight"].T
        u = h2 @ sd[p + "ff.up.weight"].T
        gd = (g / (1 + np.exp(-g))) * u
        d = gd @ sd[p + "ff.down.weight"].T
        cur = x1 + d
    return cur


def check(tag, graph, sd, ref_out, x):
    c = CpuCompiled(graph, {})
    got = c.run({"hidden": x})[graph.outputs[0].name]
    ref = ref_out.astype(np.float32)
    a, b = got.reshape(-1), ref.reshape(-1)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    mx = float(np.max(np.abs(a - b)))
    types = sorted({n.type for n in graph.topo()})
    missing = [t for t in types if t not in NPU_OPS]
    res[tag] = {"ops": len(graph), "cos": cos, "max_abs": mx,
                "shape": list(got.shape), "pass": cos > 0.99999,
                "op_types": types, "npu_cover": (len(types) - len(missing)) / len(types),
                "npu_unsupported": missing}
    print(f"  {tag:<10} ops={len(graph):<4} cos={cos:.9f} max_abs={mx:.3e} pass={cos>0.99999}"
          f"  npu_ops={len(types)-len(missing)}/{len(types)} 缺={missing}")


x = rng.standard_normal((B_, S, H)).astype(np.float32)

print("[bert]")
sd = mk_bert_sd()
g = B.build({"hidden_size": H, "num_hidden_layers": LAY, "num_attention_heads": HEADS,
             "intermediate_size": I, "layer_norm_eps": 1e-12}, sd, batch=B_, seq=S)
check("bert", g, sd, ref_bert(sd, x), x)

print("[llama]")
sd = mk_llama_sd(False)
g = LM.build_llama({"hidden_size": H, "num_hidden_layers": LAY, "num_attention_heads": HEADS,
                    "num_key_value_heads": KV, "intermediate_size": I, "rms_norm_eps": 1e-6},
                   sd, batch=B_, seq=S)
check("llama", g, sd, ref_llama(sd, x, False), x)

print("[qwen2]")
sd = mk_llama_sd(True)
g = LM.build_qwen2({"hidden_size": H, "num_hidden_layers": LAY, "num_attention_heads": HEADS,
                    "num_key_value_heads": KV, "intermediate_size": I, "rms_norm_eps": 1e-6},
                   sd, batch=B_, seq=S)
check("qwen2", g, sd, ref_llama(sd, x, True), x)

p = os.path.join(ROOT, "bench", "s3_builders.json")
json.dump(res, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("\n全部通过:", all(v["pass"] for v in res.values()))
print("saved ->", p)

"""LLaMA / Qwen2（pre-RN + RoPE + GQA + SwiGLU）构造器。

qwen2 与 llama 的唯一结构差异：q/k/v 三个投影带 bias（llama 没有）。
所以 qwen2 走同一个 build，把 with_qkv_bias 打开即可。

注意：SwiGLU 要用 SiLU，而 SiLU 展开成 Sigmoid+Mul。Sigmoid 不在 NPU 已标定的 26 个算子里，
所以这类块会被切分器切到 CPU —— 这是预期行为，不是缺陷，切分器本来就该干这个。
"""

import numpy as np

from ...ir import GraphBuilder
from . import common as C


def _pick(sd: dict, layer: int, *cands):
    for c in cands:
        if c in sd:
            return sd[c]
    raise KeyError(f"第 {layer} 层找不到权重，试过 {cands}")


def _cfg(cfg: dict) -> dict:
    # 幂等：已经归一化过的直接返回。LLMEngine 会把归一化结果再传回 build()
    if "hidden" in cfg:
        return dict(cfg)
    return {
        "hidden": int(cfg.get("hidden_size", cfg.get("embedding_length", 0))),
        "layers": int(cfg.get("num_hidden_layers", cfg.get("block_count", 0))),
        "heads": int(cfg.get("num_attention_heads", cfg.get("head_count", 0))),
        "kv_heads": int(cfg.get("num_key_value_heads", cfg.get("head_count_kv",
                                                              cfg.get("num_attention_heads", 0)))),
        "inter": int(cfg.get("intermediate_size", cfg.get("feed_forward_length", 0))),
        "eps": float(cfg.get("rms_norm_eps", cfg.get("attention.layer_norm_epsilon", 1e-6))),
        "hd": int(cfg.get("head_dim") or 0),
        "theta": float(cfg.get("rope_theta", cfg.get("rope.freq_base", 10000.0))),
    }


def silu(b, name, x, shape):
    b.add_op("Sigmoid", [x], [f"{name}.sig"], name=f"{name}.sig")
    b.set_shape(f"{name}.sig", shape)
    return C.mul(b, f"{name}.out", x, f"{name}.sig", shape)


def build(cfg: dict, sd: dict, batch: int = 1, seq: int = 16, name: str = "llama",
          with_qkv_bias: bool = False, causal: bool = True,
          past_len: int = 0, emit_kv: bool = False):
    """past_len > 0 时出 decode 图：多 2L 个 cache 输入 + rope/mask 输入，每层把
    新 K/V 作为输出交回 Python 侧拼接（NPU 没有 ScatterND，没法在图里原地写 cache）。

    emit_kv=True 时每层额外输出 `new_k.L` / `new_v.L`，形状
    `(batch, kv_heads, seq, hd)`，是**已经过 RoPE、还没做 GQA 展开**的那一份。
    """
    c = _cfg(cfg)
    H, heads, kv_heads, I = c["hidden"], c["heads"], c["kv_heads"], c["inter"]
    lay = c["layers"]
    eps, theta = c["eps"], c["theta"]
    # Qwen2 等模型 head_dim 可以独立于 hidden/heads 声明（tiny 检查点 head_dim=8、
    # hidden=8/heads=4，按 H//heads 算会得到 2，直接 reshape 崩）。
    hd = int(c.get("hd") or (H // heads))
    total = past_len + seq

    b = GraphBuilder(name)
    b.add_input("hidden", (batch, seq, H), "float32")
    cur = "hidden"

    if past_len > 0:
        for L in range(lay):
            b.add_input(f"past_k.{L}", (batch, kv_heads, past_len, hd), "float32")
            b.add_input(f"past_v.{L}", (batch, kv_heads, past_len, hd), "float32")
        # 每步位置不同，RoPE 表没法烘成常量；当输入喂，也避开运行时 int 索引
        b.add_input("rope_cos", (1, 1, seq, hd), "float32")
        b.add_input("rope_sin", (1, 1, seq, hd), "float32")
        b.add_input("attn_mask", (1, 1, seq, total), "float32")
        cos = sin = None
    else:
        # 无 cache 时位置固定，RoPE 表直接烘成常量（apply_rope 内部建权重）
        cos, sin = C.rope_tables(seq, hd, theta)

    for L in range(lay):
        hf = f"model.layers.{L}."
        sf = f"L{L}."

        def w(*cands, _L=L):
            return _pick(sd, _L, *cands)

        h = C.rmsnorm(b, f"L{L}.rn1", cur, w(hf + "input_layernorm.weight", sf + "rn1.weight"),
                      (batch, seq, H), eps)

        def proj(tag, hf_name, sf_name):
            ww = np.asarray(w(hf + hf_name + ".weight", sf + "attn." + sf_name + ".weight")).T
            bb = None
            if with_qkv_bias:
                bb = w(hf + hf_name + ".bias", sf + "attn." + sf_name + ".bias")
            out_dim = heads * hd if tag == "q" else (kv_heads * hd if tag in ("k", "v") else H)
            return C.linear(b, f"L{L}.{sf_name}", h, ww, bb, (batch, seq, out_dim))

        q = proj("q", "self_attn.q_proj", "q")
        k = proj("k", "self_attn.k_proj", "k")
        v = proj("v", "self_attn.v_proj", "v")

        qh = C.transpose(b, f"L{L}.qh", C.reshape(b, f"L{L}.q.rs", q, (batch, seq, heads, hd)),
                         (0, 2, 1, 3), (batch, heads, seq, hd))
        kh = C.transpose(b, f"L{L}.kh", C.reshape(b, f"L{L}.k.rs", k, (batch, seq, kv_heads, hd)),
                         (0, 2, 1, 3), (batch, kv_heads, seq, hd))
        vh = C.transpose(b, f"L{L}.vh", C.reshape(b, f"L{L}.v.rs", v, (batch, seq, kv_heads, hd)),
                         (0, 2, 1, 3), (batch, kv_heads, seq, hd))

        if past_len > 0:
            qh = C.apply_rope_src(b, f"L{L}.rope_q", qh, "rope_cos", "rope_sin",
                                  batch, seq, heads, hd)
            kh = C.apply_rope_src(b, f"L{L}.rope_k", kh, "rope_cos", "rope_sin",
                                  batch, seq, kv_heads, hd)
        else:
            qh = C.apply_rope(b, f"L{L}.rope_q", qh, cos, sin, batch, seq, heads, hd)
            kh = C.apply_rope(b, f"L{L}.rope_k", kh, cos, sin, batch, seq, kv_heads, hd)

        if emit_kv:
            # 输出必须指向真实生产者的张量名，所以把 rope 之后的那一份改名后当输出
            C.rename_out(b, kh, f"new_k.{L}")
            C.rename_out(b, vh, f"new_v.{L}")
            b.add_output(f"new_k.{L}", (batch, kv_heads, seq, hd), "float32")
            b.add_output(f"new_v.{L}", (batch, kv_heads, seq, hd), "float32")
            kh, vh = f"new_k.{L}", f"new_v.{L}"
        if past_len > 0:
            kv_shape = (batch, kv_heads, total, hd)
            full_k = C.concat(b, f"L{L}.catk", [f"past_k.{L}", kh], 2, kv_shape)
            full_v = C.concat(b, f"L{L}.catv", [f"past_v.{L}", vh], 2, kv_shape)
        else:
            full_k, full_v = kh, vh

        fk, _ = C.repeat_kv(b, f"L{L}.kv_k", full_k, batch, kv_heads, heads, total, hd)
        fv, _ = C.repeat_kv(b, f"L{L}.kv_v", full_v, batch, kv_heads, heads, total, hd)

        kt = C.transpose(b, f"L{L}.kt", fk, (0, 1, 3, 2), (batch, heads, hd, total))
        sc = C.matmul(b, f"L{L}.scores", qh, kt, (batch, heads, seq, total))

        scale = b.add_weight(f"L{L}.scale", np.array(1.0 / np.sqrt(hd), np.float32))
        sc = C.mul(b, f"L{L}.scaled", sc, f"L{L}.scale", (batch, heads, seq, total))

        if past_len > 0:
            sc = C.add(b, f"L{L}.masked", sc, "attn_mask", (batch, heads, seq, total))
        elif causal:
            mask = np.zeros((1, 1, seq, seq), np.float32)
            mask[0, 0] = np.triu(np.full((seq, seq), -1e9, np.float32), k=1)
            b.add_weight(f"L{L}.mask", mask)
            sc = C.add(b, f"L{L}.masked", sc, f"L{L}.mask", (batch, heads, seq, total))

        pr = C.softmax(b, f"L{L}.probs", sc, (batch, heads, seq, total))
        ctx = C.matmul(b, f"L{L}.ctx", pr, fv, (batch, heads, seq, hd))
        ctx = C.transpose(b, f"L{L}.ctx.tr", ctx, (0, 2, 1, 3), (batch, seq, heads, hd))
        ctx = C.reshape(b, f"L{L}.ctx.rs", ctx, (batch, seq, heads * hd))

        wo = np.asarray(w(hf + "self_attn.o_proj.weight", sf + "attn.o.weight")).T
        # Qwen2 的 o_proj 在多数检查点里没有 bias（只有 q/k/v 有），不能按开关硬取
        ob = None
        if with_qkv_bias:
            for _k in (hf + "self_attn.o_proj.bias", sf + "attn.o.bias"):
                if _k in sd:
                    ob = sd[_k]
                    break
        o = C.linear(b, f"L{L}.o", ctx, wo, ob, (batch, seq, H))
        x = C.add(b, f"L{L}.res1", cur, o, (batch, seq, H))

        h2 = C.rmsnorm(b, f"L{L}.rn2", x,
                       w(hf + "post_attention_layernorm.weight", sf + "rn2.weight"),
                       (batch, seq, H), eps)

        wg = np.asarray(w(hf + "mlp.gate_proj.weight", sf + "ff.gate.weight")).T
        wu = np.asarray(w(hf + "mlp.up_proj.weight", sf + "ff.up.weight")).T
        wd = np.asarray(w(hf + "mlp.down_proj.weight", sf + "ff.down.weight")).T
        g = C.linear(b, f"L{L}.gate", h2, wg, None, (batch, seq, I))
        u = C.linear(b, f"L{L}.up", h2, wu, None, (batch, seq, I))
        a = silu(b, f"L{L}.silu", g, (batch, seq, I))
        gd = C.mul(b, f"L{L}.swiglu", a, u, (batch, seq, I))
        d = C.linear(b, f"L{L}.down", gd, wd, None, (batch, seq, H))

        cur = C.add(b, f"L{L}.res2", x, d, (batch, seq, H))

    # 真实 HF LlamaModel / Qwen2Model 在所有层之后还有一层 final RMSNorm
    # （model.norm.weight）。以前自造 sd 没有这个键，输出是 norm 之前的 hidden，
    # 对拍 HF 时 cos 只有 0.974；这里补上，缺失时保持原行为。
    fn = sd.get("model.norm.weight", sd.get("norm.weight"))
    if fn is not None:
        cur = C.rmsnorm(b, "final_norm", cur, fn, (batch, seq, H), eps)

    C.rename_out(b, cur, "hidden_out")
    b.add_output("hidden_out", (batch, seq, H), "float32")
    return b.build()


def build_qwen2(cfg: dict, sd: dict, **kw):
    return build(cfg, sd, with_qkv_bias=True, **kw)


def build_llama(cfg: dict, sd: dict, **kw):
    return build(cfg, sd, with_qkv_bias=False, **kw)

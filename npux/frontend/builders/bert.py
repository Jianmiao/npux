"""BERT（post-LN）构造器：config + state_dict -> NPGraph。

权重命名同时接受 HF 与 torch 两套：
  HF   : bert.encoder.layer.0.attention.self.query.weight
  torch: layers.0.self_attn.in_proj_weight
两者都没有时按 `L0.attn...` 这类简短名字找，方便测试自造权重。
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
    """兼容 HF config.json 与 gguf 超参。"""
    return {
        "hidden": int(cfg.get("hidden_size", cfg.get("embedding_length", cfg.get("n_embd", 0)))),
        "layers": int(cfg.get("num_hidden_layers", cfg.get("block_count", 0))),
        "heads": int(cfg.get("num_attention_heads", cfg.get("head_count", 0))),
        "inter": int(cfg.get("intermediate_size", cfg.get("feed_forward_length", 0))),
        "eps": float(cfg.get("layer_norm_eps", cfg.get("attention.layer_norm_epsilon", 1e-12))),
    }


def build(cfg: dict, sd: dict, batch: int = 1, seq: int = 16, name: str = "bert",
          use_hf_names: bool = True, mask_input: bool = False) -> object:
    """mask_input=True 时图多一个 `attn_mask` 输入，shape (batch,1,1,seq)。

    bucketing 会把短句尾部 pad 到桶长；BERT 是双向注意力，pad 位会被 attend 到，
    所以必须由外部按真实长度喂一个 0 / -1e9 的 mask，否则结果被污染。
    """
    # 真实 HF BertModel 的 state_dict 里层键是 `encoder.layer.N.*`（没有 `bert.` 前缀），
    # 而 HF 全模型/旧版检查点常带 `bert.` 前缀；两种都建一份别名，构造器只写一套。
    sd = dict(sd)
    for k, v in list(sd.items()):
        if k.startswith("encoder."):
            sd.setdefault("bert." + k, v)
        elif k.startswith("bert.encoder."):
            sd.setdefault(k[5:], v)

    c = _cfg(cfg)
    H, heads, I = c["hidden"], c["heads"], c["inter"]
    hd = H // heads
    eps = c["eps"]
    b = GraphBuilder(name)
    b.add_input("hidden", (batch, seq, H), "float32")
    if mask_input:
        b.add_input("attn_mask", (batch, 1, 1, seq), "float32")
    cur = "hidden"

    for L in range(c["layers"]):
        hf = f"bert.encoder.layer.{L}."
        tf = f"layers.{L}."
        sf = f"L{L}."

        def w(*suffix_cands):
            return _pick(sd, L, *suffix_cands)

        # ---- self attention ----
        wq = w(hf + "attention.self.query.weight", sf + "attn.q.weight")
        wk = w(hf + "attention.self.key.weight", sf + "attn.k.weight")
        wv = w(hf + "attention.self.value.weight", sf + "attn.v.weight")
        bq = w(hf + "attention.self.query.bias", sf + "attn.q.bias")
        bk = w(hf + "attention.self.key.bias", sf + "attn.k.bias")
        bv = w(hf + "attention.self.value.bias", sf + "attn.v.bias")

        q = C.linear(b, f"L{L}.q", cur, np.asarray(wq).T, bq, (batch, seq, H))
        k = C.linear(b, f"L{L}.k", cur, np.asarray(wk).T, bk, (batch, seq, H))
        v = C.linear(b, f"L{L}.v", cur, np.asarray(wv).T, bv, (batch, seq, H))

        def to_heads(t, tag, perm, out_shape):
            r = C.reshape(b, f"L{L}.{tag}.rs", t, (batch, seq, heads, hd))
            return C.transpose(b, f"L{L}.{tag}.tr", r, perm, out_shape)

        qh = to_heads(q, "qh", (0, 2, 1, 3), (batch, heads, seq, hd))
        kh = to_heads(k, "kh", (0, 2, 3, 1), (batch, heads, hd, seq))
        vh = to_heads(v, "vh", (0, 2, 1, 3), (batch, heads, seq, hd))

        sc = C.matmul(b, f"L{L}.scores", qh, kh, (batch, heads, seq, seq))
        scale = b.add_weight(f"L{L}.scale", np.array(1.0 / np.sqrt(hd), np.float32))
        sc = C.mul(b, f"L{L}.scaled", sc, f"L{L}.scale", (batch, heads, seq, seq))
        if mask_input:
            # (batch,1,1,seq) 广播到 (batch,heads,seq,seq)
            sc = C.add(b, f"L{L}.masked", sc, "attn_mask", (batch, heads, seq, seq))
        pr = C.softmax(b, f"L{L}.probs", sc, (batch, heads, seq, seq))

        ctx = C.matmul(b, f"L{L}.ctx", pr, vh, (batch, heads, seq, hd))
        ctx = C.transpose(b, f"L{L}.ctx.tr", ctx, (0, 2, 1, 3), (batch, seq, heads, hd))
        ctx = C.reshape(b, f"L{L}.ctx.rs", ctx, (batch, seq, H))

        wo = w(hf + "attention.output.dense.weight", sf + "attn.o.weight")
        bo = w(hf + "attention.output.dense.bias", sf + "attn.o.bias")
        attn = C.linear(b, f"L{L}.o", ctx, np.asarray(wo).T, bo, (batch, seq, H))

        x = C.add(b, f"L{L}.res1", cur, attn, (batch, seq, H))
        ln1w = w(hf + "attention.output.LayerNorm.weight", sf + "ln1.weight")
        ln1b = w(hf + "attention.output.LayerNorm.bias", sf + "ln1.bias")
        x = C.layernorm(b, f"L{L}.ln1", x, ln1w, ln1b, (batch, seq, H), eps)

        # ---- FFN ----
        w1 = w(hf + "intermediate.dense.weight", sf + "ff1.weight")
        b1 = w(hf + "intermediate.dense.bias", sf + "ff1.bias")
        h1 = C.linear(b, f"L{L}.ff1", x, np.asarray(w1).T, b1, (batch, seq, I))
        act = C.gelu(b, f"L{L}.gelu", h1, (batch, seq, I))
        w2 = w(hf + "output.dense.weight", sf + "ff2.weight")
        b2 = w(hf + "output.dense.bias", sf + "ff2.bias")
        h2 = C.linear(b, f"L{L}.ff2", act, np.asarray(w2).T, b2, (batch, seq, H))

        x = C.add(b, f"L{L}.res2", x, h2, (batch, seq, H))
        ln2w = w(hf + "output.LayerNorm.weight", sf + "ln2.weight")
        ln2b = w(hf + "output.LayerNorm.bias", sf + "ln2.bias")
        cur = C.layernorm(b, f"L{L}.ln2", x, ln2w, ln2b, (batch, seq, H), eps)

    b.add_output(cur, (batch, seq, H), "float32")
    return b.build()

"""自动发现 GGUF→HF 的布局变换：对每个张量试一组候选变换，挑余弦最高的。

候选集刻意做小（都来自实测线索）：单位、减 1、按轴 128 块偶奇还原、按轴 1 块偶奇还原、
以及它们的组合。跑完把结果打印成表，作为 gguf_weights.py 的依据。
"""

import json
import os

import numpy as np

from npuforge.formats import gguf_fmt, safetensors_fmt

HF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
GG = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
idx = json.load(open(os.path.join(HF, "model.safetensors.index.json")))["weight_map"]
g = gguf_fmt.GGUFFile(GG)
P = "model.language_model.layers."


def hf(key):
    return safetensors_fmt.load(os.path.join(HF, idx[key]), dtype="float16")[key].astype(np.float32)


def cos(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def unint(a, axis, block):
    m = np.moveaxis(a, axis, 0)
    nb = m.shape[0] // block
    if nb % 2:
        return a
    r = m.reshape(nb, block, *m.shape[1:])
    half = nb // 2
    out = np.empty_like(r)
    out[0::2] = r[:half]
    out[1::2] = r[half:]
    return np.moveaxis(out.reshape(m.shape), 0, axis)


def candidates(w):
    yield "单位", w
    yield "减1", w - 1.0
    for axis in range(min(2, w.ndim)):
        for block in (1, 128):
            if block > w.shape[axis] or w.shape[axis] % block:
                continue
            for sign in (1, -1):
                tag = f"{'-' if sign < 0 else ''}偶奇(轴{axis},块{block})"
                yield tag, sign * unint(w, axis, block)


LINEAR = [("attn_qkv.weight", "linear_attn.in_proj_qkv.weight"),
          ("attn_gate.weight", "linear_attn.in_proj_z.weight"),
          ("ssm_alpha.weight", "linear_attn.in_proj_a.weight"),
          ("ssm_beta.weight", "linear_attn.in_proj_b.weight"),
          ("ssm_out.weight", "linear_attn.out_proj.weight"),
          ("ssm_conv1d.weight", "linear_attn.conv1d.weight"),
          ("ssm_dt.bias", "linear_attn.dt_bias"),
          ("ssm_a", "linear_attn.A_log"),
          ("ssm_norm.weight", "linear_attn.norm.weight"),
          ("attn_norm.weight", "input_layernorm.weight"),
          ("post_attention_norm.weight", "post_attention_layernorm.weight"),
          ("ffn_gate.weight", "mlp.gate_proj.weight"),
          ("ffn_up.weight", "mlp.up_proj.weight"),
          ("ffn_down.weight", "mlp.down_proj.weight")]

FULL = [("attn_q.weight", "self_attn.q_proj.weight"),
        ("attn_k.weight", "self_attn.k_proj.weight"),
        ("attn_v.weight", "self_attn.v_proj.weight"),
        ("attn_output.weight", "self_attn.o_proj.weight"),
        ("attn_q_norm.weight", "self_attn.q_norm.weight"),
        ("attn_k_norm.weight", "self_attn.k_norm.weight"),
        ("ffn_gate.weight", "mlp.gate_proj.weight"),
        ("ffn_up.weight", "mlp.up_proj.weight"),
        ("ffn_down.weight", "mlp.down_proj.weight")]


def scan(layer, pairs, tag):
    print(f"\n=== 层 {layer}（{tag}）===")
    for gname, hname in pairs:
        key = f"{P}{layer}.{hname}"
        if key not in idx:
            print(f"  {gname:24s} HF 无对应 {hname}")
            continue
        hw = hf(key)
        gg = np.asarray(g.tensor(f"blk.{layer}.{gname}"), dtype=np.float32)
        note = ""
        if gg.shape != hw.shape:
            if gg.T.shape == hw.shape:
                gg, note = gg.T, "（先转置）"
            elif gname == "ssm_conv1d.weight":
                gg, note = gg.reshape(8192, 1, 1, 4), "（reshape 4D）"
            elif gg.size == hw.size:
                gg, note = gg.reshape(hw.shape), "（reshape）"
            else:
                print(f"  {gname:24s} 形状对不上 {gg.shape} vs {hw.shape}")
                continue
        if gg.shape != hw.shape:
            print(f"  {gname:24s} 仍对不上 {gg.shape} vs {hw.shape}")
            continue
        best = max(candidates(gg), key=lambda kv: cos(kv[1], hw))
        print(f"  {gname:24s} 最佳 {cos(best[1], hw):+.4f}  [{best[0]}]{note}")


scan(0, LINEAR, "线性注意力层")
scan(3, FULL, "full attention 层")
scan(3, [("attn_norm.weight", "input_layernorm.weight"),
         ("post_attention_norm.weight", "post_attention_layernorm.weight")], "full 层 norm")
"""验证「偶数/奇数拆半」置换：GGUF 的某些张量按轴拆成 前一半=偶数块、后一半=奇数块。"""

import json
import os

import numpy as np

from npuforge.formats import gguf_fmt, safetensors_fmt

HF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
GG = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
P = "model.language_model.layers.0."
idx = json.load(open(os.path.join(HF, "model.safetensors.index.json")))["weight_map"]
g = gguf_fmt.GGUFFile(GG)


def hf(name):
    k = P + name
    return safetensors_fmt.load(os.path.join(HF, idx[k]), dtype="float16")[k].astype(np.float32)


def cos(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def uninterleave(a, axis=0, block=1):
    """前一半是偶数块、后一半是奇数块 —— 还原成自然顺序。"""
    m = np.moveaxis(a, axis, 0)
    total = m.shape[0]
    nb = total // block
    if nb % 2:
        return a
    r = m.reshape(nb, block, *m.shape[1:])
    half = nb // 2
    out = np.empty_like(r)
    out[0::2] = r[:half]
    out[1::2] = r[half:]
    return np.moveaxis(out.reshape(m.shape), 0, axis)


cases = [
    ("ssm_dt.bias", "linear_attn.dt_bias", [(0, 1)]),
    ("ssm_a", "linear_attn.A_log", [(0, 1)]),
    ("ssm_norm.weight", "linear_attn.norm.weight", [(0, 1)]),
    ("ssm_alpha.weight", "linear_attn.in_proj_a.weight", [(0, 1), (1, 1)]),
    ("ssm_beta.weight", "linear_attn.in_proj_b.weight", [(0, 1), (1, 1)]),
    ("ssm_out.weight", "linear_attn.out_proj.weight", [(1, 128), (0, 128)]),
    ("attn_gate.weight", "linear_attn.in_proj_z.weight", [(0, 128), (1, 128)]),
    ("attn_qkv.weight", "linear_attn.in_proj_qkv.weight", [(0, 128), (1, 128)]),
]

for gname, hname, combos in cases:
    gg = np.asarray(g.tensor(f"blk.0.{gname}"), dtype=np.float32)
    hw = hf(hname)
    if gg.shape != hw.shape:
        print(f"{gname:20s} 形状不一致 {gg.shape} vs {hw.shape}")
        continue
    best = (cos(gg, hw), "原样")
    for axis, block in combos:
        for sign, tag in ((1, ""), (-1, "取反+")):
            v = sign * uninterleave(gg, axis, block)
            c = cos(v, hw)
            if c > best[0]:
                best = (c, f"{tag}轴{axis}块{block}")
    print(f"{gname:20s} 最佳 {best[0]:+.4f}  ({best[1]})")
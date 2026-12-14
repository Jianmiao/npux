"""查 GGUF 与 HF 的线性注意力权重到底是什么关系（是否只是按头置换/布局不同）。"""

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


def head_cos(gg, hf_w, heads):
    """把 [out, in] 按头切开比余弦，看是不是单纯的头部置换。"""
    out_dim = gg.shape[0]
    per = gg.shape[1] // heads
    A = gg.reshape(out_dim, heads, per).transpose(0, 2, 1).reshape(-1, heads)
    B = hf_w.reshape(out_dim, heads, per).transpose(0, 2, 1).reshape(-1, heads)
    A = A / (np.linalg.norm(A, axis=0, keepdims=True) + 1e-9)
    B = B / (np.linalg.norm(B, axis=0, keepdims=True) + 1e-9)
    return A.T @ B


pairs = [
    ("ssm_out.weight", "linear_attn.out_proj.weight"),
    ("attn_qkv.weight", "linear_attn.in_proj_qkv.weight"),
    ("attn_gate.weight", "linear_attn.in_proj_z.weight"),
]
for gname, hname in pairs:
    gg = np.asarray(g.tensor(f"blk.0.{gname}"), dtype=np.float32)
    hw = hf(hname)
    print(f"\n{gname} {gg.shape} vs {hname} {hw.shape}  cos={cos(gg, hw):+.4f}")
    for heads in (16, 32):
        if gg.shape[1] % heads or gg.shape[0] % heads:
            continue
        M = head_cos(gg, hw, heads)
        diag = np.diag(M).mean()
        perm = np.argmax(M, axis=1)
        hit = (M.max(axis=1) > 0.98).sum()
        print(f"   {heads} 头切分: 对角均值 {diag:+.3f}，每头最大>0.98 的个数 {hit}/{heads}，argmax 前8 {perm[:8]}")
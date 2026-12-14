"""验证猜想：GGUF 里的线性注意力权重是 [out, d, head] 布局，HF 是 [out, head, d]。"""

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


def relayout(w, heads):
    """[out, in] -> 按 [out, d, head] 解读后转成 [out, head, d]"""
    out_dim, in_dim = w.shape
    d = in_dim // heads
    return w.reshape(out_dim, d, heads).transpose(0, 2, 1).reshape(out_dim, in_dim)


cases = [
    ("ssm_out.weight", "linear_attn.out_proj.weight", 32),
    ("attn_gate.weight", "linear_attn.in_proj_z.weight", 32),
    ("attn_qkv.weight", "linear_attn.in_proj_qkv.weight", 32),
    ("attn_qkv.weight", "linear_attn.in_proj_qkv.weight", 16),
]
for gname, hname, heads in cases:
    gg = np.asarray(g.tensor(f"blk.0.{gname}"), dtype=np.float32)
    hw = hf(hname)
    print(f"{gname:18s} heads={heads:2d} 原样 cos={cos(gg, hw):+.4f}  "
          f"重排后 cos={cos(relayout(gg, heads), hw):+.4f}")
"""解 conv1d 权重在 GGUF 里的排列。"""

import json
import os

import numpy as np

from npuforge.formats import gguf_fmt, safetensors_fmt

HF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
GG = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
P = "model.language_model.layers.0."
idx = json.load(open(os.path.join(HF, "model.safetensors.index.json")))["weight_map"]
g = gguf_fmt.GGUFFile(GG)
k = P + "linear_attn.conv1d.weight"
hc = safetensors_fmt.load(os.path.join(HF, idx[k]), dtype="float16")[k].astype(np.float32).reshape(8192, 4)


def cos(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def unint(a, axis, block):
    m = np.moveaxis(a, axis, 0)
    nb = m.shape[0] // block
    if nb % 2 or nb == 0:
        return a
    r = m.reshape(nb, block, *m.shape[1:])
    half = nb // 2
    out = np.empty_like(r)
    out[0::2] = r[:half]
    out[1::2] = r[half:]
    return np.moveaxis(out.reshape(m.shape), 0, axis)


gc = np.asarray(g.tensor("blk.0.ssm_conv1d.weight"), dtype=np.float32)
res = [(cos(gc, hc), "原样")]
for block in (16, 32, 64, 128, 256, 512, 1024):
    if 8192 % block == 0:
        res.append((cos(unint(gc, 0, block), hc), f"偶奇轴0块{block}"))
for c, t in sorted(res, reverse=True)[:4]:
    print(f"{t:16s} {c:+.4f}")
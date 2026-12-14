"""收尾两个难啃的：attn_qkv 的分量/头重排、ssm_a 的符号与位移。"""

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


# --- attn_qkv：先按 2 个分量各 4096 拆，再在分量内按 128 块做偶奇还原 ---
gg = np.asarray(g.tensor("blk.0.attn_qkv.weight"), dtype=np.float32)  # (8192, 2560)
hw = hf("linear_attn.in_proj_qkv.weight")
print("attn_qkv 原始", cos(gg, hw))
for ncomp in (1, 2, 4):
    if gg.shape[0] % ncomp:
        continue
    part = gg.reshape(ncomp, gg.shape[0] // ncomp, gg.shape[1])
    fixed = np.stack([uninterleave(p, 0, 128) for p in part]).reshape(gg.shape)
    print(f"  {ncomp} 分量 + 每分量 128 块偶奇还原 → {cos(fixed, hw):+.4f}")
    fixed2 = np.stack([uninterleave(p, 1, 128) for p in part]).reshape(gg.shape)
    print(f"  {ncomp} 分量 + 输入轴 128 块偶奇还原 → {cos(fixed2, hw):+.4f}")

# --- ssm_a ---
ga = np.asarray(g.tensor("blk.0.ssm_a"), dtype=np.float32)
ha = hf("linear_attn.A_log")
print("\nssm_a 原样", cos(ga, ha), " hf min/max", ha.min(), ha.max(), " gguf min/max", ga.min(), ga.max())
for tag, v in [("g", ga), ("-g", -ga), ("g-1", ga - 1), ("1-g", 1 - ga),
               ("unint(g)", uninterleave(ga, 0, 1)), ("-unint(g)", -uninterleave(ga, 0, 1)),
               ("unint(g)-1", uninterleave(ga, 0, 1) - 1)]:
    print(f"  {tag:12s} cos={cos(v, ha):+.4f}")
"""conv1d 是 F32，说明 0.89 不是量化误差而是顺序问题。用逐行精确匹配把置换求出来。"""

import json
import os

import numpy as np

from npuforge.formats import gguf_fmt, safetensors_fmt

HF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
GG = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
P = "model.language_model.layers.0."
idx = json.load(open(os.path.join(HF, "model.safetensors.index.json")))["weight_map"]
k = P + "linear_attn.conv1d.weight"
hc = safetensors_fmt.load(os.path.join(HF, idx[k]), dtype="float16")[k].astype(np.float32).reshape(8192, 4)
g = gguf_fmt.GGUFFile(GG)
gc = np.asarray(g.tensor("blk.0.ssm_conv1d.weight"), dtype=np.float32)

# 行指纹（保留 6 位小数）→ HF 行号
def key(row):
    return tuple(np.round(row.astype(np.float64), 5))


table = {}
for i, row in enumerate(hc):
    table.setdefault(key(row), []).append(i)

p = []
miss = 0
for row in gc:
    cand = table.get(key(row))
    if not cand:
        miss += 1
        p.append(-1)
    else:
        p.append(cand[0])

print("逐行命中:", 8192 - miss, "/8192")
q = np.array(p)
print("前 20 个映射 gguf→hf:", q[:20].tolist())
print("4096..4112:", q[4096:4112].tolist())
print("是否恒等:", bool((q == np.arange(8192)).all()))
# 检查几种常见模式
def try_pattern(name, f):
    want = np.array([f(i) for i in range(8192)])
    print(f"  模式 {name}: {'命中' if (want == q).all() else '不符'}")

try_pattern("偶奇(块1)", lambda i: 2 * (i % 4096) if i < 4096 else 2 * (i - 4096) + 1)
try_pattern("偶奇(块128)", lambda i: (i // 128 // 2) * 256 + (i % 128) + (0 if (i // 128) % 2 == 0 else 128) if False else -999)
print("差值样本 q[i]-i 前 32:", (q[:32] - np.arange(32)).tolist())
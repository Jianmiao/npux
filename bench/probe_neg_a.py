"""图上 neg_a 到底是什么：拿 A_log 的几种候选变换逐个对。"""

import json
import os

import numpy as np
import onnx

from npuforge.formats import safetensors_fmt
from npuforge.gguf_weights import _unint

HF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
DEC = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"
P = "model.language_model.layers.0."
idx = json.load(open(os.path.join(HF, "model.safetensors.index.json")))["weight_map"]
k = P + "linear_attn.A_log"
A = safetensors_fmt.load(os.path.join(HF, idx[k]), dtype="float16")[k].astype(np.float32)

m = onnx.load(os.path.join(DEC, "dec_prefix_L0.onnx"), load_external_data=False)
g_neg = None
g_dt = None
for i in m.graph.initializer:
    if i.name == "neg_a":
        g_neg = onnx.numpy_helper.to_array(i).astype(np.float32)
    if i.name == "dt_bias":
        g_dt = onnx.numpy_helper.to_array(i).astype(np.float32)


def cos(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


cands = {
    "A_log": A,
    "-A_log": -A,
    "exp(A)": np.exp(A),
    "-exp(A)": -np.exp(A),
    "unint(A)": _unint(A, 0, 1),
    "-unint(A)": -_unint(A, 0, 1),
    "unint(-exp)": _unint(-np.exp(A), 0, 1),
    "exp(A)-1": np.exp(A) - 1,
}
print("图 neg_a:", np.round(g_neg[:6], 4), "min/max", g_neg.min(), g_neg.max())
for t, v in sorted(cands.items(), key=lambda kv: -cos(kv[1], g_neg)):
    print(f"  {t:14s} cos={cos(v, g_neg):+.4f}")

print("\nd 图上 dt_bias:", np.round(g_dt[:6], 4))
print("  HF dt_bias  :", np.round(safetensors_fmt.load(os.path.join(HF, idx[P + 'linear_attn.dt_bias']),
                                                      dtype="float16")[P + 'linear_attn.dt_bias'].astype(np.float32)[:6], 4))
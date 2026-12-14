"""弄清 decode 图里的权重到底是 HF 布局还是 GGUF 布局：直接拿图上的值和两边对。"""

import json
import os

import numpy as np
import onnx

from npuforge.formats import gguf_fmt, safetensors_fmt
from npuforge import gguf_weights as gw

HF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
GG = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
DEC = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"
P = "model.language_model.layers.0."
idx = json.load(open(os.path.join(HF, "model.safetensors.index.json")))["weight_map"]
g = gguf_fmt.GGUFFile(GG)


def hf(name):
    k = P + name
    return safetensors_fmt.load(os.path.join(HF, idx[k]), dtype="float16")[k].astype(np.float32)


def cos(a, b):
    if a.shape != b.shape:
        return float("nan")
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


m = onnx.load(os.path.join(DEC, "dec_prefix_L0.onnx"), load_external_data=False)
inits = {i.name: onnx.numpy_helper.to_array(i).astype(np.float32) for i in m.graph.initializer}

pairs = [("w_qkv", "attn_qkv.weight", "linear_attn.in_proj_qkv.weight"),
         ("w_z", "attn_gate.weight", "linear_attn.in_proj_z.weight"),
         ("w_b", "ssm_beta.weight", "linear_attn.in_proj_b.weight"),
         ("w_a", "ssm_alpha.weight", "linear_attn.in_proj_a.weight"),
         ("w_ln", "attn_norm.weight", "input_layernorm.weight"),
         ("dt_bias", "ssm_dt.bias", "linear_attn.dt_bias"),
         ("neg_a", "ssm_a", "linear_attn.A_log")]

print(f"{'slot':10s} {'vs HF':>8s} {'vs GGUF原样':>10s} {'vs GGUF变换后':>12s}")
for slot, gkey, hkey in pairs:
    w = inits[slot].T  # 图上 [in,out] → 转成 [out,in] 跟 HF 比
    ref = hf(hkey)
    raw = np.asarray(g.tensor(f"blk.0.{gkey}"), dtype=np.float32)
    if raw.shape != w.shape and raw.T.shape == w.shape:
        raw = raw.T
    t = gw._hf_layout(g, gkey, 0)
    if gkey in gw.MINUS_ONE:
        t = t - 1.0
    if t.shape != w.shape and t.T.shape == w.shape:
        t = t.T
    print(f"{slot:10s} {cos(w, ref):+8.4f} {cos(w, raw):+10.4f} {cos(w, t):+12.4f}")
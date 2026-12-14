"""看清 GGUF 与 HF 在 norm 类张量上的差异（数值层面）。"""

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


def stat(tag, w):
    print(f"  {tag:44s} min={w.min():+.4f} max={w.max():+.4f} mean={w.mean():+.4f} std={w.std():.4f}")
    print(f"      first8 {np.round(w[:8], 4)}")


stat("GGUF blk.0.attn_norm", np.asarray(g.tensor("blk.0.attn_norm.weight"), dtype=np.float32))
stat("HF input_layernorm", hf("input_layernorm.weight"))
stat("GGUF blk.0.post_attention_norm", np.asarray(g.tensor("blk.0.post_attention_norm.weight"), dtype=np.float32))
stat("HF post_attention_layernorm", hf("post_attention_layernorm.weight"))
stat("GGUF blk.0.ssm_norm", np.asarray(g.tensor("blk.0.ssm_norm.weight"), dtype=np.float32))
stat("HF linear_attn.norm", hf("linear_attn.norm.weight"))
stat("GGUF output_norm", np.asarray(g.tensor("output_norm.weight"), dtype=np.float32))
stat("HF model.norm", safetensors_fmt.load(
    os.path.join(HF, idx["model.language_model.norm.weight"]), dtype="float16"
)["model.language_model.norm.weight"].astype(np.float32))
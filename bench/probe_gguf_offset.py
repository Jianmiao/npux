"""验证：GGUF 的线性注意力矩阵是否也被整体平移了 +1。"""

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


for gname, hname in [("ssm_out.weight", "linear_attn.out_proj.weight"),
                     ("attn_gate.weight", "linear_attn.in_proj_z.weight"),
                     ("attn_qkv.weight", "linear_attn.in_proj_qkv.weight"),
                     ("ssm_alpha.weight", "linear_attn.in_proj_a.weight"),
                     ("ssm_beta.weight", "linear_attn.in_proj_b.weight")]:
    gg = np.asarray(g.tensor(f"blk.0.{gname}"), dtype=np.float32)
    hw = hf(hname)
    print(f"{gname:20s} 原样 {cos(gg, hw):+.4f}  减1 {cos(gg - 1.0, hw):+.4f}  "
          f"gguf mean {gg.mean():+.4f} hf mean {hw.mean():+.4f}")

print()
gt = np.asarray(g.tensor("blk.0.ssm_a"), dtype=np.float32)
ht = hf("linear_attn.A_log")
print("ssm_a 原样", cos(gt, ht), " 减1", cos(gt - 1.0, ht))
gdt = np.asarray(g.tensor("blk.0.ssm_dt.bias"), dtype=np.float32)
hdt = hf("linear_attn.dt_bias")
print("ssm_dt.bias 原样", cos(gdt, hdt), " 减1", cos(gdt - 1.0, hdt))
print("  gguf dt", np.round(gdt[:6], 4), " hf dt", np.round(hdt[:6], 4))
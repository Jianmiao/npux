"""只加载 L0 的权重，做 PyTorch f16 vs f32 参考。"""
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT, C2d, LayerWrap
import transformers.models.qwen3_5.modeling_qwen3_5 as qmod
from transformers import Qwen3_5Config


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


cfg = Qwen3_5Config.from_pretrained(MODEL).text_config
layer = qmod.Qwen3_5DecoderLayer(cfg, 0).eval()

idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))
prefix = "model.language_model.layers.0."
sd = {}
for k, shard in idx["weight_map"].items():
    if not k.startswith(prefix):
        continue
    with safe_open(os.path.join(MODEL, shard), framework="pt") as f:
        t = f.get_tensor(k)
    sd[k[len(prefix):]] = t
missing, unexpected = layer.load_state_dict(sd, strict=False)
layer = layer.half()
print("load", len(sd), "missing", missing[:5], "unexpected", unexpected[:5], flush=True)


def rotate_half(x):
    d = x.shape[-1]
    h = d // 2
    p = torch.zeros((d, d), dtype=x.dtype, device=x.device)
    p[:h, h:] = -1.0
    p[h:, :h] = 1.0
    return x @ p


qmod.rotate_half = rotate_half


def recurrent(query, key, value, g, beta, chunk_size=64, initial_state=None,
              output_final_state=False, use_qk_l2norm_in_kernel=False):
    return qmod.torch_recurrent_gated_delta_rule(
        query, key, value, g, beta, initial_state,
        output_final_state, use_qk_l2norm_in_kernel)


if hasattr(layer, "linear_attn"):
    layer.linear_attn.chunk_gated_delta_rule = recurrent
    layer.linear_attn.conv1d = C2d(layer.linear_attn.conv1d)

emb_idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))
key = "model.language_model.embed_tokens.weight"
with safe_open(os.path.join(MODEL, emb_idx["weight_map"][key]), framework="pt") as f:
    w = f.get_tensor(key)
ids = torch.tensor([[109266, 3709, 113552, 111522, 248044, 248044, 248044, 248044]])
hidden16 = w[ids].half()
seq = hidden16.shape[1]

rot = qmod.Qwen3_5TextRotaryEmbedding(cfg)
pos = torch.arange(seq, dtype=torch.long).reshape(1, seq)
cosb, sinb = rot(hidden16, pos)

wrap16 = LayerWrap(layer, cosb, sinb, None).eval()
with torch.no_grad():
    y16 = wrap16(hidden16).float().numpy()

wrap32 = LayerWrap(layer.float(), cosb.float(), sinb.float(), None).eval()
with torch.no_grad():
    y32 = wrap32(hidden16.float()).float().numpy()

print("pytorch f16 vs f32 cos", cos(y16, y32), "norm", np.linalg.norm(y16), np.linalg.norm(y32))
for p in range(8):
    print(p, cos(y16[0, p], y32[0, p]), np.linalg.norm(y16[0, p]), np.linalg.norm(y32[0, p]))

import openvino as ov
p_orig = os.path.join(OUT, "chain_L0_seq8_sim.onnx")
p_patch = os.path.join(OUT, "chain_L0_seq8_scaled.onnx")
core = ov.Core()
cm = core.compile_model(core.read_model(p_orig), "CPU")
res = cm({"hidden": hidden16.numpy()})
yov = np.asarray(res[cm.outputs[-1]])
print("OV f16 vs pytorch f32 cos", cos(yov, y32), "vs pytorch f16", cos(yov, y16))

from npu_blob_cache import BlobCache
net, hit = BlobCache(os.path.join(OUT, "blobs")).load(p_patch, "L0_seq8_scaled")
yn = np.asarray(list(net.run({"hidden": hidden16.numpy()}).values())[-1])
net.close()
print("NPU patched vs pytorch f32 cos", cos(yn, y32), "vs pytorch f16", cos(yn, y16))

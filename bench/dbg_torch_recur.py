"""Debug: compare torch_recurrent_gated_delta_rule against the OV CPU recurrent subgraph."""
import numpy as np
import openvino as ov
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule
from split_linear_recurrence import CUT_IN
from safetensors import safe_open
import json, os, torch.nn.functional as F

MODEL = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))
def get(name):
    with safe_open(os.path.join(MODEL, idx["weight_map"][name]), framework="pt") as f:
        return f.get_tensor(name).float()
norm_w = get("model.language_model.layers.0.linear_attn.norm.weight")

SEQ = 8
PRE = r"E:\Intel NPU推理后端自建\bench\artifacts\qwen35_4b\split_L0_seq8\prefix.onnx"
REC = r"E:\Intel NPU推理后端自建\bench\artifacts\qwen35_4b\split_L0_seq8\recur.onnx"

core = ov.Core()
pre = core.compile_model(PRE, "CPU")
rec = core.compile_model(REC, "CPU")

ids = [109266, 3709, 113552, 111522, 151645, 151645, 151645, 151645]
h = np.random.default_rng(0).standard_normal((1, SEQ, 2560)).astype(np.float16) * 0.02

po = list(pre({pre.inputs[0]: h}).values())
q, k, v, beta, g, z = po
print("shapes", [a.shape for a in po])
print("q norm", float(np.mean(np.linalg.norm(q.astype(np.float32), axis=-1)))
      if False else float(np.mean(np.linalg.norm(q.astype(np.float32), axis=-1))))
print("beta range", float(beta.min()), float(beta.max()))
print("g range", float(g.min()), float(g.max()))
print("z shape", z.shape)

yref = np.asarray(rec({n: a for n, a in zip(CUT_IN, po)})[rec.outputs[0]])
print("yref", yref.shape, float(np.linalg.norm(yref)))

def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

qt, kt, vt, bt, gt = [torch.from_numpy(np.asarray(a)) for a in (q, k, v, beta, g)]

def run(qq, kk, vv, bb, gg, scale_note):
    y, _ = torch_recurrent_gated_delta_rule(
        qq, kk, vv, g=gg, beta=bb, initial_state=None,
        output_final_state=False, use_qk_l2norm_in_kernel=False)
    raw = y.reshape(-1, 128).float()
    var = raw.pow(2).mean(-1, keepdim=True)
    y = raw * torch.rsqrt(var + 1e-6) * norm_w * F.silu(torch.from_numpy(z).reshape(-1, 128).float())
    y = y.reshape(1, SEQ, -1).numpy()
    print(scale_note, "cos", cos(y, yref), "norm", float(np.linalg.norm(y)))

run(qt, kt, vt, bt, gt, "as-is[B,H,S,D]")
run(qt.transpose(1, 2), kt.transpose(1, 2), vt.transpose(1, 2),
    bt.transpose(1, 2), gt.transpose(1, 2), "transpose->[B,S,H,D]")

# check whether q/k already l2-normalized and whether torch adds an extra scale
qq = qt.transpose(1, 2).float()
print("q norm per head (first 4)", np.linalg.norm(qq.numpy()[0, 0], axis=-1)[:4])

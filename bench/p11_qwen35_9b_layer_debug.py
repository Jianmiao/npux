"""导出 9B 单层的 attention 中间输出与最终输出，定位 full graph 的分歧。"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench.p11_qwen35_9b_real_probe import load_real_layer  # noqa: E402
from bench.p11_qwen35_9b_probe import C2d  # noqa: E402

OUT = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b", "layer_debug")
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)


class Debug(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden):
        residual = hidden
        h = self.layer.input_layernorm(hidden)
        attn = self.layer.linear_attn(h, None, None)
        h = residual + attn
        residual = h
        h = self.layer.post_attention_layernorm(h)
        mlp = self.layer.mlp(h)
        return attn, residual + mlp


def cos(a, b):
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def main():
    layer = load_real_layer(0)
    layer.linear_attn.conv1d = C2d(layer.linear_attn.conv1d)
    hidden = torch.randn(1, 8, 4096, dtype=torch.float16) * 0.02
    mod = Debug(layer).eval()
    ref_attn, ref_out = mod(hidden)
    np.save(os.path.join(OUT, "ref_attn.npy"), ref_attn.float().numpy())
    np.save(os.path.join(OUT, "ref_out.npy"), ref_out.float().numpy())
    np.save(os.path.join(OUT, "hidden.npy"), hidden.numpy())
    p = os.path.join(OUT, "layer_debug.onnx")
    torch.onnx.export(mod, (hidden,), p, input_names=["hidden"],
                      output_names=["attn", "out"], opset_version=17,
                      do_constant_folding=True, dynamo=False)
    import onnx
    import onnxsim
    ms, _ = onnxsim.simplify(onnx.load(p), input_shapes={"hidden": [1, 8, 4096]})
    sp = p.replace(".onnx", "_sim.onnx")
    onnx.save(ms, sp)
    import npuforge as nf
    net = nf.load(sp, device="npu")
    outs = net.run({"hidden": hidden.numpy()})
    net.close()
    print("npU outputs", list(outs.keys()), flush=True)
    res = {}
    for name, ref in (("attn", ref_attn.float().numpy()), ("out", ref_out.float().numpy())):
        y = np.asarray(outs[name])
        res[name] = {"cos": round(cos(y, ref), 7),
                     "max_abs": round(float(np.max(np.abs(y - ref))), 6),
                     "ref_std": round(float(ref.std()), 6),
                     "y_std": round(float(y.std()), 6),
                     "ref_max": round(float(np.abs(ref).max()), 6),
                     "y_max": round(float(np.abs(y).max()), 6)}
        print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
    with open(os.path.join(OUT, "result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

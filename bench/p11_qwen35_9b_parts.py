"""把 9B 单层拆成子模块逐段上 NPU，定位 cos 0.806 的分歧点。"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import transformers.models.qwen3_5.modeling_qwen3_5 as qmod
from bench.p11_qwen35_9b_real_probe import load_real_layer
from bench.p11_qwen35_9b_probe import C2d

OUT = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b", "parts")
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)


class Wrap(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def main():
    layer = load_real_layer(0)
    hidden = torch.randn(1, 8, 4096, dtype=torch.float16) * 0.02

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

    layer.linear_attn.chunk_gated_delta_rule = recurrent
    layer.linear_attn.conv1d = C2d(layer.linear_attn.conv1d)

    parts = {
        "norm_in": Wrap(lambda x: layer.input_layernorm(x)),
        "qkv": Wrap(lambda x: layer.linear_attn.in_proj_qkv(x)),
        "z": Wrap(lambda x: layer.linear_attn.in_proj_z(x)),
        "attn": Wrap(lambda x: layer.linear_attn(x, None, None)),
        "post_norm": Wrap(lambda x: layer.post_attention_layernorm(x)),
        "mlp": Wrap(lambda x: layer.mlp(x)),
    }
    import onnx
    import onnxsim
    import npuforge as nf
    results = {}
    for name, mod in parts.items():
        mod = mod.eval()
        with torch.no_grad():
            ref = mod(hidden).float().numpy()
        p = os.path.join(OUT, f"{name}.onnx")
        torch.onnx.export(mod, (hidden,), p, input_names=["hidden"], output_names=["out"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
        ms, _ = onnxsim.simplify(onnx.load(p), input_shapes={"hidden": [1, 8, 4096]})
        sp = p.replace(".onnx", "_sim.onnx")
        onnx.save(ms, sp)
        net = nf.load(sp, device="npu")
        y = np.asarray(next(iter(net.run({"hidden": hidden.numpy()}).values())))
        net.close()
        a, b = y.ravel().astype(np.float64), ref.ravel().astype(np.float64)
        cs = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        results[name] = {"cos": round(cs, 7), "max_abs": round(float(np.max(np.abs(y - ref))), 6),
                         "ref_std": round(float(ref.std()), 6), "y_std": round(float(y.std()), 6),
                         "nodes": len(ms.graph.node)}
        print(f"[{name}] cos={cs:.7f} max_abs={results[name]['max_abs']:.3e} "
              f"ref_std={ref.std():.3f} y_std={y.std():.3f} nodes={len(ms.graph.node)}", flush=True)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

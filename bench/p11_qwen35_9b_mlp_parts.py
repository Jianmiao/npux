"""定位 9B MLP 的分歧：gate/up/down 三个 MatMul 分别上 NPU。"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench.p11_qwen35_9b_real_probe import load_real_layer  # noqa: E402

OUT = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b", "mlp_parts")
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)


class Wrap(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def check(tag, mod, x):
    ref = mod(x).float().numpy()
    p = os.path.join(OUT, f"{tag}.onnx")
    torch.onnx.export(mod, (x,), p, input_names=["x"], output_names=["out"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    import onnx
    import onnxsim
    ms, _ = onnxsim.simplify(onnx.load(p),
                             input_shapes={"x": [1, 8, int(x.shape[-1])]})
    sp = p.replace(".onnx", "_sim.onnx")
    onnx.save(ms, sp)
    import npuforge as nf
    net = nf.load(sp, device="npu")
    y = np.asarray(next(iter(net.run({"x": x.numpy()}).values())))
    net.close()
    a, b = y.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    cs = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    d = {"tag": tag, "cos": round(cs, 7),
         "max_abs": round(float(np.max(np.abs(y - ref))), 8),
         "ref_std": round(float(ref.std()), 8), "y_std": round(float(y.std()), 8)}
    print(json.dumps(d, ensure_ascii=False), flush=True)
    return d


def main():
    layer = load_real_layer(0, dtype=torch.float16)
    h = torch.randn(1, 8, 4096, dtype=torch.float16) * 0.02
    h = layer.post_attention_layernorm(h)
    mid = torch.randn(1, 8, 12288, dtype=torch.float16) * 0.5
    res = {}
    res["gate"] = check("gate", Wrap(lambda x: layer.mlp.gate_proj(x)), h)
    res["up"] = check("up", Wrap(lambda x: layer.mlp.up_proj(x)), h)
    res["down"] = check("down", Wrap(lambda x: layer.mlp.down_proj(x)), mid)
    res["swiglu"] = check("swiglu", Wrap(
        lambda x: layer.mlp.down_proj(torch.nn.functional.silu(layer.mlp.gate_proj(x))
                                      * layer.mlp.up_proj(x))), h)
    res["postnorm_mlp"] = check("postnorm_mlp", Wrap(
        lambda x: layer.mlp(layer.post_attention_layernorm(x))),
        torch.randn(1, 8, 4096, dtype=torch.float16) * 0.02)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

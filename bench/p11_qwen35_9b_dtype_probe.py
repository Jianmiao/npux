"""比较 9B MLP 在 NPU 上 f16/f32 导出的数值：判断误差是量化还是结构。"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench.p11_qwen35_9b_real_probe import load_real_layer  # noqa: E402

OUT = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b", "dtype")
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)


class Wrap(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def run(tag, dtype):
    layer = load_real_layer(0, dtype=dtype)
    mod = Wrap(lambda x: layer.mlp(x)).eval()
    x = torch.randn(1, 8, 4096, dtype=dtype) * 0.02
    ref = mod(x).float().numpy()
    p = os.path.join(OUT, f"mlp_{tag}.onnx")
    torch.onnx.export(mod, (x,), p, input_names=["x"], output_names=["out"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    import onnx
    import onnxsim
    ms, _ = onnxsim.simplify(onnx.load(p), input_shapes={"x": [1, 8, 4096]})
    sp = p.replace(".onnx", "_sim.onnx")
    onnx.save(ms, sp)
    import npuforge as nf
    net = nf.load(sp, device="npu")
    y = np.asarray(next(iter(net.run({"x": x.numpy()}).values())))
    net.close()
    a, b = y.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    cs = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    d = {"tag": tag, "cos": round(cs, 7), "max_abs": round(float(np.max(np.abs(y - ref))), 6),
         "ref_std": round(float(ref.std()), 6), "y_std": round(float(y.std()), 6),
         "nnz_ref": int((np.abs(ref) > 1e-6).sum())}
    print(json.dumps(d, ensure_ascii=False), flush=True)
    with open(os.path.join(OUT, f"mlp_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    run("f16", torch.float16)
    run("f32", torch.float32)

"""定位 9B RMSNorm 在 NPU 上出 inf 的原因：4096 维 ReduceMean 是否失效。"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b", "norm")
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)


class MeanSq(nn.Module):
    def forward(self, x):
        return x.float().pow(2).mean(-1, keepdim=True).half()


class SumSq(nn.Module):
    def forward(self, x):
        return x.float().pow(2).sum(-1, keepdim=True).half()


class Rms(nn.Module):
    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
        return y.half()


class RmsChunk(nn.Module):
    def forward(self, x):
        y = x.float().reshape(1, x.shape[1], 64, 64)
        m = y.pow(2).mean(-1, keepdim=True)       # [1,8,64,1]
        v = m.mean(-2, keepdim=True)              # [1,8,1,1]
        z = x.float() * torch.rsqrt(v + 1e-6)
        return z.half()


def main():
    hidden = np.load(os.path.join(ROOT, "bench", "artifacts", "qwen35_9b",
                                 "real_hidden_L0_seq8.npy"))
    x = torch.from_numpy(hidden)
    mods = {"mean_sq": MeanSq(), "sum_sq": SumSq(), "rms": Rms(), "rms_chunk": RmsChunk()}
    import onnx
    import onnxsim
    import npuforge as nf
    res = {}
    for name, mod in mods.items():
        mod.eval()
        ref = mod(x).float().numpy()
        p = os.path.join(OUT, f"{name}.onnx")
        torch.onnx.export(mod, (x,), p, input_names=["x"], output_names=["out"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
        ms, _ = onnxsim.simplify(onnx.load(p), input_shapes={"x": [1, 8, 4096]})
        sp = p.replace(".onnx", "_sim.onnx")
        onnx.save(ms, sp)
        net = nf.load(sp, device="npu")
        y = np.asarray(next(iter(net.run({"x": hidden}).values())))
        net.close()
        a, b = y.ravel().astype(np.float64), ref.ravel().astype(np.float64)
        finite = int(np.isfinite(y).sum())
        total = int(y.size)
        cs = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)) \
            if finite and np.isfinite(b).all() else -1.0
        res[name] = {"cos": round(cs, 7), "finite": finite, "total": total,
                     "ref_std": round(float(np.nanstd(ref)), 6),
                     "y_std": round(float(np.nanstd(y)), 6),
                     "nodes": len(ms.graph.node)}
        print(f"[{name}] cos={cs:.7f} finite={finite}/{total} "
              f"ref_std={np.nanstd(ref):.4f} y_std={np.nanstd(y):.4f}", flush=True)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

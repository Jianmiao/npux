"""确认 9B linear attention 的分歧是否来自 chunk gated delta rule 的 NPU 执行。"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import transformers.models.qwen3_5.modeling_qwen3_5 as qmod  # noqa: E402
from bench.p11_qwen35_9b_real_probe import load_real_layer  # noqa: E402
from bench.p11_qwen35_9b_probe import C2d  # noqa: E402

OUT = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b", "recur")
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)


class Recur(torch.nn.Module):
    def forward(self, q, k, v, g, beta):
        out, _ = qmod.torch_chunk_gated_delta_rule(
            q, k, v, g, beta, initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=True)
        return out


def main():
    li = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    layer = load_real_layer(li, dtype=torch.float16)
    layer.linear_attn.conv1d = C2d(layer.linear_attn.conv1d)
    hidden = torch.randn(1, 8, 4096, dtype=torch.float16) * 0.02
    a = layer.linear_attn
    mixed = a.in_proj_qkv(hidden).transpose(1, 2)
    z = a.in_proj_z(hidden).reshape(1, 8, -1, a.head_v_dim)
    b = a.in_proj_b(hidden)
    aa = a.in_proj_a(hidden)
    mixed = F.silu(a.conv1d(mixed)[:, :, :8]).transpose(1, 2)
    q, k, v = torch.split(mixed, [a.key_dim, a.key_dim, a.value_dim], dim=-1)
    q = q.reshape(1, 8, -1, a.head_k_dim)
    k = k.reshape(1, 8, -1, a.head_k_dim)
    v = v.reshape(1, 8, -1, a.head_v_dim)
    beta = b.sigmoid()
    g = -a.A_log.float().exp() * F.softplus(aa.float() + a.dt_bias)
    q = q.repeat_interleave(a.num_v_heads // a.num_k_heads, dim=2)
    k = k.repeat_interleave(a.num_v_heads // a.num_k_heads, dim=2)
    ins = {"q": q, "k": k, "v": v, "g": g, "beta": beta}
    mod = Recur().eval()
    ref = mod(q, k, v, g, beta).float().numpy()
    np.savez(os.path.join(OUT, "inputs.npz"), **{n: t.numpy() for n, t in ins.items()})
    np.save(os.path.join(OUT, "ref.npy"), ref)
    p = os.path.join(OUT, "recur.onnx")
    torch.onnx.export(mod, (q, k, v, g, beta), p,
                      input_names=["q", "k", "v", "g", "beta"], output_names=["out"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    print("shapes", {k: tuple(t.shape) for k, t in ins.items()}, flush=True)
    import onnx
    import onnxsim
    ms, _ = onnxsim.simplify(onnx.load(p))
    sp = p.replace(".onnx", "_sim.onnx")
    onnx.save(ms, sp)
    print("nodes", len(ms.graph.node), flush=True)
    import npuforge as nf
    net = nf.load(sp, device="npu")
    feeds = {n: t.numpy() for n, t in ins.items()}
    y = np.asarray(next(iter(net.run(feeds).values())))
    net.close()
    aa_, bb = y.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    cs = float(aa_ @ bb / (np.linalg.norm(aa_) * np.linalg.norm(bb) + 1e-12))
    d = {"cos": round(cs, 7), "max_abs": round(float(np.max(np.abs(y - ref))), 6),
         "ref_std": round(float(ref.std()), 8), "y_std": round(float(y.std()), 8),
         "nodes": len(ms.graph.node)}
    print(json.dumps(d, ensure_ascii=False), flush=True)
    with open(os.path.join(OUT, "result.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

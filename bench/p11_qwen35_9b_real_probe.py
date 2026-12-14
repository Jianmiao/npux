"""P11-M1b：Qwen3.5-9B 第 0 层真实 GGUF 权重（反量化后 f16）单层探针。

与 `p11_qwen35_9b_probe.py` 的区别：这一版从 `Qwen3.5-9B-Q4_K_M.gguf`
读 `blk.0` 的真实权重，映射到 HF 的 `Qwen3_5DecoderLayer`，再导出 ONNX。
这样既能验证真实权重分布下的 NPU 数值，也能验证 GGUF→PyTorch 的映射。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import psutil
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import gguf  # noqa: E402
import transformers.models.qwen3_5.modeling_qwen3_5 as qmod  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import (  # noqa: E402
    Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding,
)

from bench.p11_qwen35_9b_probe import C2d, LayerWrap, cfg_9b  # noqa: E402

GGUF = r"H:\Qwen3.5-9B\Qwen3.5-9B-Q4_K_M.gguf"
OUT = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b")


def deq(reader, name):
    t = next(t for t in reader.tensors if t.name == name)
    return gguf.dequantize(t.data, t.tensor_type).astype(np.float32)


def load_real_layer(li: int, dtype=torch.float16) -> Qwen3_5DecoderLayer:
    cfg = cfg_9b()
    layer = Qwen3_5DecoderLayer(cfg, li)
    reader = gguf.GGUFReader(GGUF)
    p = f"blk.{li}."
    # linear attention 层
    layer.input_layernorm.weight.data.copy_(torch.from_numpy(deq(reader, p + "attn_norm.weight")))
    layer.linear_attn.in_proj_qkv.weight.data.copy_(
        torch.from_numpy(deq(reader, p + "attn_qkv.weight")))
    layer.linear_attn.in_proj_z.weight.data.copy_(
        torch.from_numpy(deq(reader, p + "attn_gate.weight")))
    layer.linear_attn.in_proj_b.weight.data.copy_(
        torch.from_numpy(deq(reader, p + "ssm_beta.weight")))
    layer.linear_attn.in_proj_a.weight.data.copy_(
        torch.from_numpy(deq(reader, p + "ssm_alpha.weight")))
    layer.linear_attn.conv1d.weight.data.copy_(
        torch.from_numpy(deq(reader, p + "ssm_conv1d.weight").reshape(8192, 1, 4)))
    layer.linear_attn.norm.weight.data.copy_(
        torch.from_numpy(deq(reader, p + "ssm_norm.weight")))
    layer.linear_attn.out_proj.weight.data.copy_(
        torch.from_numpy(deq(reader, p + "ssm_out.weight")))
    a = deq(reader, p + "ssm_a")
    # GGUF 的 ssm_a = -A（实测全为负），HF 存 A_log = log(A)。
    layer.linear_attn.A_log.data.copy_(torch.from_numpy(np.log(np.maximum(-a, 1e-6))))
    layer.linear_attn.dt_bias.data.copy_(torch.from_numpy(deq(reader, p + "ssm_dt.bias")))
    layer.post_attention_layernorm.weight.data.copy_(
        torch.from_numpy(deq(reader, p + "post_attention_norm.weight")))
    for hf, gg in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")):
        w = deq(reader, p + gg + ".weight")
        getattr(layer.mlp, hf).weight.data.copy_(torch.from_numpy(w))
    return layer.eval().to(dtype).requires_grad_(False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--device", default="npu", choices=["npu", "cpu"])
    args = ap.parse_args()
    seq = args.seq
    os.makedirs(OUT, exist_ok=True)
    torch.set_grad_enabled(False)

    layer = load_real_layer(0)
    cfg = cfg_9b()
    print(f"[load] blk.0 real weights, params={sum(p.numel() for p in layer.parameters())/1e6:.1f}M",
          flush=True)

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

    hidden = torch.randn(1, seq, cfg.hidden_size, dtype=torch.float16) * 0.02
    pos = torch.arange(seq, dtype=torch.long).reshape(1, seq)
    if cfg.layer_types[0] == "linear_attention":
        # 线性注意力不用 RoPE；不把 cos/sin 注册成 buffer，避免图里多两个无用常量。
        cos = sin = None
    else:
        cos, sin = Qwen3_5TextRotaryEmbedding(cfg)(hidden, pos)
        cos, sin = cos.to(torch.float16), sin.to(torch.float16)
    wrap = LayerWrap(layer, cos, sin, None).eval()
    ref = wrap(hidden).float().numpy()
    np.save(os.path.join(OUT, f"real_ref_L0_seq{seq}.npy"), ref)
    np.save(os.path.join(OUT, f"real_hidden_L0_seq{seq}.npy"), hidden.numpy())

    p = os.path.join(OUT, f"real_L0_seq{seq}.onnx")
    torch.onnx.export(wrap, (hidden,), p, input_names=["hidden"], output_names=["out"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    import onnx
    import onnxsim
    ms, _ = onnxsim.simplify(onnx.load(p), input_shapes={"hidden": [1, seq, cfg.hidden_size]})
    sp = p.replace(".onnx", "_sim.onnx")
    onnx.save(ms, sp)
    print(f"[export] {os.path.getsize(p)/1e6:.1f} MB -> sim nodes={len(ms.graph.node)} "
          f"{os.path.getsize(sp)/1e6:.1f} MB", flush=True)

    out = {"model": "qwen3.5-9b", "weights": "gguf_blk.0_dequant_f16", "seq": seq,
           "params_m": round(sum(p_.numel() for p_ in layer.parameters()) / 1e6, 2),
           "ref_std": round(float(ref.std()), 6)}
    import npuforge as nf
    t0 = time.time()
    proc = psutil.Process()
    peak = proc.memory_info().rss
    net = nf.load(sp, device=args.device)
    compile_s = time.time() - t0
    t0 = time.time()
    y = np.asarray(next(iter(net.run({"hidden": hidden.numpy()}).values())))
    run_s = time.time() - t0
    peak = max(peak, proc.memory_info().rss)
    np.save(os.path.join(OUT, f"real_{args.device}_L0_seq{seq}.npy"), y)
    a, b = y.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    cs = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    mx = float(np.max(np.abs(y - ref)))
    out.update({"ok": True, "device": args.device, "compile_s": round(compile_s, 2),
                "run_s": round(run_s, 3), "cos": round(cs, 7), "max_abs": round(mx, 6),
                "ref_std": round(float(ref.std()), 6), "y_std": round(float(y.std()), 6),
                "rss_mb": round(peak / 2**20, 1), "summary": net.summary()})
    net.close()
    print(f"[{args.device}] compile={compile_s:.1f}s run={run_s:.2f}s cos={cs:.7f} "
          f"max_abs={mx:.3e} ref_std={ref.std():.4f} y_std={y.std():.4f} rss={peak/2**20:.0f}MB",
          flush=True)
    with open(os.path.join(OUT, f"real_probe_L0_seq{seq}_{args.device}.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())

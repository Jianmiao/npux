"""P11-M1：Qwen3.5-9B 单层 f16 形状/内存探针。

这一版**不加载 9B 真实权重**，只按 9B 的真实配置（hidden 4096 / FFN 12288 /
16 头 / 4 KV / linear attention 16 key heads + 32 value heads）构造单层，
验证三件事：
  1. 这一层的 f16 ONNX 能不能被 NPU 严格编译；
  2. 编译 + 执行峰值内存是否在 1.2GB/层以内；
  3. 单步输出与 PyTorch 同层参考的 cos。

真实权重映射（GGUF blk.0 → PyTorch）是下一步；本探针先判断“层本身能不能上 NPU”。
用法：
  .venv\\Scripts\\python.exe bench\\p11_qwen35_9b_probe.py --seq 8
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import psutil
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import transformers.models.qwen3_5.modeling_qwen3_5 as qmod  # noqa: E402
from transformers import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import (  # noqa: E402
    Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding,
)

OUT = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b")


class C2d(nn.Module):
    def __init__(self, conv):
        super().__init__()
        k = int(conv.kernel_size[0])
        self.conv = nn.Conv2d(conv.in_channels, conv.out_channels, (1, k),
                              groups=conv.groups, padding=(0, k - 1),
                              bias=conv.bias is not None).to(
                                  device=conv.weight.device, dtype=conv.weight.dtype)
        self.conv.weight.data.copy_(
            conv.weight.data.reshape(conv.out_channels, conv.in_channels // conv.groups, 1, k))
        if conv.bias is not None:
            self.conv.bias.data.copy_(conv.bias.data)
        self.conv.weight.requires_grad_(False)
        if self.conv.bias is not None:
            self.conv.bias.requires_grad_(False)

    def forward(self, x):
        y = self.conv(x.unsqueeze(2)).squeeze(2)
        return y[:, :, :x.shape[-1]]


class LayerWrap(nn.Module):
    def __init__(self, layer, cos, sin, mask):
        super().__init__()
        self.layer = layer
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self.mask = mask

    def forward(self, hidden):
        return self.layer(hidden, (self.cos, self.sin), self.mask, None)


def cfg_9b() -> Qwen3_5TextConfig:
    return Qwen3_5TextConfig(
        vocab_size=248320, hidden_size=4096, intermediate_size=12288,
        num_hidden_layers=4, num_attention_heads=16, num_key_value_heads=4,
        head_dim=256, linear_conv_kernel_dim=4,
        linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_key_heads=16, linear_num_value_heads=32,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        max_position_embeddings=262144, rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                         "partial_rotary_factor": 0.25,
                         "mrope_interleaved": True, "mrope_section": [11, 11, 10]},
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--no-npu", action="store_true")
    ap.add_argument("--device", default="npu", choices=["npu", "cpu"])
    args = ap.parse_args()
    seq, li = args.seq, args.layer
    os.makedirs(OUT, exist_ok=True)
    torch.set_grad_enabled(False)

    cfg = cfg_9b()
    # 9B 的 linear attention 层：第 0 层；真实权重形状与 GGUF blk.0 对齐。
    t0 = time.time()
    layer = Qwen3_5DecoderLayer(cfg, li).eval().to(torch.float16)
    print(f"[cfg] hidden={cfg.hidden_size} ffn={cfg.intermediate_size} "
          f"layer={li} type={cfg.layer_types[li]} "
          f"params={sum(p.numel() for p in layer.parameters())/1e6:.1f}M "
          f"build={time.time()-t0:.1f}s", flush=True)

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
        if hasattr(layer.linear_attn, "conv1d"):
            layer.linear_attn.conv1d = C2d(layer.linear_attn.conv1d)

    hidden = torch.randn(1, seq, cfg.hidden_size, dtype=torch.float16) * 0.02
    pos = torch.arange(seq, dtype=torch.long).reshape(1, seq)
    cos, sin = Qwen3_5TextRotaryEmbedding(cfg)(hidden, pos)
    cos, sin = cos.to(torch.float16), sin.to(torch.float16)
    mask = None
    if cfg.layer_types[li] == "full_attention":
        mask = torch.ones(1, 1, seq, seq, dtype=torch.bool).tril()

    wrap = LayerWrap(layer, cos, sin, mask).eval()
    ref = wrap(hidden).float().numpy()
    np.save(os.path.join(OUT, f"ref_L{li}_seq{seq}.npy"), ref)
    np.save(os.path.join(OUT, f"hidden_L{li}_seq{seq}.npy"), hidden.numpy())
    p = os.path.join(OUT, f"probe_L{li}_seq{seq}.onnx")
    torch.onnx.export(wrap, (hidden,), p, input_names=["hidden"], output_names=["out"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    print(f"[export] {os.path.getsize(p)/1e6:.1f} MB", flush=True)

    import onnx
    import onnxsim
    ms, ok = onnxsim.simplify(onnx.load(p),
                              input_shapes={"hidden": [1, seq, cfg.hidden_size]})
    sp = p.replace(".onnx", "_sim.onnx")
    onnx.save(ms, sp)
    print(f"[sim] nodes={len(ms.graph.node)} {os.path.getsize(sp)/1e6:.1f} MB", flush=True)

    out = {"model": "qwen3.5-9b", "layer": li, "layer_type": cfg.layer_types[li],
           "seq": seq, "weights": "synthetic_random_same_shape",
           "hidden": cfg.hidden_size, "ffn": cfg.intermediate_size,
           "params_m": round(sum(p_.numel() for p_ in layer.parameters()) / 1e6, 2),
           "onnx_mb": round(os.path.getsize(p) / 1e6, 1),
           "onnx_sim_mb": round(os.path.getsize(sp) / 1e6, 1),
           "nodes": len(ms.graph.node), "ref_std": round(float(ref.std()), 6)}

    if not args.no_npu:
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
        np.save(os.path.join(OUT, f"{args.device}_L{li}_seq{seq}.npy"), y)
        a = y.ravel().astype(np.float64)
        b = ref.ravel().astype(np.float64)
        cs = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        mx = float(np.max(np.abs(y - ref)))
        out.update({"ok": True, "device": args.device, "compile_s": round(compile_s, 2),
                    "run_s": round(run_s, 3), "cos": round(cs, 7),
                    "max_abs": round(mx, 6), "rss_mb": round(peak / 2**20, 1),
                    "y_std": round(float(y.std()), 6),
                    "summary": net.summary()})
        net.close()
        print(f"[{args.device}] compile={compile_s:.1f}s run={run_s:.2f}s cos={cs:.7f} "
              f"max_abs={mx:.3e} ref_std={ref.std():.4f} y_std={y.std():.4f} "
              f"rss={peak/2**20:.0f}MB", flush=True)
    else:
        out["ok"] = None

    json_path = os.path.join(OUT, f"probe_L{li}_seq{seq}_{args.device}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"-> {json_path}")
    return 0 if out.get("ok") is not False else 1


if __name__ == "__main__":
    sys.exit(main())

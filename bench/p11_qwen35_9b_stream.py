"""P11-M2a：Qwen3.5-9B 32 层两段流式执行器（f16 首版）。

每层按 M1 验证过的两段方案执行：
  attention 段（input_layernorm + linear/full attention）-> host ->
  MLP 段（residual + post_attention_layernorm + SwiGLU MLP + residual）

参考路径同层用 PyTorch CPU 跑，逐层传递 hidden；NPU 路径逐层传递 NPU 输出。
这样不用把 9B 整模同时装进内存，也能验证 32 层串联后的数值。

用法：
  .venv\\Scripts\\python.exe bench\\p11_qwen35_9b_stream.py --seq 16 --layers 0-3
  .venv\\Scripts\\python.exe bench\\p11_qwen35_9b_stream.py --seq 16 --layers 0-31
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback

import numpy as np
import psutil
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import gguf  # noqa: E402
import transformers.models.qwen3_5.modeling_qwen3_5 as qmod  # noqa: E402
from transformers import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import (  # noqa: E402
    Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding,
)

from bench.p11_qwen35_9b_probe import C2d  # noqa: E402

GGUF = r"H:\Qwen3.5-9B\Qwen3.5-9B-Q4_K_M.gguf"
OUT = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b", "stream")
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)


def torch_recurrent(query, key, value, g, beta, chunk_size=64, initial_state=None,
                    output_final_state=False, use_qk_l2norm_in_kernel=False):
    """包一层，保持与 modeling 内部调用签名一致。"""
    return qmod.torch_recurrent_gated_delta_rule(
        query, key, value, g, beta, initial_state,
        output_final_state, use_qk_l2norm_in_kernel)


def torch_chunk(query, key, value, g, beta, chunk_size=64, initial_state=None,
                output_final_state=False, use_qk_l2norm_in_kernel=False):
    return qmod.torch_chunk_gated_delta_rule(
        query, key, value, g, beta, chunk_size, initial_state,
        output_final_state, use_qk_l2norm_in_kernel)


def linear_rule(impl):
    return torch_chunk if impl == "chunk" else torch_recurrent



def rotate_half_matmul(x):
    """用 f16 常量矩阵替代 cat(-x2, x1)，避免 ONNX 里出现 f32 的 -1 常量。"""
    d = x.shape[-1]
    h = d // 2
    p = torch.zeros((d, d), dtype=x.dtype, device=x.device)
    p[:h, h:] = -1.0
    p[h:, :h] = 1.0
    return x @ p


qmod.rotate_half = rotate_half_matmul




def cfg_9b_32() -> Qwen3_5TextConfig:
    layer_types = []
    for i in range(32):
        layer_types.append("full_attention" if (i + 1) % 4 == 0 else "linear_attention")
    return Qwen3_5TextConfig(
        vocab_size=248320, hidden_size=4096, intermediate_size=12288,
        num_hidden_layers=32, num_attention_heads=16, num_key_value_heads=4,
        head_dim=256, linear_conv_kernel_dim=4,
        linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_key_heads=16, linear_num_value_heads=32,
        layer_types=layer_types,
        max_position_embeddings=262144, rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                         "partial_rotary_factor": 0.25,
                         "mrope_interleaved": True, "mrope_section": [11, 11, 10]},
    )


def deq(reader, name):
    t = next(t for t in reader.tensors if t.name == name)
    return gguf.dequantize(t.data, t.tensor_type).astype(np.float32)


def load_layer(li: int, dtype=torch.float16) -> Qwen3_5DecoderLayer:
    cfg = cfg_9b_32()
    layer = Qwen3_5DecoderLayer(cfg, li)
    reader = gguf.GGUFReader(GGUF)
    p = f"blk.{li}."
    layer.input_layernorm.weight.data.copy_(torch.from_numpy(deq(reader, p + "attn_norm.weight")))
    layer.post_attention_layernorm.weight.data.copy_(
        torch.from_numpy(deq(reader, p + "post_attention_norm.weight")))

    if cfg.layer_types[li] == "linear_attention":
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
        layer.linear_attn.A_log.data.copy_(torch.from_numpy(np.log(np.maximum(-a, 1e-6))))
        layer.linear_attn.dt_bias.data.copy_(torch.from_numpy(deq(reader, p + "ssm_dt.bias")))
    else:
        layer.self_attn.q_proj.weight.data.copy_(
            torch.from_numpy(deq(reader, p + "attn_q.weight")))
        layer.self_attn.k_proj.weight.data.copy_(
            torch.from_numpy(deq(reader, p + "attn_k.weight")))
        layer.self_attn.v_proj.weight.data.copy_(
            torch.from_numpy(deq(reader, p + "attn_v.weight")))
        layer.self_attn.o_proj.weight.data.copy_(
            torch.from_numpy(deq(reader, p + "attn_output.weight")))
        layer.self_attn.q_norm.weight.data.copy_(
            torch.from_numpy(deq(reader, p + "attn_q_norm.weight")))
        layer.self_attn.k_norm.weight.data.copy_(
            torch.from_numpy(deq(reader, p + "attn_k_norm.weight")))

    for hf, gg in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")):
        w = deq(reader, p + gg + ".weight")
        getattr(layer.mlp, hf).weight.data.copy_(torch.from_numpy(w))
    return layer.eval().to(dtype).requires_grad_(False)


class AttnSeg(nn.Module):
    def __init__(self, layer, cos=None, sin=None, mask=None):
        super().__init__()
        self.layer = layer
        if cos is not None:
            self.register_buffer("cos", cos)
            self.register_buffer("sin", sin)
        if mask is not None:
            self.register_buffer("mask", mask)

    def forward(self, hidden):
        h = self.layer.input_layernorm(hidden)
        if hasattr(self.layer, "linear_attn"):
            return self.layer.linear_attn(h, None, None)
        pos = (self.cos, self.sin)
        return self.layer.self_attn(h, pos, self.mask, None)[0]


class MlpSeg(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden, attn):
        residual = hidden + attn
        return residual + self.layer.mlp(self.layer.post_attention_layernorm(residual))


def export(mod, inputs, names, path, shapes):
    torch.onnx.export(mod, inputs, path, input_names=names, output_names=["out"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    import onnx
    import onnxsim
    ms, _ = onnxsim.simplify(onnx.load(path), input_shapes=shapes)
    sp = path.replace(".onnx", "_sim.onnx")
    onnx.save(ms, sp)
    return sp, len(ms.graph.node), os.path.getsize(sp) / 1e6


def maybe_int8(sp, enabled):
    if not enabled:
        return sp, None
    import onnx
    m = onnx.load(sp)
    is_f16 = m.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    os.environ["NPUFORGE_QDQ_F16"] = "1" if is_f16 else "0"
    from bench.p11_qdq import quantize_onnx
    qp = sp.replace("_sim.onnx", "_qdq.onnx")
    pct = float(os.environ.get("NPUFORGE_QDQ_PCT", "100"))
    grp = int(os.environ.get("NPUFORGE_QDQ_GROUP", "1"))
    st = quantize_onnx(sp, qp, percentile=pct, group=grp)
    return qp, st



def cos(a, b):
    x, y = np.asarray(a).ravel().astype(np.float64), np.asarray(b).ravel().astype(np.float64)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def meta_mb(m):
    return round(max(m.get("blob_bytes", 0), m.get("weights_bytes", 0)) / 2**20, 1)


def parse_layers(s):
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def run_one(li, hidden_ref, hidden_npu, seq, cfg, keep_onnx, dev, linear_impl,
            hybrid_linear=False, int8=False, int8_attn=False, hybrid_attn=False):
    """跑一层：CPU 参考 + NPU 两段。返回 (hidden_ref, hidden_npu, record)。"""
    t0 = time.time()
    layer = load_layer(li, dtype=hidden_ref.dtype)
    load_s = time.time() - t0
    if cfg.layer_types[li] == "linear_attention":
        layer.linear_attn.chunk_gated_delta_rule = linear_rule(linear_impl)
        layer.linear_attn.conv1d = C2d(layer.linear_attn.conv1d)
        cos_t = sin_t = None
        mask = None
    else:
        layer.self_attn.q_proj.weight.requires_grad_(False)
        pos = torch.arange(seq, dtype=torch.long).reshape(1, seq)
        cos_t, sin_t = Qwen3_5TextRotaryEmbedding(cfg)(hidden_ref, pos)
        cos_t, sin_t = cos_t.to(hidden_ref.dtype), sin_t.to(hidden_ref.dtype)
        mask = torch.ones(1, 1, seq, seq, dtype=torch.bool).tril()

    attach = AttnSeg(layer, cos_t, sin_t, mask).eval()
    mlp = MlpSeg(layer).eval()
    ref_attn = attach(hidden_ref)
    ref_out = mlp(hidden_ref, ref_attn)

    apath = os.path.join(OUT, f"L{li}_attn_seq{seq}.onnx")
    bpath = os.path.join(OUT, f"L{li}_mlp_seq{seq}.onnx")
    ashapes = {"hidden": [1, seq, cfg.hidden_size]}
    bshapes = {"hidden": [1, seq, cfg.hidden_size], "attn": [1, seq, cfg.hidden_size]}
    # linear 层走 hybrid、或强制整段 attention CPU 时，NPU 只跑 MLP。
    cpu_linear = hybrid_linear and cfg.layer_types[li] == "linear_attention"
    cpu_attn = hybrid_attn or cpu_linear
    asp_f16 = bsp_f16 = None
    ast = bst = None
    if cpu_attn:
        asp, an, amb = None, 0, 0.0
        attn_meta = {}
    else:
        asp_f16, an, amb = export(attach, (hidden_ref,), ["hidden"], apath, ashapes)
        asp, ast = maybe_int8(asp_f16, int8 and int8_attn)
    bsp_f16, bn, bmb = export(mlp, (hidden_ref, ref_attn), ["hidden", "attn"], bpath, bshapes)
    bsp, bst = maybe_int8(bsp_f16, int8)
    export_s = time.time() - t0 - load_s
    print(f"[L{li}] load={load_s:.1f}s export={export_s:.1f}s "
          f"attn={an}n/{amb:.1f}MB mlp={bn}n/{bmb:.1f}MB "
          f"hybrid_linear={cpu_linear} hybrid_attn={cpu_attn} int8={int8}", flush=True)

    import npuforge as nf
    proc = psutil.Process()
    peak = proc.memory_info().rss

    if cpu_attn:
        # 真实 hybrid：CPU attention 吃的是上一段 NPU 传来的 hidden，而不是干净参考输入。
        attn = attach(torch.from_numpy(hidden_npu).to(hidden_ref.dtype)).float().numpy()
        ca_s = ra_s = 0.0
    else:
        t0 = time.time()
        na = nf.load(asp, device=dev)
        ca_s = time.time() - t0
        t0 = time.time()
        attn = np.asarray(next(iter(na.run({"hidden": hidden_npu}).values())))
        ra_s = time.time() - t0
        attn_meta = next(iter(na._compiled.values())).meta
        na.close()
        del na
    peak = max(peak, proc.memory_info().rss)

    t0 = time.time()
    nb = nf.load(bsp, device=dev)
    cb_s = time.time() - t0
    t0 = time.time()
    out = np.asarray(next(iter(nb.run({"hidden": hidden_npu, "attn": attn}).values())))
    rb_s = time.time() - t0
    mlp_meta = next(iter(nb._compiled.values())).meta
    nb.close()
    del nb
    peak = max(peak, proc.memory_info().rss)

    ca = cos(attn, ref_attn.float().numpy())
    co = cos(out, ref_out.float().numpy())
    rec = {
        "layer": li, "type": cfg.layer_types[li],
        "attn_backend": "cpu" if cpu_attn else dev,
        "attn_cos": round(ca, 7), "out_cos": round(co, 7),
        "attn_max_abs": round(float(np.max(np.abs(attn - ref_attn.float().numpy()))), 6),
        "out_max_abs": round(float(np.max(np.abs(out - ref_out.float().numpy()))), 6),
        "attn_nodes": an, "mlp_nodes": bn, "attn_onnx_mb": round(amb, 1), "mlp_onnx_mb": round(bmb, 1),
        "int8": int8, "int8_attn": int8_attn, "hybrid_attn": hybrid_attn,
        "attn_qdq_mb": (ast or {}).get("int8_mb"), "mlp_qdq_mb": (bst or {}).get("int8_mb"),
        "attn_npu_mb": meta_mb(attn_meta) if attn_meta else 0.0,
        "mlp_npu_mb": meta_mb(mlp_meta),
        "load_s": round(load_s, 1), "export_s": round(export_s, 1),
        "attn_compile_s": round(ca_s, 2), "attn_run_s": round(ra_s, 3),
        "mlp_compile_s": round(cb_s, 2), "mlp_run_s": round(rb_s, 3),
        "rss_mb": round(peak / 2**20, 1),
    }
    if not keep_onnx:
        for p in (apath, asp_f16, asp, bpath, bsp_f16, bsp):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except FileNotFoundError:
                    pass
    del layer, attach, mlp
    gc.collect()
    return ref_out.detach().clone(), out, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=16)
    ap.add_argument("--layers", default="0-3", help="例如 0-3 或 0,3,7,31")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--device", default="npu", choices=["npu", "cpu"])
    ap.add_argument("--linear-impl", default="chunk", choices=["chunk", "recurrent"],
                    help="linear attention 的预填充算法；chunk 更准，recurrent 更省图")
    ap.add_argument("--hybrid-linear", action="store_true",
                    help="linear attention 整段由 CPU 跑，NPU 只跑 MLP，避免 32 层数值漂移")
    ap.add_argument("--hybrid-attn", action="store_true",
                    help="所有 attention 段都由 CPU 跑，NPU 只跑 MLP（最高精度、最低 NPU 覆盖）")
    ap.add_argument("--int8", action="store_true",
                    help="把 MLP MatMul 权重改成 int8+DequantizeLinear；attention 默认仍 f16")
    ap.add_argument("--int8-attn", action="store_true",
                    help="同时把 attention 段 MatMul 权重也 int8 化（精度更低）")
    ap.add_argument("--keep-onnx", action="store_true")
    ap.add_argument("--save-hidden", action="store_true",
                    help="保存最终 hidden_ref/hidden_npu，供 logits 对拍")
    ap.add_argument("--continue-on-error", action="store_true")
    args = ap.parse_args()
    seq = args.seq
    cfg = cfg_9b_32()
    layers = parse_layers(args.layers)
    linear_impl = args.linear_impl
    if args.int8:
        os.environ["NPUFORGE_KEEP_QDQ"] = "1"
    os.makedirs(OUT, exist_ok=True)

    torch.manual_seed(20261214)
    hdtype = torch.float32 if args.dtype == "float32" else torch.float16
    h0 = torch.randn(1, seq, cfg.hidden_size, dtype=hdtype) * 0.02
    hidden_ref = h0.clone()
    hidden_npu = h0.numpy().copy()
    results = []
    t_start = time.time()
    for li in layers:
        print(f"\n=== layer {li}/{layers[-1]} ({cfg.layer_types[li]}) ===", flush=True)
        try:
            hidden_ref, hidden_npu, rec = run_one(
                li, hidden_ref, hidden_npu, seq, cfg, args.keep_onnx, args.device,
                linear_impl, args.hybrid_linear, args.int8, args.int8_attn,
                args.hybrid_attn)
            results.append(rec)
            print(f"[L{li}] attn_cos={rec['attn_cos']:.7f} out_cos={rec['out_cos']:.7f} "
                  f"npu={rec['attn_npu_mb']}/{rec['mlp_npu_mb']}MB", flush=True)
        except Exception as e:
            rec = {"layer": li, "type": cfg.layer_types[li], "error": repr(e),
                   "traceback": traceback.format_exc()[-1600:]}
            results.append(rec)
            print(f"[L{li}] FAILED: {e}", flush=True)
            if not args.continue_on_error:
                raise
            # 用 CPU 参考继续，保证后续层还能走
            layer = load_layer(li, dtype=hidden_ref.dtype)
            if cfg.layer_types[li] == "linear_attention":
                layer.linear_attn.chunk_gated_delta_rule = linear_rule(linear_impl)
                layer.linear_attn.conv1d = C2d(layer.linear_attn.conv1d)
                cos_t = sin_t = mask = None
            else:
                pos = torch.arange(seq, dtype=torch.long).reshape(1, seq)
                cos_t, sin_t = Qwen3_5TextRotaryEmbedding(cfg)(hidden_ref, pos)
                cos_t, sin_t = cos_t.to(hidden_ref.dtype), sin_t.to(hidden_ref.dtype)
                mask = torch.ones(1, 1, seq, seq, dtype=torch.bool).tril()
            attach = AttnSeg(layer, cos_t, sin_t, mask).eval()
            ref_out = MlpSeg(layer).eval()(hidden_ref, attach(hidden_ref))
            hidden_ref = ref_out.detach().clone()
            hidden_npu = ref_out.float().numpy()
            del layer, attach
            gc.collect()

    # 只比较最终 hidden；不把 2GB 词表投影塞进本轮。
    if args.save_hidden:
        tag = f"seq{seq}_L{layers[0]}-{layers[-1]}_{args.dtype}"
        np.save(os.path.join(OUT, f"hidden_{tag}_ref.npy"), hidden_ref.float().numpy())
        np.save(os.path.join(OUT, f"hidden_{tag}_npu.npy"), hidden_npu)
    summary = {
        "model": "qwen3.5-9b", "seq": seq, "device": args.device,
        "layers": layers, "layer_count": len(layers),
        "linear_impl": linear_impl, "hybrid_linear": args.hybrid_linear, "int8": args.int8,
        "int8_attn": args.int8_attn, "hybrid_attn": args.hybrid_attn,
        "elapsed_s": round(time.time() - t_start, 1),
        "final_hidden_cos": round(cos(hidden_npu, hidden_ref.float().numpy()), 7),
        "final_hidden_max_abs": round(
            float(np.max(np.abs(hidden_npu - hidden_ref.float().numpy()))), 6),
        "layer_results": results,
    }
    path = os.path.join(OUT, f"stream_seq{seq}_L{layers[0]}-{layers[-1]}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[done] final_hidden_cos={summary['final_hidden_cos']:.7f} "
          f"elapsed={summary['elapsed_s']}s -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

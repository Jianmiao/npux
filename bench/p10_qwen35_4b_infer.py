"""Qwen3.5-4B 全模型推理：32 层 NPU 链 + CPU 词头，输出 logits 并与 PyTorch 对拍。

用法：
  .venv\\Scripts\\python.exe bench\\p10_qwen35_4b_infer.py --seq 8
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transformers.models.qwen3_5.modeling_qwen3_5 as qmod  # noqa: E402
from qwen35_4b_probe import C2d, LayerWrap, MODEL, OUT  # noqa: E402


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=8)
    args = ap.parse_args()
    seq = args.seq

    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    t = time.time()
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, low_cpu_mem_usage=True,
        attn_implementation="eager")
    model.eval()
    tok = AutoTokenizer.from_pretrained(MODEL)
    print(f"[load] {time.time() - t:.1f}s", flush=True)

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

    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.chunk_gated_delta_rule = recurrent
            if hasattr(layer.linear_attn, "conv1d"):
                layer.linear_attn.conv1d = C2d(layer.linear_attn.conv1d)

    text = "你好，介绍一下你自己"
    ids = tok(text, return_tensors="pt").input_ids
    if ids.shape[1] > seq:
        ids = ids[:, :seq]
    else:
        pad = torch.full((1, seq - ids.shape[1]), tok.pad_token_id or 0, dtype=ids.dtype)
        ids = torch.cat([ids, pad], dim=1)
    print("[ids]", ids.tolist(), flush=True)

    hidden = model.model.embed_tokens(ids).detach().to(torch.float16)
    ref = hidden.clone()
    pos = torch.arange(seq, dtype=torch.long).reshape(1, seq)
    cosv, sinv = model.model.rotary_emb(hidden, pos)

    import onnx
    import npuforge as nf

    per = []
    for li in range(len(model.model.layers)):
        layer = model.model.layers[li]
        mask = None
        if layer.layer_type == "full_attention":
            mask = torch.ones(1, 1, seq, seq, dtype=torch.bool).tril()
        p = os.path.join(OUT, f"chain_L{li}_seq{seq}_sim.onnx")
        if not os.path.exists(p):
            raise FileNotFoundError(p)

        t = time.time()
        net = nf.load(p, device="npu")
        yn = np.asarray(next(iter(net.run({"hidden": hidden.numpy()}).values())))
        net.close()
        del net
        gc.collect()
        hidden = torch.from_numpy(yn.astype(np.float16))

        with torch.no_grad():
            ref = LayerWrap(layer, cosv, sinv, mask).eval()(ref)
        c = cos(hidden.numpy(), ref.float().numpy())
        per.append({"layer": li, "type": layer.layer_type, "cos": c,
                    "sec": time.time() - t})
        if li % 4 == 0 or li == 31:
            print(f"L{li:02d} cos={c:.6f} {time.time() - t:.1f}s", flush=True)

    with torch.no_grad():
        final_n = model.model.norm(hidden.float()).to(torch.float16)
        logits_n = model.lm_head(final_n.half())
        final_r = model.model.norm(ref.float()).to(torch.float16)
        logits_r = model.lm_head(final_r.half())
    print("[logits]", tuple(logits_n.shape), "cos", cos(logits_n.numpy(), logits_r.numpy()),
          "max_abs", float(torch.max(torch.abs(logits_n - logits_r))), flush=True)
    top = torch.topk(logits_n[0, -1].float(), 8).indices.tolist()
    print("[top8]", [(i, tok.decode([i])) for i in top], flush=True)
    with open(os.path.join(OUT, "infer_seq8.json"), "w", encoding="utf-8") as f:
        json.dump({"text": text, "ids": ids.tolist(),
                   "layers": per,
                   "logits_cos": cos(logits_n.numpy(), logits_r.numpy()),
                   "top8": top}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

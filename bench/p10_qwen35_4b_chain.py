"""Qwen3.5-4B 全模型分层 NPU 链路：32 层逐个导出/编译/执行，并逐层对拍。

用法：
  .venv\\Scripts\\python.exe bench\\p10_qwen35_4b_chain.py --seq 8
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
    ap.add_argument("--layers", default="0-31")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    from transformers import Qwen3_5ForCausalLM
    t = time.time()
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, low_cpu_mem_usage=True,
        attn_implementation="eager")
    model.eval()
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

    seq = args.seq
    if "-" in args.layers:
        a, b = args.layers.split("-")
        idxs = list(range(int(a), int(b) + 1))
    else:
        idxs = [int(x) for x in args.layers.split(",")]

    dtype = torch.float16
    hidden = (torch.randn(1, seq, model.config.hidden_size, dtype=dtype) * 0.02)
    pos = torch.arange(seq, dtype=torch.long).reshape(1, seq)
    cosv, sinv = model.model.rotary_emb(hidden, pos)

    import onnx
    import onnxsim
    import npuforge as nf

    results = []
    for li in idxs:
        layer = model.model.layers[li]
        mask = None
        if layer.layer_type == "full_attention":
            mask = torch.ones(1, 1, seq, seq, dtype=torch.bool).tril()
        p = os.path.join(OUT, f"chain_L{li}_seq{seq}_sim.onnx")
        if not os.path.exists(p):
            raw = p.replace("_sim.onnx", ".onnx")
            wrap = LayerWrap(layer, cosv, sinv, mask).eval()
            torch.onnx.export(
                wrap, (hidden,), raw, input_names=["hidden"], output_names=["out"],
                opset_version=17, do_constant_folding=True, dynamo=False)
            ms, _ = onnxsim.simplify(
                onnx.load(raw), input_shapes={"hidden": [1, seq, model.config.hidden_size]})
            onnx.save(ms, p)
            del wrap, ms
            gc.collect()
        # 参考：PyTorch CPU f16
        wrap_ref = LayerWrap(layer, cosv, sinv, mask).eval()
        with torch.no_grad():
            ref = wrap_ref(hidden).float().numpy()
        del wrap_ref

        t = time.time()
        net = nf.load(p, device="npu")
        yn = np.asarray(next(iter(net.run({"hidden": hidden.numpy()}).values())))
        dt = time.time() - t
        net.close()
        del net
        gc.collect()

        c = cos(yn, ref)
        mx = float(np.max(np.abs(yn - ref)))
        print(f"L{li:02d} {layer.layer_type:16s} cos={c:.7f} max_abs={mx:.3e} "
              f"compile+run={dt:.1f}s", flush=True)
        results.append({"layer": li, "type": layer.layer_type, "cos": c,
                        "max_abs": mx, "sec": dt})
        hidden = torch.from_numpy(yn.astype(np.float16))

    with open(os.path.join(OUT, f"chain_seq{seq}.json"), "w", encoding="utf-8") as f:
        json.dump({"seq": seq, "layers": results}, f, ensure_ascii=False, indent=2)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()

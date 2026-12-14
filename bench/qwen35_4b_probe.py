"""Qwen3.5-4B 单层探针：按层导出 ONNX → NPUForge 编译 → 与 PyTorch 对拍。

用法：
  .venv\\Scripts\\python.exe bench\\qwen35_4b_probe.py --layers 0,3 --seq 8
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import transformers.models.qwen3_5.modeling_qwen3_5 as qmod  # noqa: E402

MODEL = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
OUT = r"E:\Intel NPU推理后端自建\bench\artifacts\qwen35_4b"


class C2d(nn.Module):
    """Conv1d -> Conv2d(1,k)，避开 vpux 对 GroupConvolution 1D padding 的限制。"""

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,3")
    ap.add_argument("--seq", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    t = time.time()
    from transformers import Qwen3_5ForCausalLM
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, low_cpu_mem_usage=True,
        attn_implementation="eager")
    model.eval()
    print(f"[load] {time.time() - t:.1f}s layers={len(model.model.layers)} "
          f"hidden={model.config.hidden_size}", flush=True)

    # 全局补丁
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
    hidden = torch.randn(1, seq, model.config.hidden_size, dtype=torch.float16) * 0.02
    pos = torch.arange(seq, dtype=torch.long).reshape(1, seq)
    cos, sin = model.model.rotary_emb(hidden, pos)
    print(f"[rope] cos={tuple(cos.shape)} sin={tuple(sin.shape)}", flush=True)

    import onnx
    import onnxsim
    import npuforge as nf

    for li in [int(x) for x in args.layers.split(",")]:
        layer = model.model.layers[li]
        mask = None
        if layer.layer_type == "full_attention":
            mask = torch.ones(1, 1, seq, seq, dtype=torch.bool).tril()
        wrap = LayerWrap(layer, cos, sin, mask).eval()
        with torch.no_grad():
            ref = wrap(hidden).float().numpy()
        p = os.path.join(OUT, f"layer{li}_seq{seq}.onnx")
        torch.onnx.export(
            wrap, (hidden,), p, input_names=["hidden"], output_names=["out"],
            opset_version=17, do_constant_folding=True, dynamo=False)
        print(f"[export] L{li} {os.path.getsize(p) / 1e6:.1f} MB", flush=True)
        ms, ok = onnxsim.simplify(onnx.load(p), input_shapes={"hidden": [1, seq, model.config.hidden_size]})
        sp = p.replace(".onnx", "_sim.onnx")
        onnx.save(ms, sp)
        print(f"[sim] L{li} nodes={len(ms.graph.node)} {os.path.getsize(sp) / 1e6:.1f} MB", flush=True)

        t = time.time()
        net = nf.load(sp, device="npu")
        y = np.asarray(next(iter(net.run({"hidden": hidden.numpy()}).values())))
        a = y.ravel().astype(np.float64)
        b = ref.ravel().astype(np.float64)
        cs = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        mx = float(np.max(np.abs(y - ref)))
        print(f"[npu] L{li} compile+run {time.time() - t:.1f}s cos={cs:.7f} max_abs={mx:.3e}", flush=True)


if __name__ == "__main__":
    main()

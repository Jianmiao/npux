"""探针：full-attention 层导出带 mask 输入，NPU 能否编译并接受不同 mask。"""
import os, sys, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transformers.models.qwen3_5.modeling_qwen3_5 as qmod
from qwen35_4b_probe import C2d, MODEL, OUT

SEQ = 8
LI = 3


class WrapMask(nn.Module):
    def __init__(self, layer, cos, sin):
        super().__init__()
        self.layer = layer
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, hidden, mask):
        return self.layer(hidden, (self.cos, self.sin), mask, None)


def main():
    from transformers import Qwen3_5ForCausalLM
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, low_cpu_mem_usage=True, attn_implementation="eager").eval()
    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.chunk_gated_delta_rule = lambda *a, **k: qmod.torch_recurrent_gated_delta_rule(*a, **k)
            if hasattr(layer.linear_attn, "conv1d"):
                layer.linear_attn.conv1d = C2d(layer.linear_attn.conv1d)

    hidden = torch.randn(1, SEQ, model.config.hidden_size, dtype=torch.float16) * 0.02
    pos = torch.arange(SEQ).reshape(1, SEQ)
    cos, sin = model.model.rotary_emb(hidden, pos)
    layer = model.model.layers[LI]
    wrap = WrapMask(layer, cos, sin).eval()
    mask = torch.ones(1, 1, SEQ, SEQ, dtype=torch.bool).tril()

    import onnx, onnxsim, npuforge as nf
    raw = os.path.join(OUT, f"maskprobe_L{LI}_seq{SEQ}.onnx")
    torch.onnx.export(wrap, (hidden, mask), raw, input_names=["hidden", "mask"],
                      output_names=["out"], opset_version=17, do_constant_folding=True, dynamo=False)
    ms, ok = onnxsim.simplify(onnx.load(raw), input_shapes={"hidden": [1, SEQ, model.config.hidden_size],
                                                           "mask": [1, 1, SEQ, SEQ]})
    print("simplify", ok, [i.name for i in ms.graph.input], flush=True)
    onnx.save(ms, raw)
    t = time.time()
    net = nf.load(raw, device="npu")
    print("npu compile", round(time.time() - t, 1), flush=True)
    out = net.run({"hidden": hidden.numpy(), "mask": mask.numpy()})
    y = np.asarray(list(out.values())[0])
    print("run ok", y.shape, flush=True)
    # 换一个 pad mask，验证输入可变
    m2 = torch.ones(1, 1, SEQ, SEQ, dtype=torch.bool).tril()
    m2[:, :, :, 4:] = False
    y2 = np.asarray(list(net.run({"hidden": hidden.numpy(), "mask": m2.numpy()}).values())[0])
    print("mask2 delta", float(np.abs(y2 - y).max()), flush=True)
    net.close()


if __name__ == "__main__":
    main()

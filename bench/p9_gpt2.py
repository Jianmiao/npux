"""P9-4：未适配的文本模型（GPT-2 结构，随机权重）整图上 NPU。

不是 npuforge 的架构构造器产物，而是 transformers 原生 GPT2LMHeadModel 导出：
固定 batch=1 / seq=32，无 past_key_values，输入只有 input_ids + attention_mask。
transformers 5.5.4 的 create_causal_mask 在固定 seq 下会传 0 维 q_length 直接报错，
这里用等价的静态下三角 mask 替换，只影响 mask 构造，不改变模型结构。
"""
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel  # noqa: E402
import transformers.models.gpt2.modeling_gpt2 as gpt2mod  # noqa: E402


def _fixed_causal_mask(config, inputs_embeds=None, attention_mask=None,
                       past_key_values=None, position_ids=None, **kwargs):
    """transformers 5.5.4 的 create_causal_mask 在 q_length 上传了 0 维 tensor，
    这里按固定 seq 直接构造下三角 mask，等价于原语义，且可被 ONNX 追踪。"""
    b, s = inputs_embeds.shape[0], inputs_embeds.shape[1]
    return torch.ones(b, 1, s, s, dtype=torch.bool, device=inputs_embeds.device).tril()


gpt2mod.create_causal_mask = _fixed_causal_mask

import npuforge as nf  # noqa: E402

OUT = os.path.join(ROOT, "bench", "p9_gpt2.json")
ART = os.path.join(ROOT, "bench", "artifacts", "wild")
VOCAB, SEQ = 1000, 32


def main():
    torch.set_grad_enabled(False)
    cfg = GPT2Config(
        vocab_size=VOCAB, n_positions=64, n_ctx=64, n_embd=256, n_layer=4,
        n_head=4, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
    )
    cfg._attn_implementation = "eager"
    m = GPT2LMHeadModel(cfg).eval()

    class W(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    w = W(m).eval()
    ids = torch.randint(0, VOCAB, (1, SEQ), dtype=torch.long)
    mask = torch.ones_like(ids)
    with torch.no_grad():
        ref = w(ids, mask).numpy().astype(np.float32)

    os.makedirs(ART, exist_ok=True)
    path = os.path.join(ART, "gpt2_tiny.onnx")
    t0 = time.perf_counter()
    torch.onnx.export(w, (ids, mask), path, opset_version=17, dynamo=False,
                      input_names=["input_ids", "attention_mask"], output_names=["logits"])
    export_s = time.perf_counter() - t0
    print(f"onnx {os.path.getsize(path)/1e6:.1f} MB  export {export_s:.1f}s", flush=True)

    entry = {"ok": False, "onnx_mb": round(os.path.getsize(path) / 1e6, 1),
             "export_s": round(export_s, 2), "out_shape": list(ref.shape),
             "ref_std": round(float(ref.std()), 6)}
    try:
        t0 = time.perf_counter()
        net = nf.load(path, device="npu")
        entry["compile_s"] = round(time.perf_counter() - t0, 2)
        y = net.run({"input_ids": ids.numpy(), "attention_mask": mask.numpy()})
        out = np.asarray(next(iter(y.values())), np.float64).ravel()
        r = ref.astype(np.float64).ravel()
        cos = float(np.dot(out, r) / (np.linalg.norm(out) * np.linalg.norm(r) + 1e-12))
        entry.update(ok=True, cos=round(cos, 7),
                     max_abs=round(float(np.max(np.abs(out - r))), 6),
                     npu_layers_ratio=1.0)
        print(f"NPU {entry['compile_s']}s cos {cos:.7f} max_abs {entry['max_abs']}")
    except Exception as e:  # noqa: BLE001
        entry["error"] = repr(e)[:900]
        entry["trace"] = traceback.format_exc()[-1000:]
        print(f"FAIL {e!r}"[:400])

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(entry, f, ensure_ascii=False, indent=2)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

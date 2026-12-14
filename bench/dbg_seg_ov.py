"""把一个 attention 段导出后同时用 NPU / OV CPU 对拍，定位是图错还是 NPU 错。"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bench.p11_qwen35_9b_stream import (  # noqa: E402
    OUT, AttnSeg, C2d, cfg_9b_32, export, linear_rule, load_layer,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding  # noqa: E402


def main():
    li = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    seq = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    impl = sys.argv[3] if len(sys.argv) > 3 else "chunk"
    cfg = cfg_9b_32()
    torch.manual_seed(20261214)
    h = torch.randn(1, seq, cfg.hidden_size, dtype=torch.float16) * 0.02
    layer = load_layer(li, dtype=torch.float16)
    if cfg.layer_types[li] == "linear_attention":
        layer.linear_attn.chunk_gated_delta_rule = linear_rule(impl)
        layer.linear_attn.conv1d = C2d(layer.linear_attn.conv1d)
        cos_t = sin_t = None
        mask = None
    else:
        pos = torch.arange(seq, dtype=torch.long).reshape(1, seq)
        cos_t, sin_t = Qwen3_5TextRotaryEmbedding(cfg)(h, pos)
        cos_t, sin_t = cos_t.to(torch.float16), sin_t.to(torch.float16)
        mask = torch.ones(1, 1, seq, seq, dtype=torch.bool).tril()
    att = AttnSeg(layer, cos_t, sin_t, mask).eval()
    with torch.no_grad():
        ref = att(h).float().numpy()
    path = os.path.join(OUT, f"dbg_L{li}_attn_seq{seq}_{impl}.onnx")
    sp, n, mb = export(att, (h,), ["hidden"], path, {"hidden": [1, seq, cfg.hidden_size]})
    np.save(os.path.join(OUT, f"dbg_L{li}_seq{seq}_hidden.npy"), h.numpy())
    np.save(os.path.join(OUT, f"dbg_L{li}_seq{seq}_ref.npy"), ref)
    print(f"exported {sp} {n}n {mb:.1f}MB", flush=True)
    import openvino as ov
    cm = ov.Core().compile_model(ov.Core().read_model(sp), "CPU")
    y = np.asarray(list(cm(h.numpy()).values())[0], dtype=np.float32)
    a, b = y.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    print("ov_cos", float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)),
          "max_abs", float(np.max(np.abs(y - ref))), "ref_std", float(ref.std()), flush=True)
    import npuforge as nf
    m = nf.load(sp, device="npu")
    yn = np.asarray(next(iter(m.run({"hidden": h.numpy()}).values())))
    a, b = yn.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    print("npu_cos", float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)),
          "max_abs", float(np.max(np.abs(yn - ref))), flush=True)
    m.close()


if __name__ == "__main__":
    main()

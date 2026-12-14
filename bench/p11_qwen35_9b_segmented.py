"""P11-M1：9B 单层两段 NPU（attention 段 / MLP 段），绕开跨段融合。

背景：整层单图 cos 0.83，但把 attention 输出暴露成图输出后，attention 段
cos 0.9995、最终 out cos 0.9954；说明 vpux 把 linear attention 和 MLP
跨段融合时数值坏了。生产上不必把 attention 当最终输出，只要切成两段、
中间经 host 走一趟（每层 64KB 级），两段各自都准。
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
from bench.p11_qwen35_9b_real_probe import load_real_layer  # noqa: E402
from bench.p11_qwen35_9b_probe import C2d  # noqa: E402

OUT = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b", "segmented")
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)


class AttnSeg(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden):
        h = self.layer.input_layernorm(hidden)
        return self.layer.linear_attn(h, None, None)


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


def cos(a, b):
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=8)
    args = ap.parse_args()
    seq = args.seq
    layer = load_real_layer(0)
    layer.linear_attn.conv1d = C2d(layer.linear_attn.conv1d)
    torch.manual_seed(20261214)
    hidden = torch.randn(1, seq, 4096, dtype=torch.float16) * 0.02
    ref_attn = layer.linear_attn(layer.input_layernorm(hidden), None, None)
    ref_out = layer(hidden, (None, None), None, None)

    a_mod, b_mod = AttnSeg(layer).eval(), MlpSeg(layer).eval()
    apath = os.path.join(OUT, f"attn_seq{seq}.onnx")
    bpath = os.path.join(OUT, f"mlp_seq{seq}.onnx")
    asp, an, amb = export(a_mod, (hidden,), ["hidden"], apath,
                          {"hidden": [1, seq, 4096]})
    bsp, bn, bmb = export(b_mod, (hidden, ref_attn), ["hidden", "attn"], bpath,
                          {"hidden": [1, seq, 4096], "attn": [1, seq, 4096]})
    print(f"[export] attn nodes={an} {amb:.1f}MB, mlp nodes={bn} {bmb:.1f}MB", flush=True)

    proc = psutil.Process()
    peak = proc.memory_info().rss
    import npuforge as nf
    t0 = time.time()
    na = nf.load(asp, device="npu")
    ta = time.time() - t0
    t0 = time.time()
    attn = np.asarray(next(iter(na.run({"hidden": hidden.numpy()}).values())))
    ra = time.time() - t0
    t0 = time.time()
    na.run({"hidden": hidden.numpy()})
    ra2 = time.time() - t0
    attn_meta = next(iter(na._compiled.values())).meta
    na.close()
    peak = max(peak, proc.memory_info().rss)

    t0 = time.time()
    nb = nf.load(bsp, device="npu")
    tb = time.time() - t0
    t0 = time.time()
    out = np.asarray(next(iter(nb.run({"hidden": hidden.numpy(), "attn": attn}).values())))
    rb = time.time() - t0
    t0 = time.time()
    nb.run({"hidden": hidden.numpy(), "attn": attn})
    rb2 = time.time() - t0
    mlp_meta = next(iter(nb._compiled.values())).meta
    nb.close()
    peak = max(peak, proc.memory_info().rss)

    # NpuCompiled.meta 里有 blob/weights 字节数；取每个段的最大值作为 NPU 侧驻留量。
    def meta_mb(m):
        return round(max(m.get("blob_bytes", 0), m.get("weights_bytes", 0)) / 2**20, 1)
    attn_npu_mb, mlp_npu_mb = meta_mb(attn_meta), meta_mb(mlp_meta)

    ca, co = cos(attn, ref_attn.float().numpy()), cos(out, ref_out.float().numpy())
    d = {"model": "qwen3.5-9b", "weights": "gguf_blk.0_dequant_f16", "seq": seq,
         "segments": 2, "attn_cos": round(ca, 7), "out_cos": round(co, 7),
         "attn_max_abs": round(float(np.max(np.abs(attn - ref_attn.float().numpy()))), 6),
         "out_max_abs": round(float(np.max(np.abs(out - ref_out.float().numpy()))), 6),
         "attn_nodes": an, "mlp_nodes": bn, "attn_onnx_mb": round(amb, 1),
         "mlp_onnx_mb": round(bmb, 1),
         "attn_compile_s": round(ta, 2), "attn_run_s": round(ra, 3),
         "attn_run2_s": round(ra2, 3),
         "mlp_compile_s": round(tb, 2), "mlp_run_s": round(rb, 3),
         "mlp_run2_s": round(rb2, 3),
         "attn_npu_mb": attn_npu_mb, "mlp_npu_mb": mlp_npu_mb,
         "rss_mb": round(peak / 2**20, 1)}
    print(json.dumps(d, ensure_ascii=False), flush=True)
    with open(os.path.join(OUT, f"summary_seq{seq}.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

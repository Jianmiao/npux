"""Z4-22 真实 SDXL CLIP-L Text Encoder 首次零编译实机验收。

从 checkpoint ``conditioner.embedders.0.transformer.text_model.*`` 加载
CLIP ViT-L/14 文本编码器（12 层、hidden=768、heads=12、seq=77、vocab=49408，
quick_gelu，因果 mask）包装为固定 shape ``torch.nn.Module``，经
``TorchExportRunner.from_module(..., zero_compile=True)`` 零编译执行。

跑法：
    .\\.venv\\Scripts\\python.exe bench\\z2_clip_bench.py --json docs\\z2_clip_bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

KDIR = os.path.join(ROOT, "artifacts", "zero_kernels")
CKPT_CANDIDATES = [
    r"H:\Stablediffusion模型\checkpoint\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors",
    r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors",
]
PREFIX = "conditioner.embedders.0.transformer.text_model."


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _pick_ckpt(path: str | None) -> str:
    if path:
        return path
    for p in CKPT_CANDIDATES:
        if os.path.isfile(p):
            return p
    raise SystemExit("找不到 SDXL checkpoint，请用 --ckpt 指定")


def _load_clip_weights(ckpt: str):
    from safetensors import safe_open

    w = {}
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        for key in f.keys():
            if not key.startswith(PREFIX):
                continue
            name = key[len(PREFIX):]
            if name.endswith("position_ids"):
                continue
            w[name] = f.get_tensor(key).detach().float().clone()
    if len(w) != 196:
        raise SystemExit(f"CLIP-L 权重数量异常: {len(w)}（期望 196）")
    return w


def _build_clip_module(ckpt: str):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    weights = _load_clip_weights(ckpt)

    class ClipTextModule(nn.Module):
        def __init__(self, w, layers=12, hidden=768, heads=12, seq=77):
            super().__init__()
            self.layers = layers
            self.hidden = hidden
            self.heads = heads
            self.seq = seq
            for name, t in w.items():
                self.register_parameter(
                    "w_" + name.replace(".", "__"),
                    nn.Parameter(t.detach().float().clone(), requires_grad=False),
                )

        def _p(self, name):
            return getattr(self, "w_" + name.replace(".", "__"))

        @staticmethod
        def _quick_gelu(x):
            return x * torch.sigmoid(1.702 * x)

        def forward(self, input_ids, causal_mask):
            p = "embeddings."
            h = (F.embedding(input_ids, self._p(p + "token_embedding.weight"))
                 + self._p(p + "position_embedding.weight"))
            pfx = "encoder.layers."
            for i in range(self.layers):
                p = pfx + str(i) + "."
                residual = h
                h = F.layer_norm(h, (self.hidden,), self._p(p + "layer_norm1.weight"),
                                 self._p(p + "layer_norm1.bias"), eps=1e-5)
                q = F.linear(h, self._p(p + "self_attn.q_proj.weight"),
                             self._p(p + "self_attn.q_proj.bias"))
                k = F.linear(h, self._p(p + "self_attn.k_proj.weight"),
                             self._p(p + "self_attn.k_proj.bias"))
                v = F.linear(h, self._p(p + "self_attn.v_proj.weight"),
                             self._p(p + "self_attn.v_proj.bias"))
                q = q.reshape(1, self.seq, self.heads, self.hidden // self.heads).transpose(1, 2)
                k = k.reshape(1, self.seq, self.heads, self.hidden // self.heads).transpose(1, 2)
                v = v.reshape(1, self.seq, self.heads, self.hidden // self.heads).transpose(1, 2)
                scores = torch.matmul(q, k.transpose(-2, -1)) * (self.hidden // self.heads) ** -0.5
                scores = scores + causal_mask
                probs = torch.softmax(scores, dim=-1)
                attn = torch.matmul(probs, v)
                attn = attn.transpose(1, 2).reshape(1, self.seq, self.hidden)
                h = residual + F.linear(attn, self._p(p + "self_attn.out_proj.weight"),
                                        self._p(p + "self_attn.out_proj.bias"))
                residual = h
                h = F.layer_norm(h, (self.hidden,), self._p(p + "layer_norm2.weight"),
                                 self._p(p + "layer_norm2.bias"), eps=1e-5)
                h = F.linear(h, self._p(p + "mlp.fc1.weight"), self._p(p + "mlp.fc1.bias"))
                h = self._quick_gelu(h)
                h = F.linear(h, self._p(p + "mlp.fc2.weight"), self._p(p + "mlp.fc2.bias"))
                h = residual + h
            h = F.layer_norm(h, (self.hidden,), self._p("final_layer_norm.weight"),
                             self._p("final_layer_norm.bias"), eps=1e-5)
            return h

    return ClipTextModule(weights).eval(), len(weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import torch

    from npux.frontend.torch_export import TorchExportRunner

    ckpt = _pick_ckpt(args.ckpt)
    mod, nw = _build_clip_module(ckpt)
    rng = np.random.default_rng(args.seed)
    ids = torch.from_numpy(rng.integers(0, 49408, size=(1, 77), dtype=np.int64))
    mask_np = np.triu(np.full((1, 1, 77, 77), -1e9, dtype=np.float32), k=1)
    mask = torch.from_numpy(mask_np)
    feeds = (ids, mask)

    with torch.no_grad():
        t0 = time.perf_counter()
        ref = mod(*feeds)
        torch_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    runner = TorchExportRunner.from_module(
        mod, feeds, zero_compile=True, strict=False, bucketing=False,
        zero_kernel_dir=KDIR,
    )
    export_s = time.perf_counter() - t0
    if runner.degraded:
        raise SystemExit(f"TorchExportRunner degraded: {runner.degrade_reason}")

    with torch.no_grad():
        t0 = time.perf_counter()
        out = runner.run(*feeds)
        first_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out2 = runner.run(*feeds)
        second_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out3 = runner.run(*feeds)
        third_s = time.perf_counter() - t0

    summary = runner.summary()
    zr = summary.get("zero_runtime") or {}
    a = ref.detach().cpu().numpy()
    b = out.detach().cpu().numpy()
    b2 = out2.detach().cpu().numpy()
    b3 = out3.detach().cpu().numpy()
    rep = {
        "stage": "Z4-22",
        "title": "真实 SDXL CLIP-L Text Encoder 首次零编译实机验收",
        "model": "Checkpoint conditioner.embedders.0.transformer.text_model (CLIP ViT-L/14 text encoder, 12 layers, hidden 768, seq 77, quick_gelu)",
        "checkpoint": ckpt,
        "input_ids_shape": [1, 77],
        "causal_mask_shape": [1, 1, 77, 77],
        "output_shape": list(b.shape),
        "weight_tensors": nw,
        "input_seed": args.seed,
        "kernel_dir": KDIR,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "vcl_loaded": "npux.vcl" in sys.modules,
        "compiler_backend_loaded": "npux.backends.npu" in sys.modules,
        "compile_calls": int(zr.get("compile_calls", -1)),
        "export_build_s": round(export_s, 4),
        "torch_cpu_ms": round(torch_ms, 3),
        "first_run_s": round(first_s, 4),
        "second_run_s": round(second_s, 4),
        "third_run_s": round(third_s, 4),
        "repeat_maxabs": float(np.abs(b - b2).max()),
        "repeat3_maxabs": float(np.abs(b - b3).max()),
        "cos": _cos(b, a),
        "maxabs": float(np.abs(b - a).max()),
        "coverage_ops": int(zr.get("supported_count", len(summary.get("operators", [])))),
        "zero_runtime": zr,
        "trace": summary.get("trace"),
        "degraded": bool(summary.get("degraded", False)),
    }
    print(f"[clip_text_l] first={rep['first_run_s']}s second={rep['second_run_s']}s "
          f"third={rep['third_run_s']}s cos={rep['cos']:.8f} maxabs={rep['maxabs']:.6g} "
          f"calls={zr.get('kernel_calls')} compile_calls={rep['compile_calls']} "
          f"coverage={zr.get('coverage')} ops={rep['coverage_ops']}", flush=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fp:
            json.dump(rep, fp, ensure_ascii=False, indent=2)
        print(f"-> {args.json}")


if __name__ == "__main__":
    main()
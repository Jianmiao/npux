"""Z4-7 真实 SDXL UNet SpatialTransformer 子图首次零编译验收。

从 SDXL checkpoint 的 ``model.diffusion_model.middle_block.1`` 懒加载真实权重
（可选前 N 个 ``transformer_blocks``，默认全部 10 个 BasicTransformerBlock，
含 self-attn / cross-attn / GEGLU FFN / 3×LayerNorm，外加外层 GroupNorm +
proj_in/proj_out 线性投影（use_linear_projection）+ residual），输入
``(1,1280,8,8)`` 与随机 context ``(1,77,2048)``，经
``TorchExportRunner.from_module(..., zero_compile=True)`` 导出为 IR，首次执行
只加载 ``artifacts/zero_kernels`` 预编译内核，不调用 VCL 编译器。

跑法：
    .\\.venv\\Scripts\\python.exe bench\\z2_unet_bench.py --blocks 1 --latent 8 --json docs\\z2_unet_bench.json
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

KDIR = os.environ.get("NPUX_ZERO_KERNEL_DIR") or os.path.join(ROOT, "artifacts", "zero_kernels")
CKPT_CANDIDATES = [
    r"H:\Stablediffusion模型\checkpoint\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors",
    r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors",
]
PREFIX = "model.diffusion_model.middle_block.1."
OUTER_KEYS = (
    "norm.weight", "norm.bias",
    "proj_in.weight", "proj_in.bias",
    "proj_out.weight", "proj_out.bias",
)
BLOCK_SUFFIXES = (
    "norm1.weight", "norm1.bias",
    "norm2.weight", "norm2.bias",
    "norm3.weight", "norm3.bias",
    "attn1.to_q.weight", "attn1.to_k.weight", "attn1.to_v.weight",
    "attn1.to_out.0.weight", "attn1.to_out.0.bias",
    "attn2.to_q.weight", "attn2.to_k.weight", "attn2.to_v.weight",
    "attn2.to_out.0.weight", "attn2.to_out.0.bias",
    "ff.net.0.proj.weight", "ff.net.0.proj.bias",
    "ff.net.2.weight", "ff.net.2.bias",
)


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


def _load_weights(ckpt: str, n_blocks: int):
    """只读需要的 UNet middle_block.1 权重，转 fp32，避免整份 6.6GB 载入内存。"""
    from safetensors import safe_open

    w = {}
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in OUTER_KEYS:
            full = PREFIX + k
            if full not in keys:
                raise SystemExit(f"checkpoint 缺少 {full}")
            w["outer." + k] = f.get_tensor(full).float().clone()
        for i in range(n_blocks):
            bp = f"transformer_blocks.{i}."
            for k in BLOCK_SUFFIXES:
                full = PREFIX + bp + k
                if full not in keys:
                    raise SystemExit(f"checkpoint 缺少 {full}")
                w[f"b{i}.{k}"] = f.get_tensor(full).float().clone()
    return w


def _build_unet_transformer_module(ckpt: str, n_blocks: int, latent: int):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    weights = _load_weights(ckpt, n_blocks)
    C = 1280
    HEADS = 20
    HEAD_DIM = 64
    CTX_DIM = 2048
    FF_DIM = 5120

    class SDXLTransformerModule(nn.Module):
        def __init__(self, w):
            super().__init__()
            for name, t in w.items():
                self.register_parameter(
                    "w_" + name.replace(".", "__"),
                    nn.Parameter(t, requires_grad=False),
                )
            self.n_blocks = n_blocks
            self.latent = latent

        def _p(self, name):
            return getattr(self, "w_" + name.replace(".", "__"))

        def _ln(self, x, p):
            return F.layer_norm(x, (C,), self._p(p + ".weight"),
                                self._p(p + ".bias"), 1e-5)

        def _attn(self, x, p, norm_p, context=None):
            h = self._ln(x, norm_p)
            q = F.linear(h, self._p(p + ".to_q.weight"))
            src = h if context is None else context
            k = F.linear(src, self._p(p + ".to_k.weight"))
            v = F.linear(src, self._p(p + ".to_v.weight"))
            b, n, _ = (int(s) for s in q.shape)
            m = int(k.shape[1])
            q = q.reshape(b, n, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
            k = k.reshape(b, m, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
            v = v.reshape(b, m, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
            scores = torch.matmul(q, k.transpose(-1, -2)) * (HEAD_DIM ** -0.5)
            probs = torch.softmax(scores, dim=-1)
            out = torch.matmul(probs, v)
            out = out.permute(0, 2, 1, 3).reshape(b, n, C)
            return F.linear(out, self._p(p + ".to_out.0.weight"),
                            self._p(p + ".to_out.0.bias"))

        def _ff(self, x, p, norm_p):
            h = self._ln(x, norm_p)
            proj = F.linear(h, self._p(p + ".net.0.proj.weight"),
                            self._p(p + ".net.0.proj.bias"))
            val, gate = proj.chunk(2, dim=-1)
            h = val * F.gelu(gate, approximate="tanh")
            return F.linear(h, self._p(p + ".net.2.weight"),
                            self._p(p + ".net.2.bias"))

        def _block(self, x, p, context):
            x = x + self._attn(x, p + ".attn1", p + ".norm1")
            x = x + self._attn(x, p + ".attn2", p + ".norm2", context)
            x = x + self._ff(x, p + ".ff", p + ".norm3")
            return x

        def forward(self, x, context):
            res = x
            h = F.group_norm(x, 32, self._p("outer.norm.weight"),
                             self._p("outer.norm.bias"), 1e-6)
            h = h.permute(0, 2, 3, 1)
            h = F.linear(h, self._p("outer.proj_in.weight"),
                         self._p("outer.proj_in.bias"))
            b, hh, ww, c = (int(s) for s in h.shape)
            h = h.reshape(b, hh * ww, c)
            for i in range(self.n_blocks):
                h = self._block(h, f"b{i}", context)
            h = h.reshape(b, hh, ww, c)
            h = F.linear(h, self._p("outer.proj_out.weight"),
                         self._p("outer.proj_out.bias"))
            h = h.permute(0, 3, 1, 2)
            return h + res

    return SDXLTransformerModule(weights).eval(), len(weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.blocks < 1 or args.blocks > 10:
        raise SystemExit("--blocks 需在 1..10")

    import torch

    from npux.frontend.torch_export import TorchExportRunner

    ckpt = _pick_ckpt(args.ckpt)
    mod, n_tensors = _build_unet_transformer_module(ckpt, args.blocks, args.latent)
    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal((1, 1280, args.latent, args.latent)).astype(np.float32)
    context = (rng.standard_normal((1, 77, 2048)) * 0.5).astype(np.float32)
    tx, tc = torch.from_numpy(x), torch.from_numpy(context)

    with torch.no_grad():
        t0 = time.perf_counter()
        ref = mod(tx, tc)
        torch_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    runner = TorchExportRunner.from_module(
        mod, (tx, tc), zero_compile=True, strict=False, bucketing=False,
    )
    export_s = time.perf_counter() - t0
    if runner.degraded:
        raise SystemExit(f"TorchExportRunner degraded: {runner.degrade_reason}")

    with torch.no_grad():
        t0 = time.perf_counter()
        out = runner.run(tx, tc)
        first_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out2 = runner.run(tx, tc)
        second_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out3 = runner.run(tx, tc)
        third_s = time.perf_counter() - t0

    summary = runner.summary()
    zr = summary.get("zero_runtime") or {}
    a = ref.detach().cpu().numpy()
    b = out.detach().cpu().numpy()
    b2 = out2.detach().cpu().numpy()
    b3 = out3.detach().cpu().numpy()

    rep = {
        "stage": "Z4-10",
        "title": "真实 SDXL UNet SpatialTransformer 子图首次零编译实机验收",
        "model": f"SDXL middle_block.1 SpatialTransformer (transformer_blocks[0:{args.blocks}], 真实权重)",
        "checkpoint": ckpt,
        "weight_tensors": n_tensors,
        "blocks": args.blocks,
        "input_shape": [1, 1280, args.latent, args.latent],
        "context_shape": [1, 77, 2048],
        "output_shape": list(b.shape),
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
        "zero_runtime": {
            "coverage": zr.get("coverage"),
            "supported_count": zr.get("supported_count"),
            "total_ops": zr.get("total_ops"),
            "covered_segments": zr.get("covered_segments"),
            "zero_segments": zr.get("zero_segments"),
            "fallback_segments": zr.get("fallback_segments"),
            "segments": zr.get("segments"),
            "graphs_loaded": zr.get("graphs_loaded"),
            "kernel_calls": zr.get("kernel_calls"),
            "load_seconds": zr.get("load_seconds"),
            "per_kind": zr.get("per_kind"),
            "vcl_loaded": zr.get("vcl_loaded"),
        },
        "trace": [
            {
                "kind": t.get("kind"),
                "segment": t.get("segment"),
                "backend": t.get("backend"),
                "ms": round(float(t.get("ms", 0.0)), 3),
                "compute_ms": round(float(t.get("compute_ms", 0.0)), 3),
                "boundary_ms": round(float(t.get("boundary_ms", 0.0)), 3),
                "reason": t.get("reason"),
            }
            for t in runner.last_trace
        ],
        "degraded": bool(summary.get("degraded")),
        "strict": bool(summary.get("strict")),
    }
    runner.close()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fp:
            json.dump(rep, fp, ensure_ascii=False, indent=2)
        print(f"-> {args.json}")


if __name__ == "__main__":
    main()
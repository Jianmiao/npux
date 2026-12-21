"""Z4-4 真实 SDXL UNet ResNetBlock 子图首次零编译验收（middle_block.0）。

从 SDXL checkpoint 的 ``model.diffusion_model.middle_block.0.*`` 懒加载真实
ResnetBlock2D 权重（10 个 tensor，fp16→fp32），按 diffusers ResnetBlock2D
（time_embedding_norm="default"、nonlinearity=SiLU、in==out 无 conv_shortcut）
构造 forward：GN→SiLU→Conv3x3，emb: SiLU→Linear→broadcast add，
GN→SiLU→Conv3x3 + residual；输入 ``(1,1280,8,8)`` 与 ``temb (1,1280)``。
经 ``TorchExportRunner.from_module(..., zero_compile=True)`` 导出为 IR，
首次执行只加载 ``artifacts/zero_kernels`` 预编译内核，不调用 VCL 编译器。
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
PREFIX = "model.diffusion_model.middle_block.0."
BLOCK_KEYS = (
    "in_layers.0.weight", "in_layers.0.bias",
    "in_layers.2.weight", "in_layers.2.bias",
    "emb_layers.1.weight", "emb_layers.1.bias",
    "out_layers.0.weight", "out_layers.0.bias",
    "out_layers.3.weight", "out_layers.3.bias",
)


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _pick_ckpt(path):
    if path:
        return path
    for p in CKPT_CANDIDATES:
        if os.path.isfile(p):
            return p
    raise SystemExit("找不到 SDXL checkpoint，请用 --ckpt 指定")


def _build_resblock(ckpt, latent):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open

    w = {}
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in BLOCK_KEYS:
            full = PREFIX + k
            if full not in keys:
                raise SystemExit(f"checkpoint 缺少 {full}")
            w[k] = f.get_tensor(full).float().clone()

    C, GROUPS, EPS = 1280, 32, 1e-6

    class SDXLResBlock(nn.Module):
        def __init__(self, w):
            super().__init__()
            for name, t in w.items():
                self.register_parameter(
                    "w_" + name.replace(".", "__"),
                    nn.Parameter(t, requires_grad=False),
                )

        def _p(self, name):
            return getattr(self, "w_" + name.replace(".", "__"))

        def _gn(self, x, prefix):
            return F.group_norm(x, GROUPS, self._p(prefix + ".weight"),
                                self._p(prefix + ".bias"), EPS)

        def forward(self, x, temb):
            res = x
            h = self._gn(x, "in_layers.0")
            h = F.silu(h)
            h = F.conv2d(h, self._p("in_layers.2.weight"),
                         self._p("in_layers.2.bias"), padding=1)
            t = F.silu(temb)
            t = F.linear(t, self._p("emb_layers.1.weight"),
                         self._p("emb_layers.1.bias"))
            h = h + t[:, :, None, None]
            h = self._gn(h, "out_layers.0")
            h = F.silu(h)
            h = F.conv2d(h, self._p("out_layers.3.weight"),
                         self._p("out_layers.3.bias"), padding=1)
            return h + res

    mod = SDXLResBlock(w).eval()
    return mod, len(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import torch
    from npux.frontend.torch_export import TorchExportRunner

    ckpt = _pick_ckpt(args.ckpt)
    mod, n_tensors = _build_resblock(ckpt, args.latent)
    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal((1, 1280, args.latent, args.latent)).astype(np.float32)
    temb = (rng.standard_normal((1, 1280)) * 0.5).astype(np.float32)
    tx, tt = torch.from_numpy(x), torch.from_numpy(temb)

    with torch.no_grad():
        t0 = time.perf_counter()
        ref = mod(tx, tt)
        torch_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    runner = TorchExportRunner.from_module(
        mod, (tx, tt), zero_compile=True, strict=False, bucketing=False,
        zero_kernel_dir=KDIR,
    )
    export_s = time.perf_counter() - t0
    if runner.degraded:
        raise SystemExit(f"TorchExportRunner degraded: {runner.degrade_reason}")

    with torch.no_grad():
        t0 = time.perf_counter()
        out = runner.run(tx, tt)
        first_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out2 = runner.run(tx, tt)
        second_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out3 = runner.run(tx, tt)
        third_s = time.perf_counter() - t0

    summary = runner.summary()
    zr = summary.get("zero_runtime") or {}
    a = ref.detach().cpu().numpy()
    b = out.detach().cpu().numpy()
    b2 = out2.detach().cpu().numpy()
    b3 = out3.detach().cpu().numpy()
    result = {
        "stage": "Z4-10",
        "title": "真实 SDXL UNet ResNetBlock 子图首次零编译实机验收",
        "model": "SDXL middle_block.0 ResnetBlock2D (1280ch, latent8, 真实权重)",
        "checkpoint": ckpt,
        "weight_tensors": n_tensors,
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
        "repeat_maxabs": float(np.max(np.abs(b - b2))),
        "repeat3_maxabs": float(np.max(np.abs(b - b3))),
        "cos": _cos(a, b),
        "maxabs": float(np.max(np.abs(a - b))),
        "zero_runtime": {
            "coverage": zr.get("coverage"),
            "supported_count": zr.get("supported_count"),
            "total_ops": zr.get("total_ops"),
            "kernel_calls": zr.get("kernel_calls"),
            "load_seconds": zr.get("load_seconds"),
            "per_kind": zr.get("per_kind"),
            "graphs_loaded": zr.get("graphs_loaded"),
            "vcl_loaded": "npux.vcl" in sys.modules,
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
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"-> {args.json}")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
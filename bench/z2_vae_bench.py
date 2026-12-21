"""Z2-5 真实 SDXL VAE Decoder 首次零编译实机验收。

把 ``npux.diffusion.vae.VaeDecoder`` 的解码路径包装成固定 shape 的
``torch.nn.Module``（权重注册为 Parameter），经
``TorchExportRunner.from_module(..., zero_compile=True)`` 导出为 IR，
首次执行只加载 ``artifacts/zero_kernels`` 预编译内核，不调用 VCL 编译器。

跑法：
    .\\.venv\\Scripts\\python.exe bench\\z2_vae_bench.py --latent 8 --json artifacts\\_z3_vae.json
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


def _build_decoder_module(ckpt: str):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from npux.diffusion.vae import VaeDecoder

    dec = VaeDecoder(ckpt=ckpt, device="cpu", dtype="float32")
    weights = dec.w

    class VaeDecoderModule(nn.Module):
        def __init__(self, w):
            super().__init__()
            for name, t in w.items():
                self.register_parameter(
                    "w_" + name.replace(".", "__"),
                    nn.Parameter(t.detach().float().clone(), requires_grad=False),
                )
            self._has_pq = "post_quant_conv.weight" in w
            self._has_upsample = tuple(
                blk for blk in ("up.3", "up.2", "up.1", "up.0")
                if f"{blk}.upsample.conv.weight" in w
            )
            self._shortcut_keys = tuple(
                name for name in w if name.endswith(".nin_shortcut.weight")
            )

        def _p(self, name):
            return getattr(self, "w_" + name.replace(".", "__"))

        def _conv(self, x, name, pad=1):
            return F.conv2d(x, self._p(name + ".weight"), self._p(name + ".bias"),
                            stride=1, padding=pad)

        def _gn(self, x, name, groups=32):
            return F.group_norm(x, groups, self._p(name + ".weight"),
                                self._p(name + ".bias"), 1e-6)

        def _resnet(self, x, p):
            h = self._conv(F.silu(self._gn(x, p + ".norm1")), p + ".conv1")
            h = self._conv(F.silu(self._gn(h, p + ".norm2")), p + ".conv2")
            if p + ".nin_shortcut.weight" in self._shortcut_keys:
                x = self._conv(x, p + ".nin_shortcut", pad=0)
            return x + h

        def _attn(self, x, p, chunk=1024):
            h = self._gn(x, p + ".norm")
            q = self._conv(h, p + ".q", pad=0)
            k = self._conv(h, p + ".k", pad=0)
            v = self._conv(h, p + ".v", pad=0)
            b, c, hh, ww = (int(v) for v in q.shape)
            q = q.reshape(b, c, -1).permute(0, 2, 1)
            k = k.reshape(b, c, -1)
            v = v.reshape(b, c, -1).permute(0, 2, 1)
            scale = c ** -0.5
            outs = []
            n = int(q.shape[1])
            for i in range(0, n, chunk):
                logits = torch.bmm(q[:, i:i + chunk], k) * scale
                outs.append(torch.bmm(torch.softmax(logits, dim=2), v))
            h_ = torch.cat(outs, dim=1).permute(0, 2, 1).reshape(b, c, hh, ww)
            return x + self._conv(h_, p + ".proj_out", pad=0)

        def _upsample(self, x, p):
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
            return self._conv(x, p + ".conv")

        def forward(self, z):
            h = z
            if self._has_pq:
                h = self._conv(h, "post_quant_conv", pad=0)
            h = self._conv(h, "conv_in")
            h = self._resnet(h, "mid.block_1")
            h = self._attn(h, "mid.attn_1")
            h = self._resnet(h, "mid.block_2")
            for blk in ("up.3", "up.2", "up.1", "up.0"):
                for i in (0, 1, 2):
                    h = self._resnet(h, f"{blk}.block.{i}")
                if blk in self._has_upsample:
                    h = self._upsample(h, f"{blk}.upsample")
            h = F.silu(self._gn(h, "norm_out"))
            return self._conv(h, "conv_out")

    return VaeDecoderModule(weights).eval(), dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import torch

    from npux.frontend.torch_export import TorchExportRunner

    ckpt = _pick_ckpt(args.ckpt)
    mod, dec = _build_decoder_module(ckpt)
    rng = np.random.default_rng(args.seed)
    z = rng.standard_normal((1, 4, args.latent, args.latent)).astype(np.float32)

    with torch.no_grad():
        t0 = time.perf_counter()
        ref = mod(torch.from_numpy(z))
        torch_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    runner = TorchExportRunner.from_module(
        mod, (torch.from_numpy(z),), zero_compile=True, strict=False, bucketing=False,
    )
    export_s = time.perf_counter() - t0
    if runner.degraded:
        raise SystemExit(f"TorchExportRunner degraded: {runner.degrade_reason}")

    with torch.no_grad():
        t0 = time.perf_counter()
        out = runner.run(torch.from_numpy(z))
        first_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out2 = runner.run(torch.from_numpy(z))
        second_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out3 = runner.run(torch.from_numpy(z))
        third_s = time.perf_counter() - t0

    summary = runner.summary()
    zr = summary.get("zero_runtime") or {}
    a = ref.detach().cpu().numpy()
    b = out.detach().cpu().numpy()
    b2 = out2.detach().cpu().numpy()
    b3 = out3.detach().cpu().numpy()

    rep = {
        "stage": "Z4-19",
        "title": "真实 SDXL VAE Decoder 首次零编译实机验收",
        "model": "npux.diffusion.vae.VaeDecoder (SDXL checkpoint decoder)",
        "checkpoint": ckpt,
        "latent_shape": [1, 4, args.latent, args.latent],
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
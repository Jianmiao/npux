"""Z2-6 真实 SDXL VAE Encoder 首次零编译实机验收。

把 checkpoint 的 ``first_stage_model.encoder.* + quant_conv`` 编码路径包装成
固定 shape 的 ``torch.nn.Module``，经
``TorchExportRunner.from_module(..., zero_compile=True)`` 导出为 IR，
首次执行只加载 ``artifacts/zero_kernels`` 预编译内核，不调用 VCL 编译器。
输出取 quant_conv 后 moments 的前 4 通道（确定性均值，与 Decoder latent 4 通道对应）。

跑法：
    .\\.venv\\Scripts\\python.exe bench\\z2_vae_encoder_bench.py --image 64 --json docs\\z2_vae_encoder_bench.json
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


def _load_encoder_weights(ckpt: str):
    import torch
    from safetensors import safe_open

    w = {}
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith("first_stage_model.encoder."):
                name = key[len("first_stage_model.encoder."):]
            elif key.startswith("first_stage_model.quant_conv."):
                name = key[len("first_stage_model."):]
            else:
                continue
            w[name] = f.get_tensor(key).detach().float().clone()
    return w


def _build_encoder_module(ckpt: str):
    import torch
    import torch.nn as nn

    weights = _load_encoder_weights(ckpt)

    class VaeEncoderModule(nn.Module):
        def __init__(self, w):
            super().__init__()
            for name, t in w.items():
                self.register_parameter(
                    "w_" + name.replace(".", "__"),
                    nn.Parameter(t.detach().float().clone(), requires_grad=False),
                )
            self._has_downsample = tuple(
                b for b in (0, 1, 2, 3)
                if f"down.{b}.downsample.conv.weight" in w
            )
            self._shortcut_keys = tuple(
                name for name in w if name.endswith(".nin_shortcut.weight")
            )

        def _p(self, name):
            return getattr(self, "w_" + name.replace(".", "__"))

        def _conv(self, x, name, pad=1, stride=1):
            return F.conv2d(x, self._p(name + ".weight"), self._p(name + ".bias"),
                            stride=stride, padding=pad)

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

        def _downsample(self, x, p):
            x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0)
            return self._conv(x, p + ".conv", pad=0, stride=2)

        def forward(self, img):
            h = self._conv(img, "conv_in")
            for b in (0, 1, 2, 3):
                for i in (0, 1):
                    h = self._resnet(h, f"down.{b}.block.{i}")
                if b in self._has_downsample:
                    h = self._downsample(h, f"down.{b}.downsample")
            h = self._resnet(h, "mid.block_1")
            h = self._attn(h, "mid.attn_1")
            h = self._resnet(h, "mid.block_2")
            h = F.silu(self._gn(h, "norm_out"))
            h = self._conv(h, "conv_out")
            h = self._conv(h, "quant_conv", pad=0)
            return h[:, :4]

    import torch.nn.functional as F
    return VaeEncoderModule(weights).eval(), len(weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--image", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import torch

    from npux.frontend.torch_export import TorchExportRunner

    ckpt = _pick_ckpt(args.ckpt)
    mod, nw = _build_encoder_module(ckpt)
    rng = np.random.default_rng(args.seed)
    img = rng.uniform(-1.0, 1.0, size=(1, 3, args.image, args.image)).astype(np.float32)

    with torch.no_grad():
        t0 = time.perf_counter()
        ref = mod(torch.from_numpy(img))
        torch_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    runner = TorchExportRunner.from_module(
        mod, (torch.from_numpy(img),), zero_compile=True, strict=False, bucketing=False,
    )
    export_s = time.perf_counter() - t0
    if runner.degraded:
        raise SystemExit(f"TorchExportRunner degraded: {runner.degrade_reason}")

    with torch.no_grad():
        t0 = time.perf_counter()
        out = runner.run(torch.from_numpy(img))
        first_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out2 = runner.run(torch.from_numpy(img))
        second_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out3 = runner.run(torch.from_numpy(img))
        third_s = time.perf_counter() - t0

    summary = runner.summary()
    zr = summary.get("zero_runtime") or {}
    a = ref.detach().cpu().numpy()
    b = out.detach().cpu().numpy()
    b2 = out2.detach().cpu().numpy()
    b3 = out3.detach().cpu().numpy()

    rep = {
        "stage": "Z4-21",
        "title": "真实 SDXL VAE Encoder 首次零编译实机验收",
        "model": "Checkpoint first_stage_model.encoder + quant_conv (SDXL VAE encoder, 8ch moments→mean 4ch)",
        "checkpoint": ckpt,
        "image_shape": [1, 3, args.image, args.image],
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
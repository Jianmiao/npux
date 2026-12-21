"""Z4-10 SDXL UNet Down/Up stage 分块懒加载首次零编译验收。

把真实 SDXL checkpoint 的 UNet 拆成 stage 级子图，每个 stage 只从
safetensors 按需读取本 stage 的权重张量，跑完即释放 runner/权重并
``gc.collect()``，再加载下一个 stage，避免整份 6.6GB checkpoint 常驻。
当前覆盖：
  - down：input_blocks.0(conv_in) + input_blocks.1/2(ResBlock 320) +
    input_blocks.3(Downsample 320 stride2)，输入 ``(1,4,S,S)+temb(1,1280)``；
  - up：output_blocks.6/7/8(320 通道 ResBlock，含 1x1 skip_connection，
    每个 block 先 torch.cat 当前特征与 skip)，输入
    ``(1,640,S,S)+temb(1,1280)+3×skip(1,320,S,S)``。
每个 stage 经 ``TorchExportRunner.from_module(..., zero_compile=True)`` 导出，
首次执行只加载 ``artifacts/zero_kernels`` 预编译内核，不调用 VCL 编译器。

跑法：
    .\\.venv\\Scripts\\python.exe bench\\z2_unet_stage_bench.py --spatial 16 \\
        --json docs\\z2_unet_stage_bench.json
"""

from __future__ import annotations

import argparse
import gc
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
PREFIX = "model.diffusion_model."
RES_KEYS = (
    "in_layers.0.weight", "in_layers.0.bias",
    "in_layers.2.weight", "in_layers.2.bias",
    "emb_layers.1.weight", "emb_layers.1.bias",
    "out_layers.0.weight", "out_layers.0.bias",
    "out_layers.3.weight", "out_layers.3.bias",
)
SKIP_KEYS = ("skip_connection.weight", "skip_connection.bias")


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


def _read_keys(ckpt: str, rel_keys: list[str]) -> dict:
    """只读取本 stage 需要的权重张量，转 fp32 后即关闭文件句柄。"""
    from safetensors import safe_open

    out = {}
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for rel in rel_keys:
            full = PREFIX + rel
            if full not in keys:
                raise SystemExit(f"checkpoint 缺少 {full}")
            out[rel] = f.get_tensor(full).float().clone()
    return out


def _load_input_block_keys(block: int, has_skip: bool = False) -> list[str]:
    prefix = f"input_blocks.{block}.0."
    keys = [prefix + k for k in RES_KEYS]
    if has_skip:
        keys += [prefix + k for k in SKIP_KEYS]
    return keys


def _load_output_block_keys(block: int) -> list[str]:
    prefix = f"output_blocks.{block}.0."
    return [prefix + k for k in RES_KEYS + SKIP_KEYS]


def _build_down_stage(ckpt: str, spatial: int):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    rel_keys = (
        ["input_blocks.0.0.weight", "input_blocks.0.0.bias"]
        + _load_input_block_keys(1)
        + _load_input_block_keys(2)
        + ["input_blocks.3.0.op.weight", "input_blocks.3.0.op.bias"]
    )
    w = _read_keys(ckpt, rel_keys)
    GROUPS, EPS = 32, 1e-6

    class DownStage(nn.Module):
        def __init__(self, weights):
            super().__init__()
            for name, t in weights.items():
                self.register_parameter(
                    "w_" + name.replace(".", "__"),
                    nn.Parameter(t, requires_grad=False),
                )

        def _p(self, name):
            return getattr(self, "w_" + name.replace(".", "__"))

        def _resnet(self, x, temb, prefix):
            res = x
            h = F.group_norm(x, GROUPS, self._p(prefix + "in_layers.0.weight"),
                             self._p(prefix + "in_layers.0.bias"), EPS)
            h = F.silu(h)
            h = F.conv2d(h, self._p(prefix + "in_layers.2.weight"),
                         self._p(prefix + "in_layers.2.bias"), padding=1)
            t = F.silu(temb)
            t = F.linear(t, self._p(prefix + "emb_layers.1.weight"),
                         self._p(prefix + "emb_layers.1.bias"))
            h = h + t[:, :, None, None]
            h = F.group_norm(h, GROUPS, self._p(prefix + "out_layers.0.weight"),
                             self._p(prefix + "out_layers.0.bias"), EPS)
            h = F.silu(h)
            h = F.conv2d(h, self._p(prefix + "out_layers.3.weight"),
                         self._p(prefix + "out_layers.3.bias"), padding=1)
            return h + res

        def forward(self, x, temb):
            h = F.conv2d(x, self._p("input_blocks.0.0.weight"),
                         self._p("input_blocks.0.0.bias"), padding=1)
            h = self._resnet(h, temb, "input_blocks.1.0.")
            h = self._resnet(h, temb, "input_blocks.2.0.")
            return F.conv2d(h, self._p("input_blocks.3.0.op.weight"),
                            self._p("input_blocks.3.0.op.bias"),
                            stride=2, padding=1)

    return DownStage(w).eval(), w, spatial


def _build_up_stage(ckpt: str, spatial: int):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    rel_keys = (
        _load_output_block_keys(6)
        + _load_output_block_keys(7)
        + _load_output_block_keys(8)
    )
    w = _read_keys(ckpt, rel_keys)
    GROUPS, EPS = 32, 1e-6

    class UpStage(nn.Module):
        def __init__(self, weights):
            super().__init__()
            for name, t in weights.items():
                self.register_parameter(
                    "w_" + name.replace(".", "__"),
                    nn.Parameter(t, requires_grad=False),
                )

        def _p(self, name):
            return getattr(self, "w_" + name.replace(".", "__"))

        def _resnet(self, x, temb, prefix):
            h = F.group_norm(x, GROUPS, self._p(prefix + "in_layers.0.weight"),
                             self._p(prefix + "in_layers.0.bias"), EPS)
            h = F.silu(h)
            h = F.conv2d(h, self._p(prefix + "in_layers.2.weight"),
                         self._p(prefix + "in_layers.2.bias"), padding=1)
            t = F.silu(temb)
            t = F.linear(t, self._p(prefix + "emb_layers.1.weight"),
                         self._p(prefix + "emb_layers.1.bias"))
            h = h + t[:, :, None, None]
            h = F.group_norm(h, GROUPS, self._p(prefix + "out_layers.0.weight"),
                             self._p(prefix + "out_layers.0.bias"), EPS)
            h = F.silu(h)
            h = F.conv2d(h, self._p(prefix + "out_layers.3.weight"),
                         self._p(prefix + "out_layers.3.bias"), padding=1)
            res = F.conv2d(x, self._p(prefix + "skip_connection.weight"),
                           self._p(prefix + "skip_connection.bias"), padding=0)
            return res + h

        def forward(self, h, temb, skip6, skip7, skip8):
            h = self._resnet(torch.cat((h, skip6), dim=1), temb,
                             "output_blocks.6.0.")
            h = self._resnet(torch.cat((h, skip7), dim=1), temb,
                             "output_blocks.7.0.")
            h = self._resnet(torch.cat((h, skip8), dim=1), temb,
                             "output_blocks.8.0.")
            return h

    return UpStage(w).eval(), w, spatial


def _run_stage(name: str, mod, feeds_np: tuple, feed_names: tuple, weight_tensors: int,
               weight_bytes: int, rss_before: float):
    import torch
    from npux.frontend.torch_export import TorchExportRunner

    feeds_t = tuple(torch.from_numpy(x) for x in feeds_np)
    with torch.no_grad():
        t0 = time.perf_counter()
        ref = mod(*feeds_t)
        torch_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    runner = TorchExportRunner.from_module(
        mod, feeds_t, zero_compile=True, strict=False, bucketing=False,
        zero_kernel_dir=KDIR,
    )
    export_s = time.perf_counter() - t0
    if runner.degraded:
        raise SystemExit(f"{name} stage TorchExportRunner degraded: {runner.degrade_reason}")

    with torch.no_grad():
        t0 = time.perf_counter()
        out1 = runner.run(*feeds_t)
        first_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out2 = runner.run(*feeds_t)
        second_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out3 = runner.run(*feeds_t)
        third_s = time.perf_counter() - t0

    summary = runner.summary()
    zr = summary.get("zero_runtime") or {}
    ref_np = ref.detach().cpu().numpy()
    a = out1.detach().cpu().numpy()
    a2 = out2.detach().cpu().numpy()
    a3 = out3.detach().cpu().numpy()
    rec = {
        "stage_name": name,
        "input_names": list(feed_names),
        "input_shapes": [list(x.shape) for x in feeds_np],
        "output_shape": list(a.shape),
        "weight_tensors": weight_tensors,
        "weight_bytes": weight_bytes,
        "rss_mb_before": round(rss_before, 1),
        "torch_cpu_ms": round(torch_ms, 3),
        "export_build_s": round(export_s, 4),
        "first_run_s": round(first_s, 4),
        "second_run_s": round(second_s, 4),
        "third_run_s": round(third_s, 4),
        "repeat_maxabs": float(np.abs(a - a2).max()),
        "repeat3_maxabs": float(np.abs(a - a3).max()),
        "cos": _cos(a, ref_np),
        "maxabs": float(np.abs(a - ref_np).max()),
        "coverage_ops": len(summary.get("operators", [])),
        "zero_runtime": zr,
        "trace": summary.get("trace"),
        "degraded": bool(summary.get("degraded", False)),
        "strict": bool(summary.get("strict", False)),
    }
    runner.close()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--spatial", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import psutil

    ckpt = _pick_ckpt(args.ckpt)
    proc = psutil.Process()
    S = int(args.spatial)
    rng = np.random.default_rng(args.seed)

    stage_specs = [
        ("down_stage_input_blocks_0_3", _build_down_stage,
         lambda: (
             rng.standard_normal((1, 4, S, S)).astype(np.float32),
             (rng.standard_normal((1, 1280)) * 0.5).astype(np.float32),
         ),
         ("x", "temb")),
        ("up_stage_output_blocks_6_8", _build_up_stage,
         lambda: (
             rng.standard_normal((1, 640, S, S)).astype(np.float32),
             (rng.standard_normal((1, 1280)) * 0.5).astype(np.float32),
             rng.standard_normal((1, 320, S, S)).astype(np.float32),
             rng.standard_normal((1, 320, S, S)).astype(np.float32),
             rng.standard_normal((1, 320, S, S)).astype(np.float32),
         ),
         ("h", "temb", "skip6", "skip7", "skip8")),
    ]

    results = {}
    max_weight_bytes = 0
    gc.collect()
    for name, builder, make_feeds, names in stage_specs:
        rss0 = proc.memory_info().rss / (1024 * 1024)
        mod, w, _ = builder(ckpt, S)
        w_bytes = int(sum(t.numel() * 4 for t in w.values()))
        max_weight_bytes = max(max_weight_bytes, w_bytes)
        feeds_np = make_feeds()
        try:
            rec = _run_stage(name, mod, feeds_np, names, len(w), w_bytes, rss0)
        finally:
            del mod, w
            gc.collect()
        rec["rss_mb_after"] = round(proc.memory_info().rss / (1024 * 1024), 1)
        results[name] = rec
        print(f"[{name}] first={rec['first_run_s']}s second={rec['second_run_s']}s "
              f"third={rec['third_run_s']}s cos={rec['cos']:.8f} "
              f"calls={rec['zero_runtime'].get('kernel_calls')} "
              f"compile_calls={rec['zero_runtime'].get('compile_calls')}", flush=True)

    rep = {
        "stage": "Z4-10",
        "title": "真实 SDXL UNet Down/Up stage 分块懒加载首次零编译实机验收",
        "model": f"SDXL UNet down stage input_blocks.0-3 + up stage output_blocks.6-8 "
                 f"(S={S}, 真实权重, 每 stage 独立懒加载并释放)",
        "checkpoint": ckpt,
        "spatial": S,
        "input_seed": args.seed,
        "kernel_dir": KDIR,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "vcl_loaded": "npux.vcl" in sys.modules,
        "compiler_backend_loaded": "npux.backends.npu" in sys.modules,
        "compile_calls": int(sum(r["zero_runtime"].get("compile_calls", 0)
                                 for r in results.values())),
        "stages_sequential": True,
        "stage_weight_tensors_total": int(sum(r["weight_tensors"] for r in results.values())),
        "max_stage_weight_bytes": max_weight_bytes,
        "peak_stage_weights_mb": round(max_weight_bytes / (1024 * 1024), 2),
        "rss_mb_start": round(proc.memory_info().rss / (1024 * 1024), 1),
        "stages": results,
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fp:
            json.dump(rep, fp, ensure_ascii=False, indent=2)
        print(f"-> {args.json}")


if __name__ == "__main__":
    main()
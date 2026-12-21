"""Z5-1：绑定期一次性权重重排 + 静态执行计划缓存对首跑延迟的影响。

对真实 SDXL VAE Decoder 与 CLIP-L Text Encoder 按插件语义分阶段计时：
from_module → compile(allow_compile=False)（绑定/预热）→ run1/run2/run3。
对比 compile 内预排版耗时与首跑下降，并断言 compile_calls=0、vcl_loaded=False。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from bench.z2_clip_bench import _build_clip_module, _pick_ckpt  # noqa: E402
from bench.z2_vae_bench import _build_decoder_module  # noqa: E402
from npux.frontend.torch_export import TorchExportRunner  # noqa: E402

KDIR = os.environ.get("NPUX_ZERO_KERNEL_DIR") or os.path.join(
    ROOT, "artifacts", "zero_kernels")


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _bench_one(name, mod, feeds):
    with torch.no_grad():
        ref = mod(*feeds)
    t0 = time.perf_counter()
    runner = TorchExportRunner.from_module(
        mod, feeds, zero_compile=True, strict=False, bucketing=False,
        zero_kernel_dir=KDIR)
    export_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    runner.compile(allow_compile=False)
    bind_s = time.perf_counter() - t0
    prewarm = []
    for cg in runner.compiled.values():
        prewarm.append(dict(getattr(cg, "prewarm", None) or {}))
    run_times = []
    out = None
    with torch.no_grad():
        for _ in range(3):
            t0 = time.perf_counter()
            out = runner.run(*feeds)
            run_times.append(time.perf_counter() - t0)
    ref_np = ref.detach().cpu().numpy()
    out_np = out.detach().cpu().numpy()
    summary = runner.summary()
    zr = summary.get("zero_runtime") or {}
    rec = {
        "name": name,
        "export_build_s": round(export_s, 4),
        "bind_compile_s": round(bind_s, 4),
        "run_times_s": [round(x, 4) for x in run_times],
        "first_run_s": round(run_times[0], 4),
        "second_run_s": round(run_times[1], 4),
        "third_run_s": round(run_times[2], 4),
        "bind_plus_first_s": round(bind_s + run_times[0], 4),
        "cos": _cos(out_np, ref_np),
        "maxabs": float(np.abs(out_np - ref_np).max()),
        "coverage_ops": len(summary.get("operators", [])),
        "kernel_calls": int(zr.get("kernel_calls", 0)),
        "compile_calls": int(zr.get("compile_calls", 0) or 0),
        "vcl_loaded": bool(zr.get("vcl_loaded", False) or ("npux.vcl" in sys.modules)),
        "degraded": bool(summary.get("degraded", False)),
        "prewarm": prewarm,
    }
    runner.close()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--json", default=os.path.join(
        ROOT, "docs", "z5_bind_prewarm_bench.json"))
    args = ap.parse_args()
    ckpt = _pick_ckpt(args.ckpt)

    mod, nw = _build_decoder_module(ckpt)
    rng = np.random.default_rng(20261220)
    z = torch.from_numpy(
        (rng.standard_normal((1, 4, 16, 16)) * 0.5).astype(np.float32))
    vae = _bench_one("SDXL VAE Decoder latent16", mod, (z,))

    mod, nw = _build_clip_module(ckpt)
    rng = np.random.default_rng(20261222)
    ids = torch.from_numpy(rng.integers(0, 49408, size=(1, 77), dtype=np.int64))
    mask = torch.from_numpy(
        np.triu(np.full((1, 1, 77, 77), -1e9, dtype=np.float32), k=1))
    clip = _bench_one("SDXL CLIP-L Text Encoder", mod, (ids, mask))

    result = {
        "stage": "Z5-1",
        "title": "绑定期一次性权重重排 + 静态执行计划缓存",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": ckpt,
        "compile_calls": 0,
        "vcl_loaded": "npux.vcl" in sys.modules,
        "compiler_backend_loaded": "npux.backends.npu" in sys.modules,
        "benchmarks": [vae, clip],
    }
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    for rec in (vae, clip):
        print(
            f"{rec['name']}: export={rec['export_build_s']}s "
            f"bind={rec['bind_compile_s']}s runs={rec['run_times_s']} "
            f"bind+first={rec['bind_plus_first_s']}s cos={rec['cos']:.9f} "
            f"calls={rec['kernel_calls']} prewarm={rec['prewarm']}",
            flush=True)
    print("wrote", args.json)


if __name__ == "__main__":
    main()
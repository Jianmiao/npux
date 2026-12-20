"""Z2-4 未见真实模型首次零编译实机验收：torchvision ResNet18（IMAGENET1K_V1）。

整机路径：
  torch.export → ATen lowering → IR → TorchExportRunner(zero_compile=True)
  → ZeroCompiledBackend / ZeroCompileRuntime（只读 artifacts/zero_kernels）
不调用 VCL 编译器、不 import npux.vcl。首次 run 即执行完整 224×224 前向。

跑法：
    .\\.venv\\Scripts\\python.exe bench\\z2_real_model_bench.py --json docs\\z2_real_model_bench.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

KDIR = os.path.join(ROOT, "artifacts", "zero_kernels")
WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
WEIGHTS_DEFAULT = os.path.join(ROOT, "artifacts", "weights", "resnet18-f37072fd.pth")


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _ensure_weights(path: str) -> str:
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"[weights] downloading {WEIGHTS_URL} -> {path}", flush=True)
        urllib.request.urlretrieve(WEIGHTS_URL, path)
    return path


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--weights", default=WEIGHTS_DEFAULT)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    import torch
    import torchvision

    from npux.frontend.torch_export import TorchExportRunner

    weights = _ensure_weights(args.weights)
    model = torchvision.models.resnet18(weights=None).eval()
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)

    g = torch.Generator().manual_seed(args.seed)
    x = torch.randn(1, 3, args.size, args.size, generator=g)
    with torch.no_grad():
        t0 = time.perf_counter()
        ref = model(x)
        torch_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    runner = TorchExportRunner.from_module(
        model, (x,), zero_compile=True, strict=False, bucketing=False,
    )
    export_s = time.perf_counter() - t0
    if runner.degraded:
        raise SystemExit(f"TorchExportRunner degraded: {runner.degrade_reason}")

    with torch.no_grad():
        t0 = time.perf_counter()
        out = runner.run(x)
        first_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out2 = runner.run(x)
        second_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out3 = runner.run(x)
        third_s = time.perf_counter() - t0

    summary = runner.summary()
    zr = summary.get("zero_runtime") or {}
    a = ref.detach().cpu().numpy()
    b = out.detach().cpu().numpy()
    b2 = out2.detach().cpu().numpy()
    b3 = out3.detach().cpu().numpy()

    def _topk(v, k=5):
        return [int(i) for i in np.argsort(v.reshape(-1))[::-1][:k]]

    t_top1 = _topk(a, 1)
    o_top1 = _topk(b, 1)
    t_top5 = _topk(a, 5)
    o_top5 = _topk(b, 5)

    rep = {
        "stage": "Z2-4",
        "title": "未见真实模型 ResNet18 首次零编译实机验收",
        "model": "torchvision.resnet18(weights=IMAGENET1K_V1)",
        "weights_file": os.path.relpath(weights, ROOT).replace("\\", "/"),
        "weights_bytes": os.path.getsize(weights),
        "weights_sha256": _sha256(weights),
        "input_shape": [1, 3, args.size, args.size],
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
        "top1": {"torch": t_top1, "npu": o_top1, "match": t_top1 == o_top1},
        "top5_overlap": len(set(t_top5) & set(o_top5)),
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
        with open(args.json, "w", encoding="utf-8") as fp:
            json.dump(rep, fp, ensure_ascii=False, indent=2)
        print(f"-> {args.json}")


if __name__ == "__main__":
    main()
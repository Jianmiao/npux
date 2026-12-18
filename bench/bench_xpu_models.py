"""X1 基准模型跑批：三个微型模型在 NPU + PyTorch fallback 假说下的切分/精度/耗时。

可直接用仓库 venv（CPU fallback）运行，也可用 ComfyUI embedded python
（torch+xpu，fallback=xpu）运行；先由 TorchExportRunner 初始化 NPU runtime，
再碰 torch.xpu，避免 ze_loader 被 GPU-only 抢先初始化。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from npux.benchmarks import ALL_BENCH_MODELS, bench_example_inputs  # noqa: E402
from npux.frontend.torch_export import TorchExportRunner  # noqa: E402


class HybridWrapper(torch.nn.Module):
    """在基准模型前后各加一个 NPU 不支持的 sin，形成 fallback→NPU→fallback 混合路径。"""

    def __init__(self, body: torch.nn.Module):
        super().__init__()
        self.body = body

    def forward(self, *inputs):
        xs = tuple(torch.sin(x) for x in inputs)
        out = self.body(*xs)
        return torch.sin(out)


def run_one(
    name: str,
    fallback_device: str,
    hybrid: bool = False,
    warmup: int = 2,
    iters: int = 10,
) -> dict:
    torch.manual_seed(0)
    model = ALL_BENCH_MODELS[name]().eval()
    if hybrid:
        model = HybridWrapper(model).eval()
    inputs = bench_example_inputs(name)
    t0 = perf_counter()
    runner = TorchExportRunner.from_module(
        model, inputs, fallback_device=fallback_device, compile_now=True
    )
    compile_ms = (perf_counter() - t0) * 1000.0
    try:
        with torch.no_grad():
            ref = model(*inputs)
        for _ in range(warmup):
            runner.run(*inputs)
        times = []
        out = None
        for _ in range(iters):
            t = perf_counter()
            out = runner.run(*inputs)
            times.append((perf_counter() - t) * 1000.0)
        times.sort()
        n_call = len(runner.plan.npu_nodes) + len(runner.plan.fallback_nodes)
        cos = torch.nn.functional.cosine_similarity(
            out.detach().cpu().double().flatten(),
            ref.detach().cpu().double().flatten(),
            dim=0,
        ).item()
        diff = (out.detach().cpu() - ref.detach().cpu()).abs().max().item()
        result = {
            "model": name,
            "variant": "hybrid" if hybrid else "npu_only",
            "ok": True,
            "fallback_device": str(runner.device),
            "npu_nodes": len(runner.plan.npu_nodes),
            "call_nodes": n_call,
            "npu_ratio": round(len(runner.plan.npu_nodes) / max(1, n_call), 4),
            "fallback_nodes": list(runner.plan.fallback_nodes),
            "ir_ops": sorted({op for s in runner.plan.npu_segments for op in s.ir_ops}),
            "trace_kinds": [t["kind"] for t in runner.last_trace],
            "maxabs": float(diff),
            "cos": float(cos),
            "compile_ms": round(compile_ms, 1),
            "run_median_ms": round(times[len(times) // 2], 3),
            "boundary_ms": runner.last_boundary_ms,
            "compile_cache_hits": runner.compile_cache_hits,
            "compile_cache_misses": runner.compile_cache_misses,
            "blob_bytes": sum(v or 0 for v in runner.blob_bytes.values()),
        }
    finally:
        runner.close()
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "xpu"])
    p.add_argument("--json", action="store_true")
    p.add_argument("--iters", type=int, default=10)
    args = p.parse_args(argv)

    results = []
    rc = 0
    for name in ALL_BENCH_MODELS:
        for hybrid in (False, True):
            label = f"{name}{'+hybrid' if hybrid else ''}"
            try:
                r = run_one(name, args.device, hybrid=hybrid, iters=max(1, args.iters))
            except Exception as exc:
                r = {"model": name, "variant": "hybrid" if hybrid else "npu_only",
                     "ok": False, "error": f"{type(exc).__name__}: {exc}"}
                rc = 1
            results.append(r)
            if not args.json:
                if r["ok"]:
                    print(
                        f"[OK] {label}: npu={r['npu_nodes']}/{r['call_nodes']} "
                        f"device={r['fallback_device']} maxabs={r['maxabs']:.6g} "
                        f"cos={r['cos']:.8f} compile={r['compile_ms']}ms "
                        f"run={r['run_median_ms']}ms blob={r['blob_bytes']}B "
                        f"boundary={r['boundary_ms']:.4g}ms "
                        f"trace={r['trace_kinds']} fallback={r['fallback_nodes']}"
                    )
                else:
                    print(f"[FAIL] {label}: {r['error']}")
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
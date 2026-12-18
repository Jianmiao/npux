"""X3 内存/磁盘实测：四基准模型接入 TorchExportRunner 后的额外开销与零落盘验证。"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from npux.benchmarks import ALL_BENCH_MODELS, bench_example_inputs  # noqa: E402
from npux.frontend.torch_export import TorchExportRunner  # noqa: E402

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None


def _rss_mb() -> float | None:
    if psutil is None:
        return None
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def run_one(name: str, device: str) -> dict:
    gc.collect()
    torch.manual_seed(0)
    model = ALL_BENCH_MODELS[name]().eval()
    inputs = bench_example_inputs(name)
    rss0 = _rss_mb()
    old_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        try:
            runner = TorchExportRunner.from_module(
                model, inputs, fallback_device=device, compile_now=True
            )
            try:
                rss_compile = _rss_mb()
                out = runner.run(*inputs)
                rss_run = _rss_mb()
                with torch.no_grad():
                    ref = model(*inputs)
                cos = torch.nn.functional.cosine_similarity(
                    out.detach().cpu().double().flatten(),
                    ref.detach().cpu().double().flatten(),
                    dim=0,
                ).item()
                s = runner.summary()
                files = list(Path(td).rglob("*"))
                return {
                    "model": name,
                    "device": s["device"],
                    "ok": True,
                    "cos": float(cos),
                    "rss_before_mb": rss0,
                    "rss_after_compile_mb": rss_compile,
                    "rss_after_run_mb": rss_run,
                    "rss_delta_compile_mb": (
                        None if rss0 is None or rss_compile is None
                        else round(rss_compile - rss0, 2)
                    ),
                    "rss_delta_run_mb": (
                        None if rss0 is None or rss_run is None
                        else round(rss_run - rss0, 2)
                    ),
                    "disk_files_added": len(files),
                    "disk_bytes_added": sum(p.stat().st_size for p in files if p.is_file()),
                    "disk_weight_bytes_written": s["disk_weight_bytes_written"],
                    "weight_files_written": s["weight_files_written"],
                    "weight_total_bytes": s["weight_total_bytes"],
                    "weight_host_view_bytes": s["weight_host_view_bytes"],
                    "weight_host_copy_bytes_peak": s["weight_host_copy_bytes_peak"],
                    "weight_host_copy_bytes_released": s["weight_host_copy_bytes_released"],
                    "weight_host_copy_bytes_live": s["weight_host_copy_bytes_live"],
                    "staging_bytes_peak": s["staging_bytes_peak"],
                    "peak_extra_host_bytes": s["peak_extra_host_bytes"],
                    "device_extra_weight_bytes": s["device_extra_weight_bytes"],
                    "unsupported_weight_dtypes": s["unsupported_weight_dtypes"],
                    "param_bytes_on_device": s["param_bytes_on_device"],
                }
            finally:
                runner.close()
        finally:
            os.chdir(old_cwd)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=["auto", "cpu", "xpu"])
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    results = []
    for name in ALL_BENCH_MODELS:
        r = run_one(name, args.device)
        results.append(r)
        if not args.json:
            print(
                f"[OK] {name} dev={r['device']} cos={r['cos']:.8f} "
                f"rssΔ={r['rss_delta_run_mb']}MB "
                f"weight={r['weight_total_bytes']}B view={r['weight_host_view_bytes']}B "
                f"copyPeak={r['weight_host_copy_bytes_peak']}B live={r['weight_host_copy_bytes_live']}B "
                f"stagingPeak={r['staging_bytes_peak']}B "
                f"peakExtraHost={r['peak_extra_host_bytes']}B "
                f"devExtra={r['device_extra_weight_bytes']}B "
                f"diskFiles={r['disk_files_added']} diskBytes={r['disk_bytes_added']}"
            )
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
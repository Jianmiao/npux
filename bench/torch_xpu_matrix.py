"""X6 回归矩阵：CPU/XPU fallback × 四基准模型 × 静态/动态 shape。

通过公开入口 ``torch.compile(model, backend="npux", options={"fallback_device": ...})``
运行：
- fallback: cpu（始终执行）；xpu（检测到 torch.xpu 可用时执行，可用 --fallbacks xpu 强制）
- models: TinyNet / TinyConvBlock / TinyResBlock / TinyDecoderBlock
- static: 固定 batch=2 重复执行（backend 只编译一次）
- dynamic: batch=2 预热后依次跑 batch=1 / batch=3（验证新 shape 结果与编译行为）

每格记录：cos/maxabs（相对 CPU eager）、NPU/fallback 节点数、NPU 占比、编译耗时、
首次调用耗时、稳态耗时、边界开销（stage_in/stage_out/boundary）、staging 峰值、
权重 host 共享/临时拷贝/磁盘写入、纯 fallback eager 基线耗时（xpu 可用时为纯 XPU eager）。

退出码 0 表示所有格通过；任一数值门槛不达标或异常返回非 0。

运行示例：
    .\\.venv\\Scripts\\python.exe bench\\torch_xpu_matrix.py --fallbacks cpu
    D:\\ComfyUI_windows_portable_intel\\python_embeded\\python.exe bench\\torch_xpu_matrix.py --fallbacks cpu,xpu --json docs\\x6_matrix_2026-12-18.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MODELS = ("TinyNet", "TinyConvBlock", "TinyResBlock", "TinyDecoderBlock")
MODES = ("static", "dynamic")


def _accuracy(out, ref):
    import torch
    import torch.nn.functional as F

    o = out.detach().float().cpu()
    r = ref.detach().float().cpu()
    if o.shape != r.shape:
        raise AssertionError(f"shape mismatch: {tuple(o.shape)} vs {tuple(r.shape)}")
    maxabs = (o - r).abs().max().item()
    cos = F.cosine_similarity(o.double().flatten(), r.double().flatten(), dim=0).item()
    return cos, maxabs


def _sync(torch, has_xpu):
    if has_xpu:
        torch.xpu.synchronize()


def _time_median_ms(torch, fn, has_xpu, warmup=2, iters=7):
    for _ in range(warmup):
        fn()
    _sync(torch, has_xpu)
    times = []
    for _ in range(iters):
        _sync(torch, has_xpu)
        t0 = time.perf_counter()
        fn()
        _sync(torch, has_xpu)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def _no_grad_call(torch, fn):
    def wrapped():
        with torch.no_grad():
            return fn()
    return wrapped


def _trace_metrics(runner):
    if runner is None:
        return {"boundary_ms": 0.0, "stage_in_ms": 0.0, "stage_out_ms": 0.0,
                "staging_bytes_peak": 0, "trace": []}
    try:
        trace = list(runner.last_trace)
    except Exception:
        trace = []
    try:
        rs = runner.summary()
    except Exception:
        rs = {}
    return {
        "boundary_ms": round(sum(float(t.get("boundary_ms", 0.0)) for t in trace), 4),
        "stage_in_ms": round(sum(float(t.get("stage_in_ms", 0.0)) for t in trace), 4),
        "stage_out_ms": round(sum(float(t.get("stage_out_ms", 0.0)) for t in trace), 4),
        "staging_bytes_peak": int(rs.get("staging_bytes_peak", 0) or 0),
        "trace": [(t.get("kind"), t.get("device"), len(t.get("nodes") or [])) for t in trace],
    }


def _run_cell(torch, tcb, model_name, fallback, mode, has_xpu, iters):
    from npux.benchmarks import ALL_BENCH_MODELS, bench_example_inputs

    torch._dynamo.reset()
    tcb.clear_compile_history()
    # 每格从冷编译开始，保证不同 fallback 的 compile 耗时口径一致
    try:
        from npux.frontend import torch_export as _te

        cache = getattr(_te, "_COMPILE_CACHE", None)
        if cache is not None:
            cache.clear()
    except Exception:
        pass
    torch.manual_seed(1234)
    model = ALL_BENCH_MODELS[model_name]().eval()
    x_base = bench_example_inputs(model_name, batch=2)[0]

    with torch.no_grad():
        ref_base = model(x_base)

    cm = torch.compile(model, backend="npux", options={"fallback_device": fallback})

    t0 = time.perf_counter()
    with torch.no_grad():
        out_base = cm(x_base)
    first_call_ms = (time.perf_counter() - t0) * 1000.0
    cos_base, maxabs_base = _accuracy(out_base, ref_base)
    worst_cos, worst_maxabs = cos_base, maxabs_base

    steady_ms_base = _time_median_ms(
        torch, _no_grad_call(torch, lambda: cm(x_base)), has_xpu, warmup=2, iters=iters
    )

    shape_results = [{"batch": 2, "cos": round(cos_base, 10),
                      "maxabs": round(maxabs_base, 8)}]
    events_expected = 1
    if mode == "dynamic":
        for b in (1, 3):
            xb = bench_example_inputs(model_name, batch=b)[0]
            with torch.no_grad():
                ref_b = model(xb)
            tb = time.perf_counter()
            with torch.no_grad():
                out_b = cm(xb)
            first_b_ms = (time.perf_counter() - tb) * 1000.0
            cos_b, maxabs_b = _accuracy(out_b, ref_b)
            worst_cos = min(worst_cos, cos_b)
            worst_maxabs = max(worst_maxabs, maxabs_b)
            shape_results.append({
                "batch": b,
                "cos": round(cos_b, 10),
                "maxabs": round(maxabs_b, 8),
                "first_call_ms": round(first_b_ms, 3),
            })
        x_last = bench_example_inputs(model_name, batch=3)[0]
        steady_ms_last = _time_median_ms(
            torch, _no_grad_call(torch, lambda: cm(x_last)), has_xpu, warmup=2, iters=iters
        )
    else:
        steady_ms_last = steady_ms_base

    history = tcb.compile_history()
    events = len(history)
    s = tcb.last_compile_summary() or {}
    runner = tcb.last_runner()
    tm = _trace_metrics(runner)
    rs = runner.summary() if runner is not None else {}
    compile_total_ms = 0.0
    compile_parts = []
    for h in history:
        v = h.get("compile_total_ms")
        if isinstance(v, (int, float)):
            compile_total_ms += float(v)
            compile_parts.append(round(float(v), 3))

    # 纯 fallback eager 基线（xpu fallback 且 xpu 可用时测纯 XPU eager，否则 CPU eager）
    if fallback == "xpu" and has_xpu:
        eager_model = copy.deepcopy(model).to("xpu")
        x_eager = x_base.to("xpu")
        with torch.no_grad():
            _ = eager_model(x_eager)
        eager_ms = _time_median_ms(
            torch, _no_grad_call(torch, lambda: eager_model(x_eager)),
            has_xpu, warmup=2, iters=iters
        )
        eager_device = "xpu"
        del eager_model, x_eager
    else:
        with torch.no_grad():
            _ = model(x_base)
        eager_ms = _time_median_ms(
            torch, _no_grad_call(torch, lambda: model(x_base)),
            has_xpu, warmup=2, iters=iters
        )
        eager_device = "cpu"

    cell = {
        "fallback": fallback,
        "model": model_name,
        "mode": mode,
        "ok": True,
        "events": events,
        "expected_events": events_expected if mode == "static" else 3,
        "cos": round(worst_cos, 10),
        "maxabs": round(worst_maxabs, 8),
        "shapes": shape_results,
        "npu_nodes": int(s.get("npu_nodes", 0) or 0),
        "fallback_nodes": int(s.get("fallback_nodes", 0) or 0),
        "npu_ratio": s.get("npu_ratio"),
        "status": s.get("status"),
        "degraded": s.get("degraded"),
        "compile_total_ms": round(compile_total_ms, 3),
        "compile_parts_ms": compile_parts,
        "compile_cache_hits": int(s.get("compile_cache_hits", 0) or 0),
        "compile_cache_misses": int(s.get("compile_cache_misses", 0) or 0),
        "first_call_ms": round(first_call_ms, 3),
        "steady_ms_base": round(steady_ms_base, 4),
        "steady_ms_last": round(steady_ms_last, 4),
        "eager_ms": round(eager_ms, 4),
        "eager_device": eager_device,
        "boundary_ms": tm["boundary_ms"],
        "stage_in_ms": tm["stage_in_ms"],
        "stage_out_ms": tm["stage_out_ms"],
        "staging_bytes_peak": tm["staging_bytes_peak"],
        "trace": tm["trace"],
        "weight_total_bytes": int(s.get("weight_total_bytes", 0) or 0),
        "weight_host_view_bytes": int(s.get("weight_host_view_bytes", 0) or 0),
        "weight_host_copy_bytes_peak": int(s.get("weight_host_copy_bytes_peak", 0) or 0),
        "disk_weight_bytes_written": int(s.get("disk_weight_bytes_written", 0) or 0),
        "weight_files_written": int(s.get("weight_files_written", 0) or 0),
        "out_device": str(out_base.device),
        "last_runner_compile_total_ms": round(float(rs.get("compile_total_ms", 0.0) or 0.0), 3),
    }

    failures = []
    if worst_cos < 0.9999:
        failures.append(f"cos {worst_cos} < 0.9999")
    if worst_maxabs > 5e-3:
        failures.append(f"maxabs {worst_maxabs} > 5e-3")
    if cell["npu_nodes"] <= 0:
        failures.append("npu_nodes == 0")
    if cell["weight_host_view_bytes"] != cell["weight_total_bytes"]:
        failures.append("weight_host_view_bytes != weight_total_bytes")
    if cell["weight_host_copy_bytes_peak"] != 0:
        failures.append(f"weight_host_copy_bytes_peak={cell['weight_host_copy_bytes_peak']}")
    if cell["disk_weight_bytes_written"] != 0:
        failures.append("disk_weight_bytes_written != 0")
    if cell["weight_files_written"] != 0:
        failures.append("weight_files_written != 0")
    if mode == "static" and events != 1:
        failures.append(f"static events={events} != 1")
    if mode == "dynamic" and events < 2:
        failures.append(f"dynamic events={events} < 2")
    if cell["status"] != "compiled":
        failures.append(f"status={cell['status']}")
    if failures:
        cell["ok"] = False
        cell["failures"] = failures
    return cell


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fallbacks", default="auto",
                    help="auto | cpu | xpu | cpu,xpu（auto: cpu + 可用时的 xpu）")
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--json", default=None, help="把矩阵结果写入 JSON 文件")
    args = ap.parse_args()

    import torch
    from npux.backends.npu import NpuBackend

    # 先初始化 NPU runtime，再触碰 torch.xpu
    backend = NpuBackend()
    npu_ok = bool(backend.available())
    xpu_mod = getattr(torch, "xpu", None)
    has_xpu = bool(xpu_mod is not None and xpu_mod.is_available())
    if not npu_ok:
        print(f"X6 MATRIX FAILED: NPU 不可用: {getattr(backend, '_err', None)}")
        return 1

    import npux.frontend.torch_compile_backend as tcb

    if args.fallbacks == "auto":
        fallbacks = ["cpu"] + (["xpu"] if has_xpu else [])
    else:
        fallbacks = [f.strip() for f in args.fallbacks.split(",") if f.strip()]
    for f in fallbacks:
        if f not in ("cpu", "xpu"):
            print(f"X6 MATRIX FAILED: 未知 fallback {f!r}")
            return 2
        if f == "xpu" and not has_xpu:
            print("X6 MATRIX FAILED: 请求 xpu fallback 但当前 torch.xpu 不可用")
            return 2

    meta = {
        "date": "2026-12-18",
        "torch": torch.__version__,
        "xpu_available": has_xpu,
        "npu_available": npu_ok,
        "fallbacks": fallbacks,
        "models": list(MODELS),
        "modes": list(MODES),
        "thresholds": {"cos_min": 0.9999, "maxabs_max": 5e-3,
                       "weight_host_copy_peak": 0, "disk_weight_bytes_written": 0},
        "iters": args.iters,
    }
    print(f"X6 matrix torch={meta['torch']} xpu={has_xpu} fallbacks={fallbacks} iters={args.iters}")

    cells = []
    for fallback in fallbacks:
        for model_name in MODELS:
            for mode in MODES:
                try:
                    cell = _run_cell(torch, tcb, model_name, fallback, mode, has_xpu, args.iters)
                except Exception as exc:
                    cell = {
                        "fallback": fallback, "model": model_name, "mode": mode,
                        "ok": False, "failures": [f"exception: {type(exc).__name__}: {exc}"],
                    }
                cells.append(cell)
                tag = "OK" if cell.get("ok") else "FAIL"
                if cell.get("ok"):
                    print(
                        f"[{tag}] {fallback:3s} {model_name:15s} {mode:7s} "
                        f"cos={cell['cos']:.9f} maxabs={cell['maxabs']:.3g} "
                        f"npu={cell['npu_nodes']}/{cell['npu_nodes'] + cell['fallback_nodes']} "
                        f"events={cell['events']} compile={cell['compile_total_ms']:.1f}ms "
                        f"first={cell['first_call_ms']:.1f}ms steady={cell['steady_ms_last']:.3f}ms "
                        f"eager({cell['eager_device']})={cell['eager_ms']:.3f}ms "
                        f"boundary={cell['boundary_ms']:.3f}ms staging={cell['staging_bytes_peak']}B"
                    )
                else:
                    print(f"[{tag}] {fallback:3s} {model_name:15s} {mode:7s} {cell.get('failures')}")

    all_ok = all(c.get("ok") for c in cells)
    result = {"meta": meta, "all_ok": all_ok, "cells": cells}
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"JSON -> {args.json}")
    passed = sum(1 for c in cells if c.get("ok"))
    print(f"X6 MATRIX {'ALL OK' if all_ok else 'FAILED'} cells={passed}/{len(cells)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
"""Standalone NPUX Level Zero runtime smoke test.

Placed next to precompiled blobs (relu_<platform>.blob / mlp_<platform>.blob),
it enumerates Level Zero NPU drivers, resolves the NPU target from device id,
loads the blob with npux.zero.Runtime (no OpenVINO runtime) and checks outputs
against numpy reference values.

Frozen into a single exe with PyInstaller for machines without Python.
"""
from __future__ import annotations

import os
import sys
import time
import traceback


def _base_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def _cos(a, b) -> float:
    import numpy as np
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.dot(a, b) / denom)


def _blob_dir() -> str:
    return os.environ.get("NPUX_SMOKE_BLOBS") or _base_dir()


def main() -> int:
    print("=== NPUX runtime smoke (B390 / NPU5010 focused) ===")
    print("exe:", sys.executable)
    print("python:", sys.version.split()[0], "| platform:", sys.platform)
    print("blob_dir:", _blob_dir())
    print("time:", time.strftime("%Y-%m-%d %H:%M:%S"))

    if not getattr(sys, "frozen", False):
        root = os.path.dirname(_base_dir())
        if root not in sys.path:
            sys.path.insert(0, root)

    import numpy as np

    try:
        import npux
        from npux import targets
        from npux.zero import Runtime
    except Exception as exc:  # noqa: BLE001
        print("[FAIL] import npux:", type(exc).__name__, exc)
        traceback.print_exc()
        return 2

    print("npux_version:", npux.__version__)
    try:
        ids = targets.probe_device_ids()
        print("level_zero_device_ids:", [hex(i) for i in ids])
        t = targets.detect_target()
        print("detected_target:", None if t is None else f"{t.platform} ({t.name}) dev={hex(t.device_id)}")
        if t is None:
            t = targets.resolve_target()
            print("fallback_resolved_target:", t.platform)
    except Exception as exc:  # noqa: BLE001
        print("[FAIL] target detection:", type(exc).__name__, exc)
        traceback.print_exc()
        return 3

    platform = t.platform
    try:
        rt = Runtime()
    except Exception as exc:  # noqa: BLE001
        print("[FAIL] Runtime():", type(exc).__name__, exc)
        traceback.print_exc()
        return 4

    exts = sorted(rt.extensions)
    print("runtime_extensions_count:", len(exts))
    print("runtime_graph_exts:", [e for e in exts if "graph" in e.lower()])
    print("runtime_ddi_table:", hex(rt._graph_ddi_table.value) if rt._graph_ddi_table else None)
    try:
        print("runtime_device_handle:", hex(rt.device.value) if rt.device else None)
    except Exception:  # noqa: BLE001
        pass
    try:
        import json as _json
        print("runtime_abi_report:", _json.dumps(rt.abi_report(), ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        print("runtime_abi_report_error:", type(exc).__name__, exc)
    # 只读当前 graph 扩展版本声明存在的槽位，避免老驱动（1.3 表到 slot 14）越界读
    try:
        import ctypes
        entries = ctypes.cast(rt._graph_ddi_table.value, ctypes.POINTER(ctypes.c_void_p))
        max_slot = int(getattr(rt, "ddi_max_slot", 8))
        slots = {i: (hex(entries[i]) if entries[i] else None) for i in range(max_slot + 1)}
        print("ddi_slots:", slots)
    except Exception as exc:  # noqa: BLE001
        print("ddi_slots_error:", type(exc).__name__, exc)

    results = {}

    # ---- case 1: Relu 1x4x4 f16 ----
    try:
        path = os.path.join(_blob_dir(), f"relu_{platform}.blob")
        with open(path, "rb") as fp:
            blob = fp.read()
        print(f"[relu] blob={path} bytes={len(blob)}")
        t0 = time.perf_counter()
        g = rt.load(blob)
        load_ms = (time.perf_counter() - t0) * 1000.0
        print("[relu] args:", [(a.name, a.is_input, a.shape, a.precision) for a in g.args])
        x = np.linspace(-2.0, 2.0, 16, dtype=np.float32).reshape(1, 4, 4).astype(np.float16)
        outs = g.outputs
        y = g.run({"x": x})[outs[0].name]
        ref = np.maximum(x, np.float16(0.0))
        maxabs = float(np.max(np.abs(y.astype(np.float32) - ref.astype(np.float32))))
        cos = _cos(y, ref)
        print(f"[relu] load_ms={load_ms:.3f} out_shape={y.shape} dtype={y.dtype} maxabs={maxabs:.6g} cos={cos:.9f}")
        print("[relu] sample_out:", np.asarray(y, dtype=np.float32).ravel()[:8].tolist())
        ok = maxabs <= 1e-2 and cos >= 0.999
        results["relu"] = bool(ok)
        g.close()
    except Exception as exc:  # noqa: BLE001
        print("[FAIL] relu:", type(exc).__name__, exc)
        traceback.print_exc()
        results["relu"] = False

    # ---- case 2: MatMul + Relu [1,8] x [8,8] f16 ----
    try:
        path = os.path.join(_blob_dir(), f"mlp_{platform}.blob")
        with open(path, "rb") as fp:
            blob = fp.read()
        print(f"[mlp] blob={path} bytes={len(blob)}")
        t0 = time.perf_counter()
        g = rt.load(blob)
        load_ms = (time.perf_counter() - t0) * 1000.0
        print("[mlp] args:", [(a.name, a.is_input, a.shape, a.precision) for a in g.args])
        x = np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(1, 8).astype(np.float16)
        w = (np.arange(64, dtype=np.float32).reshape(8, 8) / 64.0).astype(np.float16)
        outs = g.outputs
        y = g.run({"x": x})[outs[0].name]
        ref = np.maximum(x.astype(np.float32) @ w.astype(np.float32), 0.0).astype(np.float16)
        maxabs = float(np.max(np.abs(y.astype(np.float32) - ref.astype(np.float32))))
        cos = _cos(y, ref)
        print(f"[mlp] load_ms={load_ms:.3f} out_shape={y.shape} dtype={y.dtype} maxabs={maxabs:.6g} cos={cos:.9f}")
        print("[mlp] sample_out:", np.asarray(y, dtype=np.float32).ravel()[:8].tolist())
        ok = maxabs <= 2e-2 and cos >= 0.999
        results["mlp"] = bool(ok)
        g.close()
    except Exception as exc:  # noqa: BLE001
        print("[FAIL] mlp:", type(exc).__name__, exc)
        traceback.print_exc()
        results["mlp"] = False

    print("summary:", results)
    if results.get("relu") and results.get("mlp"):
        print("=== RESULT: PASS ===")
        return 0
    print("=== RESULT: FAIL ===")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
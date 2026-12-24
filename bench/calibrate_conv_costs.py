"""标定零编译 Conv2D 内核的实机单次耗时，写入 manifest 的 conv_ms 字段。

用法（开发机，需有已编译好的 artifacts/zero_kernels）：
    .\\.venv\\Scripts\\python.exe bench\\calibrate_conv_costs.py [--reps 3]

运行期 ZeroCompileRuntime 在选空间分块时优先用 manifest 的 conv_ms 做真实
耗时估计；缺失时退回字节量感知的通用代价模型，不依赖本脚本即可工作。
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--manifest", default=str(ROOT / "artifacts" / "zero_kernels" / "manifest.json"))
    ap.add_argument("--only-missing", action="store_true")
    args = ap.parse_args()

    import numpy as np
    from npux.zero_runtime import ZeroCompileRuntime

    mpath = Path(args.manifest)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    rt = ZeroCompileRuntime()
    targets = []
    for key, rec in manifest["kernels"].items():
        cm = rec.get("conv") or rec.get("affine_conv")
        kind = rec.get("kind")
        if not isinstance(cm, dict) or not kind:
            continue
        if args.only_missing and rec.get("conv_ms") is not None:
            continue
        targets.append((key, kind, cm, rec))
    print(f"calibrating {len(targets)} conv kernels (reps={args.reps})", flush=True)
    t_all = time.perf_counter()
    rng = np.random.default_rng(0)
    done = 0
    for key, kind, cm, rec in targets:
        xs = tuple(int(v) for v in cm["x"])
        ws = tuple(int(v) for v in cm["w"])
        ys = tuple(int(v) for v in cm["y"])
        x = rng.standard_normal(xs, dtype=np.float32) * np.float32(0.05)
        w = rng.standard_normal(ws, dtype=np.float32) * np.float32(0.02)
        b = np.zeros(tuple(int(v) for v in rec.get("inputs", {}).get("b", [1, ys[1], 1, 1])), np.float32)
        feeds = {"x": x, "w": w, "b": b}
        ins = rec.get("inputs", {}) or {}
        if "scale" in ins:
            feeds["scale"] = np.ones(tuple(int(v) for v in ins["scale"]), np.float32)
            feeds["bias"] = np.zeros(tuple(int(v) for v in ins["bias"]), np.float32)
        if cm.get("residual") or "r" in ins:
            feeds["r"] = np.zeros(ys, np.float32)
        try:
            rt._call(kind, **feeds)
            ts = []
            for _ in range(max(1, args.reps)):
                t0 = time.perf_counter()
                rt._call(kind, **feeds)
                ts.append((time.perf_counter() - t0) * 1000.0)
            rec["conv_ms"] = round(statistics.median(ts), 3)
            done += 1
            print(f"[{done}/{len(targets)}] {kind:58s} S={xs[3]:4d} ms={rec['conv_ms']:9.3f}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] {kind}: {exc!r}", flush=True)
        finally:
            del feeds, x, w, b
            gc.collect()
    rt.close()
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done {done}/{len(targets)} in {time.perf_counter() - t_all:.1f}s -> {mpath}")


if __name__ == "__main__":
    main()
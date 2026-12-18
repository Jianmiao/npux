"""一键自检（ONNX 清理后口径）。

默认快检：单测 + PyTorch torch.export 桥接 PoC。
--full 追加：examples/mlp_e2e.py（自研 IR → VCL blob → NPU 最小闭环）。

用法：
  python bench/selfcheck.py
  python bench/selfcheck.py --full
退出码：0 全绿；1 任一项失败。
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
OUT = os.path.join(ROOT, "bench", "selfcheck.json")

QUICK = [
    ("单测", [PY, "-m", "pytest", "tests", "-q", "--no-header", "-p", "no:warnings"]),
    ("torch.export 桥接 PoC", [PY, os.path.join(ROOT, "bench", "poc_torch_export_npu.py")]),
]

FULL = [
    ("IR→VCL→NPU 最小闭环", [PY, os.path.join(ROOT, "examples", "mlp_e2e.py")]),
]


def run(name, cmd):
    t = time.perf_counter()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t
    tail = (p.stdout or "")[-600:] + (p.stderr or "")[-600:]
    ok = p.returncode == 0
    print(f"[{'OK' if ok else 'FAIL'}] {name:<22} {dt:6.1f}s  exit={p.returncode}")
    if not ok:
        print("   " + tail.replace("\n", "\n   ")[-1200:])
    return {"name": name, "ok": ok, "exit": p.returncode,
            "seconds": round(dt, 1), "tail": tail[-400:] if not ok else ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    steps = QUICK + (FULL if args.full else [])
    results = [run(n, c) for n, c in steps]
    total = round(sum(r["seconds"] for r in results), 1)
    green = all(r["ok"] for r in results)
    print(f"\n{'ALL GREEN' if green else 'RED'}  {len(results)} 项  {total}s")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"green": green, "total_seconds": total, "full": args.full,
                   "steps": results}, f, indent=2, ensure_ascii=False)
    return 0 if green else 1


if __name__ == "__main__":
    sys.exit(main())
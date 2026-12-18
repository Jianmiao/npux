"""v0.6 一键自检：把散落的必过项串成一条命令。

默认跑「快检」（约 1–2 分钟）：单测、兼容预检、异常语义、CPU 回退、真实 HF 权重、
代价模型、覆盖率口径。
--full 追加：四格式、五模型回归、桶化 8..600、三构造器矩阵、性能报告。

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

ROOT = r"E:\Intel NPU推理后端自建"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
OUT = os.path.join(ROOT, "bench", "selfcheck.json")

QUICK = [
    ("单测", [PY, "-m", "pytest", "tests", "-q", "--no-header", "-p", "no:warnings"]),
    ("blob 兼容预检", [PY, os.path.join(ROOT, "bench", "p3_compat.py")]),
    ("异常语义", [PY, os.path.join(ROOT, "bench", "p3_semantics.py")]),
    ("CPU 回退", [PY, os.path.join(ROOT, "bench", "p5_fallback.py")]),
    ("真实 HF 权重", [PY, os.path.join(ROOT, "bench", "p6_hf.py")]),
    ("代价模型", [PY, os.path.join(ROOT, "bench", "p4_cost.py")]),
    ("覆盖率口径", [PY, "-m", "npux.coverage", "--types",
                    os.path.join(ROOT, "models", "resnet18.onnx"),
                    "--probe", os.path.join(ROOT, "bench", "p1_corpus.json")]),
]

FULL = [
    ("四格式", [PY, os.path.join(ROOT, "bench", "p2_formats.py")]),
    ("五模型回归", [PY, os.path.join(ROOT, "bench", "p3_regression.py")]),
    ("桶化 8..600", [PY, os.path.join(ROOT, "bench", "p5_buckets.py")]),
    ("三构造器矩阵", [PY, os.path.join(ROOT, "bench", "p6_matrix.py")]),
    ("性能报告", [PY, os.path.join(ROOT, "bench", "report.py")]),
    ("G6 泛化矩阵", [PY, os.path.join(ROOT, "bench", "g6_matrix.py"), "--reps", "1"]),
]


def run(name, cmd):
    t = time.perf_counter()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    dt = (time.perf_counter() - t)
    tail = (p.stdout or "")[-600:] + (p.stderr or "")[-600:]
    ok = p.returncode == 0
    print(f"[{'OK' if ok else 'FAIL'}] {name:<14} {dt:6.1f}s  exit={p.returncode}")
    if not ok:
        print("   " + tail.replace("\n", "\n   ")[-1200:])
    return {"name": name, "ok": ok, "exit": p.returncode, "seconds": round(dt, 1),
            "tail": tail[-400:] if not ok else ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    steps = QUICK + (FULL if args.full else [])
    results = [run(n, c) for n, c in steps]
    total = round(sum(r["seconds"] for r in results), 1)
    green = all(r["ok"] for r in results)
    print(f"\n{'ALL GREEN' if green else 'RED'}  {len(results)} 项  {total}s")
    json.dump({"green": green, "total_seconds": total, "full": args.full,
               "steps": results}, open(OUT, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    return 0 if green else 1


if __name__ == "__main__":
    sys.exit(main())

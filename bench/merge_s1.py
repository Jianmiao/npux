"""汇总 S1 的所有对拍结果成一张表。"""

import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "bench")
OUT = os.path.join(BENCH, "s1_summary.json")

ORDER = ["resnet18", "mobilenetv2", "bert-base", "whisper-tiny", "qwen2.5-0.5b"]


def main():
    rows = {}
    for p in glob.glob(os.path.join(BENCH, "s1_*.json")):
        if os.path.basename(p) == "s1_summary.json":
            continue
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if "model" not in d or "accuracy" not in d:
            continue  # 剖析/探针数据不是对拍结果，字段不同
        rows[d["model"]] = d

    summary = {"models": {}, "all_passed": True, "generated_at": None}
    print(f"{'model':14s} {'nodes':>6s} {'cover':>7s} {'cosine':>12s} {'max_abs':>11s} "
          f"{'ours_ms':>9s} {'ov_ms':>8s} {'vs_ov':>6s}  pass")
    print("-" * 92)
    for name in ORDER:
        d = rows.get(name)
        if not d:
            continue
        a = d["accuracy"]
        ours = d["npuforge_cpu"]["run_ms"]
        ov = d["openvino_cpu_ms"]
        ratio = ours / ov if ov else float("inf")
        summary["models"][name] = {
            "nodes": d["coverage"]["total_ops"],
            "union_ratio": d["coverage"]["union_ratio"],
            "cosine": a["cosine"],
            "max_abs_err": a["max_abs_err"],
            "ours_ms": ours,
            "openvino_ms": ov,
            "slowdown_vs_ov": round(ratio, 2),
            "frontend_load_ms": d["frontend"]["load_ms"],
            "passed": d["passed"],
        }
        summary["all_passed"] &= bool(d["passed"])
        print(f"{name:14s} {d['coverage']['total_ops']:6d} "
              f"{d['coverage']['union_ratio']*100:6.1f}% {a['cosine']:12.8f} "
              f"{a['max_abs_err']:11.2e} {ours:9.1f} {ov:8.1f} {ratio:5.1f}x  "
              f"{'PASS' if d['passed'] else 'FAIL'}")

    import time
    summary["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n全部通过: {summary['all_passed']}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

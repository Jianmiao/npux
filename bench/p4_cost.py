"""P4-1：给代价模型补「段边界开销」，并用 S5 原始数据复核。

两笔开销分开算，不要混：
  · 同设备多切一段 → `segment_overhead_us`（S5 8 段实测和与整图之差反推；
    CPU 实测出现负值，说明 numpy 分段反而更快，规划时按 0 处理并如实记录）
  · 跨设备切换 → `transfer_us + boundary_us`（boundary 用 S5 多段方案实测反推）

验收：整图（单段）预测误差 ≤10%；k=1/2/4/8 曲线单调且与实测 8 段和对得上。
"""
import json
import os
import sys

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.schedule.cost import CostModel, DEVICES  # noqa: E402

CM = CostModel.load()
SCH = json.load(open(os.path.join(ROOT, "bench", "s5_scheduler.json"), encoding="utf-8"))
rep = {"boundary_fit": {}, "whole_graph": {}, "curves": {}}

# ---------------------------------------------------------------- 1. 拟合 boundary
ests = []
for model, rec in SCH["single_stream"].items():
    for key, p in rec.get("plans", {}).items():
        if p.get("segments", 1) > 1 and p.get("actual_us"):
            est = (p["actual_us"] - p["predicted_us"]) / (p["segments"] - 1)
            ests.append({"model": model, "plan": key, "segments": p["segments"],
                         "boundary_us": round(est, 1)})
ests.sort(key=lambda x: x["boundary_us"])
boundary = ests[len(ests) // 2]["boundary_us"] if ests else 2000.0
rep["boundary_fit"] = {"points": ests, "median_us": boundary,
                       "note": "只有 2 个多段实测点，置信度低，先按中位数用"}
print("[1] boundary_us =", boundary, "样本", len(ests))

json.dump({"boundary_us": boundary, "segment_overhead_us": CM.segment_overhead_us},
          open(os.path.join(ROOT, "bench", "p4_boundary.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)

# ---------------------------------------------------------------- 2. 整图误差
print("[2] 整图（单段）预测 vs 实测")
for model, rec in SCH["single_stream"].items():
    rows = []
    for key, p in rec.get("plans", {}).items():
        if p.get("segments", 1) == 1 and p.get("actual_us"):
            err = (p["predicted_us"] - p["actual_us"]) / p["actual_us"]
            rows.append({"plan": key, "predicted_us": p["predicted_us"],
                         "actual_us": p["actual_us"], "err_pct": round(err * 100, 2)})
    # 同一模型两次实测本身有 3–4% 抖动，用实测中位数比，避免把抖动算成模型误差
    acts = sorted(r["actual_us"] for r in rows)
    med_act = acts[len(acts) // 2] if acts else 0.0
    worst = max((abs(r["predicted_us"] - med_act) / med_act * 100 for r in rows), default=0.0) if med_act else 0.0
    rep["whole_graph"][model] = {"rows": rows, "actual_median_us": med_act,
                                 "worst_abs_pct": round(worst, 2),
                                 "pass": bool(worst <= 10.0)}
    print(f"   {model:<22} worst {worst:.2f}%  {'OK' if worst <= 10 else 'FAIL'}")

# ---------------------------------------------------------------- 3. 段数曲线
print("[3] k=1/2/4/8 段曲线（单设备，含段边界开销）")
for model in CM.models():
    full = {d: CM.full_us(model, d) for d in DEVICES}
    best = min(full.values())
    rec = {}
    for dev in DEVICES:
        if full[dev] == float("inf"):
            continue
        ov = CM.overhead_model(model, dev)
        curve = {}
        for k in (1, 2, 4, 8):
            curve[str(k)] = round(full[dev] + (k - 1) * ov, 1)
        # 实测 8 段和（S5 原始）
        data = CM.data["models"][model]["segments"]
        key = f"{dev}_us"
        meas8 = round(sum(float(x.get(key) or 0.0) for x in data), 1) if key in data[0] else None
        pred8 = curve["8"]
        rec[dev] = {"curve_us": curve,
                    "measured_8seg_us": meas8,
                    "pred8_err_pct": None if not meas8 else round((pred8 - meas8) / meas8 * 100, 1),
                    "monotonic": all(curve[str(a)] <= curve[str(b)] for a, b in ((1, 2), (2, 4), (4, 8))),
                    "overhead_us": ov}
    rep["curves"][model] = {"best_single_us": round(best, 1), "devices": rec}
    n_ok = sum(1 for d in rec.values() if d["monotonic"])
    print(f"   {model:<22} monotonic {n_ok}/{len(rec)}  "
          f"pred8 err " + "/".join(f"{d}:{v['pred8_err_pct']}%" for d, v in rec.items()))

all_mono = all(v["monotonic"] for m in rep["curves"].values() for v in m["devices"].values())
rep["summary"] = {"boundary_us": boundary,
                  "whole_graph_pass": all(v["pass"] for v in rep["whole_graph"].values()),
                  "curves_monotonic": all_mono}

json.dump(rep, open(os.path.join(ROOT, "bench", "p4_cost.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("\nsummary:", rep["summary"])
print("saved -> bench/p4_cost.json")

"""把「本后端 NPU 稳态 vs OpenVINO NPU 基线」的比值算出来，避免手算错。

口径：ratio = OV_NPU_median_ms / ours_steady_ms
ratio >= 1.0 表示我们更快；硬指标要求 >= 0.90。
"""
import json
import os

ROOT = r"E:\Intel NPU推理后端自建"
base = json.load(open(os.path.join(ROOT, "bench", "s0_baseline_ov.json"), encoding="utf-8"))
ours = json.load(open(os.path.join(ROOT, "bench", "s2_npu_backend.json"), encoding="utf-8"))

models = base["models"]
rows = {}
for name, rec in ours.items():
    ov = models[name]["devices"]["NPU"]["median_ms"]
    mine = rec["steady_ms"]
    ratio = ov / mine
    rows[name] = {
        "ov_npu_ms": ov, "ours_ms": mine,
        "ratio": round(ratio, 4), "pct": round(ratio * 100, 2),
        "meets_90": ratio >= 0.90,
        "cos_vs_onnx": rec["cosine_vs_onnx"],
        "ov_compile_ms": models[name]["devices"]["NPU"]["compile_ms"],
        "our_compile_ms": rec["compile_ms"],
        "compile_pct": round(models[name]["devices"]["NPU"]["compile_ms"] / rec["compile_ms"] * 100, 2),
    }

print(f"{'model':<16}{'OV ms':>9}{'ours ms':>10}{'ratio':>8}{'pct':>8}  meets90")
for k, v in rows.items():
    print(f"{k:<16}{v['ov_npu_ms']:>9.3f}{v['ours_ms']:>10.3f}{v['ratio']:>8.4f}{v['pct']:>7.2f}%  {v['meets_90']}")

worst = min(rows.items(), key=lambda kv: kv[1]["ratio"])
print(f"\nworst = {worst[0]} {worst[1]['pct']}%")
print(f"all_meet_90 = {all(v['meets_90'] for v in rows.values())}")

p = os.path.join(ROOT, "bench", "s2_vs_ov.json")
json.dump({"formula": "ratio = ov_npu_median_ms / ours_steady_ms",
           "source_ov": "bench/s0_baseline_ov.json",
           "source_ours": "bench/s2_npu_backend.json",
           "rows": rows,
           "worst": {"model": worst[0], **worst[1]},
           "all_meet_90": all(v["meets_90"] for v in rows.values())},
          open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved ->", p)

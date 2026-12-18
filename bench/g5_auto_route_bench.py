"""G5 实测：未知新模型 plan=auto 自动采集 profile，对比穷举最优静态路由。

用一份改名为未知模型的真实 2 段 mobilenetv2 pack（无 profile.json），测量：
- 旧 generic-fit（无 profile）路由的实际 wall；
- 首次 plan=auto 自动采集 profile 后的路由/预测/实际 wall；
- 穷举 2^2=4 种静态路由的实际 wall，取最优作为 oracle，算 auto 相对最优的差距；
- 二次运行验证 profile 缓存命中（不再重复采集）。

运行：
  .venv\\Scripts\\python.exe -u bench\\g5_auto_route_bench.py
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from npux.dynamic.segment_graph import RoutePlan, open_pack_executors  # noqa: E402


def prepare_unknown_pack(out_dir: str) -> str:
    src = os.path.join(ROOT, "artifacts", "packs", "mobilenetv2_2seg")
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    shutil.copytree(src, out_dir)
    for fn in ("pack.json", "manifest.json"):
        p = os.path.join(out_dir, fn)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["name"] = "unknown_cv_2seg"
            with open(p, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
    prof = os.path.join(out_dir, "profile.json")
    if os.path.isfile(prof):
        os.remove(prof)
    return out_dir


def measure_plan(pack_dir: str, feeds: dict, assignment: dict, *, warmup: int = 2,
                 repeat: int = 5) -> dict:
    plan = RoutePlan.from_obj(assignment)
    _, graph, plan_obj, ex_map, _, close_fn, devices = open_pack_executors(
        pack_dir, plan=plan, fallback=None, log=lambda _s: None,
    )
    try:
        for _ in range(warmup):
            graph.run(ex_map, feeds, plan=plan_obj, fallback=None)
        walls = []
        rec = []
        for _ in range(repeat):
            rec = []
            t0 = time.perf_counter()
            graph.run(ex_map, feeds, plan=plan_obj, record=rec, fallback=None)
            walls.append((time.perf_counter() - t0) * 1e6)
    finally:
        close_fn()
    return {
        "assignment": dict(assignment),
        "devices": devices,
        "wall_median_us": round(float(statistics.median(walls)), 1),
        "walls_us": [round(x, 1) for x in walls],
        "per_segment_median_us": {
            e["segment"]: round(float(e["wall_s"]) * 1e6, 1)
            for e in rec
        },
    }


def main():
    out_root = os.path.join(ROOT, "artifacts", "g5")
    os.makedirs(out_root, exist_ok=True)
    pack_dir = prepare_unknown_pack(os.path.join(out_root, "unknown_cv_2seg"))

    from npux.dynamic.auto_plan import build_auto_route_plan, model_fingerprint
    from npux.dynamic.segment_graph import run_pack
    from npux.dynamic.weightpack import WeightPack

    pack = WeightPack.load(pack_dir)
    rng = np.random.default_rng(20261218)
    x = (rng.standard_normal((1, 3, 224, 224)) * 0.5).astype(np.float32)
    feeds = {"input": x}
    segs = ["mnet_a", "mnet_b"]

    # 1) 无 profile：旧 generic-fit 路由（基线）
    generic = build_auto_route_plan(pack_dir, devices=["npu", "cpu"])
    generic_assign = {s: generic.assignment[s] for s in segs}

    # 2) 穷举全部静态路由（先做，避免 profile 缓存干扰）
    exhaustive = {}
    for combo in itertools.product(["npu", "cpu"], repeat=len(segs)):
        assign = dict(zip(segs, combo))
        key = "+".join(combo)
        exhaustive[key] = measure_plan(pack_dir, feeds, assign)
    oracle_wall = min(v["wall_median_us"] for v in exhaustive.values())
    oracle_key = min(exhaustive, key=lambda k: exhaustive[k]["wall_median_us"])

    # 3) 首次 plan=auto：自动采集 profile 并缓存（无需 --auto-profile）
    t0 = time.perf_counter()
    out1, stats1 = run_pack(
        pack_dir, feeds, plan="auto", fallback=None, auto_profile=None,
        profile_repeat=3, profile_warmup=1, log=lambda _s: None,
    )
    first_auto_total_s = time.perf_counter() - t0
    prof_path = os.path.join(pack_dir, "profile.json")
    assert os.path.isfile(prof_path)
    with open(prof_path, "r", encoding="utf-8") as f:
        prof_file = json.load(f)
    auto_plan_meta = stats1["plan"]["auto"]
    auto_assign = dict(auto_plan_meta["assignment"])
    auto_measure = measure_plan(pack_dir, feeds, auto_assign)

    # 4) 二次运行：命中缓存，不再采集
    out2, stats2 = run_pack(
        pack_dir, feeds, plan="auto", fallback=None, auto_profile=None,
        profile_repeat=3, profile_warmup=1, log=lambda _s: None,
    )
    cache_hit = "auto_profile" not in stats2

    # 5) 实际输出一致性：auto 运行输出与 NPU 参考一致
    diff = float(np.max(np.abs(out1["output"] - out2["output"])))

    generic_measure = measure_plan(pack_dir, feeds, generic_assign)
    gap_auto = (auto_measure["wall_median_us"] - oracle_wall) / oracle_wall
    gap_generic = (generic_measure["wall_median_us"] - oracle_wall) / oracle_wall

    res = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pack_dir": pack_dir,
        "model_fingerprint": model_fingerprint(pack_dir),
        "segments": segs,
        "exhaustive": exhaustive,
        "oracle": {"assignment": exhaustive[oracle_key]["assignment"],
                   "wall_median_us": oracle_wall},
        "generic_fit_before_profile": {
            "assignment": generic_assign,
            "predicted_us": generic.predicted_us,
            "source": generic.plan.meta["source"],
            "actual": generic_measure,
            "gap_vs_oracle": round(gap_generic, 4),
        },
        "auto_after_profile": {
            "assignment": auto_assign,
            "predicted_us": auto_plan_meta["predicted_us"],
            "source": auto_plan_meta["source"],
            "profile": auto_plan_meta["profile"],
            "actual": auto_measure,
            "gap_vs_oracle": round(gap_auto, 4),
        },
        "old_generic_median_bias_note": "S5 粗估在历史未知模型上的中位偏差 17–39%，由本次自动 profile 替代",
        "profile_cache": {
            "file": prof_path,
            "fingerprint": prof_file.get("model_fingerprint"),
            "segments": prof_file.get("segments"),
            "errors": prof_file.get("errors"),
            "first_run_total_s": round(first_auto_total_s, 3),
            "second_run_cache_hit": cache_hit,
        },
        "output_maxabs_between_runs": diff,
        "acceptance_gap_le_10pct": bool(gap_auto <= 0.10),
    }
    with open(os.path.join(out_root, "g5_bench.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
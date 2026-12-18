"""基于代价模型自动生成 RoutePlan（S5 自动路由）。

输入是任意 WeightPack / manifest 的段图，输出是每段的设备分配与预测延迟。
模型分两层：

1. **已知标定模型**（`bench/s5_cost_model.json` 里的 resnet18 / mobilenetv2 /
   bert-base / whisper-tiny-encoder / qwen2.5-0.5b-prefill）：单段包直接使用整图
   实测；多段包按 IR 的算子数/输入元素占比分摊整图实测，再叠加分段开销。
2. **任意新模型**：用 S5 的 40 个段样本拟合的线性模型估计单段计算时间
   （特征 = 算子数 + 段输入元素总数），再叠加与设备相关的段开销。

无论哪种来源，DP 总代价都显式包含三笔代价：
* 段计算时间；
* 同设备多切一段的段边界开销 `segment_overhead_us[dev]`（P4-1 标定）；
* 跨设备切换的拷贝 + 同步/边界开销 `transfer_us + boundary_us`（默认 700 +
  4696.5 µs，来自 S5 / P4-1；共享 DRAM 下拷贝按固定同步开销计）。

所有常量都可由调用方覆盖，便于后续接实测 profile。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from ..schedule.cost import DEVICES, CostModel
from .segment_graph import SegmentGraph, SegmentGraphError

# 由 bench/s5_cost_model.json 的 40 个段样本最小二乘拟合（op 数 + 输入元素数）：
#   us = intercept + ops_coef * ops + elems_coef * elems
# 仅用于未知模型的第一版粗估；若包自带 cost_us / 提供 profile 则优先使用。
_GENERIC_COEF = {
    "cpu": (-6763.4710, 393.3669, 0.0235182),
    "gpu": (134.6152, 25.0412, 0.0030501),
    "npu": (412.3943, 26.3249, 0.0038032),
}
_MIN_SEG_US = 10.0


@dataclass
class AutoPlanResult:
    """自动路由结果。"""

    plan: Any                      # RoutePlan（延迟导入避免环）
    predicted_us: float
    assignment: dict[str, str]
    per_segment_us: dict[str, dict[str, float]]
    breakdown: dict[str, float] = field(default_factory=dict)
    devices: list[str] = field(default_factory=list)


def _prod(shape) -> int:
    try:
        n = 1
        for d in shape:
            n *= int(d)
        return max(1, n)
    except (TypeError, ValueError):
        return 1


def _load_ir_summary(seg: Mapping[str, Any], base_dir: str | None) -> dict:
    """读取段 IR 的节点数与段输入元素数；读不到就退回 manifest 信息。"""
    ops = None
    elems = None
    ir_rel = seg.get("ir")
    if ir_rel and base_dir:
        p = ir_rel if os.path.isabs(str(ir_rel)) else os.path.join(base_dir, str(ir_rel))
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                ops = len(data.get("ops") or [])
                shapes = data.get("shapes") or {}
                ins = [x.get("name") for x in (data.get("inputs") or []) if isinstance(x, dict)]
                if ins:
                    elems = sum(_prod(shapes.get(n, [1])) for n in ins if n in shapes) or None
            except Exception:  # noqa: BLE001
                pass
    if ops is None:
        ops = int(seg.get("num_nodes") or seg.get("ops") or 1)
    if elems is None:
        total = 0
        for item in seg.get("inputs") or []:
            if isinstance(item, dict) and item.get("shape"):
                total += _prod(item["shape"])
        elems = max(1, total) if total else 1
    weights_bytes = sum(int(w.get("nbytes") or 0) for w in (seg.get("weights") or []))
    return {"ops": max(1, int(ops)), "elems": max(1, int(elems)),
            "weights_bytes": weights_bytes}


def _match_known_model(name: str, cost: CostModel) -> str | None:
    if not name:
        return None
    n = str(name).strip()
    best = None
    for m in cost.models():
        if n == m or n.startswith(m + "_") or n.startswith(m + "-"):
            if best is None or len(m) > len(best):
                best = m
    return best


def _generic_us(feat: Mapping[str, float], dev: str) -> float:
    b, a_ops, a_el = _GENERIC_COEF.get(dev, _GENERIC_COEF["cpu"])
    return max(_MIN_SEG_US, b + a_ops * float(feat["ops"]) + a_el * float(feat["elems"]))


def _load_cost_model(cost_model: CostModel | str | None) -> CostModel:
    if isinstance(cost_model, CostModel):
        return cost_model
    if isinstance(cost_model, str):
        return CostModel.load(cost_model)
    return CostModel.load()


def normalize_manifest_and_dir(pack_or_manifest, base_dir: str | None = None) -> tuple[dict, str | None]:
    if isinstance(pack_or_manifest, Mapping):
        return dict(pack_or_manifest), base_dir
    if hasattr(pack_or_manifest, "to_manifest"):
        return dict(pack_or_manifest.to_manifest()), getattr(pack_or_manifest, "base_dir", base_dir)
    if hasattr(pack_or_manifest, "data") and hasattr(pack_or_manifest, "base_dir"):
        return dict(pack_or_manifest.data), pack_or_manifest.base_dir
    if isinstance(pack_or_manifest, str):
        from .weightpack import WeightPack

        wp = WeightPack.load(pack_or_manifest)
        return dict(wp.to_manifest()), wp.base_dir
    raise TypeError(f"无法解析 WeightPack/manifest：{type(pack_or_manifest).__name__}")


def build_auto_route_plan(pack_or_manifest, *, base_dir: str | None = None,
                          devices: list[str] | tuple[str, ...] | None = None,
                          cost_model: CostModel | str | None = None,
                          profile: Mapping[str, Mapping[str, float]] | None = None,
                          transfer_us: float | None = None,
                          boundary_us: float | None = None,
                          segment_overhead_us: Mapping[str, float] | float | None = None,
                          ) -> AutoPlanResult:
    """用代价模型为段图选设备，返回 ``AutoPlanResult``。

    ``profile``: 可选 ``{segment: {device: 实测 us}}``；未覆盖的段继续用模型估计。
    """
    from .segment_graph import RoutePlan

    manifest, bdir = normalize_manifest_and_dir(pack_or_manifest, base_dir)
    segments = list(manifest.get("segments") or [])
    if not segments:
        raise SegmentGraphError("manifest 没有 segments，无法生成自动路由")
    graph = SegmentGraph.from_manifest(manifest)
    seg_by_name = {str(s["name"]): s for s in segments}

    cost = _load_cost_model(cost_model)
    devs = [str(d).lower() for d in (devices or ("npu", "cpu"))]
    devs = [d for d in devs if d in DEVICES]
    if not devs:
        raise ValueError(f"devices 为空或不支持：{devices!r}（可用 {DEVICES}）")

    known = _match_known_model(str(manifest.get("name") or ""), cost)
    feats = {name: _load_ir_summary(seg_by_name[name], bdir) for name in graph.seg_order}
    n_seg = len(graph.seg_order)

    work: dict[str, dict[str, float]] = {name: {} for name in graph.seg_order}
    source = "generic-fit"
    for name in graph.seg_order:
        for dev in devs:
            if profile and name in profile and dev in profile[name]:
                work[name][dev] = float(profile[name][dev])
                source = "profile"
    if known is not None and not (profile and all(
            name in profile for name in graph.seg_order)):
        source = f"s5:{known}"
        if n_seg == 1:
            for dev in devs:
                work[graph.seg_order[0]][dev] = cost.full_us(known, dev)
        else:
            # 多段包：用通用特征比例分摊已知模型的整图实测。
            raw = {name: {dev: _generic_us(feats[name], dev) for dev in devs}
                   for name in graph.seg_order}
            for dev in devs:
                tot = sum(raw[name][dev] for name in graph.seg_order)
                full = cost.full_us(known, dev)
                for name in graph.seg_order:
                    work[name][dev] = full * raw[name][dev] / tot if tot > 0 else float("inf")
    for name in graph.seg_order:
        for dev in devs:
            if dev not in work[name]:
                work[name][dev] = _generic_us(feats[name], dev)

    overhead_map = {d: 0.0 for d in devs}
    if segment_overhead_us is not None:
        if isinstance(segment_overhead_us, Mapping):
            for d in devs:
                overhead_map[d] = max(0.0, float(segment_overhead_us.get(d, 0.0)))
        else:
            for d in devs:
                overhead_map[d] = max(0.0, float(segment_overhead_us))
    else:
        for d in devs:
            overhead_map[d] = max(0.0, float(cost.overhead(d)))

    t_us = float(cost.transfer_us if transfer_us is None else transfer_us)
    b_us = float(getattr(cost, "boundary_us", 0.0) if boundary_us is None else boundary_us)
    switch_us = max(0.0, t_us) + max(0.0, b_us)

    # 每段代价 = 计算时间 + 额外段边界开销（首段不付；单段包不付）。
    seg_cost = {}
    for i, name in enumerate(graph.seg_order):
        seg_cost[name] = {}
        for dev in devs:
            c = float(work[name][dev])
            if n_seg > 1 and i > 0:
                c += overhead_map[dev]
            seg_cost[name][dev] = c

    # DP：状态 (段序号, 当前设备)。sequential 拓扑序（与 SegmentGraph.run 一致）。
    INF = float("inf")
    dp = [[INF] * len(devs) for _ in range(n_seg)]
    back = [[-1] * len(devs) for _ in range(n_seg)]
    for j, d in enumerate(devs):
        dp[0][j] = seg_cost[graph.seg_order[0]][d]
    for i in range(1, n_seg):
        name = graph.seg_order[i]
        for j, d in enumerate(devs):
            base = seg_cost[name][d]
            if base == INF:
                continue
            best, bi = INF, -1
            for pj, pd in enumerate(devs):
                if dp[i - 1][pj] == INF:
                    continue
                # 平局优先保持原设备，避免无谓切换
                v = dp[i - 1][pj] + base + (switch_us if pd != d else 0.0)
                if v < best:
                    best, bi = v, pj
            dp[i][j], back[i][j] = best, bi
    last = min(range(len(devs)), key=lambda j: dp[-1][j])
    if dp[-1][last] == INF:
        raise RuntimeError("代价模型没有可用设备")

    assign_rev = []
    cur = last
    for i in range(n_seg - 1, -1, -1):
        assign_rev.append(devs[cur])
        cur = back[i][cur]
    assignment_list = list(reversed(assign_rev))
    assignment = {name: dev for name, dev in zip(graph.seg_order, assignment_list)}

    # 统计预测中的项，便于解释“为什么这么切”。
    compute_us = sum(work[name][assignment[name]] for name in graph.seg_order)
    seg_over_us = sum(overhead_map[assignment[name]] for i, name in enumerate(graph.seg_order)
                      if n_seg > 1 and i > 0)
    switches = sum(1 for a, b in zip(assignment_list, assignment_list[1:]) if a != b)
    breakdown = {
        "compute_us": round(compute_us, 3),
        "segment_overhead_us": round(seg_over_us, 3),
        "switches": switches,
        "switch_cost_us": round(switches * switch_us, 3),
        "transfer_us": round(max(0.0, t_us), 3),
        "sync_boundary_us": round(max(0.0, b_us), 3),
        "predicted_us": round(compute_us + seg_over_us + switches * switch_us, 3),
    }

    default_dev = max(set(assignment_list), key=lambda d: (assignment_list.count(d), -devs.index(d)))
    overrides = {name: dev for name, dev in assignment.items() if dev != default_dev}
    meta = {
        "mode": "auto",
        "source": source,
        "known_model": known,
        "devices_considered": devs,
        "predicted_us": breakdown["predicted_us"],
        "breakdown": breakdown,
        "per_segment_us": {name: round(float(seg_cost[name][dev]), 3)
                           for name, dev in assignment.items()},
        "assignment": assignment,
        "features": feats,
    }
    plan = RoutePlan(default=default_dev, overrides=overrides, meta=meta)
    return AutoPlanResult(plan=plan, predicted_us=breakdown["predicted_us"],
                          assignment=assignment, per_segment_us=seg_cost,
                          breakdown=breakdown, devices=list(devs))


def resolve_route_plan(obj, graph=None, pack=None, *, base_dir: str | None = None,
                       log=None):
    """把 ``None`` / str / dict / RoutePlan 统一解析为 RoutePlan。

    支持 ``plan="auto"``、``plan="auto:npu,cpu,gpu"`` 或
    ``{"mode": "auto", "devices": [...], "profile": {...}}``。
    """
    from .segment_graph import RoutePlan

    if obj is None or isinstance(obj, RoutePlan):
        return RoutePlan.from_obj(obj)
    opts = None
    if isinstance(obj, str):
        s = obj.strip()
        if s.lower() == "auto":
            opts = {"mode": "auto"}
        elif s.lower().startswith("auto:"):
            opts = {"mode": "auto",
                    "devices": [x.strip() for x in s.split(":", 1)[1].split(",") if x.strip()]}
    elif isinstance(obj, Mapping) and str(obj.get("mode", "")).lower() == "auto":
        opts = dict(obj)
    if opts is None:
        return RoutePlan.from_obj(obj)

    src = pack if pack is not None else graph
    if src is None:
        raise ValueError("自动路由需要 pack 或 manifest")
    devices = opts.get("devices")
    if isinstance(devices, str):
        devices = [x.strip() for x in devices.split(",") if x.strip()]
    res = build_auto_route_plan(
        src,
        base_dir=base_dir or getattr(pack, "base_dir", None),
        devices=devices,
        cost_model=opts.get("cost_model"),
        profile=opts.get("profile"),
        transfer_us=opts.get("transfer_us"),
        boundary_us=opts.get("boundary_us"),
        segment_overhead_us=opts.get("segment_overhead_us"),
    )
    if log:
        log(f"[auto-plan] source={res.plan.meta['source']} predicted={res.predicted_us:.1f}us "
            f"assignment={res.assignment}")
    return res.plan
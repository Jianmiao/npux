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

import hashlib
import json
import os
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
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


PROFILE_FILENAME = "profile.json"


def model_fingerprint(pack_or_manifest, base_dir: str | None = None) -> str:
    """模型指纹：由段结构/权重布局/IR 算子签名生成，不读取大权重池内容。

    profile 缓存用它校验「同一份 profile 是否仍属于当前模型」；权重布局、
    段切分、IO shape 或 IR 结构变化都会让旧 profile 失效。
    """
    manifest, bdir = normalize_manifest_and_dir(pack_or_manifest, base_dir)
    h = hashlib.sha256()

    def upd(tag: str, val) -> None:
        h.update(tag.encode())
        h.update(b"|")
        h.update(json.dumps(val, sort_keys=True, ensure_ascii=False,
                            separators=(",", ":"), default=str).encode("utf-8"))
        h.update(b"\n")

    upd("name", manifest.get("name"))
    upd("weight_dtype", manifest.get("weight_dtype"))
    upd("pool_bytes", int(manifest.get("pool_bytes") or 0))
    upd("manifest_fp", manifest.get("fingerprint"))
    upd("native_source", manifest.get("native_source"))
    src = manifest.get("source")
    if isinstance(src, Mapping):
        upd("source", {k: v for k, v in src.items() if k not in ("index", "path")})
    else:
        upd("source", src)
    for seg in manifest.get("segments") or []:
        nm = str(seg.get("name") or "")
        upd("seg", nm)
        upd("seg_blob", [seg.get("blob"), seg.get("blob_bytes")])
        upd("seg_io", {
            "inputs": [{k: it.get(k) for k in ("name", "port", "shape", "dtype", "device_dtype")}
                       for it in (seg.get("inputs") or []) if isinstance(it, Mapping)],
            "outputs": [{k: it.get(k) for k in ("name", "legacy_name", "shape", "dtype")}
                        for it in (seg.get("outputs") or []) if isinstance(it, Mapping)],
        })
        upd("seg_weights", [
            {k: w.get(k) for k in ("name", "input", "shape", "offset", "nbytes",
                                   "dtype", "source_dtype", "ckpt", "native_name")}
            for w in (seg.get("weights") or []) if isinstance(w, Mapping)
        ])
        ir_rel = seg.get("ir")
        if ir_rel and bdir:
            p = str(ir_rel) if os.path.isabs(str(ir_rel)) else os.path.join(bdir, str(ir_rel))
            if os.path.isfile(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        g = json.load(f)
                    ops = g.get("ops") or []
                    upd("ir_ops", [
                        [o.get("type"), o.get("name"), o.get("inputs"), o.get("outputs")]
                        for o in ops if isinstance(o, Mapping)
                    ])
                    upd("ir_io", {
                        "inputs": g.get("inputs"),
                        "outputs": g.get("outputs"),
                        "shapes": g.get("shapes"),
                        "dtypes": g.get("dtypes"),
                    })
                except Exception:  # noqa: BLE001
                    upd("ir_file", [os.path.basename(p), os.path.getsize(p)])
            else:
                upd("ir_missing", str(ir_rel))
    return h.hexdigest()[:24]


def load_profile(path: str) -> dict:
    """读取 profile.json（或直接是 {segment: {device: us}} 的 JSON）。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"profile 不是 JSON 对象：{path}")
    if isinstance(data.get("segments"), dict):
        return data
    # 兼容直接 {seg: {dev: us}} 写法
    return {"version": 1, "segments": data}


def save_profile(path: str, profile: Mapping[str, Any]) -> str:
    """落盘 profile；若传入直接映射则包一层 version/segments。"""
    if isinstance(profile.get("segments"), dict):
        data = dict(profile)
    else:
        data = {"version": 1, "segments": dict(profile)}
    data.setdefault("version", 1)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def record_to_profile(record: list[dict]) -> dict[str, dict[str, float]]:
    """把一次 SegmentGraph.run 的 record 转成 {segment: {device: median_us}}。"""
    acc: dict[str, dict[str, list[float]]] = {}
    for e in record or []:
        seg = str(e.get("segment"))
        dev = str(e.get("device"))
        wall = e.get("wall_s")
        if not seg or not dev or wall is None:
            continue
        acc.setdefault(seg, {}).setdefault(dev, []).append(float(wall) * 1e6)
    return {seg: {dev: round(float(statistics.median(vals)), 3)
                  for dev, vals in devs.items()}
            for seg, devs in acc.items() if devs}


def _coerce_profile(profile, manifest: Mapping[str, Any], base_dir: str | None):
    """返回 (segments_mapping, info)。支持路径、内联映射、pack 目录自动 profile.json。"""
    raw = None
    source = None
    path_used = None
    if isinstance(profile, str):
        path_used = profile
        raw = load_profile(profile)
        source = "file"
    elif isinstance(profile, Mapping):
        if isinstance(profile.get("segments"), dict):
            raw = dict(profile)
            source = "inline"
        else:
            return dict(profile), {"source": "inline", "ignored": None, "path": None}
    elif base_dir:
        cand = os.path.join(base_dir, PROFILE_FILENAME)
        if os.path.isfile(cand):
            try:
                raw = load_profile(cand)
                source = "auto-file"
                path_used = cand
            except Exception:  # noqa: BLE001
                raw = None
    if raw is None:
        return None, {"source": None, "ignored": None, "path": path_used}

    expected_fp = model_fingerprint(manifest, base_dir)
    pf_model = raw.get("model_fingerprint")
    pf_legacy = raw.get("fingerprint")
    mf_legacy = manifest.get("fingerprint")
    if pf_model and str(pf_model) != expected_fp:
        return None, {"source": None,
                      "ignored": f"fingerprint mismatch ({pf_model} != {expected_fp})",
                      "path": path_used}
    if not pf_model:
        if pf_legacy and mf_legacy:
            if str(pf_legacy) != str(mf_legacy):
                return None, {"source": None,
                              "ignored": f"fingerprint mismatch ({pf_legacy} != {mf_legacy})",
                              "path": path_used}
        elif pf_legacy:
            if str(pf_legacy) != expected_fp:
                return None, {"source": None,
                              "ignored": f"fingerprint mismatch ({pf_legacy} != {expected_fp})",
                              "path": path_used}
        elif mf_legacy or source != "inline":
            # 缓存/文件 profile 必须带指纹；手工内联 profile 允许不带
            return None, {"source": None,
                          "ignored": "profile 缺少模型指纹（fingerprint）",
                          "path": path_used}
    segs = raw.get("segments")
    if not isinstance(segs, Mapping):
        return None, {"source": None, "ignored": "profile 缺少 segments", "path": path_used}
    clean = {}
    for seg, devs in segs.items():
        if isinstance(devs, Mapping):
            clean[str(seg)] = {str(k).lower(): float(v) for k, v in devs.items()
                               if isinstance(v, (int, float))}
    return clean, {
        "source": source, "ignored": None, "path": path_used,
        "model_fingerprint": expected_fp,
        "profile_fingerprint": pf_model or pf_legacy,
        "errors": raw.get("errors") if isinstance(raw.get("errors"), Mapping) else {},
        "segment_times_include_overhead": bool(raw.get("segment_times_include_overhead")),
    }


def profile_pack(pack_or_manifest, feeds: Mapping[str, np.ndarray], *,
                 devices: list[str] | tuple[str, ...] = ("npu", "cpu"),
                 repeat: int = 3, warmup: int = 1,
                 runtime_kwargs: dict | None = None, log=None,
                 base_dir: str | None = None) -> dict:
    """对每个设备分别整图运行，按段取中位耗时，生成可落盘的 profile。

    任一设备执行失败（例如 NPU 缺少某算子）只跳过该设备并在返回值的
    ``errors`` 里记录，不影响其他设备。
    """
    from .segment_graph import RoutePlan, open_pack_executors

    manifest, bdir = normalize_manifest_and_dir(pack_or_manifest, base_dir)
    if not hasattr(pack_or_manifest, "to_manifest") and not isinstance(pack_or_manifest, str):
        raise TypeError("profile_pack 需要 WeightPack 或 pack 路径")
    pack_src = pack_or_manifest
    log_fn = log or (lambda _s: None)
    devs = [str(d).lower() for d in devices]
    reps = max(1, int(repeat))
    warm = max(0, int(warmup))
    seg_times: dict[str, dict[str, list[float]]] = {}
    errors: dict[str, str] = {}

    for dev in devs:
        try:
            pack_obj, graph, plan_obj, ex_map, fb_obj, close_fn, _used = open_pack_executors(
                pack_src, plan=RoutePlan(default=dev), fallback=None,
                runtime_kwargs=runtime_kwargs, log=log_fn,
            )
        except Exception as exc:  # noqa: BLE001
            errors[dev] = f"{type(exc).__name__}: {exc}"
            log_fn(f"[profile] 跳过 {dev}：打开失败（{exc}）")
            continue
        try:
            for _ in range(warm):
                try:
                    graph.run(ex_map, feeds, plan=plan_obj, fallback=None)
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(f"warmup 失败：{exc}") from exc
            for _ in range(reps):
                rec: list[dict] = []
                graph.run(ex_map, feeds, plan=plan_obj, record=rec, fallback=None)
                one = record_to_profile(rec)
                for seg, dm in one.items():
                    for d, us in dm.items():
                        seg_times.setdefault(seg, {}).setdefault(d, []).append(us)
        except Exception as exc:  # noqa: BLE001
            errors[dev] = f"{type(exc).__name__}: {exc}"
            log_fn(f"[profile] 跳过 {dev}：执行失败（{exc}）")
        finally:
            close_fn()

    segments = {seg: {d: round(float(statistics.median(vals)), 3)
                      for d, vals in dm.items()}
                for seg, dm in seg_times.items()}
    mfp = model_fingerprint(manifest, bdir)
    out = {
        "version": 1,
        "pack": manifest.get("name"),
        "fingerprint": str(manifest.get("fingerprint") or mfp),
        "model_fingerprint": mfp,
        "segment_times_include_overhead": True,
        "repeat": reps,
        "warmup": warm,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "devices": sorted({d for dm in segments.values() for d in dm}),
        "segments": segments,
        "errors": errors,
    }
    return out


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
    prof_segs, prof_info = _coerce_profile(profile, manifest, bdir)
    prof_used = 0
    work: dict[str, dict[str, float]] = {name: {} for name in graph.seg_order}
    if prof_segs:
        for name in graph.seg_order:
            for dev in devs:
                v = (prof_segs.get(name) or {}).get(dev)
                if isinstance(v, (int, float)) and float(v) > 0:
                    work[name][dev] = float(v)
                    prof_used += 1
    if known is not None:
        if n_seg == 1:
            for dev in devs:
                if dev not in work[graph.seg_order[0]]:
                    work[graph.seg_order[0]][dev] = cost.full_us(known, dev)
        else:
            # 多段包：未由 profile 覆盖的格子用通用特征比例分摊已知模型整图实测。
            raw = {name: {dev: _generic_us(feats[name], dev) for dev in devs}
                   for name in graph.seg_order}
            for dev in devs:
                tot = sum(raw[name][dev] for name in graph.seg_order)
                full = cost.full_us(known, dev)
                for name in graph.seg_order:
                    if dev not in work[name]:
                        work[name][dev] = full * raw[name][dev] / tot if tot > 0 else float("inf")
    for name in graph.seg_order:
        for dev in devs:
            if dev not in work[name]:
                work[name][dev] = _generic_us(feats[name], dev)

    total_cells = n_seg * len(devs)
    if prof_used:
        source = "profile" if prof_used >= total_cells else f"profile({prof_used}/{total_cells})"
    elif known is not None:
        source = f"s5:{known}"
    else:
        source = "generic-fit"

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
    # profile_pack 实测的 record wall_s 已包含段执行自身开销，避免二次叠加；
    # 手工内联 profile 或非实测格子仍按 S5 段开销叠加。
    prof_has_overhead = bool(prof_info.get("segment_times_include_overhead") and prof_segs)
    seg_cost = {}
    seg_overheads: dict[tuple[str, str], float] = {}
    for i, name in enumerate(graph.seg_order):
        seg_cost[name] = {}
        for dev in devs:
            c = float(work[name][dev])
            add_over = 0.0
            if n_seg > 1 and i > 0:
                measured_cell = bool(
                    prof_segs and dev in (prof_segs.get(name) or {})
                )
                if not (prof_has_overhead and measured_cell):
                    add_over = overhead_map[dev]
            seg_cost[name][dev] = c + add_over
            seg_overheads[(name, dev)] = add_over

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
    seg_over_us = sum(seg_overheads.get((name, assignment[name]), 0.0)
                      for name in graph.seg_order)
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
        "profile": {"source": prof_info.get("source") if prof_segs else None,
                    "path": prof_info.get("path"),
                    "cells_used": prof_used,
                    "ignored": prof_info.get("ignored"),
                    "model_fingerprint": prof_info.get("model_fingerprint"),
                    "profile_fingerprint": prof_info.get("profile_fingerprint"),
                    "errors": prof_info.get("errors") or {}},
    }
    plan = RoutePlan(default=default_dev, overrides=overrides, meta=meta)
    return AutoPlanResult(plan=plan, predicted_us=breakdown["predicted_us"],
                          assignment=assignment, per_segment_us=seg_cost,
                          breakdown=breakdown, devices=list(devs))


def is_auto_plan(obj) -> bool:
    """判断 plan 参数是否要求自动路由（auto / auto:dev1,dev2 / dict mode=auto）。"""
    if isinstance(obj, str):
        s = obj.strip().lower()
        return s == "auto" or s.startswith("auto:")
    if isinstance(obj, Mapping):
        return str(obj.get("mode", "")).lower() == "auto"
    return False


def auto_plan_devices(plan=None) -> list[str] | None:
    """从 auto plan 参数中提取候选设备；未显式指定时返回 None。"""
    if isinstance(plan, str) and plan.strip().lower().startswith("auto:"):
        tail = plan.split(":", 1)[1]
        devs = [x.strip().lower() for x in tail.split(",") if x.strip()]
        return devs or None
    if isinstance(plan, Mapping):
        d = plan.get("devices")
        if isinstance(d, str):
            devs = [x.strip().lower() for x in d.split(",") if x.strip()]
            return devs or None
        if isinstance(d, (list, tuple)):
            devs = [str(x).strip().lower() for x in d if str(x).strip()]
            return devs or None
    return None


def ensure_auto_profile(pack_or_manifest, feeds: Mapping[str, np.ndarray], *,
                        plan=None, devices: list[str] | tuple[str, ...] | None = None,
                        repeat: int = 2, warmup: int = 1,
                        runtime_kwargs: dict | None = None,
                        base_dir: str | None = None, force: bool = False,
                        log=None) -> dict | None:
    """自动路由缺少有效 profile 时，用当前 feeds 采集一次并写入 ``<pack>/profile.json``。

    返回新采集的 profile；已有完整 profile（或已知模型且不强制）时返回 None。
    采集中单个设备失败只记录在 profile.errors 里，不阻断其他设备。
    """
    from .weightpack import WeightPack

    manifest, bdir = normalize_manifest_and_dir(pack_or_manifest, base_dir)
    if not isinstance(pack_or_manifest, (WeightPack, str)):
        raise TypeError("ensure_auto_profile 需要 WeightPack 或 pack 路径")
    log_fn = log or (lambda _s: None)
    devs = [str(d).strip().lower() for d in (devices or auto_plan_devices(plan) or ("npu", "cpu")) if str(d).strip()]
    if not devs:
        devs = ["npu", "cpu"]
    segs = list(manifest.get("segments") or [])
    total_cells = len(segs) * len(devs)
    meta = {}
    if total_cells > 0:
        try:
            cur = build_auto_route_plan(pack_or_manifest, base_dir=bdir, devices=devs)
            meta = cur.plan.meta
        except Exception:  # noqa: BLE001
            meta = {}
    used = int(((meta.get("profile") or {}).get("cells_used")) or 0)
    prof_meta = meta.get("profile") or {}
    ignored = prof_meta.get("ignored")
    if (not force and meta.get("known_model") and len(segs) == 1
            and used == 0):
        # 已有 S5 整图实测标定的单段已知模型直接用标定值，不额外采集
        log_fn(f"[auto-profile] 已知模型 {meta['known_model']} 单段标定可用，跳过采集")
        return None
    if not force and total_cells > 0 and used > 0 and not ignored:
        log_fn(f"[auto-profile] 已有有效 profile（{used}/{total_cells}），跳过采集")
        return None
    if ignored and not force:
        log_fn(f"[auto-profile] 旧 profile 失效（{ignored}），重新采集")
    log_fn(f"[auto-profile] 采集设备 {devs}，repeat={repeat}, warmup={warmup}")
    prof = profile_pack(
        pack_or_manifest, feeds, devices=devs, repeat=repeat, warmup=warmup,
        runtime_kwargs=runtime_kwargs, log=log_fn, base_dir=bdir,
    )
    if bdir:
        path = os.path.join(bdir, PROFILE_FILENAME)
        try:
            save_profile(path, prof)
            log_fn(f"[auto-profile] 已写入 {path}（devices={prof.get('devices')} "
                   f"errors={prof.get('errors')}）")
        except Exception as exc:  # noqa: BLE001
            log_fn(f"[auto-profile] 写入 {path} 失败：{exc}")
    return prof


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
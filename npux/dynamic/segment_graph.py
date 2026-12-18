"""通用分段执行器：把 manifest/WeightPack 里的 segments 当 DAG 调度到不同后端。

与 SDXL 专用 ``DynamicUNetRuntime`` 的区别：
* 不假设段名（in4_tr/out1/mid 等）或固定 UNet 拓扑；
* 段间连线由输出/输入张量名自动推导（也支持显式 graph inputs/outputs）；
* 通过 ``SegmentExecutor`` 接口把 NPU / GPU / CPU / 测试 fake 后端解耦；
* ``RoutePlan`` 记录每段设备分配，后续接入代价模型即可自动生成切分方案。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Iterable, Mapping

import numpy as np


class SegmentGraphError(ValueError):
    """分段图结构错误（断线、重复输出、环、策略引用未知段等）。"""


class SegmentExecutor:
    """段执行后端接口：输入段描述 + 激活 feeds，返回 {输出名: ndarray}。"""

    name = "base"

    def run_segment(self, segment: dict, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        raise NotImplementedError


class NPUExecutor(SegmentExecutor):
    """用 DynamicModelRuntime 在 NPU 上执行单个 segment（权重零拷贝绑池）。"""

    name = "npu"

    def __init__(self, runtime):
        self.runtime = runtime

    def run_segment(self, segment: dict, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        seg_name = segment["name"] if isinstance(segment, dict) else str(segment)
        return self.runtime.call(seg_name, **feeds)


class CallableExecutor(SegmentExecutor):
    """函数式后端适配器：fn(segment_name, feeds) -> {out: ndarray}。

    用于测试、CPU 参考实现，或把 GPU 侧自定义执行逻辑接进同一张 SegmentGraph。
    """

    def __init__(self, fn: Callable[[str, dict[str, np.ndarray]], dict[str, np.ndarray]],
                 name: str = "callable"):
        self.fn = fn
        self.name = name

    def run_segment(self, segment: dict, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return self.fn(segment["name"], dict(feeds))


@dataclass
class RoutePlan:
    """段级设备路由：默认设备 + 逐段覆盖；meta 保存自动路由的预测依据。"""

    default: str = "npu"
    overrides: dict[str, str] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_obj(cls, obj) -> "RoutePlan":
        if obj is None:
            return cls()
        if isinstance(obj, RoutePlan):
            return obj
        if isinstance(obj, str):
            return cls(default=obj)
        if isinstance(obj, dict):
            # 两种写法：{"default": "npu", "segments": {"a": "gpu"}} 或 {"segments": {...}}；
            # 也允许直接 {段名: 设备}（但含 default/segments 键时按完整格式解析）。
            if "default" in obj or "segments" in obj or "overrides" in obj:
                ov = obj.get("overrides", obj.get("segments", {})) or {}
                return cls(default=str(obj.get("default", "npu")), overrides={str(k): str(v) for k, v in ov.items()})
            return cls(default="npu", overrides={str(k): str(v) for k, v in obj.items()})
        raise TypeError(f"无法解析 RoutePlan：{type(obj).__name__}")

    def device_for(self, segment_name: str) -> str:
        return self.overrides.get(segment_name, self.default)

    def validate(self, segment_names: Iterable[str]) -> None:
        known = set(segment_names)
        unknown = [k for k in self.overrides if k not in known]
        if unknown:
            raise SegmentGraphError(f"RoutePlan 引用了不存在的 segment：{unknown}")

    def to_dict(self) -> dict:
        out = {"default": self.default, "segments": dict(self.overrides)}
        if self.meta:
            out["auto"] = dict(self.meta)
        return out


def _io_name(item) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict) and item.get("name"):
        return str(item["name"])
    raise SegmentGraphError(f"无法解析张量描述：{item!r}")


class SegmentGraph:
    """由 manifest segments 构建的张量级 DAG。"""

    def __init__(self, segments: list[dict], *, inputs: list[str] | None = None,
                 outputs: list[str] | None = None):
        if not segments:
            raise SegmentGraphError("SegmentGraph 需要至少一个 segment")
        self.segments = list(segments)
        self.seg_by_name: dict[str, dict] = {}
        self.seg_order: list[str] = []
        producer: dict[str, str] = {}
        segment_inputs: dict[str, list[str]] = {}
        segment_outputs: dict[str, list[str]] = {}
        for seg in self.segments:
            nm = seg.get("name")
            if not nm:
                raise SegmentGraphError("segment 缺少 name")
            if nm in self.seg_by_name:
                raise SegmentGraphError(f"segment 名重复：{nm!r}")
            self.seg_by_name[nm] = seg
            self.seg_order.append(nm)
            ins = [_io_name(i) for i in seg.get("inputs", [])]
            outs = [_io_name(o) for o in seg.get("outputs", [])]
            if len(set(ins)) != len(ins):
                raise SegmentGraphError(f"segment {nm!r} 输入名重复：{ins}")
            if len(set(outs)) != len(outs):
                raise SegmentGraphError(f"segment {nm!r} 输出名重复：{outs}")
            for o in outs:
                if o in producer:
                    raise SegmentGraphError(
                        f"输出张量 {o!r} 被多个 segment 生产（{producer[o]!r} 与 {nm!r}）；"
                        "通用 DAG 需要唯一张量名，SDXL 专用分段请走 DynamicUNetRuntime"
                    )
                producer[o] = nm
            segment_inputs[nm] = ins
            segment_outputs[nm] = outs

        if inputs is None:
            derived_in = []
            seen_in = set()
            for seg_name in self.seg_order:
                for t in segment_inputs[seg_name]:
                    if t not in producer and t not in seen_in:
                        seen_in.add(t)
                        derived_in.append(t)
            inputs = derived_in
        if outputs is None:
            consumed = {t for ins in segment_inputs.values() for t in ins}
            derived_out = []
            seen_out = set()
            for seg_name in self.seg_order:
                for t in segment_outputs[seg_name]:
                    if t not in consumed and t not in seen_out:
                        seen_out.add(t)
                        derived_out.append(t)
            outputs = derived_out

        self.inputs = list(inputs)
        self.outputs = list(outputs)
        for t in self.inputs:
            if t in producer:
                raise SegmentGraphError(f"图输入 {t!r} 同时由 segment {producer[t]!r} 生产")
        for t in self.outputs:
            if t not in producer:
                raise SegmentGraphError(f"图输出 {t!r} 没有任何 segment 生产")

        # 校验每个 segment 输入：要么是图输入，要么被其他 segment 生产
        for seg_name, ins in segment_inputs.items():
            for t in ins:
                if t not in producer and t not in self.inputs:
                    raise SegmentGraphError(
                        f"segment {seg_name!r} 的输入 {t!r} 既不是图输入也没有生产者"
                    )

        # Kahn 拓扑排序；同层按 manifest 顺序稳定输出
        deps: dict[str, set[str]] = {}
        users: dict[str, list[str]] = {nm: [] for nm in self.seg_order}
        for seg_name in self.seg_order:
            d = set()
            for t in segment_inputs[seg_name]:
                p = producer.get(t)
                if p is not None and p != seg_name:
                    d.add(p)
            deps[seg_name] = d
            for p in d:
                users[p].append(seg_name)
        indeg = {nm: len(d) for nm, d in deps.items()}
        order_index = {nm: i for i, nm in enumerate(self.seg_order)}
        ready = deque(sorted([nm for nm, v in indeg.items() if v == 0], key=lambda n: order_index[n]))
        topo: list[str] = []
        while ready:
            nm = ready.popleft()
            topo.append(nm)
            for u in sorted(users[nm], key=lambda n: order_index[n]):
                indeg[u] -= 1
                if indeg[u] == 0:
                    ready.append(u)
            # 保持稳定：按 manifest 原始顺序重排当前可执行队列
            ready = deque(sorted(ready, key=lambda n: order_index[n]))
        if len(topo) != len(self.seg_order):
            cyclic = [nm for nm, v in indeg.items() if v > 0]
            raise SegmentGraphError(f"SegmentGraph 存在环，涉及 segment：{cyclic}")
        self.topo_order = topo

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any], *,
                      inputs: list[str] | None = None,
                      outputs: list[str] | None = None) -> "SegmentGraph":
        m_in = manifest.get("inputs")
        m_out = manifest.get("outputs")
        if inputs is None and m_in:
            inputs = [_io_name(x) for x in m_in]
        if outputs is None and m_out:
            outputs = [_io_name(x) for x in m_out]
        return cls(list(manifest.get("segments") or []), inputs=inputs, outputs=outputs)

    @classmethod
    def from_pack(cls, pack_or_path) -> "SegmentGraph":
        from .weightpack import WeightPack

        pack = pack_or_path if isinstance(pack_or_path, WeightPack) else WeightPack.load(pack_or_path)
        return cls.from_manifest(pack.to_manifest())

    def resolve_executors(self, executors) -> tuple[dict[str, SegmentExecutor], SegmentExecutor | None]:
        """接受单个 executor、dict[设备名, executor] 或 dict[段名, executor]。"""
        if isinstance(executors, SegmentExecutor) or hasattr(executors, "run_segment"):
            return {}, executors
        if isinstance(executors, Mapping):
            if not executors:
                raise SegmentGraphError("executors 为空")
            # 若键都是 segment 名，按段直派；否则按设备名路由
            if all(k in self.seg_by_name for k in executors):
                return {k: v for k, v in executors.items()}, None
            return {str(k): v for k, v in executors.items()}, None
        raise TypeError(f"不支持的 executors 类型：{type(executors).__name__}")

    def run(self, executors, feeds: Mapping[str, np.ndarray],
            plan: RoutePlan | str | dict | None = None,
            *, record: list[dict] | None = None,
            fallback: SegmentExecutor | Mapping[str, SegmentExecutor] | None = None,
            ) -> dict[str, np.ndarray]:
        """按拓扑顺序执行全图。

        ``executors``:
          - 单个 executor（所有段共用；plan 被忽略）；
          - ``{设备名: executor}``：按 plan 的 ``device_for(seg)`` 选后端；
          - ``{段名: executor}``：逐段直派（未出现的段缺省走 plan）。
        ``fallback``:
          - 单个 executor 或 ``{段名/设备名: executor}``；某段主执行器抛异常时
            自动改走 fallback，并在 record 里标记 ``fallback_from`` / ``fallback_error``。
        """
        plan = RoutePlan.from_obj(plan)
        plan.validate(self.seg_by_name.keys())
        by_seg, universal = self.resolve_executors(executors)
        fb_any = None
        fb_by_seg: dict[str, SegmentExecutor] = {}
        fb_by_dev: dict[str, SegmentExecutor] = {}
        if fallback is not None:
            if isinstance(fallback, SegmentExecutor) or hasattr(fallback, "run_segment"):
                fb_any = fallback
            elif isinstance(fallback, Mapping):
                for k, v in fallback.items():
                    if k in self.seg_by_name:
                        fb_by_seg[str(k)] = v
                    else:
                        fb_by_dev[str(k)] = v
            else:
                raise TypeError(f"不支持的 fallback 类型：{type(fallback).__name__}")
        vals: dict[str, np.ndarray] = {}
        missing = [t for t in self.inputs if t not in feeds]
        if missing:
            raise SegmentGraphError(f"缺少图输入：{missing}（需要 {self.inputs}）")
        for t in self.inputs:
            vals[t] = feeds[t]

        for seg_name in self.topo_order:
            seg = self.seg_by_name[seg_name]
            seg_in = [_io_name(i) for i in seg.get("inputs", [])]
            seg_feeds = {}
            for t in seg_in:
                if t not in vals:
                    raise SegmentGraphError(f"segment {seg_name!r} 缺少输入 {t!r}")
                seg_feeds[t] = vals[t]
            if universal is not None:
                ex = universal
                dev = getattr(ex, "name", "custom")
            else:
                dev = plan.device_for(seg_name)
                ex = by_seg.get(seg_name) or by_seg.get(dev)
                if ex is None:
                    raise SegmentGraphError(
                        f"segment {seg_name!r} 被分配到设备 {dev!r}，但没有对应 executor；"
                        f"可用设备/段：{list(by_seg)}"
                    )
            t0 = time.perf_counter()
            fb_info: dict | None = None
            try:
                out = ex.run_segment(seg, seg_feeds)
                actual_dev = dev
            except Exception as primary_err:  # noqa: BLE001
                fb = fb_by_seg.get(seg_name) or fb_by_dev.get(dev) or fb_any
                if fb is None or fb is ex:
                    raise
                fb_dev = getattr(fb, "name", "fallback")
                try:
                    out = fb.run_segment(seg, seg_feeds)
                except Exception as fb_err:  # noqa: BLE001
                    raise SegmentGraphError(
                        f"segment {seg_name!r} 在 {dev!r} 执行失败"
                        f"（{type(primary_err).__name__}: {primary_err}），"
                        f"回退到 {fb_dev!r} 也失败（{type(fb_err).__name__}: {fb_err}）"
                    ) from fb_err
                actual_dev = fb_dev
                fb_info = {
                    "fallback_from": dev,
                    "fallback_error": f"{type(primary_err).__name__}: {primary_err}",
                }
            if not isinstance(out, Mapping):
                raise SegmentGraphError(f"segment {seg_name!r} 的 executor 未返回 dict")
            seg_out = [_io_name(o) for o in seg.get("outputs", [])]
            for t in seg_out:
                if t not in out:
                    raise SegmentGraphError(f"segment {seg_name!r} 未返回输出 {t!r}（实际 {list(out)}）")
                vals[t] = np.asarray(out[t])
            if record is not None:
                entry = {
                    "segment": seg_name,
                    "device": actual_dev,
                    "wall_s": round(time.perf_counter() - t0, 6),
                    "outputs": list(seg_out),
                }
                if fb_info:
                    entry.update(fb_info)
                record.append(entry)
        missing_out = [t for t in self.outputs if t not in vals]
        if missing_out:
            raise SegmentGraphError(f"缺少图输出：{missing_out}")
        return {t: vals[t] for t in self.outputs}


def open_pack_executors(pack, plan=None, *, fallback="cpu", executors=None,
                        runtime_kwargs: dict | None = None, log=print):
    """按 WeightPack + RoutePlan 构造执行器集合，返回可复用的一次会话资源。

    返回 ``(pack, graph, plan_obj, ex_map, fallback_obj, close_fn, devices)``；
    ``close_fn()`` 负责关闭本次打开的 NPU runtime / ONNX executor。
    """
    from .weightpack import WeightPack

    pack_obj = pack if isinstance(pack, WeightPack) else WeightPack.load(pack)
    graph = SegmentGraph.from_manifest(pack_obj.to_manifest())
    log_fn = log or (lambda _s: None)
    if plan is None:
        plan_obj = RoutePlan.from_obj(None)
    else:
        from .auto_plan import resolve_route_plan

        plan_obj = resolve_route_plan(plan, graph, pack_obj, log=log_fn)
    plan_obj.validate(graph.seg_by_name.keys())

    from .ir_executor import IRSegmentExecutor

    rt = None
    ir_execs: dict[str, IRSegmentExecutor] = {}

    def _get_ir(dev: str) -> IRSegmentExecutor:
        if dev not in ir_execs:
            ir_execs[dev] = IRSegmentExecutor(pack_obj, device=dev, log=log_fn)
        return ir_execs[dev]

    def _resolve_fallback():
        if not fallback:
            return None
        if isinstance(fallback, str):
            fdev = fallback.lower()
            if fdev not in ("cpu", "gpu"):
                raise ValueError(f"fallback 只支持 cpu/gpu 或 executor/mapping，收到 {fallback!r}")
            try:
                return _get_ir(fdev)
            except Exception as exc:  # noqa: BLE001
                log_fn(f"[run_pack] 警告：{fdev} 回退执行器不可用（{exc}），继续按 plan 执行")
                return None
        return fallback

    def _close():
        if rt is not None:
            try:
                rt.close()
            except Exception:  # noqa: BLE001
                pass
        for ex in ir_execs.values():
            try:
                ex.close()
            except Exception:  # noqa: BLE001
                pass

    try:
        if executors is not None:
            ex_map = executors
            fb_obj = _resolve_fallback()
            devices = list(ex_map) if isinstance(ex_map, Mapping) else ["custom"]
        else:
            needed = {plan_obj.device_for(nm) for nm in graph.seg_by_name}
            ex_map = {}
            if "npu" in needed:
                try:
                    rt = pack_obj.open_runtime(**(runtime_kwargs or {}))
                except Exception as exc:  # noqa: BLE001
                    # 自动路由在 NPU 不可用时自动退到其余候选设备，而不是整单失败。
                    if plan_obj.meta.get("mode") == "auto":
                        from .auto_plan import resolve_route_plan

                        rest = [d for d in plan_obj.meta.get("devices_considered", [])
                                if d != "npu"]
                        if rest:
                            log_fn(f"[auto-plan] NPU 打开失败（{exc}），改用候选设备 {rest}")
                            plan_obj = resolve_route_plan(
                                {"mode": "auto", "devices": rest}, graph, pack_obj, log=log_fn
                            )
                            needed = {plan_obj.device_for(nm) for nm in graph.seg_by_name}
                        else:
                            raise
                    else:
                        raise
                else:
                    ex_map["npu"] = NPUExecutor(rt)
            for dev in sorted(needed - {"npu"}):
                if dev not in ("cpu", "gpu"):
                    _close()
                    raise SegmentGraphError(
                        f"RoutePlan 使用了未知设备 {dev!r}；可用：npu / cpu / gpu"
                    )
                ex_map[dev] = _get_ir(dev)
            fb_obj = _resolve_fallback()
            devices = sorted(needed)
    except Exception:
        _close()
        raise
    return pack_obj, graph, plan_obj, ex_map, fb_obj, _close, devices


def run_pack(pack_path: str, feeds: Mapping[str, np.ndarray], *,
             plan: RoutePlan | str | dict | None = None,
             record: list[dict] | None = None,
             runtime_kwargs: dict | None = None,
             fallback: str | SegmentExecutor | Mapping | None = "cpu",
             executors=None,
             auto_profile: bool | None = None,
             profile_repeat: int = 2,
             profile_warmup: int = 1,
             log=print) -> tuple[dict[str, np.ndarray], dict]:
    """独立 CLI/脚本入口：加载 WeightPack → 按 RoutePlan 调度设备 → 执行全图。

    - plan 默认 ``npu``；路由到 ``cpu``/``gpu`` 的段用 ``IRSegmentExecutor``
      （从 pack 内保留的自研 IR 图执行，权重从权重池还原）；
    - ``fallback`` 默认 ``"cpu"``：NPU 段失败时自动回退到 CPU 自研 IR 执行；
      传 ``None``/``False`` 可关闭；
    - 只有 plan 确实用到 ``npu`` 时才打开 NPU runtime，纯 CPU/GPU 计划不需要 NPU；
    - ``auto_profile=None``（默认）且 plan 为 auto 时，未知新模型若缺有效
      ``profile.json`` 会自动采集段耗时并缓存（指纹校验），无需用户手写配置；
      传 ``auto_profile=False`` 可关闭，传 ``True`` 强制尝试采集。
    """
    from .weightpack import WeightPack

    pack_obj = pack_path if isinstance(pack_path, WeightPack) else WeightPack.load(pack_path)
    info = pack_obj.validate()
    auto_prof = None
    from .auto_plan import ensure_auto_profile, is_auto_plan

    auto_enabled = is_auto_plan(plan) if auto_profile is None else bool(auto_profile)
    if auto_enabled and is_auto_plan(plan):
        auto_prof = ensure_auto_profile(
            pack_obj, feeds, plan=plan, repeat=profile_repeat, warmup=profile_warmup,
            runtime_kwargs=runtime_kwargs, log=log,
        )
    rec = record if record is not None else []
    pack_obj, graph, plan_obj, ex_map, fb_obj, close_fn, devices = open_pack_executors(
        pack_obj, plan=plan, fallback=fallback, executors=executors,
        runtime_kwargs=runtime_kwargs, log=log,
    )
    try:
        outs = graph.run(ex_map, feeds, plan=plan_obj, record=rec, fallback=fb_obj)
    finally:
        close_fn()
    stats = {
        "pack": info,
        "graph_inputs": graph.inputs,
        "graph_outputs": graph.outputs,
        "topo_order": graph.topo_order,
        "plan": plan_obj.to_dict(),
        "predicted_us": plan_obj.meta.get("predicted_us"),
        "devices": devices,
        "record": rec,
    }
    if auto_prof is not None:
        stats["auto_profile"] = {
            "segments": sorted(auto_prof.get("segments") or {}),
            "devices": auto_prof.get("devices", []),
            "errors": auto_prof.get("errors", {}),
        }
    return outs, stats
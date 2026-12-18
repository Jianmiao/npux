"""SDXL 旧动态运行时 → 通用 WeightPack + SegmentGraph 薄适配层。

目标是不改动旧 ``DynamicUNetRuntime`` 的 NPU 图/重图预取/共享池实现，只在外面
套一层「通用 manifest 描述 + SegmentGraph DAG 调度」：

* 权重包来自 ``sdxl_adapter.write_legacy_sdxl_pack``（``runtime_filled=True``，
  池仍由 ``DynamicUNetRuntime`` 从 checkpoint + LoRA 灌入）；
* 执行拓扑、skip 接线、输入/输出张量名全部走通用 ``SegmentGraph``；
* ``SDXLSegmentExecutor`` 把通用 graph feeds（全局张量名）映射回旧运行时的
  局部 blob 端口名（``x``/``emb``/``ctx``/``skip``/``skip0``/``skip1``），并把
  旧运行时返回的 ndarray 或 dict 统一成 ``{全局输出名: ndarray}``；
* 保留 ``run_prefix(stop_after=...)``，供 ComfyUI 的 NPU 前缀 + GPU 后缀
  混合模式复用同一张 DAG。

之后接自研 IR/CPU/GPU 执行器或 RoutePlan 时，只需给 ``SDXLThinRuntime`` 换
executor，不需要 ComfyUI 节点感知段名和拓扑。
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from .segment_graph import RoutePlan, SegmentExecutor, SegmentGraph
from .weightpack import WeightPack


def _io_name(item) -> str:
    if isinstance(item, str):
        return item
    return str(item["name"])


def _to_numpy_f32(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(x, dtype=np.float32)
    if hasattr(x, "detach"):
        return np.ascontiguousarray(x.detach().float().cpu().numpy(), dtype=np.float32)
    if hasattr(x, "cpu") and hasattr(x, "numpy"):
        return np.ascontiguousarray(x.cpu().numpy(), dtype=np.float32)
    return np.ascontiguousarray(np.asarray(x), dtype=np.float32)


class SDXLSegmentExecutor(SegmentExecutor):
    """通用 SegmentGraph 段执行器 → SDXL 旧运行时 ``call`` 的适配器。"""

    name = "npu"

    def __init__(self, runtime):
        self.runtime = runtime
        self.calls = 0

    @staticmethod
    def _input_items(segment: dict):
        for item in segment.get("inputs", []):
            if isinstance(item, str):
                yield item, item
            else:
                tname = item["name"]
                yield tname, item.get("port", tname)

    def run_segment(self, segment: dict, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        seg_name = segment["name"]
        # DynamicModelRuntime.call 的 feeds 用 manifest 语义输入名（全局张量名），
        # 旧 DynamicUNetRuntime.call 用 blob 局部端口名；两者用私有标记区分。
        semantic_feeds = hasattr(self.runtime, "_feed_args")
        kwargs = {}
        for tname, port in self._input_items(segment):
            if tname not in feeds:
                raise KeyError(f"segment {seg_name!r} 缺少输入张量 {tname!r}")
            kwargs[tname if semantic_feeds else port] = _to_numpy_f32(feeds[tname])
        raw = self.runtime.call(seg_name, **kwargs)
        self.calls += 1
        out_items = segment.get("outputs", [])
        if not out_items:
            raise ValueError(f"segment {seg_name!r} 没有声明 outputs")
        out_name = _io_name(out_items[0])
        if isinstance(raw, Mapping):
            if out_name in raw:
                val = raw[out_name]
            elif "out" in raw:
                val = raw["out"]
            else:
                legacy = out_items[0].get("legacy_name") if isinstance(out_items[0], dict) else None
                if legacy and legacy in raw:
                    val = raw[legacy]
                elif len(raw) == 1:
                    val = next(iter(raw.values()))
                else:
                    raise KeyError(
                        f"segment {seg_name!r} 返回的 dict 里找不到输出 {out_name!r}（实际 {list(raw)}）"
                    )
        else:
            val = raw
        return {out_name: _to_numpy_f32(val)}


class SDXLThinRuntime:
    """SDXL UNet 的通用 DAG 薄运行时。

    参数
    ----
    pack : WeightPack | str | dict | None
        ``write_legacy_sdxl_pack`` 生成的 WeightPack / pack.json 路径，或 manifest dict。
    runtime : Any | None
        旧 ``DynamicUNetRuntime``（或 ``DynamicModelRuntime``）实例；只做图校验可先不传，
        执行前再 ``bind_runtime``。
    """

    def __init__(self, pack=None, *, runtime=None, manifest: dict | None = None,
                 graph: SegmentGraph | None = None):
        self.pack: WeightPack | None = None
        if pack is not None:
            if isinstance(pack, dict):
                if manifest is None:
                    manifest = pack
            elif isinstance(pack, WeightPack):
                self.pack = pack
                if manifest is None:
                    manifest = pack.to_manifest()
            else:
                self.pack = WeightPack.load(str(pack))
                if manifest is None:
                    manifest = self.pack.to_manifest()
        if manifest is None:
            raise ValueError("SDXLThinRuntime 需要 pack 或 manifest")
        self.manifest = manifest
        self.graph = graph or SegmentGraph.from_manifest(manifest)
        self.runtime = runtime
        self.executor: SDXLSegmentExecutor | None = (
            SDXLSegmentExecutor(runtime) if runtime is not None else None
        )
        self.inputs = list(self.graph.inputs)
        self.outputs = list(self.graph.outputs)
        self.output_name = self.outputs[0] if self.outputs else "out"
        self._seg_outputs: dict[str, list[str]] = {
            nm: [_io_name(o) for o in seg.get("outputs", [])]
            for nm, seg in self.graph.seg_by_name.items()
        }
        self._skip_order = self._derive_skip_order()

    # ------------------------------------------------------------------ 构造
    @classmethod
    def from_pack(cls, pack, *, runtime=None, manifest: dict | None = None) -> "SDXLThinRuntime":
        return cls(pack=pack, runtime=runtime, manifest=manifest)

    @classmethod
    def from_dyn_unet(cls, runtime, index_path: str, pack=None, *,
                      ckpt_path: str | None = None) -> "SDXLThinRuntime":
        """从现有 DynamicUNetRuntime + 旧 index 直接构造（不重写盘时 pack 可省略）。"""
        from .sdxl_adapter import legacy_index_to_manifest, write_legacy_sdxl_pack

        if pack is None:
            m = legacy_index_to_manifest(index_path, ckpt_path=ckpt_path)
            return cls(manifest=m, runtime=runtime)
        if isinstance(pack, (str, WeightPack)):
            return cls(pack=pack, runtime=runtime)
        p = write_legacy_sdxl_pack(index_path, pack, ckpt_path=ckpt_path)
        return cls(pack=p, runtime=runtime)

    def bind_runtime(self, runtime):
        self.runtime = runtime
        self.executor = SDXLSegmentExecutor(runtime)
        return self

    def close(self):
        if self.runtime is not None and hasattr(self.runtime, "close"):
            self.runtime.close()

    # ------------------------------------------------------------------ 拓扑辅助
    def _derive_skip_order(self) -> list[str]:
        meta = (self.manifest.get("source") or {}).get("graph") or {}
        if isinstance(meta, dict) and meta.get("skip_order"):
            return list(meta["skip_order"])
        # 兜底：从 manifest 输入端口里找出被 skip* 端口消费的张量，按拓扑执行顺序排列
        skip_tensors: set[str] = set()
        for seg in self.manifest.get("segments", []):
            for item in seg.get("inputs", []):
                if isinstance(item, dict):
                    port = str(item.get("port", ""))
                    if port == "skip" or (port.startswith("skip") and port[4:].isdigit()):
                        skip_tensors.add(item["name"])
        ordered = []
        for seg_name in self.graph.topo_order:
            for out in self._seg_outputs.get(seg_name, []):
                if out in skip_tensors:
                    ordered.append(out)
        return ordered

    @property
    def skip_order(self) -> list[str]:
        return list(self._skip_order)

    def _prepare_feeds(self, x, t=None, ctx=None, emb=None) -> dict[str, np.ndarray]:
        values = {"x": x, "emb": emb, "ctx": ctx}
        feeds = {}
        for name in self.inputs:
            if name == "x":
                if x is None:
                    raise ValueError("SDXLThinRuntime 需要输入 x")
                feeds[name] = _to_numpy_f32(x)
            elif name == "emb":
                if emb is None:
                    raise ValueError("manifest 需要图输入 emb")
                feeds[name] = _to_numpy_f32(emb)
            elif name == "ctx":
                if ctx is None:
                    raise ValueError("manifest 需要图输入 ctx")
                feeds[name] = _to_numpy_f32(ctx)
            elif name in values and values[name] is not None:
                feeds[name] = _to_numpy_f32(values[name])
            else:
                raise KeyError(f"SDXLThinRuntime 无法提供图输入 {name!r}")
        return feeds

    def _require_executor(self) -> SDXLSegmentExecutor:
        if self.executor is None:
            raise RuntimeError("SDXLThinRuntime 尚未绑定 runtime；先 bind_runtime() 或传 runtime=")
        return self.executor

    # ------------------------------------------------------------------ 执行
    def run_dict(self, x, t=0.0, ctx=None, emb=None, *, plan=None,
                 record: list[dict] | None = None) -> dict[str, np.ndarray]:
        ex = self._require_executor()
        feeds = self._prepare_feeds(x, t=t, ctx=ctx, emb=emb)
        plan_obj = plan if plan is not None else RoutePlan(default="npu")
        outs = self.graph.run(ex, feeds, plan=plan_obj, record=record)
        return {k: _to_numpy_f32(v) for k, v in outs.items()}

    def run(self, x, t=0.0, ctx=None, emb=None, *, plan=None,
            record: list[dict] | None = None) -> np.ndarray:
        """跑完整条 UNet；接口与 ``DynamicUNetRuntime.run(x, t, ctx, emb=...)`` 一致。"""
        outs = self.run_dict(x, t=t, ctx=ctx, emb=emb, plan=plan, record=record)
        if self.output_name not in outs:
            raise KeyError(f"图输出缺少 {self.output_name!r}（实际 {list(outs)}）")
        return outs[self.output_name]

    def run_prefix(self, x, ctx=None, emb=None, stop_after: str = "mid",
                   *, record: list[dict] | None = None):
        """只执行到 ``stop_after`` 段，返回 ``(h, remaining_skips)``。

        与旧 ``DynamicUNetRuntime.run_prefix`` 的返回口径一致：``remaining_skips``
        按「早期→晚期」顺序排列，GPU 后缀直接 ``list.pop()`` 取最新 skip。
        """
        ex = self._require_executor()
        seg = self.graph.seg_by_name.get(stop_after)
        if seg is None:
            raise ValueError(
                f"run_prefix: 未知 stop_after={stop_after!r}；可用段：{self.graph.seg_order}"
            )
        feeds = self._prepare_feeds(x, ctx=ctx, emb=emb)
        vals: dict[str, np.ndarray] = dict(feeds)
        executed: list[str] = []
        target_done = False
        for seg_name in self.graph.topo_order:
            s = self.graph.seg_by_name[seg_name]
            seg_feeds = {}
            for item in s.get("inputs", []):
                tname = _io_name(item)
                if tname not in vals:
                    raise KeyError(f"segment {seg_name!r} 缺少输入 {tname!r}")
                seg_feeds[tname] = vals[tname]
            out = ex.run_segment(s, seg_feeds)
            for out_name in self._seg_outputs[seg_name]:
                if out_name not in out:
                    raise KeyError(f"segment {seg_name!r} 未返回输出 {out_name!r}")
                vals[out_name] = _to_numpy_f32(out[out_name])
            executed.append(seg_name)
            if record is not None:
                record.append({"segment": seg_name, "device": ex.name})
            if seg_name == stop_after:
                target_done = True
                break
        if not target_done:
            raise RuntimeError(f"run_prefix: 未能执行到 {stop_after!r}")
        h = vals[self._seg_outputs[stop_after][0]]

        skip_set = set(self._skip_order)
        consumed: set[str] = set()
        for seg_name in executed:
            for item in self.graph.seg_by_name[seg_name].get("inputs", []):
                if isinstance(item, dict):
                    port = str(item.get("port", ""))
                    tname = item.get("name")
                    if tname in skip_set and (port == "skip" or port.startswith("skip")):
                        consumed.add(tname)
                else:
                    if item in skip_set:
                        consumed.add(item)
        remaining = [
            vals[t] for t in self._skip_order if t in vals and t not in consumed
        ]
        return h, remaining

    # ------------------------------------------------------------------ 描述
    def info(self) -> dict:
        return {
            "pack_name": self.pack.name if self.pack else self.manifest.get("name"),
            "segments": len(self.graph.seg_by_name),
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "skip_count": len(self._skip_order),
            "runtime_bound": self.executor is not None,
        }
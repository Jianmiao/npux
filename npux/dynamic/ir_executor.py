"""自研 IR segment 执行器：用 NPUX CPU / 自研 OpenCL GPU 后端执行 WeightPack 分段。

WeightPack 每个 segment 保存自研 IR 图（``ir/<safe>.json``），权重直接从 pack 的
``weights.bin`` 池按 manifest 的 offset/nbytes/shape/dtype 还原；不依赖 ONNX，
也不依赖 OpenVINO / ONNX Runtime。
"""

from __future__ import annotations

import os
import time
from typing import Mapping

import numpy as np

from ..ir.serialize import load_graph
from .segment_graph import SegmentExecutor
from .weightpack import WeightPack


class IRSegmentError(RuntimeError):
    """IR segment 执行失败（缺 IR 图、后端不可用、输入不匹配等）。"""


_SEMANTIC_DTYPE = {
    "float32": np.float32,
    "float64": np.float64,
    "float16": np.float16,
    "int8": np.int8,
    "uint8": np.uint8,
    "int16": np.int16,
    "uint16": np.uint16,
    "int32": np.int32,
    "uint32": np.uint32,
    "int64": np.int64,
    "uint64": np.uint64,
    "bool": np.bool_,
    "boolean": np.bool_,
}

_WEIGHT_DTYPE = {
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
    "int8": np.int8,
    "uint8": np.uint8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
}


def _cast_semantic(arr, meta: dict):
    arr = np.asarray(arr)
    dt = meta.get("dtype") if meta else None
    np_dt = _SEMANTIC_DTYPE.get(str(dt), None)
    if np_dt is not None and arr.dtype != np.dtype(np_dt):
        arr = arr.astype(np_dt, copy=False)
    return arr


class IRSegmentExecutor(SegmentExecutor):
    """在 CPU/GPU 上用 NPUX 自研后端执行 WeightPack 里的 IR segment。"""

    def __init__(self, pack: WeightPack | str, device: str = "cpu", *,
                 backend: str = "auto", providers=None, log=None):
        self.pack = pack if isinstance(pack, WeightPack) else WeightPack.load(pack)
        dev = str(device).lower()
        if dev in ("xpu", "gpu", "gpu.0", "xpu:0"):
            dev = "gpu"
        elif dev in ("cpu", "host"):
            dev = "cpu"
        else:
            raise ValueError(f"IRSegmentExecutor 只支持 cpu/gpu，收到 {device!r}")
        self.device = dev
        self.name = dev
        self._log = log or (lambda _s: None)
        pref = str(backend).lower()
        if pref not in ("auto", "npux", "cpu", "gpu"):
            raise ValueError(
                f"backend 只支持 auto/npux（收到 {backend!r}）；"
                "OpenVINO / ONNX Runtime 已从执行路径移除"
            )
        self.backend_name: str | None = None
        self._compiled: dict[str, dict] = {}
        self._load_s: dict[str, float] = {}
        self._closed = False
        self.call_count: dict[str, int] = {}
        self._probe_backend()

    def _probe_backend(self) -> None:
        if self.device == "cpu":
            from ..backends.cpu import CpuCompiled  # noqa: F401

            self.backend_name = "npux-cpu"
            return
        from ..backends.gpu import GpuBackend

        if not GpuBackend().available():
            raise IRSegmentError("GPU segment 执行器不可用：自研 OpenCL GPU 后端未找到可用设备")
        self.backend_name = "npux-gpu"

    def _segment_ir_path(self, seg: dict) -> str:
        rel = seg.get("ir")
        if not rel:
            raise IRSegmentError(
                f"segment {seg.get('name')!r} 没有保存自研 IR 图（pack 中缺少 segment.ir）"
            )
        path = rel if os.path.isabs(rel) else os.path.join(self.pack.base_dir, rel)
        if not os.path.isfile(path):
            raise IRSegmentError(f"segment {seg.get('name')!r} 的 IR 图不存在：{path}")
        return path

    def has_ir(self, segment_name: str) -> bool:
        for s in self.pack.data.get("segments", []):
            if s.get("name") == segment_name:
                rel = s.get("ir")
                if not rel:
                    return False
                p = rel if os.path.isabs(rel) else os.path.join(self.pack.base_dir, rel)
                return os.path.isfile(p)
        return False

    def _attach_pool_weights(self, graph, seg: dict) -> None:
        """把 manifest 里该段的权重从 weights.bin 还原进 Graph.weights。"""
        weights = seg.get("weights") or []
        if not weights:
            return
        if self.pack.native_mounted:
            # G4：挂载型 pack 没有 weights.bin，直接从原生权重文件读取（与 NPU 同一份来源）
            for w in weights:
                orig = w.get("input", w.get("name"))
                if not orig:
                    continue
                try:
                    graph.weights[orig] = np.ascontiguousarray(
                        self.pack.read_weight_entry(w)
                    )
                except Exception as exc:  # noqa: BLE001
                    raise IRSegmentError(
                        f"segment {seg.get('name')!r} 原生权重 {orig!r} 加载失败：{exc}"
                    ) from exc
            return
        pool_path = self.pack.pool_path
        if not pool_path or not os.path.isfile(pool_path):
            if self.pack.runtime_filled:
                raise IRSegmentError(
                    f"segment {seg.get('name')!r} 的权重在运行时才灌池，CPU/GPU 回退不可用"
                )
            raise IRSegmentError(f"权重池文件缺失：{pool_path}")
        with open(pool_path, "rb") as f:
            for w in weights:
                orig = w.get("input", w.get("name"))
                if not orig:
                    continue
                dtype_name = str(w.get("dtype") or self.pack.weight_dtype)
                shape = tuple(int(x) for x in (w.get("shape") or []))
                offset = int(w.get("offset", 0))
                nbytes = int(w.get("nbytes", 0))
                if dtype_name in ("bfloat16", "bf16", "int8") or "scale_offset" in w:
                    from .weightpack import _decode_entry_bytes

                    f.seek(offset)
                    raw = f.read(nbytes)
                    if len(raw) != nbytes:
                        raise IRSegmentError(
                            f"segment {seg.get('name')!r} 权重 {orig!r} 读取越界："
                            f"offset={offset} nbytes={nbytes} 实际={len(raw)}"
                        )
                    scale_raw = None
                    if "scale_offset" in w:
                        so, sn = int(w["scale_offset"]), int(w.get("scale_nbytes", 0))
                        f.seek(so)
                        scale_raw = f.read(sn)
                        if len(scale_raw) != sn:
                            raise IRSegmentError(f"segment {seg.get('name')!r} 权重 {orig!r} scale 读取越界")
                    graph.weights[orig] = _decode_entry_bytes(raw, w, self.pack.weight_dtype, scale_raw)
                    continue
                np_dt = _WEIGHT_DTYPE.get(dtype_name)
                if np_dt is None:
                    raise IRSegmentError(
                        f"segment {seg.get('name')!r} 权重 {orig!r} 的 dtype {dtype_name!r} 不支持在 CPU/GPU 执行"
                    )
                f.seek(offset)
                raw = f.read(nbytes)
                if len(raw) != nbytes:
                    raise IRSegmentError(
                        f"segment {seg.get('name')!r} 权重 {orig!r} 读取越界："
                        f"offset={offset} nbytes={nbytes} 实际={len(raw)}"
                    )
                arr = np.frombuffer(raw, dtype=np.dtype(np_dt)).reshape(shape).copy()
                graph.weights[orig] = arr

    def _load_segment(self, seg: dict) -> dict:
        nm = seg.get("name")
        if nm in self._compiled:
            return self._compiled[nm]
        if self._closed:
            raise IRSegmentError("IRSegmentExecutor 已关闭")
        path = self._segment_ir_path(seg)
        t0 = time.perf_counter()
        meta_in = list(seg.get("inputs") or [])
        meta_out = list(seg.get("outputs") or [])
        try:
            entry = self._compile_npux(path, seg, meta_in, meta_out)
        except IRSegmentError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise IRSegmentError(
                f"segment {nm!r} 在 {self.device}（{self.backend_name}）加载/编译失败："
                f"{type(exc).__name__}: {exc}"
            ) from exc
        entry["load_s"] = time.perf_counter() - t0
        entry["meta_in"] = meta_in
        entry["meta_out"] = meta_out
        self._load_s[nm] = self._load_s.get(nm, 0.0) + entry["load_s"]
        self._compiled[nm] = entry
        self.call_count.setdefault(nm, 0)
        self._log(
            f"[ir-{self.device}] {nm}: {self.backend_name} 加载完成 "
            f"{entry['load_s']*1000:.1f} ms"
        )
        return entry

    def _compile_npux(self, path: str, seg: dict, meta_in: list, meta_out: list) -> dict:
        graph = load_graph(path)
        self._attach_pool_weights(graph, seg)
        in_names = [t.name for t in graph.inputs]
        out_names = [t.name for t in graph.outputs]
        if meta_in and len(in_names) != len(meta_in):
            raise IRSegmentError(
                f"IR 输入数不匹配：segment 元数据 {len(meta_in)}，图输入 {len(in_names)}"
            )
        if meta_out and len(out_names) != len(meta_out):
            raise IRSegmentError(
                f"IR 输出数不匹配：segment 元数据 {len(meta_out)}，图输出 {len(out_names)}"
            )
        if self.device == "cpu":
            from ..backends.cpu import CpuCompiled

            compiled = CpuCompiled(graph, dict(graph.shapes))
        else:
            from ..backends.gpu import GpuBackend

            compiled = GpuBackend().compile(graph, shapes=dict(graph.shapes))
        return {
            "backend": self.backend_name,
            "compiled": compiled,
            "in_names": in_names,
            "out_names": out_names,
        }

    def run_segment(self, segment: dict, feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        seg = segment if isinstance(segment, dict) else {"name": str(segment)}
        nm = seg.get("name")
        entry = self._load_segment(seg)
        meta_in = entry["meta_in"]
        meta_out = entry["meta_out"]
        in_sem = [m.get("name") for m in meta_in] if meta_in else entry["in_names"]
        out_sem = [m.get("name") for m in meta_out] if meta_out else entry["out_names"]
        graph_feeds = {}
        for i, port_name in enumerate(entry["in_names"]):
            semantic = in_sem[i] or port_name
            if semantic not in feeds:
                raise KeyError(f"segment {nm!r} 缺少输入 {semantic!r}，需要 {in_sem}")
            arr = np.ascontiguousarray(feeds[semantic])
            if meta_in and i < len(meta_in):
                dt = _SEMANTIC_DTYPE.get(str(meta_in[i].get("dtype")))
                if dt is not None and arr.dtype != np.dtype(dt):
                    arr = arr.astype(dt, copy=False)
            graph_feeds[port_name] = arr
        res = entry["compiled"].run(graph_feeds)
        out = {}
        for i, port_name in enumerate(entry["out_names"]):
            semantic = out_sem[i] or port_name
            out[semantic] = _cast_semantic(
                res[port_name], meta_out[i] if i < len(meta_out) else {}
            )
        self.call_count[nm] = self.call_count.get(nm, 0) + 1
        return out

    def stats(self) -> dict:
        return {
            "device": self.device,
            "backend": self.backend_name,
            "loaded": sorted(self._compiled),
            "load_s": dict(self._load_s),
            "call_count": dict(self.call_count),
            "ir_segments": sorted(
                s.get("name") for s in self.pack.data.get("segments", []) if s.get("ir")
            ),
        }

    def close(self) -> None:
        for entry in self._compiled.values():
            try:
                entry["compiled"].close()
            except Exception:  # noqa: BLE001
                pass
        self._compiled.clear()
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
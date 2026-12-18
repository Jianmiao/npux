"""ONNX segment 执行器：用 OpenVINO（优先）或 ONNX Runtime 在 GPU/CPU 上跑分段。

为什么需要它
------------
NPU 走 VCL + Level Zero + 权重池；并非每个 segment 都能/都适合在 NPU 上跑
（算子不支持、无 NPU 设备、或想跑三端混合 DAG）。WeightPack 在打包时保留每段
源 ONNX 后，本执行器负责在 CPU / GPU 上执行这些 segment，输入输出语义名与
``SegmentGraph`` 完全一致，因此可以和 ``NPUExecutor`` 混排在同一张 DAG 里。

依赖是可选、惰性导入的：``openvino`` 优先；没有 OpenVINO 时尝试
``onnxruntime``。两者都没有时，只有真正调用该执行器才会报错。
"""

from __future__ import annotations

import os
import time
from typing import Any, Mapping

import numpy as np

from .segment_graph import SegmentExecutor
from .weightpack import WeightPack


class OnnxSegmentError(RuntimeError):
    """ONNX segment 执行失败（缺源 ONNX、后端不可用、输入不匹配等）。"""


_OV_DTYPE = {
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
    "boolean": np.bool_,
    "bool": np.bool_,
}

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


def _ov_type_to_np(port) -> np.dtype | None:
    try:
        s = str(port.get_element_type()).lower()
    except Exception:  # noqa: BLE001
        return None
    start = s.find("'")
    end = s.find("'", start + 1) if start >= 0 else -1
    name = s[start + 1:end] if start >= 0 and end > start else s
    name = name.replace(" ", "")
    for k, dt in _OV_DTYPE.items():
        if k == name or name.endswith(k):
            return np.dtype(dt)
    return None


def _cast_semantic(arr, meta: dict):
    arr = np.asarray(arr)
    dt = meta.get("dtype") if meta else None
    np_dt = _SEMANTIC_DTYPE.get(str(dt), None)
    if np_dt is not None and arr.dtype != np.dtype(np_dt):
        arr = arr.astype(np_dt, copy=False)
    return arr


class OnnxSegmentExecutor(SegmentExecutor):
    """在 CPU/GPU 上用 OpenVINO 或 ONNX Runtime 执行 WeightPack 里的 segment。"""

    def __init__(self, pack: WeightPack | str, device: str = "cpu", *,
                 backend: str = "auto", providers=None, log=None):
        self.pack = pack if isinstance(pack, WeightPack) else WeightPack.load(pack)
        dev = str(device).lower()
        if dev in ("xpu", "gpu", "gpu.0", "xpu:0"):
            dev = "gpu"
        elif dev in ("cpu", "host"):
            dev = "cpu"
        else:
            raise ValueError(f"OnnxSegmentExecutor 只支持 cpu/gpu，收到 {device!r}")
        self.device = dev
        self.name = dev
        self._providers_arg = list(providers) if providers is not None else None
        self._log = log or (lambda _s: None)
        self._backend_pref = str(backend).lower()
        if self._backend_pref not in ("auto", "openvino", "onnxruntime"):
            raise ValueError("backend 只支持 auto/openvino/onnxruntime")
        self.backend_name: str | None = None
        self._core = None
        self._compiled: dict[str, dict] = {}
        self._load_s: dict[str, float] = {}
        self._closed = False
        self.call_count: dict[str, int] = {}
        self._probe_backend()

    # ------------------------------------------------------------------ 后端
    def _probe_backend(self) -> None:
        if self._backend_pref in ("auto", "openvino"):
            try:
                import openvino as _ov  # noqa: F401
                self.backend_name = "openvino"
                return
            except Exception as exc:  # noqa: BLE001
                if self._backend_pref == "openvino":
                    raise OnnxSegmentError(
                        f"backend='openvino' 但无法导入 openvino：{exc}"
                    ) from exc
        if self._backend_pref in ("auto", "onnxruntime"):
            try:
                import onnxruntime as _ort  # noqa: F401
                self.backend_name = "onnxruntime"
                return
            except Exception as exc:  # noqa: BLE001
                if self._backend_pref == "onnxruntime":
                    raise OnnxSegmentError(
                        f"backend='onnxruntime' 但无法导入 onnxruntime：{exc}"
                    ) from exc
        raise OnnxSegmentError(
            "CPU/GPU ONNX segment 执行需要 openvino 或 onnxruntime，两者都不可用"
        )

    def _ort_providers(self) -> list[str]:
        if self._providers_arg:
            return list(self._providers_arg)
        if self.device == "cpu":
            return ["CPUExecutionProvider"]
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
        for p in ("DmlExecutionProvider", "OpenVINOExecutionProvider",
                  "CUDAExecutionProvider", "ROCMExecutionProvider",
                  "CoreMLExecutionProvider", "CPUExecutionProvider"):
            if p in avail:
                if p == "CPUExecutionProvider" and self.device == "gpu":
                    raise OnnxSegmentError(
                        "onnxruntime 没有可用的 GPU provider（可用："
                        f"{sorted(avail)}）；请安装 onnxruntime-directml 或改用 OpenVINO"
                    )
                return [p]
        raise OnnxSegmentError(
            f"onnxruntime 没有可用的 {self.device} provider（可用：{sorted(avail)}）"
        )

    def _segment_onnx_path(self, seg: dict) -> str:
        rel = seg.get("onnx")
        if not rel:
            raise OnnxSegmentError(
                f"segment {seg.get('name')!r} 没有保留源 ONNX（pack 中缺少 segment.onnx）；"
                "请用 build_weightpack/build_segment_pack 打包时包含 ONNX，"
                "或该段继续走 NPU"
            )
        path = rel if os.path.isabs(rel) else os.path.join(self.pack.base_dir, rel)
        if not os.path.isfile(path):
            raise OnnxSegmentError(f"segment {seg.get('name')!r} 的源 ONNX 不存在：{path}")
        return path

    def has_onnx(self, segment_name: str) -> bool:
        seg = self.pack.data.get("segments", [])
        for s in seg:
            if s.get("name") == segment_name:
                rel = s.get("onnx")
                if not rel:
                    return False
                p = rel if os.path.isabs(rel) else os.path.join(self.pack.base_dir, rel)
                return os.path.isfile(p)
        return False

    # ------------------------------------------------------------------ 编译/加载
    def _load_segment(self, seg: dict) -> dict:
        nm = seg.get("name")
        if nm in self._compiled:
            return self._compiled[nm]
        if self._closed:
            raise OnnxSegmentError("OnnxSegmentExecutor 已关闭")
        path = self._segment_onnx_path(seg)
        t0 = time.perf_counter()
        meta_in = list(seg.get("inputs") or [])
        meta_out = list(seg.get("outputs") or [])
        try:
            if self.backend_name == "openvino":
                entry = self._compile_openvino(path, meta_in, meta_out)
            else:
                entry = self._load_ort(path, meta_in, meta_out)
        except OnnxSegmentError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise OnnxSegmentError(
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
            f"[onnx-{self.device}] {nm}: {self.backend_name} 加载完成 "
            f"{entry['load_s']*1000:.1f} ms"
        )
        return entry

    def _compile_openvino(self, path: str, meta_in: list, meta_out: list) -> dict:
        import openvino as ov

        if self._core is None:
            self._core = ov.Core()
        ov_dev = "CPU" if self.device == "cpu" else "GPU"
        compiled = self._core.compile_model(path, ov_dev)
        in_ports = list(compiled.inputs)
        out_ports = list(compiled.outputs)
        if meta_in and len(in_ports) != len(meta_in):
            raise OnnxSegmentError(
                f"ONNX 输入数不匹配：segment 元数据 {len(meta_in)}，编译模型 {len(in_ports)}"
            )
        if meta_out and len(out_ports) != len(meta_out):
            raise OnnxSegmentError(
                f"ONNX 输出数不匹配：segment 元数据 {len(meta_out)}，编译模型 {len(out_ports)}"
            )
        return {
            "backend": "openvino",
            "compiled": compiled,
            "in_ports": in_ports,
            "out_ports": out_ports,
            "in_dtypes": [_ov_type_to_np(p) for p in in_ports],
        }

    def _load_ort(self, path: str, meta_in: list, meta_out: list) -> dict:
        import onnxruntime as ort

        providers = self._ort_providers()
        sess = ort.InferenceSession(path, providers=providers)
        in_names = [i.name for i in sess.get_inputs()]
        out_names = [o.name for o in sess.get_outputs()]
        if meta_in and len(in_names) != len(meta_in):
            raise OnnxSegmentError(
                f"ONNX 输入数不匹配：segment 元数据 {len(meta_in)}，ORT {len(in_names)}"
            )
        if meta_out and len(out_names) != len(meta_out):
            raise OnnxSegmentError(
                f"ONNX 输出数不匹配：segment 元数据 {len(meta_out)}，ORT {len(out_names)}"
            )
        return {
            "backend": "onnxruntime",
            "session": sess,
            "in_names": in_names,
            "out_names": out_names,
            "providers": providers,
        }

    # ------------------------------------------------------------------ 执行
    def run_segment(self, segment: dict, feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        seg = segment if isinstance(segment, dict) else {"name": str(segment)}
        nm = seg.get("name")
        entry = self._load_segment(seg)
        meta_in = entry["meta_in"]
        meta_out = entry["meta_out"]
        # 语义输入名：优先用 segment 元数据；没有元数据时退化为端口名。
        if self.backend_name == "openvino":
            in_names = [m.get("name") for m in meta_in] if meta_in else [
                p.any_name for p in entry["in_ports"]
            ]
            out_names = [m.get("name") for m in meta_out] if meta_out else [
                p.any_name for p in entry["out_ports"]
            ]
            ov_feeds = {}
            for i, port in enumerate(entry["in_ports"]):
                semantic = in_names[i] or port.any_name
                if semantic not in feeds:
                    raise KeyError(
                        f"segment {nm!r} 缺少输入 {semantic!r}，需要 {in_names}"
                    )
                arr = np.ascontiguousarray(feeds[semantic])
                dt = entry["in_dtypes"][i]
                if dt is not None and arr.dtype != dt:
                    arr = arr.astype(dt, copy=False)
                ov_feeds[port.any_name] = arr
            res = entry["compiled"](ov_feeds)
            out = {}
            for i, port in enumerate(entry["out_ports"]):
                semantic = out_names[i] or port.any_name
                out[semantic] = _cast_semantic(res[port], meta_out[i] if i < len(meta_out) else {})
        else:
            in_names = [m.get("name") for m in meta_in] if meta_in else entry["in_names"]
            out_names = [m.get("name") for m in meta_out] if meta_out else entry["out_names"]
            ort_feeds = {}
            for i, port_name in enumerate(entry["in_names"]):
                semantic = in_names[i]
                if semantic not in feeds:
                    raise KeyError(
                        f"segment {nm!r} 缺少输入 {semantic!r}，需要 {in_names}"
                    )
                ort_feeds[port_name] = np.ascontiguousarray(feeds[semantic])
            res = entry["session"].run(entry["out_names"], ort_feeds)
            out = {}
            for i, val in enumerate(res):
                semantic = out_names[i]
                out[semantic] = _cast_semantic(val, meta_out[i] if i < len(meta_out) else {})
        self.call_count[nm] = self.call_count.get(nm, 0) + 1
        return out

    def stats(self) -> dict:
        return {
            "device": self.device,
            "backend": self.backend_name,
            "loaded": sorted(self._compiled),
            "load_s": dict(self._load_s),
            "call_count": dict(self.call_count),
            "onnx_segments": sorted(
                s.get("name") for s in self.pack.data.get("segments", []) if s.get("onnx")
            ),
        }

    def close(self) -> None:
        self._compiled.clear()
        self._core = None
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
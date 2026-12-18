"""GPU 后端（Arc iGPU）。

第一阶段：封装 `openvino_intel_gpu_plugin`，先把三端跑通；
第二阶段（S7）：按 profile 热点逐个换成自写 OpenCL kernel，换一个测一个，不达标回滚。

这一层不碰 ov::Core 的 C++ 接口，只用它的 Python API 三件事：
`read_model(bytes, bytes)` → `compile_model(model, "GPU")` → `cm(inputs)`。
我们自己的 IR 导出器产出的 xml/bin 直接喂进去，所以 IR 语义仍由本项目掌控。

能力判据与 NPU 侧同构：只认 `bench/s4_gpu_query.json`（plugin 自己的 `query_model`
实测），不再用手写白名单 —— 白名单会让覆盖率变成照着自己写的表打勾。
"""

import json
import os
import time
from pathlib import Path

import numpy as np

from ...backends import Backend, CompiledGraph

PLUGIN_NAMES = ("openvino_intel_gpu_plugin.dll", "openvino_intel_gpu_plugin.so")
_QUERY_PATH = Path(__file__).resolve().parents[3] / "bench" / "s4_gpu_query.json"
_GQ = None


def find_plugin() -> str:
    """在 venv 的 openvino/libs 下找 GPU plugin。"""
    import openvino

    root = os.path.dirname(openvino.__file__)
    for base in (os.path.join(root, "libs"), root):
        for name in PLUGIN_NAMES:
            p = os.path.join(base, name)
            if os.path.exists(p):
                return p
    return ""


def gpu_query_table() -> dict:
    """`ov.Core().query_model(model, "GPU")` 对 32 个最小子图的实测结果。"""
    global _GQ
    if _GQ is None:
        try:
            _GQ = json.loads(_QUERY_PATH.read_text(encoding="utf-8")).get("ops", {})
        except Exception:
            _GQ = {}
    return _GQ


class GpuCompiled(CompiledGraph):
    """一段子图在 Arc iGPU 上的执行对象。

    run() 只是把 numpy 喂进 OV 的 CompiledModel，再把输出按图上的张量名映射回去。
    S7 换自研 OpenCL kernel 时，这个类的接口保持不变。
    """

    def __init__(self, cm, inputs, outputs, meta=None):
        super().__init__("gpu", cm, inputs, outputs, meta)
        self.cm = cm

    def run(self, feeds: dict) -> dict:
        xs = [np.asarray(feeds[k], np.float32) for k in self.inputs]
        res = self.cm(xs)
        return {n: np.asarray(res[self.cm.output(i)])
                for i, n in enumerate(self.outputs)}

    def close(self):
        self.cm = None


class GpuBackend(Backend):
    name = "gpu"
    priority = 20

    def __init__(self):
        self._plugin = find_plugin()
        self._err = None if self._plugin else "openvino_intel_gpu_plugin.dll 未找到"
        self._core = None
        self._dev = None

    def core(self):
        if self._core is None:
            import openvino as ov

            self._core = ov.Core()
        return self._core

    def device_name(self) -> str:
        if self._dev is None:
            try:
                self._dev = str(self.core().get_property("GPU", "FULL_DEVICE_NAME"))
            except Exception:
                self._dev = ""
        return self._dev

    def available(self) -> bool:
        if self._err is not None:
            return False
        try:
            return "GPU" in self.core().available_devices
        except Exception as e:
            self._err = f"{type(e).__name__}: {e}"
            return False

    def can_execute(self) -> bool:
        return True

    def supports(self, op) -> bool:
        rec = gpu_query_table().get(op.type)
        if rec is None:
            return False
        return bool(rec.get("query_ok"))

    def uncalibrated(self, graph) -> list:
        t = gpu_query_table()
        return sorted({op.type for op in graph.ops if op.type not in t})

    def compile(self, graph, shapes: dict = None, dtype: str = "float32") -> CompiledGraph:
        from ...frontend.ir_export import export_ir

        t0 = time.perf_counter()
        xml, wbin = export_ir(graph, weight_dtype="float32")
        t_export = (time.perf_counter() - t0) * 1000

        model = self.core().read_model(xml, wbin)
        t0 = time.perf_counter()
        cm = self.core().compile_model(model, "GPU")
        t_compile = (time.perf_counter() - t0) * 1000

        return GpuCompiled(cm, [t.name for t in graph.inputs],
                           [t.name for t in graph.outputs],
                           meta={"export_ms": round(t_export, 1),
                                 "compile_ms": round(t_compile, 1),
                                 "xml_bytes": len(xml), "weights_bytes": len(wbin),
                                 "nodes": len(graph), "device": self.device_name()})

    def device_cost(self, op, shape):
        # Arc iGPU 18 TOPS vs NPU 11 TOPS：代价按 11/18 ≈ 0.61 折算
        return 0.61 * super().device_cost(op, shape)

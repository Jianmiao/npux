"""GPU 后端（Arc iGPU）：自研 OpenCL kernel 路径。

历史说明：S4 曾用 OpenVINO GPU plugin 作为临时封装；现已完全移除该路径，
`GpuBackend` 直接复用 S7 的自研 OpenCL 执行器（`ClGpuBackend`），
支持/编译/执行都在本项目内部完成，不加载 OpenVINO runtime。

保持 `GpuBackend` / `GpuCompiled` / `gpu_query_table` 名称兼容既有调用方。
"""

from .cl_backend import ClCompiled, ClGpuBackend
from .cl_ops import SUPPORTED

GpuCompiled = ClCompiled
# 兼容旧调用：能力表改为自研 OpenCL 执行器实际支持的算子清单。
GPU_QUERY_TABLE = {
    op: {"query_ok": True, "source": "gpu_cl", "ops": list(SUPPORTED)}
    for op in SUPPORTED
}


def gpu_query_table() -> dict:
    """返回自研 GPU 后端的算子能力表（旧接口名保留）。"""
    return {op: {"query_ok": True, "source": "gpu_cl"} for op in SUPPORTED}


class GpuBackend(ClGpuBackend):
    name = "gpu"
    priority = 20
    # 默认单设备路径直接用 GPU 跑完整图；自研 kernel 已覆盖的算子都允许认领。
    CLAIM = tuple(SUPPORTED)
    CLAIM_VIEWS = True
    ALLOW_CONV = True

    def __init__(self):
        super().__init__()
        self._err = None

    def available(self) -> bool:
        ok = super().available()
        if not ok:
            self._err = "自研 OpenCL GPU 后端不可用（未找到 OpenCL GPU 设备或 OpenCL.dll 加载失败）"
        return ok

    def device_name(self) -> str:
        if not self.available():
            return ""
        return getattr(self._cl, "device_name", "") or "OpenCL GPU"

    def supports(self, op) -> bool:
        if not self.available():
            return False
        if op.type not in SUPPORTED:
            return False
        return super().supports(op)

    def uncalibrated(self, graph) -> list:
        return sorted({op.type for op in graph.ops if op.type not in SUPPORTED})

    def compile(self, graph, shapes: dict = None, **kw):
        from .cl_ops import ClUnsupported

        if not self.available():
            raise ClUnsupported(f"GPU 后端不可用：{self._err}")
        return super().compile(graph, shapes=shapes, **kw)
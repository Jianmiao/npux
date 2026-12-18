"""通用动态权重后端（方案 2 通用层）。

核心约定：
- 权重常驻一块 256B 对齐的 host DRAM 池（Level Zero zeMemAllocHost）；
- 每个 segment 的 blob 不含权重常量，所有浮点权重都是 graph input；
- 执行时把 graph input 直接绑到池内偏移（零拷贝），只喂激活；
- WeightPack 负责把「架构/布局/dtype/分段」固化成可移植包；
- SegmentGraph + SegmentExecutor/RoutePlan 负责把任意分段 DAG 调度到 NPU/CPU
  （SDXL ComfyUI 的 GPU 并行分支在插件层走 PyTorch XPU，不属于 NPUX 自研执行后端）。

导出器按需惰性导入，只跑 runtime 的环境
（如 ComfyUI python）不需要安装导出期依赖。
"""

from .manifest import MANIFEST_VERSION, ALIGN, load_manifest, save_manifest
from .runtime import DynamicModelRuntime
from .segment_graph import (
    SegmentGraph,
    SegmentExecutor,
    NPUExecutor,
    CallableExecutor,
    RoutePlan,
    SegmentGraphError,
    run_pack,
)
from .weightpack import WeightPack, WeightPackError, build_weightpack, PACK_FORMAT, PACK_VERSION


def __getattr__(name):
    if name == "build_dynamic_graph":
        from .exporter import build_dynamic_graph
        return build_dynamic_graph
    if name == "build_dynamic_onnx":
        from .exporter import build_dynamic_onnx
        return build_dynamic_onnx
    if name == "build_segment_pack":
        from .multi_export import build_segment_pack
        return build_segment_pack
    if name in ("IRSegmentExecutor", "IRSegmentError"):
        from . import ir_executor
        return getattr(ir_executor, name)
    if name == "XpuWeightStager":
        from .xpu_bridge import XpuWeightStager
        return XpuWeightStager
    if name == "legacy_index_to_manifest":
        from .sdxl_adapter import legacy_index_to_manifest
        return legacy_index_to_manifest
    if name in ("PoolWeightSource", "install_pool_weights", "wrap_unet_transposed_forward"):
        from . import comfy_hooks
        return getattr(comfy_hooks, name)
    if name in ("build_meta_sdxl_model", "load_sdxl_unet_from_pool"):
        from . import comfy_loader
        return getattr(comfy_loader, name)
    if name in ("build_auto_route_plan", "resolve_route_plan", "profile_pack",
                "load_profile", "save_profile", "record_to_profile"):
        from . import auto_plan
        return getattr(auto_plan, name)
    if name in ("PackService", "PackHTTPServer", "make_server", "serve",
                "encode_arrays", "decode_arrays"):
        from . import http_server
        return getattr(http_server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MANIFEST_VERSION",
    "ALIGN",
    "PACK_FORMAT",
    "PACK_VERSION",
    "load_manifest",
    "save_manifest",
    "build_dynamic_graph",
    "build_dynamic_onnx",
    "build_segment_pack",
    "IRSegmentExecutor",
    "IRSegmentError",
    "DynamicModelRuntime",
    "WeightPack",
    "WeightPackError",
    "build_weightpack",
    "SegmentGraph",
    "SegmentGraphError",
    "SegmentExecutor",
    "NPUExecutor",
    "CallableExecutor",
    "RoutePlan",
    "run_pack",
    "build_auto_route_plan",
    "resolve_route_plan",
    "profile_pack",
    "load_profile",
    "save_profile",
    "record_to_profile",
    "PackService",
    "PackHTTPServer",
    "make_server",
    "serve",
    "encode_arrays",
    "decode_arrays",
    "XpuWeightStager",
    "legacy_index_to_manifest",
    "PoolWeightSource",
    "install_pool_weights",
    "wrap_unet_transposed_forward",
    "build_meta_sdxl_model",
    "load_sdxl_unet_from_pool",
]
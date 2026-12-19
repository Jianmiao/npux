"""npux — Intel NPU 自建推理后端。

核心链路：
    IR(xml+weights) --VCL--> blob(ELF64) --Level Zero--> NPU
    全程不经过 openvino.dll 的 Core / plugin。
"""

from .vcl import Compiler, CompilerInfo, TensorSpec, VclError
from .zero import ArgInfo, Graph, Runtime, Tensor, ZeroError
from .targets import NpuTarget, list_targets, resolve_target, target_by_platform

__all__ = [
    "Compiler", "CompilerInfo", "TensorSpec", "VclError",
    "Runtime", "Graph", "Tensor", "ArgInfo", "ZeroError",
    "NpuTarget", "list_targets", "resolve_target", "target_by_platform",
    "Engine", "load", "Model", "LoadError", "detect_format",
]
__version__ = "0.7.0"


def __getattr__(name):
    # Engine/load 依赖 backends/formats 子包，延迟导入，避免 import npux 时拉起整棵依赖树
    if name == "Engine":
        from .engine import Engine

        return Engine
    if name in ("load", "Model", "LoadError", "detect_format"):
        from . import loader

        return getattr(loader, name)
    raise AttributeError(f"module 'npux' has no attribute {name!r}")

"""X5 通用 Torch 子模块包装器 / ComfyUI 节点。

把普通 ``torch.nn.Module``（例如图像后处理子块、自定义 attention block）包成
``TorchExportRunner`` 或 ``torch.compile(..., backend="npux")``，供 ComfyUI 工作流
或自定义节点调用。这里不导入/修改 SDXL 的 ``SDXLThinRuntime`` 路径。

两种使用方式：
1. Python 辅助函数（任意子模块、任意输入）::

       from npux_generic_torch import wrap_torch_submodule
       runner = wrap_torch_submodule(my_block.eval(), (torch.randn(1, 3, 64, 64),),
                                     method="export_runner", fallback_device="auto")
       out = runner.run(x)

2. ComfyUI 节点 ``NPUXGenericTorchRunner``：
   其它自定义节点/脚本先注册子模块与示例输入::

       from npux_generic_torch import register_torch_submodule
       register_torch_submodule("my_filter", MyFilter().eval(),
                                (torch.randn(1, 3, 64, 64),))

   然后在画布上使用「NPUX 通用 Torch 子模块」节点，输入 ``IMAGE``（NHWC），
   节点内部转成 NCHW 执行编译好的子模块，再转回 ComfyUI ``IMAGE`` 输出。
   所有 npux/torch 导入都延迟到调用时，插件加载不依赖 prestartup 共享池。
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
_MODULES: dict[str, tuple[Any, tuple]] = {}
_CACHE: dict[tuple, Any] = {}


def _ensure_npux_importable() -> None:
    try:
        import npux  # noqa: F401
        return
    except Exception:
        pass
    candidates = []
    cfg_path = os.path.join(_PLUGIN_DIR, "npux_config.json")
    try:
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            root = cfg.get("project_root")
            if root:
                candidates.append(root)
    except Exception:
        pass
    # 插件目录通常位于 <project_root>/comfy_plugin/ComfyUI-NPUX
    candidates.append(os.path.abspath(os.path.join(_PLUGIN_DIR, "..", "..")))
    for root in candidates:
        if root and root not in sys.path and os.path.isdir(root):
            sys.path.insert(0, root)
            try:
                import npux  # noqa: F401
                return
            except Exception:
                continue
    raise RuntimeError(
        "无法导入 npux；请把 npux 工程根加入 PYTHONPATH 或在 npux_config.json 配置 project_root"
    )


def register_torch_submodule(name: str, module: Any, example_inputs: tuple) -> None:
    """注册一个可在 ComfyUI 节点里按名字调用的普通 torch 子模块（推理态）。"""
    if not isinstance(example_inputs, (tuple, list)):
        example_inputs = (example_inputs,)
    module.eval()
    _MODULES[str(name)] = (module, tuple(example_inputs))
    # 同一名字重新注册时清掉旧编译缓存
    for k in [k for k in _CACHE if k[0] == str(name)]:
        _CACHE.pop(k, None)


def unregister_torch_submodule(name: str) -> None:
    _MODULES.pop(str(name), None)
    for k in [k for k in _CACHE if k[0] == str(name)]:
        _CACHE.pop(k, None)


def list_torch_submodules() -> list[str]:
    return sorted(_MODULES)


def wrap_torch_submodule(
    module: Any,
    example_inputs: tuple,
    *,
    method: str = "export_runner",
    fallback_device: str = "auto",
    **kwargs: Any,
):
    """把普通 torch 子模块包成 NPUX 可执行对象。

    method:
    - ``"export_runner"``：返回 ``TorchExportRunner``（显式稳定入口，支持动态 shape
      分桶、混合段执行与边界 staging；结果为 runner，用 ``runner.run(*inputs)``）。
    - ``"torch_compile"``：返回 ``torch.compile(module, backend="npux")`` 包装器，
       直接按原 forward 签名调用；失败时 backend 自动退回 eager。
    """
    _ensure_npux_importable()
    import torch

    if not isinstance(example_inputs, (tuple, list)):
        example_inputs = (example_inputs,)
    example_inputs = tuple(example_inputs)
    module.eval()
    if method == "export_runner":
        from npux.frontend.torch_export import TorchExportRunner

        return TorchExportRunner.from_module(
            module,
            example_inputs,
            fallback_device=fallback_device,
            compile_now=True,
            **kwargs,
        )
    if method == "torch_compile":
        from npux.frontend.torch_compile_backend import register_npux_backend

        register_npux_backend()
        opts = {}
        if fallback_device not in (None, "", "auto"):
            opts["fallback_device"] = fallback_device
        return torch.compile(module, backend="npux", options=opts or None)
    raise ValueError(f"未知 method: {method!r}（应为 export_runner 或 torch_compile）")


def run_submodule_handle(handle: Any, *inputs: Any):
    """执行 wrap_torch_submodule 的返回值（兼容 runner 与 torch.compile 包装器）。"""
    run = getattr(handle, "run", None)
    if callable(run) and hasattr(handle, "summary"):
        return run(*inputs)
    return handle(*inputs)


def handle_summary(handle: Any) -> dict:
    summary = getattr(handle, "summary", None)
    if callable(summary):
        return summary()
    try:
        from npux.frontend.torch_compile_backend import last_compile_summary

        return last_compile_summary() or {}
    except Exception:
        return {}


def clear_generic_cache() -> None:
    """关闭并清空已缓存的子模块 runner。"""
    for handle in list(_CACHE.values()):
        close = getattr(handle, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
    _CACHE.clear()


class NPUXGenericTorchRunner:
    """ComfyUI 通用节点：执行注册过的普通 torch 图像子模块。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "module_name": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "通过 npux_generic_torch.register_torch_submodule(name, module, example_inputs) 注册的名字",
                    },
                ),
                "fallback_device": (["auto", "cpu", "xpu"],),
                "method": (["export_runner", "torch_compile"],),
                "image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("IMAGE", "STATUS")
    FUNCTION = "run"
    CATEGORY = "NPUX"
    DESCRIPTION = (
        "把普通 torch 图像子模块（NCHW 输入输出）包成 TorchExportRunner 或 "
        "torch.compile(backend='npux') 执行；不依赖 ONNX/OpenVINO runtime。"
    )

    def run(self, module_name, fallback_device="auto", method="export_runner", image=None):
        _ensure_npux_importable()
        import torch

        name = str(module_name)
        if name not in _MODULES:
            raise RuntimeError(
                f"未注册的子模块 {name!r}；可用: {list_torch_submodules()}。"
                "先用 register_torch_submodule(name, module.eval(), (example,)) 注册。"
            )
        module, example_inputs = _MODULES[name]
        if image is None:
            raise RuntimeError("NPUXGenericTorchRunner 需要 IMAGE 输入")
        x = image.detach()
        if x.dim() != 4:
            raise RuntimeError(f"期望 ComfyUI IMAGE 为 4 维 BHWC，得到 {tuple(x.shape)}")
        x_nchw = x.permute(0, 3, 1, 2).contiguous()

        key = (name, id(module), method, fallback_device)
        handle = _CACHE.get(key)
        if handle is None:
            handle = wrap_torch_submodule(
                module,
                example_inputs,
                method=method,
                fallback_device=fallback_device,
            )
            _CACHE[key] = handle
        out = run_submodule_handle(handle, x_nchw)
        if isinstance(out, (tuple, list)):
            if not out:
                raise RuntimeError("子模块返回了空 tuple/list")
            out = out[0]
        if not isinstance(out, torch.Tensor):
            raise RuntimeError(f"子模块输出不是 Tensor: {type(out)}")
        if out.dim() != 4:
            raise RuntimeError(f"子模块输出应为 4 维 NCHW，得到 {tuple(out.shape)}")
        out_bhwc = out.detach().float().permute(0, 2, 3, 1).contiguous().cpu()
        info = handle_summary(handle)
        status = json.dumps(
            {
                "module": name,
                "method": method,
                "device": info.get("device"),
                "npu_nodes": info.get("npu_nodes"),
                "fallback_nodes": info.get("fallback_nodes"),
                "degraded": info.get("degraded"),
                "disk_weight_bytes_written": info.get("disk_weight_bytes_written", 0),
            },
            ensure_ascii=False,
        )
        return (out_bhwc, status)


__all__ = [
    "register_torch_submodule",
    "unregister_torch_submodule",
    "list_torch_submodules",
    "wrap_torch_submodule",
    "run_submodule_handle",
    "handle_summary",
    "clear_generic_cache",
    "NPUXGenericTorchRunner",
]
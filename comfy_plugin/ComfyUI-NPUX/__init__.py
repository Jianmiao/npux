"""ComfyUI-NPUX：让 ComfyUI 界面控制 SDXL 采样是否启用 NPU / 是否 NPU+GPU 并行。

启动时由 ``prestartup_script.py`` 在 torch.xpu 初始化之前预建共享 DRAM 权重池；
本文件只注册自定义节点。
"""
import os
import sys

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

from npux_plugin_nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
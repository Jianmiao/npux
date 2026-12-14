"""兼容层：embedding 读取已搬到 npuforge/decoders/qwen35/embed.py。

模块级别名，所以 `bf16_embed.MODEL = ...` 这类老写法仍然作用在真模块上。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from npuforge.decoders.qwen35 import embed as _real  # noqa: E402

sys.modules[__name__] = _real
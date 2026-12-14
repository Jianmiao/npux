"""兼容层：真正的构造器已搬到 npuforge/decoders/qwen35/graphs.py，这里只做模块别名转发。

保留 `import build_decode_graphs` / `from build_decode_graphs import DEC, build_prefix_dec`
这类老用法，避免 bench/ 下二十来个脚本同时改。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from npuforge.decoders.qwen35 import graphs as _real  # noqa: E402

sys.modules[__name__] = _real
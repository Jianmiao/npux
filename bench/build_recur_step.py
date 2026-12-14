"""兼容层：递推图构造器已搬到 npuforge/decoders/qwen35/recur.py。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from npuforge.decoders.qwen35 import recur as _real  # noqa: E402

sys.modules[__name__] = _real
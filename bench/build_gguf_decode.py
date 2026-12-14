"""兼容层：GGUF 派生已搬到 npuforge/decoders/qwen35（build_gguf）。

    python bench/build_gguf_decode.py --out DIR [--gguf X.gguf] [--keep k1,k2]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from npuforge.decoders.qwen35 import build_gguf  # noqa: E402
from npuforge.decoders.qwen35.graphs import DEC  # noqa: E402

GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DEC, "gguf"))
    ap.add_argument("--gguf", default=GGUF)
    ap.add_argument("--src", default=DEC, help="模板图目录")
    ap.add_argument("--kv", type=int, default=32)
    ap.add_argument("--keep", default=None,
                    help="逗号分隔的 GGUF 键，这些不注入、保留模板原值（默认见 gguf_weights.KEEP_DEFAULT）")
    a = ap.parse_args()
    keep = None if a.keep is None else {k for k in a.keep.split(",") if k}
    build_gguf(a.out, a.gguf, keep=keep, src=a.src, kv=a.kv)


if __name__ == "__main__":
    main()
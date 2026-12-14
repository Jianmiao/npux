"""兼容层：int8 量化已搬到 npuforge/decoders/qwen35/quantize.py。

    python bench/build_int8_decode.py --layers all --kv 32 [--outdir DIR]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from npuforge.decoders.qwen35 import FULL, LINEAR, build_i8  # noqa: E402,F401
from npuforge.decoders.qwen35.graphs import DEC  # noqa: E402,F401
from npuforge.decoders.qwen35.quantize import quantize  # noqa: E402,F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="all")
    ap.add_argument("--kv", type=int, default=32)
    ap.add_argument("--outdir", default=DEC)
    a = ap.parse_args()
    d, dt = build_i8(a.outdir, a.layers, a.kv)
    print(f"int8 图在 {d}，用时 {dt:.0f}s")


if __name__ == "__main__":
    main()
"""兼容层：构造器已搬到 npuforge/decoders/qwen35/，这里只转发并保留原 CLI。

    python bench/build_all_decode.py --layers all --kv 32 [--outdir DIR]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from npuforge.decoders.qwen35 import FULL, LINEAR, build_all  # noqa: E402,F401
from npuforge.decoders.qwen35.graphs import DEC, OUT  # noqa: E402,F401
from npuforge.decoders.qwen35.norm_init import (  # noqa: E402,F401
    norm_weight_from_recur, set_norm_weight)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="all")
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--kv", type=int, default=32)
    ap.add_argument("--outdir", default=DEC)
    a = ap.parse_args()
    outdir, dt = build_all(a.outdir, a.layers, a.seq, a.kv)
    print(f"共 {outdir}，用时 {dt:.0f}s")


if __name__ == "__main__":
    main()
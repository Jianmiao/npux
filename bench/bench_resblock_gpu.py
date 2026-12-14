"""GPU 侧真实 ResBlock 的耗时基线（和 NPU 对拍用同形状）。

    python bench/bench_resblock_gpu.py --sizes 64,128 --device xpu
"""
import argparse
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "E:/Intel NPU推理后端自建")
sys.path.insert(0, "E:/Intel NPU推理后端自建/bench")

from probe_unet_npu import load_block   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="64,128")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--ch", type=int, default=320)
    args = ap.parse_args()

    dev = args.device if (args.device != "xpu" or torch.xpu.is_available()) else "cpu"
    m = load_block(1, args.ch, args.ch).to(dev)
    for s in (int(v) for v in args.sizes.split(",")):
        x = torch.randn(1, args.ch, s, s, device=dev)
        emb = torch.randn(1, 1280, device=dev) * 2
        with torch.no_grad():
            for _ in range(3):
                m(x, emb)
            if dev == "xpu":
                torch.xpu.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                m(x, emb)
            if dev == "xpu":
                torch.xpu.synchronize()
            ms = (time.perf_counter() - t0) / 10 * 1000
        flops = 2 * args.ch * args.ch * 9 * s * s * 2 / 1e9
        print(f"  {s}x{s}  {ms:7.2f} ms  {flops/(ms/1000):6.2f} GFLOPS")


if __name__ == "__main__":
    main()
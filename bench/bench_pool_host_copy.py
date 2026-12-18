"""测量 zeMemAllocHost 池 vs 普通 DRAM 到 XPU 的拷贝带宽。"""
from __future__ import annotations

import sys
import time

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)

import numpy as np
import torch
from npux import zero


def bench(fn, n=3):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        if torch.xpu.is_available():
            torch.xpu.synchronize()
        ts.append(time.perf_counter() - t0)
    return min(ts), sum(ts) / len(ts)


def main():
    rt = zero.Runtime()
    print("torch.xpu available:", torch.xpu.is_available())
    N = 256 * 1024 * 1024
    pool = zero.Tensor(rt, (N,), np.uint8)
    pool.array[:] = np.arange(256, dtype=np.uint8).repeat(N // 256)
    print("pool ptr", hex(pool.ptr.value))

    ram = np.ones(N, dtype=np.uint8) * 7
    ram_f16 = np.ones(N // 2, dtype=np.float16)
    pool_f16 = pool.array.view(np.float16)
    scratch = torch.empty(N // 2, dtype=torch.float16, device="xpu")

    # CPU memcpy: pool -> ram
    m = 64 * 1024 * 1024
    ram_dst = np.empty(m, dtype=np.uint8)
    t = bench(lambda: np.copyto(ram_dst, pool.array[:m]), n=5)
    print(f"CPU copy pool->ram {m/1e6:.0f}MB: {t[0]*1e3:.1f}ms = {m/t[0]/1e9:.2f} GB/s")
    t = bench(lambda: np.copyto(ram_dst, ram[:m]), n=5)
    print(f"CPU copy ram->ram  {m/1e6:.0f}MB: {t[0]*1e3:.1f}ms = {m/t[0]/1e9:.2f} GB/s")

    # XPU copy: ram f16 -> xpu scratch (blocking)
    t = bench(lambda: scratch.copy_(torch.from_numpy(ram_f16)), n=5)
    print(f"XPU copy ram->xpu  {N/1e6:.0f}MB: {t[0]*1e3:.1f}ms = {N/t[0]/1e9:.2f} GB/s")
    # pool f16 -> xpu scratch
    t = bench(lambda: scratch.copy_(torch.from_numpy(pool_f16)), n=5)
    print(f"XPU copy pool->xpu {N/1e6:.0f}MB: {t[0]*1e3:.1f}ms = {N/t[0]/1e9:.2f} GB/s")
    # chunked 32MB from pool
    ch = 16 * 1024 * 1024  # elems f16 = 32MB
    s = torch.empty(ch, dtype=torch.float16, device="xpu")
    for label, src in (("ram", ram_f16), ("pool", pool_f16)):
        def f():
            for i in range(0, ch * 4, ch):
                s.copy_(torch.from_numpy(src[i:i + ch]))
        t = bench(f, n=5)
        print(f"XPU chunked32MB {label}->xpu {ch*4*2/1e6:.0f}MB: {t[0]*1e3:.1f}ms = {ch*4*2/t[0]/1e9:.2f} GB/s")
    # pool -> xpu using .to()
    t = bench(lambda: torch.from_numpy(pool_f16).to("xpu"), n=3)
    print(f"XPU .to pool->xpu {N/1e6:.0f}MB: {t[0]*1e3:.1f}ms = {N/t[0]/1e9:.2f} GB/s")
    # read one byte per page latency proxy
    t0 = time.perf_counter()
    ssum = int(pool.array[::4096].sum(dtype=np.uint64))
    print("strided sum 64k pages:", time.perf_counter() - t0, ssum)


if __name__ == "__main__":
    main()
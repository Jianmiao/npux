"""Arc 上 bf16 到底有没有算力：GEMM / 卷积 / 边界换算三组测量。

回答"给 NPU+GPU 并行做 bf16 算子值不值"这个问题里 GPU 那一半。

    python bench/bench_bf16_gpu.py
"""
import time

import torch
import torch.nn.functional as F


def bench(fn, warm=3, rep=10):
    for _ in range(warm):
        fn()
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    torch.xpu.synchronize()
    return (time.perf_counter() - t0) / rep


def main():
    dev = "xpu" if torch.xpu.is_available() else "cpu"
    print(f"device={dev}  {torch.xpu.get_device_name(0) if dev == 'xpu' else ''}\n")

    # --- 1. GEMM 吞吐 ---
    M = N = K = 4096
    flops = 2 * M * N * K
    print(f"=== GEMM {M}x{K} @ {K}x{N} ===")
    res = {}
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        a = torch.randn(M, K, device=dev, dtype=dt)
        b = torch.randn(K, N, device=dev, dtype=dt)
        t = bench(lambda: a @ b)
        tf = flops / t / 1e12
        res[str(dt).split(".")[-1]] = tf
        print(f"  {str(dt).split('.')[-1]:<9} {t*1000:7.2f} ms  {tf:6.2f} TFLOPS")
    print(f"  bf16 / fp16 = {res['bfloat16']/res['float16']:.2f}×  "
          f"bf16 / fp32 = {res['bfloat16']/res['float32']:.2f}×")

    # --- 2. 卷积吞吐（SDXL 里真正吃算力的形状） ---
    print("\n=== conv2d 256 通道 64x64 ===")
    x = torch.randn(1, 256, 64, 64, device=dev, dtype=torch.float32)
    w = torch.randn(256, 256, 3, 3, device=dev, dtype=torch.float32)
    cf = 2 * 256 * 256 * 3 * 3 * 62 * 62
    cres = {}
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        xx, ww = x.to(dt), w.to(dt)
        t = bench(lambda: F.conv2d(xx, ww, padding=1))
        cres[str(dt).split(".")[-1]] = cf / t / 1e12
        print(f"  {str(dt).split('.')[-1]:<9} {t*1000:7.2f} ms  {cf/t/1e12:6.2f} TFLOPS")
    print(f"  bf16 / fp16 = {cres['bfloat16']/cres['float16']:.2f}×")

    # --- 3. 边界换算：bf16 <-> f16 <-> 2^k 缩放的真实开销 ---
    print("\n=== 边界换算（UNet 特征图尺寸） ===")
    for shape in [(1, 4, 135, 240), (1, 320, 128, 128), (1, 1280, 32, 32)]:
        n = 1
        for s in shape:
            n *= s
        a = torch.randn(*shape, device=dev, dtype=torch.bfloat16)
        t = bench(lambda: a.to(torch.float16), rep=50)
        t2 = bench(lambda: a.mul(0.5).to(torch.float16), rep=50)
        print(f"  {str(shape):<22} {n*2/1024/1024:6.1f} MB  cast {t*1000:6.2f} ms  "
              f"缩放+cast {t2*1000:6.2f} ms")


if __name__ == "__main__":
    main()
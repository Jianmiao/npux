"""S7-6 前置：Arc iGPU 的 fp16 能力与峰值探测。

要回答两件事：
1. 设备支持哪些 fp16 扩展（cl_khr_fp16 决定了能不能写 half kernel）
2. fp16 峰值算力是多少 —— 若与 fp32 同（3.5 TFLOPS）则 fp16 只省带宽，
   若翻倍（7 TFLOPS）才值得用 half + 打包乘加
"""
import ctypes
import json
import statistics
import sys
import time
from ctypes import c_size_t, c_uint32, byref, create_string_buffer

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL

CL_DEVICE_EXTENSIONS = 0x1030
CL_DEVICE_NAME = 0x102B

FP16_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// fp16 峰值：每线程做 ITER 次 half 乘加（用 half2 语义靠编译器打包）
__kernel void fma_h(__global half* __restrict__ a, __global half* __restrict__ b,
                    __global half* __restrict__ c, const int iters)
{
    half acc = a[get_global_id(0)];
    half x = b[get_global_id(0)];
    half y = c[get_global_id(0)];
    for (int i = 0; i < iters; i++) {
        acc = mad(acc, x, y);
        x = mad(x, y, acc);
    }
    c[get_global_id(0)] = acc + x;
}

__kernel void gemm_h(const int M, const int N, const int K,
                     __global const half* __restrict__ A, __global const half* __restrict__ B,
                     __global float* __restrict__ C)
{
    const int row = get_global_id(0);
    const int col = get_global_id(1);
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += (float)A[row * K + k] * (float)B[k * N + col];
    C[row * N + col] = acc;
}

__kernel void gemm_h2(const int M, const int N, const int K,
                      __global const half* __restrict__ A, __global const half* __restrict__ B,
                      __global float* __restrict__ C)
{
    // half2 打包：一次取两个 k，用 half2 乘加
    const int row = get_global_id(0);
    const int col = get_global_id(1);
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k += 2) {
        float2 af = vload_half2(0, A + row * K + k);
        float2 bf = vload_half2(0, B + k * N + col);


        acc += af.x * bf.x + af.y * bf.y;
    }
    C[row * N + col] = acc;
}
"""


def main():
    cl = CL()
    out = create_string_buffer(8192)
    got = c_size_t(0)
    dev = cl.dev_arr[0]
    cl.clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, 8192, out, byref(got))
    exts = out.value.decode()
    cl.clGetDeviceInfo(dev, CL_DEVICE_NAME, 8192, out, byref(got))
    name = out.value.decode()
    fp16 = "cl_khr_fp16" in exts
    print(f"device: {name}")
    print(f"cl_khr_fp16: {fp16}")
    print("extensions:", " ".join(sorted(exts.split()))[:600])

    res = {"device": name, "fp16_ext": fp16,
           "extensions": sorted(exts.split())}
    if not fp16:
        print("不支持 fp16，fp16 路径不可行")
    else:
        n = 256 * 1024
        rng = np.random.RandomState(0)
        a = cl.buffer(rng.rand(n).astype(np.float16))
        b = cl.buffer(rng.rand(n).astype(np.float16))
        c = cl.buffer(rng.rand(n).astype(np.float16))
        p = cl.program(FP16_SRC)
        iters = 4096
        # 预热
        p("fma_h", [a, b, c, 256], (n,), (256,))
        cl.finish()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            p("fma_h", [a, b, c, iters], (n,), (256,))
            cl.finish()
            ts.append((time.perf_counter() - t0) * 1e6)
        us = statistics.median(ts)
        tflops = 2.0 * n * iters / (us * 1e-6) / 1e12
        print(f"fp16 FMA 峰值: {tflops:.2f} TFLOPS  ({us:.0f} us)")
        res["fp16_fma_tflops"] = round(tflops, 2)

        # fp16 GEMM 实算（非打包 vs 打包）
        for tag, kern in (("scalar", "gemm_h"), ("half2", "gemm_h2")):
            M, N_, K = 256, 768, 768
            A = cl.buffer(rng.randn(M, K).astype(np.float16))
            B = cl.buffer(rng.randn(K, N_).astype(np.float16))
            C = cl.buffer(nbytes=M * N_ * 4, shape=(M, N_))
            p(kern, [M, N_, K, A, B, C], (M, N_), None)
            cl.finish()
            ts = []
            for _ in range(5):
                t0 = time.perf_counter()
                p(kern, [M, N_, K, A, B, C], (M, N_), None)
                cl.finish()
                ts.append((time.perf_counter() - t0) * 1e6)
            us = statistics.median(ts)
            tf = 2.0 * M * N_ * K / (us * 1e-6) / 1e12
            print(f"fp16 GEMM[{tag}] {M}x{N_}x{K}: {us:.0f} us  {tf:.3f} TFLOPS")
            res[f"gemm_{tag}_us"] = round(us, 1)
            res[f"gemm_{tag}_tflops"] = round(tf, 3)
            for t in (A, B, C):
                t.release()

    with open(r"bench\s7_fp16_probe.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

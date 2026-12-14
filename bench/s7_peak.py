"""S7 硬件上限：自建 CL 通道下这块 Arc iGPU 到底能跑多少 TFLOPS / GB/s。

GEMM 三种写法都落在 0.03-0.25 TFLOPS，比 MTL iGPU 的理论值低两个量级。
不先量出真实上限，后面所有「快/慢」的判断都没有参照系。
"""
import json
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.cl import CL

rep = {}
cl = CL()
rep["device"] = f"{cl.platform_name} / {cl.device_name}"
print("CL:", rep["device"])

FMA = r"""
__kernel void fma_bench(__global float* out, const float seed, const int iters)
{
    const int gid = get_global_id(0);
    float a = seed + (float)gid * 1e-7f;
    float b = seed * 1.0000001f;
    float c = a;
    #pragma unroll 8
    for (int i = 0; i < iters; ++i) c = fma(a, b, c);
    out[gid] = c;
}
"""

COPY = r"""
__kernel void copy_bench(__global const float4* src, __global float4* dst)
{
    const int gid = get_global_id(0);
    dst[gid] = src[gid];
}
"""

prog = cl.program(FMA)
nthreads = 1 << 18          # 262144
iters = 4096
obuf = cl.buffer(nbytes=nthreads * 4, shape=(nthreads,))
prog("fma_bench", [obuf, 1.0001, iters], (nthreads,), (256,))
cl.finish()
ts = []
for _ in range(5):
    t0 = time.perf_counter()
    prog("fma_bench", [obuf, 1.0001, iters], (nthreads,), (256,))
    cl.finish()
    ts.append(time.perf_counter() - t0)
ts.sort()
sec = ts[len(ts) // 2]
flops = 2.0 * nthreads * iters
rep["fma_tflops"] = round(flops / sec / 1e12, 3)
print(f"FMA 上限: {rep['fma_tflops']:6.2f} TFLOPS   ({sec * 1e3:.1f} ms / {nthreads} threads x {iters})")

prog2 = cl.program(COPY)
nbytes = 256 << 20          # 256MB 单程
n4 = nbytes // 16
sbuf = cl.buffer(nbytes=nbytes, shape=(n4 * 4,))
dbuf = cl.buffer(nbytes=nbytes, shape=(n4 * 4,))
data = np.zeros(nbytes // 4, np.float32)
sbuf.write(data)
prog2("copy_bench", [sbuf, dbuf], (n4,), (256,))
cl.finish()
ts = []
for _ in range(5):
    t0 = time.perf_counter()
    prog2("copy_bench", [sbuf, dbuf], (n4,), (256,))
    cl.finish()
    ts.append(time.perf_counter() - t0)
ts.sort()
sec = ts[len(ts) // 2]
rep["copy_gbps"] = round(2.0 * nbytes / sec / 1e9, 1)
print(f"拷贝带宽: {rep['copy_gbps']:6.1f} GB/s  (读+写 {2 * nbytes >> 20} MB, {sec * 1e3:.1f} ms)")

# 空 kernel 的固定开销
NOOP = r"""
__kernel void noop(__global float* out) { const int g = get_global_id(0); if (g < 0) out[g] = 0.0f; }
"""
prog3 = cl.program(NOOP)
prog3("noop", [obuf], (256,), (256,))
cl.finish()
ts = []
for _ in range(20):
    t0 = time.perf_counter()
    prog3("noop", [obuf], (256,), (256,))
    cl.finish()
    ts.append(time.perf_counter() - t0)
ts.sort()
rep["launch_us"] = round(ts[len(ts) // 2] * 1e6, 1)
print(f"单次 launch+finish 固定开销: {rep['launch_us']:.1f} us")
json.dump(rep, open(r"E:\Intel NPU推理后端自建\bench\s7_peak.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved -> bench/s7_peak.json")

cl.release()

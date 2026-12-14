"""S7 隔离：barrier / local memory 在这块 iGPU + 本驱动上的真实代价。

阻塞式 GEMM 在 24-512 个 work-group 下都只有 0.04-0.09 TFLOPS，
但微基准的纯 FMA 能到 3.50 TFLOPS、带宽 76.6 GB/s，两者对不上。
剩下的可疑项只有 __local 与 barrier。
"""
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.cl import CL

BAR = r"""
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void bar_bench(__global float* out, const int iters)
{
    __local float s[64];
    const int lid = get_local_id(0);
    for (int i = 0; i < iters; ++i) {
        s[lid & 63] = (float)i;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out[0] = s[0];
}
"""

NOBAR = r"""
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void bar_bench(__global float* out, const int iters)
{
    __local float s[64];
    const int lid = get_local_id(0);
    for (int i = 0; i < iters; ++i) {
        s[lid & 63] = (float)i;
        mem_fence(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out[0] = s[0];
}
"""

cl = CL()
print("CL:", cl.platform_name, "/", cl.device_name)

import ctypes
from ctypes import byref, c_size_t

CL_DEVICE_LOCAL_MEM_TYPE = 0x1022
CL_DEVICE_LOCAL_MEM_SIZE = 0x1023
CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C
for label, param, cty in (("LOCAL_MEM_TYPE", CL_DEVICE_LOCAL_MEM_TYPE, ctypes.c_uint32),
                          ("LOCAL_MEM_SIZE", CL_DEVICE_LOCAL_MEM_SIZE, ctypes.c_uint64),
                          ("COMPUTE_UNITS", CL_DEVICE_MAX_COMPUTE_UNITS, ctypes.c_uint32),
                          ("MAX_CLOCK_MHz", CL_DEVICE_MAX_CLOCK_FREQUENCY, ctypes.c_uint32)):
    v = cty(0)
    n = c_size_t(0)
    st = cl.clGetDeviceInfo(cl.dev_arr[0], param, ctypes.sizeof(v), byref(v), byref(n))
    print(f"  {label} = {v.value if st == 0 else 'err' + str(st)}")

obuf = cl.buffer(nbytes=64, shape=(16,))
for tag, src in (("barrier", BAR), ("mem_fence", NOBAR)):
    prog = cl.program(src)
    for ngrp in (24, 128):
        for iters in (96,):
            prog("bar_bench", [obuf, iters], (ngrp * 256,), (256,))
            cl.finish()
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                prog("bar_bench", [obuf, iters], (ngrp * 256,), (256,))
                cl.finish()
                ts.append((time.perf_counter() - t0) * 1e6)
            ts.sort()
            print(f"  {tag:10s} groups={ngrp:4d} iters={iters}: {ts[len(ts)//2]:9.1f} us"
                  f"  -> 每次 {ts[len(ts)//2] / iters:.2f} us")
cl.release()

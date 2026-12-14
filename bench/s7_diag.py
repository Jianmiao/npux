"""S7 诊断：查 kernel 的私有内存/local 用量，判断 v3 变慢是不是 spilling。"""
import ctypes
import sys
import time
from ctypes import POINTER, byref, c_size_t, c_void_p

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.cl import CL
from npuforge.cl import kernels as K

CL_KERNEL_WORK_GROUP_SIZE = 0x11B0
CL_KERNEL_LOCAL_MEM_SIZE = 0x11B2
CL_KERNEL_PRIVATE_MEM_SIZE = 0x11B3

cl = CL()
print("CL:", cl.platform_name, "/", cl.device_name)
cl.clGetKernelWorkGroupInfo = cl.lib.clGetKernelWorkGroupInfo
cl.clGetKernelWorkGroupInfo.argtypes = [c_void_p, c_void_p, ctypes.c_uint32,
                                        c_size_t, c_void_p, POINTER(c_size_t)]
cl.clGetKernelWorkGroupInfo.restype = ctypes.c_int32


def kinfo(prog, name):
    k = prog.kernel(name)
    out = {}
    for label, param, typ in (("wg", CL_KERNEL_WORK_GROUP_SIZE, c_size_t),
                              ("local", CL_KERNEL_LOCAL_MEM_SIZE, ctypes.c_uint64),
                              ("priv", CL_KERNEL_PRIVATE_MEM_SIZE, ctypes.c_uint64)):
        v = typ(0)
        n = c_size_t(0)
        st = cl.clGetKernelWorkGroupInfo(k, cl.dev_arr[0], param, ctypes.sizeof(v),
                                         byref(v), byref(n))
        out[label] = v.value if st == 0 else f"err{st}"
    return out


M, Nn, Kk = 128, 768, 3072
rng = np.random.default_rng(1)
A = (rng.standard_normal((M, Kk)) * 0.1).astype(np.float32)
B = (rng.standard_normal((Kk, Nn)) * 0.1).astype(np.float32)
ref = A @ B

V1 = r"""
#define TS 16
__kernel void gemm(const int M, const int N, const int K,
                   __global const float* A, __global const float* B, __global float* C)
{
    __local float As[TS][TS];
    __local float Bs[TS][TS];
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int gx = get_global_id(0), gy = get_global_id(1);
    float acc = 0.0f;
    const int nt = (K + TS - 1) / TS;
    for (int t = 0; t < nt; ++t) {
        const int k0 = t * TS;
        const int ka = k0 + lx, kb = k0 + ly;
        As[ly][lx] = (gy < M && ka < K) ? A[gy * K + ka] : 0.0f;
        Bs[ly][lx] = (kb < K && gx < N) ? B[kb * N + gx] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = 0; i < TS; ++i) acc += As[ly][i] * Bs[i][lx];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (gy < M && gx < N) C[gy * N + gx] = acc;
}
"""

V3 = r"""
#define TS 16
#define TM 4
#define TN 8
#define BK 16
__kernel void gemm(const int M, const int N, const int K,
                   __global const float* __restrict__ A,
                   __global const float* __restrict__ B,
                   __global float* __restrict__ C)
{
    __local float As[BK][TS * TM];
    __local float Bs[BK][TS * TN];
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int tid = ly * TS + lx, nth = TS * TS;
    const int row0 = get_group_id(1) * (TS * TM);
    const int col0 = get_group_id(0) * (TS * TN);
    float4 a0[TM], a1[TM];
    #pragma unroll
    for (int i = 0; i < TM; ++i) { a0[i] = (float4)(0.0f); a1[i] = (float4)(0.0f); }
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int t = tid; t < BK * TS * TM; t += nth) {
            const int kr = t / (TS * TM), c = t - kr * (TS * TM), gr = row0 + c;
            As[kr][c] = (gr < M && k0 + kr < K) ? A[(long)gr * K + k0 + kr] : 0.0f;
        }
        for (int t = tid; t < BK * TS * TN; t += nth) {
            const int kr = t / (TS * TN), c = t - kr * (TS * TN), gc = col0 + c;
            Bs[kr][c] = (k0 + kr < K && gc < N) ? B[(long)(k0 + kr) * N + gc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float af[TM];
            #pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = As[k][ly * TM + i];
            const float4 b0 = vload4(0, &Bs[k][lx * TN]);
            const float4 b1 = vload4(0, &Bs[k][lx * TN + 4]);
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                a0[i] = fma((float4)(af[i]), b0, a0[i]);
                a1[i] = fma((float4)(af[i]), b1, a1[i]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = row0 + ly * TM + i;
        if (gr >= M) continue;
        const int gc = col0 + lx * TN;
        if (gc + 7 < N) {
            vstore4(a0[i], 0, &C[(long)gr * N + gc]);
            vstore4(a1[i], 0, &C[(long)gr * N + gc + 4]);
        }
    }
}
"""

# 朴素版：一 work-item 一输出，权重转置后连续读（BT[N,K]）
NAIVE_T = r"""
__kernel void gemm_bt(const int M, const int N, const int K,
                      __global const float* __restrict__ A,   // [M,K]
                      __global const float* __restrict__ BT,  // [N,K]
                      __global float* __restrict__ C)         // [M,N]
{
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (col >= N || row >= M) return;
    const __global float* a = A + (long)row * K;
    const __global float* bt = BT + (long)col * K;
    float s = 0.0f;
    for (int k = 0; k < K; ++k) s = fma(a[k], bt[k], s);
    C[(long)row * N + col] = s;
}
"""

BT = np.ascontiguousarray(B.T)

for tag, src, name in (("v1 16x16 单输出", V1, "gemm"),
                       ("v3 4x8 float4", V3, "gemm"),
                       ("naive-BT", NAIVE_T, "gemm_bt")):
    try:
        prog = cl.program(src)
    except Exception as e:
        print(f"{tag}: 编译失败 {str(e)[:300]}")
        continue
    info = kinfo(prog, name)
    print(f"{tag}: wg_max={info['wg']} local={info['local']} priv={info['priv']}")
    bbuf = cl.buffer(B if "BT" not in tag else BT)
    cbuf = cl.buffer(nbytes=M * Nn * 4, shape=(M, Nn))
    try:
        if "BT" in tag:
            gsz, lsz = (Nn, M), None
        elif tag.startswith("v1"):
            gsz, lsz = (K._round(Nn, 16), K._round(M, 16)), (16, 16)
        else:
            gsz, lsz = (K._round(Nn, 128), K._round(M, 128)), (16, 16)
        abuf = cl.buffer(A)
        for _ in range(5):
            prog(name, [M, Nn, Kk, abuf, bbuf, cbuf], gsz, lsz)
        cl.finish()
        err = float(np.abs(cbuf.read() - ref).max())
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            prog(name, [M, Nn, Kk, abuf, bbuf, cbuf], gsz, lsz)
            cl.finish()
            ts.append((time.perf_counter() - t0) * 1e6)
        ts.sort()
        us = ts[len(ts) // 2]
        print(f"   -> {us:8.1f} us  {2.0 * M * Nn * Kk / (us * 1e-6) / 1e12:5.2f} TFLOPS  max_abs={err:.2e}")
    except Exception as e:
        print(f"   -> 失败 {type(e).__name__}: {str(e)[:150]}")
    bbuf.release()
    cbuf.release()

cl.release()

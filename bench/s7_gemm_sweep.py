"""S7 GEMM 扫参：以 work-group 数量为主轴。

实测上限 3.50 TFLOPS / 76.6 GB/s。bert-fc 128x768x3072 算 604 MFLOP、权重 9.4MB，
理论上限约 200us。v1（单输出）2.4ms 是带宽受限（B 被 8 个行块重读），
v3（128x128 块）16.8ms 是只有 24 个 work-group、占用率 21%。
这里按块大小扫，看 work-group 数量是不是真瓶颈。
"""
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.cl import CL

TMPL = r"""
#define TS %(TS)d
#define TM %(TM)d
#define TN %(TN)d
#define BK %(BK)d
#define N4 (TN / 4)

__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void gemm(const int M, const int N, const int K,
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

    float4 acc[TM][N4];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < N4; ++j) acc[i][j] = (float4)(0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll 4
        for (int t = tid; t < BK * TS * TM; t += nth) {
            const int kr = t / (TS * TM), c = t - kr * (TS * TM), gr = row0 + c;
            As[kr][c] = (gr < M && k0 + kr < K) ? A[(long)gr * K + k0 + kr] : 0.0f;
        }
        #pragma unroll 4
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
            #pragma unroll
            for (int j = 0; j < N4; ++j) {
                const float4 b = vload4(0, &Bs[k][lx * TN + 4 * j]);
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    acc[i][j] = fma((float4)(af[i]), b, acc[i][j]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = row0 + ly * TM + i;
        if (gr >= M) continue;
        const int gc = col0 + lx * TN;
        #pragma unroll
        for (int j = 0; j < N4; ++j) {
            if (gc + 4 * j + 3 < N) vstore4(acc[i][j], 0, &C[(long)gr * N + gc + 4 * j]);
            else {
                float tmp[4];
                vstore4(acc[i][j], 0, tmp);
                for (int q = 0; q < 4; ++q)
                    if (gc + 4 * j + q < N) C[(long)gr * N + gc + 4 * j + q] = tmp[q];
            }
        }
    }
}
"""

CONFIGS = [
    (16, 4, 4, 16),   # 64x64 块
    (16, 2, 4, 32),   # 32x64 块
    (16, 8, 4, 16),   # 128x64 块
    (16, 2, 8, 32),   # 32x128 块
    (8, 4, 4, 16),    # 32x32 块
    (16, 4, 8, 16),   # 64x128 块
]
SHAPES = [("bert-fc", 128, 768, 3072), ("big", 512, 1024, 1024)]

cl = CL()
print("CL:", cl.platform_name, "/", cl.device_name)
rng = np.random.default_rng(1)

for tag, M, Nn, Kk in SHAPES:
    A = (rng.standard_normal((M, Kk)) * 0.1).astype(np.float32)
    B = (rng.standard_normal((Kk, Nn)) * 0.1).astype(np.float32)
    ref = A @ B
    print(f"\n== {tag} {M}x{Nn}x{Kk}  上限 {2.0 * M * Nn * Kk / 3.5e12 * 1e6:.0f} us ==")
    abuf = cl.buffer(A)
    bbuf = cl.buffer(B)
    cbuf = cl.buffer(nbytes=M * Nn * 4, shape=(M, Nn))
    for TS, TM, TN, BK in CONFIGS:
        ngrp = ((Nn + TS * TN - 1) // (TS * TN)) * ((M + TS * TM - 1) // (TS * TM))
        nblk_x = (Nn + TS * TN - 1) // (TS * TN)
        nblk_y = (M + TS * TM - 1) // (TS * TM)
        ngrp = nblk_x * nblk_y
        try:
            prog = cl.program(TMPL % {"TS": TS, "TM": TM, "TN": TN, "BK": BK})
        except Exception as e:
            print(f"  {TS}x{TM}x{TN}/{BK}: 编译失败 {str(e)[:120]}")
            continue
        gsz = (nblk_x * TS, nblk_y * TS)
        try:
            for _ in range(5):
                prog("gemm", [M, Nn, Kk, abuf, bbuf, cbuf], gsz, (TS, TS))
            cl.finish()
            err = float(np.abs(cbuf.read() - ref).max())
            ts = []
            for _ in range(15):
                t0 = time.perf_counter()
                prog("gemm", [M, Nn, Kk, abuf, bbuf, cbuf], gsz, (TS, TS))
                cl.finish()
                ts.append((time.perf_counter() - t0) * 1e6)
            ts.sort()
            us = ts[len(ts) // 2]
            tf = 2.0 * M * Nn * Kk / (us * 1e-6) / 1e12
            print(f"  TS={TS} TM={TM} TN={TN} BK={BK}: 块 {TS*TM}x{TS*TN} 组数={ngrp:4d}"
                  f" {us:8.1f} us  {tf:5.2f} TFLOPS  err={err:.2e}")
        except Exception as e:
            print(f"  TS={TS} TM={TM} TN={TN} BK={BK}: 运行失败 {type(e).__name__} {str(e)[:100]}")
    abuf.release()
    bbuf.release()
    cbuf.release()

cl.release()

"""S7-11：outer-product 寄存器分块 GEMM（gemm_o）单形状扫参。

对照 GEMMH_SRC 的问题：
  1. 旧内核 `__local half4 Bs[BK/4][COLS/4]` 声明少 4 倍，写读都越界，
     TN=4 靠局部内存布局侥幸正确，TN=8 直接算错（cos 0.707）。
  2. 每 k4 步只有 TM+4 次载入换 TM*N4*4 次 FMA，load:FMA 最多 1:4，
     但 a/b 都要 convert，实际卡在指令吞吐。
新内核：As/Bs 直接存 float（转换只做一次），TM×TN 累加器，load:FMA 到 1:4。
"""
import json
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL

SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define TS @TS@
#define TM @TM@
#define TN @TN@
#define N4 (TN / 4)
#define BK 16
#define ROWS (TS * TM)
#define COLS (TS * TN)

__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void gemm_o(const int M, const int N, const int K,
            const int kbeg, const int kend,
            __global const half* __restrict__ A,
            __global const half* __restrict__ B,
            __global float* __restrict__ C,
            const int cbase)
{
    __local float As[ROWS][BK];
    __local float Bs[BK][COLS];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * TS + lx;
    const int nth = TS * TS;
    const int row0 = get_group_id(1) * ROWS;
    const int col0 = get_group_id(0) * COLS;

    float4 acc[TM][N4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < N4; ++j) acc[i][j] = (float4)(0.0f);

    for (int k0 = kbeg; k0 < kend; k0 += BK) {
        for (int t = tid; t < ROWS * (BK / 4); t += nth) {
            const int r = t / (BK / 4);
            const int q = t - r * (BK / 4);
            const int gr = row0 + r;
            const int kk = k0 + q * 4;
            half4 v = (half4)((half)0);
            if (gr < M && kk + 3 < kend) {
                v = *((__global const half4*)(A + (long)gr * K + kk));
            } else if (gr < M && kk < kend) {
                const __global half* p = A + (long)gr * K + kk;
                v.x = p[0];
                if (kk + 1 < kend) v.y = p[1];
                if (kk + 2 < kend) v.z = p[2];
            }
            float4 f = convert_float4(v);
            As[r][q * 4 + 0] = f.x;
            As[r][q * 4 + 1] = f.y;
            As[r][q * 4 + 2] = f.z;
            As[r][q * 4 + 3] = f.w;
        }
        for (int t = tid; t < BK * (COLS / 4); t += nth) {
            const int kk = t / (COLS / 4);
            const int q = t - kk * (COLS / 4);
            const int gk = k0 + kk;
            const int gc = col0 + q * 4;
            half4 v = (half4)((half)0);
            if (gk < kend && gc + 3 < N) {
                v = *((__global const half4*)(B + (long)gk * N + gc));
            } else if (gk < kend && gc < N) {
                const __global half* p = B + (long)gk * N + gc;
                v.x = p[0];
                if (gc + 1 < N) v.y = p[1];
                if (gc + 2 < N) v.z = p[2];
            }
            float4 f = convert_float4(v);
            Bs[kk][q * 4 + 0] = f.x;
            Bs[kk][q * 4 + 1] = f.y;
            Bs[kk][q * 4 + 2] = f.z;
            Bs[kk][q * 4 + 3] = f.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
        for (int k4 = 0; k4 < BK / 4; ++k4) {
            float4 a[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i)
                a[i] = vload4(0, &As[ly * TM + i][k4 * 4]);
#pragma unroll
            for (int j = 0; j < N4; ++j) {
                const int c = (lx * N4 + j) * 4;
                const float4 b0 = vload4(0, &Bs[k4 * 4 + 0][c]);
                const float4 b1 = vload4(0, &Bs[k4 * 4 + 1][c]);
                const float4 b2 = vload4(0, &Bs[k4 * 4 + 2][c]);
                const float4 b3 = vload4(0, &Bs[k4 * 4 + 3][c]);
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    acc[i][j] += (float4)(a[i].x) * b0 + (float4)(a[i].y) * b1
                               + (float4)(a[i].z) * b2 + (float4)(a[i].w) * b3;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const long off = (long)cbase * M * N;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = row0 + ly * TM + i;
        if (gr >= M) continue;
#pragma unroll
        for (int j = 0; j < N4; ++j) {
            const int gc = col0 + (lx * N4 + j) * 4;
            if (gc >= N) continue;
            const int lim = (N - gc) < 4 ? (N - gc) : 4;
            __global float* o = C + off + (long)gr * N + gc;
            if (lim == 4) {
                vstore4(acc[i][j], 0, o);
            } else {
                for (int q = 0; q < lim; ++q) {
                    float v = q == 0 ? acc[i][j].x : q == 1 ? acc[i][j].y
                            : q == 2 ? acc[i][j].z : acc[i][j].w;
                    o[q] = v;
                }
            }
        }
    }
}
"""

CFGS = [(16, 4, 4), (16, 8, 4), (16, 8, 8), (8, 8, 4), (8, 8, 8)]
SHAPES = [(49, 512, 4608), (196, 512, 4608), (128, 3072, 768), (512, 3072, 768)]

cl = CL()
rng = np.random.RandomState(0)
res = []

for M, N, K in SHAPES:
    A = (rng.randn(M, K) * 0.1).astype(np.float16)
    B = (rng.randn(K, N) * 0.1).astype(np.float16)
    ref = (A.astype(np.float32) @ B.astype(np.float32))
    ab, bb = cl.buffer(A), cl.buffer(B)
    cb = cl.buffer(nbytes=M * N * 4, shape=(M, N))
    macs = 2.0 * M * N * K
    row = {"M": M, "N": N, "K": K}
    for ts, tm, tn in CFGS:
        src = SRC.replace("@TS@", str(ts)).replace("@TM@", str(tm)).replace("@TN@", str(tn))
        rows, cols = ts * tm, ts * tn
        tag = f"{ts}/{tm}/{tn}"
        try:
            prog = cl.program(src)
        except Exception as e:  # 编译失败（寄存器溢出等）
            row[tag] = f"compile_fail: {str(e)[:60]}"
            continue
        gx = ((N + cols - 1) // cols) * ts
        gy = ((M + rows - 1) // rows) * ts
        cb.write(np.full((M, N), np.nan, np.float32))
        prog("gemm_o", [M, N, K, 0, K, ab, bb, cb, 0], (gx, gy), (ts, ts))
        cl.finish()
        got = cb.read()
        cos = float(np.dot(got.ravel(), ref.ravel()) /
                    (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
        if not np.isfinite(got).all() or cos < 0.999:
            row[tag] = f"BAD cos={cos:.5f} nan={int((~np.isfinite(got)).sum())}"
            continue
        for _ in range(2):
            prog("gemm_o", [M, N, K, 0, K, ab, bb, cb, 0], (gx, gy), (ts, ts))
        cl.finish()
        n = 8
        t0 = time.perf_counter()
        for _ in range(n):
            prog("gemm_o", [M, N, K, 0, K, ab, bb, cb, 0], (gx, gy), (ts, ts))
        cl.finish()
        us = (time.perf_counter() - t0) / n * 1e6
        row[tag] = {"us": round(us, 1), "tflops": round(macs / us / 1e6, 2),
                    "cos": round(cos, 7), "groups": (gx // ts) * (gy // ts)}
    res.append(row)
    print(json.dumps(row, ensure_ascii=False))

json.dump(res, open("bench/s7_gemm_outer.json", "w"), indent=1)

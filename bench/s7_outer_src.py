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
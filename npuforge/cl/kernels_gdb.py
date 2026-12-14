"""S7-20（阶段 A1）：双缓冲 GEMM。

S7-19 的结论是：向量化载入只在小 N 有效，大形状卡在 27–40 GFLOPS，
说明瓶颈是 barrier + local 带宽，不是载入指令数。这里做双缓冲：
- 两块 local tile 交替使用，载入 k+1 与计算 k 重叠，barrier 的等待被计算吃掉
- 仍是 64x64 工作组 / 每线程 4x4 累加器（S7-19 已验证的布局）
- A 沿 k、B 沿 n 用 float4 载入

同步顺序（经典双缓冲，别乱改）：
  load(0 -> cur); barrier;
  for kb:  load(kb+1 -> nxt)   // nxt 上一轮算完且已过 barrier，安全
           compute(cur)
           barrier             // 等所有人都算完 cur、也都载完 nxt
           swap(cur, nxt)      // 下一轮往旧 cur 里载，此时它已无人使用
"""

GEMMD_DB_SRC = r"""
#define DB_TS 64
#define DB_TM 4
#define DB_TN 4
#define DB_BK 16

#define LOAD_BLOCK(kb, buf)                                                    \
    {                                                                          \
        const int flat = ly * 16 + lx;                                         \
        const int ar = flat / (DB_BK / 4);                                     \
        const int ak = flat % (DB_BK / 4);                                     \
        const int gr = get_group_id(0) * DB_TS + ar;                           \
        const int gk = (kb) / 4 + ak;                                          \
        float4 v = (gr < M && gk < K4) ? Ab[(long)gr * K4 + gk]                \
                                       : (float4)(0.f, 0.f, 0.f, 0.f);         \
        As[buf][ar][ak * 4 + 0] = v.s0;                                        \
        As[buf][ar][ak * 4 + 1] = v.s1;                                        \
        As[buf][ar][ak * 4 + 2] = v.s2;                                        \
        As[buf][ar][ak * 4 + 3] = v.s3;                                        \
        const int bk = flat / (DB_TS / 4);                                     \
        const int bn = flat % (DB_TS / 4);                                     \
        const int gc = get_group_id(1) * DB_TS + bn * 4;                       \
        const int gk2 = (kb) + bk;                                             \
        float4 u = (float4)(0.f, 0.f, 0.f, 0.f);                               \
        if (gk2 < K) {                                                         \
            if (gc + 3 < N) u = Bb[(long)gk2 * (N / 4) + gc / 4];              \
            else {                                                             \
                float4 t = Bb[(long)gk2 * (N / 4) + gc / 4];                   \
                u.s0 = t.s0;                                                   \
                if (gc + 1 < N) u.s1 = t.s1;                                   \
                if (gc + 2 < N) u.s2 = t.s2;                                   \
            }                                                                  \
        }                                                                      \
        Bs[buf][bk][bn * 4 + 0] = u.s0;                                        \
        Bs[buf][bk][bn * 4 + 1] = u.s1;                                        \
        Bs[buf][bk][bn * 4 + 2] = u.s2;                                        \
        Bs[buf][bk][bn * 4 + 3] = u.s3;                                        \
    }

__kernel __attribute__((reqd_work_group_size(DB_TS / DB_TM, DB_TS / DB_TN, 1)))
void gemm_db(__global const float4* __restrict__ A4,
             __global const float4* __restrict__ B4,
             __global float* __restrict__ C,
             const int M, const int N, const int K)
{
    __local float As[2][DB_TS][DB_BK];
    __local float Bs[2][DB_BK][DB_TS];

    const int lx = get_local_id(0);          // 0..15，4 列
    const int ly = get_local_id(1);          // 0..15，4 行
    const int batch = get_global_id(2);
    const int K4 = K / 4;

    __global const float4* Ab = A4 + (long)batch * M * K / 4;
    __global const float4* Bb = B4 + (long)batch * K * N / 4;
    __global float* Cb = C + (long)batch * M * N;

    const int row0 = get_group_id(0) * DB_TS + ly * DB_TM;
    const int col0 = get_group_id(1) * DB_TS + lx * DB_TN;

    float acc[DB_TM][DB_TN];
    #pragma unroll
    for (int i = 0; i < DB_TM; ++i)
        #pragma unroll
        for (int j = 0; j < DB_TN; ++j)
            acc[i][j] = 0.0f;

    const int nblk = (K + DB_BK - 1) / DB_BK;
    int cur = 0;

    LOAD_BLOCK(0, 0)
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int kb = 0; kb < nblk; ++kb) {
        const int nxt = 1 - cur;
        if (kb + 1 < nblk)
            LOAD_BLOCK((kb + 1) * DB_BK, nxt)
        #pragma unroll
        for (int i = 0; i < DB_BK; ++i) {
            float a[DB_TM], b[DB_TN];
            #pragma unroll
            for (int m = 0; m < DB_TM; ++m) a[m] = As[cur][ly * DB_TM + m][i];
            #pragma unroll
            for (int n = 0; n < DB_TN; ++n) b[n] = Bs[cur][i][lx * DB_TN + n];
            #pragma unroll
            for (int m = 0; m < DB_TM; ++m)
                #pragma unroll
                for (int n = 0; n < DB_TN; ++n)
                    acc[m][n] += a[m] * b[n];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        cur = nxt;
    }

    #pragma unroll
    for (int m = 0; m < DB_TM; ++m)
        #pragma unroll
        for (int n = 0; n < DB_TN; ++n) {
            const int r = row0 + m;
            const int c = col0 + n;
            if (r < M && c < N) Cb[(long)r * N + c] = acc[m][n];
        }
}
"""

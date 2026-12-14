"""S7-19：通用 GEMM 的向量化版（attention 的 QK^T / attn@V 专用）。

`gemm_d` 是 16x16 标量分块：每算 1 次 FMA 要从 local 读 2 个 float，算术访存比 1:2，
而 1500x1500x64 这种形状要跑 1.4 亿次 MAC，实测 whisper 只有 OV 的 0.134x。

这里换成 64x64 工作组 / 每线程 4x4 累加器：
- 每线程 16 个 FMA 只读 4+4 个 local float（复用 4 倍）
- A 的载入沿 k 用 float4、B 的载入沿 n 用 float4（都是行内连续，天然可向量化）
- 边界用 row/col < M/N 判断，不需要 M/N 是 64 的整数倍

约束：k 方向要按 4 对齐（float4 载入），N 也要 4 对齐；不满足时上层回退到标量版。
"""

GEMMD_V_SRC = r"""
#define GV_TS 64
#define GV_TM 4
#define GV_TN 4
#define GV_BK 16

__kernel __attribute__((reqd_work_group_size(GV_TS / GV_TM, GV_TS / GV_TN, 1)))
void gemm_dv(__global const float4* __restrict__ A4,
             __global const float4* __restrict__ B4,
             __global float* __restrict__ C,
             const int M, const int N, const int K)
{
    __local float As[GV_TS][GV_BK];
    __local float Bs[GV_BK][GV_TS];

    const int tx = get_local_id(0);      // 0..15，负责 4 列
    const int ty = get_local_id(1);      // 0..15，负责 4 行
    const int batch = get_global_id(2);

    __global const float4* Ab = A4 + (long)batch * M * K / 4;
    __global const float4* Bb = B4 + (long)batch * K * N / 4;
    __global float* Cb = C + (long)batch * M * N;

    const int row0 = get_group_id(0) * GV_TS + ty * GV_TM;
    const int col0 = get_group_id(1) * GV_TS + tx * GV_TN;

    float acc[GV_TM][GV_TN];
    #pragma unroll
    for (int i = 0; i < GV_TM; ++i)
        #pragma unroll
        for (int j = 0; j < GV_TN; ++j)
            acc[i][j] = 0.0f;

    const int K4 = K / 4;
    for (int k0 = 0; k0 < K; k0 += GV_BK) {
        // A: 64 行 x 16 k = 256 个 float4，256 个线程各搬一个
        {
            const int flat = ty * 16 + tx;             // 0..255
            const int ar = flat / (GV_BK / 4);         // 行号（0..63）
            const int ak = flat % (GV_BK / 4);         // k 段号
            const int gr = get_group_id(0) * GV_TS + ar;
            const int gk = k0 / 4 + ak;
            float4 v = (gr < M && gk < K4)
                       ? Ab[(long)gr * K4 + gk]
                       : (float4)(0.0f, 0.0f, 0.0f, 0.0f);
            As[ar][ak * 4 + 0] = v.s0;
            As[ar][ak * 4 + 1] = v.s1;
            As[ar][ak * 4 + 2] = v.s2;
            As[ar][ak * 4 + 3] = v.s3;
        }
        // B: 16 k x 64 n = 256 个 float4
        {
            const int flat = ty * 16 + tx;             // 0..255
            const int bk = flat / (GV_TS / 4);         // k 行（0..15）
            const int bn = flat % (GV_TS / 4);         // n 段号
            const int gc = get_group_id(1) * GV_TS + bn * 4;
            const int gk = k0 + bk;
            float4 v;
            if (gc + 3 < N && gk < K) {
                v = Bb[(long)gk * (N / 4) + gc / 4];
            } else {
                v = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
                if (gc < N && gk < K) v.s0 = Bb[(long)gk * (N / 4) + gc / 4].s0;
                if (gc + 1 < N && gk < K) v.s1 = Bb[(long)gk * (N / 4) + gc / 4].s1;
                if (gc + 2 < N && gk < K) v.s2 = Bb[(long)gk * (N / 4) + gc / 4].s2;
            }
            Bs[bk][bn * 4 + 0] = v.s0;
            Bs[bk][bn * 4 + 1] = v.s1;
            Bs[bk][bn * 4 + 2] = v.s2;
            Bs[bk][bn * 4 + 3] = v.s3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int i = 0; i < GV_BK; ++i) {
            float a[GV_TM], b[GV_TN];
            #pragma unroll
            for (int m = 0; m < GV_TM; ++m) a[m] = As[ty * GV_TM + m][i];
            #pragma unroll
            for (int n = 0; n < GV_TN; ++n) b[n] = Bs[i][tx * GV_TN + n];
            #pragma unroll
            for (int m = 0; m < GV_TM; ++m)
                #pragma unroll
                for (int n = 0; n < GV_TN; ++n)
                    acc[m][n] += a[m] * b[n];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int m = 0; m < GV_TM; ++m)
        #pragma unroll
        for (int n = 0; n < GV_TN; ++n) {
            const int r = row0 + m;
            const int c = col0 + n;
            if (r < M && c < N) Cb[(long)r * N + c] = acc[m][n];
        }
}
"""

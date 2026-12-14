"""S7-18b：通用 GEMM（双动态操作数）。

权重常驻那套 kernel 的前提是 B 是常量：编译期可以预打包成 blocked 布局。但 attention
里的 `QK^T` 和 `attn @ V` 两个操作数都是激活，预打包无从谈起。这里补一个经典
16x16 共享内存分块的通用 GEMM，只按行主序读 A/B，不做布局假设。

性能定位：够用即可。bert 里这类 GEMM 是 128x128x64 的量级，共 288 个，理论 0.6 GFLOP，
只要 0.2 TFLOPS 就能压到 3ms 以内；权重 GEMM 仍然走 S7-11 的 outer-product 快手。
"""

GEMMD_SRC = r"""
#define GD_TS 16
__kernel __attribute__((reqd_work_group_size(GD_TS, GD_TS, 1)))
void gemm_d(__global const float* __restrict__ A,
            __global const float* __restrict__ B,
            __global float* __restrict__ C,
            const int M, const int N, const int K,
            const int transB)
{
    __local float As[GD_TS][GD_TS];
    __local float Bs[GD_TS][GD_TS];
    const int batch = get_global_id(2);
    __global const float* Ab = A + (long)batch * M * K;
    __global const float* Bb = B + (long)batch * K * N;
    __global float* Cb = C + (long)batch * M * N;
    // lx 是 tile 内的行号（对应 global_id(0)），ly 是 tile 内的列号（对应 global_id(1)）。
    // 之前把这两个搞反了：拿 local_id(1) 当行号，tile 里只有第 0 行被真正算出来，
    // 输出表现为「每行前几列完全相同」。
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int row = get_global_id(0);
    const int col = get_global_id(1);
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += GD_TS) {
        const int ka = k0 + ly;          // A 的 k 方向用列号扫
        const int kb = k0 + lx;          // B 的 k 方向用行号扫
        As[lx][ly] = (row < M && ka < K) ? Ab[(long)row * K + ka] : 0.0f;
        Bs[lx][ly] = (col < N && kb < K)
                     ? (transB ? Bb[(long)col * K + kb] : Bb[(long)kb * N + col])
                     : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int i = 0; i < GD_TS; ++i)
            acc += As[lx][i] * Bs[i][ly];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < M && col < N) Cb[(long)row * N + col] = acc;
}
"""

"""S7-18：Transformer 路线上还缺的四个访存型内核。

折叠（S7-17）之后 bert 剩 516 个算子，缺口只有这四种：

- `Transpose` 96：attention 的 (B,S,H,D) <-> (B,H,S,D) 头重排，纯搬数
- `Gather`    36：位置索引取值，纯搬数
- `Erf`       12：GELU 的 erf 部分，OpenCL 有内建
- `Div`       12：张量相除

这四个都不是算力活（算术强度 < 1 FLOP/byte），不需要 subgroup/dpas，带宽拉满就到位。
Reshape / Unsqueeze / Squeeze 走 `_VIEW` 别名，不占 kernel。
"""

# 通用 Transpose：rank <= 6，shape/perm 用 int32 数组传（每个算子只传一次，
# 在执行器里缓存住）。一进一出，按输出线性号反解坐标再算源偏移。
TRANS_SRC = r"""
#define TR_MAXRANK 6
__kernel void transpose_k(__global const float* __restrict__ x,
                          __global float* __restrict__ y,
                          __global const int* __restrict__ osh,
                          __global const int* __restrict__ ish,
                          __global const int* __restrict__ perm,
                          const int rank,
                          const int total)
{
    const int o = get_global_id(0);
    if (o >= total) return;
    int rem = o;
    int ci[TR_MAXRANK];
    for (int d = rank - 1; d >= 0; --d) {
        ci[d] = rem % osh[d];
        rem /= osh[d];
    }
    // 偏移必须按「输入轴 perm[d] 的 stride」算，即它后面所有输入维的乘积。
    // 之前写成 ci[perm[d]] 依次乘 ish[d]，等于假设 perm 是恒等，perm[0]!=0 时全错
    // （实测 perm [2,0,1,3] 与 [2,0,1] 直接崩，cos 掉到 0.009 / 0.33）。
    long si = 0;
    for (int d = 0; d < rank; ++d) {
        const int ax = perm[d];
        long stride = 1;
        for (int e = ax + 1; e < rank; ++e)
            stride *= ish[e];
        si += (long)ci[d] * stride;
    }
    y[o] = x[si];
}
"""

# 通用 Gather（沿 axis）：输出形状 = x.shape[:axis] + idx.shape + x.shape[axis+1:]。
# 索引 buffer 也是 float32（全链路统一），读时转 int，支持负索引。
GATHER_SRC = r"""
__kernel void gather_k(__global const float* __restrict__ x,
                       __global const float* __restrict__ idx,
                       __global float* __restrict__ y,
                       const int nidx,
                       const int inner,
                       const int xdim,
                       const int total)
{
    const int o = get_global_id(0);
    if (o >= total) return;
    const int per = nidx * inner;
    const int oo = o / per;
    const int rem = o % per;
    const int ii = rem / inner;
    const int k = rem % inner;
    int j = (int)idx[ii];
    if (j < 0) j += xdim;
    y[o] = x[((long)oo * xdim + j) * inner + k];
}
"""

# Div 三种形态：同形、按行广播（尾部 cols 一维）、标量分子（const / x）。
DIV_SRC = r"""
__kernel void div_k(__global const float* __restrict__ a,
                    __global const float* __restrict__ b,
                    __global float* __restrict__ y, const int n)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = a[i] / b[i];
}

__kernel void div_row_k(__global const float* __restrict__ x,
                        __global const float* __restrict__ b,
                        __global float* __restrict__ y,
                        const int n, const int cols)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = x[i] / b[i % cols];
}

__kernel void rdiv_scalar_k(__global const float* __restrict__ x,
                            const float s,
                            __global float* __restrict__ y, const int n)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = s / x[i];
}
"""

# 一元：Erf（GELU）/ Sqrt（保留给未折叠的图）。
ERF_SRC = r"""
__kernel void erf_k(__global const float* __restrict__ x,
                    __global float* __restrict__ y, const int n)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = erf(x[i]);
}

__kernel void sqrt_k(__global const float* __restrict__ x,
                     __global float* __restrict__ y, const int n)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = sqrt(x[i]);
}
"""

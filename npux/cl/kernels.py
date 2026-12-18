"""S7 自研 OpenCL kernel：GEMM / 直接卷积 / softmax。

每个 kernel 对应一类 profile 热点，不做算子融合。目标不是一次超过 oneDNN/clDNN，
而是拿到一组可比较的数字，决定哪些形状值得留下、哪些必须回滚。

实测上限（bench/s7_peak.py，本机 Arc iGPU）：3.50 TFLOPS fp32、76.6 GB/s、
单次 launch+finish 20.9 us、112 CU / 2200 MHz / 64KB local（LOCAL_MEM_TYPE=1 独立）。
"""

GEMM_SRC = r"""
#define TS 16
#define TM 4
#define TN 4
#define BK 16
#define N4 (TN / 4)

// 64x64 输出块 / 16x16 线程，每线程 4x4 输出，float4 累加。
// 三次试错留下的结论：① 每线程一个输出时是纯带宽受限（B 被行块重读，150MB/2.4ms）；
// ② 128x128 块只有 24 个 work-group、占用率 21%；③ grid 传 (N,M) 而不是
// 「块数×线程数」会让越界 work-item 多跑 16 倍空转。当前配置 0.69 TFLOPS。
__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void gemm(const int M, const int N, const int K,
          __global const float* __restrict__ A,
          __global const float* __restrict__ B,
          __global float* __restrict__ C)
{
    __local float As[BK][TS * TM];
    __local float Bs[BK][TS * TN];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * TS + lx;
    const int nth = TS * TS;

    const int row0 = get_group_id(1) * (TS * TM);
    const int col0 = get_group_id(0) * (TS * TN);

    float4 acc[TM][N4];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < N4; ++j) acc[i][j] = (float4)(0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int t = tid; t < BK * TS * TM; t += nth) {
            const int kr = t / (TS * TM);
            const int c = t - kr * (TS * TM);
            const int gr = row0 + c;
            As[kr][c] = (gr < M && k0 + kr < K) ? A[(long)gr * K + k0 + kr] : 0.0f;
        }
        for (int t = tid; t < BK * TS * TN; t += nth) {
            const int kr = t / (TS * TN);
            const int c = t - kr * (TS * TN);
            const int gc = col0 + c;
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
            if (gc + 4 * j + 3 < N) {
                vstore4(acc[i][j], 0, &C[(long)gr * N + gc + 4 * j]);
            } else {
                float tmp[4];
                vstore4(acc[i][j], 0, tmp);
                for (int q = 0; q < 4; ++q)
                    if (gc + 4 * j + q < N) C[(long)gr * N + gc + 4 * j + q] = tmp[q];
            }
        }
    }
}

// M 很小时（分类头都是 1xN）128 行块全是空的，单独走 GEMV：
// 一个 work-group 负责一个输出元素，128 线程沿 K 归约。
// 注意 col 要钳制不能提前 return：barrier 之前退出会让 work-group 死锁，
// 驱动会硬挂整机（踩过，两次重启）。global 也要补齐到 local 的整数倍。
__kernel void gemv(const int M, const int N, const int K,
                   __global const float* __restrict__ A,
                   __global const float* __restrict__ B,
                   __global float* __restrict__ C)
{
    __local float red[128];
    const int lid = get_local_id(0);
    const int ls = get_local_size(0);
    const int col = get_global_id(0) / ls;   // 一个 work-group 一个输出元素
    const int row = get_global_id(1);
    if (col >= N) return;                    // 整组同进同出，不会 div 到 barrier 两侧

    float s = 0.0f;
    for (int k = lid; k < K; k += ls) s += A[(long)row * K + k] * B[(long)k * N + col];
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int t = ls / 2; t > 0; t >>= 1) {
        if (lid < t) red[lid] += red[lid + t];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) C[(long)row * N + col] = red[0];
}

// 小 batch 的最终形态：一个线程负责一整列，M 个累加器，k 串行。
// B 只读一遍（上面的 gemv_m 按列重复读 M 遍，M=8 时 75MB 直接把它压到 0.15×），
// A[m*K+k] 对所有线程是同一个地址，走常量/广播缓存。无 barrier，无 incast。
__kernel void gemv_n(const int M, const int N, const int K,
                     __global const float* __restrict__ A,
                     __global const float* __restrict__ B,
                     __global float* __restrict__ C)
{
    const int col = get_global_id(0);
    if (col >= N) return;
    float acc[8];
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int k = 0; k < K; ++k) {
        const float b = B[(long)k * N + col];
        for (int m = 0; m < M; ++m) acc[m] = fma(A[(long)m * K + k], b, acc[m]);
    }
    for (int m = 0; m < M; ++m) C[(long)m * N + col] = acc[m];
}
"""

CONV_SRC = r"""
#define OCB 8
#define OWB 4

// 普通卷积（含分组）：每 work-item 算 OCB 个输出通道 x OWB 个输出列。
// 前提是这 OCB 个通道属于同一个 group —— depthwise 时每组只有 1 个通道，
// 走这个 kernel 会读错输入通道（实测 max_abs=5.4e-01），所以 depthwise 单独一条路径。
__kernel void conv2d(const int N, const int Cin, const int H, const int W,
                     const int Cout, const int KH, const int stride, const int pad,
                     const int group,
                     __global const float* __restrict__ x,
                     __global const float* __restrict__ wgt,   // [Cout][Cin/group][KH][KH]
                     __global const float* __restrict__ bias,  // [Cout] 或 NULL
                     __global float* __restrict__ y)
{
    const int OH = (H + 2 * pad - KH) / stride + 1;
    const int OW = (W + 2 * pad - KH) / stride + 1;

    const int ow0 = get_global_id(0) * OWB;
    const int oc0 = get_global_id(1) * OCB;
    const int nz = get_global_id(2);
    const int oh = nz % OH;
    const int nb = nz / OH;
    if (ow0 >= OW || oc0 >= Cout || nb >= N) return;

    const int cg = Cin / group;
    const int og = oc0 / (Cout / group);

    float acc[OCB][OWB];
    #pragma unroll
    for (int o = 0; o < OCB; ++o) {
        const int oc = oc0 + o;
        const float bv = (bias != 0 && oc < Cout) ? bias[oc] : 0.0f;
        #pragma unroll
        for (int q = 0; q < OWB; ++q) acc[o][q] = bv;
    }

    const __global float* xg = x + ((long)nb * Cin + (long)og * cg) * H * W;
    for (int ic = 0; ic < cg; ++ic) {
        const __global float* xp = xg + (long)ic * H * W;
        for (int ky = 0; ky < KH; ++ky) {
            const int iy = oh * stride + ky - pad;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < KH; ++kx) {
                float xv[OWB];
                #pragma unroll
                for (int q = 0; q < OWB; ++q) {
                    const int ow = ow0 + q;
                    const int ix = ow * stride + kx - pad;
                    xv[q] = (ow < OW && ix >= 0 && ix < W) ? xp[iy * W + ix] : 0.0f;
                }
                #pragma unroll
                for (int o = 0; o < OCB; ++o) {
                    const int oc = oc0 + o;
                    if (oc >= Cout) continue;
                    const __global float* wp = wgt + (((long)oc * cg + ic) * KH * KH);
                    const float wv = wp[ky * KH + kx];
                    #pragma unroll
                    for (int q = 0; q < OWB; ++q) acc[o][q] = fma(xv[q], wv, acc[o][q]);
                }
            }
        }
    }

    #pragma unroll
    for (int o = 0; o < OCB; ++o) {
        const int oc = oc0 + o;
        if (oc >= Cout) continue;
        __global float* yp = y + ((long)nb * Cout + oc) * OH * OW + (long)oh * OW;
        #pragma unroll
        for (int q = 0; q < OWB; ++q)
            if (ow0 + q < OW) yp[ow0 + q] = acc[o][q];
    }
}

// depthwise：每个输出通道独占一个输入通道，块内不共享输入，所以单独写。
__kernel void conv2d_dw(const int N, const int Cin, const int H, const int W,
                        const int Cout, const int KH, const int stride, const int pad,
                        __global const float* __restrict__ x,
                        __global const float* __restrict__ wgt,   // [Cout][1][KH][KH]
                        __global const float* __restrict__ bias,
                        __global float* __restrict__ y)
{
    const int OH = (H + 2 * pad - KH) / stride + 1;
    const int OW = (W + 2 * pad - KH) / stride + 1;

    const int ow0 = get_global_id(0) * OWB;
    const int oc = get_global_id(1);
    const int nz = get_global_id(2);
    const int oh = nz % OH;
    const int nb = nz / OH;
    if (ow0 >= OW || oc >= Cout || nb >= N) return;

    float acc[OWB];
    const float bv = (bias != 0) ? bias[oc] : 0.0f;
    #pragma unroll
    for (int q = 0; q < OWB; ++q) acc[q] = bv;

    const int cin = min(oc, Cin - 1);
    const __global float* xp = x + ((long)nb * Cin + cin) * H * W;
    const __global float* wp = wgt + (long)oc * KH * KH;

    for (int ky = 0; ky < KH; ++ky) {
        const int iy = oh * stride + ky - pad;
        if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < KH; ++kx) {
            const float wv = wp[ky * KH + kx];
            #pragma unroll
            for (int q = 0; q < OWB; ++q) {
                const int ow = ow0 + q;
                const int ix = ow * stride + kx - pad;
                acc[q] = fma((ow < OW && ix >= 0 && ix < W) ? xp[iy * W + ix] : 0.0f,
                             wv, acc[q]);
            }
        }
    }

    __global float* yp = y + ((long)nb * Cout + oc) * OH * OW + (long)oh * OW;
    #pragma unroll
    for (int q = 0; q < OWB; ++q)
        if (ow0 + q < OW) yp[ow0 + q] = acc[q];
}
"""

SOFTMAX_SRC = r"""
// 每行一个 work-group，做数值稳定的 softmax（行宽 <= 4096）。
// 两条硬约束，都是踩出来的：① 不要写 reqd_work_group_size，它和调用方传入的 local size
// 不一致就报 -54；② row 超界只能钳制，不能 return —— barrier 之前有线程退出会让整个
// work-group 死锁，驱动会硬挂整机（37 行 + local=128 就是这样把机器挂死的）。
__kernel void softmax_rows(__global const float* x, __global float* y,
                  const int rows, const int cols)
{
    __local float red[128];
    const int lid = get_local_id(0);
    const int ls = get_local_size(0);
    const int row = get_global_id(0) / ls;   // 一个 work-group 一整行
    if (row >= rows) return;

    __global const float* xr = x + (long)row * cols;
    __global float* yr = y + (long)row * cols;

    float m = -INFINITY;
    for (int i = lid; i < cols; i += ls) m = fmax(m, xr[i]);
    red[lid] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = ls / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] = fmax(red[lid], red[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mx = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float s = 0.0f;
    for (int i = lid; i < cols; i += ls) s += exp(xr[i] - mx);
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int t = ls / 2; t > 0; t >>= 1) {
        if (lid < t) red[lid] += red[lid + t];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = 1.0f / red[0];
    for (int i = lid; i < cols; i += ls) yr[i] = exp(xr[i] - mx) * inv;
}
"""

OCB = 8
OWB = 4


def _round(x, ts=16):
    return ((x + ts - 1) // ts) * ts


def gemm(cl, A, B, program=None, bbuf=None, cbuf=None, abuf=None, do_read=True,
         ksplit=1, ws=None):
    """A(M,K) @ B(K,N)，返回 (M,N)。

    bbuf/cbuf/abuf 允许调用方把权重和 I/O 缓冲留在设备上——真实部署里权重不会每次重传，
    计时必须排除这部分，否则量到的是上传带宽不是算力。
    ksplit>1 时把 K 拆段（补 work-group 数），ws 是 ksplit*M*N 的 workspace。
    """
    import numpy as np

    A = np.ascontiguousarray(A, np.float32)
    B = np.ascontiguousarray(B, np.float32)
    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError(f"维度不匹配 {A.shape} @ {B.shape}")

    # M=1 走 GEMM_SRC 里的 gemv；M>=2 走 GEMM2_SRC 的吞吐版 gemm_k（tile 仍 64x64）
    prog = program or cl.program(GEMM_SRC if M == 1 else GEMM2_SRC)
    a = abuf or cl.buffer(A)
    b = bbuf or cl.buffer(B)
    c = cbuf or cl.buffer(nbytes=M * N * 4, shape=(M, N))
    own_ws = False
    try:
        if M == 1:  # 分类头那种 1xN，128 行块全是空的
            prog("gemv", [M, N, K, a, b, c], (N * 128, M), (128, 1))
        # M>=2 一律走 tile GEMM：gemv_n 在 M=2..8 实测只有 OV 的 0.29–0.46×，
        # 而 tile 版因为 B 只读一遍，M 从 2 到 16 都是 ~410us，更快。
        else:
            gx = ((N + 16 * 4 - 1) // (16 * 4)) * 16
            gy = ((M + 16 * 4 - 1) // (16 * 4)) * 16
            gsz = (gx, gy)
            if ksplit <= 1:
                prog("gemm_k", [M, N, K, 0, K, a, b, c, 0], gsz, (16, 16))
            else:
                if ws is None:
                    ws = cl.buffer(nbytes=ksplit * M * N * 4, shape=(ksplit, M, N))
                    own_ws = True
                kper = ((K + ksplit - 1) // ksplit + 15) // 16 * 16
                for s in range(ksplit):
                    kb = min(s * kper, K)
                    ke = min(kb + kper, K)
                    prog("gemm_k", [M, N, K, kb, ke, a, b, ws, s], gsz, (16, 16))
                tot = M * N
                prog("reduce_n", [ws, c, tot, ksplit], (((tot + 255) // 256) * 256,), (256,))
        cl.finish()
        return c.read() if do_read else None
    finally:
        if abuf is None:
            a.release()
        if bbuf is None:
            b.release()
        if cbuf is None:
            c.release()
        if own_ws:
            ws.release()


def conv2d(cl, x, w, bias=None, stride=1, pad=0, program=None,
           wbuf=None, ybuf=None, xbuf=None, bb=None, do_read=True):
    """x(N,Cin,H,W), w(Cout,Cin/group,KH,KW)，方形 kernel；group=Cin 走 depthwise 专用 kernel。"""
    import numpy as np

    x = np.ascontiguousarray(x, np.float32)
    w = np.ascontiguousarray(w, np.float32)
    N, Cin, H, W = x.shape
    Cout, Cin2, KH, KW = w.shape
    if KH != KW or Cin % Cin2 or Cout % (Cin // Cin2):
        raise ValueError(f"卷积参数不支持 x{x.shape} w{w.shape}")
    group = Cin // Cin2
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KH) // stride + 1

    prog = program or cl.program(CONV_SRC)
    bx = xbuf or cl.buffer(x)
    bw = wbuf or cl.buffer(w)
    own_bb = False
    if bias is not None and bb is None:
        bb = cl.buffer(np.ascontiguousarray(bias, np.float32))
        own_bb = True
    by = ybuf or cl.buffer(nbytes=N * Cout * OH * OW * 4, shape=(N, Cout, OH, OW))
    try:
        if group == Cin and Cin2 == 1:
            prog("conv2d_dw", [N, Cin, H, W, Cout, KH, stride, pad, bx, bw, bb, by],
                 ((OW + OWB - 1) // OWB, Cout, N * OH))
        else:
            if group > 1 and OCB > Cout // group:
                raise ValueError(f"分组卷积 group={group} 的通道块 {OCB} 会跨组，请先把权重重排")
            prog("conv2d", [N, Cin, H, W, Cout, KH, stride, pad, group, bx, bw, bb, by],
                 ((OW + OWB - 1) // OWB, (Cout + OCB - 1) // OCB, N * OH))
        cl.finish()
        return by.read() if do_read else None
    finally:
        if xbuf is None:
            bx.release()
        if wbuf is None:
            bw.release()
        if own_bb:
            bb.release()
        if ybuf is None:
            by.release()


EW_SRC = r"""
// 逐元素算子。没有 barrier，越界直接 return 是安全的（不会像归约那样死锁）。
__kernel void relu_k(__global const float* x, __global float* y, const int n)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = fmax(x[i], 0.0f);
}

__kernel void copy_k(__global const float* x, __global float* y, const int n)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = x[i];
}

__kernel void add_k(__global const float* a, __global const float* b,
                    __global float* y, const int n)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = a[i] + b[i];
}

__kernel void mul_k(__global const float* a, __global const float* b,
                    __global float* y, const int n)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = a[i] * b[i];
}

// mobilenetv2 的 hardswish 是 Clip(0,6)，不是 Relu
__kernel void clip_k(__global const float* x, __global float* y, const int n,
                     const float lo, const float hi)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = fmin(fmax(x[i], lo), hi);
}

// 行偏置加法，给 Gemm 的 bias 用（不落主机）
__kernel void add_bias_k(__global const float* x, __global const float* bias,
                         __global float* y, const int n, const int cols)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = x[i] + bias[i % cols];
}

// 同上，乘法版。cols=1 时就是乘标量（attention 的 1/sqrt(d)）
__kernel void mul_bias_k(__global const float* x, __global const float* bias,
                         __global float* y, const int n, const int cols)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = x[i] * bias[i % cols];
}
"""

POOL_SRC = r"""
// 最大池化：一输出元素一 work-item，方形 kernel + 对称 pad。
__kernel void maxpool_k(__global const float* x, __global float* y,
                        const int N, const int C, const int H, const int W,
                        const int K, const int stride, const int pad,
                        const int OH, const int OW)
{
    const int i = get_global_id(0);
    const int total = N * C * OH * OW;
    if (i >= total) return;

    const int ow = i % OW;
    const int oh = (i / OW) % OH;
    const int c = (i / (OW * OH)) % C;
    const int n = i / (OW * OH * C);

    const __global float* xp = x + ((long)n * C + c) * H * W;
    float m = -INFINITY;
    for (int ky = 0; ky < K; ++ky) {
        const int iy = oh * stride + ky - pad;
        if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < K; ++kx) {
            const int ix = ow * stride + kx - pad;
            if (ix < 0 || ix >= W) continue;
            m = fmax(m, xp[iy * W + ix]);
        }
    }
    y[i] = m;
}

// 全局平均池化：一个 work-group 一个 (n,c)，128 线程沿 H*W 归约。
__kernel void gap_k(__global const float* x, __global float* y,
                    const int N, const int C, const int HW)
{
    __local float red[128];
    const int lid = get_local_id(0);
    const int ls = get_local_size(0);
    const int nc = get_global_id(0) / ls;
    if (nc >= N * C) return;   // 整组同进同出

    const __global float* xp = x + (long)nc * HW;
    float s = 0.0f;
    for (int i = lid; i < HW; i += ls) s += xp[i];
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int t = ls / 2; t > 0; t >>= 1) {
        if (lid < t) red[lid] += red[lid + t];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) y[nc] = red[0] / (float)HW;
}
"""


def _n(x):
    import numpy as np
    return np.asarray(x).size


def _grid(n, ls=256):
    return (((n + ls - 1) // ls) * ls,)


def relu(cl, x, program=None):
    import numpy as np
    x = np.ascontiguousarray(x, np.float32)
    prog = program or cl.program(EW_SRC)
    xb = cl.buffer(x)
    yb = cl.buffer(nbytes=x.nbytes, shape=x.shape)
    try:
        prog("relu_k", [xb, yb, x.size], _grid(x.size))
        cl.finish()
        return yb.read()
    finally:
        xb.release()
        yb.release()


def add(cl, a, b, program=None):
    import numpy as np
    a = np.ascontiguousarray(a, np.float32)
    b = np.ascontiguousarray(b, np.float32)
    if a.shape != b.shape:
        raise ValueError(f"add 只支持同形状（resnet 残差），收到 {a.shape} + {b.shape}")
    prog = program or cl.program(EW_SRC)
    ab, bb = cl.buffer(a), cl.buffer(b)
    yb = cl.buffer(nbytes=a.nbytes, shape=a.shape)
    try:
        prog("add_k", [ab, bb, yb, a.size], _grid(a.size))
        cl.finish()
        return yb.read()
    finally:
        ab.release()
        bb.release()
        yb.release()


def mul(cl, a, b, program=None):
    import numpy as np
    a = np.ascontiguousarray(a, np.float32)
    b = np.ascontiguousarray(b, np.float32)
    if a.shape != b.shape:
        raise ValueError(f"mul 只支持同形状，收到 {a.shape} * {b.shape}")
    prog = program or cl.program(EW_SRC)
    ab, bb = cl.buffer(a), cl.buffer(b)
    yb = cl.buffer(nbytes=a.nbytes, shape=a.shape)
    try:
        prog("mul_k", [ab, bb, yb, a.size], _grid(a.size))
        cl.finish()
        return yb.read()
    finally:
        ab.release()
        bb.release()
        yb.release()


def clip(cl, x, lo=-1e30, hi=1e30, program=None):
    import numpy as np
    x = np.ascontiguousarray(x, np.float32)
    prog = program or cl.program(EW_SRC)
    xb = cl.buffer(x)
    yb = cl.buffer(nbytes=x.nbytes, shape=x.shape)
    try:
        prog("clip_k", [xb, yb, x.size, float(lo), float(hi)], _grid(x.size))
        cl.finish()
        return yb.read()
    finally:
        xb.release()
        yb.release()


def maxpool(cl, x, k=2, stride=2, pad=0, program=None):
    import numpy as np
    x = np.ascontiguousarray(x, np.float32)
    N, C, H, W = x.shape
    OH = (H + 2 * pad - k) // stride + 1
    OW = (W + 2 * pad - k) // stride + 1
    prog = program or cl.program(POOL_SRC)
    xb = cl.buffer(x)
    yb = cl.buffer(nbytes=N * C * OH * OW * 4, shape=(N, C, OH, OW))
    try:
        prog("maxpool_k", [xb, yb, N, C, H, W, k, stride, pad, OH, OW],
             _grid(N * C * OH * OW))
        cl.finish()
        return yb.read()
    finally:
        xb.release()
        yb.release()


def global_avgpool(cl, x, program=None):
    import numpy as np
    x = np.ascontiguousarray(x, np.float32)
    N, C, H, W = x.shape
    prog = program or cl.program(POOL_SRC)
    ls = 128
    xb = cl.buffer(x)
    yb = cl.buffer(nbytes=N * C * 4, shape=(N, C, 1, 1))
    try:
        prog("gap_k", [xb, yb, N, C, H * W], (N * C * ls,), (ls,))
        cl.finish()
        return yb.read()
    finally:
        xb.release()
        yb.release()


def softmax(cl, x, program=None):
    import numpy as np

    x = np.ascontiguousarray(x, np.float32)
    if x.ndim == 1:
        rows, cols = 1, x.size
    else:
        rows, cols = x.shape
        x = x.reshape(rows, cols)
    prog = program or cl.program(SOFTMAX_SRC)
    bx = cl.buffer(x)
    by = cl.buffer(nbytes=x.nbytes, shape=(rows, cols))
    try:
        ls = 128
        prog("softmax_rows", [bx, by, rows, cols], (rows * ls,), (ls,))
        cl.finish()
        return by.read()
    finally:
        bx.release()
        by.release()


GEMM2_SRC = r"""
// v2（S7-3）：A 转置暂存 + float4 合并载入 + 每 4 个 k 一组的内积。
// 比 v1 快 2.04x（128x768x3072: 571us vs 1165us，1.06 vs 0.52 TFLOPS）。
// 双缓冲版本实测更慢（多一道 barrier），已放弃。
// 带 kbeg/kend/cbase 是为了 split-K：M=128、N=768 这类形状只有 24 个 work-group，
// 112 个 CU 有 88 个空转，把 K 拆成 2 段能把占用率补回来（实测 M=512 到 1.47 TFLOPS）。
#define TS 16
#define TM 4
#define TN 4
#define BK 16
#define N4 (TN / 4)
#define ROWS (TS * TM)
#define COLS (TS * TN)

__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void gemm_k(const int M, const int N, const int K,
            const int kbeg, const int kend,
            __global const float* __restrict__ A,
            __global const float* __restrict__ B,
            __global float* __restrict__ C,
            const int cbase)
{
    // float4 类型化 local，保证 16B 对齐（裸 float 数组不保证，vstore4 会崩）
    __local float4 As[ROWS][BK / 4];
    __local float4 Bs[BK / 4][COLS / 4];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * TS + lx;
    const int nth = TS * TS;

    const int row0 = get_group_id(1) * ROWS;
    const int col0 = get_group_id(0) * COLS;
    const int qa = BK / 4;
    const int qb = COLS / 4;

    float4 acc[TM][N4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < N4; ++j) acc[i][j] = (float4)(0.0f);

    for (int k0 = kbeg; k0 < kend; k0 += BK) {
        for (int t = tid; t < ROWS * qa; t += nth) {
            const int r = t / qa;
            const int q = t - r * qa;
            const int gr = row0 + r;
            const int kk = k0 + q * 4;
            float4 v = (float4)(0.0f);
            if (gr < M && kk < kend) {
                const __global float* p = A + (long)gr * K + kk;
                if (kk + 3 < kend) v = vload4(0, p);
                else { v.x = p[0]; if (kk+1<kend) v.y=p[1]; if (kk+2<kend) v.z=p[2]; }
            }
            As[r][q] = v;
        }
        for (int t = tid; t < BK * qb; t += nth) {
            const int kr = t / qb;
            const int q = t - kr * qb;
            const int gc = col0 + q * 4;
            const int k = k0 + kr;
            float4 v = (float4)(0.0f);
            if (k < kend) {
                if (gc + 3 < N) v = vload4(0, B + (long)k * N + gc);
                else if (gc < N) {
                    const __global float* p = B + (long)k * N + gc;
                    v.x = p[0]; if (gc+1<N) v.y=p[1]; if (gc+2<N) v.z=p[2];
                }
            }
            Bs[kr][q] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
        for (int k4 = 0; k4 < BK / 4; ++k4) {
            float4 a[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[ly * TM + i][k4];
#pragma unroll
            for (int j = 0; j < N4; ++j) {
                const int c = lx * N4 + j;
                const float4 b0 = Bs[k4 * 4 + 0][c];
                const float4 b1 = Bs[k4 * 4 + 1][c];
                const float4 b2 = Bs[k4 * 4 + 2][c];
                const float4 b3 = Bs[k4 * 4 + 3][c];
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
            if (gc + 3 < N) {
                vstore4(acc[i][j], 0, C + off + (long)gr * N + gc);
            } else if (gc < N) {
                float tmp[4];
                vstore4(acc[i][j], 0, tmp);
                for (int q3 = 0; q3 < 4; ++q3)
                    if (gc + q3 < N) C[off + (long)gr * N + gc + q3] = tmp[q3];
            }
        }
    }
}

// split-K 的归约：nsplit 份 partial 逐元素相加
__kernel void reduce_n(__global const float* __restrict__ W, __global float* __restrict__ C,
                       const int total, const int nsplit)
{
    const int i = get_global_id(0);
    if (i >= total) return;
    float s = 0.0f;
    for (int s2 = 0; s2 < nsplit; ++s2) s += W[(long)s2 * total + i];
    C[i] = s;
}
"""


IM2COL_SRC = r"""
// 卷积 -> 矩阵乘。小空间尺寸 + 大通道（resnet 的 7x7x512 是最坏情况）时，
// 直接卷积每个 work-item 都要把整块权重读一遍，权重流量 = 输出数 x Cin*KH*KW，
// 实测单层 8ms（231 MFLOP，等效 29 GFLOPS）。im2col 之后走 GEMM，权重只读一次。

__kernel void im2col_k(__global const float* __restrict__ x, __global float* __restrict__ col,
                       const int C, const int H, const int W,
                       const int KH, const int KW, const int stride, const int pad,
                       const int OH, const int OW, const int ksz, const int total)
{
    const int i = get_global_id(0);
    if (i >= total) return;
    const int kk = i % ksz;              // 权重列：c*KH*KW + ky*KW + kx
    const int row = i / ksz;             // 输出像素：n*OH*OW + oh*OW + ow
    const int ow = row % OW;
    const int oh = (row / OW) % OH;
    const int n  = row / (OW * OH);
    const int kx = kk % KW;
    const int ky = (kk / KW) % KH;
    const int c  = kk / (KW * KH);
    const int iy = oh * stride + ky - pad;
    const int ix = ow * stride + kx - pad;
    float v = 0.0f;
    if (iy >= 0 && iy < H && ix >= 0 && ix < W)
        v = x[((long)n * C + c) * H * W + iy * W + ix];
    col[i] = v;
}

// GEMM 结果 (N*OH*OW, Cout) 转回 NCHW，顺带做完 Conv 的整个 epilogue：
// +bias、+residual、relu。res/relu 融进来省掉 Add/Relu 两次全量读写
// （resnet18 上 Add 1.09ms + Relu 1.30ms，占 15%）。
__kernel void col2im_out(__global const float* __restrict__ g, __global const float* __restrict__ bias,
                         __global const float* __restrict__ res, __global float* __restrict__ y,
                         const int Cout, const int OH, const int OW, const int total,
                         const int do_relu)
{
    const int i = get_global_id(0);
    if (i >= total) return;
    const int ow = i % OW;
    const int oh = (i / OW) % OH;
    const int co = (i / (OW * OH)) % Cout;
    const int n  = i / (OW * OH * Cout);
    const long row = ((long)n * OH + oh) * OW + ow;
    float v = g[row * Cout + co];
    if (bias != 0) v += bias[co];
    if (res != 0)  v += res[i];
    if (do_relu)   v = fmax(v, 0.0f);
    y[i] = v;
}
"""


def conv2d_im2col(cl, x, w, bias=None, stride=1, pad=0, ksplit=1,
                  colbuf=None, wtbuf=None, ybuf=None, do_read=True):
    """x(N,Cin,H,W), w(Cout,Cin,KH,KW)。走 im2col + gemm_k + col2im。"""
    import numpy as np

    x = np.ascontiguousarray(x, np.float32)
    w = np.ascontiguousarray(w, np.float32)
    N, Cin, H, W = x.shape
    Cout, Cin2, KH, KW = w.shape
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    ksz = Cin * KH * KW
    M = N * OH * OW

    own = []
    if colbuf is None:
        colbuf = cl.buffer(nbytes=M * ksz * 4, shape=(M, ksz))
        own.append(colbuf)
    if wtbuf is None:
        # (Cout, ksz) -> (ksz, Cout)
        wtbuf = cl.buffer(np.ascontiguousarray(w.reshape(Cout, ksz).T))
        own.append(wtbuf)
    gbuf = cl.buffer(nbytes=M * Cout * 4, shape=(M, Cout))
    own.append(gbuf)
    bb = None
    if bias is not None:
        tb = cl.buffer(np.ascontiguousarray(bias, np.float32))
        own.append(tb)
        bb = tb
    out = ybuf or cl.buffer(nbytes=N * Cout * OH * OW * 4, shape=(N, Cout, OH, OW))
    try:
        p = cl.program(IM2COL_SRC)
        xb = cl.buffer(x)
        own.append(xb)
        p("im2col_k", [xb, colbuf, Cin, H, W, KH, KW, stride, pad, OH, OW, ksz, M * ksz],
          (((M * ksz + 255) // 256) * 256,), (256,))
        prog = cl.program(GEMM2_SRC)
        gx = ((Cout + 63) // 64) * 16
        gy = ((M + 63) // 64) * 16
        if ksplit > 1:
            ws = cl.buffer(nbytes=ksplit * M * Cout * 4, shape=(ksplit, M, Cout))
            own.append(ws)
            kper = ((ksz + ksplit - 1) // ksplit + 15) // 16 * 16
            for s2 in range(ksplit):
                kb = min(s2 * kper, ksz)
                ke = min(kb + kper, ksz)
                prog("gemm_k", [M, Cout, ksz, kb, ke, colbuf, wtbuf, ws, s2], (gx, gy), (16, 16))
            tot = M * Cout
            prog("reduce_n", [ws, gbuf, tot, ksplit], (((tot + 255) // 256) * 256,), (256,))
        else:
            prog("gemm_k", [M, Cout, ksz, 0, ksz, colbuf, wtbuf, gbuf, 0], (gx, gy), (16, 16))
        tot2 = N * Cout * OH * OW
        p("col2im_out", [gbuf, bb, None, out, Cout, OH, OW, tot2, 0],
          (((tot2 + 255) // 256) * 256,), (256,))
        cl.finish()
        return out.read() if do_read else None
    finally:
        for b in own:
            try:
                b.release()
            except Exception:
                pass


GEMMH_SRC = r"""
// S7-6：fp16 存储版 GEMM。A/B 都是 half，C 仍 float，累加器 float。
//
// 动机：Arc iGPU 的 fp32 FMA 峰值实测 3.39 TFLOPS，half 同结构 6.25 TFLOPS（1.84x）。
// 但只做 half 存储 + float 累加，能确定拿到的是「带宽减半」，同时不引入 fp16 累加的精度损失。
// OV GPU 的 1.76 TFLOPS 实际也是 fp16 输入。
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define TS 16
#define TM 4
#define TN 4
#define BK 16
#define N4 (TN / 4)
#define ROWS (TS * TM)
#define COLS (TS * TN)

__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void gemm_h(const int M, const int N, const int K,
            const int kbeg, const int kend,
            __global const half* __restrict__ A,
            __global const half* __restrict__ B,
            __global float* __restrict__ C,
            const int cbase)
{
    __local half4 As[ROWS][BK / 4];
    __local half4 Bs[BK / 4][COLS / 4];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * TS + lx;
    const int nth = TS * TS;
    const int row0 = get_group_id(1) * ROWS;
    const int col0 = get_group_id(0) * COLS;
    const int qa = BK / 4;
    const int qb = COLS / 4;

    float4 acc[TM][N4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < N4; ++j) acc[i][j] = (float4)(0.0f);

    for (int k0 = kbeg; k0 < kend; k0 += BK) {
        for (int t = tid; t < ROWS * qa; t += nth) {
            const int r = t / qa;
            const int q = t - r * qa;
            const int gr = row0 + r;
            const int kk = k0 + q * 4;
            half4 v = (half4)((half)0);
            if (gr < M && kk < kend) {
                const __global half* p = A + (long)gr * K + kk;
                if (kk + 3 < kend) {
                    v = *((__global const half4*)p);
                } else {
                    v.x = p[0];
                    if (kk + 1 < kend) v.y = p[1];
                    if (kk + 2 < kend) v.z = p[2];
                }
            }
            As[r][q] = v;
        }
        for (int t = tid; t < BK * qb; t += nth) {
            const int kr = t / qb;
            const int q = t - kr * qb;
            const int gc = col0 + q * 4;
            const int k = k0 + kr;
            half4 v = (half4)((half)0);
            if (k < kend && gc < N) {
                const __global half* p = B + (long)k * N + gc;
                if (gc + 3 < N) {
                    v = *((__global const half4*)p);
                } else {
                    v.x = p[0];
                    if (gc + 1 < N) v.y = p[1];
                    if (gc + 2 < N) v.z = p[2];
                }
            }
            Bs[kr][q] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
        for (int k4 = 0; k4 < BK / 4; ++k4) {
            float4 a[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i)
                a[i] = convert_float4(As[ly * TM + i][k4]);
#pragma unroll
            for (int j = 0; j < N4; ++j) {
                const int c = lx * N4 + j;
                const float4 b0 = convert_float4(Bs[k4 * 4 + 0][c]);
                const float4 b1 = convert_float4(Bs[k4 * 4 + 1][c]);
                const float4 b2 = convert_float4(Bs[k4 * 4 + 2][c]);
                const float4 b3 = convert_float4(Bs[k4 * 4 + 3][c]);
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


def gemm_h(cl, A, B, cbuf=None, abuf=None, bbuf=None, do_read=True):
    """A(M,K) half, B(K,N) half -> float C(M,N)。"""
    import numpy as np

    A = np.ascontiguousarray(A, np.float16)
    B = np.ascontiguousarray(B, np.float16)
    M, K = A.shape
    N = B.shape[1]
    a = abuf or cl.buffer(A)
    b = bbuf or cl.buffer(B)
    c = cbuf or cl.buffer(nbytes=M * N * 4, shape=(M, N))
    try:
        prog = cl.program(GEMMH_SRC)
        gx = ((N + 63) // 64) * 16
        gy = ((M + 63) // 64) * 16
        prog("gemm_h", [M, N, K, 0, K, a, b, c, 0], (gx, gy), (16, 16))
        cl.finish()
        return c.read() if do_read else None
    finally:
        if abuf is None:
            a.release()
        if bbuf is None:
            b.release()
        if cbuf is None:
            c.release()


GEMMHH_SRC = r"""
// S7-6b：half 累加版。acc 用 half4，内层完全 half 运算（mad），每 4 个 k 一次向量加。
// 目的是吃到 half 的 2x 算力（6.25 TFLOPS vs 3.39）。代价是累加精度：
// K=768 的 fp16 累加误差按 sqrt(K) 量级增长，实测 cos 见 bench/s7_gemmh2.json。
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define TS 16
#define TM 4
#define TN 4
#define BK 16
#define N4 (TN / 4)
#define ROWS (TS * TM)
#define COLS (TS * TN)

__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void gemm_hh(const int M, const int N, const int K,
             const int kbeg, const int kend,
             __global const half* __restrict__ A,
             __global const half* __restrict__ B,
             __global float* __restrict__ C,
             const int cbase)
{
    __local half4 As[ROWS][BK / 4];
    __local half4 Bs[BK / 4][COLS / 4];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * TS + lx;
    const int nth = TS * TS;
    const int row0 = get_group_id(1) * ROWS;
    const int col0 = get_group_id(0) * COLS;
    const int qa = BK / 4;
    const int qb = COLS / 4;

    half4 acc[TM][N4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < N4; ++j) acc[i][j] = (half4)((half)0);

    for (int k0 = kbeg; k0 < kend; k0 += BK) {
        for (int t = tid; t < ROWS * qa; t += nth) {
            const int r = t / qa;
            const int q = t - r * qa;
            const int gr = row0 + r;
            const int kk = k0 + q * 4;
            half4 v = (half4)((half)0);
            if (gr < M && kk < kend) {
                const __global half* p = A + (long)gr * K + kk;
                if (kk + 3 < kend) v = *((__global const half4*)p);
                else {
                    v.x = p[0];
                    if (kk + 1 < kend) v.y = p[1];
                    if (kk + 2 < kend) v.z = p[2];
                }
            }
            As[r][q] = v;
        }
        for (int t = tid; t < BK * qb; t += nth) {
            const int kr = t / qb;
            const int q = t - kr * qb;
            const int gc = col0 + q * 4;
            const int k = k0 + kr;
            half4 v = (half4)((half)0);
            if (k < kend && gc < N) {
                const __global half* p = B + (long)k * N + gc;
                if (gc + 3 < N) v = *((__global const half4*)p);
                else {
                    v.x = p[0];
                    if (gc + 1 < N) v.y = p[1];
                    if (gc + 2 < N) v.z = p[2];
                }
            }
            Bs[kr][q] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
        for (int k4 = 0; k4 < BK / 4; ++k4) {
            half4 a[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[ly * TM + i][k4];
#pragma unroll
            for (int j = 0; j < N4; ++j) {
                const int c = lx * N4 + j;
                const half4 b0 = Bs[k4 * 4 + 0][c];
                const half4 b1 = Bs[k4 * 4 + 1][c];
                const half4 b2 = Bs[k4 * 4 + 2][c];
                const half4 b3 = Bs[k4 * 4 + 3][c];
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    half4 t0 = mad((half4)(a[i].x), b0, acc[i][j]);
                    t0 = mad((half4)(a[i].y), b1, t0);
                    t0 = mad((half4)(a[i].z), b2, t0);
                    acc[i][j] = mad((half4)(a[i].w), b3, t0);
                }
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
            float4 f = convert_float4(acc[i][j]);
            const int lim = (N - gc) < 4 ? (N - gc) : 4;
            __global float* o = C + off + (long)gr * N + gc;
            if (lim == 4) vstore4(f, 0, o);
            else {
                for (int q = 0; q < lim; ++q) {
                    o[q] = q == 0 ? f.x : q == 1 ? f.y : q == 2 ? f.z : f.w;
                }
            }
        }
    }
}
"""


CAST_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// fp32 -> fp16（GEMM 前置转换，激活只有 M*K 个元素，成本可忽略）
__kernel void cast_f16(__global const float* __restrict__ x,
                       __global half* __restrict__ y, const int n)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = (half)x[i];
}
"""


IM2COLH_SRC = r"""
// S7-7：im2col 直接产出 half 列矩阵，喂给 gemm_hh（Conv 的 fp16 路径）。
// 单独一份是为了不碰 fp32 路径（那条约 0.153x，保留作对照与回滚）。
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__kernel void im2col_h(__global const float* __restrict__ x, __global half* __restrict__ col,
                       const int C, const int H, const int W,
                       const int KH, const int KW, const int stride, const int pad,
                       const int OH, const int OW, const int ksz,
                       const int kpad, const int total)
{
    const int i = get_global_id(0);
    if (i >= total) return;
    // S7-14：kpad 是 4 的倍数（ksz=147 补成 148），多出来的列写 0，
    // 权重侧同样补 0，于是 half4 向量载入成立、conv1 也能走 fp16 路径。
    const int kk = i % kpad;
    const int row = i / kpad;
    const int ow = row % OW;
    const int oh = (row / OW) % OH;
    const int n  = row / (OW * OH);
    const int kx = kk % KW;
    const int ky = (kk / KW) % KH;
    const int c  = kk / (KW * KH);
    const int iy = oh * stride + ky - pad;
    const int ix = ow * stride + kx - pad;
    half v = (half)0;
    if (kk < ksz && iy >= 0 && iy < H && ix >= 0 && ix < W)
        v = (half)x[((long)n * C + c) * H * W + iy * W + ix];
    col[i] = v;
}
"""


CONV3_SRC = r"""
// S7-9：小空间 3x3 直接卷积（fp16 输入/权重，fp32 累加）。
//
// 针对 resnet layer3/layer4：H=14/7、Cin=256/512、Cout=256/512。
// im2col 在这两个分辨率上的问题是 9x 写放大 + M 太小（7x7 只有 49 行），
// 一个 work-group 只占 8 个 CU。这里换一种分法：
//   - 一个 work-group = OCT 个输出通道 x 整个空间（threads 一一对应像素）
//   - 整个输入块搬进 local（H<=14 时 (H+2)^2*CB 个 half，8KB 以内）
//   - 权重按 (oc, c, ky, kx) 流式广播读，每个权重只读一次、被 49/196 个像素复用
//
// 每个线程：acc[OCT] 个 float 累加器，Cin*9*OCT 次 FMA。
#define CB 16
#define OCT 8
#define PLANE 256
#define MAXT 256

__kernel __attribute__((reqd_work_group_size(MAXT, 1, 1)))
void conv3x3_small(const int Cin, const int H, const int Cout,
                   __global const half* __restrict__ X,     // (Cin,H,H)
                   __global const half* __restrict__ W,     // (Cin,3,3,Cout)，oc 连续
                   __global const float* __restrict__ bias, // 可空
                   __global const float* __restrict__ res,  // 可空
                   __global float* __restrict__ Y,          // (Cout,H,H)
                   const int do_relu)
{
    __local half xs[CB * PLANE];

    const int t = get_local_id(0);
    const int ocbase = get_group_id(0) * OCT;
    const int HW = H * H;
    const int HP = H + 2;
    const int HWP = HP * HP;
    const int oy = t / H;
    const int ox = t - oy * H;

    float acc[OCT];
#pragma unroll
    for (int o = 0; o < OCT; ++o) acc[o] = 0.0f;

    for (int c0 = 0; c0 < Cin; c0 += CB) {
        const int cb = (Cin - c0) < CB ? (Cin - c0) : CB;
        // 搬入带 pad 的输入平面（t >= HW 的线程也参与搬运，否则会漏块）
        for (int i = t; i < cb * HWP; i += MAXT) {
            const int pl = i / HWP;
            const int r = i - pl * HWP;
            const int py = r / HP;
            const int px = r - py * HP;
            const int iy = py - 1;
            const int ix = px - 1;
            half v = (half)0;
            if (iy >= 0 && iy < H && ix >= 0 && ix < H)
                v = X[(long)(c0 + pl) * HW + iy * H + ix];
            xs[pl * PLANE + r] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int c = 0; c < cb; ++c) {
            // oc 放在最后一维：8 个通道的权重是连续的 16B，一次合并载入
            const __global half* wbase =
                W + (((long)(c0 + c) * 9) + 0) * Cout + ocbase;
#pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
#pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    const half xv = xs[c * PLANE + (oy + ky) * HP + (ox + kx)];
                    const float xf = (float)xv;
                    const __global half* wp = wbase + (ky * 3 + kx) * Cout;
#pragma unroll
                    for (int o = 0; o < OCT; ++o)
                        acc[o] = mad(xf, (float)wp[o], acc[o]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (t < HW) {
#pragma unroll
        for (int o = 0; o < OCT; ++o) {
            const int oc = ocbase + o;
            float v = acc[o];
            if (bias != 0) v += bias[oc];
            const long idx = (long)oc * HW + t;
            if (res != 0) v += res[idx];
            if (do_relu) v = fmax(v, 0.0f);
            Y[idx] = v;
        }
    }
}
"""


# S7-10：自动扫参选出的两档变体（每个都通过 numpy 校验，见 bench/s7_gemm_autotune.py）。
# 注意：TM/TN 不与 4 对齐的配置实测数值错误（cos≈0.707，相当于少算一半 K），
# 脚本里用「NaN 预填 + cos 校验」把它们挡掉了，这里只保留验证过的三档。
GEMMH_BK32_SRC = GEMMH_SRC.replace("#define BK 16", "#define BK 32")   # N 大、K 短（FFN）
GEMMH_TM8_SRC = GEMMH_SRC.replace("#define TM 4", "#define TM 8")      # M 大（512+），tile 128x64
GEMMH_TS8_SRC = GEMMH_SRC.replace("#define TS 16", "#define TS 8")      # 中等 M，tile 32x32


# S7-11：outer-product 寄存器分块 GEMM。
# 相比 GEMMH_SRC：local 存 float（转换只在载入做一次）、累加器 TM×TN、
# load:FMA 从 1:2 提到 1:4；同时修掉旧内核 `__local half4 Bs[BK/4][COLS/4]`
# 少了 4 倍声明、靠局部内存布局侥幸正确的越界问题（TN=8 时直接算错 cos 0.707）。
# 同轮 A/B（bench/s7_gemm_ab2.py）：7x7 卷积 1.08x、14x14 1.16x、FFN 1.48x、512x3072 4.37x。
GEMMO_SRC = """
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define TS 16
#define TM 4
#define TN 4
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

GEMMO_TM4_SRC = GEMMO_SRC                                  # tile 64x64，小 M 用
GEMMO_TM8_SRC = GEMMO_SRC.replace("#define TM 4", "#define TM 8")   # tile 128x64


# S7-12：把 split-K 挂到 grid.z 的 GEMM。多个 launch 的 split-K 会被 21us/次
# 的启动开销吃掉（16 split = 336us），这里一个 kernel 里铺开 ksplit 倍工作组，
# 各自算一段 K 写自己的 plane，再由 reduce_n 求和。
GEMMO_SK_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define TS 16
#define TM @TM@
#define TN 4
#define N4 (TN / 4)
#define BK 16
#define ROWS (TS * TM)
#define COLS (TS * TN)

__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void gemm_sk(const int M, const int N, const int K,
             const int ksplits,
             __global const half* __restrict__ A,
             __global const half* __restrict__ B,
             __global float* __restrict__ C)
{
    __local float As[ROWS][BK];
    __local float Bs[BK][COLS];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * TS + lx;
    const int nth = TS * TS;
    const int row0 = get_group_id(1) * ROWS;
    const int col0 = get_group_id(0) * COLS;

    const int z = get_group_id(2);
    const int kper = ((K + ksplits - 1) / ksplits + BK - 1) / BK * BK;
    const int kbeg = min(z * kper, K);
    const int kend = min(kbeg + kper, K);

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

    const long off = (long)z * M * N;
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

GEMMO_SK_TM4_SRC = GEMMO_SK_SRC.replace("@TM@", "4")
GEMMO_SK_TM8_SRC = GEMMO_SK_SRC.replace("@TM@", "8")


_GEMM_SK_CACHE = {}


def gemm_sk_src(tm=4, tn=4):
    """按 tile 形状取 gemm_sk 源（同一 (tm,tn) 只替换一次）。

    load:FMA 由 TM/TN 决定：4/4 是 1:2，4/8 是 1:2.67，8/8 是 1:4。
    TN 加宽同时把 A 的重复读次数按比例减少（列 tile 数 = Cout / (16*TN)）。
    """
    key = (tm, tn)
    if key not in _GEMM_SK_CACHE:
        _GEMM_SK_CACHE[key] = (GEMMO_SK_SRC.replace("@TM@", str(tm))
                               .replace("#define TN 4", "#define TN %d" % tn))
    return _GEMM_SK_CACHE[key]


# S7-15：首层专用直接卷积（Cin 很小、权重整块塞得进 local）。
#
# conv1 在 im2col 路径上的问题是流量而不是算力：M=12544、K=147，col 矩阵 3.7MB 写 +
# 3.7MB 读，col2im 再读 3.2MB 写 3.2MB，合计 ~17MB，下限 230us 而实测 660us。
# 这里 Cin*KH*KW*Cout = 3*7*7*64 = 9408 个 half 只有 18.8KB，一个 work-group 全量搬进
# local，每个线程算 OCT 个输出通道的同一个像素：147 次全局载入换 147*OCT 次 FMA，
# 权重从 local 用 half4 读，完全不产生 col 矩阵。
CONV_WL_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define OCT 8
#define TPB 256
#define WLEN 9472

__kernel __attribute__((reqd_work_group_size(TPB, 1, 1)))
void conv_wlocal(const int Cin, const int H, const int W, const int Cout,
                 const int KH, const int KW, const int stride, const int pad,
                 const int OH, const int OW,
                 __global const float* __restrict__ x,
                 __global const half* __restrict__ w,
                 __global const float* __restrict__ bias,
                 __global const float* __restrict__ resb,
                 __global float* __restrict__ y,
                 const int do_relu)
{
    __local half wl[WLEN];
    const int tid = get_local_id(0);
    const int ks = Cin * KH * KW;
    const int nw = ks * Cout;
    const int nth = TPB;
    for (int t = tid; t < nw; t += nth) wl[t] = w[t];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int p = get_global_id(0);
    if (p >= OH * OW) return;
    const int ob = get_group_id(1) * OCT;
    if (ob >= Cout) return;

    const int oh = p / OW;
    const int ow = p - oh * OW;

    float4 a0 = (float4)(0.0f);
    float4 a1 = (float4)(0.0f);
    for (int c = 0; c < Cin; ++c) {
        for (int ky = 0; ky < KH; ++ky) {
            const int iy = oh * stride + ky - pad;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < KW; ++kx) {
                const int ix = ow * stride + kx - pad;
                if (ix < 0 || ix >= W) continue;
                const int k = (c * KH + ky) * KW + kx;
                const float v = x[(c * H + iy) * W + ix];
                const half4 h0 = *((__local const half4*)(wl + k * Cout + ob));
                const half4 h1 = *((__local const half4*)(wl + k * Cout + ob + 4));
                a0 += (float4)(v) * convert_float4(h0);
                a1 += (float4)(v) * convert_float4(h1);
            }
        }
    }

    const int plane = OH * OW;
    float r0[4] = {a0.x, a0.y, a0.z, a0.w};
    float r1[4] = {a1.x, a1.y, a1.z, a1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int oc = ob + j;
        if (oc >= Cout) break;
        float v = (j < 4 ? r0[j] : r1[j - 4]);
        if (bias) v += bias[oc];
        if (resb) v += resb[(long)oc * plane + p];
        if (do_relu) v = v > 0.0f ? v : 0.0f;
        y[(long)oc * plane + p] = v;
    }
}
"""


# S7-16：LayerNormalization（bert/whisper/qwen 共用）。一行一个 work-group，
# 256 线程做 sum / sum_sq 的归约，再按 (x-mean)*rsqrt(var+eps)*gamma+beta 写回。
LN_SRC = r"""
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void layernorm_k(__global const float* __restrict__ x,
                 __global const float* __restrict__ gamma,
                 __global const float* __restrict__ beta,
                 __global float* __restrict__ y,
                 const int D, const float eps)
{
    __local float s1[256];
    __local float s2[256];
    const int r = get_group_id(0);
    const int tid = get_local_id(0);
    const __global float* xr = x + (long)r * D;

    float sum = 0.0f, sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = xr[i];
        sum += v;
        sq += v * v;
    }
    s1[tid] = sum;
    s2[tid] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            s1[tid] += s1[tid + step];
            s2[tid] += s2[tid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = s1[0] / (float)D;
    const float var = s2[0] / (float)D - mean * mean;
    const float inv = rsqrt(var + eps);
    __global float* yr = y + (long)r * D;
    for (int i = tid; i < D; i += 256)
        yr[i] = (xr[i] - mean) * inv * gamma[i] + beta[i];
}
"""

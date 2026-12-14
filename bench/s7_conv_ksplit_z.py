"""S7-12b：split-K 挂到 grid.z（单次 launch），层级别扫参。

上一版每个 split 一次 launch，16 次启动就吃掉 336us（21us/次），把收益抹平。
这版把 split 做成 group_id(2)：一个 kernel 里铺开 ksplit 倍工作组，写各自的 plane，
再由一个 reduce_n 求和。kernel 仍需与 GEMMO_SRC 同构（float local + TM×TN 累加）。
"""
import json
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl.kernels import GEMM2_SRC, IM2COLH_SRC, IM2COL_SRC, _round

SK_SRC = r"""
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

CFGS = [(56, 128, 128), (28, 256, 256), (14, 512, 512), (7, 512, 512)]
KS = [1, 2, 4, 8, 16, 32]
KH = KW = 3


def ref_conv(x, w, OH, OW, kh, stride, pad, Cout, ksz):
    xf = np.zeros((1, x.shape[1], x.shape[2] + 2 * pad, x.shape[3] + 2 * pad), np.float32)
    xf[0, :, pad:pad + x.shape[2], pad:pad + x.shape[3]] = x[0].astype(np.float32)
    out = np.zeros((Cout, OH, OW), np.float32)
    wf = w.astype(np.float32)
    for oy in range(OH):
        for ox in range(OW):
            patch = xf[0, :, oy * stride:oy * stride + kh, ox * stride:ox * stride + KW]
            out[:, oy, ox] = np.tensordot(wf, patch, axes=([1, 2, 3], [0, 1, 2]))
    return out


cl = CL()
pim = cl.program(IM2COLH_SRC)
pre = cl.program(GEMM2_SRC)
pout = cl.program(IM2COL_SRC)
progs = {4: cl.program(SK_SRC.replace("@TM@", "4")), 8: cl.program(SK_SRC.replace("@TM@", "8"))}

res = []
for H, Cin, Cout in CFGS:
    stride, pad = 1, 1
    OH = OW = H
    M = OH * OW
    ksz = Cin * KH * KW
    rng = np.random.RandomState(0)
    x = (rng.randn(1, Cin, H, H) * 0.2).astype(np.float16)
    w = (rng.randn(Cout, Cin, KH, KW) * 0.1).astype(np.float16)
    ref = ref_conv(x, w, OH, OW, KH, stride, pad, Cout, ksz)

    xb = cl.buffer(x)
    wtb = cl.buffer(np.ascontiguousarray(w.astype(np.float32).reshape(Cout, ksz).T.astype(np.float16)))
    colb = cl.buffer(nbytes=M * ksz * 2, shape=(M, ksz))
    gbuf = cl.buffer(nbytes=M * Cout * 4, shape=(M, Cout))
    ws = cl.buffer(nbytes=max(KS) * M * Cout * 4, shape=(max(KS), M, Cout))
    yout = cl.buffer(nbytes=M * Cout * 4, shape=(1, Cout, OH, OW))

    tm = 4 if M <= 64 else 8
    rows, cols = (64, 64) if M <= 64 else (128, 64)
    pg = progs[tm]
    gx = ((Cout + cols - 1) // cols) * 16
    gy = ((M + rows - 1) // rows) * 16
    base_groups = (gx // 16) * (gy // 16)

    row = {"H": H, "M": M, "Cout": Cout, "ksz": ksz, "groups1": base_groups}
    t1 = None
    for ks in KS:
        def once():
            pim("im2col_h", [xb, colb, Cin, H, H, KH, KW, stride, pad, OH, OW, ksz, M * ksz],
                (_round(M * ksz, 256),), (256,))
            pg("gemm_sk", [M, Cout, ksz, ks, colb, wtb, ws], (gx, gy, ks), (16, 16, 1))
            pre("reduce_n", [ws, gbuf, M * Cout, ks], (_round(M * Cout, 256),), (256,))
            pout("col2im_out", [gbuf, None, None, yout, Cout, OH, OW, M * Cout, 0],
                 (_round(M * Cout, 256),), (256,))

        yout.write(np.full((1, Cout, OH, OW), np.nan, np.float32))
        once()
        cl.finish()
        got = yout.read()[0]
        cos = float(np.dot(got.ravel(), ref.ravel()) /
                    (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
        once()
        cl.finish()
        t0 = time.perf_counter()
        for _ in range(6):
            once()
        cl.finish()
        us = (time.perf_counter() - t0) / 6 * 1e6
        if t1 is None:
            t1 = us
        row[f"ks{ks}"] = {"us": round(us, 1), "cos": round(cos, 6),
                          "groups": base_groups * ks, "speedup": round(t1 / us, 3)}
        print(json.dumps({"H": H, "ksplit": ks, "groups": base_groups * ks,
                          "us": round(us, 1), "cos": round(cos, 6),
                          "vs_ks1": round(t1 / us, 3)}, ensure_ascii=False))
    res.append(row)

json.dump(res, open("bench/s7_conv_ksplit_z.json", "w"), indent=1)

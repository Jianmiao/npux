"""S7 Conv 分块扫参：输出通道块 x 输出列块。

现在 OCB=4/OWB=4，每个 tap 是「4 输入 + 4 权重 -> 16 FMA」，载荷比 2:1，落在 OV 的 0.61-0.79x。
OCB=8/OWB=8 能到 4:1，代价是 64 个累加器。
"""
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.cl import CL

TMPL = r"""
#define OCB %(OCB)d
#define OWB %(OWB)d

__kernel void conv2d(const int N, const int Cin, const int H, const int W,
                     const int Cout, const int KH, const int stride, const int pad,
                     const int group,
                     __global const float* __restrict__ x,
                     __global const float* __restrict__ wgt,
                     __global const float* __restrict__ bias,
                     __global float* __restrict__ y)
{
    const int OH = (H + 2 * pad - KH) / stride + 1;
    const int OW = (W + 2 * pad - KH) / stride + 1;

    const int ow0 = get_global_id(0) * OWB;
    const int oc0 = get_global_id(1) * OCB;
    const int nz = get_global_id(2);
    const int oh = nz %% OH;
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
"""


def ref_conv(x, w, stride, pad):
    n, cin, h, wd = x.shape
    cout, cg, kh, kw = w.shape
    grp = cin // cg
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(2, 3))
    win = win[:, :, ::stride, ::stride]
    oh, ow = win.shape[2], win.shape[3]
    out = np.empty((n, cout, oh, ow), np.float32)
    og = cout // grp
    for g in range(grp):
        blk = win[:, g * cg:(g + 1) * cg]
        wg = w[g * og:(g + 1) * og]
        out[:, g * og:(g + 1) * og] = np.einsum("ncijkl,ockl->noij", blk, wg, optimize=True)
    return out


CASES = [
    ("resnet-conv1 3x224->64 k7s2", (1, 3, 224, 224), (64, 3, 7, 7), 2, 3),
    ("resnet-stage2 64x56->64 k3s1", (1, 64, 56, 56), (64, 64, 3, 3), 1, 1),
    ("mobilenet-dw 32x112 k3s1", (1, 32, 112, 112), (32, 1, 3, 3), 1, 1),
]
CONFIGS = [(4, 4), (8, 4), (4, 8), (8, 8)]

cl = CL()
print("CL:", cl.platform_name, "/", cl.device_name)
rng = np.random.default_rng(7)

for name, xs, ws, stride, pad in CASES:
    x = (rng.standard_normal(xs) * 0.2).astype(np.float32)
    w = (rng.standard_normal(ws) * 0.1).astype(np.float32)
    group = xs[1] // ws[1]
    ref = ref_conv(x, w, stride, pad)
    flops = 2.0 * ref.size * (xs[1] // group) * ws[2] * ws[3]
    print(f"\n== {name}  输出{ref.shape}  {flops / 1e6:.1f} MFLOP ==")
    xb = cl.buffer(x)
    wb = cl.buffer(w)
    yb = cl.buffer(nbytes=ref.nbytes, shape=ref.shape)
    for ocb, owb in CONFIGS:
        try:
            prog = cl.program(TMPL % {"OCB": ocb, "OWB": owb})
        except Exception as e:
            print(f"  {ocb}x{owb}: 编译失败 {str(e)[:100]}")
            continue
        gsz = ((ref.shape[3] + owb - 1) // owb,
               (ref.shape[1] + ocb - 1) // ocb,
               ref.shape[0] * ref.shape[2])
        try:
            for _ in range(3):
                prog("conv2d", [xs[0], xs[1], xs[2], xs[3], ws[0], ws[2], stride, pad,
                                group, xb, wb, None, yb], gsz)
            cl.finish()
            err = float(np.abs(yb.read() - ref).max())
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                prog("conv2d", [xs[0], xs[1], xs[2], xs[3], ws[0], ws[2], stride, pad,
                                group, xb, wb, None, yb], gsz)
                cl.finish()
                ts.append((time.perf_counter() - t0) * 1e6)
            ts.sort()
            us = ts[len(ts) // 2]
            print(f"  OCB={ocb} OWB={owb}: {us:8.1f} us  {flops / (us * 1e-6) / 1e9:6.1f} GFLOPS  err={err:.2e}")
        except Exception as e:
            print(f"  OCB={ocb} OWB={owb}: 失败 {type(e).__name__} {str(e)[:100]}")
    xb.release()
    wb.release()
    yb.release()

cl.release()

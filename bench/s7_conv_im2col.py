"""S7-5：im2col + GEMM 卷积 vs 现有直接卷积。

靶子：resnet 的 7x7x512 层（直接卷积单层 8ms，231 MFLOP，等效 29 GFLOPS）。
对照组：56x56 的 3x3/64ch（直接卷积 0.66× OV，是目前最好的直接卷积场景）。
判据：同轮交错的中位数比值。
"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl import kernels as K

# (N, Cin, H, W, Cout, K, stride, pad)
CASES = [
    ("resnet_7x7_512", 1, 512, 7, 7, 512, 3, 1, 1),
    ("resnet_14x14_512", 1, 512, 14, 14, 512, 3, 1, 1),
    ("stage2_56x56_64", 1, 64, 56, 56, 64, 3, 1, 1),
    ("conv1_112x112_64", 1, 3, 224, 224, 64, 7, 2, 3),
]
ROUNDS, ITERS = 5, 5


def ref_conv(x, w, bias, stride, pad):
    N, C, H, W = x.shape
    Co, _, KH, KW = w.shape
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out = np.zeros((N, Co, OH, OW), np.float32)
    for oh in range(OH):
        for ow in range(OW):
            patch = xp[:, :, oh * stride:oh * stride + KH, ow * stride:ow * stride + KW]
            out[:, :, oh, ow] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3]))
    return out + bias.reshape(1, -1, 1, 1)


def main():
    cl = CL()
    rng = np.random.RandomState(0)
    rows = []
    for (name, N, Cin, H, W, Cout, k, s, p) in CASES:
        x = rng.randn(N, Cin, H, W).astype(np.float32)
        w = (rng.randn(Cout, Cin, k, k) * 0.05).astype(np.float32)
        b = rng.randn(Cout).astype(np.float32)
        ref = ref_conv(x, w, b, s, p)

        y1 = K.conv2d(cl, x, w, b, s, p)
        e1 = float(np.abs(y1 - ref).max())
        y2 = K.conv2d_im2col(cl, x, w, b, s, p, ksplit=1)
        e2 = float(np.abs(y2 - ref).max())
        y3 = K.conv2d_im2col(cl, x, w, b, s, p, ksplit=4)
        e3 = float(np.abs(y3 - ref).max())

        # 预分配 buffer，避免计时含分配
        xb = cl.buffer(x)
        wb = cl.buffer(w)
        bb = cl.buffer(b)
        wmat = np.ascontiguousarray(w.reshape(Cout, Cin * k * k).T)
        wtb = cl.buffer(wmat)
        yb = cl.buffer(nbytes=y1.nbytes, shape=y1.shape)
        OH, OW = y1.shape[2:]
        colb = cl.buffer(nbytes=N * OH * OW * Cin * k * k * 4,
                         shape=(N * OH * OW, Cin * k * k))
        gb = cl.buffer(nbytes=y1.nbytes, shape=(N * OH * OW, Cout))
        ws = cl.buffer(nbytes=4 * y1.nbytes, shape=(4, N * OH * OW, Cout))
        pg = cl.program(K.GEMM2_SRC)
        pc = cl.program(K.CONV_SRC)
        pi = cl.program(K.IM2COL_SRC)
        M = N * OH * OW
        ksz = Cin * k * k

        def direct():
            if Cin == Cout and k > 1 and False:
                pass
            pc("conv2d", [N, Cin, H, W, Cout, k, s, p, 1, xb, wb, bb, yb],
               ((OW + K.OWB - 1) // K.OWB, (Cout + K.OCB - 1) // K.OCB, N * OH))
            cl.finish()

        def im2col(split):
            pi("im2col_k", [xb, colb, Cin, H, W, k, k, s, p, OH, OW, ksz, M * ksz],
               (((M * ksz + 255) // 256) * 256,), (256,))
            gx = ((Cout + 63) // 64) * 16
            gy = ((M + 63) // 64) * 16
            if split > 1:
                kper = ((ksz + split - 1) // split + 15) // 16 * 16
                for q in range(split):
                    kb = min(q * kper, ksz)
                    ke = min(kb + kper, ksz)
                    pg("gemm_k", [M, Cout, ksz, kb, ke, colb, wtb, ws, q], (gx, gy), (16, 16))
                tot = M * Cout
                pg("reduce_n", [ws, gb, tot, split], (((tot + 255) // 256) * 256,), (256,))
            else:
                pg("gemm_k", [M, Cout, ksz, 0, ksz, colb, wtb, gb, 0], (gx, gy), (16, 16))
            pi("col2im_out", [gb, bb, yb, Cout, OH, OW, M * Cout],
               (((M * Cout + 255) // 256) * 256,), (256,))
            cl.finish()

        def timed(fn):
            fn()
            ts = []
            for _ in range(ITERS):
                t0 = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - t0) * 1e6)
            return statistics.median(ts)

        d1, d2, d4, ratios = [], [], [], []
        for _ in range(ROUNDS):
            a = timed(direct)
            c = timed(lambda: im2col(1))
            e = timed(lambda: im2col(4))
            d1.append(a)
            d2.append(c)
            d4.append(e)
            ratios.append(a / e)
        row = {"case": name, "shape": [N, Cin, H, W, Cout, k, s, p],
               "direct_us": round(statistics.median(d1), 1),
               "im2col_us": round(statistics.median(d2), 1),
               "im2col_k4_us": round(statistics.median(d4), 1),
               "gain_k4": round(statistics.median(ratios), 3),
               "err_direct": f"{e1:.1e}", "err_im2col": f"{e2:.1e}", "err_k4": f"{e3:.1e}"}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
        for t in (xb, wb, bb, wtb, yb, colb, gb, ws):
            t.release()

    with open(r"bench\s7_conv_im2col.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

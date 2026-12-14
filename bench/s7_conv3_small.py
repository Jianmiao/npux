"""S7-9 验证 + 计时：conv3x3_small vs im2col 路径（fp16），同轮交错。"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl import kernels as K

# (H, Cin, Cout) —— resnet layer3 / layer4 的典型形状
CASES = [(7, 512, 512), (14, 512, 512), (14, 256, 256)]
ROUNDS, ITERS = 5, 5


def ref_conv3(x, w, pad=1):
    C, H, _ = x.shape
    Co = w.shape[0]
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    out = np.zeros((Co, H, H), np.float32)
    for i in range(H):
        for j in range(H):
            p = xp[:, i:i + 3, j:j + 3]
            out[:, i, j] = np.tensordot(p, w, axes=([0, 1, 2], [1, 2, 3]))
    return out


def main():
    cl = CL()
    rng = np.random.RandomState(0)
    rows = []
    for (H, Cin, Cout) in CASES:
        x = (rng.randn(Cin, H, H) * 0.3).astype(np.float32)
        w = (rng.randn(Cout, Cin, 3, 3) * 0.05).astype(np.float32)
        b = rng.randn(Cout).astype(np.float32)
        ref = ref_conv3(x, w) + b.reshape(-1, 1, 1)

        xh = cl.buffer(x.astype(np.float16).ravel())
        xb32 = cl.buffer(x)   # im2col_h 读的是 fp32 输入，写 half 列矩阵
        wh = cl.buffer(np.ascontiguousarray(w.transpose(1, 2, 3, 0)).astype(np.float16).ravel())
        bb = cl.buffer(b)
        y = cl.buffer(nbytes=Cout * H * H * 4, shape=(Cout, H, H))
        p = cl.program(K.CONV3_SRC)
        groups = Cout // 8

        def run3():
            p("conv3x3_small", [Cin, H, Cout, xh, wh, bb, None, y, 0],
              (groups * 256,), (256,))
            cl.finish()

        run3()
        got = y.read()
        cos = float(np.dot(got.ravel(), ref.ravel()) /
                    (np.linalg.norm(got) * np.linalg.norm(ref)))

        # im2col 路径（fp16）做对照
        ksz = Cin * 9
        M = H * H
        colb = cl.buffer(nbytes=M * ksz * 2, shape=(M, ksz))
        wtb = cl.buffer(np.ascontiguousarray(w.reshape(Cout, ksz).T.astype(np.float16)))
        gbuf = cl.buffer(nbytes=M * Cout * 4, shape=(M, Cout))
        yb2 = cl.buffer(nbytes=Cout * H * H * 4, shape=(Cout, H, H))
        pi = cl.program(K.IM2COLH_SRC)
        pg = cl.program(K.GEMMH_SRC)
        pc = cl.program(K.IM2COL_SRC)

        def run_im2col():
            pi("im2col_h", [xb32, colb, Cin, H, H, 3, 3, 1, 1, H, H, ksz, M * ksz],
               (K._round(M * ksz, 256),), (256,))
            pg("gemm_h", [M, Cout, ksz, 0, ksz, colb, wtb, gbuf, 0],
               (((Cout + 63) // 64) * 16, ((M + 63) // 64) * 16), (16, 16))
            pc("col2im_out", [gbuf, bb, None, yb2, Cout, H, H, M * Cout, 0],
               (K._round(M * Cout, 256),), (256,))
            cl.finish()

        run_im2col()
        got2 = yb2.read()
        c2 = float(np.dot(got2.ravel(), ref.ravel()) / (np.linalg.norm(got2) * np.linalg.norm(ref)))
        print(f"  H={H} cos_conv3={cos:.8f} cos_im2col={c2:.8f}")
        assert np.abs(got2 - got).max() < 1e-2, np.abs(got2 - got).max()

        def timed(fn):
            ts = []
            for _ in range(ITERS):
                t0 = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - t0) * 1e6)
            return statistics.median(ts)

        t3, t2, ratios = [], [], []
        for _ in range(ROUNDS):
            a = timed(run3)
            c = timed(run_im2col)
            t3.append(a)
            t2.append(c)
            ratios.append(c / a)
        m3, m2 = statistics.median(t3), statistics.median(t2)
        row = {"H": H, "Cin": Cin, "Cout": Cout,
               "conv3_small_us": round(m3, 1), "im2col_us": round(m2, 1),
               "speedup": round(statistics.median(ratios), 3),
               "tflops": round(2.0 * H * H * Cin * 9 * Cout / (m3 * 1e-6) / 1e12, 3),
               "cos": round(cos, 8)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
        for t in (xh, xb32, wh, bb, y, colb, wtb, gbuf, yb2):
            t.release()

    with open(r"bench\s7_conv3_small.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

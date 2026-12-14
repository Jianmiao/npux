"""S7-8：小 M 卷积的 split-K 扫参（7x7x512 是 resnet 最坏情况）。

每档都跑完整链路：im2col_h -> gemm_h(×split) -> reduce_n -> col2im_out，
buffer 预分配，同轮交错，输出比值中位数。
"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl import kernels as K

SPLITS = [1, 2, 4, 8, 16, 32]
ROUNDS, ITERS = 5, 5

# (M 的来源) 用真实层形状：(N, Cin, H, W, Cout, k, s, p)
CASES = [
    ("7x7_512", 1, 512, 7, 7, 512, 3, 1, 1),
    ("14x14_512", 1, 512, 14, 14, 512, 3, 1, 1),
    ("28x28_256", 1, 256, 28, 28, 256, 3, 1, 1),
]


def main():
    cl = CL()
    rng = np.random.RandomState(0)
    out_rows = []
    for (name, N, Cin, H, W, Cout, k, s, p) in CASES:
        x = rng.randn(N, Cin, H, W).astype(np.float32)
        w = (rng.randn(Cout, Cin, k, k) * 0.05).astype(np.float32)
        OH = (H + 2 * p - k) // s + 1
        OW = (W + 2 * p - k) // s + 1
        ksz = Cin * k * k
        M = N * OH * OW

        xb = cl.buffer(x)
        wtb = cl.buffer(np.ascontiguousarray(
            w.reshape(Cout, ksz).T.astype(np.float16)))
        colb = cl.buffer(nbytes=M * ksz * 2, shape=(M, ksz))
        gbuf = cl.buffer(nbytes=M * Cout * 4, shape=(M, Cout))
        yb = cl.buffer(nbytes=N * Cout * OH * OW * 4, shape=(N, Cout, OH, OW))
        pi = cl.program(K.IM2COLH_SRC)
        pg = cl.program(K.GEMMH_SRC)
        pr = cl.program(K.GEMM2_SRC)
        pc = cl.program(K.IM2COL_SRC)
        gx = ((Cout + 63) // 64) * 16
        gy = ((M + 63) // 64) * 16
        tot2 = N * Cout * OH * OW

        wss = {sp: cl.buffer(nbytes=sp * M * Cout * 4, shape=(sp, M, Cout))
               for sp in SPLITS if sp > 1}

        def run(sp):
            pi("im2col_h", [xb, colb, Cin, H, W, k, k, s, p, OH, OW, ksz, M * ksz],
               (K._round(M * ksz, 256),), (256,))
            if sp == 1:
                pg("gemm_h", [M, Cout, ksz, 0, ksz, colb, wtb, gbuf, 0], (gx, gy), (16, 16))
            else:
                kper = ((ksz + sp - 1) // sp + 15) // 16 * 16
                for q in range(sp):
                    kb = min(q * kper, ksz)
                    ke = min(kb + kper, ksz)
                    pg("gemm_h", [M, Cout, ksz, kb, ke, colb, wtb, wss[sp], q],
                       (gx, gy), (16, 16))
                tot = M * Cout
                pr("reduce_n", [wss[sp], gbuf, tot, sp], (K._round(tot, 256),), (256,))
            pc("col2im_out", [gbuf, None, None, yb, Cout, OH, OW, tot2, 0],
               (K._round(tot2, 256),), (256,))
            cl.finish()

        for sp in SPLITS:
            run(sp)

        def timed(sp):
            ts = []
            for _ in range(ITERS):
                t0 = time.perf_counter()
                run(sp)
                ts.append((time.perf_counter() - t0) * 1e6)
            return statistics.median(ts)

        base = None
        res = {}
        for _ in range(ROUNDS):
            for sp in SPLITS:
                t = timed(sp)
                res.setdefault(sp, []).append(t)
                if sp == 1:
                    base = t
        med = {sp: statistics.median(v) for sp, v in res.items()}
        best = min(med, key=med.get)
        row = {"case": name, "M": M, "N": Cout, "K": ksz,
               "us": {str(sp): round(med[sp], 1) for sp in SPLITS},
               "best_split": best, "best_us": round(med[best], 1),
               "gain_vs_split1": round(med[1] / med[best], 3),
               "tflops_at_best": round(2.0 * M * Cout * ksz / (med[best] * 1e-6) / 1e12, 3)}
        out_rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
        for t in [xb, wtb, colb, gbuf, yb] + list(wss.values()):
            t.release()

    with open(r"bench\s7_conv_ksplit.json", "w", encoding="utf-8") as f:
        json.dump(out_rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

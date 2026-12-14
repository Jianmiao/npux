"""S7-6：fp16 存储 GEMM vs fp32 v2 GEMM，同轮交错。

判据：FFN 形状（128x768x3072 / 128x3072x768 / 512x768x3072）的比值中位数，
以及 cos（fp16 输入 + fp32 累加，期望 0.9999+）。
"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl import kernels as K

SHAPES = [(128, 3072, 768), (128, 768, 3072), (512, 3072, 768), (1, 768, 768)]
ROUNDS, ITERS = 5, 5


def main():
    cl = CL()
    rng = np.random.RandomState(0)
    rows = []
    for (M, N, Kd) in SHAPES:
        A32 = rng.randn(M, Kd).astype(np.float32) * 0.2
        B32 = rng.randn(Kd, N).astype(np.float32) * 0.05
        ref = A32 @ B32

        a32, b32 = cl.buffer(A32), cl.buffer(B32)
        c32 = cl.buffer(nbytes=M * N * 4, shape=(M, N))
        a16, b16 = cl.buffer(A32.astype(np.float16)), cl.buffer(B32.astype(np.float16))
        c16 = cl.buffer(nbytes=M * N * 4, shape=(M, N))
        p32 = cl.program(K.GEMM2_SRC)
        p16 = cl.program(K.GEMMH_SRC)
        gx = ((N + 63) // 64) * 16
        gy = ((M + 63) // 64) * 16

        def f32():
            p32("gemm_k", [M, N, Kd, 0, Kd, a32, b32, c32, 0], (gx, gy), (16, 16))
            cl.finish()

        def f16():
            p16("gemm_h", [M, N, Kd, 0, Kd, a16, b16, c16, 0], (gx, gy), (16, 16))
            cl.finish()

        f32()
        f16()
        y32 = c32.read()
        y16 = c16.read()
        cos = float(np.dot(y16.ravel(), ref.ravel()) /
                    (np.linalg.norm(y16) * np.linalg.norm(ref)))

        def timed(fn):
            ts = []
            for _ in range(ITERS):
                t0 = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - t0) * 1e6)
            return statistics.median(ts)

        t32s, t16s, ratios = [], [], []
        for _ in range(ROUNDS):
            a = timed(f32)
            b = timed(f16)
            t32s.append(a)
            t16s.append(b)
            ratios.append(a / b)
        row = {"shape": [M, N, Kd], "fp32_us": round(statistics.median(t32s), 1),
               "fp16_us": round(statistics.median(t16s), 1),
               "speedup": round(statistics.median(ratios), 3),
               "fp16_tflops": round(2.0 * M * N * Kd / (statistics.median(t16s) * 1e-6) / 1e12, 3),
               "cos": round(cos, 8),
               "max_abs": round(float(np.abs(y16 - ref).max()), 5)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
        for t in (a32, b32, c32, a16, b16, c16):
            t.release()

    with open(r"bench\s7_gemmh.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

"""S7-6b：half 累加（gemm_hh）的精度与速度。

三路同轮交错：fp32 gemm_k / fp16 存储 + fp32 累加（gemm_h）/ fp16 全 half（gemm_hh）。
精度参照点：OV GPU 在 fp16 输入下的典型 cos 是 ≥0.9999。
"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl import kernels as K

SHAPES = [(128, 3072, 768), (128, 768, 3072), (512, 3072, 768)]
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
        a16, b16 = cl.buffer(A32.astype(np.float16)), cl.buffer(B32.astype(np.float16))
        c32 = cl.buffer(nbytes=M * N * 4, shape=(M, N))
        ch = cl.buffer(nbytes=M * N * 4, shape=(M, N))
        chh = cl.buffer(nbytes=M * N * 4, shape=(M, N))
        p32 = cl.program(K.GEMM2_SRC)
        ph = cl.program(K.GEMMH_SRC)
        phh = cl.program(K.GEMMHH_SRC)
        gx = ((N + 63) // 64) * 16
        gy = ((M + 63) // 64) * 16

        def f32():
            p32("gemm_k", [M, N, Kd, 0, Kd, a32, b32, c32, 0], (gx, gy), (16, 16))
            cl.finish()

        def f16():
            ph("gemm_h", [M, N, Kd, 0, Kd, a16, b16, ch, 0], (gx, gy), (16, 16))
            cl.finish()

        def fhh():
            phh("gemm_hh", [M, N, Kd, a16, b16, chh], (gx, gy), (16, 16))
            cl.finish()

        for f in (f32, f16, fhh):
            f()

        def cos_of(buf):
            y = buf.read()
            return float(np.dot(y.ravel(), ref.ravel()) / (np.linalg.norm(y) * np.linalg.norm(ref)))

        def timed(fn):
            ts = []
            for _ in range(ITERS):
                t0 = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - t0) * 1e6)
            return statistics.median(ts)

        t1, t2, t3 = [], [], []
        for _ in range(ROUNDS):
            t1.append(timed(f32))
            t2.append(timed(f16))
            t3.append(timed(fhh))
        m1, m2, m3 = (statistics.median(t) for t in (t1, t2, t3))
        row = {"shape": [M, N, Kd],
               "fp32_us": round(m1, 1), "fp16acc32_us": round(m2, 1), "fp16acc16_us": round(m3, 1),
               "sp_h": round(m1 / m2, 3), "sp_hh": round(m1 / m3, 3),
               "tf_hh": round(2.0 * M * N * Kd / (m3 * 1e-6) / 1e12, 3),
               "cos_h": round(cos_of(ch), 8), "cos_hh": round(cos_of(chh), 8)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
        for t in (a32, b32, a16, b16, c32, ch, chh):
            t.release()

    with open(r"bench\s7_gemmh2.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

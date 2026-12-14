"""S7-4：split-K 到底赚不赚，用正式 kernel（K.gemm）同轮交错量。

整机在漂（同一配置两次测差 2.4×），所以只认同轮交错的中位数与比值。
"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl import kernels as K

SHAPES = [(128, 3072, 768), (128, 768, 3072), (512, 768, 3072)]
ROUNDS, ITERS = 7, 5

cl = CL()
prog = cl.program(K.GEMM2_SRC)
rng = np.random.RandomState(0)
out = []

for (M, Kd, N) in SHAPES:
    A = rng.randn(M, Kd).astype(np.float32)
    B = rng.randn(Kd, N).astype(np.float32)
    ab, bb = cl.buffer(A), cl.buffer(B)
    cb = cl.buffer(nbytes=M * N * 4, shape=(M, N))
    ws = cl.buffer(nbytes=2 * M * N * 4, shape=(2, M, N))
    ref = A @ B
    errs = {}
    for sp in (1, 2):
        K.gemm(cl, A, B, program=prog, abuf=ab, bbuf=bb, cbuf=cb, do_read=False, ksplit=sp, ws=ws)
        cl.finish()
        errs[sp] = float(np.abs(cb.read() - ref).max())

    def t(sp):
        ts = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            K.gemm(cl, A, B, program=prog, abuf=ab, bbuf=bb, cbuf=cb,
                   do_read=False, ksplit=sp, ws=ws)
            cl.finish()
            ts.append((time.perf_counter() - t0) * 1e6)
        return statistics.median(ts)

    r1, r2, ratios = [], [], []
    for _ in range(ROUNDS):
        a = t(1)
        b = t(2)
        r1.append(a)
        r2.append(b)
        ratios.append(a / b)
    m1, m2 = statistics.median(r1), statistics.median(r2)
    row = {"shape": [M, Kd, N], "split1_us": round(m1, 1), "split2_us": round(m2, 1),
           "gain": round(statistics.median(ratios), 3),
           "err_split1": f"{errs[1]:.1e}", "err_split2": f"{errs[2]:.1e}"}
    out.append(row)
    print(json.dumps(row, ensure_ascii=False))
    for b in (ab, bb, cb, ws):
        b.release()

with open(r"bench\s7_splitk.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

"""S7-11 A/B：gemm_o(16/8/4) vs GEMMH_SRC 基线，同进程交错计时。"""
import json
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl.kernels import GEMMH_SRC
from s7_outer_src import SRC

SHAPES = [(49, 512, 4608), (196, 512, 4608), (128, 3072, 768), (512, 3072, 768)]
TS, TM, TN = 16, 8, 4
SRC_O = SRC.replace("@TS@", str(TS)).replace("@TM@", str(TM)).replace("@TN@", str(TN))

cl = CL()
rng = np.random.RandomState(0)
p_old = cl.program(GEMMH_SRC)
p_new = cl.program(SRC_O)
out = []

for M, N, K in SHAPES:
    A = (rng.randn(M, K) * 0.1).astype(np.float16)
    B = (rng.randn(K, N) * 0.1).astype(np.float16)
    ref = A.astype(np.float32) @ B.astype(np.float32)
    ab, bb = cl.buffer(A), cl.buffer(B)
    cb = cl.buffer(nbytes=M * N * 4, shape=(M, N))
    go = ((((N + 63) // 64) * 16), (((M + 63) // 64) * 16))
    gn = ((((N + TS * TN - 1) // (TS * TN)) * 16), (((M + TS * TM - 1) // (TS * TM)) * 16))
    r = {"shape": [M, N, K]}
    for name, prog, args, gs in (("old", p_old, None, go), ("new", p_new, None, gn)):
        cb.write(np.full((M, N), np.nan, np.float32))
        a = [M, N, K, 0, K, ab, bb, cb, 0]
        prog("gemm_h" if name == "old" else "gemm_o", a, gs, (16, 16))
        cl.finish()
        got = cb.read()
        r[name + "_cos"] = round(float(np.dot(got.ravel(), ref.ravel()) /
                                       (np.linalg.norm(got) * np.linalg.norm(ref))), 7)
    t_old, t_new = [], []
    for _ in range(5):
        t0 = time.perf_counter()
        p_old("gemm_h", [M, N, K, 0, K, ab, bb, cb, 0], go, (16, 16))
        cl.finish()
        t_old.append((time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter()
        p_new("gemm_o", [M, N, K, 0, K, ab, bb, cb, 0], gn, (16, 16))
        cl.finish()
        t_new.append((time.perf_counter() - t0) * 1e6)
    r["old_us"] = round(float(np.median(t_old)), 1)
    r["new_us"] = round(float(np.median(t_new)), 1)
    r["speedup"] = round(r["old_us"] / r["new_us"], 3)
    out.append(r)
    print(json.dumps(r, ensure_ascii=False))

json.dump(out, open("bench/s7_gemm_outer_ab.json", "w"), indent=1)

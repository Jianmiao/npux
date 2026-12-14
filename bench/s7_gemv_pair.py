"""S7-2：GEMV（解码态，M 很小）自研 vs OV，同轮交错中位数。

意义：LLM 逐 token 解码时每个 FC 都是 M=1 的矩阵-向量乘。如果这里自研稳定赢，
那 gpu_cl 的合理认领范围就是「M<=8 的 MatMul/Gemm」，而不是全部 FC。
"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl import kernels as K
from npuforge.engine import Engine
from npuforge.ir import GraphBuilder

SHAPES = [(1, 768, 3072), (1, 768, 768), (2, 768, 3072), (4, 768, 3072), (8, 768, 3072), (16, 768, 3072)]
ROUNDS, ITERS = 5, 15


def build(M, Kd, N):
    gb = GraphBuilder("fc")
    gb.add_input("x", (M, Kd), "float32")
    gb.add_weight("W", np.zeros((Kd, N), np.float32))
    gb.add_op("MatMul", ["x", "W"], ["y"])
    gb.add_output("y", (M, N), "float32")
    g = gb.build()
    g.shapes.update({"y": (M, N)})
    g.dtypes.update({"y": "float32"})
    return g


def timed(fn, iters=ITERS):
    fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(ts)


def main():
    cl = CL()
    prog = cl.program(K.GEMM_SRC)
    rows = []
    for (M, Kd, N) in SHAPES:
        A = np.random.RandomState(0).randn(M, Kd).astype(np.float32)
        B = np.random.RandomState(1).randn(Kd, N).astype(np.float32)
        ab, bb = cl.buffer(A), cl.buffer(B)
        cb = cl.buffer(nbytes=M * N * 4, shape=(M, N))
        OVR = Engine(enable=("gpu",))
        cg = OVR.compile(build(M, Kd, N))
        feed = {"x": A}

        def ours():
            K.gemm(cl, A, B, program=prog, abuf=ab, bbuf=bb, cbuf=cb, do_read=False)

        o, v = [], []
        for _ in range(ROUNDS):
            o.append(timed(ours))
            v.append(timed(lambda: cg.run(feed)))
        om, vm = statistics.median(o), statistics.median(v)
        rows.append({"shape": (M, Kd, N), "ours_us": round(om, 1), "ov_us": round(vm, 1),
                     "ratio": round(vm / om, 3)})
        print(f"M{M} K{Kd} N{N}: ours {om:.0f}us ov {vm:.0f}us ratio {vm/om:.2f}")
        cg.close()
        for b in (ab, bb, cb):
            b.release()
    with open(r"bench\s7_gemv_pair.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

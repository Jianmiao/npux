"""S7-2：无段边界的公平对比 —— 12 层 FFN（MatMul→Add）× 2，gpu_cl vs OV GPU。

目的：把「kernel/执行器质量」和「段边界成本（实测每段 ~1.2ms）」彻底分开。
bert 那种 96 段的混合没救，但一张全 FC 图只有一个段，能直接看出自研路径
在它擅长的算子集上到底比 OV 快多少。
"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_backend import ClGpuBackend
from npuforge.engine import Engine
from npuforge.ir import GraphBuilder

ClGpuBackend.CLAIM = ("MatMul", "Gemm", "Add")   # 本基准要把 FFN 的 bias 也留在自研路径内

LAYERS = 12
M, H, F = 128, 768, 3072
ROUNDS, ITERS = 5, 10

rng = np.random.RandomState(0)


def build():
    gb = GraphBuilder("ffn")
    gb.add_input("x", (M, H), "float32")
    cur, shapes = "x", {}
    for i in range(LAYERS):
        for tag, (k, n) in (("1", (H, F)), ("2", (F, H))):
            w = rng.randn(k, n).astype(np.float32) * 0.02
            b = rng.randn(n).astype(np.float32) * 0.01
            gb.add_weight(f"W{i}{tag}", w)
            gb.add_weight(f"b{i}{tag}", b)
            mn, an = f"m{i}{tag}", f"a{i}{tag}"
            gb.add_op("MatMul", [cur, f"W{i}{tag}"], [mn])
            gb.add_op("Add", [mn, f"b{i}{tag}"], [an])
            shapes[mn] = (M, n)
            shapes[an] = (M, n)
            cur = an
    gb.add_output(cur, (M, H), "float32")
    g = gb.build()
    g.shapes.update(shapes)
    g.dtypes.update({k: "float32" for k in shapes})
    return g


def cosine(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def timed(fn, feeds, iters=ITERS):
    fn(feeds)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(feeds)
        ts.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(ts)


def main():
    g = build()
    x = rng.randn(M, H).astype(np.float32)
    feeds = {"x": x}

    cg_cl = Engine(enable=("gpu_cl",)).compile(g)
    cg_ov = Engine(enable=("gpu",)).compile(g)
    oname = g.outputs[0].name
    y_cl, y_ov = cg_cl.run(feeds)[oname], cg_ov.run(feeds)[oname]

    cos = cosine(y_cl, y_ov)
    cl_ms, ov_ms, ratios = [], [], []
    for _ in range(ROUNDS):
        a = timed(cg_cl.run, feeds)
        b = timed(cg_ov.run, feeds)
        cl_ms.append(a)
        ov_ms.append(b)
        ratios.append(b / a)
    cl_m, ov_m = statistics.median(cl_ms), statistics.median(ov_ms)
    ratio = statistics.median(ratios)

    out = {
        "layers": LAYERS, "M": M, "H": H, "F": F,
        "gflops": round(2 * LAYERS * 2 * M * H * F / 1e9, 3),
        "cos": round(cos, 8),
        "gpu_cl_us": round(cl_m, 1),
        "ov_us": round(ov_m, 1),
        "speedup": round(ratio, 4),
        "gpu_cl_tflops": round(2 * LAYERS * 2 * M * H * F / (cl_m * 1e6), 4),
        "ratios_per_round": [round(r, 3) for r in ratios],
        "ov_tflops": round(2 * LAYERS * 2 * M * H * F / (ov_m * 1e6), 4),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open(r"bench\s7_ffn.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    cg_cl.close(); cg_ov.close()


if __name__ == "__main__":
    main()

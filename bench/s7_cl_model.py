"""S7-2：整模型走自研 kernel（gpu_cl）与 OV GPU plugin 对拍 + 计时。

用法：python bench/s7_cl_model.py [resnet18|mobilenetv2]
判据：cosine ≥ 0.9999 视为数值通过；延迟看同轮交错中位数。
"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_backend import ClGpuBackend
from npuforge.backends.gpu.cl_ops import _OPS
from npuforge.engine import Engine
from npuforge.frontend.onnx_frontend import OnnxFrontend

# 这个脚本是「整图全自研」的实验：生产配置只认领 MatMul/Gemm（Conv 不达标已回滚），
# 这里显式放开全部算子，才能把 resnet18 整图跑在自研 kernel 上做对拍。
ClGpuBackend.CLAIM = tuple(_OPS)
ClGpuBackend.ALLOW_CONV = True
ClGpuBackend.CLAIM_VIEWS = True

NAME = sys.argv[1] if len(sys.argv) > 1 else "resnet18"
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
ROUNDS = 5


def cosine(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def timed(fn, x, iters):
    fn(x)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(x)
        ts.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(ts)


def main():
    graph = OnnxFrontend().load(rf"models\{NAME}.onnx")
    iname = graph.inputs[0].name
    x = np.random.RandomState(0).randn(*graph.shape_of(iname)).astype(np.float32)
    out = [0.0, 0.0]

    # ---- 参考：OV GPU plugin ----
    eng_ov = Engine(enable=("gpu",))
    cg_ov = eng_ov.compile(graph)
    y_ov = cg_ov.run({iname: x})

    # ---- 自研 kernel ----
    eng_cl = Engine(enable=("gpu_cl",))
    plan = eng_cl.plan(graph)
    cg_cl = eng_cl.compile(graph)
    segs = [s.backend for s in plan.segments]
    y_cl = cg_cl.run({iname: x})

    oname = graph.outputs[0].name
    a, b = y_ov[oname], y_cl[oname]
    cos = cosine(a, b)
    max_abs = float(np.max(np.abs(a - b)))

    # ---- 计时：同轮交错，各取中位数再取中位数 ----
    ov_ms, cl_ms = [], []
    for _ in range(ROUNDS):
        ov_ms.append(timed(lambda v: cg_ov.run({iname: v}), x, ITERS))
        cl_ms.append(timed(lambda v: cg_cl.run({iname: v}), x, ITERS))
    ov_m, cl_m = statistics.median(ov_ms), statistics.median(cl_ms)

    res = {
        "model": NAME,
        "ops": len(graph),
        "segments": segs,
        "cos": round(cos, 8),
        "max_abs": max_abs,
        "ours_us": round(cl_m, 1),
        "ov_us": round(ov_m, 1),
        "ratio": round(ov_m / cl_m, 4),
        "ov_rounds_ms": [round(v / 1000, 3) for v in ov_ms],
        "cl_rounds_ms": [round(v / 1000, 3) for v in cl_ms],
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    with open(rf"bench\s7_cl_model.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    cg_ov.close()
    cg_cl.close()


if __name__ == "__main__":
    main()

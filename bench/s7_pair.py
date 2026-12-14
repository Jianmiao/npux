"""S7-2 计时协议：同轮交错测量 + 多轮中位数。

上一轮发现 OV 基线跨轮漂移 -47%（bert-fc 2269->1437、stage2 1209->641），
单轮比值不可用于 KEEP/ROLLBACK 判定。这里把竞品和自研放在同一个进程、同一轮里
交替测 5 轮，每轮各取中位数，最后取 5 轮的中位数作为结论数。

用法：python bench/s7_pair.py  ->  bench/s7_pair.json
"""
import json
import statistics as st
import sys
import time

import numpy as np
import openvino as ov

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.cl import CL
from npuforge.cl import kernels as K
from npuforge.frontend.ir_export import export_ir
from npuforge.ir import GraphBuilder

ROUNDS = 5
ITERS = 15
core = ov.Core()
cl = CL()
rng = np.random.default_rng(37)


def ov_graph(op_type, in_shapes, weight, inputs, attrs=None, out_shape=None):
    b = GraphBuilder(f"p_{op_type.lower()}")
    names = []
    for i, shp in enumerate(in_shapes):
        b.add_input(f"x{i}", shp, "float32")
        names.append(f"x{i}")
    if weight is not None:
        b.add_weight("wt", weight)
        names.append("wt")
    b.add_op(op_type, names, ["y"], **(attrs or {}))
    b.set_shape("y", out_shape, "float32")
    b.add_output("y", out_shape, "float32")
    xml, wts = export_ir(b.build())
    cm = core.compile_model(core.read_model(xml, wts), "GPU")
    ir = cm.create_infer_request()
    return lambda: ir.infer({i: inputs[i] for i in range(len(in_shapes))})


def med(fn, n=ITERS):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    return st.median(ts)


def build_gemm(M, N, Kd):
    A = (rng.standard_normal((M, Kd)) * 0.1).astype(np.float32)
    B = (rng.standard_normal((Kd, N)) * 0.1).astype(np.float32)
    prog = cl.program(K.GEMM_SRC)
    bbuf, cbuf, ah = cl.buffer(B), cl.buffer(nbytes=M * N * 4, shape=(M, N)), cl.buffer(A, host_ptr=True)
    ours = lambda: K.gemm(cl, A, B, prog, bbuf, cbuf, ah, do_read=False)
    theirs = ov_graph("MatMul", [(M, Kd)], B, [A], out_shape=(M, N))
    return ours, theirs, (bbuf, cbuf, ah), float(np.abs(K.gemm(cl, A, B, prog, bbuf, cbuf, ah) - A @ B).max())


def build_softmax(rows, cols):
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    prog = cl.program(K.SOFTMAX_SRC)
    xb, yb = cl.buffer(x, host_ptr=True), cl.buffer(nbytes=x.nbytes, shape=(rows, cols))
    ours = lambda: K.softmax(cl, x, prog)
    theirs = ov_graph("Softmax", [(rows, cols)], None, [x], out_shape=(rows, cols))
    e = np.exp(x - x.max(-1, keepdims=True))
    err = float(np.abs(K.softmax(cl, x, prog) - e / e.sum(-1, keepdims=True)).max())
    return ours, theirs, (xb, yb), err


CASES = [("bert-fc 128x768x3072", lambda: build_gemm(128, 768, 3072)),
         ("qwen-fc 128x896x4864", lambda: build_gemm(128, 896, 4864)),
         ("big 512x1024x1024", lambda: build_gemm(512, 1024, 1024)),
         ("softmax 6000x1500", lambda: build_softmax(6000, 1500))]

rep = {"rounds": ROUNDS, "iters": ITERS, "cases": []}
print(f"CL: {cl.platform_name} / {cl.device_name}", flush=True)
for name, mk in CASES:
    ours, theirs, bufs, err = mk()
    for _ in range(3):  # 预热，避开 DVFS 慢启动
        ours(); theirs()
    rounds = []
    for _ in range(ROUNDS):
        a = med(ours)
        b = med(theirs)
        rounds.append((a, b))
    ou = st.median([r[0] for r in rounds])
    ov_ = st.median([r[1] for r in rounds])
    spread = max(abs(r[1] - ov_) for r in rounds) / ov_ * 100
    case = {"name": name, "ours_us": round(ou, 1), "ov_us": round(ov_, 1),
            "ratio": round(ov_ / ou, 3), "ov_spread_pct": round(spread, 1),
            "max_abs": err, "verdict": "KEEP" if ov_ / ou >= 1.0 else "ROLLBACK"}
    rep["cases"].append(case)
    print(f"  {name:<24} ours={ou:8.1f} ov={ov_:8.1f} x{case['ratio']:.2f}"
          f"  ov漂移±{spread:4.1f}%  err={err:.2e}  {case['verdict']}", flush=True)
    for b in bufs:
        b.release()

p = ROOT + r"\bench\s7_pair.json"
json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved ->", p, flush=True)
cl.release()

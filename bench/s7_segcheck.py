"""S7-2 诊断：bert 混合执行时，逐段用 numpy 复算 gpu_cl 段，找出第一处偏差。

思路：不改执行器，只在 MultiSegCompiled.run 外面再跑一遍，用 vals 里真实的段输入
自己算一遍该段，和段输出比。这样既不需要 OV 暴露中间张量，也能定位到具体算子。
"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.engine import Engine, MultiSegCompiled
from npuforge.frontend.onnx_frontend import OnnxFrontend
from npuforge.backends.gpu.cl_dev import DevExec

if "--fp32" in sys.argv:
    DevExec.FP16 = False   # fp16 GEMM 的逐段相对误差约 1e-2，严格对拍要关掉

NAME = sys.argv[1] if len(sys.argv) > 1 else "bert-base"
graph = OnnxFrontend().load(rf"models\{NAME}.onnx")
feeds = {t.name: np.random.RandomState(0).randn(*graph.shape_of(t.name)).astype(np.float32)
         for t in graph.inputs}

eng = Engine(enable=("gpu_cl", "gpu", "cpu"))
plan = eng.plan(graph)
cg = eng.compile(graph)

# 逐段执行，gpu_cl 段用 numpy 复算
vals = {}
for t in cg.graph.inputs:
    vals[t.name] = feeds[t.name]

first_bad = None
for seg, part in cg.parts:
    fin = {k: vals[k] for k in part.inputs}
    out = part.run(fin)
    vals.update(out)
    if part.backend != "gpu_cl":
        continue
    for op in seg.ops:
        a = vals[op.inputs[0]]
        w = np.asarray(graph.weights[op.inputs[1]], np.float32)
        if op.type == "MatMul":
            ref = a @ w
        elif op.type == "Gemm":
            t = int(op.attrs.get("transB", 0))
            ref = a @ (w.T if t else w)
        else:
            continue
        got = vals[op.outputs[0]]
        if got.shape != ref.shape:
            print(f"[SHAPE] {op.type} {op.name} got {got.shape} ref {ref.shape}")
            first_bad = first_bad or op.name
            continue
        md = float(np.abs(got - ref).max())
        denom = float(np.abs(ref).max()) + 1e-12
        if md / denom > 1e-3:
            print(f"[BAD] seg{seg.index} {op.type} {op.name} max_abs={md:.3e} "
                  f"rel={md/denom:.2e} in={a.shape} w={w.shape}")
            first_bad = first_bad or op.name
            break

print("first_bad:", first_bad)
print("final out prefix:", np.round(vals[graph.outputs[0].name].ravel()[:5], 4))

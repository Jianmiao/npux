"""S7-18d：bert 整图逐算子对拍（numpy 参考 vs DevExec 显存常驻）。

segcheck 只覆盖「权重 MatMul」，补不齐 attention 里的动态 GEMM 和新增的
Transpose/Gather/Erf/Div。这里直接在 numpy 里按算子语义重算一遍整图，
再和 DevExec 的显存 buffer 逐个比，第一个超阈值的算子就是根因。
"""
import math
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.frontend.onnx_frontend import OnnxFrontend

if "--fp16" not in sys.argv:
    DevExec.FP16 = False
    DevExec.FP16_CONV = False

NAME = sys.argv[1] if len(sys.argv) > 1 else "bert-base"
graph = OnnxFrontend().load(rf"models\{NAME}.onnx")
feeds = {t.name: np.random.RandomState(0).randn(*graph.shape_of(t.name)).astype(np.float32)
         for t in graph.inputs}

vals = dict(feeds)
w = graph.weights


def ref(op):
    t, a, ins = op.type, op.attrs, op.inputs
    v = [np.asarray(w[i]) if i in w else vals[i] for i in ins]

    if t == "MatMul":
        return np.matmul(v[0].astype(np.float32), v[1].astype(np.float32))
    if t == "Gemm":
        x, y = v[0].astype(np.float32), v[1].astype(np.float32)
        if int(a.get("transB", 0)):
            y = y.T
        return x @ y
    if t in ("Add", "Mul", "Div", "Sub"):
        f = {"Add": np.add, "Mul": np.multiply, "Div": np.divide, "Sub": np.subtract}[t]
        return f(v[0].astype(np.float32), v[1].astype(np.float32))
    if t == "Transpose":
        perm = a.get("perm") or list(range(v[0].ndim))[::-1]
        return np.transpose(v[0], perm)
    if t == "Reshape":
        return v[0].reshape([int(x) for x in np.ravel(v[1])])
    if t == "Squeeze":
        ax = a.get("axes")
        if ax is None and len(v) > 1:
            ax = [int(x) for x in np.ravel(v[1])]
        return np.squeeze(v[0], axis=tuple(ax) if ax else None)
    if t == "Unsqueeze":
        ax = a.get("axes")
        if ax is None and len(v) > 1:
            ax = [int(x) for x in np.ravel(v[1])]
        out = v[0]
        for x in sorted(int(y) % (out.ndim + len(ax)) for y in ax):
            out = np.expand_dims(out, x)
        return out
    if t == "Gather":
        return np.take(v[0], v[1].astype(np.int64), axis=int(a.get("axis", 0)))
    if t == "Softmax":
        ax = int(a.get("axis", -1))
        e = np.exp(v[0] - v[0].max(axis=ax, keepdims=True))
        return e / e.sum(axis=ax, keepdims=True)
    if t == "LayerNormalization":
        x = v[0].astype(np.float32)
        eps = float(a.get("epsilon", 1e-5))
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        y = (x - mu) / np.sqrt(var + eps)
        return y * v[1].astype(np.float32) + (v[2].astype(np.float32) if len(v) > 2 else 0)
    if t == "Erf":
        return np.array([math.erf(x) for x in v[0].ravel()], np.float32).reshape(v[0].shape)
    if t == "Sqrt":
        return np.sqrt(v[0].astype(np.float32))
    if t == "Relu":
        return np.maximum(v[0], 0)
    if t == "Clip":
        lo = float(np.ravel(v[1])[0]) if len(v) > 1 else -np.inf
        hi = float(np.ravel(v[2])[0]) if len(v) > 2 else np.inf
        return np.clip(v[0], lo, hi)
    if t == "Concat":
        return np.concatenate([x.astype(np.float32) for x in v], axis=int(a.get("axis", 0)))
    if t == "Identity":
        return v[0]
    if t in ("Flatten",):
        return v[0].reshape(1, -1) if int(a.get("axis", 1)) == 1 else v[0].ravel()
    raise NotImplementedError(t)


skip = {"Cast", "Shape", "Slice", "Mod"}
first_bad = None
for op in graph.ops:
    if op.type in skip or not op.outputs:
        continue
    try:
        r = ref(op)
    except Exception as e:
        continue
    vals[op.outputs[0]] = np.asarray(r, np.float32)

    if first_bad is None:
        continue

eng = DevExec(graph)
out = eng.run(feeds)

print("=== 逐算子（numpy 参考 vs DevExec）===")
worst = []
VIEW = {"Reshape","Squeeze","Unsqueeze","Flatten","Identity"}
for op in graph.ops:
    if op.type in VIEW:
        continue          # 视图算子共享上游 buffer，buffer 形状不是它的输出形状
    name = op.outputs[0] if op.outputs else None
    if name is None or name not in vals:
        continue
    try:
        got = eng._buf[name].read().astype(np.float32)
    except Exception:
        continue
    r = vals[name].astype(np.float32)
    if got.shape != r.shape:
        print(f"[SHAPE] {op.type} {op.name} got {got.shape} ref {r.shape}")
        worst.append((1e9, op))
        continue
    md = float(np.abs(got - r).max())
    den = float(np.abs(r).max()) + 1e-9
    worst.append((md / den, op))

order = {id(op): i for i, op in enumerate(graph.ops)}
worst.sort(key=lambda x: order[id(x[1])])
bad = [(r, o) for r, o in worst if r > 1e-3]
if bad:
    r, o = bad[0]
    print("第一个出错（拓扑序）:", f"{r:.3e}", o.type, o.name)
worst.sort(key=lambda x: -x[0])
print("TOP5 相对误差:")
for rel, op in worst[:5]:
    print(f"  {rel:.3e}  {op.type:20s} {op.name}")

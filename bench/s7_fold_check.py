"""S7-17 校验：静态折叠前后结果必须等价（走 CPU 后端，不依赖 GPU kernel）。

bert-base 折掉 327 个节点，如果折叠写错（比如 Slice 的 axes/steps、Cast 的 dtype），
整图结果会偏。用同一份输入对比 fold=True / fold=False。
"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.engine import Engine
from npuforge.frontend.onnx_frontend import OnnxFrontend

MODEL = sys.argv[1] if len(sys.argv) > 1 else "bert-base"

g0 = OnnxFrontend().load(f"models/{MODEL}.onnx", fold=False)
g1 = OnnxFrontend().load(f"models/{MODEL}.onnx", fold=True)
print(f"{MODEL}: ops {len(g0.ops)} -> {len(g1.ops)}（折掉 {g1.meta['folded_ops']}）")

rng = np.random.RandomState(0)
feeds = {}
for t in g0.inputs:
    name = getattr(t, "name", t)
    shp = getattr(t, "shape", None) or g0.shape_of(name)
    dt = str(getattr(t, "dtype", "int64"))
    if "int" in str(dt):
        feeds[name] = rng.randint(0, 1000, size=shp).astype(np.int64)
    else:
        feeds[name] = rng.randn(*shp).astype(np.float32)
print("feeds:", {k: (v.shape, str(v.dtype)) for k, v in feeds.items()})

eng = Engine(enable=("cpu",))
outs = []
for tag, g in (("nofold", g0), ("fold", g1)):
    c = eng.compile(g)
    y = c.run(feeds)
    oname = getattr(g.outputs[0], "name", g.outputs[0])
    outs.append(np.asarray(y[oname] if isinstance(y, dict) else y))
    print(f"  {tag}: out {outs[-1].shape} mean={float(np.mean(outs[-1])):.6f}")

a, b = outs
cos = float(np.dot(a.ravel(), b.ravel()) /
            (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
print(f"cos(nofold, fold) = {cos:.9f}  max_abs={float(np.abs(a - b).max()):.3e}")

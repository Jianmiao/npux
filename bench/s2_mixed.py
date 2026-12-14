"""混合段验证：在真实模型里插入一个 NPU 不支持的算子，检查切分 + 多段执行是否正确。

做法：取 mobilenetv2 前若干层的 NPGraph，在中间人为插一个 Where（NPU 标定表里没有、
白名单里也没有），把图切成 npu-cpu-npu 三段，比较它与「整图 CPU」的输出。
"""
import json
import os
import sys

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.engine import Engine
from npuforge.frontend.onnx_frontend import OnnxFrontend
from npuforge.ir import Graph, Op, Tensor

src = os.path.join(ROOT, "models", "mobilenetv2.onnx")
g = OnnxFrontend().load(src)

# 只取前 8 个算子，插入 Where 后再接后面的算子
head = g.ops[:8]
tail = g.ops[9:12]
drop = g.ops[8]

cut = head[-1].outputs[0]          # 插入点前的张量
nxt = tail[0].inputs[0] if tail else None

cond_name = f"{cut}_cond"
where_out = f"{cut}_where"
w_op = Op("Where", "inject/Where", [cond_name, cut, cut], [where_out])

# 把 tail 里对原张量的引用改到 where_out
tail_ops = []
for op in tail:
    ins = [where_out if t == nxt else t for t in op.inputs]
    tail_ops.append(Op(op.type, op.name, ins, op.outputs, dict(op.attrs)))

cond = np.ones(g.shapes[cut], np.bool_)
shapes = dict(g.shapes)
shapes[cond_name] = tuple(g.shapes[cut])
shapes[where_out] = tuple(g.shapes[cut])

out_name = tail_ops[-1].outputs[0] if tail_ops else where_out
mixed = Graph(
    name="mixed_probe",
    inputs=list(g.inputs),
    outputs=[t for t in g.outputs if t.name == out_name] or [Tensor(out_name, g.shape_of(out_name), "float32")],
    ops=head + [w_op] + tail_ops,
    weights={**g.weights, cond_name: cond},
    shapes=shapes,
    dtypes=dict(g.dtypes),
)

eng = Engine(enable=("npu", "cpu"))
plan = eng.plan(mixed)
print("切分结果:", plan.summary(), " 跨设备边:", plan.cross_device_edges)
for seg in plan.segments:
    print(f"  {seg.backend:<4} {len(seg.ops)} ops: {[o.type for o in seg.ops]}")

rng = np.random.default_rng(3)
x = rng.standard_normal(mixed.inputs[0].shape).astype(np.float32)

cpu_eng = Engine(enable=("cpu",))
ref = cpu_eng.compile(mixed).run({mixed.inputs[0].name: x})
mc = eng.compile(mixed)
for seg, cg in mc.parts:
    print(f"  [{seg.backend}] in={cg.inputs} out={cg.outputs}")
got = mc.run({mixed.inputs[0].name: x})

a = list(ref.values())[0].astype(np.float32).ravel()
b = list(got.values())[0].astype(np.float32).ravel()
cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
print(f"混合段 vs 纯CPU: cos={cos:.8f} max_abs={np.abs(a - b).max():.3e} shape={a.shape}")

out = {"plan": plan.summary(), "segments": [s.backend for s in plan.segments],
       "cosine": cos, "max_abs": float(np.abs(a - b).max()), "n": int(a.size)}
json.dump(out, open(os.path.join(ROOT, "bench", "s2_mixed.json"), "w"), indent=2)
print("saved -> bench/s2_mixed.json")

# ---- 用例 2：4 段混合（NPU -> CPU -> NPU -> CPU），覆盖「末段不是 NPU」 ----
head2 = g.ops[:4]
mid2 = g.ops[4:8]
tail2 = g.ops[8:12]
c1 = f"{head2[-1].outputs[0]}_c1"
w1 = f"{head2[-1].outputs[0]}_w1"
c2 = f"{mid2[-1].outputs[0]}_c2"
w2 = f"{mid2[-1].outputs[0]}_w2"
shapes4 = dict(g.shapes)
for n, srcn in ((c1, head2[-1].outputs[0]), (w1, head2[-1].outputs[0]),
                (c2, mid2[-1].outputs[0]), (w2, mid2[-1].outputs[0])):
    shapes4[n] = tuple(g.shapes[srcn])

mid_ops = [Op(o.type, o.name, [w1 if t == mid2[0].inputs[0] else t for t in o.inputs], o.outputs, dict(o.attrs)) for o in mid2]
tail_ops2 = [Op(o.type, o.name, [w2 if t == tail2[0].inputs[0] else t for t in o.inputs], o.outputs, dict(o.attrs)) for o in tail2]
last = tail_ops2[-1].outputs[0]
mixed4 = Graph(
    name="mixed4", inputs=list(g.inputs),
    outputs=[Tensor(last, g.shape_of(last), "float32")],
    ops=list(head2) + [Op("Where", "inj1", [c1, head2[-1].outputs[0], head2[-1].outputs[0]], [w1])]
        + mid_ops + [Op("Where", "inj2", [c2, mid2[-1].outputs[0], mid2[-1].outputs[0]], [w2])] + tail_ops2,
    weights={**g.weights, c1: np.ones(shapes4[c1], np.bool_), c2: np.ones(shapes4[c2], np.bool_)},
    shapes=shapes4, dtypes=dict(g.dtypes))
p4 = eng.plan(mixed4)
print("\n[用例2] 切分:", p4.summary(), "跨设备边:", p4.cross_device_edges)
r4 = cpu_eng.compile(mixed4).run({mixed4.inputs[0].name: x})
m4 = eng.compile(mixed4)
print("  段端口:", [(s.backend, len(cg.inputs), len(cg.outputs)) for s, cg in m4.parts])
g4 = m4.run({mixed4.inputs[0].name: x})
a4 = list(r4.values())[0].astype(np.float32).ravel()
b4 = list(g4.values())[0].astype(np.float32).ravel()
cos4 = float(a4 @ b4 / (np.linalg.norm(a4) * np.linalg.norm(b4) + 1e-12))
print(f"  4段 vs 纯CPU: cos={cos4:.8f} max_abs={np.abs(a4 - b4).max():.3e}")

# ---- 用例 3：Engine.compile 整图（真实路径，不进人工注入） ----
rn = OnnxFrontend().load(os.path.join(ROOT, "models", "resnet18.onnx"))
pr = eng.plan(rn)
print("\n[用例3] resnet18 整图切分:", pr.summary())
xr = rng.standard_normal(rn.inputs[0].shape).astype(np.float32)
cr = cpu_eng.compile(rn).run({rn.inputs[0].name: xr})
gr = eng.compile(rn).run({rn.inputs[0].name: xr})
ar = list(cr.values())[0].astype(np.float32).ravel()
br = list(gr.values())[0].astype(np.float32).ravel()
cosr = float(ar @ br / (np.linalg.norm(ar) * np.linalg.norm(br) + 1e-12))
print(f"  Engine 整图 vs 纯CPU: cos={cosr:.8f} max_abs={np.abs(ar - br).max():.3e}")

json.dump({"case3": {"plan": pr.summary(), "cosine": cosr,
                     "max_abs": float(np.abs(ar - br).max())},
           "case2": {"plan": p4.summary(), "cosine": cos4,
                     "max_abs": float(np.abs(a4 - b4).max())}},
          open(os.path.join(ROOT, "bench", "s2_mixed_extra.json"), "w"), indent=2)
print("saved -> bench/s2_mixed_extra.json")

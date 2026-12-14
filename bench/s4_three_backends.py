"""S4 验证之二：三端接口可互换 + 混合段里 GPU 与 CPU 交替。

S4 的验收不是「GPU 能跑」，而是「三个后端在同一个 CompiledGraph 接口下互换」：
同一张图，`backend.compile(g)` 之后都能 `cg.run({...}) -> {...}`，且能拼进
`MultiSegCompiled` 的同一份 ExecPlan 里串起来。

三端数值都以「同一份 IR 在 OV CPU 上跑」为基准，避免拿自己比自己。
"""
import json
import os
import sys
import time

import numpy as np
import openvino as ov

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.backends.cpu import CpuCompiled
from npuforge.backends.gpu import GpuBackend
from npuforge.backends.npu import NpuBackend
from npuforge.engine import MultiSegCompiled
from npuforge.frontend.builders import bert as B
from npuforge.frontend.ir_export import export_ir
from npuforge.schedule import ExecPlan, Segment

rng = np.random.default_rng(41)
H, HEADS, I, LAY = 64, 4, 128, 2
SEQ = 16


def cosine(a, b):
    a = np.asarray(a, np.float32).ravel()
    b = np.asarray(b, np.float32).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def mk_bert(seq=SEQ):
    sd = {}
    for L in range(LAY):
        p = f"L{L}."
        for n in ("q", "k", "v", "o"):
            sd[p + f"attn.{n}.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
            sd[p + f"attn.{n}.bias"] = rng.standard_normal(H).astype(np.float32) * 0.02
        for ln in ("ln1", "ln2"):
            sd[p + ln + ".weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
            sd[p + ln + ".bias"] = (rng.standard_normal(H) * 0.02).astype(np.float32)
        sd[p + "ff1.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff1.bias"] = rng.standard_normal(I).astype(np.float32) * 0.02
        sd[p + "ff2.weight"] = rng.standard_normal((H, I)).astype(np.float32) * 0.08
        sd[p + "ff2.bias"] = rng.standard_normal(H).astype(np.float32) * 0.02
    cfg = {"hidden_size": H, "num_hidden_layers": LAY, "num_attention_heads": HEADS,
           "intermediate_size": I, "layer_norm_eps": 1e-12}
    return B.build(cfg, sd, batch=1, seq=seq, mask_input=True)


def bench(fn, feed, n=20, warm=30):
    for _ in range(warm):
        fn(feed)
    t0 = time.perf_counter()
    for _ in range(n):
        fn(feed)
    return (time.perf_counter() - t0) / n * 1000


g = mk_bert()
x = rng.standard_normal((1, SEQ, H)).astype(np.float32)
mask = np.zeros((1, 1, 1, SEQ), np.float32)
feed = {"hidden": x, "attn_mask": mask}

core = ov.Core()
xml, wbin = export_ir(g, weight_dtype="float32")
m = core.read_model(xml, wbin)
cpu_cm = core.compile_model(m, "CPU")
y_ref = np.asarray(cpu_cm([x, mask])[cpu_cm.output(0)]).astype(np.float32)

rep = {"graph": {"nodes": len(g), "seq": SEQ}, "backends": {}}

# ---- 1. 三端各自编译同一张图，接口一致 ----
for name, backend in (("cpu", CpuCompiled(g, {})),
                      ("gpu", GpuBackend()),
                      ("npu", NpuBackend())):
    rec = {}
    try:
        if name == "cpu":
            cg = backend
            rec["compile_ms"] = 0.0
        else:
            if not backend.available():
                raise RuntimeError(f"不可用：{getattr(backend, '_err', '')}")
            t0 = time.perf_counter()
            cg = backend.compile(g)
            rec["compile_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        y = cg.run(feed)[cg.outputs[0]].astype(np.float32)
        rec["cos"] = cosine(y, y_ref)
        rec["max_abs"] = float(np.abs(y - y_ref).max())
        rec["ms"] = round(bench(lambda f: cg.run(f), feed), 3)
        rec["io"] = {"inputs": list(cg.inputs), "outputs": list(cg.outputs)}
        cg.close()
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    rep["backends"][name] = rec
    print(f"  {name:<4} cos={rec.get('cos', float('nan')):.9f} "
          f"max_abs={rec.get('max_abs', float('nan')):.3e} ms={rec.get('ms')} "
          f"compile={rec.get('compile_ms')}ms {rec.get('error', '')}")

# ---- 2. 混合段：GPU 与 CPU 交替，验证段间传值 ----
ops = g.topo()
n = len(ops)
cut = [n // 3, 2 * n // 3]
plan = ExecPlan()
for i, (a, b, be) in enumerate(((0, cut[0], "gpu"), (cut[0], cut[1], "cpu"),
                                (cut[1], n, "gpu"))):
    plan.segments.append(Segment(backend=be, ops=ops[a:b], index=i))
print("  plan:", plan.summary())
bmap = {"gpu": GpuBackend(), "cpu": CpuCompiled(g, {}).__class__}
rec = {"plan": plan.summary()}
try:
    from npuforge.backends.cpu import CpuBackend

    bmap["cpu"] = CpuBackend()
    msc = MultiSegCompiled(g, plan, bmap)
    y = msc.run(feed)[g.outputs[0].name].astype(np.float32)
    rec["cos"] = cosine(y, y_ref)
    rec["max_abs"] = float(np.abs(y - y_ref).max())
    rec["segments"] = [(s.backend, len(s.ops)) for s in plan.segments]
    rec["ms"] = round(bench(lambda f: msc.run(f), feed), 3)
    msc.close()
except Exception as e:
    rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
rep["mixed_gpu_cpu"] = rec
print(f"  mixed gpu/cpu cos={rec.get('cos', float('nan')):.9f} "
      f"max_abs={rec.get('max_abs', float('nan')):.3e} ms={rec.get('ms')} {rec.get('error', '')}")

p = os.path.join(ROOT, "bench", "s4_three_backends.json")
json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("\nsaved ->", p)

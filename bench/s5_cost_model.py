"""S5-1 代价模型标定（段级）。

单算子截不出来：真实模型里绝大多数算子的输入都是上游中间张量，截成独立图就缺值。
所以改成**段级**：把每个模型按算子顺序等分成 N 段，每段是一个可执行子图
（段内不生产、也不在权重表里的张量当段输入），在三端各测一次。

两处必要的预处理：
1. 先折掉 Identity。onnx 里大量 Identity 只是权重别名（`onnx::MatMul_2050` 变成
   `onnx::MatMul_2501`），bert-base 的 843 个算子里前 105 个全是它。不折掉的话按
   拓扑序等分，第一段整个是空跑。
2. 段内张量 shape 一律以原图在 CPU 上真跑一遍 dump 出来的值为准，原图 shapes 表漏记
   了 84 个中间张量，直接查会 KeyError。

每段在三端各测 30 次取中位数；同时测整图三端时间做锚点（段级测量含每段的固定开销，
段和必然远大于整图，切分器要用锚点把固定项扣掉）。

输出 `bench/s5_cost_model.json`。
"""
import json
import os
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.backends.cpu import CpuCompiled
from npuforge.backends.gpu import GpuBackend
from npuforge.backends.npu import NpuBackend
from npuforge.frontend.onnx_frontend import OnnxFrontend
from npuforge.ir import Graph, Op, Tensor

MODELS = ["resnet18.onnx", "mobilenetv2.onnx", "bert-base.onnx",
          "whisper-tiny-encoder.onnx", "qwen2.5-0.5b-prefill.onnx"]
SEGMENTS = 8
rng = np.random.default_rng(59)


def fold_identity(g):
    """折掉 Identity 别名，返回新图。"""
    alias = {op.outputs[0]: op.inputs[0] for op in g.ops
             if op.type == "Identity" and len(op.inputs) == 1}
    if not alias:
        return g

    def res(n):
        seen = set()
        while n in alias and n not in seen:
            seen.add(n)
            n = alias[n]
        return n

    weights = dict(g.weights)
    for k, v in alias.items():
        if v in g.weights:
            weights[k] = g.weights[v]

    ops = [Op(op.type, op.name, [res(i) for i in op.inputs], list(op.outputs), dict(op.attrs))
           for op in g.ops if op.type != "Identity"]

    shapes = dict(g.shapes)
    for k, v in alias.items():
        if v in g.shapes:
            shapes.setdefault(k, g.shapes[v])

    produced = {o for op in ops for o in op.outputs}
    outputs = []
    for t in g.outputs:
        n = res(t.name)
        if n not in produced:
            n = t.name
        shapes.setdefault(n, tuple(t.shape))
        outputs.append(Tensor(n, tuple(t.shape), t.dtype))

    return Graph(f"{g.name}/folded", list(g.inputs), outputs, ops, weights,
                 shapes, dict(g.dtypes))


def segment_graph(graph, ops, idx, dump):
    """截一段连续子图。返回 (sub_graph, feed)；截不出来返回 (None, None)。"""
    def _shp(name):
        if name in dump:
            return tuple(int(d) for d in np.shape(dump[name])), str(np.asarray(dump[name]).dtype)
        try:
            return tuple(graph.shape_of(name)), graph.dtype_of(name)
        except KeyError:
            return None, None

    produced = set()
    for op in ops:
        produced.update(op.outputs)

    ins, seen = [], set()
    int_const = {}
    for op in ops:
        for t in op.inputs:
            if t in produced or t in seen or t in graph.weights:
                continue
            seen.add(t)
            shp, dt = _shp(t)
            if shp is None:
                return None, None
            if dt in ("int64", "int32", "uint8", "int8"):
                # 整型是 shape/axis 这类结构参数，导出器要求它是常量；当图输入会报 is_axis_valid
                if t not in dump:
                    return None, None
                int_const[t] = np.asarray(dump[t])
            else:
                ins.append(Tensor(t, shp, dt))

    used = {t for op in ops for t in op.inputs}
    out_names = {t.name for t in graph.outputs}
    consumers = graph.consumers()
    seg_names = {op.name for op in ops}
    outs, seen_o = [], set()
    for op in ops:
        for t in op.outputs:
            if t in seen_o:
                continue
            if t in out_names or any(c not in seg_names for c in consumers.get(t, [])):
                seen_o.add(t)
                shp, dt = _shp(t)
                if shp is None:
                    return None, None
                outs.append(Tensor(t, shp, dt))
    if not outs:  # 段尾输出全在段内消费：补最后一个算子的输出，否则这段是空跑
        shp, dt = _shp(ops[-1].outputs[0])
        if shp is None:
            return None, None
        outs.append(Tensor(ops[-1].outputs[0], shp, dt))

    shapes = dict(graph.shapes)
    dtypes = dict(graph.dtypes)
    for t in list(ins) + list(outs):
        shapes[t.name] = tuple(t.shape)
        dtypes[t.name] = t.dtype

    sub = Graph(f"{graph.name}/seg{idx}", ins, outs, list(ops),
                {**{k: v for k, v in graph.weights.items() if k in used}, **int_const},
                shapes, dtypes)

    feed = {}
    for t in ins:
        feed[t.name] = rng.standard_normal(t.shape).astype(
            np.float16 if t.dtype == "float16" else np.float32)
    return sub, feed


def _median_us(fn, warm, n):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return ts[len(ts) // 2]


def bench_cpu(g, feed, n=30, warm=10):
    cg = CpuCompiled(g, {})
    return _median_us(lambda: cg.run(feed), warm, n)


def bench_dev(backend, g, feed, n=30, warm=30):
    cg = backend.compile(g)
    try:
        return _median_us(lambda: cg.run(feed), warm, n)
    finally:
        cg.close()


gpu, npu = GpuBackend(), NpuBackend()
print("GPU:", gpu.available(), "NPU:", npu.available())

rep = {"segments_per_model": SEGMENTS, "models": {}}
for fname in MODELS:
    tag = fname.replace(".onnx", "")
    raw = OnnxFrontend().load(os.path.join(ROOT, "models", fname))
    idn = sum(1 for op in raw.ops if op.type == "Identity")
    g = fold_identity(raw)
    x = rng.standard_normal(g.inputs[0].shape).astype(np.float32)
    full_feed = {g.inputs[0].name: x}
    dump = CpuCompiled(g, {}).run(full_feed, return_all=True)

    ops = g.topo()
    n = len(ops)
    bounds = [round(i * n / SEGMENTS) for i in range(SEGMENTS + 1)]
    rec = {"nodes": n, "identity_folded": idn, "segments": []}

    rec["full_us"] = {"cpu": round(bench_cpu(g, full_feed), 1)}
    for name, be in (("gpu", gpu), ("npu", npu)):
        if be.available():
            try:
                rec["full_us"][name] = round(bench_dev(be, g, full_feed), 1)
            except Exception as e:
                rec["full_us"][f"{name}_err"] = f"{type(e).__name__}: {str(e)[:70]}"
    print(f"  {tag:<14} ops={n:<5} FULL cpu={rec['full_us'].get('cpu')} "
          f"gpu={rec['full_us'].get('gpu')} npu={rec['full_us'].get('npu')}")

    for i in range(SEGMENTS):
        a, b = bounds[i], bounds[i + 1]
        if a >= b:
            continue
        sub, feed = segment_graph(g, ops[a:b], i, dump)
        if sub is None:
            rec["segments"].append({"i": i, "ops": b - a, "skipped": "shape 不明"})
            print(f"  {tag:<14} seg{i} ops={b-a:<4} SKIP")
            continue
        s = {"i": i, "ops": b - a,
             "types": sorted({op.type for op in ops[a:b]}),
             "in_shapes": [list(t.shape) for t in sub.inputs],
             "elems": int(sum(t.size for t in sub.inputs))}
        try:
            s["cpu_us"] = round(bench_cpu(sub, feed), 1)
        except Exception as e:
            s["cpu_err"] = f"{type(e).__name__}: {str(e)[:70]}"
        for name, be in (("gpu", gpu), ("npu", npu)):
            if not be.available():
                continue
            try:
                s[f"{name}_us"] = round(bench_dev(be, sub, feed), 1)
            except Exception as e:
                s[f"{name}_err"] = f"{type(e).__name__}: {str(e)[:70]}"
        rec["segments"].append(s)
        print(f"  {tag:<14} seg{i} ops={b-a:<4} cpu={s.get('cpu_us')} "
              f"gpu={s.get('gpu_us')} npu={s.get('npu_us')} "
              f"{str(s.get('npu_err') or s.get('cpu_err') or '')[:40]}")
    rep["models"][tag] = rec

p = os.path.join(ROOT, "bench", "s5_cost_model.json")
json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
ok = sum(1 for m in rep["models"].values() for s in m["segments"] if s.get("npu_us"))
tot = sum(len(m["segments"]) for m in rep["models"].values())
print(f"\n可标定段 {ok}/{tot}  saved -> {p}")

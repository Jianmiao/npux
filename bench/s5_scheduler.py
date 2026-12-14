"""S5 调度器验证：代价模型 DP 切分 vs 单设备，实测对比。

两件事分开测，混在一起会得出错误结论：

A. 单流延迟 —— 一次推理分几段交给不同设备。跨设备只省「这段在另一台设备更快」的差值，
   却要付一次切换开销。这组数字回答「切分到底赚不赚」。

B. 多流吞吐 —— N 条独立推理流同时跑，按设备分派。这是三端协同真正能赢的地方：
   GPU 和 NPU 是两块独立硬件，各自跑各自的流，互不占用执行单元。

输出 bench/s5_scheduler.json。
"""
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.backends.cpu import CpuBackend, CpuCompiled
from npuforge.backends.gpu import GpuBackend
from npuforge.backends.npu import NpuBackend
from npuforge.engine import MultiSegCompiled
from npuforge.frontend.onnx_frontend import OnnxFrontend
from npuforge.schedule import partition_cost
from npuforge.schedule.cost import CostModel

MODELS = ["resnet18.onnx", "mobilenetv2.onnx", "bert-base.onnx",
          "whisper-tiny-encoder.onnx", "qwen2.5-0.5b-prefill.onnx"]
rng = np.random.default_rng(79)

cpu, gpu, npu = CpuBackend(), GpuBackend(), NpuBackend()
BM = {b.name: b for b in (cpu, gpu, npu) if b.available()}
print("backends:", {k: v.available() for k, v in BM.items()})
cm = CostModel.load()


def median_us(fn, warm, n):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return ts[len(ts) // 2]


def cosine(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


rep = {"cost_model": {"transfer_us": cm.transfer_us}, "single_stream": {}, "multi_stream": {}}

# ---------------- A. 单流 ----------------
for fname in MODELS:
    tag = fname.replace(".onnx", "")
    g = OnnxFrontend().load(os.path.join(ROOT, "models", fname)).fold_identity()
    x = rng.standard_normal(g.inputs[0].shape).astype(np.float32)
    feed = {g.inputs[0].name: x}
    ref = CpuCompiled(g, {}).run(feed)
    refv = ref[g.outputs[0].name]

    rec = {"nodes": len(g), "single_us": {}, "plans": {}}

    for dev, be in BM.items():
        try:
            if dev == "cpu":
                cg = CpuCompiled(g, {})
            else:
                cg = be.compile(g)
        except Exception as e:
            rec["single_us"][dev] = None
            rec.setdefault("err", {})[dev] = f"{type(e).__name__}: {str(e)[:60]}"
            continue
        try:
            t = median_us(lambda: cg.run(feed), 20, 30)
            out = cg.run(feed)[g.outputs[0].name]
            rec["single_us"][dev] = round(t, 1)
            rec.setdefault("cos", {})[dev] = round(cosine(out, refv), 9)
        finally:
            cg.close()

    if cm.has(tag):
        for transfer in (cm.transfer_us, 0.0):
            plan = partition_cost(g, type(cm)(cm.data, transfer_us=transfer), tag, backend_map=BM)
            key = f"dp_t{int(transfer)}"
            try:
                mc = MultiSegCompiled(g, plan, BM)
            except Exception as e:
                rec["plans"][key] = {"summary": plan.summary(),
                                     "err": f"{type(e).__name__}: {str(e)[:60]}"}
                continue
            try:
                t = median_us(lambda: mc.run(feed), 5, 20)
                out = mc.run(feed)[g.outputs[0].name]
                # 逐段计时：混合方案慢在哪一段，必须看得见
                per = []
                vals = {tt.name: feed[tt.name] for tt in g.inputs}
                for seg, cg in mc.parts:
                    fin = {k: vals[k] for k in cg.inputs}
                    t0 = time.perf_counter()
                    r = cg.run(fin)
                    per.append({"dev": seg.backend, "ops": len(seg.ops),
                                "us": round((time.perf_counter() - t0) * 1e6, 1),
                                "in": [list(np.shape(fin[k])) for k in cg.inputs]})
                    vals.update(r)
                rec["plans"][key] = {
                    "summary": plan.summary(),
                    "segments": len(plan.segments),
                    "predicted_us": plan.predicted_us,
                    "actual_us": round(t, 1),
                    "cos": round(cosine(out, refv), 9),
                    "per_segment": per,
                }
            except Exception as e:
                rec["plans"][key] = {"summary": plan.summary(),
                                     "err": f"{type(e).__name__}: {str(e)[:60]}"}
            finally:
                mc.close()

    best = min((v, d) for d, v in rec["single_us"].items() if v)
    rec["best_single"] = {"dev": best[1], "us": best[0]}
    for key, p in rec["plans"].items():
        if p.get("actual_us"):
            p["ratio_vs_best"] = round(best[0] / p["actual_us"], 3)
    rep["single_stream"][tag] = rec
    print(f"A {tag:<22} single={rec['single_us']} best={best[1]}  "
          + "  ".join(f"{k}:{v.get('summary','ERR')}={v.get('actual_us')}" for k, v in rec["plans"].items()))


# ---------------- B. 多流吞吐 ----------------
from npuforge.pipeline import StreamPool

MULTI_MODELS = ["resnet18", "mobilenetv2", "bert-base"]
graphs, feeds = {}, {}
for tag in MULTI_MODELS:
    g = OnnxFrontend().load(os.path.join(ROOT, "models", tag + ".onnx")).fold_identity()
    x = rng.standard_normal(g.inputs[0].shape).astype(np.float32)
    fd = {g.inputs[0].name: x}
    graphs[tag], feeds[tag] = g, fd


def run_pool(tag, assignment, seconds=3.0):
    pool = StreamPool(graphs[tag], assignment, BM)
    try:
        return pool.throughput(feeds[tag], seconds=seconds)
    finally:
        pool.close()


for tag in MULTI_MODELS:
    n = 4
    rec = {}
    base = run_pool(tag, ["gpu"] * n)
    rec["all_gpu"] = {"streams": n, **base}
    if npu.available():
        mix = ["gpu"] * (n // 2) + ["npu"] * (n - n // 2)
        r = run_pool(tag, mix)
        rec["gpu_npu"] = {"streams": n, "split": "gpu%d+npu%d" % (n // 2, n - n // 2),
                          **r, "ratio_vs_all_gpu": round(r["ips"] / base["ips"], 3)}
    r3 = run_pool(tag, ["gpu", "npu", "cpu", "gpu"])
    rec["three_dev"] = {"streams": n, "split": "gpu+npu+cpu+gpu",
                        **r3, "ratio_vs_all_gpu": round(r3["ips"] / base["ips"], 3)}
    rep["multi_stream"][tag] = rec
    print(f"B {tag:<22} all-gpu {base['ips']:.1f} ips | "
          f"gpu+npu {rec.get('gpu_npu', {}).get('ips')} ({rec.get('gpu_npu', {}).get('ratio_vs_all_gpu')}x) | "
          f"3dev {r3['ips']} ({rec['three_dev']['ratio_vs_all_gpu']}x)")

p = os.path.join(ROOT, "bench", "s5_scheduler.json")
json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("\nsaved ->", p)

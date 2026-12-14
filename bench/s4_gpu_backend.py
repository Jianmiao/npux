"""S4 验证：GPU 后端端到端（我们导的 IR -> GPU plugin -> 数值/延迟）。

三组对比：
1. 数值：GPU 段输出 vs 同一份 IR 在 CPU 上的输出（cos / max_abs）
2. 延迟：我们的封装 vs 直接用 OV 编译同一份 IR（应该接近 1:1，因为我们就是调它）
3. 三端：同一模型在 cpu / gpu / npu 三条路上的延迟并排
"""
import json
import os
import sys
import time

import numpy as np
import openvino as ov

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
import npuforge as nf
from npuforge.backends.cpu import CpuCompiled
from npuforge.backends.gpu import GpuBackend
from npuforge.backends.npu import NpuBackend
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

MODELS = [
    ("resnet18", "resnet18.onnx"),
    ("mobilenetv2", "mobilenetv2.onnx"),
    ("bert-base", "bert-base.onnx"),
    ("whisper-tiny", "whisper-tiny-encoder.onnx"),
    ("qwen2.5-0.5b", "qwen2.5-0.5b-prefill.onnx"),
]
rng = np.random.default_rng(31)
if len(sys.argv) > 1:                      # 只跑指定模型，用于排除同进程内存累积
    MODELS = [m for m in MODELS if m[0] in sys.argv[1:]]


def cosine(a, b):
    a = np.asarray(a, np.float32).ravel()
    b = np.asarray(b, np.float32).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def steady(fn, feed, n=20, warm=3):
    for _ in range(warm):
        fn(feed)
    t0 = time.perf_counter()
    for _ in range(n):
        fn(feed)
    return (time.perf_counter() - t0) / n * 1000


def steady_pair(fa, fb, feed, rounds=5, n=20, preheat=60):
    """交替多轮取中位数。两组做同样的输出转换，否则比的是封装开销不是 kernel。

    preheat 必须够：Arc iGPU 有 DVFS 慢启动，进程早期第一次编译后直接测量会低 20%
    （实测 qwen 首次 45.7ms / 热了之后 35.9ms），不预热比的是频率爬升不是后端。
    """
    for _ in range(preheat):
        fa(feed)
        fb(feed)
    ta, tb = [], []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(n):
            fa(feed)
        ta.append((time.perf_counter() - t0) / n * 1000)
        t0 = time.perf_counter()
        for _ in range(n):
            fb(feed)
        tb.append((time.perf_counter() - t0) / n * 1000)
    return float(np.median(ta)), float(np.median(tb))


gpu = GpuBackend()
print("GPU:", gpu.available(), gpu.device_name(), "| plugin:", os.path.basename(gpu._plugin or "-"))
npu = NpuBackend()
print("NPU:", npu.available())

rep = {"device": gpu.device_name(), "models": {}}
for tag, fname in MODELS:
    path = os.path.join(ROOT, "models", fname)
    rec = {}
    g = OnnxFrontend().load(path)
    rec["nodes"] = len(g)
    x = rng.standard_normal(g.inputs[0].shape).astype(np.float32)

    # 参考：同一份 IR 在 OV CPU 上跑
    xml, wbin = export_ir(g, weight_dtype="float32")
    core = ov.Core()
    m = core.read_model(xml, wbin)
    cpu_cm = core.compile_model(m, "CPU")
    y_ref = np.asarray(cpu_cm([x])[cpu_cm.output(0)]).astype(np.float32)
    rec["cpu_ms"] = round(steady(lambda f: cpu_cm([f]), x), 3)

    # 我们的 GPU 后端
    cg = None
    try:
        t0 = time.perf_counter()
        cg = gpu.compile(g)
        rec["compile_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        y = cg.run({cg.inputs[0]: x})[cg.outputs[0]].astype(np.float32)
        rec["cos"] = cosine(y, y_ref)
        rec["max_abs"] = float(np.abs(y - y_ref).max())
        rec["meta"] = cg.meta
    except Exception as e:
        rec["gpu_error"] = f"{type(e).__name__}: {str(e)[:200]}"

    # 裸 OV GPU（对照组：证明封装没有额外开销）
    gcm = None
    try:
        gcm = core.compile_model(m, "GPU")
    except Exception as e:
        rec["ov_gpu_error"] = f"{type(e).__name__}: {str(e)[:120]}"

    if cg is not None and gcm is not None:
        def ours(f):
            r = cg.run({cg.inputs[0]: f})
            return {k: np.asarray(v) for k, v in r.items()}

        def bare(f):
            r = gcm([f])
            return {str(i): np.asarray(r[gcm.output(i)]) for i in range(len(gcm.outputs))}

        ta, tb = steady_pair(lambda f: ours(f), lambda f: bare(f), x)
        rec["gpu_ms"] = round(ta, 3)
        rec["ov_gpu_ms"] = round(tb, 3)
        rec["vs_ov_ratio"] = round(tb / ta, 4)
    if cg is not None:
        cg.close()
    rep["models"][tag] = rec
    del cpu_cm, gcm, m
    import gc

    gc.collect()
    print(f"[{tag:14s}] cos={rec.get('cos', float('nan')):.8f} "
          f"max_abs={rec.get('max_abs', float('nan')):.2e} "
          f"ours={rec.get('gpu_ms')}ms ov={rec.get('ov_gpu_ms')}ms "
          f"ratio={rec.get('vs_ov_ratio')} compile={rec.get('compile_ms')}ms "
          f"{rec.get('gpu_error', '')}")

p = os.path.join(ROOT, "bench", "s4_gpu_backend.json")
json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("\nsaved ->", p)

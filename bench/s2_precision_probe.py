"""同一模型在 f16 / f32 两种整图精度下的 NPU 精度与延迟对比。"""
import os
import sys
import time

import numpy as np
import openvino as ov

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.backends.npu import NpuBackend
from npuforge.frontend.onnx_frontend import OnnxFrontend

CASES = [("resnet18", "resnet18.onnx"), ("whisper-tiny", "whisper-tiny-encoder.onnx")]
rng = np.random.default_rng(2026)


def cos(a, b):
    a, b = np.asarray(a, np.float32).ravel(), np.asarray(b, np.float32).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


b = NpuBackend()
if not b.available():
    print("NPU 不可用", b._err)
    sys.exit(1)

core = ov.Core()
for tag, fname in CASES:
    path = os.path.join(ROOT, "models", fname)
    g = OnnxFrontend().load(path)
    x = rng.standard_normal(g.inputs[0].shape).astype(np.float32)
    cm_ref = core.compile_model(path, "CPU")
    y_true = np.asarray(cm_ref([x])[cm_ref.output(0)])
    print(f"== {tag}")
    for dt, npdt in (("float16", np.float16), ("float32", np.float32)):
        try:
            t0 = time.perf_counter()
            cg = b.compile(g, dtype=dt)
            cms = (time.perf_counter() - t0) * 1000
            feed = {cg.inputs[0]: x.astype(npdt)}
            cg.run(feed)
            y = list(cg.run(feed).values())[0].astype(np.float32)
            for _ in range(3):
                cg.run(feed)
            N = 20
            t0 = time.perf_counter()
            for _ in range(N):
                cg.run(feed)
            ms = (time.perf_counter() - t0) / N * 1000
            print(f"   {dt:<8} cos={cos(y, y_true):.8f} max_abs={np.abs(y - y_true).max():.3e} "
                  f"compile={cms:.0f}ms steady={ms:.3f}ms blob={cg.meta['blob_bytes']}B")
            cg.close()
        except Exception as e:
            print(f"   {dt:<8} FAIL {type(e).__name__}: {str(e)[:200]}")

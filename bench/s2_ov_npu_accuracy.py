"""OpenVINO 自身在 NPU 上的精度天花板：同一 ONNX 分别跑 CPU 与 NPU，算 cosine。"""
import os
import sys

import numpy as np
import openvino as ov

ROOT = r"E:\Intel NPU推理后端自建"
CASES = [
    ("resnet18", "resnet18.onnx"),
    ("mobilenetv2", "mobilenetv2.onnx"),
    ("bert-base", "bert-base.onnx"),
    ("whisper-tiny", "whisper-tiny-encoder.onnx"),
    ("qwen2.5-0.5b", "qwen2.5-0.5b-prefill.onnx"),
]
rng = np.random.default_rng(2026)


def cos(a, b):
    a, b = np.asarray(a, np.float32).ravel(), np.asarray(b, np.float32).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


core = ov.Core()
rows = []
for tag, fname in CASES:
    path = os.path.join(ROOT, "models", fname)
    m = core.read_model(path)
    shp = [d.get_length() for d in m.input(0).get_partial_shape()]
    x = rng.standard_normal(shp).astype(np.float32)
    cpu = core.compile_model(m, "CPU")
    y_cpu = np.asarray(cpu([x])[cpu.output(0)])
    try:
        npu = core.compile_model(m, "NPU")
        y_npu = np.asarray(npu([x])[npu.output(0)])
        c = cos(y_cpu, y_npu)
        mx = float(np.abs(y_cpu.astype(np.float32) - y_npu.astype(np.float32)).max())
        print(f"{tag:<14} OV-NPU vs OV-CPU  cos={c:.8f}  max_abs={mx:.3e}")
        rows.append((tag, c, mx))
    except Exception as e:
        print(f"{tag:<14} OV-NPU FAIL {type(e).__name__}: {str(e)[:150]}")

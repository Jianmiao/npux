"""用 OpenVINO CPU 独立复核 9B 单层 ONNX（只做数值参考，不做主路径）。"""
import json
import os

import numpy as np
import openvino as ov

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b")
sim = os.path.join(ART, "probe_L0_seq8_sim.onnx")
hid = np.load(os.path.join(ART, "hidden_L0_seq8.npy"))
ref = np.load(os.path.join(ART, "ref_L0_seq8.npy"))
core = ov.Core()
model = core.read_model(sim)
cm = core.compile_model(model, "CPU")
out = cm(hid)
y = np.asarray(list(out.values())[0], dtype=np.float32)
a, b = y.ravel().astype(np.float64), ref.ravel().astype(np.float64)
cs = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
mx = float(np.max(np.abs(y - ref)))
d = {"device": "ov_cpu", "cos": round(cs, 7), "max_abs": round(mx, 6),
     "ref_std": round(float(ref.std()), 6), "y_std": round(float(y.std()), 6)}
print(json.dumps(d, ensure_ascii=False))
with open(os.path.join(ART, "probe_L0_seq8_ovcpu.json"), "w", encoding="utf-8") as f:
    json.dump(d, f, ensure_ascii=False, indent=2)

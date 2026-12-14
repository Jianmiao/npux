"""QDQ 单段 NPU 探针：f16 图 vs int8+DequantizeLinear 图。

用法：
  $env:NPUFORGE_KEEP_QDQ='1'
  .venv\\Scripts\\python.exe bench\\p11_qdq_probe.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["NPUFORGE_KEEP_QDQ"] = "1"
os.environ["NPUFORGE_QDQ_F16"] = "1"
import npuforge as nf  # noqa: E402

F16 = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b", "segmented", "mlp_seq8_sim.onnx")
QDQ = os.path.join(ROOT, "bench", "artifacts", "qwen35_9b", "segmented", "mlp_seq8_qdq.onnx")


def cos(a, b):
    x, y = np.asarray(a).ravel().astype(np.float64), np.asarray(b).ravel().astype(np.float64)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def run(path, feeds):
    m = nf.load(path, device="npu")
    y = np.asarray(next(iter(m.run(feeds).values())))
    meta = next(iter(m._compiled.values())).meta
    m.close()
    return y, meta


def main():
    rs = np.random.RandomState(20261214)
    h = (rs.randn(1, 8, 4096) * 0.02).astype(np.float16)
    a = (rs.randn(1, 8, 4096) * 0.02).astype(np.float16)
    feeds16 = {"hidden": h, "attn": a}
    y1, m1 = run(F16, feeds16)
    y2, m2 = run(QDQ, feeds16)
    print({"cos_f16_vs_qdq": round(cos(y1, y2), 7),
           "max_abs": round(float(np.abs(y1.astype(np.float32) - y2.astype(np.float32)).max()), 6),
           "f16_meta": {k: m1.get(k) for k in ("blob_bytes", "weights_bytes")},
           "qdq_meta": {k: m2.get(k) for k in ("blob_bytes", "weights_bytes")}})


if __name__ == "__main__":
    main()

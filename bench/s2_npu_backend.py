"""S2-2 NpuBackend 端到端：5 模型逐个走 compile -> run -> 对拍。

报表口径：每个模型记「导出是否成功 / VCL 是否成功 / cosine / max_abs / 延迟」。
导出器还没覆盖的算子会在这里明确报出来，作为后续补齐清单。
"""

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import openvino as ov

import npuforge as nf
from npuforge.backends.npu import NpuBackend
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

MODELS = os.path.join(ROOT, "models")
CASES = [
    ("resnet18", "resnet18.onnx"),
    ("mobilenetv2", "mobilenetv2.onnx"),
    ("bert-base", "bert-base.onnx"),
    ("whisper-tiny", "whisper-tiny-encoder.onnx"),
    ("qwen2.5-0.5b", "qwen2.5-0.5b-prefill.onnx"),
]
OUT = os.path.join(ROOT, "bench", "ir")
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(2026)
report = {}


def ref_run(xml_path, x):
    """同一张导出 IR 在 OpenVINO CPU 上的输出，作为数值基准。"""
    m = ov.Core().read_model(xml_path)
    cm = ov.Core().compile_model(m, "CPU")
    return np.asarray(cm([x])[cm.output(0)])


def ref_onnx(onnx_path, x):
    """原始 ONNX 在 OpenVINO CPU（f32）上的输出，作为更严格的外部真值。"""
    cm = ov.Core().compile_model(onnx_path, "CPU")
    return np.asarray(cm([x])[cm.output(0)])


def cosine(a, b):
    a = np.asarray(a, np.float32).ravel()
    b = np.asarray(b, np.float32).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def one(tag, fname, backend):
    rec = {"model": fname}
    path = os.path.join(MODELS, fname)
    if not os.path.exists(path):
        rec["status"] = "missing"
        return rec
    try:
        g = OnnxFrontend().load(path)
    except Exception as e:
        rec.update(status="frontend_fail", error=f"{type(e).__name__}: {e}")
        return rec

    rec["nodes"] = len(g.ops)
    rec["in_shape"] = list(g.inputs[0].shape)

    try:
        xml, wbin = export_ir(g)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        rec.update(status="export_fail", error=f"{type(e).__name__}: {e}", trace=tb[-1500:])
        print("  --- traceback ---")
        print("\n".join(tb.strip().split("\n")[-8:]))
        return rec
    xp = os.path.join(OUT, f"s2_{tag}.xml")
    open(xp, "wb").write(xml)
    open(os.path.join(OUT, f"s2_{tag}.bin"), "wb").write(wbin)
    rec["xml_bytes"] = len(xml)
    rec["weights_bytes"] = len(wbin)

    x = rng.standard_normal(g.inputs[0].shape).astype(np.float32)
    try:
        y_ref = ref_run(xp, x).astype(np.float32).ravel()
    except Exception as e:
        rec.update(status="ov_ref_fail", error=f"{type(e).__name__}: {e}")
        return rec
    try:
        y_true = ref_onnx(path, x).astype(np.float32).ravel()
    except Exception as e:
        y_true = None
        rec["onnx_ref_error"] = f"{type(e).__name__}: {str(e)[:200]}"

    try:
        t0 = time.perf_counter()
        cg = backend.compile(g, dtype="float32")
        rec["compile_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    except Exception as e:
        rec.update(status="vcl_fail", error=f"{type(e).__name__}: {str(e)[:400]}")
        return rec

    rec["blob_bytes"] = cg.meta.get("blob_bytes")
    try:
        feed = {cg.inputs[0]: x.astype(np.float32)}
        y = list(cg.run(feed).values())[0].astype(np.float32).ravel()
        rec["cosine"] = cosine(y, y_ref)
        rec["max_abs"] = float(np.abs(y - y_ref).max())
        rec["top1_same"] = bool(np.argmax(y) == np.argmax(y_ref))
        if y_true is not None:
            rec["cosine_vs_onnx"] = cosine(y, y_true)
            rec["max_abs_vs_onnx"] = float(np.abs(y - y_true).max())
            rec["top1_vs_onnx"] = bool(np.argmax(y) == np.argmax(y_true))
            k = min(5, y.size)
            rec["top5_vs_onnx"] = bool(np.argmax(y) in np.argsort(-y_true)[:k])
        for _ in range(3):
            cg.run(feed)
        N = 20
        t0 = time.perf_counter()
        for _ in range(N):
            cg.run(feed)
        rec["steady_ms"] = round((time.perf_counter() - t0) / N * 1000, 3)
        best = rec.get("cosine_vs_onnx", rec["cosine"])
        rec["status"] = "ok" if best >= 0.999999 else "low_cosine"
        rec["meets_999999"] = bool(rec["cosine"] >= 0.999999 and best >= 0.999999)
    except Exception as e:
        rec.update(status="run_fail", error=f"{type(e).__name__}: {str(e)[:400]}")
    finally:
        cg.close()
    return rec


def main():
    b = NpuBackend()
    if not b.available():
        print("NPU backend 不可用:", b._err)
        return
    for tag, fname in CASES:
        r = one(tag, fname, b)
        report[tag] = r
        st = r["status"]
        extra = ""
        if st == "ok":
            extra = (f" cos_ir={r['cosine']:.8f} cos_onnx={r.get('cosine_vs_onnx', float('nan')):.8f} "
                     f"max_abs={r['max_abs']:.2e} top1={r['top1_same']} "
                     f"top5_onnx={r.get('top5_vs_onnx')} "
                     f"compile={r['compile_ms']}ms steady={r['steady_ms']}ms blob={r['blob_bytes']}B")
        elif "error" in r:
            extra = "  " + r["error"]
        print(f"[{tag:14s}] {st}{extra}")

    json.dump(report, open(os.path.join(ROOT, "bench", "s2_npu_backend.json"), "w"),
              indent=2, ensure_ascii=False)
    print("saved -> bench/s2_npu_backend.json")


if __name__ == "__main__":
    main()

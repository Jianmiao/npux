"""S0-3：OpenVINO 官方栈的基线数据。

目的：拿到「官方在同一台机器、同一批模型、同一精度」上的延迟，
作为后续判断我们自研后端是否达到 90% 的参照。不是评测 OpenVINO 好坏。

测法：每个模型 × 4 个设备（CPU / GPU / NPU / AUTO），
      各自记录「编译耗时」与「稳态单次推理延迟中位数」。
编译失败也照实记录——官方在哪些模型上编不过，正是我们要补的缺口。

用法：
    python bench/s0_baseline_ov.py                # 默认 CV 两模型
    python bench/s0_baseline_ov.py --models resnet18,mobilenetv2,bert-base,whisper-tiny
    python bench/s0_baseline_ov.py --devices CPU,GPU,NPU
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TORCH_HOME", os.path.join(ROOT, ".torch"))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf"))

import numpy as np

MODEL_DIR = os.path.join(ROOT, "models")
OUT_PATH = os.path.join(ROOT, "bench", "s0_baseline_ov.json")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)


# ---------------------------------------------------------------- 导出
def export_resnet18(path):
    import torch
    import torchvision

    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT).eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(m, dummy, path, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"])
    return (1, 3, 224, 224)


def export_mobilenetv2(path):
    import torch
    import torchvision

    m = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.DEFAULT).eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(m, dummy, path, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"])
    return (1, 3, 224, 224)


def _make_encoder(d_model, nhead, ffn, layers):
    """与 BERT / Whisper / Qwen 同构的 transformer 栈。

    直接用 nn.TransformerEncoder 而不是 HF 的模型类：
    transformers 5.x 的内部实现与 ONNX tracer 不兼容（cache_position 等新 API），
    而 S0 只需要「层数 / 隐藏维 / FFN / 头数 一致」的计算图，
    算子序列与真实模型等价，导出稳定。
    """
    import torch

    layer = torch.nn.TransformerEncoderLayer(
        d_model=d_model, nhead=nhead, dim_feedforward=ffn,
        batch_first=True, activation="gelu", norm_first=True,
    )
    return torch.nn.TransformerEncoder(layer, num_layers=layers).eval()


def export_bert_base(path):
    """bert-base 同构：12 层 / 768 hidden / 12 头 / 3072 FFN，seq=128。"""
    import torch

    m = _make_encoder(768, 12, 3072, 12)
    x = torch.randn(1, 128, 768)
    torch.onnx.export(m, x, path, opset_version=17, dynamo=False,
                      input_names=["hidden"], output_names=["out"], dynamic_axes=None)
    return {"hidden": (1, 128, 768)}


def export_whisper_tiny(path):
    """whisper-tiny encoder 同构：4 层 / 384 hidden / 6 头 / 1536 FFN，seq=1500。"""
    import torch

    m = _make_encoder(384, 6, 1536, 4)
    x = torch.randn(1, 1500, 384)
    torch.onnx.export(m, x, path, opset_version=17, dynamo=False,
                      input_names=["hidden"], output_names=["out"], dynamic_axes=None)
    return {"hidden": (1, 1500, 384)}


def export_qwen05b(path):
    """Qwen2.5-0.5B 的 transformer 栈同构：24 层 / 896 hidden / 14 头 / 4864 FFN。

    省掉 151936×896 的 embedding（它占 0.5B 里的一半参数，但对编译难度无影响），
    导出 prefill 形态，seq=128。decode 形态留给 S6 做 bucketing。
    """
    import torch

    m = _make_encoder(896, 14, 4864, 24)
    x = torch.randn(1, 128, 896)
    torch.onnx.export(m, x, path, opset_version=17, dynamo=False,
                      input_names=["hidden"], output_names=["out"], dynamic_axes=None)
    return {"hidden": (1, 128, 896)}


EXPORTERS = {
    "resnet18": (export_resnet18, "resnet18.onnx"),
    "mobilenetv2": (export_mobilenetv2, "mobilenetv2.onnx"),
    "bert-base": (export_bert_base, "bert-base.onnx"),
    "whisper-tiny": (export_whisper_tiny, "whisper-tiny-encoder.onnx"),
    "qwen2.5-0.5b": (export_qwen05b, "qwen2.5-0.5b-prefill.onnx"),
}


def ensure_model(key: str) -> str:
    fn, fname = EXPORTERS[key]
    path = os.path.join(MODEL_DIR, fname)
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        print(f"  [cache] {fname} {os.path.getsize(path)/1e6:.1f} MB")
        return path
    print(f"  [export] {key} ...")
    fn(path)
    print(f"  [export] {fname} {os.path.getsize(path)/1e6:.1f} MB")
    return path


# ---------------------------------------------------------------- 测速
def make_feeds(model, rng):
    feeds = {}
    for inp in model.inputs:
        shape = list(inp.get_partial_shape())
        shape = [1 if d.is_dynamic else d.get_length() for d in shape]
        et = inp.get_element_type().get_type_name()
        if "i" in et and ("32" in et or "64" in et):
            feeds[inp] = np.ones(shape, dtype=np.int32 if "32" in et else np.int64)
        else:
            feeds[inp] = rng.standard_normal(shape).astype(np.float32)
    return feeds


def bench(compiled, feeds, warmup=3, iters=15):
    for _ in range(warmup):
        compiled(feeds)
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        compiled(feeds)
        ts.append((time.perf_counter() - t) * 1000.0)
    ts = np.asarray(ts)
    return {"median_ms": round(float(np.median(ts)), 3),
            "min_ms": round(float(ts.min()), 3),
            "p90_ms": round(float(np.percentile(ts, 90)), 3),
            "iters": iters}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="resnet18,mobilenetv2")
    ap.add_argument("--devices", default="CPU,GPU,NPU,AUTO")
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    import openvino as ov

    print(f"OpenVINO {ov.__version__}")
    core = ov.Core()
    available = core.available_devices
    print(f"available_devices = {available}")

    rng = np.random.default_rng(20261212)
    report = {"openvino": ov.__version__, "available_devices": available,
              "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}

    devs = [d.strip() for d in args.devices.split(",") if d.strip()]

    for key in [m.strip() for m in args.models.split(",") if m.strip()]:
        if key not in EXPORTERS:
            print(f"跳过未知模型 {key}")
            continue
        print(f"\n=== {key} ===")
        try:
            path = ensure_model(key)
        except Exception as e:
            print(f"  导出失败: {e!r}")
            report["models"][key] = {"export_error": repr(e)[:500]}
            continue

        entry = {"path": os.path.basename(path),
                 "size_mb": round(os.path.getsize(path) / 1e6, 1), "devices": {}}
        report["models"][key] = entry

        for dev in devs:
            if dev not in available and dev != "AUTO":
                entry["devices"][dev] = {"ok": False, "error": "设备不可用"}
                print(f"  {dev:5s} 不可用")
                continue
            try:
                model = core.read_model(path)
                t0 = time.perf_counter()
                compiled = core.compile_model(model, dev)
                compile_ms = (time.perf_counter() - t0) * 1000
                feeds = make_feeds(compiled, rng)
                r = bench(compiled, feeds)
                r.update({"ok": True, "compile_ms": round(compile_ms, 1),
                          "inputs": [f"{i.get_any_name()}{list(i.get_partial_shape())}"
                                     for i in compiled.inputs]})
                entry["devices"][dev] = r
                print(f"  {dev:5s} compile {compile_ms:8.1f} ms   "
                      f"infer {r['median_ms']:8.3f} ms  (min {r['min_ms']:.3f})")
            except Exception as e:
                msg = str(e).replace("\n", " ")[:400]
                entry["devices"][dev] = {"ok": False, "error": msg}
                print(f"  {dev:5s} 失败: {msg[:160]}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n基线 -> {args.out}")

    # 汇总表
    print("\n" + "=" * 78)
    print(f"{'model':14s} {'device':6s} {'compile_ms':>11s} {'median_ms':>10s} {'ok':>4s}")
    for m, e in report["models"].items():
        for d, r in e.get("devices", {}).items():
            print(f"{m:14s} {d:6s} {r.get('compile_ms', -1):11.1f} "
                  f"{r.get('median_ms', -1):10.3f} {str(r.get('ok')):>4s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

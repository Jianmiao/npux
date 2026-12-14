"""P9-1：未适配模型接入诊断。

模型全部是「通用 PyTorch 导出」，没有针对 NPU 改一行：
  ViT-B/16、ConvNeXt-T、Swin-T、EfficientNet-B0、DeepLabV3-ResNet50。
每个模型：导出 ONNX（固定 shape）→ torch 参考输出 → nf.load NPU → cos/耗时。
失败不中断，记录在哪一步、哪个算子。
"""
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("TORCH_HOME", os.path.join(ROOT, ".torch"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402

import npuforge as nf  # noqa: E402

OUT = os.path.join(ROOT, "bench", "p9_wild.json")
ART = os.path.join(ROOT, "bench", "artifacts", "wild")


def build(name):
    if name == "vit_b_16":
        m = torchvision.models.vit_b_16(weights=None).eval()
        # torchvision 这套 ViT 的 class_token 和 head 随机初始化后是全零，
        # 输出恒 0，对拍没有信息量；手动扰动权重只验证结构，不涉及语义。
        with torch.no_grad():
            m.class_token.normal_(0, 0.02)
            m.heads.head.weight.normal_(0, 0.02)
        x = torch.randn(1, 3, 224, 224)
        post = lambda o: o
    elif name == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights=None).eval()
        x = torch.randn(1, 3, 224, 224)
        post = lambda o: o
    elif name == "swin_t":
        m = torchvision.models.swin_t(weights=None).eval()
        x = torch.randn(1, 3, 224, 224)
        post = lambda o: o
    elif name == "efficientnet_b0":
        # 随机权重 + eval 模式的 BN 会把激活逐层压到 1e-13，输出全零没法对拍；
        # 这个模型直接用官方预训练权重（20 MB，只用于结构/数值验证）。
        m = torchvision.models.efficientnet_b0(weights="DEFAULT").eval()
        x = torch.randn(1, 3, 224, 224)
        post = lambda o: o
    elif name == "deeplabv3_resnet50":
        m = torchvision.models.segmentation.deeplabv3_resnet50(weights=None, weights_backbone=None).eval()
        x = torch.randn(1, 3, 224, 224)
        post = lambda o: o["out"]
    elif name == "regnet_y_400mf":
        m = torchvision.models.regnet_y_400mf(weights=None).eval()
        x = torch.randn(1, 3, 224, 224)
        post = lambda o: o
    elif name == "mnasnet0_5":
        # 随机权重 + eval BN 同样会逐层衰减到全零，改用官方预训练权重。
        m = torchvision.models.mnasnet0_5(weights="DEFAULT").eval()
        x = torch.randn(1, 3, 224, 224)
        post = lambda o: o
    elif name == "shufflenet_v2_x1_0":
        m = torchvision.models.shufflenet_v2_x1_0(weights=None).eval()
        x = torch.randn(1, 3, 224, 224)
        post = lambda o: o
    elif name == "densenet121":
        m = torchvision.models.densenet121(weights=None).eval()
        x = torch.randn(1, 3, 224, 224)
        post = lambda o: o
    else:
        raise KeyError(name)
    return m, x, post


def main():
    torch.set_grad_enabled(False)
    # torchvision 的 ViT 在 no_grad 下会走 aten::_native_multi_head_attention，
    # 这个算子导不出 ONNX；关掉 fastpath 回到可导出的分解实现。
    try:
        torch.backends.mha.set_fastpath_enabled(False)
    except Exception:  # noqa: BLE001
        pass
    names = [n.strip() for n in (sys.argv[1] if len(sys.argv) > 1 else
                                 "vit_b_16,convnext_tiny,swin_t,efficientnet_b0,deeplabv3_resnet50,"
                                 "regnet_y_400mf,mnasnet0_5,shufflenet_v2_x1_0,densenet121").split(",")]
    os.makedirs(ART, exist_ok=True)
    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}
    if os.path.exists(OUT):
        try:
            with open(OUT, encoding="utf-8") as f:
                report["models"] = json.load(f).get("models", {})
        except Exception:  # noqa: BLE001
            pass

    for name in names:
        print(f"\n=== {name} ===", flush=True)
        entry = {"ok": False}
        report["models"][name] = entry
        try:
            m, x, post = build(name)
            with torch.no_grad():
                ref = post(m(x)).numpy().astype(np.float32)
            entry["out_shape"] = list(ref.shape)
            entry["ref_std"] = round(float(ref.std()), 6)
            path = os.path.join(ART, f"{name}.onnx")
            t0 = time.perf_counter()
            torch.onnx.export(m, x, path, opset_version=17, dynamo=False,
                              input_names=["input"], output_names=["output"])
            entry["export_s"] = round(time.perf_counter() - t0, 2)
            entry["onnx_mb"] = round(os.path.getsize(path) / 1e6, 1)
            print(f"  onnx {entry['onnx_mb']} MB", flush=True)

            t0 = time.perf_counter()
            net = nf.load(path, device="npu")
            entry["compile_s"] = round(time.perf_counter() - t0, 2)
            y = net.run({"input": x.numpy().astype(np.float32)})
            out = np.asarray(next(iter(y.values())), np.float64).ravel()
            r = ref.astype(np.float64).ravel()
            cos = float(np.dot(out, r) / (np.linalg.norm(out) * np.linalg.norm(r) + 1e-12))
            entry.update({"ok": True, "cos": round(cos, 7),
                          "max_abs": round(float(np.max(np.abs(out - r))), 6)})
            print(f"  NPU {entry['compile_s']} s  cos {cos:.7f}  max_abs {entry['max_abs']}", flush=True)
            net.close()
        except Exception as e:  # noqa: BLE001
            entry["error"] = repr(e)[:800]
            entry["stage"] = "load_or_run"
            entry["trace"] = traceback.format_exc()[-1200:]
            print(f"  FAIL: {e!r}"[:300], flush=True)

        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    ok = [r for r in report["models"].values() if r.get("ok")]
    report["summary"] = {
        "tested": len(report["models"]),
        "full_npu": len(ok),
        "success_rate": round(len(ok) / max(1, len(report["models"])), 4),
        "cos_min": min((r["cos"] for r in ok), default=None),
        "cos_max": max((r["cos"] for r in ok), default=None),
        "compile_s_min": min((r["compile_s"] for r in ok), default=None),
        "compile_s_max": max((r["compile_s"] for r in ok), default=None),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n-> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

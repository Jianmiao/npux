"""P10-D1：验证 NPU 是否能编译“任意长度单 blob”的动态 shape 图。

做三组对照：
  A. 动态 seq 的 ONNX -> npuforge nf.load（前端策略）
  B. 同一动态 ONNX -> OpenVINO Core compile_model("NPU")（绕过我们前端，直接问 NPU 插件）
  C. 同结构静态 seq=8 -> npuforge nf.load + 实际 run（证明探针图本身可跑）

用法：
  .venv\\Scripts\\python.exe bench\\p10_dynamic_blob_probe.py
"""
import json
import os
import sys
import traceback

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "bench", "artifacts", "dynamic_probe")


class AddOne(nn.Module):
    def forward(self, x):
        return x + 1.0


def export(dynamic: bool, path: str):
    m = AddOne().eval()
    x = torch.randn(1, 8, 64, dtype=torch.float32)
    axes = {"x": {1: "seq"}} if dynamic else None
    torch.onnx.export(
        m, (x,), path, input_names=["x"], output_names=["y"],
        opset_version=17, dynamic_axes=axes, do_constant_folding=True, dynamo=False)
    return path


def shape_of(path):
    import onnx
    m = onnx.load(path)
    dims = []
    for d in m.graph.input[0].type.tensor_type.shape.dim:
        dims.append(d.dim_value if d.HasField("dim_value") else (d.dim_param or "?"))
    return dims


def try_nf(path):
    import npuforge as nf
    try:
        net = nf.load(path, device="npu")
        y = np.asarray(next(iter(net.run({"x": np.ones((1, 8, 64), np.float32)}).values())))
        return {"ok": True, "out_shape": list(y.shape), "out0": float(y.ravel()[0])}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "type": type(e).__name__, "error": str(e).splitlines()[0][:300]}


def try_ov(path):
    import openvino as ov
    try:
        core = ov.Core()
        m = core.read_model(path)
        ps = m.input(0).get_partial_shape()
        cm = core.compile_model(m, "NPU")
        return {"ok": True, "partial_shape": str(ps), "inputs": len(cm.inputs)}
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc().splitlines()
        return {"ok": False, "partial_shape": str(ps) if "ps" in locals() else None,
                "type": type(e).__name__, "error": str(e).splitlines()[0][:300],
                "where": tb[-2][:200] if len(tb) >= 2 else ""}


def main():
    dyn = export(True, os.path.join(OUT, "addone_dyn.onnx"))
    sta = export(False, os.path.join(OUT, "addone_static8.onnx"))

    res = {
        "dynamic_onnx": {"path": dyn, "input_shape": shape_of(dyn),
                         "npuforge": try_nf(dyn), "openvino_npu": try_ov(dyn)},
        "static8_onnx": {"path": sta, "input_shape": shape_of(sta),
                         "npuforge": try_nf(sta), "openvino_npu": try_ov(sta)},
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    with open(os.path.join(OUT, "probe.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

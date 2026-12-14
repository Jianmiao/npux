"""P3-3 异常语义：三类必须有明确、可执行的提示。

1. 动态 shape → 编译前拒绝（Meteor Lake NPU 永久不支持）
2. 算子不支持 → 自动回退 CPU 段，整图仍可跑（不是报错退出）
3. 显存不足 → 明确报出估算值与可用值（不靠驱动抛 INVALID_ARGUMENT）
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
import npuforge as nf  # noqa: E402

OUT = os.path.join(ROOT, "bench", "artifacts", "p3")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(9)
rep = {}

# ---------------------------------------------------------------- 1. 动态 shape
print("[1] 动态 shape")
xn = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 8])
yn = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 4])
W = helper.make_tensor("W", TensorProto.FLOAT, [8, 4], rng.standard_normal((8, 4)).astype(np.float32))
g = helper.make_graph([helper.make_node("MatMul", ["x", "W"], ["y"])], "dyn", [xn], [yn], [W])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
m.ir_version = 9
p = os.path.join(OUT, "dyn.onnx")
onnx.save(m, p)
try:
    nf.load(p)
    rep["dynamic_shape"] = "NO_ERROR(坏)"
except Exception as e:  # noqa: BLE001
    rep["dynamic_shape"] = type(e).__name__ + ": " + str(e).strip().splitlines()[-1][:140]
print("   ", rep["dynamic_shape"])

# ---------------------------------------------------------------- 2. 不支持算子
print("[2a] 三端都无实现的算子（GridSample）")
p_gs = os.path.join(ROOT, "bench", "corpus_models", "gridsample.onnx")
try:
    mm = nf.load(p_gs)          # device=None → NPU 优先 + CPU 兜底
    x = rng.random((1, 4, 8, 8), dtype=np.float32)
    grid = rng.random((1, 4, 4, 2), dtype=np.float32) * 2 - 1
    out = mm.run({"x": x, "grid": grid})
    rep["no_backend"] = {"ok": True, "outputs": list(out)}
    mm.close()
except Exception as e:  # noqa: BLE001
    rep["no_backend"] = {"ok": False, "error": str(e).strip().splitlines()[-1][:140]}
print("   ", rep["no_backend"])

print("[2b] 部分算子落 CPU 的自动切分（resnet18 同链路段摘要）")
try:
    m2 = nf.load(os.path.join(ROOT, "models", "resnet18.onnx"))
    m2.run({m2._build.__self__ if False else "input": np.zeros((1, 3, 224, 224), np.float32)})
    cg = m2._compiled[list(m2._compiled.keys())[0]]
    seg = getattr(cg, "segment_summary", None)
    seg = seg() if callable(seg) else seg
    rep["segments"] = {"ok": True, "summary": seg}
    m2.close()
except Exception as e:  # noqa: BLE001
    rep["segments"] = {"ok": False, "error": str(e).strip().splitlines()[-1][:140]}
print("   ", rep["segments"])

# ---------------------------------------------------------------- 3. 显存不足
print("[3] 显存不足：编译前预检")
sh = helper.make_tensor("sh", TensorProto.INT64, [2], [65536, 65536])
val = helper.make_tensor("v", TensorProto.FLOAT, [], np.array([0.0], np.float32))
gb = helper.make_graph(
    [helper.make_node("ConstantOfShape", ["sh"], ["y"], value=val)], "big", [],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [65536, 65536])], [sh, val])
mb = helper.make_model(gb, opset_imports=[helper.make_opsetid("", 13)])
mb.ir_version = 9
p_big = os.path.join(OUT, "big.onnx")
onnx.save(mb, p_big)
try:
    nf.load(p_big, device="npu").run({})     # 编译在 run 时发生
    rep["oom"] = "NO_ERROR(坏)"
except Exception as e:  # noqa: BLE001
    rep["oom"] = type(e).__name__ + ": " + str(e).strip().splitlines()[-1][:150]
print("   ", rep["oom"])

import json  # noqa: E402

json.dump(rep, open(os.path.join(ROOT, "bench", "p3_semantics.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("\nsaved -> bench/p3_semantics.json")

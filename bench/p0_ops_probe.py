"""P0-1/P1：逐个算子造最小 ONNX，跑覆盖率三分类，找出「前端能导、NPU 不接」的算子。

输出：bench/p0_ops_probe.json
  {op: {class: supported|npu_unsupported|frontend_blocked, detail}}
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, ".")
from npuforge.coverage import report

OUT_DIR = "bench/probe_models"
os.makedirs(OUT_DIR, exist_ok=True)


def _model(name, nodes, inputs, outputs, inits=()):
    g = helper.make_graph(list(nodes), name, list(inputs), list(outputs), list(inits))
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    p = os.path.join(OUT_DIR, f"{name}.onnx")
    onnx.save(m, p)
    return p


def vi(name, shape, dt=TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, dt, shape)


def build_cases():
    cases = {}
    x = vi("x", [1, 4, 8, 8])
    y = vi("y", [1, 4, 8, 8])
    o = vi("o", [1, 4, 8, 8])
    for op, extra in [("Sqrt", {}), ("Erf", {}), ("Exp", {}), ("Log", {}),
                      ("Abs", {}), ("Neg", {}), ("Tanh", {}), ("Relu", {})]:
        cases[op] = _model(op.lower(), [helper.make_node(op, ["x"], ["o"], name=op)],
                           [x], [o], **extra)
    cases["Pow"] = _model("pow", [helper.make_node("Pow", ["x", "y"], ["o"])], [x, y], [o])
    cases["Mod"] = _model("mod", [helper.make_node("Mod", ["x", "y"], ["o"])], [x, y], [o])
    cases["Min"] = _model("min", [helper.make_node("Min", ["x", "y"], ["o"])], [x, y], [o])
    cases["Max"] = _model("max", [helper.make_node("Max", ["x", "y"], ["o"])], [x, y], [o])
    cases["Softmax"] = _model("softmax", [helper.make_node("Softmax", ["x"], ["o"], axis=1)],
                              [x], [o])
    cases["Transpose"] = _model("transpose",
                                [helper.make_node("Transpose", ["x"], ["o"], perm=[0, 1, 3, 2])],
                                [x], [o])
    idx = numpy_helper.from_array(np.array([0, 2], dtype=np.int64), "idx")
    cases["Gather"] = _model("gather",
                             [helper.make_node("Gather", ["x", "idx"], ["o"], axis=2)],
                             [x], [vi("o", [1, 4, 2, 8])], [idx])
    cases["Einsum"] = _model("einsum",
                             [helper.make_node("Einsum", ["x", "y"], ["o"], equation="abcd,abcd->abcd")],
                             [x, y], [o])
    cases["TopK"] = _model("topk", [helper.make_node("TopK", ["x", "k"], ["v", "i"], axis=1)],
                           [x], [vi("v", [1, 2, 8, 8]), vi("i", [1, 2, 8, 8], TensorProto.INT64)],
                           [numpy_helper.from_array(np.array([2], dtype=np.int64), "k")])
    cases["NonMaxSuppression"] = _model(
        "nms", [helper.make_node("NonMaxSuppression", ["b", "s"], ["sel"])],
        [vi("b", [1, 10, 4]), vi("s", [1, 1, 10])], [vi("sel", [3, 3], TensorProto.INT64)])
    cases["Resize"] = _model("resize",
                             [helper.make_node("Resize", ["x", "roi", "scales"], ["o"],
                                               mode="nearest")],
                             [x], [vi("o", [1, 4, 16, 16])],
                             [numpy_helper.from_array(np.zeros(0, np.float32), "roi"),
                              numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "scales")])
    return cases


def classify(op, path):
    try:
        r = report(path)
    except Exception as e:  # noqa: BLE001
        return {"class": "error", "detail": str(e).splitlines()[0][:160]}
    if r.get("frontend_blocked"):
        return {"class": "frontend_blocked", "detail": r.get("blocked_op")}
    if r["layers_on_npu"] == 0:
        return {"class": "npu_unsupported", "detail": "query 返回 0 层"}
    if r["coverage_compute"] == 1.0:
        return {"class": "supported", "detail": f"{r['layers_on_npu']}/{r['layers_total']}"}
    return {"class": "partial", "detail": f"{r['layers_on_npu']}/{r['layers_total']}"}


def main():
    res = {}
    for op, path in build_cases().items():
        res[op] = classify(op, path)
        print(f"{op:20s} {res[op]['class']:18s} {res[op]['detail']}")
    json.dump(res, open("bench/p0_ops_probe.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已写 bench/p0_ops_probe.json")


if __name__ == "__main__":
    main()

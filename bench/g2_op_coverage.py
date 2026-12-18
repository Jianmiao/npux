"""G2 算子覆盖清单：扫描真实/合成模型 → 统计 IR 算子覆盖与 NPU 可导出性。

输出 JSON 到 artifacts/g2/op_coverage.json，并打印 markdown 表格。
"""
from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npux.backends.cpu.executor import OPS  # noqa: E402
from npux.frontend.ir_export import export_ir  # noqa: E402
from npux.frontend.onnx_frontend import OnnxFrontend  # noqa: E402

REAL = [
    ROOT / "artifacts" / "packs" / "mobilenetv2_p2" / "onnx" / "mobilenetv2.onnx",
    ROOT / "artifacts" / "packs" / "bert-base_p2" / "onnx" / "bert-base.onnx",
]


def _build_synth(name, nodes, inputs, outputs, inits, opset=18):
    g = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info(n, t, s) for n, t, s in inputs],
        [helper.make_tensor_value_info(n, t, None) for n, t in outputs],
        [numpy_helper.from_array(np.asarray(a), n) for n, a in inits],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 9
    return m


def synthetic_models():
    out = {}
    # CV 长尾：激活 / 归一化 / 上采样
    out["synth_cv_longtail"] = _build_synth(
        "cv_longtail",
        [
            helper.make_node("HardSwish", ["x"], ["a"]),
            helper.make_node("HardSigmoid", ["a"], ["b"]),
            helper.make_node("LeakyRelu", ["b"], ["c"]),
            helper.make_node("Softplus", ["c"], ["d"]),
            helper.make_node("Softsign", ["d"], ["e"]),
            helper.make_node("Round", ["e"], ["f"]),
            helper.make_node("Reciprocal", ["f"], ["g"]),
            helper.make_node("InstanceNormalization", ["g", "is", "ib"], ["h"]),
            helper.make_node("LRN", ["h"], ["i"], size=3),
            helper.make_node("Resize", ["i", "", "sc"], ["y"], mode="nearest"),
        ],
        [("x", TensorProto.FLOAT, [1, 4, 4, 4])],
        [("y", TensorProto.FLOAT)],
        [("is", np.ones(4, np.float32)), ("ib", np.zeros(4, np.float32)),
         ("sc", np.array([1, 1, 2, 2], np.float32))],
    )
    # 索引 / 归约 / 视图
    out["synth_reduce_index"] = _build_synth(
        "reduce_index",
        [
            helper.make_node("ReduceMin", ["x"], ["a"], axes=[1], keepdims=1),
            helper.make_node("ReduceProd", ["x"], ["b"], axes=[2], keepdims=0),
            helper.make_node("ReduceL2", ["x"], ["c"], axes=[2], keepdims=1),
            helper.make_node("LogSoftmax", ["x"], ["d"], axis=2),
            helper.make_node("ConstantOfShape", ["shp"], ["e"],
                             value=numpy_helper.from_array(np.array([0.5], np.float32))),
            helper.make_node("Trilu", ["x"], ["f"], upper=1),
            helper.make_node("ArgMax", ["x"], ["g"], axis=2, keepdims=0),
            helper.make_node("ArgMin", ["x"], ["h"], axis=2, keepdims=0),
            helper.make_node("TopK", ["x", "kk"], ["i", "j"], axis=2),
            helper.make_node("Gather", ["x", "idx"], ["k"], axis=1),
            helper.make_node("Slice", ["x", "st", "en", "ax"], ["l"]),
            helper.make_node("Pad", ["x", "pads"], ["m"], mode="constant"),
            helper.make_node("Split", ["x", "splits"], ["n", "o"], axis=1),
        ],
        [("x", TensorProto.FLOAT, [1, 3, 4]),
         ("idx", TensorProto.INT64, [2]), ("splits", TensorProto.INT64, [2])],
        [("a", TensorProto.FLOAT), ("b", TensorProto.FLOAT), ("c", TensorProto.FLOAT),
         ("d", TensorProto.FLOAT), ("e", TensorProto.FLOAT), ("f", TensorProto.FLOAT),
         ("g", TensorProto.INT64), ("h", TensorProto.INT64), ("i", TensorProto.FLOAT),
         ("j", TensorProto.INT64), ("k", TensorProto.FLOAT), ("l", TensorProto.FLOAT),
         ("m", TensorProto.FLOAT), ("n", TensorProto.FLOAT), ("o", TensorProto.FLOAT)],
        [("shp", np.array([1, 3], np.int64)), ("kk", np.array(2, np.int64)), ("st", np.array([0], np.int64)),
         ("en", np.array([2], np.int64)), ("ax", np.array([2], np.int64)),
         ("pads", np.array([0, 0, 1, 0, 0, 1], np.int64))],
    )
    return out


def audit_model(name, loader):
    try:
        g = loader()
    except Exception as e:  # noqa: BLE001
        return {"name": name, "status": "load_failed", "error": f"{type(e).__name__}: {e}"}
    ops = collections.Counter(op.type for op in g.ops)
    cpu_ok = {op: (op in OPS) for op in ops}
    npu_ok, npu_err = True, None
    try:
        export_ir(g, weight_dtype="float16")
    except Exception as e:  # noqa: BLE001
        npu_ok, npu_err = False, f"{type(e).__name__}: {str(e)[:300]}"
    total_nodes = sum(ops.values())
    cpu_nodes = sum(n for op, n in ops.items() if cpu_ok[op])
    return {
        "name": name,
        "status": "ok",
        "ops": dict(sorted(ops.items(), key=lambda kv: -kv[1])),
        "nodes": total_nodes,
        "cpu_supported_types": sum(cpu_ok.values()),
        "cpu_total_types": len(cpu_ok),
        "cpu_unsupported": sorted(op for op, ok in cpu_ok.items() if not ok),
        "cpu_node_coverage": round(cpu_nodes / max(total_nodes, 1), 4),
        "npu_export_ok": npu_ok,
        "npu_export_error": npu_err,
    }


def main():
    results = []
    for p in REAL:
        if p.exists():
            results.append(audit_model(p.name, lambda p=p: OnnxFrontend().load(str(p))))
    for name, m in synthetic_models().items():
        results.append(audit_model(name, lambda m=m: OnnxFrontend().load_proto(m, name)))

    # 汇总
    all_ops = set()
    for r in results:
        all_ops |= set(r.get("ops") or {})
    summary = {
        "models": len(results),
        "models_loaded": sum(1 for r in results if r["status"] == "ok"),
        "models_npu_export_ok": sum(1 for r in results if r.get("npu_export_ok")),
        "unique_ir_ops": len(all_ops),
        "cpu_supported_unique": len([o for o in all_ops if o in OPS]),
        "cpu_missing_unique": sorted(o for o in all_ops if o not in OPS),
    }
    report = {"summary": summary, "models": results}
    out = ROOT / "artifacts" / "g2" / "op_coverage.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"模型 {summary['models']} 张（加载成功 {summary['models_loaded']}，NPU 可导出 {summary['models_npu_export_ok']}）")
    print(f"IR 算子种类 {summary['unique_ir_ops']}，CPU 支持 {summary['cpu_supported_unique']}，缺失 {summary['cpu_missing_unique']}")
    print()
    print("| 模型 | 节点数 | IR 算子种类 | CPU 支持 | CPU 节点覆盖 | NPU 导出 |")
    print("|---|---:|---:|---:|---:|---|")
    for r in results:
        if r["status"] != "ok":
            print(f"| {r['name']} | - | - | - | - | 加载失败: {r.get('error')} |")
            continue
        print(f"| {r['name']} | {r['nodes']} | {r['cpu_total_types']} | {r['cpu_supported_types']} | "
              f"{r['cpu_node_coverage']*100:.2f}% | {'OK' if r['npu_export_ok'] else 'FAIL: ' + str(r['npu_export_error'])[:60]} |")
    print("wrote", out)


if __name__ == "__main__":
    main()
"""G3：控制流（If / Loop / Scan）的显式拒绝与 CPU 参考回退路径。

策略：
- 前端 ``OnnxFrontend.load`` 能识别控制流并把节点记进 ``graph.meta["control_flow"]``，
  不崩溃、方便 coverage/审计打印；
- 静态编译（``export_ir`` / ``build_dynamic_graph`` / ``CpuCompiled``）遇到控制流
  显式抛 ``ControlFlowNotSupportedError``，不再退化成 KeyError 或 vpux 内部错误；
- ``ControlFlowFallbackRuntime`` 把整张控制流图作为一个 fallback 段交给
  ``onnx.reference.ReferenceEvaluator``（纯 numpy 参考执行，不依赖 OpenVINO / ONNX Runtime），
  并在 ``plan()`` / ``stats`` 里明确记录回退策略。控制流前后的纯静态段可按张量边界
  用 ``split_graph``/``build_segment_pack`` 继续走 NPU，控制流段落 CPU 参考执行。
"""
from __future__ import annotations

import os

import numpy as np
import onnx

from .onnx_frontend import CONTROL_FLOW_OPS, ControlFlowNotSupportedError, OnnxFrontend


def detect_control_flow(model_or_path):
    """返回 ONNX 图中的控制流节点列表，元素为 {name, op_type, inputs, outputs}。"""
    model = onnx.load(model_or_path) if isinstance(model_or_path, (str, os.PathLike)) else model_or_path
    g = model.graph if hasattr(model, "graph") else model
    ops = []
    for node in g.node:
        if node.op_type in CONTROL_FLOW_OPS:
            ops.append({
                "name": node.name or f"{node.op_type}",
                "op_type": node.op_type,
                "inputs": [n for n in node.input if n],
                "outputs": [n for n in node.output if n],
            })
    return ops


def fallback_plan(path_or_ops, model_path=None):
    ops = detect_control_flow(path_or_ops) if not isinstance(path_or_ops, list) else path_or_ops
    op_types = sorted({o["op_type"] for o in ops})
    return {
        "model": os.path.abspath(model_path) if model_path else None,
        "has_control_flow": bool(ops),
        "ops": ops,
        "strategy": "explicit_reject_static_compile+split_control_flow_segment_to_cpu",
        "npu_compile": "rejected" if ops else "allowed",
        "fallback": {
            "device": "cpu",
            "executor": "onnx.reference.ReferenceEvaluator",
            "scope": "control_flow_segment",
            "op_types": op_types,
            "reason": "control_flow_ops_not_statically_compilable",
        } if ops else None,
        "segments": [{
            "name": "control_flow_fallback",
            "device": "cpu" if ops else None,
            "op_types": op_types,
            "ops": [o["name"] for o in ops],
            "note": "静态前后段可继续走 NPUX（split_graph / RoutePlan），本段由 CPU 参考执行器兜底",
        }] if ops else [],
    }


class ControlFlowFallbackRuntime:
    """带控制流 ONNX 模型的显式 fallback 运行时（整图单段落 CPU 参考执行器）。"""

    def __init__(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        self.path = os.path.abspath(path)
        self.model = onnx.load(self.path)
        self.plan = fallback_plan(self.model, self.path)
        self._ref = None
        self.stats = {
            "runs": 0,
            "fallback_from": "npux_static_compile",
            "fallback_to": "onnx.reference.ReferenceEvaluator",
            "fallback_reason": ("control_flow:" + ",".join(self.plan["fallback"]["op_types"])
                                if self.plan["has_control_flow"] else None),
            "fallbacks": 0,
            "last_record": None,
        }
        self.records = []

    @property
    def has_control_flow(self) -> bool:
        return bool(self.plan["has_control_flow"])

    def run(self, feeds: dict) -> dict:
        if self._ref is None:
            from onnx.reference import ReferenceEvaluator
            self._ref = ReferenceEvaluator(self.model)
        outs = self._ref.run(None, feeds)
        names = [o.name for o in self.model.graph.output]
        self.stats["runs"] += 1
        if self.plan["has_control_flow"]:
            self.stats["fallbacks"] += 1
        rec = {
            "model": self.path,
            "fallback_from": self.stats["fallback_from"],
            "fallback_to": self.stats["fallback_to"],
            "fallback_reason": self.stats["fallback_reason"],
            "segments": self.plan["segments"],
            "input_shapes": {k: list(np.asarray(v).shape) for k, v in feeds.items()},
            "output_shapes": {n: list(np.asarray(o).shape) for n, o in zip(names, outs)},
        }
        self.stats["last_record"] = rec
        self.records.append(rec)
        return {n: np.asarray(o) for n, o in zip(names, outs)}

    def close(self):
        self._ref = None
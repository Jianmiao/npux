"""Z2-0：盘点 X 前端 ATen lowering 最终落到哪些 IR 算子，并给出 Z2 优先级。

只做静态/元数据盘点，不触发任何 NPU 编译。输出 ``docs/z2_op_inventory.json``。

用法：
    .\\.venv\\Scripts\\python.exe bench\\z2_op_inventory.py
    .\\.venv\\Scripts\\python.exe bench\\z2_op_inventory.py --out docs\\z2_op_inventory.json
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


CATEGORIES = {
    "linear": {"MatMul", "Gemm", "Conv", "ConvTranspose"},
    "norm_reduce": {
        "LayerNormalization", "BatchNormalization", "GroupNormalization",
        "InstanceNormalization", "Softmax", "LogSoftmax", "ReduceSum",
        "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL2",
        "ArgMax",
    },
    "elementwise": {
        "Abs", "Add", "Cast", "Ceil", "Clip", "Div", "Elu", "Erf", "Exp",
        "Floor", "HardSigmoid", "HardSwish", "Identity", "LeakyRelu", "Log",
        "Max", "Min", "Mod", "Mul", "Neg", "Pow", "Reciprocal", "Relu",
        "Round", "Selu", "Sigmoid", "Silu", "Softplus", "Softsign", "Sqrt",
        "Sub", "Tanh",
    },
    "shape_layout": {
        "Concat", "Expand", "Flatten", "Pad", "Reshape", "Resize", "Slice",
        "Squeeze", "Tile", "Transpose", "Unsqueeze",
    },
    "indexing": {"Gather", "GatherElements", "ScatterND", "TopK", "Trilu"},
    "pool": {"AveragePool", "MaxPool", "GlobalAveragePool"},
}


def _category(op: str) -> str:
    for cat, ops in CATEGORIES.items():
        if op in ops:
            return cat
    return "other"


def scan_lowering(path: str) -> dict:
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    literal_ops: Counter = Counter()
    map_ops: Counter = Counter()
    dynamic_sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (fn.attr if isinstance(fn, ast.Attribute)
                    else fn.id if isinstance(fn, ast.Name) else "")
            if name in ("op", "LoweredOp") and node.args:
                a0 = node.args[0]
                if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                    literal_ops[a0.value] += 1
                else:
                    dynamic_sites.append({
                        "line": node.lineno, "expr": ast.unparse(a0),
                    })
        # `for _nm, _ir in { ... "aten": "IR" ... }.items():`
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            it = node.iter
            if (isinstance(it.func, ast.Attribute) and it.func.attr == "items"
                    and isinstance(it.func.value, ast.Dict)):
                for v in it.func.value.values:
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        map_ops[v.value] += 1

    # 运行期注册表规模（仅开发期盘点，不触碰编译器）
    from npux.frontend import aten_lowering as al
    reg = getattr(al, "_REGISTRY", {})
    funcs = {id(v): v for v in reg.values()}
    return {
        "file": os.path.relpath(path, ROOT).replace("\\", "/"),
        "registry_entries": len(reg),
        "lowering_functions": len(funcs),
        "literal_emit_sites": dict(sorted(literal_ops.items())),
        "mapped_emit_sites": dict(sorted(map_ops.items())),
        "dynamic_op_name_sites": dynamic_sites,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "z2_op_inventory.json"))
    args = ap.parse_args()

    scan = scan_lowering(os.path.join(ROOT, "npux", "frontend", "aten_lowering.py"))
    cap_path = os.path.join(ROOT, "docs", "x60_target_capability.json")
    x13_path = os.path.join(ROOT, "docs", "x13_op_probe.json")
    cap = json.load(open(cap_path, encoding="utf-8"))
    x13 = json.load(open(x13_path, encoding="utf-8"))

    # X60 68 个 IR 探针（四目标能力表）
    x60_ops = set()
    per_target = {}
    for tname, t in (cap.get("targets") or {}).items():
        sup = set(t.get("supported") or [])
        failed = set(t.get("failed") or []) | set(t.get("failed_ops") or [])
        # failed 字段可能不存在于旧 schema，从 op_set - supported 兜底
        x60_ops |= sup | failed
        per_target[tname] = {
            "supported_count": len(sup),
            "failed": sorted(failed),
        }
    x60_ops |= set(cap.get("op_set") or [])
    for t in (cap.get("targets") or {}).values():
        for row in (t.get("results") or []):
            if isinstance(row, dict) and row.get("op"):
                x60_ops.add(row["op"])

    # X13 真实模型用例：每一行 npu_ir_ops 的 value 是落成的 IR op
    x13_cases: Counter = Counter()
    x13_groups: dict[str, set] = defaultdict(set)
    for row in x13.get("rows") or []:
        group = row.get("group", "?")
        mapping = row.get("npu_ir_ops") or {}
        vals = mapping.values() if isinstance(mapping, dict) else mapping
        for v in vals:
            items = v if isinstance(v, (list, tuple)) else [v]
            for op in items:
                if isinstance(op, str):
                    x13_cases[op] += 1
                    x13_groups[op].add(group)

    from npux.zero_runtime import SUPPORTED_OPS
    supported_now = set(SUPPORTED_OPS)

    all_ops = sorted(set(scan["literal_emit_sites"]) | set(scan["mapped_emit_sites"])
                     | x60_ops | set(x13_cases) | supported_now)
    # 排除显然不是 IR 算子的字符串（例如状态名）
    all_ops = [op for op in all_ops if op and op[0].isupper() and op.replace("_", "").isalnum()]

    ops = {}
    for op in all_ops:
        emit = scan["literal_emit_sites"].get(op, 0) + scan["mapped_emit_sites"].get(op, 0)
        x13_n = x13_cases.get(op, 0)
        groups = sorted(x13_groups.get(op, set()))
        in_x60 = op in x60_ops
        now = op in supported_now
        # 启发式优先级：真实模型用例权重最高，其次 lowering 使用面/分组数
        score = x13_n * 10 + len(groups) * 5 + emit + (10 if in_x60 else 0)
        ops[op] = {
            "category": _category(op),
            "x13_cases": x13_n,
            "x13_groups": groups,
            "emit_sites": emit,
            "in_x60_capability": in_x60,
            "z2_supported_now": now,
            "priority_score": score,
        }

    priority = sorted(
        (op for op in ops if not ops[op]["z2_supported_now"]),
        key=lambda op: (-ops[op]["priority_score"], op),
    )
    by_cat = defaultdict(list)
    for op in sorted(ops, key=lambda o: (-ops[o]["priority_score"], o)):
        by_cat[ops[op]["category"]].append(op)

    doc = {
        "stage": "Z2-0",
        "title": "X 前端 ATen lowering → IR 算子盘点",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sources": {
            "aten_lowering": scan["file"],
            "x60_capability": "docs/x60_target_capability.json",
            "x13_real_model_cases": "docs/x13_op_probe.json",
            "zero_runtime": "npux/zero_runtime.py",
        },
        "aten_registry_entries": scan["registry_entries"],
        "lowering_functions": scan["lowering_functions"],
        "ir_ops_total": len(ops),
        "z2_supported_now": sorted(supported_now),
        "z2_supported_now_count": len(supported_now),
        "x60_probe_ops": len(x60_ops),
        "x60_targets": per_target,
        "categories": {k: v for k, v in sorted(by_cat.items())},
        "category_counts": {k: len(v) for k, v in sorted(by_cat.items())},
        "priority_order": priority,
        "ops": ops,
        "notes": [
            "521 个 ATen lowering 注册键最终收敛到上表的 IR 算子集合；IR 算子不是 521 个内核。",
            "priority_score = x13_cases*10 + x13_groups*5 + emit_sites + (in_x60?10:0)，仅作排序启发式。",
            "z2_supported_now 仅表示当前 npux.zero_runtime 直接接受；部分算子仍需 Z2 批次扩展。",
        ],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, indent=2)
    print(f"inventory -> {args.out}")
    print(f"ATen registry keys: {doc['aten_registry_entries']} -> "
          f"{doc['lowering_functions']} lowering fns -> {doc['ir_ops_total']} IR ops")
    print("categories:", doc["category_counts"])
    print("top 20 pending:", ", ".join(priority[:20]))
    print("supported now:", len(supported_now), sorted(supported_now))


if __name__ == "__main__":
    main()
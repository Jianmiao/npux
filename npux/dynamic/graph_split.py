"""按拓扑序号把一张自研 IR 图切成两段（用于多段/跨设备路由实验与打包）。"""

from __future__ import annotations

from ..ir import Graph, Tensor


def split_graph(graph: Graph, op_index: int, *, name_left: str | None = None,
                name_right: str | None = None) -> tuple[Graph, Graph]:
    """在第 ``op_index`` 个算子前切开图：ops[:k] 为左段，ops[k:] 为右段。

    跨段张量（左段产出、右段消费）成为左段输出和右段输入；两段共享的原始图输入
    各自保留为输入；权重按算子实际引用分配到所在段。返回 ``(left, right)``。
    """
    k = int(op_index)
    n = len(graph.ops)
    if k <= 0 or k >= n:
        raise ValueError(f"op_index 必须在 1..{n - 1} 之间，收到 {op_index}")
    left_ops = list(graph.ops[:k])
    right_ops = list(graph.ops[k:])

    left_produced = {op.outputs[0] for op in left_ops if op.outputs}
    right_needed = {t for op in right_ops for t in op.inputs if t}
    crossing = sorted(t for t in left_produced & right_needed)
    if not crossing:
        raise ValueError(f"在第 {k} 个算子前切开后没有跨段张量，无法分成两段")

    graph_input_names = [t.name for t in graph.inputs]
    left_inputs = []
    for t in graph.inputs:
        if any(t.name in op.inputs for op in left_ops):
            left_inputs.append(t)
    if not left_inputs:
        raise ValueError("左段没有消耗任何图输入（切点太靠前或图输入未被使用）")

    right_inputs = []
    for nm in crossing:
        if nm in graph_input_names:
            continue
        right_inputs.append(Tensor(nm, tuple(graph.shapes.get(nm, ())),
                                   graph.dtypes.get(nm, "float32")))
    for t in graph.inputs:
        if any(t.name in op.inputs for op in right_ops):
            right_inputs.append(t)
    if not right_inputs:
        raise ValueError("右段没有输入（切点太靠后）")

    left_outputs = []
    for nm in crossing:
        left_outputs.append(Tensor(nm, tuple(graph.shapes.get(nm, ())),
                                   graph.dtypes.get(nm, "float32")))

    left_used = {t for op in left_ops for t in op.inputs if t}
    right_used = {t for op in right_ops for t in op.inputs if t}
    left_weights = {w: v for w, v in graph.weights.items() if w in left_used}
    right_weights = {w: v for w, v in graph.weights.items() if w in right_used}

    left = Graph(
        name_left or f"{graph.name}_part0", left_inputs, left_outputs, left_ops,
        left_weights, dict(graph.shapes), dict(graph.dtypes),
    )
    right = Graph(
        name_right or f"{graph.name}_part1", right_inputs, list(graph.outputs), right_ops,
        right_weights, dict(graph.shapes), dict(graph.dtypes),
    )
    return left, right
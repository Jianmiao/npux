"""二元逐元素算子上的单侧 Expand 简化：用 vpux numpy 自动广播替代显式 Expand。

背景
----
前端 lowering 的 ``_broadcast_pair`` 会把形状不同的二元操作数显式 ``Expand`` 到
目标形状。IR/vpux 对「两侧都只有 1 维可广播」的隐式广播确实不可靠（X11 的
``(16,1)-(1,16)`` 把首行复制到所有行），所以不能简单删掉所有 Expand。

但实测 vpux 在以下「一侧已经是完整目标形状、另一侧只沿 size-1 维扩展或为 1D
尾部权重」的形态下，直接 ``auto_broadcast=numpy`` 逐元素运算可以正确编译；而
显式 ``Expand → Mul/Add`` 会被 vpux 融合进 ``UnrollPermuteDMA`` 子输出，在 GQA
2 头、末维 64 等形态下触发：

    UnrollPermuteDMA Pass failed : The size of merged sub output shape [8, 64]
    is not equal to 3

因此只做保守简化：
- 仅处理 ``Mul`` / ``Add`` / ``Sub`` / ``Div``；
- ``other`` 操作数形状必须已经等于 Expand 的目标形状；
- Expand 源形状必须能按 numpy 规则广播到目标（右侧对齐：相等或为 1），且至少
  有一维不同；覆盖 1D 尾部权重 ``(D,) -> (...,D)`` 和同秩
  ``(1,1,S,D) -> (1,2,S,D)``；
- Expand 输出只能被该二元 op 消费，且不能是图输出。
"""

from __future__ import annotations

from dataclasses import replace

from npux.ir import Graph, Op

_BINARY_OPS = frozenset({"Mul", "Add", "Sub", "Div"})


def _broadcasts_to(src: tuple, tgt: tuple) -> bool:
    if len(src) > len(tgt) or src == tgt:
        return False
    pad = len(tgt) - len(src)
    for i, s in enumerate(src):
        d = int(tgt[i + pad])
        s = int(s)
        if s == d:
            continue
        if s != 1:
            return False
    return True


def apply_expand_broadcast_simplify(graph: Graph) -> Graph:
    """把「单侧标准广播」的 Expand 输入替回源张量；无匹配时原样返回。"""
    if not graph.ops:
        return graph
    consumers: dict[str, list[Op]] = {}
    producers: dict[str, Op] = {}
    for op in graph.ops:
        for out in op.outputs:
            producers[out] = op
        for inp in op.inputs:
            consumers.setdefault(inp, []).append(op)
    reserved = {t.name for t in getattr(graph, "outputs", []) or []}

    changed = False
    ops = list(graph.ops)
    for op in list(graph.ops):
        if op.type not in _BINARY_OPS or len(op.inputs) != 2 or len(op.outputs) != 1:
            continue
        new_inputs = list(op.inputs)
        drop_expands: set[str] = set()
        touched = False
        for i, inp in enumerate(op.inputs):
            if inp in reserved:
                continue
            exp_op = producers.get(inp)
            if exp_op is None or exp_op.type != "Expand" or len(exp_op.inputs) != 2:
                continue
            src = exp_op.inputs[0]
            src_shape = tuple(graph.shape_of(src))
            tgt_shape = tuple(graph.shape_of(inp))
            other_shape = tuple(graph.shape_of(op.inputs[1 - i]))
            if other_shape != tgt_shape:
                continue
            if not _broadcasts_to(src_shape, tgt_shape):
                continue
            if [o.name for o in consumers.get(inp, [])] != [op.name]:
                continue
            new_inputs[i] = src
            drop_expands.add(exp_op.name)
            touched = True
        if not touched:
            continue
        new_op = Op(op.type, op.name, new_inputs, list(op.outputs), dict(op.attrs))
        ops = [
            new_op if o is op else o
            for o in ops
            if o.name not in drop_expands
        ]
        changed = True

    if not changed:
        return graph
    return replace(graph, name=f"{graph.name}/expandbc", ops=ops)
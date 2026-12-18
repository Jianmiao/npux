"""注意力精度收口 IR pass：长 key 的 ``MatMul(Softmax(S), V)`` 改成算后除。

NPU f16 通路里，先把概率归一化（softmax）再乘 V，会对每个概率做一次 f16 除法，
4096 token 的长序列误差明显。改写成：

    e   = exp(S - max(S, axis))
    den = sum(e, axis, keepdims=True)
    y   = (e @ V) / den

概率保持在 [0,1] 内只做一次除法（每行一次）。按既有实测：key ≤ 512 用融合
Softmax 更省时且精度足够；key > 512 才拆成算后除。本模块只改图结构，语义等价。
"""

from __future__ import annotations

from ..ir import Graph, Op

DEFAULT_MIN_KEY_LEN = 512


def rewrite_softmax_matmul(
    graph: Graph,
    *,
    min_key_len: int = DEFAULT_MIN_KEY_LEN,
    log=None,
) -> tuple[Graph, dict]:
    """把长 key 的 Softmax→MatMul 替换成 exp/ReduceSum/Div 结构。

    只处理 Softmax 输出全部被 MatMul 以第一输入消费、且 softmax 轴长度
    ``> min_key_len`` 的节点；其余原样保留。返回 (新图, 统计)。
    """
    consumers: dict[str, list[Op]] = {}
    for op in graph.ops:
        for n in op.inputs:
            consumers.setdefault(n, []).append(op)
    out_names = {t.name for t in graph.outputs}
    taken = set(graph.weights) | {t.name for t in graph.inputs} | out_names
    for op in graph.ops:
        for t in op.outputs:
            taken.add(t)

    def uniq(base: str) -> str:
        name = base
        i = 1
        while name in taken:
            name = f"{base}_{i}"
            i += 1
        taken.add(name)
        return name

    stats = {"rewritten": 0, "skipped": 0, "min_key_len": int(min_key_len),
             "details": []}
    replacements: dict[str, tuple[str, str]] = {}  # p -> (exp_out, den_out)
    shapes = dict(graph.shapes)
    dtypes = dict(graph.dtypes)
    new_ops: list[Op] = []

    for op in graph.ops:
        if op.type == "Softmax":
            p = op.outputs[0]
            s = op.inputs[0]
            cons = consumers.get(p) or []
            ok = bool(cons) and p not in out_names and all(
                c.type == "MatMul" and len(c.inputs) >= 2 and c.inputs[0] == p
                for c in cons
            )
            if not ok:
                stats["skipped"] += 1
                new_ops.append(op)
                continue
            s_shape = tuple(graph.shape_of(s))
            if not s_shape:
                stats["skipped"] += 1
                new_ops.append(op)
                continue
            axis = int((op.attrs or {}).get("axis", -1))
            axis = axis % len(s_shape)
            key_len = int(s_shape[axis])
            if key_len <= int(min_key_len):
                stats["skipped"] += 1
                new_ops.append(op)
                continue

            dt = str(graph.dtypes.get(p, graph.dtypes.get(s, "float32")))
            keep_shape = list(s_shape)
            keep_shape[axis] = 1
            keep_shape = tuple(keep_shape)
            mx = uniq(f"{p}__smax")
            df = uniq(f"{p}__sdiff")
            ex = uniq(f"{p}__sexp")
            den = uniq(f"{p}__ssum")
            for n, sh in ((mx, keep_shape), (df, s_shape), (ex, s_shape), (den, keep_shape)):
                shapes[n] = tuple(sh)
                dtypes[n] = dt
            new_ops.extend([
                Op("ReduceMax", f"{op.name}/smax", [s], [mx], {"axes": [axis], "keepdims": 1}),
                Op("Sub", f"{op.name}/ssub", [s, mx], [df], {}),
                Op("Exp", f"{op.name}/sexp", [df], [ex], {}),
                Op("ReduceSum", f"{op.name}/ssum", [ex], [den], {"axes": [axis], "keepdims": 1}),
            ])
            replacements[p] = (ex, den)
            stats["rewritten"] += 1
            stats["details"].append({
                "softmax": op.name, "axis": axis, "key_len": key_len,
                "matmuls": [c.name for c in cons],
            })
            if log:
                log(f"[softmax-div] {op.name}: axis={axis} key_len={key_len} → exp/sum/div")
            continue

        if (op.type == "MatMul" and len(op.inputs) >= 2
                and op.inputs[0] in replacements):
            ex, den = replacements[op.inputs[0]]
            y = op.outputs[0]
            dt = str(graph.dtypes.get(y, graph.dtypes.get(ex, "float32")))
            y_shape = tuple(graph.shape_of(y))
            num = uniq(f"{y}__snum")
            shapes[num] = y_shape
            dtypes[num] = dt
            new_ops.append(Op("MatMul", f"{op.name}/snum",
                              [ex, op.inputs[1]], [num], dict(op.attrs or {})))
            new_ops.append(Op("Div", f"{op.name}/sdiv", [num, den], [y], {}))
            continue

        new_ops.append(op)

    g2 = Graph(
        f"{graph.name}_sdiv" if stats["rewritten"] else graph.name,
        list(graph.inputs), list(graph.outputs), new_ops,
        dict(graph.weights), shapes, dtypes,
    )
    return g2, stats


def apply_softmax_div(graph: Graph, *, min_key_len: int = DEFAULT_MIN_KEY_LEN, log=None):
    """兼容别名，返回与 ``rewrite_softmax_matmul`` 相同的 (新图, 统计)。"""
    return rewrite_softmax_matmul(graph, min_key_len=min_key_len, log=log)
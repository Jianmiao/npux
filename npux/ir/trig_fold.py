"""静态 RoPE cos/sin 表折叠：把三角多项式子图折成 f32 常量权重。

背景
----
vpux 能力表没有 Cos/Sin，X21 用「象限归约 + 偶次多项式」把 sin/cos 展开成
~110 个 f16 算子。但 RoPE 的 ``cos/sin(freqs)`` 在静态 seq 导出时只依赖
常量 inv_freq 与 arange 位置，整条输入链（unsqueeze/expand/reshape/matmul/
transpose/concat）都是静态的。在 f16 通道上现场算多项式会有 ~1e-3 级误差
（GLM4 interleaved RoPE 整网 cos 0.99978 / maxabs 6.2e-3），而且每个位置都
白跑 100+ 个算子。

做法
----
在 lowering 后识别 trig 展开子图（op 名 ``<base>__kp`` 等，最终输出 ``<base>``），
用 numpy 递归求值其输入 x（仅限小常量链：Identity/Mul/Add/Sub/Div/MatMul/
Transpose/Concat/Reshape/Unsqueeze/Squeeze/Expand/Cast/Slice/Gather/Floor/Clip），
成功则把整个子图替换成 ``weights[base] = cos/sin(x)``（f32，f16 档落盘时转 f16）。
任何非静态输入或旁路消费者都会放弃该 base，保留运行时多项式路径。
"""

from __future__ import annotations

import numpy as np

from npux.ir import Graph

# 2M：除 RoPE 表外，FNet 的 2D DFT cos/sin 矩阵（如 seq512×hidden768）也需要静态折叠。
_MAX_STATIC_ELEMS = 1 << 21


class _NotStatic(Exception):
    pass


def _shape_of(graph: Graph, name: str):
    try:
        return tuple(int(v) for v in graph.shape_of(name))
    except Exception:
        return None


def _eval_tensor(graph: Graph, prod: dict, memo: dict, name: str, stack: set):
    if name in memo:
        return memo[name]
    if name in graph.weights:
        arr = np.asarray(graph.weights[name])
        if arr.size > _MAX_STATIC_ELEMS:
            raise _NotStatic(name)
        memo[name] = arr
        return arr
    if name in stack:
        raise _NotStatic("cycle")
    op = prod.get(name)
    if op is None or len(op.outputs) != 1:
        raise _NotStatic(name)
    stack.add(name)
    try:
        vals = [_eval_tensor(graph, prod, memo, i, stack) for i in op.inputs]
    finally:
        stack.discard(name)
    t = op.type
    a = op.attrs or {}
    if t == "Identity":
        out = vals[0]
    elif t == "Reshape":
        if len(vals) >= 2:
            target = [int(x) for x in np.asarray(vals[1]).ravel()]
        else:
            target = [int(x) for x in a.get("shape", [])]
        out = np.reshape(vals[0], target)
    elif t == "Unsqueeze":
        ax = a.get("axes")
        if ax is None:
            if len(vals) < 2:
                raise _NotStatic("unsqueeze axes")
            ax = [int(x) for x in np.asarray(vals[1]).ravel()]
        elif not isinstance(ax, (list, tuple)):
            ax = [int(ax)]
        out = vals[0]
        for i in sorted(int(x) for x in ax):
            out = np.expand_dims(out, i)
    elif t == "Squeeze":
        ax = a.get("axes")
        if ax is None and len(vals) > 1:
            ax = [int(x) for x in np.asarray(vals[1]).ravel()]
        if ax is None:
            out = np.squeeze(vals[0])
        else:
            if not isinstance(ax, (list, tuple)):
                ax = [int(ax)]
            out = np.squeeze(vals[0], axis=tuple(int(x) for x in ax))
    elif t == "Cast":
        to = int(a.get("to", 1))
        m = {1: np.float32, 6: np.int32, 7: np.int64, 9: np.bool_, 10: np.float16, 11: np.float64}
        out = vals[0].astype(m.get(to, np.float32))
    elif t in ("Mul", "Add", "Sub", "Div"):
        fn = {"Mul": np.multiply, "Add": np.add, "Sub": np.subtract, "Div": np.divide}[t]
        out = fn(vals[0], vals[1])
    elif t == "Pow":
        out = np.power(vals[0], vals[1])
    elif t == "Floor":
        out = np.floor(vals[0])
    elif t == "Clip":
        out = np.clip(vals[0], a.get("min"), a.get("max"))
    elif t == "Concat":
        out = np.concatenate(vals, axis=int(a.get("axis", 0)))
    elif t == "Transpose":
        perm = a.get("perm")
        if perm is None and len(vals) > 1:
            perm = [int(x) for x in np.asarray(vals[1]).ravel()]
        out = np.transpose(vals[0], perm) if perm is not None else np.transpose(vals[0])
    elif t == "Slice":
        starts = [int(x) for x in np.asarray(vals[1]).ravel()]
        ends = [int(x) for x in np.asarray(vals[2]).ravel()]
        axes = [int(x) for x in np.asarray(vals[3]).ravel()] if len(vals) > 3 else list(range(len(starts)))
        steps = [int(x) for x in np.asarray(vals[4]).ravel()] if len(vals) > 4 else [1] * len(starts)
        sl = [slice(None)] * vals[0].ndim
        for st, en, ax, sp in zip(starts, ends, axes, steps):
            sl[ax] = slice(st, en, sp)
        out = vals[0][tuple(sl)]
    elif t == "Gather":
        out = np.take(vals[0], np.asarray(vals[1]).astype(np.int64), axis=int(a.get("axis", 0)))
    elif t == "MatMul":
        out = np.matmul(vals[0], vals[1])
    elif t == "Expand":
        target = [int(x) for x in np.asarray(vals[1]).ravel()]
        src = vals[0]
        rank = max(src.ndim, len(target))
        sshape = [1] * (rank - src.ndim) + list(src.shape)
        tshape = [1] * (rank - len(target)) + target
        out_shape = [max(x, y) for x, y in zip(sshape, tshape)]
        out = np.broadcast_to(src.reshape(sshape), out_shape)
    else:
        raise _NotStatic(t)
    out = np.ascontiguousarray(out)
    if out.size > _MAX_STATIC_ELEMS:
        raise _NotStatic("too large")
    memo[name] = out
    return out


def apply_trig_table_folding(graph: Graph) -> Graph:
    """把静态 cos/sin 多项式子图折成常量表；无匹配时原样返回。"""
    if not graph.ops:
        return graph
    prod = {}
    consumers: dict[str, list] = {}
    for op in graph.ops:
        for o in op.outputs:
            prod[o] = op
        for i in op.inputs:
            consumers.setdefault(i, []).append(op.name)
    reserved = {t.name for t in getattr(graph, "outputs", []) or []}

    bases = []
    for op in graph.ops:
        if op.name.endswith("__kp") and op.type == "Mul" and len(op.inputs) == 2:
            bases.append(op.name[:-4])

    weights = dict(graph.weights)
    shapes = dict(graph.shapes)
    dtypes = dict(graph.dtypes)
    drop_names: set[str] = set()
    for base in bases:
        group = [o for o in graph.ops
                 if o.name.startswith(base + "__")
                 or (len(o.outputs) == 1 and o.outputs[0] == base)]
        if not group:
            continue
        group_names = {o.name for o in group}
        # 中间输出不得有组外消费者，也不能是图输出
        ok = True
        for o in group:
            for out in o.outputs:
                if out == base:
                    continue
                if out in reserved:
                    ok = False
                    break
                if any(u not in group_names for u in consumers.get(out, [])):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        kp = next((o for o in group if o.name == base + "__kp"), None)
        if kp is None:
            continue
        x_name = kp.inputs[0]
        try:
            x = _eval_tensor(graph, prod, {}, x_name, set())
        except Exception:
            continue
        if x.size == 0 or x.size > _MAX_STATIC_ELEMS:
            continue
        xf = x.astype(np.float32, copy=False)
        val = (np.sin(xf.astype(np.float64)) if base.startswith("sin")
               else np.cos(xf.astype(np.float64))).astype(np.float32)
        weights[base] = np.ascontiguousarray(val)
        shapes[base] = tuple(val.shape)
        dtypes[base] = "float32"
        drop_names.update(group_names)

    if not drop_names:
        return graph
    ops = [o for o in graph.ops if o.name not in drop_names]
    from dataclasses import replace

    return replace(graph, name=f"{graph.name}/trigfold", ops=ops,
                   weights=weights, shapes=shapes, dtypes=dtypes)
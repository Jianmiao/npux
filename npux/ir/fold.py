"""S7-17：静态折叠。

bert/whisper/qwen 三个模型各有 ~200 个节点是「位置编码的常量算术」：
`Shape → Gather/Slice → Concat → Unsqueeze → Cast → Mod ...`，输入全是
initializer 或由静态 shape 推出的常量。这些不该出现在执行图里。

规则：算子属于可折叠集合、且所有输入都已静态（在 weights 里）时，用 numpy 直接
算出结果写回 weights，并把这个算子从图里摘掉；下游按名字取到的是 weights 条目。
`Shape` 特殊：它的值来自 `graph.shape_of()` 而不是数据。
"""
import numpy as np

# 只有单输出、纯函数、且我们能用 numpy 精确复现的算子
_FOLDABLE = {
    # Identity 不折叠：它常挂在权重端口上，折掉会在 IR 里复制一份常量权重，
    # 让 NPU blob 膨胀；导出器会把 Identity 直接别名到源张量。
    "Shape", "Mod", "Div", "Mul", "Add", "Sub", "Pow", "Neg",
    "Sqrt", "Erf", "Cast", "Concat", "Unsqueeze", "Squeeze", "Reshape",
    "Slice", "Gather", "Transpose", "Abs", "Exp", "Cos", "Sin", "Where",
    "Equal", "Greater", "Less", "Not", "ConstantOfShape", "Expand",
    "Range", "ScatterND",
}


def _record_const(graph, name, val):
    """折出来的常量写回 weights，同时把 shape/dtype 记进图表。

    否则下游 Shape/Reshape 再引用这个常量时，shape_of 查不到、dtypes 退化，
    Swin 的窗口形状链（Shape→Gather→Concat→Reshape）就会断在这里。
    """
    val = np.ascontiguousarray(val)
    graph.weights[name] = val
    if getattr(graph, "shapes", None) is not None:
        graph.shapes[name] = tuple(val.shape)
    if getattr(graph, "dtypes", None) is not None:
        graph.dtypes[name] = val.dtype.name


def _axes(op, idx, w):
    """Squeeze/Unsqueeze 的 axes：opset13 走输入，老版本走 attr。"""
    if "axes" in op.attrs:
        v = op.attrs["axes"]
        return [int(x) for x in v] if isinstance(v, (list, tuple)) else [int(v)]
    if len(op.inputs) > idx and op.inputs[idx] in w:
        v = np.asarray(w[op.inputs[idx]]).ravel()
        return [int(x) for x in v]
    return None


def _eval(op, ins, w, graph):
    t = op.type
    a = op.attrs
    v = [w[i] for i in ins]

    if t == "Identity":
        return v[0]
    if t == "Shape":
        return np.asarray(graph.shape_of(ins[0]), np.int64)
    if t == "Mod":
        return np.mod(v[0], v[1])
    if t == "Div":
        return np.divide(v[0], v[1])
    if t == "Mul":
        return np.multiply(v[0], v[1])
    if t == "Add":
        return np.add(v[0], v[1])
    if t == "Sub":
        return np.subtract(v[0], v[1])
    if t == "Pow":
        return np.power(v[0], v[1])
    if t == "Neg":
        return np.negative(v[0])
    if t == "Sqrt":
        return np.sqrt(v[0])
    if t == "Cos":
        return np.cos(v[0]).astype(v[0].dtype)
    if t == "Sin":
        return np.sin(v[0]).astype(v[0].dtype)
    if t == "Erf":
        from math import erf, sqrt
        return np.vectorize(erf)(v[0].astype(np.float64)).astype(v[0].dtype) if v[0].size < 64 \
            else np.array([erf(x) for x in v[0].ravel()], v[0].dtype).reshape(v[0].shape)
    if t == "Abs":
        return np.abs(v[0])
    if t == "Exp":
        return np.exp(v[0])
    if t == "Cast":
        to = int(a.get("to", 1))
        m = {1: np.float32, 6: np.int32, 7: np.int64, 9: np.bool_, 10: np.float16, 11: np.float64}
        return v[0].astype(m.get(to, np.float32))
    if t == "Concat":
        try:
            return np.concatenate(v, axis=int(a.get("axis", 0)))
        except ValueError:
            # torch 的 legacy ONNX 导出偶尔把 1D/2D shape 向量混着喂给 Concat
            # （Swin 的窗口 pad 链就是这样，ONNX checker 也放过）。这些只是
            # 几个整数的形状向量，按元素摊平后沿 0 轴拼即可。
            axis = int(a.get("axis", 0))
            if axis == 0 and all(np.asarray(x).size <= 64 and np.issubdtype(np.asarray(x).dtype, np.integer) for x in v):
                return np.concatenate([np.asarray(x).reshape(-1) for x in v], axis=0)
            raise
    if t == "Unsqueeze":
        ax = _axes(op, 1, w)
        if ax is None:
            raise ValueError("Unsqueeze 没有 axes")
        out = v[0]
        for x in sorted(ax):
            out = np.expand_dims(out, int(x))
        return out
    if t == "Squeeze":
        ax = _axes(op, 1, w)
        return np.squeeze(v[0]) if ax is None else np.squeeze(v[0], axis=tuple(int(x) for x in ax))
    if t == "Reshape":
        shp = [int(x) for x in np.asarray(v[1]).ravel()]
        return np.reshape(v[0], shp)
    if t == "Slice":
        starts = [int(x) for x in np.asarray(v[1]).ravel()]
        ends = [int(x) for x in np.asarray(v[2]).ravel()]
        axes = [int(x) for x in np.asarray(v[3]).ravel()] if len(v) > 3 else list(range(len(starts)))
        steps = [int(x) for x in np.asarray(v[4]).ravel()] if len(v) > 4 else [1] * len(starts)
        sl = [slice(None)] * v[0].ndim
        for st, en, ax, sp in zip(starts, ends, axes, steps):
            sl[ax] = slice(st, en, sp)
        return v[0][tuple(sl)]
    if t == "Gather":
        return np.take(v[0], np.asarray(v[1]).astype(np.int64), axis=int(a.get("axis", 0)))
    if t == "Transpose":
        perm = a.get("perm")
        return np.transpose(v[0], perm) if perm else np.transpose(v[0])
    if t == "Where":
        return np.where(v[0], v[1], v[2])
    if t == "Equal":
        return np.equal(v[0], v[1])
    if t == "Greater":
        return np.greater(v[0], v[1])
    if t == "Less":
        return np.less(v[0], v[1])
    if t == "Not":
        return np.logical_not(v[0])
    if t == "ConstantOfShape":
        shape = tuple(int(x) for x in np.asarray(v[0]).ravel())
        val = a.get("value")
        if val is None:
            return np.zeros(shape, np.float32)
        arr = np.asarray(val).ravel()
        return np.full(shape, arr[0], dtype=arr.dtype)
    if t == "Range":
        start = np.asarray(v[0]).item()
        limit = np.asarray(v[1]).item()
        delta = np.asarray(v[2]).item()
        dt = np.asarray(v[0]).dtype
        return np.arange(start, limit, delta, dtype=dt)
    if t == "ScatterND":
        out = np.array(v[0], copy=True)
        idx = np.asarray(v[1], dtype=np.int64)
        upd = np.asarray(v[2])
        reduction = a.get("reduction", b"none")
        if isinstance(reduction, bytes):
            reduction = reduction.decode()
        k = idx.shape[-1] if idx.ndim else 0
        if idx.size:
            flat_idx = idx.reshape(-1, k)
            flat_upd = upd.reshape(-1, *out.shape[k:])
            for n, row in enumerate(flat_idx):
                pos = tuple(int(x) % out.shape[j] for j, x in enumerate(row))
                if reduction == "add":
                    out[pos] = out[pos] + flat_upd[n]
                elif reduction == "mul":
                    out[pos] = out[pos] * flat_upd[n]
                elif reduction == "max":
                    out[pos] = np.maximum(out[pos], flat_upd[n])
                elif reduction == "min":
                    out[pos] = np.minimum(out[pos], flat_upd[n])
                else:
                    out[pos] = flat_upd[n]
        return out
    if t == "Expand":
        # ONNX Expand 的 target shape 允许用 1 表示「保留输入维度」，输出维度取
        # max(input_dim, target_dim)；直接 np.broadcast_to(target) 会把 ViT 的
        # class_token[1,1,768] 缩成 [1,1,1]（target 里的 -1 被导出成 1）。
        target = [int(x) for x in np.asarray(v[1]).ravel()]
        src = v[0]
        rank = max(src.ndim, len(target))
        sshape = [1] * (rank - src.ndim) + list(src.shape)
        tshape = [1] * (rank - len(target)) + target
        out_shape = [max(a, b) for a, b in zip(sshape, tshape)]
        return np.broadcast_to(src.reshape(sshape), out_shape)
    raise ValueError(t)


# 位置编码/形状算术常量都很小；带大权重张量的 Gather/Transpose/MatMul 等
# 是模型的数据通路，不能折叠成新的常量副本（否则会把权重复制多份并撑爆 IR）。
_MAX_FOLD_ELEMS = 65536


def _fold_too_large(op, w):
    """判断这次折叠是否会把大权重复制/展开成新的常量副本。"""
    for i in op.inputs:
        try:
            if np.asarray(w[i]).size > _MAX_FOLD_ELEMS:
                return True
        except Exception:
            return True
    # Expand/ConstantOfShape 的输出尺寸来自常量 shape 输入，先查一下避免白算大数组。
    if op.type == "Expand" and len(op.inputs) >= 2:
        try:
            target = [int(x) for x in np.asarray(w[op.inputs[1]]).ravel()]
            src = np.asarray(w[op.inputs[0]])
            if int(np.prod(target)) > _MAX_FOLD_ELEMS and src.size > 1:
                return True
        except Exception:
            pass
    return False


def fold_static(graph, max_rounds=32, verbose=False):
    """就地折叠，返回 (折叠掉的算子数, 剩余算子数)。"""
    folded = 0
    for _ in range(max_rounds):
        w = graph.weights
        drop = []
        for op in graph.ops:
            if op.type not in _FOLDABLE or len(op.outputs) != 1:
                continue
            if op.outputs[0] in getattr(graph, "outputs", ()):
                continue
            # Shape 不需要输入是常量，只要 shape 表里有它——形状本来就是静态的。
            # 这一条是整条位置编码链的入口：Shape 折掉之后，下游的 Cast/Sqrt/Div/
            # Slice/Gather/Concat/Reshape 全部跟着变成常量。
            if op.type == "Shape":
                try:
                    src = op.inputs[0]
                    if src in w:
                        dims = tuple(int(d) for d in np.asarray(w[src]).shape)
                    else:
                        dims = tuple(int(d) for d in graph.shape_of(src))
                    if not dims or any(d <= 0 for d in dims):
                        # 有未知维（0）时折出来的 shape 是错的，Swin 的
                        # Pad→Shape→Div→Reshape 会因此变成非法 0 维，宁可留着。
                        continue
                    val = np.asarray(dims, np.int64)
                except Exception:
                    continue
                _record_const(graph, op.outputs[0], val)
                drop.append(id(op))
                continue
            if not all(i in w for i in op.inputs):
                continue
            if _fold_too_large(op, w):
                continue
            try:
                val = _eval(op, op.inputs, w, graph)
            except Exception:
                continue
            # 形状算术里出现 0 除/NaN 时不要折：Swin 的窗口索引链里有 0 除，
            # 折成 inf 再 Cast 会把下游常量弄坏。留给运行时算子处理。
            if np.issubdtype(np.asarray(val).dtype, np.floating) and not np.all(np.isfinite(val)):
                continue
            val = np.ascontiguousarray(val)
            if np.asarray(val).size > _MAX_FOLD_ELEMS:
                continue
            _record_const(graph, op.outputs[0], val)
            drop.append(id(op))
        if not drop:
            break
        graph.ops = [op for op in graph.ops if id(op) not in drop]
        folded += len(drop)
        if verbose:
            print(f"  fold round: -{len(drop)}")
    return folded, len(graph.ops)

"""导出图中 ``torch.vmap`` 批次维原语（``_add_batch_dim`` / ``_remove_batch_dim``）的显式化标注。

``torch.export`` 会把 ``torch.vmap`` 内部计算保留成 functorch 原语：

* ``_add_batch_dim(x, batch_dim, level)``：把 ``x`` 的第 ``batch_dim`` 维当作
  vmap 隐藏批次维剥掉，返回逻辑形状（meta ``val`` 不含批次维）；
* ``_remove_batch_dim(x, level, batch_size, out_dim)``：把隐藏批次维以
  ``batch_size`` 大小插回输出第 ``out_dim`` 维。

NPU IR 没有隐式批次包装。本模块在 lowering 前按数据流把每个 vmap 区域标注为
**显式前导批次维**：区域内所有节点的有效形状变成 ``(B,) + 逻辑形状``，由
``aten_lowering`` 的 ``_add_batch_dim`` / ``_remove_batch_dim`` 负责转成
Identity / Transpose，中间逐元素算子直接按显式批次维广播执行。标注只写入
``node.meta["npux_vmap_shape"]``，不改写原始 FX 图；若区域里出现无法安全推导的
节点形态，则整体撤销标注，让这些节点保持显式回退，避免半改写造成形状错配。
"""

from __future__ import annotations


def _vmap_kind(node) -> str | None:
    tgt = getattr(node, "target", None)
    name = getattr(tgt, "__name__", None)
    if name in ("_add_batch_dim", "_remove_batch_dim"):
        return name
    text = str(tgt)
    if "_add_batch_dim" in text:
        return "_add_batch_dim"
    if "_remove_batch_dim" in text:
        return "_remove_batch_dim"
    return None


def _shape_of(node, *, override: bool = True) -> tuple | None:
    meta = getattr(node, "meta", None) or {}
    if override and meta.get("npux_vmap_shape") is not None:
        return tuple(int(v) for v in meta["npux_vmap_shape"])
    val = meta.get("val")
    if val is None or not hasattr(val, "shape"):
        return None
    out = []
    for d in val.shape:
        if type(d) is not int:
            return None
        out.append(int(d))
    return tuple(out)


def _tensor_refs(obj, out: list):
    if getattr(obj, "op", None) is not None and getattr(obj, "name", None) is not None:
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _tensor_refs(v, out)
    elif isinstance(obj, dict):
        for v in obj.values():
            _tensor_refs(v, out)


def apply_vmap_batch_rewrite(ep) -> int:
    """给导出图的 vmap 区域写入显式批次维形状标注；返回标注节点数。"""
    try:
        graph = ep.graph
    except Exception:
        return 0
    if graph is None:
        return 0
    nodes = list(graph.nodes)
    if any((n.meta or {}).get("npux_vmap_shape") is not None for n in nodes):
        return 0  # 已标注，幂等返回

    touched: list = []
    active: dict[str, tuple[int, int]] = {}
    try:
        for node in nodes:
            if node.op != "call_function":
                continue
            kind = _vmap_kind(node)
            if kind == "_add_batch_dim":
                args = node.args
                if len(args) < 3:
                    raise ValueError("_add_batch_dim 参数不足")
                x = args[0]
                if getattr(x, "name", None) in active:
                    raise ValueError("不支持嵌套 vmap 批次维")
                xs = _shape_of(x)
                if xs is None or len(xs) == 0:
                    raise ValueError("_add_batch_dim 输入没有静态形状")
                bdim = int(args[1])
                if bdim < 0:
                    bdim += len(xs)
                if not (0 <= bdim < len(xs)):
                    raise ValueError("_add_batch_dim batch_dim 越界")
                level = int(args[2])
                batch = int(xs[bdim])
                logical = tuple(xs[:bdim] + xs[bdim + 1:])
                out_meta = _shape_of(node, override=False)
                if out_meta is None or out_meta != logical:
                    raise ValueError("_add_batch_dim 输出 meta 形状与批维剥离不一致")
                explicit = (batch,) + logical
                node.meta["npux_vmap_shape"] = explicit
                node.meta["npux_vmap_batch"] = batch
                node.meta["npux_vmap_level"] = level
                node.meta["npux_vmap_kind"] = "add"
                active[node.name] = (batch, level)
                touched.append(node)
                continue

            if kind == "_remove_batch_dim":
                args = node.args
                if len(args) < 4:
                    raise ValueError("_remove_batch_dim 参数不足")
                x = args[0]
                info = active.get(getattr(x, "name", None))
                if info is None:
                    raise ValueError("_remove_batch_dim 输入不在 vmap 标注区域内")
                level = int(args[1])
                batch_args = int(args[2])
                out_dim = int(args[3])
                batch, lvl = info
                if lvl != level or batch != batch_args:
                    raise ValueError("_remove_batch_dim level/batch_size 与区域不一致")
                xs = _shape_of(x)
                if xs is None or len(xs) == 0 or xs[0] != batch:
                    raise ValueError("_remove_batch_dim 输入显式批次形状不一致")
                logical = xs[1:]
                nd = len(xs)
                if out_dim < 0:
                    out_dim += nd
                if not (0 <= out_dim < nd):
                    raise ValueError("_remove_batch_dim out_dim 越界")
                expected = logical[:out_dim] + (batch,) + logical[out_dim:]
                meta_shape = _shape_of(node, override=False)
                if meta_shape is None or meta_shape != expected:
                    raise ValueError("_remove_batch_dim 输出 meta 形状与插回批次维不一致")
                node.meta["npux_vmap_shape"] = expected
                node.meta["npux_vmap_batch"] = batch
                node.meta["npux_vmap_level"] = level
                node.meta["npux_vmap_kind"] = "remove"
                touched.append(node)
                continue

            refs: list = []
            _tensor_refs(node.args, refs)
            _tensor_refs(node.kwargs, refs)
            act = [active[r.name] for r in refs if r.name in active]
            if not act:
                continue
            if len(set(act)) != 1:
                raise ValueError("同一节点混入不同 vmap 批次域")
            batch, level = act[0]
            logical_out = _shape_of(node, override=False)
            if logical_out is None:
                raise ValueError("vmap 区域内节点没有静态张量输出")
            node.meta["npux_vmap_shape"] = (batch,) + logical_out
            node.meta["npux_vmap_batch"] = batch
            node.meta["npux_vmap_level"] = level
            node.meta["npux_vmap_kind"] = "body"
            active[node.name] = (batch, level)
            touched.append(node)

        # 隐藏批次维不能在区域内部直接逃逸成图输出或悬空未消费。
        for node in nodes:
            if node.name not in active:
                continue
            for user in getattr(node, "users", ()):
                if getattr(user, "op", None) == "output":
                    raise ValueError("vmap 隐藏批次维直接逃逸为图输出")
    except Exception:
        for node in touched:
            for key in ("npux_vmap_shape", "npux_vmap_batch",
                        "npux_vmap_level", "npux_vmap_kind"):
                node.meta.pop(key, None)
        return 0

    return len(touched)
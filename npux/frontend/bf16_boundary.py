"""Z29：直接 bfloat16 输入 / 权重边界的导出期提升。

静态 IR 只承载 f16/f32 等 numpy 可直接表示的 dtype，没有 bf16 存储类型。
遇到用户把模型/输入直接以 ``torch.bfloat16`` 导出的情况，在导出图改写阶段
把所有 bf16 tensor 元数据、dtype 字面量、state_dict 权重与常量统一提升为
float32；输入边界按数值转成 f32，最终输出再按原始 bf16 dtype 还原。

这样复用既有的 f32 算术路径（数学上等价于“bf16 存值、f32 累加”），
不需要在零编译运行时里增加一套 bf16 软件模拟，也不改变 f16 存储 + bf16
舍入模拟的既有路径。
"""

from __future__ import annotations

import torch


def _is_bf16_tensor(x) -> bool:
    return isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16


def _replace_bf16_dtype(obj):
    if isinstance(obj, torch.dtype):
        return torch.float32 if obj == torch.bfloat16 else obj
    if isinstance(obj, list):
        return [_replace_bf16_dtype(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_replace_bf16_dtype(v) for v in obj)
    if isinstance(obj, dict):
        return {k: _replace_bf16_dtype(v) for k, v in obj.items()}
    return obj


def _collect_output_leaves(value, out: list) -> None:
    if hasattr(value, "op") and hasattr(value, "name"):
        out.append(value)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _collect_output_leaves(v, out)
    elif isinstance(value, dict):
        for v in value.values():
            _collect_output_leaves(v, out)


def apply_bf16_boundary_promotion(ep) -> int:
    """把导出图中的 bf16 边界提升为 f32；返回处理的张量节点数。"""
    graph = ep.graph
    count = 0
    out_refs: list = []

    for node in graph.nodes:
        val = node.meta.get("val")
        if _is_bf16_tensor(val):
            node.meta["val"] = val.to(torch.float32)
            node.meta["npux_orig_dtype"] = "bfloat16"
            count += 1
        # 节点参数/关键字里可能带 dtype 字面量（to_copy、full、zeros 等）
        try:
            node.args = _replace_bf16_dtype(node.args)
            node.kwargs = _replace_bf16_dtype(node.kwargs)
        except Exception:
            pass
        if node.op == "output":
            try:
                _collect_output_leaves(node.args[0], out_refs)
            except Exception:
                out_refs = []

    # 权重 / buffer / 常量也可能是 bf16
    try:
        sd = ep.state_dict
        for k in list(sd.keys()):
            v = sd[k]
            if isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16:
                f = v.float()
                if isinstance(v, torch.nn.Parameter):
                    f = torch.nn.Parameter(f, requires_grad=v.requires_grad)
                sd[k] = f
                count += 1
    except Exception:
        pass

    for attr in ("constants", "tensor_constants", "_constants"):
        try:
            consts = getattr(ep, attr, None)
            if isinstance(consts, dict):
                for k in list(consts.keys()):
                    v = consts[k]
                    if isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16:
                        consts[k] = v.float()
                        count += 1
        except Exception:
            pass

    if count:
        ep._npux_bf16_promoted = True
        try:
            indices = [
                i for i, n in enumerate(out_refs)
                if n.meta.get("npux_orig_dtype") == "bfloat16"
            ]
            ep._npux_bf16_out_indices = indices
        except Exception:
            pass
    return count
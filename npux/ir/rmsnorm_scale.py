"""RMSNorm 幂次缩放重写：给 f16 通道上的 RMSNorm 补回精度。

背景
----
Meteor Lake NPU 的浮点通道实际按 f16 执行（即使 IR 声明 f32，输出也落在 f16 网格上）。
RMSNorm 的方差是 ``mean(x^2)``：当 ``x`` 幅度较小（例如 0.001~0.01）时，
``x^2`` 落进 f16 subnormal 区，只有寥寥几档有效位；再经过 ``+ eps`` / ``rsqrt``，
归一化结果会出现 5%~10% 的偏差（OLMo2 的 post-norm 层在 0.05 初始化下即复现：
cos 0.9689、maxabs 9.08e-2，而 0.2 初始化下 cos 0.9999994）。

做法
----
识别常见的 RMSNorm 子图：

    y  = Mul(x, Div(1, Sqrt(Add(ReduceMean(Pow(x, 2), axes=[-1], keepdims=1), eps))))

（``Div`` 的输出可经一层 ``Expand`` 广播到 ``x`` 的形状；Mul 两侧顺序不限。）
把它改写成数学上完全恒等、但平方项被抬进 f16 正常区间的形式：

    xs = Mul(x, k)                       # k = 8（2^3，f16 精确）
    t  = ReduceMean(Pow(xs, 2)) + eps*k^2
    y  = Mul(xs, Div(1, Sqrt(t)))

因为 ``xs / sqrt(mean(xs^2) + k^2*eps) == x / sqrt(mean(x^2) + eps)``。
``eps`` 也同步乘 k^2（1e-5 → 6.4e-4），保持与原式相同的相对权重。

k 的取值要在「小值精度」和「大值防溢出」之间折中：``xs^2`` 在 f16 下
上限为 65504，因此要求 ``|x| < 256/k``。k=64 时阈值只有 4，Gemma2
（embedding 乘 sqrt(hidden) 后激活可达 5.4）会平方溢出成 inf，整行输出归零；
k=8 把阈值抬到 32，同时 OLMo2 小激活（0.05 初始化）的精度仍能到
cos 0.9999966 / maxabs 9.9e-4，Gemma2 为 cos 0.9999988 / maxabs 5.1e-3。

只做单消费者链匹配：任何中间张量若还有别的消费者就放弃改写，避免改变旁路语义。
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from npux.ir import Graph, Op

DEFAULT_SCALE = 8.0


def _scalar_const(graph: Graph, name: str):
    if name not in graph.weights:
        return None
    arr = np.asarray(graph.weights[name])
    if arr.size != 1:
        return None
    try:
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
            return None
        return float(arr.reshape(-1)[0])
    except Exception:
        return None


def _single_consumer(graph: Graph, tensor_name: str, op_by_name: dict):
    users = [op_by_name[o.name] for o in graph.ops if tensor_name in o.inputs]
    if len(users) != 1:
        return None
    return users[0]


def apply_rmsnorm_scaling(graph: Graph, scale: float = DEFAULT_SCALE) -> Graph:
    """把图里的 RMSNorm 子图改写成带幂次缩放的等价形式。无匹配时原样返回。"""
    if not graph.ops or scale <= 1.0:
        return graph
    op_by_name = {op.name: op for op in graph.ops}
    prod = {}
    for op in graph.ops:
        for out in op.outputs:
            prod[out] = op

    ops = list(graph.ops)
    weights = dict(graph.weights)
    shapes = dict(graph.shapes)
    dtypes = dict(graph.dtypes)
    changed = False

    # 找候选 Div(one, Sqrt(...))，再向上/向下套完整 pattern
    for div_op in list(graph.ops):
        if div_op.type != "Div" or len(div_op.inputs) != 2 or len(div_op.outputs) != 1:
            continue
        one_name, sqrt_name = div_op.inputs
        one = _scalar_const(graph, one_name)
        if one is None or abs(one - 1.0) > 1e-3:
            continue
        sqrt_op = prod.get(sqrt_name)
        if sqrt_op is None or sqrt_op.type != "Sqrt" or len(sqrt_op.inputs) != 1:
            continue
        add_name = sqrt_op.inputs[0]
        add_op = prod.get(add_name)
        if add_op is None or add_op.type != "Add" or len(add_op.inputs) != 2:
            continue
        if len(add_op.outputs) != 1:
            continue
        # Add(mean, eps) 或 Add(eps, mean)
        eps_idx = None
        mean_name = None
        eps_val = None
        for i, inp in enumerate(add_op.inputs):
            v = _scalar_const(graph, inp)
            if v is not None and v >= 0.0:
                other = add_op.inputs[1 - i]
                other_op = prod.get(other)
                if other_op is not None and other_op.type == "ReduceMean":
                    eps_idx = i
                    mean_name = other
                    eps_val = v
                    break
        if eps_idx is None or mean_name is None:
            continue
        mean_op = prod[mean_name]
        if len(mean_op.outputs) != 1:
            continue
        axes = mean_op.attrs.get("axes")
        if axes is None:
            continue
        axes_list = list(axes) if isinstance(axes, (list, tuple)) else [axes]
        if axes_list not in ([-1], [len(graph.shape_of(mean_op.inputs[0])) - 1]):
            continue
        if not int(mean_op.attrs.get("keepdims", 0)):
            continue
        pow_name = mean_op.inputs[0]
        pow_op = prod.get(pow_name)
        if pow_op is None or pow_op.type != "Pow" or len(pow_op.inputs) != 2:
            continue
        if len(pow_op.outputs) != 1:
            continue
        x_name, exp_name = pow_op.inputs
        exp_val = _scalar_const(graph, exp_name)
        if exp_val is None or abs(exp_val - 2.0) > 1e-3:
            continue

        # 链上每个中间张量必须只有唯一消费者，改写才不改变旁路语义
        div_out = div_op.outputs[0]
        div_user = _single_consumer(graph, div_out, op_by_name)
        inv_tensor = None
        expand_op = None
        if div_user is not None and div_user.type == "Expand" and div_user.inputs and div_user.inputs[0] == div_out:
            expand_op = div_user
            if len(expand_op.outputs) != 1:
                continue
            inv_tensor = expand_op.outputs[0]
            inv_user = _single_consumer(graph, inv_tensor, op_by_name)
        elif div_user is not None and div_user.type == "Mul":
            inv_tensor = div_out
            inv_user = div_user
        else:
            continue
        if inv_user is None or inv_user.type != "Mul" or len(inv_user.inputs) != 2:
            continue
        # inv_user 必须是 x * inv
        if inv_user.inputs[0] == inv_tensor:
            other = inv_user.inputs[1]
        elif inv_user.inputs[1] == inv_tensor:
            other = inv_user.inputs[0]
        else:
            continue
        if other != x_name:
            continue
        # 中间链的每个输出只能被下一环消费
        if _single_consumer(graph, pow_name, op_by_name) is not mean_op:
            continue
        if _single_consumer(graph, mean_name, op_by_name) is not add_op:
            continue
        if _single_consumer(graph, add_name, op_by_name) is not sqrt_op:
            continue
        if _single_consumer(graph, sqrt_name, op_by_name) is not div_op:
            continue
        # eps weight 必须是常量（上面已保证）；one 常量也必须是权重
        if exp_name not in weights or one_name not in weights:
            continue

        # 构造改写：插入 xs = Mul(x, k)，Pow 吃 xs，Add 的 eps 换成 eps*k^2，
        # 最终 Mul 的 x 侧换成 xs。张量名加唯一后缀避免与已有节点撞名。
        suffix = f"__rms{len([o for o in ops if o.name.startswith('rms_scale_')])}"
        scaled_name = f"{x_name}{suffix}_k"
        w_name = f"{scaled_name}_w"
        weights[w_name] = np.array([scale], dtype=np.float32)
        shapes[w_name] = (1,)
        dtypes[w_name] = "float32"
        shapes[scaled_name] = tuple(graph.shape_of(x_name))
        dtypes[scaled_name] = graph.dtype_of(x_name) if x_name in graph.dtypes else "float32"

        scale_op = Op("Mul", f"rms_scale{suffix}", [x_name, w_name], [scaled_name], {})
        new_ops = []
        for op in ops:
            if op is pow_op:
                new_ops.append(scale_op)
                pow_new = Op("Pow", pow_op.name, [scaled_name, exp_name], list(pow_op.outputs), dict(pow_op.attrs))
                new_ops.append(pow_new)
            elif op is add_op:
                # 复制一份 eps 并乘 scale^2，换掉常量输入
                eps_name = add_op.inputs[eps_idx]
                eps_arr = np.asarray(weights[eps_name], dtype=np.float32)
                eps_scaled_name = f"{eps_name}{suffix}"
                weights[eps_scaled_name] = (eps_arr * np.float32(scale * scale)).astype(np.float32)
                shapes[eps_scaled_name] = tuple(eps_arr.shape)
                dtypes[eps_scaled_name] = "float32"
                ins = list(add_op.inputs)
                ins[eps_idx] = eps_scaled_name
                new_ops.append(Op("Add", add_op.name, ins, list(add_op.outputs), dict(add_op.attrs)))
            elif op is inv_user:
                ins = list(inv_user.inputs)
                ins = [scaled_name if i == x_name else i for i in ins]
                new_ops.append(Op("Mul", inv_user.name, ins, list(inv_user.outputs), dict(inv_user.attrs)))
            else:
                new_ops.append(op)
        ops = new_ops
        changed = True

    if not changed:
        return graph
    return replace(
        graph,
        name=f"{graph.name}/rmsscale",
        ops=ops,
        weights=weights,
        shapes=shapes,
        dtypes=dtypes,
    )
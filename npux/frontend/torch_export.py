"""PyTorch ``torch.export`` 前端：ATen 注册表 lowering → NPU 子图 + PyTorch 回退。

X1 起不再是硬编码 9 个算子的 PoC：
- 用 ``torch.export.export`` 抓到完整的 ATen FX 图；
- 通过 ``aten_lowering`` 的 ``aten::<op>.<overload>`` 注册表把节点翻译成
  1..N 个 NPUX IR op（SiLU/GELU 等展开成原语链），逐个 IR op 查 NPU 能力表；
- 能力表通过的连续节点合并成 NPU 子图（VCL → blob）编译执行，其余算子留在
  PyTorch 里执行，回退设备优先 XPU，其次 CPU（``auto``）。

约束：
- 权重仍来自原模型的 ``state_dict``，只在内存里作为 IR 常量参与编译，不落
  任何权重文件，不经过 ONNX/OpenVINO 图格式；
- 当前只支持静态 shape；未注册或能力表不认的算子按节点回退到 PyTorch。
"""

from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from ..ir import Graph, GraphBuilder, Op
from .aten_lowering import (
    LoweredNode,
    LoweredOp,
    LoweringDynamicOutput,
    LoweringUnsupported,
    lower_aten,
)


class TorchExportError(RuntimeError):
    """torch.export 前端无法处理当前图。"""


@dataclass
class TorchSegment:
    """切分后的一段执行区间：一段 NPU 子图，或一段 PyTorch 回退节点。"""

    index: int
    kind: str  # "npu" | "fallback"
    node_names: list[str]
    aten_targets: list[str]
    ir_ops: list[str] = field(default_factory=list)
    graph: Graph | None = None
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    fallback_reasons: dict[str, str] = field(default_factory=dict)


@dataclass
class TorchExportPlan:
    """一张 torch.export 图的切分结果。"""

    segments: list[TorchSegment]
    user_inputs: list[str]
    parameter_names: list[str]
    tensor_shapes: dict[str, tuple]
    tensor_dtypes: dict[str, str]
    pruned_nodes: list[str] = field(default_factory=list)
    pruned_reasons: dict[str, str] = field(default_factory=dict)
    weight_stats: dict[str, Any] = field(default_factory=dict)
    # 随 checkpoint 变化的 PARAMETER/BUFFER 占位符名（可外置成图 Parameter 的权重）
    weight_names: list[str] = field(default_factory=list)

    @property
    def npu_segments(self) -> list[TorchSegment]:
        return [s for s in self.segments if s.kind == "npu"]

    @property
    def fallback_nodes(self) -> list[str]:
        return [n for s in self.segments if s.kind == "fallback" for n in s.node_names]

    @property
    def runtime_index_fallbacks(self) -> dict[str, str]:
        """显式诊断：因「运行时整数索引不下沉」而回退的节点 → 原因。

        X21 把这类回退从静默改成统一前缀；X22 起 index_select 与 1 索引 / 2D 满秩
        两索引的 index.Tensor 运行时索引已真正下沉（i32 激活通道实测可用），这里
        只兜住剩余不支持的多索引形态，调用方仍可直接从 plan/summary 里挑出原因。
        """
        out: dict[str, str] = {}
        for seg in self.segments:
            if seg.kind != "fallback":
                continue
            for n in seg.node_names:
                why = seg.fallback_reasons.get(n, "")
                if "运行时整数索引不下沉" in why:
                    out[n] = why
        return out

    @property
    def dynamic_output_fallbacks(self) -> dict[str, str]:
        """显式诊断：因「输出长度随运行时数据变化」而回退的节点 → 原因（X57）。

        ``nonzero`` / ``masked_select`` / ``unique`` / ``bincount`` 以及运行时
        ``repeats`` 的 ``repeat_interleave`` 在 torch.export 图里带未绑定符号
        ``u0``，静态 NPU IR 无法预分配输出。这里与 ``runtime_index_fallbacks``
        分开归类，调用方可以直接查询哪些节点是动态输出回退。
        """
        out: dict[str, str] = {}
        for seg in self.segments:
            if seg.kind != "fallback":
                continue
            for n in seg.node_names:
                why = seg.fallback_reasons.get(n, "")
                if "dynamic_output_shape" in why:
                    out[n] = why
        return out

    @property
    def npu_nodes(self) -> list[str]:
        return [n for s in self.segments if s.kind == "npu" for n in s.node_names]

    def describe(self, fallback_device: str = "auto") -> str:
        lines = []
        npu_i = 0
        fb_i = 0
        for seg in self.segments:
            if seg.kind == "npu":
                lines.append(
                    f"[npu#{npu_i}] {', '.join(seg.node_names)} "
                    f"({', '.join(seg.ir_ops)})"
                )
                npu_i += 1
            else:
                details = "; ".join(
                    f"{n}: {seg.fallback_reasons.get(n, 'fallback')}"
                    for n in seg.node_names
                )
                lines.append(
                    f"[fallback→{fallback_device}#{fb_i}] "
                    f"{', '.join(seg.node_names)} ({details})"
                )
                fb_i += 1
        return "\n".join(lines)


def _dtype_name(val) -> str:
    dt = getattr(val, "dtype", None)
    if dt is None:
        return "float32"
    s = str(dt).split(".")[-1]
    return {"float": "float32", "double": "float64"}.get(s, s)


def _shape_of_node(node) -> tuple:
    meta = getattr(node, "meta", None) or {}
    if meta.get("npux_vmap_shape") is not None:
        return tuple(int(d) for d in meta["npux_vmap_shape"])
    val = meta.get("val")
    if val is None or not hasattr(val, "shape"):
        raise TorchExportError(f"节点 {node.name} 缺少 meta['val']")
    out = []
    for d in val.shape:
        if type(d) is not int:
            raise TorchExportError(
                f"dynamic_shape_unsupported: 节点 {node.name} 含符号/动态 shape {tuple(val.shape)}；"
                "Z24 静态 IR 只支持静态 shape（边界见 docs/zero_unsupported_boundaries.md）"
            )
        out.append(int(d))
    return tuple(out)


_WEIGHT_DTYPES = {"float32", "float16", "int64", "int32", "int8", "uint8", "bool"}


def _as_weight_array(tensor) -> tuple[np.ndarray | None, bool]:
    """torch.Tensor / ndarray → numpy 权重视图，返回 ``(array, shared)``。

    * ``shared=True`` 表示 array 与源张量共享 host 内存（CPU 连续 f32/f16 等），
      NPU 侧直接引用共享 host 内存，不产生第二份权重副本；
    * 非连续 / 非 CPU（如 XPU）张量会复制一份连续 host 数组，``shared=False``，
      runner 在编译完成后释放这部分临时缓冲；
    * bf16/f64/complex 等 IR 不能无损承载的 dtype 返回 ``None``，对应节点在
      lowering 阶段因 dtype 守卫回退 PyTorch，不静默截断。
    """
    if isinstance(tensor, np.ndarray):
        arr = tensor if tensor.flags.c_contiguous else np.ascontiguousarray(tensor)
        if str(arr.dtype.name) not in _WEIGHT_DTYPES:
            return None, False
        return arr, arr is tensor
    if hasattr(tensor, "detach"):
        t = tensor.detach()
        dt = str(t.dtype).split(".")[-1]
        if dt not in _WEIGHT_DTYPES:
            return None, False
        copied = False
        if getattr(t.device, "type", "cpu") != "cpu":
            t = t.cpu()
            copied = True
        try:
            arr = t.numpy()
        except Exception:
            return None, False
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
            copied = True
        return arr, not copied
    arr = np.asarray(tensor)
    if str(arr.dtype.name) not in _WEIGHT_DTYPES:
        return None, False
    if not arr.flags.c_contiguous:
        return np.ascontiguousarray(arr), False
    return arr, False


def _size_of_arg(arg):
    """把 node.args 里的 dims 参数规整成 int 列表或 None。"""
    if arg is None:
        return None
    if isinstance(arg, (int, np.integer)):
        return [int(arg)]
    if isinstance(arg, (list, tuple)):
        return [int(x) for x in arg]
    return None


def _collect_placeholders(ep, with_stats: bool = False):
    """返回 (user_inputs, params, weight_arrays[, weight_stats])。"""
    user_inputs: list[str] = []
    params = {}
    weight_arrays: dict[str, np.ndarray] = {}
    stats = {
        "weight_total_bytes": 0,
        "weight_view_bytes": 0,
        "weight_copy_bytes": 0,
        "view_weight_names": [],
        "copied_weight_names": [],
        "unsupported_weight_dtypes": {},
    }
    state = ep.state_dict
    for spec in ep.graph_signature.input_specs:
        kind = getattr(spec.kind, "name", str(spec.kind)).upper()
        node = spec.arg
        name = getattr(node, "name", str(node))
        if kind == "USER_INPUT":
            user_inputs.append(name)
            continue
        if kind not in ("PARAMETER", "BUFFER", "CONSTANT_TENSOR"):
            continue
        target = getattr(spec, "target", None)
        t = None
        if target is not None and target in state:
            t = state[target]
        elif target is not None and isinstance(target, str):
            # 某些版本 target 带前缀/去后缀，按名字再试一次
            for k in (target, f"p_{target}", target.replace(".", "_")):
                if k in state:
                    t = state[k]
                    break
        if t is None:
            # torch.export 把字面量常量放在 ep.constants（key 不带 c_ 前缀）；
            # non-persistent buffer（register_buffer(persistent=False)）也走这里——
            # 它不在 ep.state_dict 里，但 ep.constants 有同名条目。
            consts = getattr(ep, "constants", {}) or {}
            key = str(target)
            if key in consts:
                t = consts[key]
            else:
                for k, v in consts.items():
                    if name.endswith(k) or (key and k.endswith(key)):
                        t = v
                        break
        if t is None:
            continue
        params[name] = t
        nbytes = int(t.numel()) * int(t.element_size()) if hasattr(t, "numel") else 0
        stats["weight_total_bytes"] += nbytes
        arr, shared = _as_weight_array(t)
        if arr is None:
            dt = str(getattr(t, "dtype", "?")).split(".")[-1]
            bad = stats["unsupported_weight_dtypes"]
            bad[dt] = int(bad.get(dt, 0)) + 1
            continue
        weight_arrays[name] = arr
        if shared:
            stats["weight_view_bytes"] += int(arr.nbytes)
            stats["view_weight_names"].append(name)
        else:
            stats["weight_copy_bytes"] += int(arr.nbytes)
            stats["copied_weight_names"].append(name)
    if with_stats:
        return user_inputs, params, weight_arrays, stats
    return user_inputs, params, weight_arrays


def _collect_tensor_args(value, out: list) -> None:
    """递归收集 FX 参数里的 Node 引用（用于建消费关系）。"""
    if hasattr(value, "op") and hasattr(value, "name"):
        out.append(value)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _collect_tensor_args(v, out)
    elif isinstance(value, dict):
        for v in value.values():
            _collect_tensor_args(v, out)




def _is_effectful_node(node) -> bool:
    """FX 节点是否有原地写副作用（aten.copy_ / fill_ / masked_fill_ 等）。

    导出图里的原地写节点可能没有 FX 数据流消费者，真正的读者读的是被改写的
    基张量别名（如 ``attn[..., i, :i] = row`` 后读 base ``attn``）。死代码清理
    不能把这类节点当成无消费者死节点删掉。
    """
    if getattr(node, "op", "") != "call_function":
        return False
    s = str(getattr(node, "target", ""))
    parts = s.split(".")
    if (len(parts) >= 2 and parts[0] == "aten"
            and parts[1].endswith("_") and not parts[1].startswith("__")):
        # 注意排除 `aten.__and__` / `aten.__or__` 这类双下划线魔术方法：
        # 它们名字恰以 `_` 结尾但不是原地写，误判会让死代码清理保留无用的
        # bool 节点，进而把本来能全 NPU 的图（如 Gemma2）拆碎。
        return True
    return s in ("operator.setitem", "setitem")


def _has_view_inplace_copy(ep) -> bool:
    """是否存在「对视图做 copy_ 原地写」的导出节点。"""
    view_targets = {
        "aten.select.int", "aten.select",
        "aten.slice.Tensor", "aten.slice.default",
        "aten.view.default", "aten.reshape.default",
        "aten.transpose.int", "aten.permute.default",
        "aten.squeeze.default", "aten.squeeze.dim", "aten.squeeze.dims",
        "aten.unsqueeze.default", "aten.expand.default",
        "aten.t.default", "aten.as_strided.default",
    }
    for n in ep.graph.nodes:
        if n.op != "call_function" or str(n.target) not in (
            "aten.copy_.default", "aten.copy_"
        ):
            continue
        dest = n.args[0] if n.args else None
        if (dest is not None and getattr(dest, "op", "") == "call_function"
                and str(getattr(dest, "target", "")) in view_targets):
            return True
    return False


def _has_live_view_inplace_copy(ep) -> bool:
    """视图原地写的基张量是否被图内其它节点/用户输出读取（X37/X48）。

    RWKV 的 wkv CPU 回退实现先 ``output = zeros_like(key)``，再在 Python 循环里
    ``output[:, t] = ...``（导出为 select 视图上的 ``aten.copy_``），最后读基张量
    ``output``；Swin V2 在 ``clone(param)`` 的 slice 视图上 ``zero_()`` 清空 key bias，
    再读基张量 ``clone``。这种原地写没有 FX 数据流消费者，但它不是死写：不做功能化
    就会被死代码清理静默删掉（RWKV 丢整个 wkv 分支、Swin V2 把未清零的 qkv bias
    送进 linear）。缓存写（如 Qwen3.5 full_attention 的 cache 更新）的基张量通常是
    placeholder 且之后无人读取，仍走原路径避免触发 VPUX 编译器问题。
    """
    view_targets = {
        "aten.select.int", "aten.select",
        "aten.slice.Tensor", "aten.slice.default",
        "aten.view.default", "aten.reshape.default",
        "aten.transpose.int", "aten.permute.default",
        "aten.squeeze.default", "aten.squeeze.dim", "aten.squeeze.dims",
        "aten.unsqueeze.default", "aten.expand.default",
        "aten.t.default", "aten.as_strided.default",
    }
    graph_outputs: set[str] = set()
    for n in ep.graph.nodes:
        if n.op == "output":
            refs: list = []
            _collect_tensor_args(n.args, refs)
            graph_outputs.update(r.name for r in refs)
            break
    consumers: dict[str, list] = {}
    for n in ep.graph.nodes:
        if n.op != "call_function":
            continue
        refs = []
        _collect_tensor_args(n.args, refs)
        _collect_tensor_args(n.kwargs, refs)
        for r in refs:
            consumers.setdefault(r.name, []).append(n)
    for n in ep.graph.nodes:
        if n.op != "call_function" or str(n.target) not in (
            "aten.copy_.default", "aten.copy_",
            "aten.zero_.default", "aten.zero_",
        ):
            continue
        dest = n.args[0] if n.args else None
        if dest is None or getattr(dest, "op", "") != "call_function":
            continue
        if str(getattr(dest, "target", "")) not in view_targets:
            continue
        chain = {n}
        root = dest
        seen: set[int] = set()
        while (getattr(root, "op", "") == "call_function"
               and str(getattr(root, "target", "")) in view_targets
               and root.args and id(root) not in seen):
            seen.add(id(root))
            chain.add(root)
            nxt = root.args[0]
            if hasattr(nxt, "op"):
                root = nxt
            else:
                break
        if getattr(root, "op", "") != "call_function":
            continue
        if root.name in graph_outputs:
            return True
        for user in consumers.get(root.name, []):
            if user is n or user in chain:
                continue
            return True
    return False


def _fold_identity_inplace_param_ops(ep) -> int:
    """折叠 ``param.div_(1)`` / ``param.mul_(1)`` 这类恒等原地写（X37）。

    RWKV 在首次 eval 前向里 `_rescale_layers()` 会对特定权重做
    `weight.div_(2 ** (layer_id // rescale_every))`；前 6 层指数为 0（除以 1），
    但导出图里仍留下 ``aten.div_.Tensor(weight, 1)``，让下游 linear 的权重变成
    「非 lifted parameter」而回退。除以/乘以 1 不改变参数值，直接把消费者改回
    原参数并删掉该节点。
    """
    folded = 0
    targets = {"aten.div_.Tensor", "aten.div_", "aten.mul_.Tensor", "aten.mul_"}
    for node in list(ep.graph.nodes):
        if node.op != "call_function" or str(node.target) not in targets:
            continue
        if len(node.args) < 2:
            continue
        base, scalar = node.args[0], node.args[1]
        if not (hasattr(base, "op") and base.op == "placeholder"):
            continue
        if not isinstance(scalar, (int, float)) or float(scalar) != 1.0:
            continue
        users = list(node.users)
        if not users or any(u.op == "output" for u in users):
            continue
        for user in users:
            try:
                user.replace_input_with(node, base)
            except Exception:
                folded = -1
                break
        if folded < 0:
            folded = 0
            continue
        ep.graph.erase_node(node)
        folded += 1
    return folded


def _has_gated_delta_module(module) -> bool:
    """模块树里是否存在 Qwen3-Next / Qwen3.5 的 GatedDeltaNet 子模块。"""
    for mod in module.modules():
        inst = getattr(mod, "__dict__", None)
        if not inst or "chunk_gated_delta_rule" not in inst:
            continue
        if hasattr(mod, "head_k_dim") and hasattr(mod, "head_v_dim"):
            return True
    return False


@contextmanager
def _adaptive_gated_delta_chunk(module):
    """导出期把 GatedDeltaNet 的 chunk_size 自适应到序列长度（上限 64）。

    Qwen3-Next / Qwen3.5-MoE 的 torch fallback `torch_chunk_gated_delta_rule`
    默认 chunk_size=64，会把 `attn[..., i, :i] = ...` 的 63 轮 UT 逆循环整段
    展开成上千条 IR op，VPUX 编译器在整图上触发 TileActShaveKernelTask 失败。
    chunk_size 只是分块算法参数，数学上任意正整数都等价；导出时按实际
    seq_len 取 2 的幂（≤64），短序列就不会被无谓补零到 64 再展开 63 轮。
    导出结束立刻还原模块属性，不改变用户模型后续 eager 行为。
    """
    patched = []
    for mod in module.modules():
        inst = getattr(mod, "__dict__", None)
        if not inst or "chunk_gated_delta_rule" not in inst:
            continue
        orig = inst.get("chunk_gated_delta_rule")
        if not callable(orig):
            continue
        if not (hasattr(mod, "head_k_dim") and hasattr(mod, "head_v_dim")):
            continue

        def _make(fn):
            def _wrapped(*args, **kwargs):
                if "chunk_size" not in kwargs:
                    q = args[0] if args else kwargs.get("query")
                    try:
                        seq = int(q.shape[1])
                    except Exception:
                        seq = 64
                    seq = max(1, seq)
                    # 2 的幂且不超过 64（原默认值），避免短序列补零成 64
                    cs = 1 << min(6, max(0, (seq - 1).bit_length()))
                    kwargs["chunk_size"] = cs
                return fn(*args, **kwargs)
            _wrapped.__name__ = getattr(fn, "__name__", "chunk_gated_delta_rule")
            return _wrapped

        inst["chunk_gated_delta_rule"] = _make(orig)
        patched.append((mod, orig))
    try:
        yield
    finally:
        for mod, orig in patched:
            try:
                mod.__dict__["chunk_gated_delta_rule"] = orig
            except Exception:
                pass


_MASK_USERS = {
    "aten.where.self",
    "aten.where.ScalarOther",
    "aten.where.ScalarSelf",
    "aten.masked_fill.Scalar",
    "aten.masked_fill.Tensor",
    # X29：transformers batched_mm MoE 用的是原地 masked_fill_（invalid_mask）
    "aten.masked_fill_.Scalar",
    "aten.masked_fill_.Tensor",
    # X53：masked_scatter 的 bool 掩码同样只当 0/1 数值用
    "aten.masked_scatter.default",
    "aten.masked_scatter_.default",
    # 掩码取反：链式布尔（lt → logical_not → masked_fill）也要能标成数值掩码
    "aten.logical_not.default",
    "aten.bitwise_not.default",
    # X11：sdpa 的 bool attn_mask 也吃数值掩码（True=保留）
    "aten.scaled_dot_product_attention.default",
    # X17：real transformers 的 bool 掩码链里，比较结果先 expand/reshape 再喂 sdpa，
    # 这类「纯形状算子」必须留在掩码白名单里，否则上游比较节点不会被标成数值掩码。
    "aten.expand.default",
    "aten.unsqueeze.default",
    "aten.squeeze.default",
    "aten.squeeze.dim",
    "aten.view.default",
    "aten.reshape.default",
    "aten.t.default",
    "aten.transpose.int",
    "aten.contiguous.default",
    "aten.clone.default",
    # X31：GLM-MoE-DSA 的 bool 掩码链会经 select/alias 再接 add.Tensor 进 SDPA 掩码
    # （float + bool 在 PyTorch 里本来就把 bool 提升成 0/1 数值）。
    "aten.select.int",
    "aten.alias.default",
    "aten.add.Tensor",
    # X37：RecurrentGemma 的 attention mask 是 `bool_mask + (~bool_mask) * scale`
    # （bool 与 float32 相乘再相加，PyTorch 会把 bool 提升成 0/1 数值）；mul 同样
    # 必须是数值掩码消费者，上游 eq/bitwise_not 才会被标成 0/1 浮点。
    "aten.mul.Tensor",
    # X22：Falcon no-vmap 掩码链里常量 True 走 lift_fresh_copy → detach_ → to；
    # 这些透传节点也必须留在白名单，否则最上游常量节点不会被标成数值掩码。
    "aten.lift_fresh_copy.default",
    "aten.detach_.default",
    "aten.detach.default",
    # X18：transformers 传 padding attention_mask 时，掩码链上还有 to / new_ones /
    # __and__ / index 这些 bool 节点；它们同样只是把 0/1 掩码搬位置或多路求交。
    "aten.to.dtype_layout",
    "aten.to.device",
    "aten.to.dtype",
    "aten._to_copy.default",
    "aten.new_ones.default",
    "aten.__and__.Tensor",
    "aten.__or__.Tensor",
    "aten.__xor__.Tensor",
    "aten.logical_and.default",
    "aten.logical_or.default",
    "aten.logical_xor.default",
    "aten.index.Tensor",
    "aten.ge.Scalar",
    "aten.ge.Tensor",
    "aten.gt.Scalar",
    "aten.gt.Tensor",
    "aten.le.Scalar",
    "aten.le.Tensor",
    "aten.lt.Scalar",
    "aten.lt.Tensor",
    "aten.eq.Scalar",
    "aten.eq.Tensor",
    "aten.ne.Scalar",
    "aten.ne.Tensor",
    # X21：Llama 系（transformers 5.x）的 packed-sequence 掩码链 `(diff != 1).cumsum(-1)`
    # 把 bool 比较结果喂给 cumsum，再经 index/eq 拼进 SDPA 掩码——cumsum 也要留在
    # 数值掩码白名单里，上游 ne 才会被标成 0/1 数值掩码。
    "aten.cumsum.default",
    "aten.cumsum",
    # X32：Qwen3-Next GatedDeltaNet 的 causal mask 链 ones(bool) → triu → masked_fill
    "aten.triu.default",
    "aten.tril.default",
    # X38：GPT-Neo 的 attention_bias 是 bool buffer，经两级 slice 后进 where；
    # XLM 的 padding 位置链 ne→sum、lt→slice→eq→view→expand_as→masked_fill。
    # slice / expand_as 是纯搬运，sum(dim) 对 0/1 掩码计数（短序列 f16 精确）。
    "aten.slice.Tensor",
    "aten.slice",
    "aten.expand_as.default",
    "aten.sum.dim_IntList",
}


_SPLIT_TARGETS = {
    "aten.split.Tensor",
    "aten.split.sizes",
    "aten.split_with_sizes.default",
    "aten.chunk.default",
    "aten.unbind.int",
}
# 线性层输出后立刻 chunk/split 时，线性输出只是给下游切片用；把它当段输出
# 会让运行时把 Gemm 结果额外拷出，也会阻止 LN+FFN 超级内核把 chunk 吞掉。
# 只对线性/矩阵乘产物启用虚拟吸收，其他 split 保持原有边界行为（避免改变
# MoE 等图的输出集合触发 VCL 编译器问题）。
_SPLIT_VIRTUAL_PRODUCERS = {
    "aten.linear.default", "aten.mm.default", "aten.addmm.default",
    "aten.bmm.default", "aten.matmul.default",
}
# 导出器插入的「形状断言」节点：运行期不产出张量，吸收后不参与切分
_ASSERT_OPS = {
    "aten._assert_tensor_metadata.default",
    "aten._assert_tensor_metadata",
    "aten.sym_constrain_range_for_size.default",
}
# X17：embedding 的 lowering 是「运行时 Gather」，不会把索引内联成权重，所以索引常量链
# 不能吸收（否则 Gather 会引用一个不存在的节点名）。index_select/gather 才走内联。
_INDEX_CONSUMERS = {
    "aten.index_select.default",
    "aten.gather.default",
    # X57：repeat_interleave 的编译期常量 repeats 会由 lowering 直接内联成
    # Gather 索引，前面的 lift_fresh_copy / detach_ 常量链不再需要单独下沉
    "aten.repeat_interleave.self_Tensor",
    # X58：embedding_bag 的 indices/offsets 常量链由 lowering 直接内联成 i32 权重
    "aten.embedding_bag.padding_idx",
    "aten.embedding_bag.default",
    "aten.embedding_bag",
}
# 多输出算子：所有 getitem 输出都由 getitem lowering 显式处理（或列出不支持回退）
_MULTI_OUT_ALL = {
    "aten.max.dim", "aten.min.dim", "aten.max.default", "aten.min.default",
    "aten.adaptive_max_pool1d.default", "aten.adaptive_max_pool1d",
    "aten.adaptive_max_pool2d.default", "aten.adaptive_max_pool2d",
    "aten.adaptive_max_pool3d.default", "aten.adaptive_max_pool3d",
    "aten.topk.default", "aten.sort.default", "aten.sort.stable",
    "aten.meshgrid.indexing", "aten.cummax.default", "aten.cummax",
    "aten.var_mean.dim", "aten.var_mean.correction", "aten.var_mean",
    "aten.gradient.scalarint", "aten.gradient.scalararray",
    "aten.gradient.array", "aten.gradient.scalarrayint",
    "aten.gradient.scalarrayarray", "aten.gradient.tensorarrayint",
    "aten.gradient.tensorarray",
    # X58：多输出算子主输出（getitem 0）直通下游 lowering；辅助输出由 getitem 明确回退
    "aten.embedding_bag.padding_idx", "aten.embedding_bag.default",
    "aten.embedding_bag",
    "aten._scaled_dot_product_flash_attention_for_cpu.default",
    "aten._scaled_dot_product_flash_attention_for_cpu",
}
_MULTI_OUT_ABSORB = _MULTI_OUT_ALL
# X58：embedding_bag / flash_attention_for_cpu 辅助输出暂不支持，但所有 getitem
# 消费都应吸收掉 producer：取 0 走 lowering，取 1/2/3 由 getitem 明确回退，
# 回退段缺 producer 时按需用原 ATen 算子物化完整 tuple，避免把 tuple 生产者错下沉成单张量。
_MULTI_OUT_ABSORB_ANY = {
    "aten.embedding_bag.padding_idx", "aten.embedding_bag.default",
    "aten.embedding_bag",
    "aten._scaled_dot_product_flash_attention_for_cpu.default",
    "aten._scaled_dot_product_flash_attention_for_cpu",
}
# 索引常量链上允许出现的「原样传递」算子（导出器会插 lift_fresh_copy / detach_）
_INDEX_PASSTHROUGH = {
    "aten.lift_fresh_copy.default",
    "aten.detach_.default",
    "aten.detach.default",
    "aten._to_copy.default",
    "aten.clone.default",
    "aten.t.default",
}


_LITERAL_INT_OPS = {
    "aten.lift_fresh_copy.default",
    "aten.lift_fresh.default",
    "aten._to_copy.default",
    "aten.detach.default",
    "aten.detach_.default",
    "aten.clone.default",
    "aten.t.default",
    "aten.contiguous.default",
}


def _literal_int_root(node, by_name: dict, depth: int = 4) -> bool:
    """索引链是否能追到字面量常量（``lift_fresh_copy``），而不是 placeholder。"""
    if depth < 0 or node is None:
        return False
    if str(getattr(node, "target", "")) in ("aten.lift_fresh_copy.default", "aten.lift_fresh.default"):
        return True
    if str(getattr(node, "target", "")) not in _LITERAL_INT_OPS:
        return False
    for arg in getattr(node, "args", ()) or ():
        nxt = getattr(arg, "name", None)
        if nxt and nxt in by_name and _literal_int_root(by_name[nxt], by_name, depth - 1):
            return True
    return False



def _absorbed_nodes(ep, consumers, graph_outputs) -> set[str]:
    """不需要自己产出的节点：它们要么被下游 lowering 直接消化，要么是纯索引常量。

    * ``split``/``chunk``：真正干活的是下游的 getitem（各切一段 Slice），
      split 节点本身没有值，IR 里也不需要它。
    * int64 索引常量链（``lift_fresh_copy``/``_to_copy``）：索引会被直接内联成
      Gather 的权重，NPU 上没有 int64 激活张量这回事。
    """
    targets = {n.name: str(n.target) for n in ep.graph.nodes}
    _by_name = {n.name: n for n in ep.graph.nodes}

    def _dead(name: str) -> bool:
        return name not in graph_outputs and not consumers.get(name)

    absorbed: set[str] = set()
    for node in ep.graph.nodes:
        if node.op != "call_function":
            continue
        tgt = str(node.target)
        users = consumers.get(node.name, [])
        if tgt == "<built-in function getitem>" and _dead(node.name):
            absorbed.add(node.name)  # 死节点：多输出算子另一项的 getitem 常见
            continue
        if tgt in _ASSERT_OPS:
            # 导出器的形状断言节点：运行期没有输出张量，吸收掉不参与切分
            absorbed.add(node.name)
            continue
        if not users:
            continue
        if tgt in _SPLIT_TARGETS:
            if all(targets.get(u) == "<built-in function getitem>" for u in users):
                absorbed.add(node.name)
            continue
        if tgt in _MULTI_OUT_ABSORB:
            # 多输出生产者统一吸收：所有 getitem 的真实语义由 getitem lowering 负责；
            # 个别未支持的输出下标由 getitem 分支抛显式回退原因。
            ok = True
            for u in users:
                if targets.get(u) != "<built-in function getitem>":
                    ok = False
                    break
                user = _by_name.get(u)
                if user is None or len(user.args) < 2:
                    ok = False
                    break
                try:
                    sel = int(user.args[1])
                except Exception:
                    ok = False
                    break
                if sel < 0 and not _dead(u):
                    # 负下标在多输出 tuple 上也合法（Python 语义），保守交给回退
                    ok = False
                    break
            if ok:
                absorbed.add(node.name)
            continue
        val = node.meta.get("val")
        if (
            _dtype_name(val) == "int64"
            and all(targets.get(u) in _INDEX_CONSUMERS or targets.get(u) in _INDEX_PASSTHROUGH
                    for u in users)
            and _literal_int_root(node, _by_name)
        ):
            # X17：只有「字面量索引常量链」能吸收——它的值会被 lowering 直接内联成 i32 权重。
            # 从 placeholder（buffer / 图输入）扩出来的 int64 索引是**运行时**张量，
            # 吸收掉会让下游 Gather 引用一个不存在的节点名（BERT 的 token_type_ids 就是这样）。
            absorbed.add(node.name)
    return absorbed


def _annotate_mask_nodes(ep, consumers, graph_outputs, tensor_dtypes) -> list[str]:
    """给「只喂 where/masked_fill 的布尔节点」打数值掩码标记。

    这台 NPU 建不出布尔链，掩码只能以 0/1 数值表示。但只有当布尔值不会逃逸
    （不是图输出、所有消费者都是 where/masked_fill）时，换成数值才不改变语义。
    """
    targets = {n.name: str(n.target) for n in ep.graph.nodes}
    marked: list[str] = []
    for node in ep.graph.nodes:
        # Z29：外部 bool placeholder（如 mask 输入）与图内布尔链一视同仁——
        # 只要不逃逸且所有消费者都是掩码消费者，就在 NPU 边界按 0/1 数值掩码承载。
        if node.op not in ("call_function", "placeholder"):
            continue
        if _dtype_name(node.meta.get("val")) != "bool":
            continue
        users = consumers.get(node.name, [])
        if not users or node.name in graph_outputs:
            continue
        # 形状断言节点（`_assert_tensor_metadata`）运行期不产张量、随后会被吸收，
        # 它不该影响「这个布尔值是否只喂掩码」的判断（X18：BERT 的 ge 后面就挂了一个）。
        real_users = [u for u in users if targets.get(u) not in _ASSERT_OPS]
        if not real_users:
            continue
        if not all(targets.get(u) in _MASK_USERS for u in real_users):
            continue
        dt = "float16"
        for ref in node.args:
            if hasattr(ref, "meta"):
                cand = _dtype_name(ref.meta.get("val"))
                if cand in ("float16", "float32"):
                    dt = cand
                    break
        node.meta["npux_mask_node"] = True
        node.meta["npux_mask_dtype"] = dt
        tensor_dtypes[node.name] = dt
        marked.append(node.name)
    return marked


def _build_npu_segment(seg_index: int, decisions, weight_arrays, tensor_shapes,
                       tensor_dtypes, graph_outputs: set[str], consumers: dict[str, list[str]],
                       ignored_users: set[str] | None = None,
                       absorbed_users: set[str] | None = None) -> TorchSegment:
    """把一组连续的 NPU 节点建成 NPUX IR Graph。"""
    nodes = [d[0] for d in decisions]
    lowered = {n.name: d[1] for n, d in zip(nodes, decisions)}
    names = [n.name for n in nodes]
    produced = set(names)

    gb = GraphBuilder(f"torch_export_seg_{seg_index}")
    produced_so_far: set[str] = set()
    inputs: list[str] = []
    weights_added: set[str] = set()
    op_decls = []

    for node in nodes:
        low = lowered[node.name]
        for op_spec in low.ops:
            for inp in op_spec.inputs:
                if inp in weight_arrays:
                    if inp not in weights_added:
                        gb.add_weight(inp, weight_arrays[inp])
                        weights_added.add(inp)
                    continue
                if inp in low.inline_weights:
                    if inp not in weights_added:
                        gb.add_weight(inp, low.inline_weights[inp])
                        weights_added.add(inp)
                    continue
                if inp in produced_so_far:
                    continue
                if inp not in inputs:
                    # 注意：标量张量的 shape 是空元组 `()`，它 falsy——这里必须显式判 None，
                    # 否则 `new_ones()` 这类 0 维 bool 常量会被误判成「没有 shape」（X18 踩过）。
                    shp = tensor_shapes.get(inp)
                    if shp is None:
                        shp = low.shapes.get(inp)
                    if shp is None:
                        raise TorchExportError(f"段 {seg_index} 的输入 {inp} 没有 shape")
                    dt = tensor_dtypes.get(inp) or low.dtypes.get(inp, "float32")
                    gb.add_input(inp, shp, dt)
                    inputs.append(inp)

            for out_name in op_spec.outputs:
                out_shape = low.shapes.get(out_name)
                if out_shape is None:
                    out_shape = tensor_shapes.get(out_name)
                if out_shape is None:
                    raise TorchExportError(f"算子 {node.name} 的输出 {out_name} 没有 shape")
                out_dtype = low.dtypes.get(out_name) or tensor_dtypes.get(out_name, "float32")
                gb.set_shape(out_name, out_shape, out_dtype)
                gb.add_op(op_spec.ir_type, op_spec.inputs, op_spec.outputs,
                          name=out_name, **op_spec.attrs)
                op_decls.append((out_name, op_spec.ir_type))
                produced_so_far.add(out_name)

    ignored = ignored_users or set()
    virtual = absorbed_users or set()

    def _escapes(u: str, seen: frozenset[str] = frozenset()) -> bool:
        # 已吸收节点自身不产出运行期张量；只有在它的下游消费者（递归）落到
        # 段外/回退段时，才需要把上游节点值作为段输出保留。像 VAE attention
        # 里的 max.dim 被吸收后由段内 getitem 消化，就不该把 QK bmm 误标成
        # 图输出；而 MoE 里被吸收索引链若被回退段消费，则仍必须保留上游输出。
        if u in produced or u in ignored:
            return False
        if u not in virtual:
            return True
        if u in seen:
            return False
        if u in graph_outputs:
            return True
        nxt = seen | {u}
        return any(_escapes(v, nxt) for v in consumers.get(u, []))

    outputs: list[str] = []
    for nm in names:
        # 形状断言（_assert_tensor_metadata）之类的节点不参与执行，不能因为它们
        # 「不在 produced 里」就把上游一律当成段输出——T5 因此多出 10 个 Result，
        # vpux 的 TileActShaveKernelTask 直接失败。
        users = consumers.get(nm, [])
        if nm in graph_outputs or any(_escapes(u) for u in users):
            outputs.append(nm)
    for nm in outputs:
        out_shp = tensor_shapes.get(nm)
        if out_shp is None:
            out_shp = lowered[nm].shapes[nm]
        gb.add_output(nm, out_shp,
                      tensor_dtypes.get(nm) or lowered[nm].dtypes.get(nm, "float32"))

    from ..ir.rmsnorm_scale import apply_rmsnorm_scaling
    from ..ir.expand_broadcast import apply_expand_broadcast_simplify
    from ..ir.trig_fold import apply_trig_table_folding

    graph = gb.build()
    graph = apply_rmsnorm_scaling(graph)
    graph = apply_trig_table_folding(graph)
    graph = apply_expand_broadcast_simplify(graph)
    return TorchSegment(
        index=seg_index,
        kind="npu",
        node_names=names,
        aten_targets=[str(n.target) for n in nodes],
        ir_ops=[t for _, t in op_decls],
        graph=graph,
        inputs=inputs,
        outputs=outputs,
    )


def _fallback_segment_io(group_nodes, graph_outputs: set[str],
                         consumers: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    """算出 fallback 段的外部输入与对外输出张量名。"""
    seg_names = {n.name for n in group_nodes}
    inputs: list[str] = []
    for node in group_nodes:
        refs = []
        _collect_tensor_args(node.args, refs)
        _collect_tensor_args(node.kwargs, refs)
        for ref in refs:
            if ref.name not in seg_names and ref.name not in inputs:
                inputs.append(ref.name)
    outputs: list[str] = []
    for node in group_nodes:
        users = consumers.get(node.name, [])
        if node.name in graph_outputs or any(u not in seg_names for u in users):
            outputs.append(node.name)
    return inputs, outputs



_CONST_FILL_TARGETS = ("aten.zeros.default", "aten.ones.default", "aten.full.default")


def _resolve_lifted_const(value_node, ep):
    """从 ``lift_fresh_copy(c_lifted_tensor_0)`` 之类的常量链里取出真实张量。"""
    consts = getattr(ep, "constants", {}) or {}
    if not consts:
        return None
    stack = [value_node]
    seen = set()
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        name = getattr(cur, "name", None)
        if name:
            key = name[2:] if name.startswith("c_") else name
            if key in consts:
                return consts[key]
            for k, v in consts.items():
                if name.endswith(k) or k.endswith(key):
                    return v
        for a in getattr(cur, "args", ()) or ():
            if hasattr(a, "name"):
                stack.append(a)
    return None


def _downgrade_scalar_f64_ops(ep) -> int:
    """把「标量常量 → float64 → sqrt/算术」链降成 float32。

    CTRL 的 ``np.sqrt(self.d_model_size)`` 在导出图里表现为
    ``lift_fresh_copy(c_lifted_tensor_0) → to.dtype(float64) → sqrt → mul_/div``。
    NPUX IR / vpux 不承载 f64，这 2-3 个标量节点会把整图切出多段 fallback。
    这里只改标量（numel==1）且输出 dtype 为 float64 的常量链节点：把
    ``to.dtype`` 的 dtype 参数改成 float32，并同步该节点与下游标量
    ``sqrt`` 的 meta val dtype，让它们继续走普通 f32 标量 lowering。
    不改任何向量/权重 dtype，也不静默截断非标量 f64 张量。
    """
    import torch

    count = 0
    try:
        nodes = list(ep.graph.nodes)
    except Exception:
        return 0
    # X43（Pegasus-X）：部分字面量常量本身就是 float64 标量（`np.log(10000.0)`
    # 被 torch.export 提升成 CONSTANT_TENSOR 占位符），随后走
    # clone → log → divide → negative 标量链。先把占位符对应的 constants
    # 实体与 meta 一起降成 f32，再按依赖顺序逐个降级纯标量 f64 算术/拷贝节点。
    target_by_ph = {}
    try:
        for spec in ep.graph_signature.input_specs:
            arg = getattr(spec, "arg", None)
            nm = getattr(arg, "name", None) if arg is not None else None
            tg = getattr(spec, "target", None)
            if nm and tg:
                target_by_ph[nm] = tg
    except Exception:
        pass
    constants = getattr(ep, "constants", None)

    def _scalar_f32_operands(node) -> bool:
        refs: list = []
        _collect_tensor_args(node.args, refs)
        for kw in (getattr(node, "kwargs", {}) or {}).values():
            _collect_tensor_args(kw, refs)
        if not refs:
            return False
        for ref in refs:
            rv = ref.meta.get("val") if hasattr(ref, "meta") else None
            if not (isinstance(rv, torch.Tensor) and rv.dtype == torch.float32
                    and rv.numel() == 1):
                return False
        return True

    for n in nodes:
        val = n.meta.get("val") if hasattr(n, "meta") else None
        if not isinstance(val, torch.Tensor) or val.dtype != torch.float64:
            continue
        if val.numel() != 1:
            continue
        if getattr(n, "op", "") == "placeholder":
            key = target_by_ph.get(n.name)
            converted = False
            if constants is not None and key in constants:
                try:
                    ct = constants[key]
                    if isinstance(ct, torch.Tensor) and ct.dtype == torch.float64 and ct.numel() == 1:
                        constants[key] = ct.to(torch.float32)
                        converted = True
                except Exception:
                    converted = False
            if converted:
                n.meta["val"] = torch.empty(tuple(val.shape), dtype=torch.float32, device="meta")
                count += 1
            continue
        tgt = str(getattr(n, "target", ""))
        args = list(getattr(n, "args", ()) or ())
        changed = False
        if tgt in ("aten.to.dtype", "aten.to.dtype_layout", "aten._to_copy.default") and len(args) >= 2:
            if args[1] is torch.float64:
                args[1] = torch.float32
                n.args = tuple(args)
                changed = True
        elif tgt in ("aten.sqrt.default", "aten.sqrt"):
            src = args[0] if args else None
            sval = src.meta.get("val") if hasattr(src, "meta") else None
            if isinstance(sval, torch.Tensor) and sval.dtype == torch.float32:
                changed = True
        elif _scalar_f32_operands(n):
            # 标量 f32 输入的纯标量算子（clone/log/divide/negative/...），
            # 输出仍是 f64 时降成 f32 继续走普通标量 lowering。
            changed = True
        if changed:
            n.meta["val"] = torch.empty(tuple(val.shape), dtype=torch.float32, device="meta")
            count += 1
    return count


def _annotate_inplace_mask(ep) -> None:
    """把 ``base → select(dim, idx) → fill_(v)`` 的原地写折叠信息挂到 base 的 meta 上。

    torch 里 ``mask[..., -1] = -10000`` 导出成这条链，而真正的消费者（``add(x, mask)``）
    读的是**基张量 base**（FX 别名），不是 select 的视图。只下沉 fill_ 会漏掉那次写。
    这里把「哪一维、哪个索引、填什么值」记到 base 节点上，由 ``_lower_const_fill``
    在生成常量时把这次写**烘进常量值**，消费者自然读到正确结果。

    只处理 base 是 ``zeros/ones/full`` 常量生产的场景（值可静态求出），其余不动。
    """
    nodes = list(ep.graph.nodes)
    for n in nodes:
        target = str(getattr(n, "target", ""))
        if target not in ("aten.fill_.Tensor", "aten.fill_.Scalar"):
            continue
        args = getattr(n, "args", ()) or ()
        if not args:
            continue
        view = args[0]
        if str(getattr(view, "target", "")) not in ("aten.select.int", "aten.select"):
            continue
        vargs = getattr(view, "args", ()) or ()
        if len(vargs) < 3:
            continue
        base = vargs[0]
        if str(getattr(base, "target", "")) not in _CONST_FILL_TARGETS:
            continue
        try:
            dim = int(vargs[1])
            idx = int(vargs[2])
        except Exception:
            continue
        val_t = _resolve_lifted_const(args[1], ep) if len(args) > 1 else None
        if val_t is None:
            continue
        arr = np.asarray(val_t)
        if arr.size != 1:
            continue
        updates = base.meta.setdefault("npux_inplace_updates", [])
        updates.append((dim, idx, float(arr.reshape(-1)[0])))
        n.meta["npux_inplace_folded"] = True

def partition_exported(
    ep,
    backend=None,
    *,
    cost_aware: bool = True,
    npu_saving_ms_per_node: float = 0.5,
    boundary_cost_ms: float = 0.5,
    keep_effectful: bool = False,
) -> TorchExportPlan:
    """切分 ``torch.export.ExportedProgram``；只读图，不编译。

    默认启用成本感知剪枝：夹在两段 fallback 之间且只有 1 个节点的 NPU 孤岛
    （估算收益 ``n*0.5ms`` < 两侧边界往返 ``2*0.5ms``）会并回 fallback，避免
    「为了切而切」。传入 ``cost_aware=False`` 可关闭剪枝。
    """
    if backend is None:
        from ..backends.npu import NpuBackend
        backend = NpuBackend()

    # Z24-1：动态输入 shape（torch.export dynamic_shapes 或外部符号维）落成
    # placeholder 上的 SymInt。NPU IR 的形状属性是静态整数列表，明确报
    # dynamic_shape_unsupported，由 from_module 决定严格抛错或整体 eager fallback，
    # 禁止把输入符号维静默冻结成 example shape。
    # 注意：nonzero/unique/动态长度 repeat_interleave 等数据依赖输出会在中间节点
    # 留下未绑定符号 u0，这是 X57 的 `dynamic_output_shape` 显式回退诊断通道，
    # 不在这里一刀切；仍由 lowering 逐节点分类并在 plan 中显式列出。
    for _node in ep.graph.nodes:
        if _node.op != "placeholder":
            continue
        _meta = getattr(_node, "meta", None) or {}
        _val = _meta.get("val")
        if _val is not None and hasattr(_val, "shape"):
            _shape = tuple(_val.shape)
            if any(type(_d) is not int for _d in _shape):
                raise TorchExportError(
                    f"dynamic_shape_unsupported: 输入节点 {_node.name} 含符号/动态 shape {_shape}；"
                    "静态 IR 不支持 SymInt/dynamic_shapes，边界见 docs/zero_unsupported_boundaries.md"
                )

    from .vmap_batch import apply_vmap_batch_rewrite
    apply_vmap_batch_rewrite(ep)
    _annotate_inplace_mask(ep)
    user_inputs, params, weight_arrays, weight_stats = _collect_placeholders(ep, with_stats=True)
    tensor_shapes: dict[str, tuple] = {}
    tensor_dtypes: dict[str, str] = {}

    for node in ep.graph.nodes:
        if node.op == "placeholder":
            val = node.meta.get("val")
            if val is not None and hasattr(val, "shape"):
                try:
                    tensor_shapes[node.name] = _shape_of_node(node)
                except TorchExportError:
                    pass
                tensor_dtypes[node.name] = _dtype_name(val)
            continue
        if node.op == "call_function":
            try:
                tensor_shapes[node.name] = _shape_of_node(node)
            except TorchExportError:
                # 非张量输出（如 getitem）后续会 fallback
                pass
            val = node.meta.get("val")
            tensor_dtypes[node.name] = _dtype_name(val)

    # 消费关系 & 图输出
    consumers: dict[str, list[str]] = {}
    for node in ep.graph.nodes:
        if node.op != "call_function":
            continue
        refs = []
        _collect_tensor_args(node.args, refs)
        _collect_tensor_args(node.kwargs, refs)
        for ref in refs:
            consumers.setdefault(ref.name, []).append(node.name)

    graph_outputs: set[str] = set()
    for node in ep.graph.nodes:
        if node.op == "output":
            refs = []
            _collect_tensor_args(node.args, refs)
            graph_outputs.update(r.name for r in refs)
            break
    # 导出图里除用户输出外还挂着「属性/缓冲区改写」这类副产物（T5 把
    # `relative_position_bias` 缓存到 self 上，torch.export 就把它连同分桶链
    # 一起当输出带出来，T5 一次多了 10 个）。它们不参与推理结果，留着会变成
    # 一堆 Result 层（还带 i64 端口），vpux 直接编译失败。只保留 USER_OUTPUT。
    try:
        _user_out = {
            spec.arg.name
            for spec in ep.graph_signature.output_specs
            if str(getattr(spec, "kind", "")).endswith("USER_OUTPUT")
            and getattr(spec, "arg", None) is not None
        }
    except Exception:
        _user_out = set()
    if _user_out:
        graph_outputs &= _user_out

    # 死代码清理：transformers 5.x 的 Gemma2 等会把不用的滑窗掩码分支留在导出图里
    # （`and_2 → expand` 没有任何消费者也不在图输出），这些 bool 节点没法下沉、
    # 还会把整图切成 "npu/fallback/npu" 三段。纯函数式导出图里无消费者的
    # call_function 节点删掉不改变语义，迭代到不动点（连带上游死链）。
    dead: set[str] = set()
    while True:
        live_consumers: set[str] = set()
        for node in ep.graph.nodes:
            if node.op == "output" or node.name in dead:
                continue
            refs = []
            _collect_tensor_args(node.args, refs)
            _collect_tensor_args(node.kwargs, refs)
            live_consumers.update(r.name for r in refs)
        newly_dead = [
            node for node in ep.graph.nodes
            if node.op == "call_function" and node.name not in dead
            and node.name not in graph_outputs and node.name not in live_consumers
            and not (keep_effectful and _is_effectful_node(node))
        ]
        if not newly_dead:
            break
        for node in newly_dead:
            dead.add(node.name)
            ep.graph.erase_node(node)
    if dead:
        consumers = {}
        for node in ep.graph.nodes:
            if node.op != "call_function":
                continue
            refs = []
            _collect_tensor_args(node.args, refs)
            _collect_tensor_args(node.kwargs, refs)
            for ref in refs:
                consumers.setdefault(ref.name, []).append(node.name)

    by_name_all = {n.name: n for n in ep.graph.nodes}

    ignored_nodes = {
        n.name for n in ep.graph.nodes
        if n.op == "call_function" and str(n.target) in _ASSERT_OPS
    }
    absorbed = _absorbed_nodes(ep, consumers, graph_outputs)
    mask_nodes = _annotate_mask_nodes(ep, consumers, graph_outputs, tensor_dtypes)

    def _decide() -> list[tuple[Any, str, LoweredNode | None, str]]:
        out: list[tuple[Any, str, LoweredNode | None, str]] = []
        for node in ep.graph.nodes:
            if node.op != "call_function":
                continue
            if node.name in absorbed:
                continue  # 被下游 lowering 消化，不单独占节点
            try:
                low = lower_aten(node, weight_arrays)
            except LoweringDynamicOutput as exc:
                out.append((node, "fallback", None, f"dynamic_output_shape: {exc}"))
                continue
            except LoweringUnsupported as exc:
                out.append((node, "fallback", None, f"unsupported_lowering: {exc}"))
                continue
            unsupported: list[str] = []
            for i, op_spec in enumerate(low.ops):
                op = Op(
                    op_spec.ir_type,
                    node.name if i == 0 else op_spec.outputs[0],
                    op_spec.inputs,
                    op_spec.outputs,
                    op_spec.attrs,
                )
                try:
                    ok = bool(backend.supports(op))
                except Exception:
                    ok = False
                if not ok:
                    unsupported.append(op_spec.ir_type)
            if unsupported:
                out.append((node, "fallback", low,
                            f"unsupported_capability: IR {','.join(unsupported)} 未通过 NPU 能力表"))
            else:
                out.append((node, "npu", low, ""))
        return out

    decisions = _decide()
    if mask_nodes:
        # 数值掩码只有在「掩码节点和它的消费者都上了 NPU」时才自洽；
        # 任何一个掉回 PyTorch，bool 与 float16 的表示就对不上，必须撤销标记重切。
        kind = {node.name: k for node, k, _low, _why in decisions}
        # 注意：被吸收的消费者（`_assert_tensor_metadata` 之类的形状断言）不在 decisions 里，
        # 不能因此判定「掩码掉回 PyTorch」——否则掩码标记会被误撤（X18 的 ge 就踩这个）。
        bad = [
            m for m in mask_nodes
            if (by_name_all[m].op != "placeholder" and kind.get(m) != "npu")
            or any(kind.get(u) != "npu" and u not in absorbed for u in consumers.get(m, []))
        ]
        if bad:
            for m in bad:
                node = by_name_all[m]
                node.meta.pop("npux_mask_node", None)
                node.meta.pop("npux_mask_dtype", None)
                tensor_dtypes[m] = "bool"
            decisions = _decide()

    pruned_nodes: list[str] = []
    pruned_reasons: dict[str, str] = {}
    if cost_aware and decisions:
        idx = 0
        while idx < len(decisions):
            if decisions[idx][1] != "npu":
                idx += 1
                continue
            end = idx + 1
            while end < len(decisions) and decisions[end][1] == "npu":
                end += 1
            n_nodes = end - idx
            left_fb = idx > 0 and decisions[idx - 1][1] == "fallback"
            right_fb = end < len(decisions) and decisions[end][1] == "fallback"
            boundaries = int(left_fb) + int(right_fb)
            benefit = n_nodes * float(npu_saving_ms_per_node)
            cost = boundaries * float(boundary_cost_ms)
            if boundaries > 0 and benefit < cost:
                why = (
                    f"cost_model_pruned: {n_nodes} 节点估算收益 {benefit:.2f}ms "
                    f"< 边界代价 {cost:.2f}ms"
                )
                for k in range(idx, end):
                    node, _kind, low, _why = decisions[k]
                    decisions[k] = (node, "fallback", low, why)
                    pruned_nodes.append(node.name)
                    pruned_reasons[node.name] = why
            idx = end

    by_name = {n.name: n for n in ep.graph.nodes}

    def _split_is_virtual(nm: str) -> bool:
        node = by_name_all[nm]
        tgt = str(node.target)
        if tgt == "aten.max.dim":
            return True
        if tgt not in _SPLIT_TARGETS or not node.args:
            return False
        src = node.args[0]
        src_nm = getattr(src, "name", None)
        src_node = by_name_all.get(src_nm) if src_nm else None
        return (src_node is not None
                and str(src_node.target) in _SPLIT_VIRTUAL_PRODUCERS)

    segments: list[TorchSegment] = []
    i = 0
    while i < len(decisions):
        kind = decisions[i][1]
        j = i + 1
        while j < len(decisions) and decisions[j][1] == kind:
            j += 1
        group = decisions[i:j]
        if kind == "npu":
            seg = _build_npu_segment(len(segments), [(n, low) for n, _, low, _ in group],
                                     weight_arrays, tensor_shapes, tensor_dtypes,
                                     graph_outputs, consumers,
                                     ignored_nodes,
                                     {n for n in absorbed if _split_is_virtual(n)})
            segments.append(seg)
        else:
            node_names = [n.name for n, _, _, _ in group]
            group_nodes = [by_name[n] for n in node_names]
            fb_inputs, fb_outputs = _fallback_segment_io(
                group_nodes, graph_outputs, consumers
            )
            segments.append(TorchSegment(
                index=len(segments),
                kind="fallback",
                node_names=node_names,
                aten_targets=[str(n.target) for n, _, _, _ in group],
                inputs=fb_inputs,
                outputs=fb_outputs,
                fallback_reasons={n.name: why for n, _, _, why in group},
            ))
        i = j

    # 可外置权重 = 随 checkpoint 变化的 PARAMETER / BUFFER 占位符（字面量
    # CONSTANT_TENSOR 和非持久化 buffer 不算：它们是代码结构常量，换权重不变）。
    ext_ok: set[str] = set()
    try:
        for spec in ep.graph_signature.input_specs:
            kind = getattr(spec.kind, "name", str(spec.kind)).upper()
            if kind in ("PARAMETER", "BUFFER"):
                node = spec.arg
                nm = getattr(node, "name", str(node))
                if nm in weight_arrays:
                    ext_ok.add(nm)
    except Exception:
        ext_ok = set()
    weight_names = [n for n in params if n in ext_ok]

    return TorchExportPlan(
        segments=segments,
        user_inputs=user_inputs,
        parameter_names=list(params.keys()),
        tensor_shapes=tensor_shapes,
        tensor_dtypes=tensor_dtypes,
        pruned_nodes=pruned_nodes,
        pruned_reasons=pruned_reasons,
        weight_stats=weight_stats,
        weight_names=weight_names,
    )


def export_module_graph(module, example_inputs, name: str = "torch_export"):
    """把整张 ``torch.export`` 图转成一个 NPUX IR Graph（不切分）。

    覆盖 ``aten_lowering`` 注册表已实现的算子；遇到未适配算子抛
    ``TorchExportError``。供原先把整段 torch 模块导成单图的调用方（如
    diffusion 段编译）使用，不落盘、不经过外部图格式。
    """
    import torch

    if not isinstance(example_inputs, (tuple, list)):
        example_inputs = (example_inputs,)
    ep = torch.export.export(module, tuple(example_inputs))
    from .vmap_batch import apply_vmap_batch_rewrite
    apply_vmap_batch_rewrite(ep)
    user_inputs, _params, weight_arrays = _collect_placeholders(ep)
    gb = GraphBuilder(name)
    added_weights: set[str] = set()
    added_inputs: set[str] = set()
    produced_so_far: set[str] = set()
    shapes: dict[str, tuple] = {}
    dtypes: dict[str, str] = {}

    for node in ep.graph.nodes:
        if node.op == "placeholder":
            val = node.meta.get("val")
            shp = _shape_of_node(node) if val is not None else None
            dt = _dtype_name(val) if val is not None else "float32"
            if shp is not None:
                shapes[node.name] = shp
                dtypes[node.name] = dt
            if node.name in user_inputs:
                gb.add_input(node.name, shp or (1,), dt)
                added_inputs.add(node.name)
            continue
        if node.op != "call_function":
            continue
        val = node.meta.get("val")
        if val is None or not hasattr(val, "shape"):
            raise TorchExportError(f"节点 {node.name} 缺少 meta['val']")
        try:
            low = lower_aten(node, weight_arrays)
        except LoweringUnsupported as exc:
            raise TorchExportError(f"节点 {node.name} 无法 lowering: {exc}") from exc

        for op_spec in low.ops:
            for inp in op_spec.inputs:
                if inp in weight_arrays:
                    if inp not in added_weights:
                        gb.add_weight(inp, weight_arrays[inp])
                        added_weights.add(inp)
                elif inp in low.inline_weights:
                    if inp not in added_weights:
                        gb.add_weight(inp, low.inline_weights[inp])
                        added_weights.add(inp)
                elif inp in produced_so_far:
                    continue
                elif inp in shapes:
                    if inp not in added_inputs:
                        gb.add_input(inp, shapes[inp], dtypes.get(inp, "float32"))
                        added_inputs.add(inp)
                else:
                    raise TorchExportError(f"节点 {node.name} 的输入 {inp} 没有 shape")

        for op_spec in low.ops:
            for out_name in op_spec.outputs:
                shp = low.shapes.get(out_name) or shapes.get(out_name)
                if shp is None:
                    shp = _shape_of_node(node)
                dt = low.dtypes.get(out_name) or dtypes.get(out_name, "float32")
                shapes[out_name] = shp
                dtypes[out_name] = dt
                gb.set_shape(out_name, shp, dt)
                gb.add_op(op_spec.ir_type, op_spec.inputs, op_spec.outputs,
                          name=out_name, **op_spec.attrs)
                produced_so_far.add(out_name)

    out_node = next((n for n in ep.graph.nodes if n.op == "output"), None)
    if out_node is None:
        raise TorchExportError("exported graph 没有 output 节点")
    out_names: list[str] = []

    def _collect(v):
        if hasattr(v, "name") and not isinstance(v, (list, tuple, dict)):
            if v.name not in out_names:
                out_names.append(v.name)
        elif isinstance(v, (list, tuple)):
            for x in v:
                _collect(x)
        elif isinstance(v, dict):
            for x in v.values():
                _collect(x)

    _collect(out_node.args[0])
    if not out_names:
        raise TorchExportError("exported graph 的输出为空")
    for nm in out_names:
        if nm not in shapes:
            raise TorchExportError(f"输出 {nm} 没有 shape 信息")
        gb.add_output(nm, shapes[nm], dtypes.get(nm, "float32"))
    return gb.build()


def resolve_fallback_device(spec: str = "auto"):
    """解析回退设备：auto 优先 XPU，没有 XPU 时用 CPU。"""
    import torch

    if spec is None:
        spec = "auto"
    if isinstance(spec, torch.device):
        dev = spec
    elif str(spec).lower() == "auto":
        xpu = getattr(torch, "xpu", None)
        try:
            if xpu is not None and xpu.is_available():
                return torch.device("xpu")
        except Exception:
            pass
        return torch.device("cpu")
    else:
        dev = torch.device(spec)
    if dev.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            raise TorchExportError(
                "fallback_device=xpu，但当前 PyTorch 没有可用的 XPU（torch.xpu.is_available()=False）"
            )
    return dev


def _to_numpy(t) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return np.ascontiguousarray(t)
    if hasattr(t, "detach"):
        return np.ascontiguousarray(t.detach().cpu().numpy())
    return np.ascontiguousarray(np.asarray(t))


def _move_tensors(value, device, import_torch=True):
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device) if value.device != device else value
    if isinstance(value, tuple):
        return tuple(_move_tensors(v, device) for v in value)
    if isinstance(value, list):
        return [_move_tensors(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _move_tensors(v, device) for k, v in value.items()}
    return value


# 进程内编译缓存：key = 图结构 + 权重内容 + 输入 shape/dtype + 编译器选项。
# 缓存的是 blob 字节，不是已加载的 zeGraph；每次命中由 backend.load_blob()
# 重新加载出独立可执行对象，避免多个 runner close() 互相影响。
_COMPILE_CACHE: "OrderedDict[str, tuple[bytes, dict, list, list]]" = OrderedDict()
_COMPILE_CACHE_LIMIT = 32
# Z18：torch.export 会经 torch._dynamo.functional_export 注入全局
# ``__compiled_fn_<n>_<uuid>``，其闭包持有带完整参数的 GraphModule；删除
# ExportedProgram 后这些全局仍存在，SDXL 80 块逐块导出会永久滞留约 13GB
# 权重副本。这里在导出结束后按前后快照差异清掉本次新增的编译函数。
_EXPORT_GLOBAL_CLEANUP_LOCK = threading.Lock()


def _cleanup_dynamo_export_globals(before_keys):
    try:
        import torch._dynamo.functional_export as _fe
    except Exception:
        return
    try:
        for k in list(vars(_fe)):
            if k not in before_keys and k.startswith("__compiled_fn_"):
                try:
                    delattr(_fe, k)
                except Exception:
                    pass
    except Exception:
        pass

_EXT_WEIGHT_ALIGN = 64


def _external_weight_entries(specs):
    """按 backend.bind_external_weights 的同一对齐规则算出池内布局。"""
    entries = []
    off = 0
    for sp in specs:
        n = int(sp["nbytes"])
        entries.append({
            "name": sp["name"],
            "shape": tuple(int(d) for d in sp["shape"]),
            "dtype": str(sp["dtype"]),
            "nbytes": n,
            "offset": off,
        })
        off += (n + _EXT_WEIGHT_ALIGN - 1) // _EXT_WEIGHT_ALIGN * _EXT_WEIGHT_ALIGN
    return entries, off


def _as_numpy_weight(value):
    """把 torch.Tensor / numpy 数组统一成 numpy 数组（不改原对象）。"""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        try:
            return np.asarray(value.numpy())
        except Exception:
            return np.asarray(value.float().numpy())
    return np.asarray(value)


def _graph_signature(graph: Graph, dtype: str, external_weights=None) -> str:
    """图签名 = blob 缓存 key。

    ``external_weights`` 里的权重是外置 Parameter（运行期绑池）：blob 是裸权重
    模板，key 只含名字/形状/精度，不含权重内容——换任意 checkpoint 同拓扑都命中。
    其余权重（内联常量、非持久化 buffer）照旧把字节 hash 进去。
    """
    ext = set(external_weights or ())
    h = hashlib.sha256()
    h.update(f"dtype={dtype};".encode("utf-8"))
    h.update(f"env_dtype={os.environ.get('NPUX_COMPILE_DTYPE', '')};".encode("utf-8"))
    h.update(f"options={os.environ.get('NPUX_EXTRA_OPTIONS', '')};".encode("utf-8"))
    if ext:
        h.update(f"ext={sorted(ext)!r};".encode("utf-8"))
    for t in graph.inputs:
        h.update(f"in:{t.name}:{tuple(t.shape)}:{t.dtype};".encode("utf-8"))
    for t in graph.outputs:
        h.update(f"out:{t.name}:{tuple(t.shape)}:{t.dtype};".encode("utf-8"))
    for op in graph.ops:
        attrs = sorted(op.attrs.items())
        h.update(
            f"op:{op.type}:{op.name}:{list(op.inputs)}:{list(op.outputs)}:{attrs!r};".encode("utf-8")
        )
    for name in sorted(graph.weights):
        arr = np.ascontiguousarray(graph.weights[name])
        if name in ext:
            h.update(f"extw:{name}:{tuple(arr.shape)}:{arr.dtype};".encode("utf-8"))
            continue
        h.update(f"w:{name}:{tuple(arr.shape)}:{arr.dtype};".encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


# 落盘 blob 缓存（可选）：前端图（CLIP / VAE 等小模型）一次编译要几分钟，
# 重启进程后不想重编。默认关闭（测试里的编译计数断言依赖"冷启动必 miss"），
# 设环境变量 NPUX_FRONTEND_CACHE_DIR=<目录> 开启；目录 / NPUX_BLOB_CACHE=0 可关。
def _frontend_disk_cache_dir() -> str | None:
    if os.environ.get("NPUX_BLOB_CACHE", "1") in ("0", "false", "off"):
        return None
    d = os.environ.get("NPUX_FRONTEND_CACHE_DIR", "").strip()
    if not d:
        return None
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        return None
    return d


def _disk_cache_paths(disk_dir: str, key: str) -> tuple[str, str]:
    name = hashlib.sha256(key.encode("utf-8")).hexdigest()[:40]
    return (os.path.join(disk_dir, name + ".blob"), os.path.join(disk_dir, name + ".json"))


def _disk_cache_load(disk_dir: str, key: str):
    import json as _json

    blob_path, meta_path = _disk_cache_paths(disk_dir, key)
    try:
        if not (os.path.isfile(blob_path) and os.path.isfile(meta_path)):
            return None
        with open(meta_path, "r", encoding="utf-8") as f:
            info = _json.load(f)
        if info.get("key") != key:
            return None
        with open(blob_path, "rb") as f:
            blob = f.read()
        if len(blob) != int(info.get("blob_bytes", -1)):
            return None
        return blob, dict(info.get("meta") or {}), list(info["in_names"]), list(info["out_names"])
    except Exception:
        return None


def _disk_cache_save(disk_dir: str, key: str, entry) -> None:
    import json as _json

    blob, meta, in_names, out_names = entry
    blob_path, meta_path = _disk_cache_paths(disk_dir, key)
    try:
        tmp_blob = blob_path + f".tmp{os.getpid()}"
        tmp_meta = meta_path + f".tmp{os.getpid()}"
        with open(tmp_blob, "wb") as f:
            f.write(blob)
        info = {"key": key, "blob_bytes": len(blob), "meta": meta,
                "in_names": list(in_names), "out_names": list(out_names)}
        with open(tmp_meta, "w", encoding="utf-8") as f:
            _json.dump(info, f, ensure_ascii=False)
        os.replace(tmp_blob, blob_path)
        os.replace(tmp_meta, meta_path)
    except Exception:
        for p in (blob_path + f".tmp{os.getpid()}", meta_path + f".tmp{os.getpid()}"):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass


def _build_fallback_callable(seg: TorchSegment, nodes_by_name: dict[str, Any]):
    """把连续 fallback 节点组成一个 FX GraphModule（单次调用代替逐节点调度）。

    返回 ``(graph_module, external_input_names)``；若 FX codegen 无法处理某个
    target（例如动态形状节点），调用方会退回逐节点执行。
    """
    import torch
    from torch.fx import Graph, GraphModule, Node

    names = list(seg.node_names)
    seg_set = set(names)
    external: list[str] = []
    for nm in names:
        node = nodes_by_name[nm]
        refs = []
        _collect_tensor_args(node.args, refs)
        _collect_tensor_args(node.kwargs, refs)
        for ref in refs:
            if ref.name not in seg_set and ref.name in nodes_by_name and ref.name not in external:
                external.append(ref.name)

    g = Graph()
    proxies = [g.placeholder(f"arg{i}") for i in range(len(external))]
    mapping: dict[str, Any] = {nm: proxies[i] for i, nm in enumerate(external)}

    def conv(v):
        if isinstance(v, Node):
            if v.name not in mapping:
                raise TorchExportError(f"fallback 段缺少输入 {v.name}")
            return mapping[v.name]
        if isinstance(v, tuple):
            return tuple(conv(x) for x in v)
        if isinstance(v, list):
            return [conv(x) for x in v]
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        return v

    for nm in names:
        node = nodes_by_name[nm]
        out = g.call_function(node.target, conv(node.args), conv(node.kwargs))
        mapping[nm] = out
    outs = [mapping[nm] for nm in names]
    g.output(outs[0] if len(outs) == 1 else tuple(outs))
    gm = GraphModule(torch.nn.Module(), g)
    return gm, external


class _BoundaryStager:
    """NPU 段边界 host staging：XPU 用 pinned host buffer，CPU 直接零拷贝视图。"""

    def __init__(self, device):
        import torch

        self.device = device
        self._pools: dict[tuple, Any] = {}
        self._use_pinned = getattr(device, "type", "") != "cpu"
        self.peak_bytes = 0

    def _buffer(self, shape, dtype):
        import torch

        key = (tuple(shape), dtype)
        buf = self._pools.get(key)
        if buf is not None:
            return buf
        try:
            if self._use_pinned:
                buf = torch.empty(shape, dtype=dtype, pin_memory=True)
            else:
                buf = torch.empty(shape, dtype=dtype)
        except Exception:
            self._use_pinned = False
            buf = torch.empty(shape, dtype=dtype)
        if len(self._pools) >= 64:
            self._pools.clear()
        self._pools[key] = buf
        self.peak_bytes += int(buf.numel()) * int(buf.element_size())
        return buf

    def to_host_numpy(self, tensor) -> tuple[np.ndarray, bool]:
        import torch

        if not isinstance(tensor, torch.Tensor):
            return np.ascontiguousarray(np.asarray(tensor)), False
        t = tensor.detach()
        if t.dtype == torch.bfloat16:
            # 静态 IR 不承载 bf16 存储；边界按 f32 数值输入（Z29 已把图提升为 f32）。
            t = t.to(torch.float32)
        if t.device.type == "cpu" and t.is_contiguous():
            return t.numpy(), False
        try:
            buf = self._buffer(tuple(t.shape), t.dtype)
            buf.copy_(t, non_blocking=False)
            return buf.numpy(), True
        except Exception:
            return np.ascontiguousarray(t.cpu().numpy()), False

    def from_host_numpy(self, arr: np.ndarray) -> tuple[Any, bool]:
        import torch

        if getattr(self.device, "type", "cpu") == "cpu":
            return torch.from_numpy(np.array(arr, copy=True)), False
        src = torch.from_numpy(np.ascontiguousarray(arr))
        try:
            buf = self._buffer(tuple(src.shape), src.dtype)
            buf.copy_(src)
            # copy=True 保证返回的张量与复用 staging buffer 不共享存储。
            return buf.to(self.device, copy=True), True
        except Exception:
            return src.clone().to(self.device), False

    def clear(self):
        self._pools.clear()


def _flatten_user_inputs(inputs, expected_n: int) -> list:
    """按 torch.export 的 USER_INPUT 顺序展开位置参数（支持 tuple/list/dict pytree）。"""
    flat = list(inputs)
    try:
        from torch.utils._pytree import tree_flatten

        leaves, _spec = tree_flatten(tuple(inputs))
        if len(leaves) == expected_n:
            flat = list(leaves)
    except Exception:
        pass
    return flat


def _input_signature(flat_inputs) -> tuple | None:
    import torch

    sig = []
    for val in flat_inputs:
        try:
            t = val if isinstance(val, torch.Tensor) else torch.as_tensor(val)
        except Exception:
            return None
        sig.append((tuple(int(d) for d in t.shape), str(t.dtype).split(".")[-1]))
    return tuple(sig)


def _find_control_flow_target(ep) -> str | None:
    """检测 torch.export 产出的 higher-order/控制流节点。"""
    for node in ep.graph.nodes:
        if node.op != "call_function":
            continue
        target = str(getattr(node, "target", ""))
        low = target.lower()
        target_type = type(getattr(node, "target", None))
        target_module = getattr(target_type, "__module__", "") or ""
        target_name = str(getattr(node.target, "_name", "") or "")
        if (
            "higher_order" in low
            or "while_loop" in low
            or "torch.cond" in low
            or low == "cond"
            or low.endswith(".cond")
            or "scan_impl" in low
            or "higher_order_ops" in target_module
            or target_name in ("cond", "while_loop", "scan", "map")
        ):
            return target_name or target
    return None


def _inline_grad_enabled_hops(ep) -> int:
    """把 `wrap_with_set_grad_enabled` higher-order 节点内联回主图（X21）。

    transformers 5.x 给 Llama / Qwen2 等模型的 `forward` 加了 `@torch.no_grad()`，
    torch.export 会把它捕成 `wrap_with_set_grad_enabled(enable, submod, *operands)` 的
    higher-order 节点，`_find_control_flow_target` 随后判成控制流，整图退回 PyTorch。
    NPUX 只做推理，grad 开关本来就无关：子图语义就是「用同样输入算同样输出」，
    直接把子图节点拷进主图、把 getitem 用户接到对应输出即可。

    返回内联掉的 HOP 节点数；形状不符合预期时跳过该节点（留给控制流检测走老的回退路径）。
    """
    import operator

    import torch.fx as fx

    graph = ep.graph
    gm = graph.owning_module
    mapping: dict = {}
    inlined = 0
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if getattr(node.target, "__name__", "") != "wrap_with_set_grad_enabled":
            continue
        try:
            sub_node = node.args[1]
            if not (isinstance(sub_node, fx.Node) and sub_node.op == "get_attr"):
                continue
            sub_gm = getattr(gm, str(sub_node.target), None)
            if not isinstance(sub_gm, fx.GraphModule):
                continue
            operands = list(node.args[2:])
            placeholders = [n for n in sub_gm.graph.nodes if n.op == "placeholder"]
            if len(placeholders) != len(operands):
                continue
            env: dict = dict(zip(placeholders, operands))
            outs = None
            for sn in list(sub_gm.graph.nodes):
                if sn.op == "placeholder":
                    continue
                if sn.op == "output":
                    oa = sn.args[0]
                    if isinstance(oa, tuple):
                        outs = tuple(env[x] if isinstance(x, fx.Node) and x in env else x for x in oa)
                    else:
                        outs = (env.get(oa, oa),)
                    continue
                if sn.op == "get_attr":
                    # 子图引用常量属性：把值挂到主模块上，再拿新名字
                    if not hasattr(gm, str(sn.target)):
                        setattr(gm, str(sn.target), getattr(sub_gm, str(sn.target)))
                    with graph.inserting_before(node):
                        nn = graph.create_node("get_attr", sn.target, name=sn.name)
                    nn.meta = dict(sn.meta)
                    env[sn] = nn
                    continue
                args, kwargs = fx.node.map_arg(
                    (sn.args, sn.kwargs),
                    lambda a: env[a] if isinstance(a, fx.Node) and a in env else a,
                )
                with graph.inserting_before(node):
                    nn = graph.create_node(sn.op, sn.target, args, kwargs, name=sn.name)
                nn.meta = dict(sn.meta)
                env[sn] = nn
            if outs is None:
                continue
            for u in list(node.users):
                if (
                    u.op == "call_function"
                    and u.target is operator.getitem
                    and isinstance(u.args[1], int)
                ):
                    new = outs[u.args[1]]
                    mapping[u] = new
                    u.replace_all_uses_with(new)
                    graph.erase_node(u)
                elif len(outs) == 1:
                    mapping[u] = outs[0]
                    u.replace_all_uses_with(outs[0])
                    graph.erase_node(u)
            if node.users:
                continue  # 有接不上的用户（例如整 tuple 被当参数传），保留原节点
            graph.erase_node(node)
            if not sub_node.users:
                graph.erase_node(sub_node)
            if hasattr(gm, str(sub_node.target)):
                try:
                    gm.delete_submodule(str(sub_node.target))
                except Exception:
                    pass
            inlined += 1
        except Exception:
            continue
    if mapping:
        try:
            sig = ep.graph_signature
            by_name = {
                getattr(k, "name", None): v
                for k, v in mapping.items()
                if getattr(k, "name", None)
            }
            for spec in getattr(sig, "output_specs", []) or []:
                arg = getattr(spec, "arg", None)
                if isinstance(arg, fx.Node) and arg in mapping:
                    spec.arg = mapping[arg]
                    continue
                # Torch 2.14 的 output_specs.arg 是 TensorArgument(name=...) 包装，
                # 不是 fx.Node；按名字把旧的 getitem 映射到内联出的新节点，
                # 否则 DCE 认不出图输出，会尝试 erase 仍被 output 使用的节点
                # （Reformer 导出期的 dropout_11 错误）。
                nm = getattr(arg, "name", None)
                if nm and nm in by_name:
                    new_node = by_name[nm]
                    new_name = getattr(new_node, "name", nm)
                    if hasattr(arg, "name"):
                        try:
                            arg.name = new_name
                            continue
                        except Exception:
                            pass
                    try:
                        spec.arg = type(arg)(name=new_name)
                    except Exception:
                        pass
        except Exception:
            pass
    return inlined


@contextmanager
def _force_no_vmap_masks():
    """导出期临时关掉 transformers 掩码构造里的 ``torch.vmap``（X22）。

    transformers 5.x 的 ``create_causal_mask`` 在收到 ``and_mask_function`` /
    ``or_mask_function`` 时（Falcon 无条件传了常量 True）走 ``torch.vmap`` 分支，
    导出图会留下 ``_add_batch_dim`` / ``_remove_batch_dim`` / ``lazy_load_decompositions``
    等 functorch 节点——既不是 ATen 也算不了静态掩码。推理是静态 shape，掩码函数
    在非 vmap 分支按广播语义同样成立（Falcon 实测与 eager 逐位一致）。

    只改导出这一次调用期间的内存字典，``finally`` 里原样还原；transformers 没装
    或接口变了就静默跳过，不引入硬依赖。
    """
    try:
        from transformers import masking_utils as _mu
    except Exception:
        yield False
        return
    table = getattr(_mu, "ALL_MASK_ATTENTION_FUNCTIONS", None)
    if not hasattr(table, "items"):
        yield False
        return
    try:
        saved = dict(table.items())
    except Exception:
        yield False
        return

    def _wrap(fn):
        def _no_vmap(*args, **kwargs):
            kwargs["use_vmap"] = False
            return fn(*args, **kwargs)

        return _no_vmap

    try:
        for k, fn in saved.items():
            if callable(fn):
                table[k] = _wrap(fn)
        yield True
    finally:
        try:
            table.clear()
            table.update(saved)
        except Exception:
            pass


class TorchExportRunner:
    """编译并执行一张 ``torch.export`` 图：NPU 段走 NPUX，其余走 PyTorch。

    X2 起提供：
    - 参数/缓冲构造时一次性搬到 fallback 设备；
    - fallback 整段打包成 FX GraphModule 执行（失败可逐节点回退）；
    - NPU 边界 pinned host staging，并在 ``last_trace``/``summary()`` 记录耗时；
    - 成本感知剪枝（小 NPU 孤岛并回 fallback）；
    - 进程内 blob 缓存与编译失败自动全 fallback 降级（``strict=True`` 抛出）。
    """

    def __init__(
        self,
        ep,
        *,
        backend=None,
        fallback_device: str = "auto",
        dtype: str = "float32",
        compile_now: bool = False,
        strict: bool = False,
        cost_aware: bool = True,
        npu_saving_ms_per_node: float = 0.5,
        boundary_cost_ms: float = 0.5,
        allow_training: bool = False,
        compile_cache: bool = True,
        module=None,
        module_inputs=None,
        bucketing: bool = True,
        max_bucket_elems: int = 1_000_000,
        max_buckets: int = 8,
        keep_effectful: bool = False,
        external_weights: bool = False,
        zero_compile: bool = False,
        zero_kernel_dir=None,
        owns_backend: bool | None = None,
    ):
        import torch  # noqa: F401  （确保有 torch 才允许构造）

        self.ep = ep
        self.zero_compile = bool(zero_compile)
        self.zero_kernel_dir = zero_kernel_dir
        self._owns_backend = (backend is None) if owns_backend is None else bool(owns_backend)
        if backend is None:
            if self.zero_compile:
                from ..zero_runtime import ZeroCompileBackend
                backend = ZeroCompileBackend(kernel_dir=zero_kernel_dir)
            else:
                from ..backends.npu import NpuBackend
                backend = NpuBackend()
        self.backend = backend
        self._zero_coverage: dict[int, dict] = {}
        self._zero_fallback_segments: set[int] = set()
        self._zero_fallback_reasons: dict[int, str] = {}
        self.zero_segments = 0
        self.strict = bool(strict)
        self.dtype = dtype
        self.compile_cache = bool(compile_cache)
        # external_weights=True：PARAMETER/BUFFER 权重从编译期 Const 改成图 Parameter，
        # 裸权重模板 blob 按拓扑缓存，运行期绑到 host DRAM 池 → 换任意权重免重编。
        self.external_weights = bool(external_weights)
        self._weight_pools: dict[int, Any] = {}
        self._ext_weight_meta: dict[int, dict] = {}
        self._weight_lock = threading.RLock()
        self.external_weight_bytes = 0
        self.external_refill_count = 0
        self.last_external_refill = None
        self.allow_training = bool(allow_training)
        self._cost_aware = bool(cost_aware)
        self._npu_saving_ms_per_node = float(npu_saving_ms_per_node)
        self._boundary_cost_ms = float(boundary_cost_ms)
        self._module = module
        self._bucketing = bool(bucketing) and module is not None
        self.max_bucket_elems = int(max_bucket_elems)
        self.max_buckets = int(max_buckets)
        self._buckets: "OrderedDict[tuple, dict]" = OrderedDict()
        self.bucket_hits = 0
        self.bucket_misses = 0
        self.bucket_eager_fallbacks = 0
        self.active_bucket = None
        self._active_runner = None
        self._eager_module = None
        self._module_inputs = tuple(module_inputs) if module_inputs is not None else None
        # 必须在 torch.xpu 初始化之前先把 Level Zero 的 NPU runtime 建起来：
        # torch.xpu 可能以 GPU-only 方式初始化 ze_loader，之后再调 zeInit 不会再
        # 枚举 NPU driver。先 zeInit(0) 建好 NPU runtime 后，XPU 可正常共存。
        try:
            self._npu_ready = bool(self.backend.available())
        except Exception:
            self._npu_ready = False
        self.plan = partition_exported(
            ep,
            backend=self.backend,
            cost_aware=False if self.zero_compile else cost_aware,
            npu_saving_ms_per_node=npu_saving_ms_per_node,
            boundary_cost_ms=boundary_cost_ms,
            keep_effectful=keep_effectful,
        )
        self._ext_weight_names: dict[int, list[str]] = {}
        if self.external_weights:
            pset = set(self.plan.weight_names)
            for _seg in self.plan.npu_segments:
                if _seg.graph is not None:
                    _names = sorted(pset & set(_seg.graph.weights))
                    if _names:
                        self._ext_weight_names[_seg.index] = _names
        self.device = resolve_fallback_device(fallback_device)
        self.compiled: dict[int, Any] = {}
        self.compile_ms: dict[int, float] = {}
        self.blob_bytes: dict[int, int | None] = {}
        self.compile_errors: dict[int, str] = {}
        self.compile_cache_keys: dict[int, str] = {}
        self.compile_cache_hits = 0
        self.compile_cache_misses = 0
        self.compile_disk_hits = 0
        self.degraded = False
        self.degrade_reason: str | None = None
        self._fallback_all = False
        self.last_trace: list[dict] = []
        self.last_total_ms: float | None = None
        self.last_boundary_ms: float | None = None
        # torch.export(strict=False) 会把模型的 non-persistent buffer 提升成 USER_INPUT
        # （图里是 `b_xxx` 占位符），而 forward 并不接收它。这里按名字把 buffer 认回来，
        # 当成"常量输入"喂进去，否则段会报「缺少输入 b_xxx」。
        self._buffer_inputs: dict[str, Any] = {}
        if self._module is not None:
            try:
                provided = len(_flatten_user_inputs(self._module_inputs or (), len(self.plan.user_inputs)))
            except Exception:
                provided = 0
            named = {}
            for bn, bt in self._module.named_buffers():
                named[bn] = bt
                named["b_" + bn] = bt
            # buffer 占位符和图输入不一定同序（常见是 b_mask 排在 x 前面），所以按名字认，
            # 认完之后用「用户实参个数 + buffer 个数 == 图输入个数」校验一次。
            cand = {n: named[n] for n in self.plan.user_inputs
                    if n in named or (n.startswith("b_") and n[2:] in named)}
            if len(self.plan.user_inputs) - len(cand) == provided:
                self._buffer_inputs = cand

        if self._module_inputs is not None:
            flat0 = list(_flatten_user_inputs(self._module_inputs, len(self.plan.user_inputs)))
            if self._buffer_inputs:
                it = iter(flat0)
                rebuilt0 = [self._buffer_inputs[n] if n in self._buffer_inputs else next(it, None)
                            for n in self.plan.user_inputs]
                if all(v is not None for v in rebuilt0):
                    flat0 = rebuilt0
            self._base_signature = _input_signature(flat0)
        else:
            sig0 = []
            for name in self.plan.user_inputs:
                shp = self.plan.tensor_shapes.get(name)
                if shp is None:
                    sig0 = None
                    break
                sig0.append((tuple(shp), self.plan.tensor_dtypes.get(name, "float32")))
            self._base_signature = tuple(sig0) if sig0 is not None else None

        self._nodes_by_name = {n.name: n for n in ep.graph.nodes}
        self._fallback_gms: dict[int, tuple[Any, list[str]] | None] = {}
        for seg in self.plan.segments:
            if seg.kind == "fallback":
                try:
                    self._fallback_gms[seg.index] = _build_fallback_callable(
                        seg, self._nodes_by_name
                    )
                except Exception:
                    self._fallback_gms[seg.index] = None
        self._stager = _BoundaryStager(self.device)

        user_inputs, params, _weight_arrays, weight_stats = _collect_placeholders(ep, with_stats=True)
        self.weight_stats = dict(weight_stats)
        self.weight_copy_bytes_released = 0
        self._weights_released = False
        self._params = params
        # 回退权重只在构造时搬一次：之前每轮 run 都把 state_dict 重新搬到 XPU/CPU。
        self._params_on_device: dict[str, Any] = {}
        t_param = perf_counter()
        for name, t in params.items():
            tt = t.detach() if getattr(t, "requires_grad", False) else t
            try:
                self._params_on_device[name] = _move_tensors(tt, self.device)
            except Exception:
                self._params_on_device[name] = tt
        self.param_copy_ms = (perf_counter() - t_param) * 1000.0
        self.param_bytes_on_device = sum(
            int(t.numel()) * int(t.element_size())
            for t in self._params_on_device.values()
            if hasattr(t, "numel")
        )
        self.param_moves_per_run = 0
        if compile_now:
            self.compile()

    @classmethod
    def from_module(cls, module, example_inputs, **kwargs):
        import torch

        if getattr(module, "training", False) and not kwargs.get("allow_training", False):
            raise TorchExportError(
                "模型处于训练态（module.training=True）；TorchExportRunner 只支持推理，"
                "请先调用 model.eval()（并建议在 torch.no_grad() 下运行），"
                "或显式传 allow_training=True 走纯 PyTorch fallback。"
            )
        if not isinstance(example_inputs, (tuple, list)):
            example_inputs = (example_inputs,)
        example_inputs = tuple(example_inputs)
        backend = kwargs.get("backend")
        if backend is None:
            if kwargs.get("zero_compile"):
                from ..zero_runtime import ZeroCompileBackend
                backend = ZeroCompileBackend(kernel_dir=kwargs.get("zero_kernel_dir"))
            else:
                from ..backends.npu import NpuBackend
                backend = NpuBackend()
            kwargs["backend"] = backend
            # 内部创建的 backend 由 runner.close() 负责释放；显式传入的归调用方管理。
            kwargs["owns_backend"] = True
        # 先 zeInit(0) 建好 NPU runtime 再 export：torch.export 内部可能先碰
        # XPU/ze_loader，一旦以 GPU-only 初始化，NPU driver 之后就不再可见。
        try:
            backend.available()
        except Exception:
            pass
        strict = bool(kwargs.get("strict", False))
        dynamic_shapes = kwargs.pop("dynamic_shapes", None)
        ep = None
        export_err = None
        with _EXPORT_GLOBAL_CLEANUP_LOCK:
            try:
                import torch._dynamo.functional_export as _fe
                _before_globals = set(vars(_fe))
            except Exception:
                _before_globals = None
            try:
                with _force_no_vmap_masks(), _adaptive_gated_delta_chunk(module):
                    for export_strict in (True, False):
                        try:
                            export_kwargs = {"strict": export_strict}
                            if dynamic_shapes is not None:
                                export_kwargs["dynamic_shapes"] = dynamic_shapes
                            ep = torch.export.export(module, example_inputs, **export_kwargs)
                            break
                        except Exception as exc:
                            export_err = exc
                            if strict:
                                break
            finally:
                if _before_globals is not None:
                    _cleanup_dynamo_export_globals(_before_globals)
        if ep is None:
            raw = f"torch.export 失败: {type(export_err).__name__}: {export_err}"
            err_text = f"{type(export_err).__name__}: {export_err}".lower()
            guard_on_data = (
                "guardondatadependentsymnode" in err_text
                or "could not guard on data-dependent" in err_text
            )
            # 数据依赖「输出尺寸」算子（nonzero/unique/masked_select/bincount/动态长度
            # repeat_interleave）会留下 size-like 未绑定符号 u0；而普通数据依赖分支
            # （if x.sum() > 0）是「Size-like symbols: none」的控制流 guard，仍归 export_failed。
            size_like = ("size-like symbols:" in err_text
                         and "size-like symbols: none" not in err_text)
            if guard_on_data and size_like:
                msg = (
                    "dynamic_output: 数据依赖动态输出（如 nonzero/unique/动态长度 repeat_interleave）"
                    "无法表达为静态 NPU IR，边界见 docs/zero_unsupported_boundaries.md；" + raw
                )
                if strict:
                    raise TorchExportError(msg) from export_err
                return cls._make_eager_runner(
                    module, example_inputs, kwargs, reason=msg
                )
            if strict:
                raise TorchExportError(raw) from export_err
            return cls._make_eager_runner(
                module, example_inputs, kwargs, reason=f"export_failed: {raw}"
            )
        # @torch.no_grad() / with torch.no_grad() 会被导出成 wrap_with_set_grad_enabled
        # higher-order 节点；推理场景 grad 开关无意义，先内联回普通 ATen 图，再做控制流检测。
        try:
            _inline_grad_enabled_hops(ep)
        except Exception:
            pass
        # X28：DeepSeek-V2 等模型的复数 RoPE（polar/view_as_complex/复数 mul/
        # view_as_real）在 NPU IR 上无复数 dtype，导出后立刻改写成实数 sin/cos 对。
        try:
            from .complex_rope import apply_complex_rope_rewrite
            apply_complex_rope_rewrite(ep)
        except Exception:
            pass
        # X39：FNet 的 fft_fftn(x, dim=(1,2)).real 改写成实数 DFT 矩阵乘。
        try:
            from .fnet_fourier import apply_fnet_fourier_rewrite
            apply_fnet_fourier_rewrite(ep)
        except Exception:
            pass
        # Z29：rfft/irfft/stft + real/imag/view_as_real 等复数链改写成实数 DFT 矩阵乘。
        try:
            from .complex_fft import apply_complex_fft_rewrite
            apply_complex_fft_rewrite(ep)
        except Exception:
            pass
        # X37：Rwkv 首次 eval 前向会给权重写 div_(1)（_rescale_layers 的 2^0 因子），
        # 折叠恒等原地写，否则 linear 的权重不是 lifted parameter 会回退。
        try:
            _fold_identity_inplace_param_ops(ep)
        except Exception:
            pass
        # X42：CTRL 等架构用 np.sqrt(d_model) 产生 float64 标量常量链
        # （to(float64) → sqrt → mul_/div），vpux 不承载 f64，降成 f32 标量。
        try:
            _downgrade_scalar_f64_ops(ep)
        except Exception:
            pass
        # Z24：aten.lstm.input / aten.gru.input 通用时间步分解到现有 ATen/IR 算子。
        try:
            from .rnn_decomp import apply_rnn_decomposition
            ep = apply_rnn_decomposition(ep)
        except Exception:
            pass
        # X32：Qwen3-Next GatedDeltaNet 等导出图会对视图做 copy_ 原地写
        # （`attn[..., i, :i] = row`、`core_attn_out[:, :, i] = ...`）。这些 copy_
        # 没有 FX 数据流消费者，后续死代码清理会误删并丢掉整个分支；先借 torch 的
        # 导出功能化（空 decomp 表，不做额外 ATen 分解）把它们改写成 slice_scatter /
        # select_scatter / copy 纯 SSA 图。
        # 只在 GatedDeltaNet 图上做功能化：其他架构（如 Qwen3.5-MoE 的
        # full_attention 层）的 cache copy_ 是死写，功能化后反而改变图形态并
        # 触发 VPUX 编译器崩溃；保留这些图原有的死代码清理路径。
        if ((_has_gated_delta_module(module) and _has_view_inplace_copy(ep))
                or _has_live_view_inplace_copy(ep)):
            try:
                ep = ep.run_decompositions(decomp_table={})
            except Exception:
                pass
        # Z29：直接 bf16 输入/权重边界提升到 f32 计算，输出再还原 bf16。
        try:
            from .bf16_boundary import apply_bf16_boundary_promotion
            apply_bf16_boundary_promotion(ep)
        except Exception:
            pass
        cf_target = _find_control_flow_target(ep)
        if cf_target is not None:
            msg = f"exported 图含控制流/higher-order 节点 {cf_target}，整体走 PyTorch fallback"
            if strict:
                raise TorchExportError(msg)
            return cls._make_eager_runner(
                module, example_inputs, kwargs, reason=f"control_flow: {cf_target}"
            )
        kwargs = dict(kwargs)
        kwargs["module"] = module
        kwargs["module_inputs"] = example_inputs
        kwargs["keep_effectful"] = _has_gated_delta_module(module)
        try:
            return cls(ep, **kwargs)
        except TorchExportError as exc:
            if str(exc).startswith("dynamic_shape_unsupported:"):
                if strict:
                    raise
                return cls._make_eager_runner(
                    module, example_inputs, kwargs, reason=str(exc)
                )
            raise

    @classmethod
    def _make_eager_runner(cls, module, example_inputs, kwargs, reason: str):
        """torch.export 失败或图含控制流时，返回稳定的纯 PyTorch fallback 包装器。"""
        import torch

        self = cls.__new__(cls)
        self.ep = None
        self.zero_compile = bool(kwargs.get("zero_compile", False))
        self.zero_kernel_dir = kwargs.get("zero_kernel_dir")
        self._owns_backend = bool(kwargs.get("owns_backend", False)) or kwargs.get("backend") is None
        if kwargs.get("backend") is not None:
            self.backend = kwargs["backend"]
        elif self.zero_compile:
            from ..zero_runtime import ZeroCompileBackend
            self.backend = ZeroCompileBackend(kernel_dir=self.zero_kernel_dir)
        else:
            from ..backends.npu import NpuBackend
            self.backend = NpuBackend()
        self._zero_coverage = {}
        self._zero_fallback_segments = set()
        self._zero_fallback_reasons = {}
        self.zero_segments = 0
        self.strict = bool(kwargs.get("strict", False))
        self.dtype = kwargs.get("dtype", "float32")
        self.compile_cache = bool(kwargs.get("compile_cache", True))
        self.allow_training = bool(kwargs.get("allow_training", False))
        self.external_weights = bool(kwargs.get("external_weights", False))
        self._weight_pools = {}
        self._ext_weight_meta = {}
        self._ext_weight_names = {}
        self._weight_lock = threading.RLock()
        self.external_weight_bytes = 0
        self.external_refill_count = 0
        self.last_external_refill = None
        self._cost_aware = bool(kwargs.get("cost_aware", True))
        self._npu_saving_ms_per_node = 0.5
        self._boundary_cost_ms = 0.5
        self._module = module
        self._module_inputs = tuple(example_inputs)
        self._bucketing = False
        self.max_bucket_elems = 0
        self.max_buckets = 0
        self._buckets = OrderedDict()
        self.bucket_hits = 0
        self.bucket_misses = 0
        self.bucket_eager_fallbacks = 0
        self.active_bucket = None
        self._active_runner = None
        self._eager_module = module
        try:
            self._npu_ready = bool(self.backend.available())
        except Exception:
            self._npu_ready = False
        self.plan = TorchExportPlan(
            segments=[], user_inputs=[], parameter_names=[],
            tensor_shapes={}, tensor_dtypes={}, weight_stats={},
        )
        self.device = resolve_fallback_device(kwargs.get("fallback_device", "auto"))
        self.compiled = {}
        self.compile_ms = {}
        self.blob_bytes = {}
        self.compile_errors = {}
        self.compile_cache_keys = {}
        self.compile_cache_hits = 0
        self.compile_cache_misses = 0
        self.compile_disk_hits = 0
        self.degraded = True
        self.degrade_reason = reason
        self._fallback_all = True
        self.last_trace = []
        self.last_total_ms = None
        self.last_boundary_ms = None
        self._base_signature = None
        self._nodes_by_name = {}
        self._fallback_gms = {}
        self._stager = _BoundaryStager(self.device)
        self._params = {}
        self._params_on_device = {}
        self.param_copy_ms = 0.0
        self.param_bytes_on_device = 0
        self.param_moves_per_run = 0
        self.weight_stats = {
            "weight_total_bytes": 0, "weight_view_bytes": 0,
            "weight_copy_bytes": 0, "view_weight_names": [],
            "copied_weight_names": [], "unsupported_weight_dtypes": {},
        }
        self.weight_copy_bytes_released = 0
        self._weights_released = True
        self.last_grad_enabled_at_entry = None
        return self

    def _run_eager_fallback(self, inputs, reason: str):
        """纯 PyTorch 执行（控制流/export 失败/超桶 shape）。"""
        import torch

        mod = self._eager_module if self._eager_module is not None else self._module
        t0 = perf_counter()
        with torch.no_grad():
            out = mod(*inputs)
        out = _move_tensors(out, self.device)
        ms = (perf_counter() - t0) * 1000.0
        self.last_trace = [{
            "kind": "fallback",
            "segment": 0,
            "nodes": [],
            "device": str(self.device),
            "ms": ms,
            "reason": reason,
        }]
        self.last_total_ms = ms
        self.last_boundary_ms = 0.0
        return out

    def _run_bucket_eager_fallback(self, inputs, reason: str):
        self.bucket_eager_fallbacks += 1
        self._active_runner = None
        return self._run_eager_fallback(inputs, reason)

    def _within_bucket(self, flat, sig) -> bool:
        if sig is None:
            return False
        total = 0
        for shape, _dt in sig:
            n = 1
            for d in shape:
                n *= int(d)
            total += n
        return total <= self.max_bucket_elems

    def _run_bucket(self, inputs, flat, sig):
        """按输入 shape/dtype 分桶：首次 export+compile，之后直接命中缓存。"""
        import torch

        entry = self._buckets.get(sig)
        if entry is not None:
            self._buckets.move_to_end(sig)
            self.bucket_hits += 1
        else:
            self.bucket_misses += 1
            ep2 = None
            err = None
            for export_strict in (True, False):
                try:
                    ep2 = torch.export.export(self._module, tuple(inputs), strict=export_strict)
                    break
                except Exception as exc:
                    err = exc
            if ep2 is None:
                entry = {
                    "kind": "eager",
                    "reason": f"bucket_export_failed: {type(err).__name__}: {err}",
                }
            else:
                cf_target = _find_control_flow_target(ep2)
                if cf_target is not None:
                    entry = {"kind": "eager", "reason": f"control_flow: {cf_target}"}
                else:
                    try:
                        child = TorchExportRunner(
                            ep2,
                            backend=self.backend,
                            fallback_device=str(self.device),
                            dtype=self.dtype,
                            strict=False,
                            cost_aware=self._cost_aware,
                            npu_saving_ms_per_node=self._npu_saving_ms_per_node,
                            boundary_cost_ms=self._boundary_cost_ms,
                            allow_training=self.allow_training,
                            compile_cache=self.compile_cache,
                            bucketing=False,
                            external_weights=self.external_weights,
                            zero_compile=getattr(self, "zero_compile", False),
                            zero_kernel_dir=getattr(self, "zero_kernel_dir", None),
                        )
                        child.compile()
                        entry = {"kind": "runner", "runner": child}
                    except Exception as exc:
                        entry = {
                            "kind": "eager",
                            "reason": f"bucket_build_failed: {type(exc).__name__}: {exc}",
                        }
            if len(self._buckets) >= max(1, self.max_buckets):
                _old_sig, old = next(iter(self._buckets.items()))
                if old.get("runner") is not None:
                    try:
                        old["runner"].close()
                    except Exception:
                        pass
                self._buckets.pop(_old_sig, None)
            self._buckets[sig] = entry
        self.active_bucket = sig
        if entry["kind"] == "runner":
            child = entry["runner"]
            out = child.run(*inputs)
            self._active_runner = child
            self.last_trace = list(child.last_trace)
            self.last_total_ms = child.last_total_ms
            self.last_boundary_ms = child.last_boundary_ms
            return out
        return self._run_bucket_eager_fallback(inputs, entry["reason"])

    def _close_compiled(self):
        for cg in self.compiled.values():
            close = getattr(cg, "close", None)
            if close:
                try:
                    close()
                except Exception:
                    pass
        self.compiled.clear()
        pools = getattr(self, "_weight_pools", None)
        if pools:
            rt = getattr(self.backend, "runtime", None)
            for pool in pools.values():
                try:
                    pool.free(rt)
                except Exception:
                    pass
            pools.clear()
            self.external_weight_bytes = 0
        meta = getattr(self, "_ext_weight_meta", None)
        if meta is not None:
            meta.clear()

    # ------------------------------------------------------------ 外置权重热更新
    def _external_refill_runners(self):
        """当前 runner 及其 bucket 子 runner（去重，按 id）。"""
        out = [self]
        for entry in getattr(self, "_buckets", {}).values():
            child = entry.get("runner") if isinstance(entry, dict) else None
            if child is not None and child is not self:
                out.extend(child._external_refill_runners())
        seen: set[int] = set()
        uniq = []
        for r in out:
            if id(r) not in seen:
                seen.add(id(r))
                uniq.append(r)
        return uniq

    def external_weight_specs(self) -> list[dict]:
        """列出所有已编译 NPU 段的外置权重清单（名字/形状/精度/字节数）。"""
        out: list[dict] = []
        for r in self._external_refill_runners():
            metas = getattr(r, "_ext_weight_meta", {}) or {}
            for seg_idx, meta in metas.items():
                for e in meta.get("entries", []):
                    out.append({
                        "segment": seg_idx,
                        "name": e["name"],
                        "shape": tuple(e["shape"]),
                        "dtype": e["dtype"],
                        "nbytes": int(e["nbytes"]),
                    })
        return out

    def external_weight_names(self) -> list[str]:
        """所有外置权重名（去重排序）。"""
        names = set()
        for r in self._external_refill_runners():
            for meta in (getattr(r, "_ext_weight_meta", {}) or {}).values():
                for e in meta.get("entries", []):
                    names.add(e["name"])
        return sorted(names)

    def read_external_weight(self, name: str):
        """读取某个外置权重当前在 host 池中的值（拷贝，用于校验/调试）。"""
        for r in self._external_refill_runners():
            for meta in (getattr(r, "_ext_weight_meta", {}) or {}).values():
                pool = meta.get("pool")
                if pool is None:
                    continue
                for e in meta.get("entries", []):
                    if e["name"] == name:
                        dt = np.dtype(e["dtype"])
                        off = int(e["offset"])
                        n = int(e["nbytes"])
                        return np.array(
                            pool.array[off:off + n].view(dt).reshape(tuple(e["shape"]))
                        )
        raise KeyError(name)

    def refill_external_weights(self, weights) -> dict:
        """原地重灌外置权重（零编译热更新，池地址与已绑定的 NPU 图不变）。

        ``weights``：{外置权重名: np.ndarray | torch.Tensor}。先对所有段做完整
        元数据校验（缺项/shape 不符直接抛错，所有池保持原样），通过后再写入既有
        host DRAM 池；不重新导出、不重新编译、不重建 NPU 图。
        """
        if not self.external_weights:
            raise TorchExportError(
                "refill_external_weights 仅适用于 external_weights=True 的 runner")
        if not isinstance(weights, dict):
            try:
                weights = dict(weights)
            except Exception as exc:
                raise TypeError("weights 必须是 {名称: 数组/张量} 映射") from exc
        lock = getattr(self, "_weight_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._weight_lock = lock
        with lock:
            runners = self._external_refill_runners()
            plans = []
            missing: list[str] = []
            bad: list[str] = []
            used_names: set[str] = set()
            total_bytes = 0
            source_ids: set[tuple[int, int]] = set()
            for r in runners:
                metas = getattr(r, "_ext_weight_meta", {}) or {}
                for seg_idx, meta in metas.items():
                    pool = meta.get("pool")
                    if pool is None:
                        continue
                    for e in meta.get("entries", []):
                        nm = e["name"]
                        if nm not in weights:
                            missing.append(nm)
                            continue
                        try:
                            arr = _as_numpy_weight(weights[nm])
                        except Exception as exc:
                            bad.append(f"{nm}: 无法转换为数组 ({exc})")
                            continue
                        dt = np.dtype(e["dtype"])
                        shape = tuple(int(d) for d in e["shape"])
                        if tuple(arr.shape) != shape:
                            bad.append(f"{nm}: {tuple(arr.shape)} != {shape}")
                            continue
                        try:
                            arr = np.ascontiguousarray(arr.astype(dt, copy=False))
                        except Exception as exc:
                            bad.append(f"{nm}: dtype 转换失败 ({exc})")
                            continue
                        if arr.nbytes != int(e["nbytes"]):
                            bad.append(f"{nm}: nbytes {arr.nbytes} != {e['nbytes']}")
                            continue
                        plans.append((pool, e, arr, dt))
                        used_names.add(nm)
                        total_bytes += int(e["nbytes"])
                        source_ids.add((id(r), int(seg_idx)))
            if not plans and not missing and not bad:
                raise TorchExportError(
                    "没有可更新的外置权重池（尚未 compile() 或已 close()）")
            if missing or bad:
                msg = (f"外置权重校验失败（未改动任何池）：缺 {len(missing)} 个"
                       + (f" 例: {missing[:3]}" if missing else "")
                       + f"；不合法 {len(bad)} 个"
                       + (f" 例: {bad[:3]}" if bad else ""))
                if missing:
                    raise KeyError(msg)
                raise ValueError(msg)
            # 全部校验通过后才写入：任何失败都不会留下半更新状态
            for pool, e, arr, dt in plans:
                off = int(e["offset"])
                n = int(e["nbytes"])
                shape = tuple(int(d) for d in e["shape"])
                view = pool.array[off:off + n].view(dt).reshape(shape)
                view[...] = arr.reshape(shape)
            self.external_refill_count = int(getattr(self, "external_refill_count", 0)) + 1
            info = {
                "segments": len(source_ids),
                "tensors": len(plans),
                "bytes": int(total_bytes),
                "names": sorted(used_names),
                "count": self.external_refill_count,
            }
            self.last_external_refill = info
            return dict(info)

    def _degrade(self, reason: str):
        self.degraded = True
        self.degrade_reason = reason
        self._fallback_all = True
        self._close_compiled()
        self.blob_bytes.clear()
        self._release_weight_copies()

    def _release_weight_copies(self):
        """释放为编译临时复制的 numpy 权重缓冲（共享视图不动，原张量也不动）。"""
        if self._weights_released:
            return
        copied = set(self.weight_stats.get("copied_weight_names", []))
        if copied:
            for seg in self.plan.npu_segments:
                if seg.graph is None:
                    continue
                for nm in list(seg.graph.weights):
                    if nm in copied:
                        seg.graph.weights.pop(nm, None)
            self.weight_copy_bytes_released = int(self.weight_stats.get("weight_copy_bytes", 0))
        self._weights_released = True

    def compile(self, allow_compile: bool = True):
        """编译所有 NPU 段。

        ``allow_compile=False`` 表示「免编译运行时」：只允许命中进程内缓存或
        NPUX_FRONTEND_CACHE_DIR 里的预编译 blob；缺 blob 时直接报错，不调用编译器。
        """
        if self._eager_module is not None:
            return self
        if self._fallback_all:
            self._release_weight_copies()
            return self
        if self.zero_compile:
            return self._compile_zero()
        if self.plan.npu_segments and not self._npu_ready:
            msg = f"NPU 后端不可用（{getattr(self.backend, '_err', 'zero.Runtime 初始化失败')}）"
            if self.strict:
                raise TorchExportError(msg)
            self.compile_errors[-1] = msg
            self._degrade(msg)
            return self
        can_cache = (
            self.compile_cache
            and hasattr(self.backend, "compile_blob")
            and hasattr(self.backend, "load_blob")
        )
        disk_dir = _frontend_disk_cache_dir() if can_cache else None
        for seg in self.plan.npu_segments:
            if seg.index in self.compiled:
                continue
            t0 = perf_counter()
            try:
                ext = list(self._ext_weight_names.get(seg.index, []))
                blob = meta = in_names = out_names = None
                if can_cache:
                    tag = getattr(self.backend, "cache_tag", "")
                    key = _graph_signature(seg.graph, self.dtype, external_weights=ext)
                    if tag:
                        key = f"{key}:{tag}"
                    self.compile_cache_keys[seg.index] = key
                    entry = _COMPILE_CACHE.get(key)
                    from_disk = False
                    if entry is None and disk_dir is not None:
                        entry = _disk_cache_load(disk_dir, key)
                        if entry is not None:
                            from_disk = True
                    if entry is not None:
                        blob, meta, in_names, out_names = entry
                        if from_disk:
                            _COMPILE_CACHE[key] = entry
                            while len(_COMPILE_CACHE) > _COMPILE_CACHE_LIMIT:
                                _COMPILE_CACHE.popitem(last=False)
                        else:
                            _COMPILE_CACHE.move_to_end(key)
                        self.compile_cache_hits += 1
                        if from_disk:
                            self.compile_disk_hits += 1
                    else:
                        if not allow_compile:
                            raise TorchExportError(
                                f"segment {seg.index} 没有裸权重模板 blob（key={key[:16]}…），"
                                "请先离线运行 build_frontend_cache.py 预编译模板；"
                                "或设 NPUX_ALLOW_RUNTIME_COMPILE=1 允许本次现编模板"
                            )
                        blob, meta, port_names = self.backend.compile_blob(
                            seg.graph, shapes=seg.graph.shapes, dtype=self.dtype,
                            external_weights=ext or None,
                        )
                        self.compile_cache_misses += 1
                        entry = (blob, meta, list(port_names[0]), list(port_names[1]))
                        _COMPILE_CACHE[key] = entry
                        while len(_COMPILE_CACHE) > _COMPILE_CACHE_LIMIT:
                            _COMPILE_CACHE.popitem(last=False)
                        if disk_dir is not None:
                            _disk_cache_save(disk_dir, key, entry)
                        blob, meta, in_names, out_names = entry
                else:
                    blob, meta, port_names = self.backend.compile_blob(
                        seg.graph, shapes=seg.graph.shapes, dtype=self.dtype,
                        external_weights=ext or None,
                    )
                    in_names, out_names = list(port_names[0]), list(port_names[1])
                bindings = None
                pool = None
                if ext:
                    specs = list((meta or {}).get("external_weights") or [])
                    if [s.get("name") for s in specs] != ext:
                        raise TorchExportError(
                            f"segment {seg.index} 的模板 blob 外置权重清单与当前图不一致")
                    pool, bindings = self.backend.bind_external_weights(
                        specs, seg.graph.weights)
                try:
                    cg = self.backend.load_blob(
                        blob, meta, in_names, out_names, bindings=bindings)
                except Exception:
                    if pool is not None:
                        try:
                            pool.free(self.backend.runtime)
                        except Exception:
                            pass
                    raise
                if pool is not None:
                    old = self._weight_pools.pop(seg.index, None)
                    self._ext_weight_meta.pop(seg.index, None)
                    if old is not None:
                        try:
                            old.free(self.backend.runtime)
                        except Exception:
                            pass
                    self._weight_pools[seg.index] = pool
                    entries, total_bytes = _external_weight_entries(specs)
                    self._ext_weight_meta[seg.index] = {
                        "specs": [dict(s) for s in specs],
                        "entries": entries,
                        "pool": pool,
                        "total_bytes": total_bytes,
                    }
                    self.external_weight_bytes += int(pool.nbytes)
                self.compile_ms[seg.index] = (perf_counter() - t0) * 1000.0
                self.compiled[seg.index] = cg
                meta = getattr(cg, "meta", None) or {}
                self.blob_bytes[seg.index] = meta.get("blob_bytes")
            except Exception as exc:
                msg = f"segment {seg.index} 编译失败: {type(exc).__name__}: {exc}"
                self.compile_errors[seg.index] = msg
                if self.strict:
                    self._close_compiled()
                    raise TorchExportError(msg) from exc
                self._degrade(msg)
                return self
        self._release_weight_copies()
        return self

    def _compile_zero(self):
        """零编译路径：只做算子覆盖诊断 + 内核句柄绑定，不调用任何编译器。"""
        if self.plan.npu_segments and not self._npu_ready:
            msg = (f"零编译内核库不可用（{getattr(self.backend, '_err', '') or 'manifest 缺失'}）；"
                   "开发期请先运行 bench/build_zero_kernels.py")
            if self.strict:
                raise TorchExportError(msg)
            self.compile_errors[-1] = msg
            self._degrade(msg)
            return self
        from ..zero_runtime import ZeroCompiledGraph, ZeroRuntimeError, diagnose_graph

        for seg in self.plan.npu_segments:
            if seg.index in self.compiled:
                continue
            t0 = perf_counter()
            try:
                if seg.graph is None:
                    raise ZeroRuntimeError(f"segment {seg.index} 没有 lowered IR 图")
                diag = diagnose_graph(seg.graph)
                self._zero_coverage[seg.index] = diag
                if not diag["all_supported"]:
                    raise ZeroRuntimeError(
                        f"未覆盖算子 {diag['unsupported_ops']} "
                        f"({diag['unsupported_op_counts']})，覆盖 "
                        f"{diag['supported_count']}/{diag['total_ops']}")
                rt = self.backend.get_runtime()
                cg = ZeroCompiledGraph(seg.graph, rt, name=f"segment_{seg.index}")
                self.compile_ms[seg.index] = (perf_counter() - t0) * 1000.0
                self.compiled[seg.index] = cg
                self.blob_bytes[seg.index] = None
                self.zero_segments += 1
            except Exception as exc:
                msg = f"segment {seg.index} 零编译执行器不可用: {type(exc).__name__}: {exc}"
                self.compile_errors[seg.index] = msg
                if self.strict:
                    self._close_compiled()
                    raise TorchExportError(msg) from exc
                self._degrade(msg)
                return self
        self._release_weight_copies()
        return self

    def close(self):
        self._close_compiled()
        if getattr(self, "zero_compile", False) and getattr(self, "_owns_backend", False):
            close = getattr(self.backend, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass
        for entry in getattr(self, "_buckets", {}).values():
            child = entry.get("runner")
            if child is not None:
                try:
                    child.close()
                except Exception:
                    pass
        if getattr(self, "_buckets", None) is not None:
            self._buckets.clear()
        self._fallback_gms.clear()
        self._stager.clear()

    def _resolve_arg(self, arg, env, device):
        import torch
        from torch.fx import Node

        if isinstance(arg, Node):
            if arg.name not in env:
                # 被吸收的节点（典型：split/chunk 只把 getitem 切出来，自身不产出）
                # 万一还有 fallback 路径要它的值，就在这儿按需补算一次，而不是直接报错。
                node = self._nodes_by_name.get(arg.name)
                if node is not None and node.op == "call_function":
                    guard = getattr(self, "_materializing", None)
                    if guard is None:
                        guard = self._materializing = set()
                    if arg.name in guard:
                        raise TorchExportError(f"运行时占位值 {arg.name} 循环依赖")
                    guard.add(arg.name)
                    try:
                        nargs = self._resolve_arg(node.args, env, device)
                        nkwargs = self._resolve_arg(node.kwargs, env, device)
                        with torch.no_grad():
                            env[arg.name] = _move_tensors(node.target(*nargs, **nkwargs), device)
                    finally:
                        guard.discard(arg.name)
                else:
                    raise TorchExportError(f"运行时缺少占位值 {arg.name}")
            val = env[arg.name]
            moved = _move_tensors(val, device)
            env[arg.name] = moved
            return moved
        if isinstance(arg, tuple):
            return tuple(self._resolve_arg(x, env, device) for x in arg)
        if isinstance(arg, list):
            return [self._resolve_arg(x, env, device) for x in arg]
        if isinstance(arg, dict):
            return {k: self._resolve_arg(v, env, device) for k, v in arg.items()}
        return arg

    def _exec_fallback_segment(self, seg: TorchSegment, env: dict, device) -> float:
        """执行一段 fallback 节点；优先整段 GraphModule，失败退回逐节点。"""
        import torch

        t0 = perf_counter()
        cached = self._fallback_gms.get(seg.index, "missing")
        if cached == "missing":
            try:
                cached = _build_fallback_callable(seg, self._nodes_by_name)
            except Exception:
                cached = None
            self._fallback_gms[seg.index] = cached
        if cached is not None:
            gm, external = cached
            try:
                args = []
                for name in external:
                    if name not in env:
                        raise TorchExportError(f"fallback 段 {seg.index} 缺少输入 {name}")
                    vals = env[name]
                    if getattr(vals, "device", None) != device:
                        vals = _move_tensors(vals, device)
                        env[name] = vals
                    args.append(vals)
                with torch.no_grad():
                    res = gm(*args)
                results = [res] if len(seg.node_names) == 1 else list(res)
                if len(results) != len(seg.node_names):
                    raise TorchExportError(
                        f"fallback 段 {seg.index} 返回 {len(results)} 个值，"
                        f"期望 {len(seg.node_names)}"
                    )
                for name, val in zip(seg.node_names, results):
                    moved = _move_tensors(val, device)
                    if hasattr(moved, "device") or isinstance(moved, (tuple, list, dict)):
                        env[name] = moved
                    else:
                        env[name] = moved
                return (perf_counter() - t0) * 1000.0
            except Exception:
                # GraphModule 路径失败时退回逐节点（比如某版本 codegen 不支持特殊 target）
                pass
        for name in seg.node_names:
            node = self._nodes_by_name[name]
            args = self._resolve_arg(node.args, env, device)
            kwargs = self._resolve_arg(node.kwargs, env, device)
            with torch.no_grad():
                res = node.target(*args, **kwargs)
            env[name] = _move_tensors(res, device)
        return (perf_counter() - t0) * 1000.0

    def run(self, *inputs):
        """执行一次；inputs 按 ``torch.export`` 的 USER_INPUT 顺序传入。"""
        import torch

        grad_enabled = bool(torch.is_grad_enabled())
        if self._eager_module is not None:
            out = self._run_eager_fallback(
                inputs, self.degrade_reason or "eager_fallback"
            )
            self.last_grad_enabled_at_entry = grad_enabled
            return out

        flat = _flatten_user_inputs(inputs, len(self.plan.user_inputs))
        if self._buffer_inputs:
            # buffer 占位符可能排在实参前面，按图输入顺序重排一次
            it = iter(flat)
            rebuilt = [self._buffer_inputs[n] if n in self._buffer_inputs else next(it, None)
                       for n in self.plan.user_inputs]
            if all(v is not None for v in rebuilt):
                flat = rebuilt
        if len(flat) != len(self.plan.user_inputs) and self._module is None:
            raise TorchExportError(
                f"模型需要 {len(self.plan.user_inputs)} 个输入 "
                f"({self.plan.user_inputs})，实际给了 {len(flat)} 个"
            )
        sig = _input_signature(flat) if len(flat) == len(self.plan.user_inputs) else None
        if self._module is None and sig is None:
            raise TorchExportError(
                f"输入无法转换为张量（{len(flat)} 个输入，期望 {len(self.plan.user_inputs)} 个张量）"
            )
        if self._module is not None and sig != self._base_signature:
            if len(flat) != len(self.plan.user_inputs):
                # 非标量/可选参数等无法安全重导出：明确回退 PyTorch 而不是静默算错
                out = self._run_eager_fallback(
                    inputs,
                    "non_tensor_or_optional_args: "
                    f"需要 {len(self.plan.user_inputs)} 个张量输入，收到 {len(flat)} 个",
                )
                self.last_grad_enabled_at_entry = grad_enabled
                return out
            if not self._bucketing:
                out = self._run_eager_fallback(inputs, "bucketing_disabled")
                self.last_grad_enabled_at_entry = grad_enabled
                return out
            if not self._within_bucket(flat, sig):
                out = self._run_bucket_eager_fallback(inputs, "shape_out_of_bucket")
                self.last_grad_enabled_at_entry = grad_enabled
                return out
            out = self._run_bucket(inputs, flat, sig)
            self.last_grad_enabled_at_entry = grad_enabled
            return out
        if self._base_signature is not None and sig != self._base_signature:
            raise TorchExportError(
                f"输入 shape/dtype 与导出时不一致: 期望 {self._base_signature}，"
                f"实际 {sig}；动态 shape 请用 TorchExportRunner.from_module 启用 bucket 缓存"
            )
        self.compile()
        with torch.no_grad():
            out = self._run_impl(inputs)
        self.last_grad_enabled_at_entry = grad_enabled
        return out

    def _run_impl(self, inputs):
        import torch
        from torch.utils._pytree import tree_flatten, tree_unflatten

        flat_inputs = list(inputs)
        try:
            leaves, _in_spec = tree_flatten(tuple(inputs))
            if len(leaves) == len(self.plan.user_inputs):
                flat_inputs = list(leaves)
        except Exception:
            pass
        if self._buffer_inputs:
            it = iter(flat_inputs)
            rebuilt = [self._buffer_inputs[n] if n in self._buffer_inputs else next(it, None)
                       for n in self.plan.user_inputs]
            if all(v is not None for v in rebuilt):
                flat_inputs = rebuilt
        if len(flat_inputs) != len(self.plan.user_inputs):
            raise TorchExportError(
                f"模型需要 {len(self.plan.user_inputs)} 个输入 "
                f"({self.plan.user_inputs})，实际给了 {len(flat_inputs)} 个"
            )

        env: dict[str, Any] = {}
        bf16_promoted = bool(getattr(self.ep, "_npux_bf16_promoted", False))
        for name, val in zip(self.plan.user_inputs, flat_inputs):
            t = torch.as_tensor(val)
            if bf16_promoted and t.dtype == torch.bfloat16:
                t = t.to(torch.float32)
            env[name] = t.detach() if t.requires_grad else t
        # 参数直接引用构造时预置好的设备张量，稳态 run 不再 H2D/D2H 搬运。
        self.param_moves_per_run = 0
        for name in self._params:
            if name in self._params_on_device:
                env[name] = self._params_on_device[name]
            else:
                t = self._params[name]
                env[name] = t.detach() if getattr(t, "requires_grad", False) else t

        nodes_by_name = self._nodes_by_name
        trace: list[dict] = []
        dev_str = str(self.device)
        total_t0 = perf_counter()
        boundary_total = 0.0
        zero_err = ()
        if getattr(self, "zero_compile", False):
            from ..zero_runtime import ZeroRuntimeError as _ZRE
            zero_err = (_ZRE,)
        zero_fallback_segments = getattr(self, "_zero_fallback_segments", set())
        zero_fallback_reasons = getattr(self, "_zero_fallback_reasons", {})

        for seg in self.plan.segments:
            run_npu = (seg.kind == "npu" and not self._fallback_all
                       and seg.index not in zero_fallback_segments)
            if run_npu:
                cg = self.compiled[seg.index]
                t_seg = perf_counter()
                t_in0 = perf_counter()
                feeds = {}
                staging_used = False
                for name in seg.inputs:
                    if name not in env:
                        raise TorchExportError(f"NPU 段 {seg.index} 缺少输入 {name}")
                    arr, used = self._stager.to_host_numpy(env[name])
                    feeds[name] = arr
                    staging_used = staging_used or used
                stage_in_ms = (perf_counter() - t_in0) * 1000.0
                t_c0 = perf_counter()
                try:
                    outs = cg.run(feeds, copy=True)
                except zero_err as exc:
                    msg = (f"segment {seg.index} 零编译执行失败: "
                           f"{type(exc).__name__}: {exc}")
                    if self.strict:
                        raise TorchExportError(msg) from exc
                    zero_fallback_segments.add(seg.index)
                    zero_fallback_reasons[seg.index] = msg
                    self.compile_errors[seg.index] = msg
                    t_fb = perf_counter()
                    ms_fb = self._exec_fallback_segment(seg, env, self.device)
                    trace.append({
                        "kind": "fallback",
                        "segment": seg.index,
                        "nodes": list(seg.node_names),
                        "device": dev_str,
                        "ms": ms_fb if ms_fb else (perf_counter() - t_fb) * 1000.0,
                        "reason": f"zero_runtime_error: {type(exc).__name__}: {exc}",
                    })
                    continue
                compute_ms = (perf_counter() - t_c0) * 1000.0
                t_out0 = perf_counter()
                for name in seg.outputs:
                    if name not in outs:
                        raise TorchExportError(
                            f"NPU 段 {seg.index} 没返回输出 {name}（得到 {list(outs)}）"
                        )
                    arr = np.ascontiguousarray(outs[name])
                    tensor, used = self._stager.from_host_numpy(arr)
                    # NPU 侧整型只有 i32：argmax/topk-indices 这类算子的图元 dtype 是
                    # int64，边界处按 export 记录的原 dtype 抬回去，语义才对得上。
                    node_obj = nodes_by_name.get(name)
                    want_dtype = None
                    if node_obj is not None:
                        want_dtype = getattr((node_obj.meta or {}).get("val"), "dtype", None)
                    if want_dtype is not None and tensor.dtype != want_dtype:
                        try:
                            tensor = tensor.to(want_dtype)
                        except Exception:
                            pass
                    env[name] = tensor
                    staging_used = staging_used or used
                stage_out_ms = (perf_counter() - t_out0) * 1000.0
                boundary_ms = stage_in_ms + stage_out_ms
                boundary_total += boundary_ms
                total_ms = (perf_counter() - t_seg) * 1000.0
                trace.append({
                    "kind": "npu",
                    "segment": seg.index,
                    "nodes": list(seg.node_names),
                    "device": "npu",
                    "backend": "zero" if getattr(self, "zero_compile", False) else "npu",
                    "ms": total_ms,
                    "compute_ms": compute_ms,
                    "boundary_ms": boundary_ms,
                    "stage_in_ms": stage_in_ms,
                    "stage_out_ms": stage_out_ms,
                    "staging": staging_used,
                    "outputs": list(seg.outputs),
                })
            else:
                t0 = perf_counter()
                ms = self._exec_fallback_segment(seg, env, self.device)
                kind = "fallback"
                trace.append({
                    "kind": kind,
                    "segment": seg.index,
                    "nodes": list(seg.node_names),
                    "device": dev_str,
                    "ms": ms if ms else (perf_counter() - t0) * 1000.0,
                    "reason": (
                        self.degrade_reason
                        if (seg.kind == "npu" and self._fallback_all)
                        else (
                            zero_fallback_reasons[seg.index]
                            if seg.index in zero_fallback_reasons
                            else (
                                f"cost_model_pruned"
                                if any(n in self.plan.pruned_reasons for n in seg.node_names)
                                else "aten_fallback"
                            )
                        )
                    ),
                })

        out_node = next((n for n in self.ep.graph.nodes if n.op == "output"), None)
        if out_node is None:
            raise TorchExportError("exported graph 没有 output 节点")
        raw = self._resolve_arg(out_node.args[0], env, self.device)
        raw = _move_tensors(raw, self.device)
        bf16_out_idx = getattr(self.ep, "_npux_bf16_out_indices", None)
        if bf16_out_idx and raw is not None:
            if isinstance(raw, (tuple, list)):
                vals = list(raw)
                for i in bf16_out_idx:
                    if 0 <= i < len(vals) and isinstance(vals[i], torch.Tensor):
                        vals[i] = vals[i].to(torch.bfloat16)
                raw = tuple(vals) if isinstance(raw, tuple) else vals
            elif isinstance(raw, torch.Tensor) and 0 in bf16_out_idx:
                raw = raw.to(torch.bfloat16)
        out_spec = getattr(getattr(self.ep, "call_spec", None), "out_spec", None)
        restored = False
        if out_spec is not None and raw is not None:
            flat_out = list(raw) if isinstance(raw, (tuple, list)) else [raw]
            n_leaves = getattr(out_spec, "num_leaves", None)
            if n_leaves is None or n_leaves == len(flat_out):
                try:
                    raw = tree_unflatten(flat_out, out_spec)
                    restored = True
                except Exception:
                    pass
        self.last_trace = trace
        self.last_total_ms = (perf_counter() - total_t0) * 1000.0
        self.last_boundary_ms = boundary_total
        if not restored and isinstance(raw, (tuple, list)):
            vals = list(raw)
            return vals[0] if len(vals) == 1 else tuple(vals)
        return raw

    def zero_diagnostics(self) -> dict | None:
        """零编译覆盖诊断摘要（仅 zero_compile=True 时返回 dict）。"""
        if not getattr(self, "zero_compile", False):
            return None
        import sys

        cov = getattr(self, "_zero_coverage", {})
        segs = {}
        for idx, d in sorted(cov.items()):
            segs[str(idx)] = {
                "total_ops": d["total_ops"],
                "supported_count": d["supported_count"],
                "unsupported_count": d["unsupported_count"],
                "coverage": d["coverage"],
                "all_supported": d["all_supported"],
                "supported_ops": list(d["supported_ops"]),
                "unsupported_ops": list(d["unsupported_ops"]),
                "unsupported_op_counts": dict(d["unsupported_op_counts"]),
            }
        total_ops = sum(d["total_ops"] for d in cov.values())
        supported = sum(d["supported_count"] for d in cov.values())
        try:
            stats = self.backend.stats() if hasattr(self.backend, "stats") else {}
        except Exception:
            stats = {}
        return {
            "zero_compile": True,
            "kernel_dir": stats.get("kernel_dir"),
            "compile_calls": int(stats.get("compile_calls", 0)),
            "graphs_loaded": int(stats.get("graphs_loaded", 0)),
            "kernel_calls": int(stats.get("kernel_calls", 0)),
            "per_kind": dict(stats.get("per_kind") or {}),
            "load_seconds": float(stats.get("load_seconds", 0.0)),
            "covered_segments": len(cov),
            "zero_segments": int(getattr(self, "zero_segments", 0)),
            "fallback_segments": sorted(getattr(self, "_zero_fallback_segments", set())),
            "fallback_reasons": {str(k): v for k, v in
                                 getattr(self, "_zero_fallback_reasons", {}).items()},
            "total_ops": total_ops,
            "supported_count": supported,
            "coverage": (supported / total_ops) if total_ops else 1.0,
            "segments": segs,
            "vcl_loaded": "npux.vcl" in sys.modules,
        }

    def _own_summary(self) -> dict:
        """返回切分、编译、边界耗时与 blob 大小等结构化摘要。"""
        npu_nodes = len(self.plan.npu_nodes)
        fb_nodes = len(self.plan.fallback_nodes)
        total_nodes = npu_nodes + fb_nodes
        return {
            "device": str(self.device),
            "npu_ready": bool(self._npu_ready),
            "inference_only": not self.allow_training,
            "strict": self.strict,
            "degraded": self.degraded,
            "degrade_reason": self.degrade_reason,
            "npu_nodes": npu_nodes,
            "fallback_nodes": fb_nodes,
            "npu_ratio": round(npu_nodes / max(1, total_nodes), 4),
            "pruned_nodes": list(self.plan.pruned_nodes),
            "segments": [
                {
                    "index": s.index,
                    "kind": s.kind,
                    "nodes": list(s.node_names),
                    "ir_ops": list(s.ir_ops),
                    "inputs": list(s.inputs),
                    "outputs": list(s.outputs),
                    "fallback_reasons": dict(s.fallback_reasons),
                }
                for s in self.plan.segments
            ],
            "runtime_index_fallbacks": dict(self.plan.runtime_index_fallbacks),
            "dynamic_output_fallbacks": dict(self.plan.dynamic_output_fallbacks),
            "compile_ms": dict(self.compile_ms),
            "compile_total_ms": round(sum(self.compile_ms.values()), 3),
            "compile_cache_hits": self.compile_cache_hits,
            "compile_cache_misses": self.compile_cache_misses,
            "compile_errors": dict(self.compile_errors),
            "blob_bytes": dict(self.blob_bytes),
            "blob_total_bytes": sum(v or 0 for v in self.blob_bytes.values()),
            "boundary_ms": self.last_boundary_ms,
            "last_total_ms": self.last_total_ms,
            "param_preloaded": len(self._params_on_device),
            "param_bytes_on_device": self.param_bytes_on_device,
            "param_copy_ms": round(self.param_copy_ms, 3),
            "param_moves_per_run": self.param_moves_per_run,
            "weight_total_bytes": int(self.weight_stats.get("weight_total_bytes", 0)),
            "weight_host_view_bytes": int(self.weight_stats.get("weight_view_bytes", 0)),
            "weight_host_copy_bytes_peak": int(self.weight_stats.get("weight_copy_bytes", 0)),
            "weight_host_copy_bytes_released": int(self.weight_copy_bytes_released),
            "weight_host_copy_bytes_live": int(
                self.weight_stats.get("weight_copy_bytes", 0) - self.weight_copy_bytes_released
            ),
            "unsupported_weight_dtypes": dict(self.weight_stats.get("unsupported_weight_dtypes", {})),
            "device_extra_weight_bytes": (
                int(self.param_bytes_on_device)
                if getattr(self.device, "type", "cpu") != "cpu"
                else 0
            ),
            "staging_bytes_peak": int(self._stager.peak_bytes),
            "peak_extra_host_bytes": int(
                self.weight_stats.get("weight_copy_bytes", 0) + self._stager.peak_bytes
            ),
            "disk_weight_bytes_written": 0,
            "weight_files_written": 0,
            "external_refill_count": int(getattr(self, "external_refill_count", 0)),
            "last_external_refill": getattr(self, "last_external_refill", None),
            "zero_compile": bool(getattr(self, "zero_compile", False)),
            "zero_runtime": self.zero_diagnostics(),
            "last_trace": list(self.last_trace),
        }

    def summary(self) -> dict:
        active = getattr(self, "_active_runner", None)
        if active is not None:
            base = active.summary()
            base["last_trace"] = list(self.last_trace)
            base["boundary_ms"] = self.last_boundary_ms
            base["last_total_ms"] = self.last_total_ms
        else:
            base = self._own_summary()
        base.update({
            "buckets_compiled": len(getattr(self, "_buckets", {})),
            "bucket_hits": getattr(self, "bucket_hits", 0),
            "bucket_misses": getattr(self, "bucket_misses", 0),
            "bucket_eager_fallbacks": getattr(self, "bucket_eager_fallbacks", 0),
            "bucket_shapes": [str(k) for k in getattr(self, "_buckets", {}).keys()],
            "active_bucket": str(self.active_bucket) if getattr(self, "active_bucket", None) is not None else None,
            "max_bucket_elems": getattr(self, "max_bucket_elems", 0),
            "eager_fallback": getattr(self, "_eager_module", None) is not None,
        })
        return base


__all__ = [
    "TorchExportError",
    "TorchExportPlan",
    "export_module_graph",
    "TorchExportRunner",
    "TorchSegment",
    "LoweredNode",
    "partition_exported",
    "resolve_fallback_device",
]
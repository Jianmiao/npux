"""PyTorch ``torch.export`` 前端：ATen 注册表 lowering → NPU 子图 + PyTorch 回退。

X1 起不再是硬编码 9 个算子的 PoC：
- 用 ``torch.export.export`` 抓到完整的 ATen FX 图；
- 通过 ``aten_lowering`` 的 ``aten::<op>.<overload>`` 注册表把节点翻译成
  1..N 个 NPUX IR op（SiLU/GELU 等展开成原语链），逐个 IR op 查 NPU 能力表；
- 能力表通过的连续节点合并成 NPU 子图（VCL → blob）编译执行，其余算子留在
  PyTorch 里执行，回退设备优先 XPU，其次 CPU（``auto``）。

约束：
- 权重仍来自原模型的 ``state_dict``，只在内存里作为 IR 常量参与编译，不落
  ``weights.bin`` / 任何新文件，不经过 ONNX/OpenVINO 图格式；
- 当前只支持静态 shape；未注册或能力表不认的算子按节点回退到 PyTorch。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from ..ir import Graph, GraphBuilder, Op
from .aten_lowering import LoweredNode, LoweredOp, LoweringUnsupported, lower_aten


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

    @property
    def npu_segments(self) -> list[TorchSegment]:
        return [s for s in self.segments if s.kind == "npu"]

    @property
    def fallback_nodes(self) -> list[str]:
        return [n for s in self.segments if s.kind == "fallback" for n in s.node_names]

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
    val = node.meta.get("val") if hasattr(node, "meta") else None
    if val is None or not hasattr(val, "shape"):
        raise TorchExportError(f"节点 {node.name} 缺少 meta['val']")
    out = []
    for d in val.shape:
        try:
            out.append(int(d))
        except Exception as exc:  # SymInt 动态 shape
            raise TorchExportError(
                f"节点 {node.name} 是动态 shape {tuple(val.shape)}；PoC 只支持静态 shape"
            ) from exc
    return tuple(out)


def _as_float_array(tensor) -> np.ndarray:
    """torch.Tensor / ndarray → numpy（只读内存视图，不写磁盘）。"""
    if isinstance(tensor, np.ndarray):
        arr = tensor
    elif hasattr(tensor, "detach"):
        arr = tensor.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor)
    if arr.dtype not in (np.float32, np.float16):
        arr = arr.astype(np.float32)
    return np.ascontiguousarray(arr)


def _size_of_arg(arg):
    """把 node.args 里的 dims 参数规整成 int 列表或 None。"""
    if arg is None:
        return None
    if isinstance(arg, (int, np.integer)):
        return [int(arg)]
    if isinstance(arg, (list, tuple)):
        return [int(x) for x in arg]
    return None


def _collect_placeholders(ep):
    """返回 (user_inputs, params: 名称 -> torch.Tensor, weight_arrays)。"""
    user_inputs: list[str] = []
    params = {}
    weight_arrays: dict[str, np.ndarray] = {}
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
            continue
        params[name] = t
        weight_arrays[name] = _as_float_array(t)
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




def _build_npu_segment(seg_index: int, decisions, weight_arrays, tensor_shapes,
                       tensor_dtypes, graph_outputs: set[str], consumers: dict[str, list[str]]) -> TorchSegment:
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
                    shp = tensor_shapes.get(inp) or low.shapes.get(inp)
                    if shp is None:
                        raise TorchExportError(f"段 {seg_index} 的输入 {inp} 没有 shape")
                    dt = tensor_dtypes.get(inp) or low.dtypes.get(inp, "float32")
                    gb.add_input(inp, shp, dt)
                    inputs.append(inp)

            for out_name in op_spec.outputs:
                out_shape = low.shapes.get(out_name) or tensor_shapes.get(out_name)
                if out_shape is None:
                    raise TorchExportError(f"算子 {node.name} 的输出 {out_name} 没有 shape")
                out_dtype = low.dtypes.get(out_name) or tensor_dtypes.get(out_name, "float32")
                gb.set_shape(out_name, out_shape, out_dtype)
                gb.add_op(op_spec.ir_type, op_spec.inputs, op_spec.outputs,
                          name=out_name, **op_spec.attrs)
                op_decls.append((out_name, op_spec.ir_type))
                produced_so_far.add(out_name)

    outputs: list[str] = []
    for nm in names:
        users = consumers.get(nm, [])
        if nm in graph_outputs or any(u not in produced for u in users):
            outputs.append(nm)
    for nm in outputs:
        gb.add_output(nm, tensor_shapes.get(nm) or lowered[nm].shapes[nm],
                      tensor_dtypes.get(nm) or lowered[nm].dtypes.get(nm, "float32"))

    return TorchSegment(
        index=seg_index,
        kind="npu",
        node_names=names,
        aten_targets=[str(n.target) for n in nodes],
        ir_ops=[t for _, t in op_decls],
        graph=gb.build(),
        inputs=inputs,
        outputs=outputs,
    )


def partition_exported(ep, backend=None) -> TorchExportPlan:
    """切分 ``torch.export.ExportedProgram``；只读图，不编译。"""
    if backend is None:
        from ..backends.npu import NpuBackend
        backend = NpuBackend()

    user_inputs, params, weight_arrays = _collect_placeholders(ep)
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

    decisions: list[tuple[Any, str, LoweredNode | None, str]] = []
    for node in ep.graph.nodes:
        if node.op != "call_function":
            continue
        try:
            low = lower_aten(node, weight_arrays)
        except LoweringUnsupported as exc:
            decisions.append((node, "fallback", None, f"unsupported_lowering: {exc}"))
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
            decisions.append((node, "fallback", low,
                              f"unsupported_capability: IR {','.join(unsupported)} 未通过 NPU 能力表"))
        else:
            decisions.append((node, "npu", low, ""))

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
                                     graph_outputs, consumers)
            segments.append(seg)
        else:
            node_names = [n.name for n, _, _, _ in group]
            segments.append(TorchSegment(
                index=len(segments),
                kind="fallback",
                node_names=node_names,
                aten_targets=[str(n.target) for n, _, _, _ in group],
                fallback_reasons={n.name: why for n, _, _, why in group},
            ))
        i = j

    return TorchExportPlan(
        segments=segments,
        user_inputs=user_inputs,
        parameter_names=list(params.keys()),
        tensor_shapes=tensor_shapes,
        tensor_dtypes=tensor_dtypes,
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


class TorchExportRunner:
    """编译并执行一张 ``torch.export`` 图：NPU 段走 NPUX，其余走 PyTorch。"""

    def __init__(self, ep, *, backend=None, fallback_device: str = "auto",
                 dtype: str = "float32", compile_now: bool = False):
        import torch  # noqa: F401  （确保有 torch 才允许构造）
        from ..backends.npu import NpuBackend

        self.ep = ep
        self.backend = backend or NpuBackend()
        # 必须在 torch.xpu 初始化之前先把 Level Zero 的 NPU runtime 建起来：
        # torch.xpu 可能以 GPU-only 方式初始化 ze_loader，之后再调 zeInit 不会再
        # 枚举 NPU driver。先 zeInit(0) 建好 NPU runtime 后，XPU 可正常共存。
        try:
            self._npu_ready = bool(self.backend.available())
        except Exception:
            self._npu_ready = False
        self.plan = partition_exported(ep, backend=self.backend)
        self.device = resolve_fallback_device(fallback_device)
        self.dtype = dtype
        self.compiled: dict[int, Any] = {}
        self.compile_ms: dict[int, float] = {}
        self.blob_bytes: dict[int, int | None] = {}
        self.last_trace: list[dict] = []
        self._params = {}
        user_inputs, params, _ = _collect_placeholders(ep)
        self._params = params
        # 回退权重只在设备上搬一次：之前每轮 run 都把 state_dict 重新搬到 XPU/CPU。
        self._params_on_device: dict[str, Any] = {}
        for name, t in params.items():
            tt = t.detach() if getattr(t, "requires_grad", False) else t
            try:
                self._params_on_device[name] = _move_tensors(tt, self.device)
            except Exception:
                self._params_on_device[name] = tt
        if compile_now:
            self.compile()

    @classmethod
    def from_module(cls, module, example_inputs, **kwargs):
        import torch
        from ..backends.npu import NpuBackend

        if not isinstance(example_inputs, (tuple, list)):
            example_inputs = (example_inputs,)
        backend = kwargs.get("backend")
        if backend is None:
            backend = NpuBackend()
            kwargs["backend"] = backend
        # 先 zeInit(0) 建好 NPU runtime 再 export：torch.export 内部可能先碰
        # XPU/ze_loader，一旦以 GPU-only 初始化，NPU driver 之后就不再可见。
        try:
            backend.available()
        except Exception:
            pass
        ep = torch.export.export(module, tuple(example_inputs))
        return cls(ep, **kwargs)

    def compile(self):
        if self.plan.npu_segments and not self._npu_ready:
            raise TorchExportError(
                f"NPU 后端不可用（{getattr(self.backend, '_err', 'zero.Runtime 初始化失败')}）"
            )
        for seg in self.plan.npu_segments:
            if seg.index in self.compiled:
                continue
            t0 = perf_counter()
            cg = self.backend.compile(seg.graph, shapes=seg.graph.shapes, dtype=self.dtype)
            self.compile_ms[seg.index] = (perf_counter() - t0) * 1000.0
            self.compiled[seg.index] = cg
            meta = getattr(cg, "meta", None) or {}
            self.blob_bytes[seg.index] = meta.get("blob_bytes")
        return self

    def close(self):
        for cg in self.compiled.values():
            close = getattr(cg, "close", None)
            if close:
                try:
                    close()
                except Exception:
                    pass
        self.compiled.clear()

    def _resolve_arg(self, arg, env, device):
        import torch
        from torch.fx import Node

        if isinstance(arg, Node):
            if arg.name not in env:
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

    def run(self, *inputs):
        """执行一次；inputs 按 ``torch.export`` 的 USER_INPUT 顺序传入。"""
        import torch

        if len(inputs) != len(self.plan.user_inputs):
            raise TorchExportError(
                f"模型需要 {len(self.plan.user_inputs)} 个输入 "
                f"({self.plan.user_inputs})，实际给了 {len(inputs)} 个"
            )
        self.compile()

        env: dict[str, Any] = {}
        for name, val in zip(self.plan.user_inputs, inputs):
            t = torch.as_tensor(val)
            env[name] = t.detach() if t.requires_grad else t
        for name in self._params:
            if name in self._params_on_device:
                env[name] = self._params_on_device[name]
            else:
                t = self._params[name]
                env[name] = t.detach() if getattr(t, "requires_grad", False) else t

        nodes_by_name = {n.name: n for n in self.ep.graph.nodes}
        trace: list[dict] = []
        dev_str = str(self.device)

        for seg in self.plan.segments:
            if seg.kind == "npu":
                cg = self.compiled[seg.index]
                feeds = {name: _to_numpy(env[name]) for name in seg.inputs}
                t0 = perf_counter()
                outs = cg.run(feeds, copy=True)
                dt_ms = (perf_counter() - t0) * 1000.0
                for name in seg.outputs:
                    if name not in outs:
                        raise TorchExportError(
                            f"NPU 段 {seg.index} 没返回输出 {name}（得到 {list(outs)}）"
                        )
                    arr = np.ascontiguousarray(outs[name]).copy()
                    env[name] = torch.from_numpy(arr).to(self.device)
                trace.append({
                    "kind": "npu",
                    "segment": seg.index,
                    "nodes": list(seg.node_names),
                    "device": "npu",
                    "ms": dt_ms,
                    "outputs": list(seg.outputs),
                })
            else:
                t0 = perf_counter()
                for name in seg.node_names:
                    node = nodes_by_name[name]
                    args = self._resolve_arg(node.args, env, self.device)
                    kwargs = self._resolve_arg(node.kwargs, env, self.device)
                    res = node.target(*args, **kwargs)
                    res = _move_tensors(res, self.device)
                    env[name] = res
                trace.append({
                    "kind": "fallback",
                    "segment": seg.index,
                    "nodes": list(seg.node_names),
                    "device": dev_str,
                    "ms": (perf_counter() - t0) * 1000.0,
                })

        out_node = next((n for n in self.ep.graph.nodes if n.op == "output"), None)
        if out_node is None:
            raise TorchExportError("exported graph 没有 output 节点")
        raw = self._resolve_arg(out_node.args[0], env, self.device)
        raw = _move_tensors(raw, self.device)
        self.last_trace = trace
        if isinstance(raw, (tuple, list)):
            vals = list(raw)
            return vals[0] if len(vals) == 1 else tuple(vals)
        return raw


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
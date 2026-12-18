"""ATen lowering 注册表：把 torch.export 的调用节点翻译成 NPUX IR op 序列。

设计目标（X1）：
- 按 ``aten::<op>.<overload>`` 查表，新增算子只改注册表，不再改切分逻辑；
- 一个 ATen 节点可以展开成多个 IR op（例如 SiLU = Sigmoid + Mul、
  GELU = Mul + Erf + Add + Mul + Mul），每个 IR op 仍要逐个通过 NPU 能力表；
- 只产出 IR 描述与内存权重，不落盘、不引入 ONNX/OpenVINO。

这里刻意不 import torch：FX 节点/元数据按鸭子类型读取，便于无 torch 环境测试。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


class LoweringUnsupported(RuntimeError):
    """当前 ATen 节点不能下沉，调用方应回退到 PyTorch。"""


@dataclass
class LoweredOp:
    """一个展开后的 NPUX IR op（单输出）。"""

    ir_type: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict = field(default_factory=dict)
    weights: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class LoweredNode:
    """一个 ATen 节点对应的 1..N 个 IR op 及所有内存常量。"""

    node: str
    ops: list[LoweredOp] = field(default_factory=list)
    shapes: dict[str, tuple] = field(default_factory=dict)
    dtypes: dict[str, str] = field(default_factory=dict)
    inline_weights: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def ir_type(self) -> str:
        if len(self.ops) == 1:
            return self.ops[0].ir_type
        return ",".join(op.ir_type for op in self.ops)

    @property
    def inputs(self) -> list[str]:
        return self.ops[0].inputs if self.ops else []

    @property
    def attrs(self) -> dict:
        return self.ops[0].attrs if self.ops else {}

    @property
    def weights(self) -> dict[str, np.ndarray]:
        return dict(self.inline_weights)


def _dtype_name(val) -> str:
    dt = getattr(val, "dtype", None)
    if dt is None:
        return "float32"
    s = str(dt).split(".")[-1]
    return {"float": "float32", "double": "float64"}.get(s, s)


def _static_shape(val, what: str = "节点") -> tuple:
    if val is None or not hasattr(val, "shape"):
        raise LoweringUnsupported(f"{what} 缺少静态 shape")
    out: list[int] = []
    for d in val.shape:
        try:
            out.append(int(d))
        except Exception as exc:
            raise LoweringUnsupported(f"{what} 是动态 shape {tuple(val.shape)}") from exc
    return tuple(out)


def _is_node(v) -> bool:
    return hasattr(v, "op") and hasattr(v, "name")


def _op_key(node) -> str:
    key = str(node.target)
    if key.startswith("aten."):
        key = key[5:]
    return key


def _arg(args, kwargs, idx: int, name: str | None = None, default=None):
    if idx < len(args):
        return args[idx]
    if name is not None and name in kwargs:
        return kwargs[name]
    return default


class _Builder:
    def __init__(self, node, weight_arrays: dict[str, np.ndarray]):
        self.node = node
        self.node_name = node.name
        self.weight_arrays = weight_arrays
        val = node.meta.get("val") if hasattr(node, "meta") else None
        self.out_shape = _static_shape(val, f"节点 {node.name}")
        self.out_dtype = _dtype_name(val)
        if self.out_dtype not in ("float32", "float16"):
            raise LoweringUnsupported(f"输出 dtype {self.out_dtype} 暂不支持")
        self.ops: list[LoweredOp] = []
        self.shapes: dict[str, tuple] = {}
        self.dtypes: dict[str, str] = {}
        self.inline_weights: dict[str, np.ndarray] = {}
        self._const_i = 0

    def _tmp(self, tag: str = "tmp") -> str:
        name = f"{self.node_name}__{tag}"
        base = name
        i = 1
        while name in self.shapes or name in self.inline_weights:
            i += 1
            name = f"{base}_{i}"
        return name

    def const(self, value, tag: str = "c", dtype=np.float32) -> str:
        arr = np.asarray(value, dtype=dtype)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        name = f"{self.node_name}__c{self._const_i}_{tag}"
        self._const_i += 1
        arr = np.ascontiguousarray(arr)
        self.inline_weights[name] = arr
        self.shapes[name] = tuple(arr.shape)
        dt = {
            np.dtype(np.float32): "float32",
            np.dtype(np.float16): "float16",
            np.dtype(np.int64): "int64",
            np.dtype(np.int32): "int32",
            np.dtype(np.int8): "int8",
            np.dtype(np.uint8): "uint8",
            np.dtype(np.bool_): "bool",
        }.get(arr.dtype, "float32")
        self.dtypes[name] = dt
        return name

    def op(self, ir_type: str, inputs: list[str], output: str | None = None,
           attrs: dict | None = None, shape: tuple | None = None,
           dtype: str | None = None) -> str:
        out = output or self.node_name
        self.ops.append(LoweredOp(ir_type, list(inputs), [out], dict(attrs or {})))
        self.shapes[out] = tuple(shape if shape is not None else self.out_shape)
        self.dtypes[out] = dtype or self.out_dtype
        return out

    def finish(self) -> LoweredNode:
        if not self.ops:
            raise LoweringUnsupported("lowering 没有产出任何 IR op")
        return LoweredNode(
            node=self.node_name,
            ops=self.ops,
            shapes=self.shapes,
            dtypes=self.dtypes,
            inline_weights=self.inline_weights,
        )


def _operand(b: _Builder, v, what: str, *, allow_scalar: bool = True) -> str:
    """FX 节点直接引用；标量/单元素常量变成内存 inline weight。"""
    if _is_node(v):
        return v.name
    if allow_scalar and isinstance(v, (int, float, bool, np.number)):
        return b.const(float(v), tag=what)
    if allow_scalar and hasattr(v, "detach") and hasattr(v, "shape"):
        arr = v.detach().cpu().numpy()
        if arr.size == 1:
            return b.const(arr.astype(np.float32).reshape(1), tag=what)
    raise LoweringUnsupported(f"{what} 不是张量节点或标量: {type(v).__name__}")


def _tensor_node(v, what: str):
    if not _is_node(v):
        raise LoweringUnsupported(f"{what} 不是 FX 张量节点")
    return v


def _arg_shape(v, what: str = "输入") -> tuple:
    if _is_node(v):
        val = v.meta.get("val") if hasattr(v, "meta") else None
        return _static_shape(val, f"{what} {v.name}")
    if hasattr(v, "shape"):
        return tuple(int(d) for d in v.shape)
    raise LoweringUnsupported(f"{what} 没有静态 shape")


def _pair(v, what: str, default=1) -> list[int]:
    if v is None:
        return [int(default), int(default)]
    if isinstance(v, (int, np.integer)):
        return [int(v), int(v)]
    if isinstance(v, (list, tuple)):
        vals = [int(x) for x in v]
        if len(vals) == 1:
            return [vals[0], vals[0]]
        if len(vals) == 2:
            return vals
    raise LoweringUnsupported(f"{what} 不是 1/2 元组: {v!r}")


def _dims(v, what: str) -> list[int]:
    if isinstance(v, (int, np.integer)):
        return [int(v)]
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    raise LoweringUnsupported(f"{what} 不是 dim 列表: {v!r}")


_REGISTRY: dict[str, Callable] = {}


def register(*names: str):
    def deco(fn):
        for nm in names:
            _REGISTRY[nm] = fn
        return fn
    return deco


# ---------------------------------------------------------------------------
# 线性层 / 矩阵乘
# ---------------------------------------------------------------------------

@register("linear.default", "linear")
def _lower_linear(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "input"), "x")
    w = _tensor_node(_arg(args, node.kwargs, 1, "weight"), "linear weight")
    if w.name not in weights:
        raise LoweringUnsupported("linear 权重不是 lifted parameter/buffer")
    inputs = [x, w.name]
    bias = _arg(args, node.kwargs, 2, "bias")
    if bias is not None:
        bn = _tensor_node(bias, "linear bias")
        if bn.name not in weights:
            raise LoweringUnsupported("linear bias 不是 lifted parameter/buffer")
        inputs.append(bn.name)
    b.op("Gemm", inputs, attrs={"transB": 1, "alpha": 1.0, "beta": 1.0})
    return b.finish()


@register("addmm.default", "addmm")
def _lower_addmm(node, weights):
    b = _Builder(node, weights)
    args = node.args
    bias = _tensor_node(_arg(args, node.kwargs, 0, "self"), "addmm bias")
    a = _operand(b, _arg(args, node.kwargs, 1, "mat1"), "mat1")
    c = _operand(b, _arg(args, node.kwargs, 2, "mat2"), "mat2")
    alpha = float(node.kwargs.get("alpha", args[3] if len(args) > 3 else 1.0))
    beta = float(node.kwargs.get("beta", args[4] if len(args) > 4 else 1.0))
    b.op("Gemm", [a, c, bias.name],
         attrs={"transB": 0, "alpha": alpha, "beta": beta})
    return b.finish()


def _lower_matmul_common(node, weights):
    b = _Builder(node, weights)
    args = node.args
    a = _operand(b, _arg(args, node.kwargs, 0, "self"), "a")
    c = _operand(b, _arg(args, node.kwargs, 1, "other"), "b")
    b.op("MatMul", [a, c], attrs={"transpose_a": False, "transpose_b": False})
    return b.finish()


for _nm in ("mm.default", "mm", "matmul.default", "matmul", "bmm.default", "bmm"):
    _REGISTRY[_nm] = _lower_matmul_common


# ---------------------------------------------------------------------------
# 逐点 / 激活
# ---------------------------------------------------------------------------

def _lower_unary(ir_type: str):
    def fn(node, weights):
        b = _Builder(node, weights)
        x = _operand(b, _arg(node.args, node.kwargs, 0, "self", node.args[0] if node.args else None), "x")
        b.op(ir_type, [x])
        return b.finish()
    return fn


for _nm, _ir in {
    "relu.default": "Relu", "relu": "Relu",
    "sigmoid.default": "Sigmoid", "sigmoid": "Sigmoid",
    "tanh.default": "Tanh", "tanh": "Tanh",
    "erf.default": "Erf", "erf": "Erf",
    "exp.default": "Exp", "exp": "Exp",
    "sqrt.default": "Sqrt", "sqrt": "Sqrt",
    "abs.default": "Abs", "abs": "Abs",
    "neg.default": "Neg", "neg": "Neg",
    # 故意保留 Sin：能力表没有 Sin，切分时会给出明确的能力表拒绝原因并回退。
    "sin.default": "Sin", "sin": "Sin",
}.items():
    _REGISTRY[_nm] = _lower_unary(_ir)


@register("silu.default", "silu")
def _lower_silu(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    sig = b._tmp("sig")
    b.op("Sigmoid", [x], sig)
    b.op("Mul", [x, sig], node.name)
    return b.finish()


@register("gelu.default", "gelu")
def _lower_gelu(node, weights):
    b = _Builder(node, weights)
    args = node.args
    approx = _arg(args, node.kwargs, 1, "approximate", "none")
    if approx not in (None, "none"):
        raise LoweringUnsupported(f"gelu approximate={approx!r} 暂不支持")
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    c1 = b.const(0.7071067811865476, "inv_sqrt2")
    one = b.const(1.0, "one")
    half = b.const(0.5, "half")
    m1 = b._tmp("m1")
    e1 = b._tmp("e1")
    a1 = b._tmp("a1")
    m2 = b._tmp("m2")
    b.op("Mul", [x, c1], m1)
    b.op("Erf", [m1], e1)
    b.op("Add", [e1, one], a1)
    b.op("Mul", [x, a1], m2)
    b.op("Mul", [m2, half], node.name)
    return b.finish()


def _lower_binary(ir_type: str):
    def fn(node, weights):
        b = _Builder(node, weights)
        args = node.args
        if ir_type == "Add":
            alpha = float(node.kwargs.get("alpha", args[2] if len(args) > 2 else 1.0))
            if alpha != 1.0:
                raise LoweringUnsupported("add 的 alpha 非 1 暂不展开")
        a = _operand(b, _arg(args, node.kwargs, 0, "self"), "a")
        c = _operand(b, _arg(args, node.kwargs, 1, "other"), "b")
        b.op(ir_type, [a, c])
        return b.finish()
    return fn


for _nm, _ir in {
    "add.Tensor": "Add", "add.default": "Add",
    "sub.Tensor": "Sub", "sub.default": "Sub",
    "mul.Tensor": "Mul", "mul.default": "Mul",
    "div.Tensor": "Div", "div.default": "Div",
}.items():
    _REGISTRY[_nm] = _lower_binary(_ir)


@register("mean.dim", "mean.default")
def _lower_mean(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    attrs: dict = {}
    if _op_key(node).startswith("mean.dim"):
        dims = _arg(args, node.kwargs, 1, "dim")
        keepdim = bool(_arg(args, node.kwargs, 2, "keepdim", False))
        if dims is not None:
            dl = _dims(dims, "mean dim")
            if dl:
                attrs["axes"] = dl
        attrs["keepdims"] = int(keepdim)
    else:
        attrs["keepdims"] = int(bool(node.kwargs.get("keepdim", False)))
    b.op("ReduceMean", [x], attrs=attrs)
    return b.finish()


@register("softmax.int", "softmax.default")
def _lower_softmax(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    dim = int(_arg(args, node.kwargs, 1, "dim", -1))
    dtype = _arg(args, node.kwargs, 2, "dtype")
    if dtype is not None and "float" not in str(dtype):
        raise LoweringUnsupported(f"softmax dtype={dtype} 暂不支持")
    in_shape = _arg_shape(_arg(args, node.kwargs, 0, "self"), "softmax 输入")
    if in_shape:
        dim = dim % len(in_shape)
    b.op("Softmax", [x], attrs={"axis": dim})
    return b.finish()


# ---------------------------------------------------------------------------
# 形状 / 布局
# ---------------------------------------------------------------------------

@register("view.default", "view", "_unsafe_view.default", "_unsafe_view",
          "reshape.default", "reshape")
def _lower_reshape(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("Reshape", [x], attrs={"shape": list(b.out_shape)})
    return b.finish()


@register("flatten.using_ints", "flatten.default")
def _lower_flatten(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "flatten 输入")
    nd = len(in_shape)
    start = int(_arg(args, node.kwargs, 1, "start_dim", 0))
    end = int(_arg(args, node.kwargs, 2, "end_dim", -1))
    if start < 0:
        start += nd
    if end < 0:
        end += nd
    if end != nd - 1:
        raise LoweringUnsupported("flatten end_dim 非最后一维暂不展开")
    if not (0 <= start < nd):
        raise LoweringUnsupported(f"flatten start_dim={start} 越界")
    b.op("Flatten", [x], attrs={"axis": start})
    return b.finish()


@register("transpose.int", "transpose.dimname")
def _lower_transpose(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "transpose 输入")
    nd = len(in_shape)
    d0 = int(_arg(args, node.kwargs, 1, "dim0"))
    d1 = int(_arg(args, node.kwargs, 2, "dim1"))
    if d0 < 0:
        d0 += nd
    if d1 < 0:
        d1 += nd
    if not (0 <= d0 < nd and 0 <= d1 < nd):
        raise LoweringUnsupported(f"transpose dims out of range: {d0}, {d1}")
    perm = list(range(nd))
    perm[d0], perm[d1] = perm[d1], perm[d0]
    b.op("Transpose", [x], attrs={"perm": perm})
    return b.finish()


@register("permute.default", "permute")
def _lower_permute(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "permute 输入")
    nd = len(in_shape)
    dims = [int(d) % nd for d in _dims(_arg(args, node.kwargs, 1, "dims"), "permute dims")]
    if sorted(dims) != list(range(nd)):
        raise LoweringUnsupported(f"permute dims 非合法排列: {dims}")
    b.op("Transpose", [x], attrs={"perm": dims})
    return b.finish()


@register("unsqueeze.default", "unsqueeze")
def _lower_unsqueeze(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "unsqueeze 输入")
    nd = len(in_shape)
    dim = int(_arg(args, node.kwargs, 1, "dim"))
    if dim < 0:
        dim += nd + 1
    if not (0 <= dim <= nd):
        raise LoweringUnsupported(f"unsqueeze dim={dim} 越界")
    b.op("Unsqueeze", [x], attrs={"axes": [dim]})
    return b.finish()


@register("squeeze.default", "squeeze")
def _lower_squeeze(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "squeeze 输入")
    if len(args) > 1 and args[1] is not None:
        dims = int(args[1])
        if dims < 0:
            dims += len(in_shape)
        axes = [dims]
    elif "dim" in node.kwargs and node.kwargs["dim"] is not None:
        dims = int(node.kwargs["dim"])
        if dims < 0:
            dims += len(in_shape)
        axes = [dims]
    else:
        axes = [i for i, d in enumerate(in_shape) if d == 1]
    b.op("Squeeze", [x], attrs={"axes": axes})
    return b.finish()


@register("squeeze.dim")
def _lower_squeeze_dim(node, weights):
    return _lower_squeeze(node, weights)


@register("cat.default", "cat")
def _lower_cat(node, weights):
    b = _Builder(node, weights)
    args = node.args
    seq = _arg(args, node.kwargs, 0, "tensors")
    if not isinstance(seq, (list, tuple)) or not seq:
        raise LoweringUnsupported("cat 输入不是非空序列")
    inputs = []
    for v in seq:
        inputs.append(_operand(b, v, "cat 输入"))
    dim = int(_arg(args, node.kwargs, 1, "dim", 0))
    first_shape = _arg_shape(seq[0], "cat 输入")
    if first_shape:
        dim = dim % len(first_shape)
    b.op("Concat", inputs, attrs={"axis": dim})
    return b.finish()


# ---------------------------------------------------------------------------
# 卷积 / 归一化 / 池化
# ---------------------------------------------------------------------------

@register("conv2d.default", "conv2d")
def _lower_conv2d(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    w = _tensor_node(_arg(args, node.kwargs, 1, "weight"), "conv2d weight")
    if w.name not in weights:
        raise LoweringUnsupported("conv2d 权重不是 lifted parameter/buffer")
    w_shape = _arg_shape(w, "conv2d weight")
    if len(w_shape) != 4:
        raise LoweringUnsupported(f"conv2d 权重不是 4D: {w_shape}")
    stride = _pair(_arg(args, node.kwargs, 3, "stride", 1), "conv2d stride")
    padding = _arg(args, node.kwargs, 4, "padding", 0)
    if isinstance(padding, str):
        raise LoweringUnsupported(f"conv2d padding={padding!r} 暂不支持")
    pad = _pair(padding, "conv2d padding", 0)
    dilation = _pair(_arg(args, node.kwargs, 5, "dilation", 1), "conv2d dilation")
    groups = int(_arg(args, node.kwargs, 6, "groups", 1))
    inputs = [x, w.name]
    bias = _arg(args, node.kwargs, 2, "bias")
    if bias is not None:
        bn = _tensor_node(bias, "conv2d bias")
        if bn.name not in weights:
            raise LoweringUnsupported("conv2d bias 不是 lifted parameter/buffer")
        inputs.append(bn.name)
    b.op("Conv", inputs, attrs={
        "strides": stride,
        "pads": [pad[0], pad[1], pad[0], pad[1]],
        "dilations": dilation,
        "group": groups,
        "kernel_shape": [int(w_shape[2]), int(w_shape[3])],
        "auto_pad": "NOTSET",
    })
    return b.finish()


def _norm_scale_bias(b: _Builder, weight, bias, channels: int):
    if weight is None:
        wname = b.const(np.ones(channels, dtype=np.float32), "ones_scale")
    else:
        wnode = _tensor_node(weight, "norm weight")
        wname = wnode.name
    if bias is None:
        bname = b.const(np.zeros(channels, dtype=np.float32), "zeros_bias")
    else:
        bnode = _tensor_node(bias, "norm bias")
        bname = bnode.name
    return wname, bname


@register("group_norm.default", "group_norm")
def _lower_group_norm(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "group_norm 输入")
    if len(in_shape) < 2:
        raise LoweringUnsupported("group_norm 输入维度不足")
    channels = int(in_shape[1])
    groups = int(_arg(args, node.kwargs, 1, "num_groups"))
    eps = float(_arg(args, node.kwargs, 4, "eps", 1e-5))
    wname, bname = _norm_scale_bias(
        b,
        _arg(args, node.kwargs, 2, "weight"),
        _arg(args, node.kwargs, 3, "bias"),
        channels,
    )
    b.op("GroupNormalization", [x, wname, bname],
         attrs={"num_groups": groups, "epsilon": eps})
    return b.finish()


@register("layer_norm.default", "layer_norm")
def _lower_layer_norm(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "layer_norm 输入")
    norm_shape = _dims(_arg(args, node.kwargs, 1, "normalized_shape"), "normalized_shape")
    if not norm_shape or len(norm_shape) > len(in_shape):
        raise LoweringUnsupported(f"layer_norm normalized_shape 非法: {norm_shape}")
    axis = len(in_shape) - len(norm_shape)
    n_elem = int(np.prod(norm_shape))
    eps = float(_arg(args, node.kwargs, 4, "eps", 1e-5))
    wname, bname = _norm_scale_bias(
        b,
        _arg(args, node.kwargs, 2, "weight"),
        _arg(args, node.kwargs, 3, "bias"),
        n_elem,
    )
    b.op("LayerNormalization", [x, wname, bname],
         attrs={"axis": axis, "epsilon": eps})
    return b.finish()


@register("max_pool2d.default", "max_pool2d")
def _lower_max_pool2d(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    kernel = _pair(_arg(args, node.kwargs, 1, "kernel_size"), "max_pool2d kernel")
    stride_arg = _arg(args, node.kwargs, 2, "stride")
    stride = kernel if stride_arg is None else _pair(stride_arg, "max_pool2d stride")
    pad_arg = _arg(args, node.kwargs, 3, "padding", 0)
    pad = _pair(pad_arg, "max_pool2d padding", 0)
    dil = _pair(_arg(args, node.kwargs, 4, "dilation", 1), "max_pool2d dilation")
    ceil_mode = bool(_arg(args, node.kwargs, 5, "ceil_mode", False))
    if dil != [1, 1] or ceil_mode:
        raise LoweringUnsupported("max_pool2d 的 dilation/ceil_mode 暂不展开")
    b.op("MaxPool", [x], attrs={
        "kernel_shape": kernel,
        "strides": stride,
        "pads": [pad[0], pad[1], pad[0], pad[1]],
        "auto_pad": "NOTSET",
    })
    return b.finish()


@register("batch_norm.default", "batch_norm")
def _lower_batch_norm(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "input"), "x")
    training = bool(_arg(args, node.kwargs, 5, "training", False))
    if training:
        raise LoweringUnsupported("batch_norm training=True 暂不展开")
    names = []
    for idx, nm in ((1, "weight"), (2, "bias"), (3, "running_mean"), (4, "running_var")):
        v = _arg(args, node.kwargs, idx, nm)
        vn = _tensor_node(v, f"batch_norm {nm}")
        if vn.name not in weights:
            raise LoweringUnsupported(f"batch_norm {nm} 不是 lifted parameter/buffer")
        names.append(vn.name)
    eps = float(_arg(args, node.kwargs, 7, "eps", 1e-5))
    b.op("BatchNormalization", [x, *names], attrs={"epsilon": eps})
    return b.finish()


@register("rsqrt.default", "rsqrt")
def _lower_rsqrt(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    one = b.const(1.0, "one")
    sq = b._tmp("sqrt")
    b.op("Sqrt", [x], sq)
    b.op("Div", [one, sq], node.name)
    return b.finish()


@register("avg_pool2d.default", "avg_pool2d")
def _lower_avg_pool2d(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    kernel = _pair(_arg(args, node.kwargs, 1, "kernel_size"), "avg_pool2d kernel")
    stride_arg = _arg(args, node.kwargs, 2, "stride")
    stride = kernel if stride_arg is None else _pair(stride_arg, "avg_pool2d stride")
    pad = _pair(_arg(args, node.kwargs, 3, "padding", 0), "avg_pool2d padding", 0)
    ceil_mode = bool(_arg(args, node.kwargs, 4, "ceil_mode", False))
    count_include_pad = bool(_arg(args, node.kwargs, 5, "count_include_pad", True))
    divisor = _arg(args, node.kwargs, 6, "divisor_override")
    if ceil_mode or divisor is not None:
        raise LoweringUnsupported("avg_pool2d 的 ceil_mode/divisor_override 暂不展开")
    b.op("AveragePool", [x], attrs={
        "kernel_shape": kernel,
        "strides": stride,
        "pads": [pad[0], pad[1], pad[0], pad[1]],
        "count_include_pad": int(count_include_pad),
        "auto_pad": "NOTSET",
    })
    return b.finish()


def _lower_upsample(node, weights, mode: str):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "upsample 输入")
    out_shape = b.out_shape
    if len(in_shape) != 4 or len(out_shape) != 4:
        raise LoweringUnsupported(f"仅支持 4D upsample，收到 {in_shape} -> {out_shape}")
    scales = [1.0, 1.0,
              float(out_shape[2]) / float(in_shape[2]),
              float(out_shape[3]) / float(in_shape[3])]
    sc = b.const(np.asarray(scales, dtype=np.float32), "scales", dtype=np.float32)
    if mode == "nearest":
        attrs = {
            "mode": "nearest",
            "coordinate_transformation_mode": "asymmetric",
            "nearest_mode": "floor",
        }
    else:
        align = bool(_arg(args, node.kwargs, 2, "align_corners", False))
        attrs = {
            "mode": "linear",
            "coordinate_transformation_mode": "align_corners" if align else "half_pixel",
            "nearest_mode": "round_prefer_floor",
        }
    b.op("Resize", [x, sc], attrs=attrs)
    return b.finish()


@register("upsample_nearest2d.vec", "upsample_nearest2d.default", "upsample_nearest2d")
def _lower_upsample_nearest(node, weights):
    return _lower_upsample(node, weights, "nearest")


@register("upsample_bilinear2d.vec", "upsample_bilinear2d.default", "upsample_bilinear2d")
def _lower_upsample_bilinear(node, weights):
    return _lower_upsample(node, weights, "linear")


@register("expand.default", "expand")
def _lower_expand(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    shape = b.const(np.asarray(list(b.out_shape), dtype=np.int64), "shape", dtype=np.int64)
    b.op("Expand", [x, shape])
    return b.finish()


def _add_slice_op(b: _Builder, x: str, starts, ends, axes, steps,
                  output: str | None = None, shape: tuple | None = None):
    starts_l = [int(v) for v in starts]
    ends_l = [int(v) for v in ends]
    axes_l = [int(v) for v in axes]
    steps_l = [int(v) for v in steps]
    st = b.const(np.asarray(starts_l, dtype=np.int64), "st", dtype=np.int64)
    en = b.const(np.asarray(ends_l, dtype=np.int64), "en", dtype=np.int64)
    ax = b.const(np.asarray(axes_l, dtype=np.int64), "ax", dtype=np.int64)
    sp = b.const(np.asarray(steps_l, dtype=np.int64), "sp", dtype=np.int64)
    return b.op("Slice", [x, st, en, ax, sp], output, attrs={
        "starts": starts_l, "ends": ends_l, "axes": axes_l, "steps": steps_l,
    }, shape=shape)


@register("slice.Tensor", "slice.default")
def _lower_slice(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "slice 输入")
    nd = len(in_shape)
    dim = int(_arg(args, node.kwargs, 1, "dim")) % nd
    dim_size = int(in_shape[dim])
    start = _arg(args, node.kwargs, 2, "start")
    end = _arg(args, node.kwargs, 3, "end")
    step = _arg(args, node.kwargs, 4, "step", 1)
    step = 1 if step is None else int(step)
    if step <= 0:
        raise LoweringUnsupported("slice step <= 0 暂不展开")
    start = 0 if start is None else int(start)
    end = dim_size if end is None else int(end)
    if start < 0:
        start += dim_size
    if end < 0:
        end += dim_size
    start = max(0, min(start, dim_size))
    end = max(0, min(end, dim_size))
    if end < start:
        end = start
    _add_slice_op(b, x, [start], [end], [dim], [step])
    return b.finish()


@register("select.int", "select")
def _lower_select(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "select 输入")
    nd = len(in_shape)
    dim = int(_arg(args, node.kwargs, 1, "dim")) % nd
    dim_size = int(in_shape[dim])
    idx = int(_arg(args, node.kwargs, 2, "index"))
    if idx < 0:
        idx += dim_size
    if not (0 <= idx < dim_size):
        raise LoweringUnsupported(f"select index={idx} 越界")
    mid_shape = list(in_shape)
    mid_shape[dim] = 1
    mid = b._tmp("sel")
    _add_slice_op(b, x, [idx], [idx + 1], [dim], [1], output=mid, shape=tuple(mid_shape))
    b.op("Squeeze", [mid], node.name, attrs={"axes": [dim]})
    return b.finish()


@register("gather.default", "gather")
def _lower_gather(node, weights):
    # torch.gather 的输出形状 = index.shape（逐 batch 元素选择），而 ONNX/IR Gather
    # 是「data[:axis] + index.shape + data[axis+1:]」的拼接语义，两者不是同一个算子。
    # embedding 已单独映射成合法的 axis=0 Gather；普通 gather 先回退，避免静默错形状。
    raise LoweringUnsupported("aten.gather 与 IR Gather 语义不一致，暂回退到 PyTorch")


@register("embedding.default", "embedding")
def _lower_embedding(node, weights):
    b = _Builder(node, weights)
    args = node.args
    w = _tensor_node(_arg(args, node.kwargs, 0, "weight"), "embedding weight")
    if w.name not in weights:
        raise LoweringUnsupported("embedding 权重不是 lifted parameter/buffer")
    idx = _operand(b, _arg(args, node.kwargs, 1, "indices"), "indices")
    b.op("Gather", [w.name, idx], attrs={"axis": 0, "batch_dims": 0})
    return b.finish()


def _lower_pad_common(node, weights, pad, value, mode: str = "constant"):
    if mode != "constant":
        raise LoweringUnsupported(f"pad mode={mode!r} 暂不展开")
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "pad 输入")
    nd = len(in_shape)
    pad_l = _dims(pad, "pad")
    if len(pad_l) % 2 != 0 or len(pad_l) > 2 * nd:
        raise LoweringUnsupported(f"pad 参数长度非法: {pad_l}")
    value = 0.0 if value is None else float(value)
    begins = [0] * nd
    ends = [0] * nd
    for k in range(len(pad_l) // 2):
        dim = nd - 1 - k
        begins[dim] = int(pad_l[2 * k])
        ends[dim] = int(pad_l[2 * k + 1])
    full = begins + ends
    pc = b.const(np.asarray(full, dtype=np.int64), "pads", dtype=np.int64)
    fc = b.const(value, "fill", dtype=np.float32)
    b.op("Pad", [x, pc, fc], attrs={"pads": full, "mode": "constant", "value": value})
    return b.finish()


@register("constant_pad_nd.default", "constant_pad_nd")
def _lower_constant_pad_nd(node, weights):
    args = node.args
    pad = _arg(args, node.kwargs, 1, "pad", [])
    value = _arg(args, node.kwargs, 2, "value", 0.0)
    return _lower_pad_common(node, weights, pad, value, "constant")


@register("pad.default", "pad")
def _lower_pad(node, weights):
    args = node.args
    pad = _arg(args, node.kwargs, 1, "pad", [])
    mode = _arg(args, node.kwargs, 2, "mode", "constant")
    value = _arg(args, node.kwargs, 3, "value", None)
    return _lower_pad_common(node, weights, pad, value, str(mode))


@register("_to_copy.default", "to.dtype")
def _lower_cast(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    x_val_node = _tensor_node(x_val, "cast 输入")
    in_val = x_val_node.meta.get("val") if hasattr(x_val_node, "meta") else None
    if _dtype_name(in_val) != b.out_dtype:
        raise LoweringUnsupported(
            f"cast {_dtype_name(in_val)}->{b.out_dtype} 暂不展开")
    # 同精度 cast 等价于恒等；用 Reshape 同 shape 走已校准的 IR 路径。
    b.op("Reshape", [x], attrs={"shape": list(b.out_shape)})
    return b.finish()


def _lower_const_fill(node, weights, fill) -> LoweredNode:
    b = _Builder(node, weights)
    arr = np.full(b.out_shape, fill, dtype=np.float32)
    c = b.const(arr, "fill", dtype=np.float32)
    b.op("Identity", [c])
    return b.finish()


@register("zeros.default", "zeros")
def _lower_zeros(node, weights):
    return _lower_const_fill(node, weights, 0.0)


@register("ones.default", "ones")
def _lower_ones(node, weights):
    return _lower_const_fill(node, weights, 1.0)


@register("full.default", "full")
def _lower_full(node, weights):
    args = node.args
    fill = _arg(args, node.kwargs, 1, "fill_value")
    if not isinstance(fill, (int, float, bool, np.number)):
        raise LoweringUnsupported("full 的 fill_value 不是标量")
    return _lower_const_fill(node, weights, float(fill))


@register("arange.start_step", "arange.start", "arange.default", "arange")
def _lower_arange(node, weights):
    b = _Builder(node, weights)
    args = node.args
    key = _op_key(node)
    if key.startswith("arange.start_step"):
        start = float(_arg(args, node.kwargs, 0, "start"))
        end = float(_arg(args, node.kwargs, 1, "end"))
        step = float(_arg(args, node.kwargs, 2, "step", 1))
    elif key.startswith("arange.start"):
        start = float(_arg(args, node.kwargs, 0, "start"))
        end = float(_arg(args, node.kwargs, 1, "end"))
        step = 1.0
    else:
        end = float(_arg(args, node.kwargs, 0, "end"))
        start, step = 0.0, 1.0
    arr = np.arange(start, end, step, dtype=np.float32).reshape(b.out_shape)
    c = b.const(np.ascontiguousarray(arr), "arange", dtype=np.float32)
    b.op("Identity", [c])
    return b.finish()


@register("<built-in function getitem>", "operator.getitem", "getitem")
def _lower_getitem_split(node, weights):
    """torch.split/chunk 的 getitem：直接对原输入做一段 Slice。"""
    args = node.args
    if len(args) < 2:
        raise LoweringUnsupported("getitem 参数不足")
    producer = args[0]
    if not _is_node(producer):
        raise LoweringUnsupported("getitem 不是 split/chunk 输出")
    idx = int(args[1])
    pkey = _op_key(producer)
    pa = producer.args
    if pkey in ("split.Tensor", "split"):
        base = pa[0]
        chunk = int(pa[1])
        dim = int(pa[2]) if len(pa) > 2 and pa[2] is not None else 0
        in_shape = _arg_shape(base, "split 输入")
        dim %= len(in_shape)
        dim_size = int(in_shape[dim])
        start = idx * chunk
        end = min(start + chunk, dim_size)
        if chunk <= 0 or start >= dim_size:
            raise LoweringUnsupported(f"split 第 {idx} 段不存在")
    elif pkey in ("split_with_sizes.default", "split_with_sizes"):
        base = pa[0]
        sizes = _dims(pa[1], "split sizes")
        dim = int(pa[2]) if len(pa) > 2 and pa[2] is not None else 0
        in_shape = _arg_shape(base, "split 输入")
        dim %= len(in_shape)
        if idx < 0 or idx >= len(sizes):
            raise LoweringUnsupported(f"split 第 {idx} 段不存在")
        start = sum(sizes[:idx])
        end = start + int(sizes[idx])
    elif pkey in ("chunk.default", "chunk"):
        base = pa[0]
        chunks = int(pa[1])
        dim = int(pa[2]) if len(pa) > 2 and pa[2] is not None else 0
        in_shape = _arg_shape(base, "chunk 输入")
        dim %= len(in_shape)
        dim_size = int(in_shape[dim])
        if chunks <= 0:
            raise LoweringUnsupported("chunk 段数必须 > 0")
        chunk = (dim_size + chunks - 1) // chunks
        start = idx * chunk
        end = min(start + chunk, dim_size)
        if chunk <= 0 or start >= dim_size:
            raise LoweringUnsupported(f"chunk 第 {idx} 段不存在")
    else:
        raise LoweringUnsupported(f"getitem 的生产者不是 split/chunk: {pkey}")

    b = _Builder(node, weights)
    x = _operand(b, base, "x")
    _add_slice_op(b, x, [start], [end], [dim], [1])
    return b.finish()


_ALLOWED_TENSOR_DTYPES = {
    "float32", "float16", "int64", "int32", "int8", "uint8", "bool",
}


def _iter_tensor_nodes(value, out: list) -> None:
    if hasattr(value, "op") and hasattr(value, "name"):
        out.append(value)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _iter_tensor_nodes(v, out)
    elif isinstance(value, dict):
        for v in value.values():
            _iter_tensor_nodes(v, out)


def _guard_input_dtypes(node) -> None:
    """拒绝 bf16/f64/complex 等 NPU IR 无法无损承载的输入 dtype。

    X3 约束：混合精度模型不能把权重/激活静默截断成 f32 后在 NPU 上算；
    不能安全 lower 的节点交给 PyTorch fallback。
    """
    refs: list = []
    _iter_tensor_nodes(node.args, refs)
    _iter_tensor_nodes(node.kwargs, refs)
    seen = set()
    for ref in refs:
        if ref.name in seen:
            continue
        seen.add(ref.name)
        val = ref.meta.get("val") if hasattr(ref, "meta") else None
        dt = _dtype_name(val)
        if dt not in _ALLOWED_TENSOR_DTYPES:
            raise LoweringUnsupported(
                f"输入 {ref.name} dtype={dt} 暂不支持（混合精度不静默截断，回退 PyTorch）"
            )


def lower_aten(node, weight_arrays: dict[str, np.ndarray]) -> LoweredNode:
    """按 ``aten::<op>.<overload>`` 注册表翻译一个 FX 节点。"""
    key = _op_key(node)
    fn = _REGISTRY.get(key)
    if fn is None:
        raise LoweringUnsupported(f"未适配的 ATen 算子 {key}")
    _guard_input_dtypes(node)
    try:
        return fn(node, weight_arrays)
    except LoweringUnsupported:
        raise
    except Exception as exc:  # 参数形态超出预期时按不支持回退，别拖垮整张图
        raise LoweringUnsupported(f"lowering {key} 失败: {exc}") from exc


def supported_keys() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


__all__ = ["LoweredNode", "LoweredOp", "LoweringUnsupported", "lower_aten", "supported_keys"]
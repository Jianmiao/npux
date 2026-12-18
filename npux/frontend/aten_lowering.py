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


def _expand_to(b, name: str, shape, target, dtype=None, tag: str = "bcs") -> str:
    """把张量显式 Expand 到目标形状（IR 的隐式广播只对标量可靠）。"""
    if tuple(shape) == tuple(target):
        return name
    t = b.const(np.asarray(list(target), dtype=np.int64), tag, dtype=np.int64)
    out = b._tmp("exp")
    b.op("Expand", [name, t], out, shape=tuple(target), dtype=dtype)
    return out


def _broadcast_pair(b, a: str, ashape, c: str, cshape, dtype=None):
    """两个操作数形状不同时显式补 Expand；标量（元素数 ≤1）交给 IR 自己广播。"""
    if tuple(ashape) == tuple(cshape):
        return a, c
    if int(np.prod(ashape)) <= 1 or int(np.prod(cshape)) <= 1:
        return a, c
    try:
        tgt = tuple(np.broadcast_shapes(tuple(ashape), tuple(cshape)))
    except ValueError:
        raise LoweringUnsupported(f"广播形状不兼容: {ashape} vs {cshape}") from None
    return (_expand_to(b, a, ashape, tgt, dtype),
            _expand_to(b, c, cshape, tgt, dtype))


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
        # X8-1：布尔节点只在「数值掩码」模式下允许——此时它的 IR 表示是 0/1 的
        # float16/float32，而不是真正的 i1（vpux 建不出布尔链）。是否允许由
        # torch_export 的分区器打 meta 标记决定：只有当该布尔值的所有消费者都是
        # where/masked_fill、且它不是图输出时才会打上。
        self.mask_mode = False
        self.mask_dtype = None
        # 整型输出（int64 索引常量等）：NPU 上没有 i64 激活，统一按 i32 承载
        self.int_mode = False
        meta = getattr(node, "meta", {}) or {}
        if self.out_dtype == "bool":
            if not meta.get("npux_mask_node"):
                raise LoweringUnsupported("输出 dtype bool 暂不支持（仅 where/masked_fill 掩码位置例外）")
            self.mask_mode = True
            self.mask_dtype = meta.get("npux_mask_dtype") or "float16"
            self.out_dtype = self.mask_dtype
        elif self.out_dtype in ("int64", "int32", "int8", "uint8"):
            self.int_mode = True
            self.out_dtype = "int32"
        elif self.out_dtype not in ("float32", "float16"):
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
    a_val = _arg(args, node.kwargs, 0, "self")
    c_val = _arg(args, node.kwargs, 1, "other")
    a = _operand(b, a_val, "a")
    c = _operand(b, c_val, "c")
    c = _dedupe_matmul_rhs(b, a, c, c_val)
    b.op("MatMul", [a, c], attrs={"transpose_a": False, "transpose_b": False})
    return b.finish()


def _dedupe_matmul_rhs(b: _Builder, a: str, c: str, c_val) -> str:
    """MatMul 两个端口同名时直接拒绝。

    实测（2026-12-18）：`x @ x` 被 vpux 折成 xᵀx——形状对、值全错（cos 0.31，
    输出还对称）。插 Reshape/`x*(1.0)`/`x+0` 都拦不住，编译器会把它们折回同一个
    张量，所以只能不给它这个机会：重名就回退 PyTorch，宁可少跑一段也不出错值。

    `x @ x.T`、`x.T @ x`、q·kᵀ（sdpa）都没问题——Transpose 之后是两个不同的张量。
    """
    if a != c:
        return c
    raise LoweringUnsupported(
        "MatMul 两个操作数是同一个张量（vpux 会折成 xᵀx，实测错值），回退 PyTorch"
    )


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
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    if approx in (None, "none"):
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
    if approx != "tanh":
        raise LoweringUnsupported(f"gelu approximate={approx!r} 暂不支持")
    # tanh 近似：0.5x(1+tanh(√(2/π)(x+0.044715x³)))，全走已校准的 Mul/Add/Tanh/Pow
    half = b.const(0.5, "half")
    one = b.const(1.0, "one")
    c3 = b.const(0.044715, "c3")
    csqrt = b.const(0.7978845608028654, "sqrt_2_over_pi")
    three = b.const(3.0, "three")
    p3 = b._tmp("x3")
    b.op("Pow", [x, three], p3)
    t1 = b._tmp("t1")
    b.op("Mul", [p3, c3], t1)
    t2 = b._tmp("t2")
    b.op("Add", [x, t1], t2)
    t3 = b._tmp("t3")
    b.op("Mul", [t2, csqrt], t3)
    t4 = b._tmp("t4")
    b.op("Tanh", [t3], t4)
    t5 = b._tmp("t5")
    b.op("Add", [t4, one], t5)
    t6 = b._tmp("t6")
    b.op("Mul", [x, t5], t6)
    b.op("Mul", [t6, half], node.name)
    return b.finish()


def _lower_binary(ir_type: str):
    def fn(node, weights):
        b = _Builder(node, weights)
        args = node.args
        if ir_type in ("Add", "Sub"):
            alpha = float(_arg(args, node.kwargs, 2, "alpha", 1.0) or 1.0)
            if alpha != 1.0:
                raise LoweringUnsupported(f"{ir_type} 的 alpha={alpha} 非 1 暂不展开")
        if ir_type == "Div":
            rounding = _arg(args, node.kwargs, 2, "rounding_mode")
            if rounding is not None:
                raise LoweringUnsupported(f"div rounding_mode={rounding} 暂不展开")
        a_val = _arg(args, node.kwargs, 0, "self")
        c_val = _arg(args, node.kwargs, 1, "other")
        a = _operand(b, a_val, "a")
        c = _operand(b, c_val, "b")
        shapes = None
        try:
            shapes = (_arg_shape(a_val, "binary a"), _arg_shape(c_val, "binary b"))
        except LoweringUnsupported:
            shapes = None
        if shapes is not None:
            a, c = _broadcast_pair(b, a, shapes[0], c, shapes[1])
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


def _norm_param(b: _Builder, v, what: str, channels: int, fill: float) -> str:
    """归一化的 scale/bias：None 补默认值；节点直接引用；字面量张量内联成权重。

    X7 放开字面量：`F.batch_norm(x, zeros(C), ones(C))` 这种在导出图里是
    get_attr/tensor 常量，不是 lifted buffer，之前会把整条 batch_norm 打回 CPU。
    """
    if v is None:
        return b.const(np.full(channels, float(fill), dtype=np.float32), what)
    if _is_node(v):
        return v.name
    if hasattr(v, "detach"):
        arr = v.detach().cpu().numpy().astype(np.float32).reshape(-1)
        return b.const(arr, what)
    if isinstance(v, (list, tuple, np.ndarray)):
        return b.const(np.asarray(v, dtype=np.float32).reshape(-1), what)
    raise LoweringUnsupported(f"{what} 既不是张量节点也不是常量: {type(v).__name__}")


def _norm_scale_bias(b: _Builder, weight, bias, channels: int):
    wname = _norm_param(b, weight, "ones_scale", channels, 1.0)
    bname = _norm_param(b, bias, "zeros_bias", channels, 0.0)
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
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    training = bool(_arg(args, node.kwargs, 5, "training", False))
    if training:
        raise LoweringUnsupported("batch_norm training=True 暂不展开")
    in_shape = _arg_shape(x_val, "batch_norm 输入")
    channels = int(in_shape[1]) if len(in_shape) > 1 else 1
    names = []
    for idx, nm, fill in ((1, "weight", 1.0), (2, "bias", 0.0),
                          (3, "running_mean", 0.0), (4, "running_var", 1.0)):
        v = _arg(args, node.kwargs, idx, nm)
        names.append(_norm_param(b, v, f"{nm}", channels, fill))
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


@register("expand_as.default", "expand_as")
def _lower_expand_as(node, weights):
    """expand_as 就是按本节点的目标 shape 做 Expand（F.normalize 里很常见）。"""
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
    """torch.gather 是逐元素语义 → IR ``GatherElements``（不是 ONNX 的 Gather）。

    ``out[i][j] = data[.. idx[i][j] 沿 dim ..]``：索引与 data 同秩，输出形状 =
    index 形状，正好对上 GatherElements。越界行为 Torch 语义未定义，交给上层保证。
    """
    b = _Builder(node, weights)
    args = node.args
    data_val = _arg(args, node.kwargs, 0, "input")
    dim = int(_arg(args, node.kwargs, 1, "dim"))
    idx_val = _arg(args, node.kwargs, 2, "index")
    data_shape = _arg_shape(data_val, "gather data")
    if dim < 0:
        dim += len(data_shape)
    x = _operand(b, data_val, "data")
    arr = _const_index_array(idx_val, weights)
    if arr is not None:
        # torch.export 把字面量索引放成 lift_fresh_copy/常量链，直接内联成 i32 权重
        idx = b.const(np.ascontiguousarray(arr.astype(np.int32)), "idx", dtype=np.int32)
    elif _is_node(idx_val):
        idx = _operand(b, idx_val, "index")
        dt = b.dtypes.get(idx) or _dtype_name(
            idx_val.meta.get("val") if hasattr(idx_val, "meta") else None)
        if dt not in ("int32", "int64"):
            raise LoweringUnsupported(f"gather index dtype={dt} 不是整型")
    else:
        raise LoweringUnsupported(f"gather index 类型不认识: {type(idx_val).__name__}")
    b.op("GatherElements", [x, idx], attrs={"axis": dim})
    return b.finish()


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
    in_dt = _dtype_name(in_val)
    if in_dt == b.out_dtype:
        # 同精度 cast 等价于恒等；用 Reshape 同 shape 走已校准的 IR 路径。
        b.op("Reshape", [x], attrs={"shape": list(b.out_shape)})
        return b.finish()
    if (in_dt, b.out_dtype) not in {("float32", "float16"), ("float16", "float32")}:
        raise LoweringUnsupported(f"cast {in_dt}->{b.out_dtype} 暂不展开")
    # torch ScalarType：1=float32、10=float16
    b.op("Cast", [x], attrs={"to": 10 if b.out_dtype == "float16" else 1})
    return b.finish()


def _lower_const_fill(node, weights, fill) -> LoweredNode:
    b = _Builder(node, weights)
    dt = np.int32 if b.int_mode else np.float32
    arr = np.full(b.out_shape, fill, dtype=dt)
    c = b.const(arr, "fill", dtype=dt)
    b.op("Identity", [c], dtype=b.out_dtype)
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
    elif pkey in ("max.dim", "min.dim", "max.default", "min.default"):
        # 多输出算子的「只取 values」用法：直接做一次 ReduceMax/ReduceMin。
        # 取 indices（getitem 1）不支持——NPU 侧产不出索引张量。
        if idx != 0:
            raise LoweringUnsupported(f"{pkey} 的 indices 输出暂不支持")
        if pkey in ("max.default", "min.default"):
            dim = None
            keep = False
        else:
            dim = int(pa[1]) if len(pa) > 1 and pa[1] is not None else None
            keep = bool(pa[2]) if len(pa) > 2 else False
        base = pa[0]
        b = _Builder(node, weights)
        x = _operand(b, base, "x")
        attrs: dict = {"keepdims": int(keep)}
        if dim is not None:
            in_shape = _arg_shape(base, "max/min 输入")
            attrs["axes"] = [dim % len(in_shape)]
        b.op("ReduceMax" if pkey.startswith("max") else "ReduceMin", [x], attrs=attrs)
        return b.finish()
    elif pkey in ("adaptive_max_pool2d.default", "adaptive_max_pool2d"):
        if idx != 0:
            raise LoweringUnsupported("adaptive_max_pool2d 的 indices 输出暂不支持")
        out_size = pa[1]
        if isinstance(out_size, (list, tuple)):
            want = [int(v) for v in out_size]
        else:
            want = [int(out_size)] * 2
        if want != [1, 1]:
            raise LoweringUnsupported(f"adaptive_max_pool2d 只支持 (1,1)，收到 {want}")
        base = pa[0]
        b = _Builder(node, weights)
        x = _operand(b, base, "x")
        b.op("ReduceMax", [x],
             attrs={"axes": [-2, -1], "keepdims": 1})
        return b.finish()
    else:
        raise LoweringUnsupported(f"getitem 的生产者不是 split/chunk/max: {pkey}")

    b = _Builder(node, weights)
    x = _operand(b, base, "x")
    _add_slice_op(b, x, [start], [end], [dim], [1])
    return b.finish()


@register("baddbmm.default", "baddbmm")
def _lower_baddbmm(node, weights):
    """baddbmm(inp, a, b) = beta·inp + alpha·(a@b)。"""
    b = _Builder(node, weights)
    args = node.args
    # aten::baddbmm(Tensor self, Tensor batch1, Tensor batch2, *, Scalar beta=1, Scalar alpha=1)
    # beta/alpha 是 keyword-only，位置参数只有 3 个。
    inp = _operand(b, _arg(args, node.kwargs, 0, "self"), "inp")
    a_val = _arg(args, node.kwargs, 1, "batch1")
    c_val = _arg(args, node.kwargs, 2, "batch2")
    a = _operand(b, a_val, "a")
    c = _operand(b, c_val, "b")
    beta = float(node.kwargs.get("beta", 1.0) or 1.0)
    alpha = float(node.kwargs.get("alpha", 1.0) or 1.0)
    mm = b._tmp("mm")
    c = _dedupe_matmul_rhs(b, a, c, c_val)
    b.op("MatMul", [a, c], mm, attrs={"transpose_a": False, "transpose_b": False})
    term = mm
    if alpha != 1.0:
        ac = b.const(alpha, "alpha")
        t2 = b._tmp("scaled")
        b.op("Mul", [term, ac], t2)
        term = t2
    base = inp
    if beta != 1.0:
        bc = b.const(beta, "beta")
        t3 = b._tmp("base")
        b.op("Mul", [base, bc], t3)
        base = t3
    b.op("Add", [base, term], node.name)
    return b.finish()


# ---------------------------------------------------------------------------
# X7：扩大指标覆盖——激活 / 逐元素 / 归约 / 矩阵 / 归一化 / 形状
#
# 原则没变：能拆成已校准原生层就拆（Softplus、Mish、GELU-tanh），
# 能直出一个层就直出（Elo、Selu、HSigmoid、Reduce*），
# 任何一层没过 NPU 能力表，整节点照旧回退 PyTorch，不会静默错。
# ---------------------------------------------------------------------------

def _same_shape_copy(b: _Builder, x: str) -> str:
    """同 shape 的 Reshape：承载 clone/contiguous/detach 这类纯别名语义。

    不用 Identity —— 导出器里的 Identity 只是把输出名改成生产者名，
    跨段时生产者未必在本段内；Reshape 是真实 DMA 层，边界行为可预期。
    """
    return b.op("Reshape", [x], attrs={"shape": list(b.out_shape)})


@register("clone.default", "clone", "contiguous.default", "contiguous",
          "detach.default", "detach", "detach_.default",
          "_assert_tensor_metadata.default")
def _lower_alias_copy(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    _same_shape_copy(b, x)
    return b.finish()


@register("lift_fresh_copy.default")
def _lower_lift_fresh_copy(node, weights):
    """常量张量的 copy_：值直接内联成内存权重，运行时不额外占张量。"""
    b = _Builder(node, weights)
    v = _arg(node.args, node.kwargs, 0, "self")
    if _is_node(v):
        _same_shape_copy(b, _operand(b, v, "x"))
    elif hasattr(v, "detach"):
        arr = v.detach().cpu().numpy().astype(np.float32).reshape(b.out_shape)
        c = b.const(np.ascontiguousarray(arr), "lift")
        b.op("Reshape", [c], attrs={"shape": list(b.out_shape)})
    else:
        raise LoweringUnsupported("lift_fresh_copy 输入既不是节点也不是张量常量")
    return b.finish()


def _lower_like_fill(node, weights, fill: float) -> LoweredNode:
    """zeros_like/ones_like：常量 (1,) + Expand，不按元素数内联权重。"""
    b = _Builder(node, weights)
    v = b.const(float(fill), "fill")
    shape = b.const(np.asarray(list(b.out_shape), dtype=np.int64), "shape", dtype=np.int64)
    b.op("Expand", [v, shape])
    return b.finish()


@register("zeros_like.default", "zeros_like")
def _lower_zeros_like(node, weights):
    return _lower_like_fill(node, weights, 0.0)


@register("ones_like.default", "ones_like")
def _lower_ones_like(node, weights):
    return _lower_like_fill(node, weights, 1.0)


@register("full_like.default", "full_like")
def _lower_full_like(node, weights):
    args = node.args
    fill = _arg(args, node.kwargs, 1, "fill_value")
    if not isinstance(fill, (int, float, bool, np.number)):
        raise LoweringUnsupported("full_like 的 fill_value 不是标量")
    return _lower_like_fill(node, weights, float(fill))


# ---- 激活 ----

@register("hardsigmoid.default", "hardsigmoid")
def _lower_hardsigmoid(node, weights):
    """torch: clamp(x/6+0.5, 0, 1) → IR alpha=1/6, beta=0.5。"""
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("HardSigmoid", [x], attrs={"alpha": 1.0 / 6.0, "beta": 0.5})
    return b.finish()


@register("hardswish.default", "hardswish")
def _lower_hardswish(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("HardSwish", [x])
    return b.finish()


@register("leaky_relu.default", "leaky_relu")
def _lower_leaky_relu(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    slope = float(_arg(args, node.kwargs, 1, "negative_slope", 0.01))
    b.op("LeakyRelu", [x], attrs={"alpha": slope})
    return b.finish()


@register("elu.default", "elu")
def _lower_elu(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    alpha = float(_arg(args, node.kwargs, 1, "alpha", 1.0))
    scale = float(_arg(args, node.kwargs, 2, "scale", 1.0))
    in_scale = float(_arg(args, node.kwargs, 3, "input_scale", 1.0))
    if scale != 1.0 or in_scale != 1.0:
        raise LoweringUnsupported("elu 的 scale/input_scale 非 1 暂不展开")
    b.op("Elu", [x], attrs={"alpha": alpha})
    return b.finish()


@register("selu.default", "selu")
def _lower_selu(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("Selu", [x], attrs={"alpha": 1.6732632423543772, "gamma": 1.0507009873554805})
    return b.finish()


@register("softsign.default", "softsign")
def _lower_softsign(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("Softsign", [x])
    return b.finish()


def _emit_softplus(b: _Builder, x: str, out: str | None = None) -> str:
    """softplus(x) = x + log(1 + exp(-|x|))。

    稳定形式：exp 的自变量恒 ≤0，f16 下不会溢出。用 log(1+e^x) 直算会在
    x>11 时把 exp 顶到 f16 上限直接出 inf（实测过的老问题）。
    """
    ab = b._tmp("abs")
    b.op("Abs", [x], ab)
    ng = b._tmp("neg")
    b.op("Neg", [ab], ng)
    ex = b._tmp("exp")
    b.op("Exp", [ng], ex)
    one = b.const(1.0, "one")
    ad = b._tmp("add1")
    b.op("Add", [ex, one], ad)
    lg = b._tmp("log1")
    b.op("Log", [ad], lg)
    # 正半轴要取 relu(x) 而不是 x：log(1+e^{-|x|}) 只是修正项，
    # 写成 x + 修正会把负半轴算成 x+log1p(exp(x))（实测 cos 0.68）。
    rl = b._tmp("relu")
    b.op("Relu", [x], rl)
    sp = out or b._tmp("sp")
    b.op("Add", [rl, lg], sp)
    return sp


@register("softplus.default", "softplus")
def _lower_softplus(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    beta = float(_arg(args, node.kwargs, 1, "beta", 1.0))
    if beta != 1.0:
        raise LoweringUnsupported(f"softplus beta={beta} 非 1 暂不展开")
    _emit_softplus(b, x, out=node.name)
    return b.finish()


@register("mish.default", "mish")
def _lower_mish(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    sp = _emit_softplus(b, x)
    th = b._tmp("tanh")
    b.op("Tanh", [sp], th)
    b.op("Mul", [x, th], node.name)
    return b.finish()


@register("log_sigmoid.default", "log_sigmoid")
def _lower_log_sigmoid(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    sg = b._tmp("sig")
    b.op("Sigmoid", [x], sg)
    b.op("Log", [sg], node.name)
    return b.finish()


@register("log.default", "log")
def _lower_log(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("Log", [x])
    return b.finish()


@register("log1p.default", "log1p")
def _lower_log1p(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    one = b.const(1.0, "one")
    ad = b._tmp("add1")
    b.op("Add", [x, one], ad)
    b.op("Log", [ad], node.name)
    return b.finish()


@register("pow.Tensor_Scalar", "pow.Tensor_Tensor", "pow.default")
def _lower_pow(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    e = _operand(b, _arg(args, node.kwargs, 1, "exponent"), "exp")
    b.op("Pow", [x, e])
    return b.finish()


@register("square.default", "square")
def _lower_square(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    two = b.const(2.0, "two")
    b.op("Pow", [x, two])
    return b.finish()


@register("reciprocal.default", "reciprocal")
def _lower_reciprocal(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("Reciprocal", [x])
    return b.finish()


@register("floor.default", "floor")
def _lower_floor(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("Floor", [x])
    return b.finish()


@register("ceil.default", "ceil")
def _lower_ceil(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("Ceil", [x])
    return b.finish()


@register("clamp.default", "clamp", "clamp_min.default", "clamp_min",
          "clamp_max.default", "clamp_max")
def _lower_clamp(node, weights):
    b = _Builder(node, weights)
    args = node.args
    key = _op_key(node)
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    if key.startswith("clamp_min"):
        lo, hi = _arg(args, node.kwargs, 1, "min"), None
    elif key.startswith("clamp_max"):
        lo, hi = None, _arg(args, node.kwargs, 1, "max")
    else:
        lo = _arg(args, node.kwargs, 1, "min")
        hi = _arg(args, node.kwargs, 2, "max")
    attrs = {}
    for name, val in (("min", lo), ("max", hi)):
        if val is None:
            continue
        if not isinstance(val, (int, float, np.number)):
            raise LoweringUnsupported(f"clamp 的 {name} 是张量，暂不展开")
        attrs[name] = float(val)
    b.op("Clip", [x], attrs=attrs)
    return b.finish()


@register("hardtanh.default", "hardtanh")
def _lower_hardtanh(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    lo = float(_arg(args, node.kwargs, 1, "min_val", -1.0))
    hi = float(_arg(args, node.kwargs, 2, "max_val", 1.0))
    b.op("Clip", [x], attrs={"min": lo, "max": hi})
    return b.finish()


@register("dropout.default", "dropout", "feature_dropout.default")
def _lower_dropout(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "input"), "x")
    p = float(_arg(args, node.kwargs, 1, "p", 0.5) or 0.0)
    train = bool(_arg(args, node.kwargs, 2, "train", True))
    if train and p > 0.0:
        raise LoweringUnsupported("dropout train=True 暂不展开（推理态才等价恒等）")
    _same_shape_copy(b, x)
    return b.finish()


# ---- 逐元素二元 / 三目 ----

@register("rsub.Scalar", "rsub.Tensor", "rsub.default")
def _lower_rsub(node, weights):
    b = _Builder(node, weights)
    args = node.args
    a = _operand(b, _arg(args, node.kwargs, 0, "self"), "a")
    c = _operand(b, _arg(args, node.kwargs, 1, "other"), "b")
    alpha = float(_arg(args, node.kwargs, 2, "alpha", 1.0) or 1.0)
    if alpha != 1.0:
        raise LoweringUnsupported("rsub 的 alpha 非 1 暂不展开")
    b.op("Sub", [c, a])
    return b.finish()


@register("addcmul.default", "addcmul")
def _lower_addcmul(node, weights):
    b = _Builder(node, weights)
    args = node.args
    s = _operand(b, _arg(args, node.kwargs, 0, "self"), "self")
    t1 = _operand(b, _arg(args, node.kwargs, 1, "tensor1"), "t1")
    t2 = _operand(b, _arg(args, node.kwargs, 2, "tensor2"), "t2")
    val = float(_arg(args, node.kwargs, 3, "value", 1.0) or 1.0)
    m = b._tmp("prod")
    b.op("Mul", [t1, t2], m)
    if val != 1.0:
        vc = b.const(val, "value")
        m2 = b._tmp("scaled")
        b.op("Mul", [m, vc], m2)
        m = m2
    b.op("Add", [s, m], node.name)
    return b.finish()


@register("lerp.Scalar", "lerp.Tensor", "lerp.default")
def _lower_lerp(node, weights):
    """lerp(s, e, w) = s + w·(e-s)。"""
    b = _Builder(node, weights)
    args = node.args
    s = _operand(b, _arg(args, node.kwargs, 0, "self"), "self")
    e = _operand(b, _arg(args, node.kwargs, 1, "end"), "end")
    w = _operand(b, _arg(args, node.kwargs, 2, "weight"), "weight")
    d = b._tmp("diff")
    b.op("Sub", [e, s], d)
    m = b._tmp("wdiff")
    b.op("Mul", [w, d], m)
    b.op("Add", [s, m], node.name)
    return b.finish()


# ---- 归约 ----

@register("sum.dim_IntList", "sum.dim_DimnameList")
def _lower_sum_dim(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    dims = _arg(args, node.kwargs, 1, "dim")
    keep = bool(_arg(args, node.kwargs, 2, "keepdim", False))
    attrs: dict = {"keepdims": int(keep)}
    if dims is not None:
        dl = _dims(dims, "sum dim")
        if dl:
            attrs["axes"] = dl
    b.op("ReduceSum", [x], attrs=attrs)
    return b.finish()


@register("sum.default")
def _lower_sum(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    dtype = _arg(args, node.kwargs, 1, "dtype")
    if dtype is not None and "float" not in str(dtype):
        raise LoweringUnsupported(f"sum dtype={dtype} 暂不展开")
    b.op("ReduceSum", [x], attrs={"keepdims": 0})
    return b.finish()


def _lower_minmax(node, weights, ir_type: str) -> LoweredNode:
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    dims = _arg(args, node.kwargs, 1, "dim")
    keep = bool(_arg(args, node.kwargs, 2, "keepdim", False))
    attrs: dict = {"keepdims": int(keep)}
    if dims is not None:
        dl = _dims(dims, "amax/amin dim")
        if dl:
            attrs["axes"] = dl
    b.op(ir_type, [x], attrs=attrs)
    return b.finish()


@register("amax.default", "amax")
def _lower_amax(node, weights):
    return _lower_minmax(node, weights, "ReduceMax")


@register("amin.default", "amin")
def _lower_amin(node, weights):
    return _lower_minmax(node, weights, "ReduceMin")


@register("linalg_vector_norm.default")
def _lower_vector_norm(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    ordv = _arg(args, node.kwargs, 1, "ord", 2)
    if float(ordv) != 2.0:
        raise LoweringUnsupported(f"linalg_vector_norm ord={ordv} 仅支持 2")
    dims = _arg(args, node.kwargs, 2, "dim")
    keep = bool(_arg(args, node.kwargs, 3, "keepdim", False))
    attrs: dict = {"keepdims": int(keep)}
    if dims is not None:
        dl = _dims(dims, "norm dim")
        if dl:
            attrs["axes"] = dl
    # 不用 IR 的 ReduceL2：vpux 的 QueryNetwork 对它有内部异常（x7 标定实测）。
    # sqrt(sum(x^2)) 与 ReduceL2 数值等价，且 Mul/ReduceSum/Sqrt 三项都已标定过。
    sq = b._tmp("sq")
    b.op("Mul", [x, x], output=sq)
    sm = b._tmp("sumsq")
    b.op("ReduceSum", [sq], output=sm, attrs=attrs)
    b.op("Sqrt", [sm], output=b.node_name)
    return b.finish()


@register("log_softmax.int", "log_softmax.default")
def _lower_log_softmax(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    dim = int(_arg(args, node.kwargs, 1, "dim", -1))
    dtype = _arg(args, node.kwargs, 2, "dtype")
    if dtype is not None and "float" not in str(dtype):
        raise LoweringUnsupported(f"log_softmax dtype={dtype} 暂不展开")
    in_shape = _arg_shape(x_val, "log_softmax 输入")
    if in_shape:
        dim %= len(in_shape)
    b.op("LogSoftmax", [x], attrs={"axis": dim})
    return b.finish()


# ---- 归一化 ----

@register("instance_norm.default")
def _lower_instance_norm(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "instance_norm 输入")
    if len(in_shape) < 3:
        raise LoweringUnsupported(f"instance_norm 需要 ≥3D，收到 {in_shape}")
    if not bool(_arg(args, node.kwargs, 5, "use_input_stats", True)):
        raise LoweringUnsupported("instance_norm use_input_stats=False 暂不展开")
    channels = int(in_shape[1])
    wname, bname = _norm_scale_bias(
        b,
        _arg(args, node.kwargs, 3, "weight"),
        _arg(args, node.kwargs, 4, "bias"),
        channels,
    )
    eps = float(_arg(args, node.kwargs, 7, "eps", 1e-5))
    b.op("InstanceNormalization", [x, wname, bname], attrs={"epsilon": eps})
    return b.finish()


@register("rms_norm.default", "rms_norm")
def _lower_rms_norm(node, weights):
    """rms_norm(x) = x / sqrt(mean(x²)+eps) · γ，全走已校准的逐元素/归约层。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "rms_norm 输入")
    norm_shape = _dims(_arg(args, node.kwargs, 1, "normalized_shape"), "normalized_shape")
    if not norm_shape or len(norm_shape) > len(in_shape):
        raise LoweringUnsupported(f"rms_norm normalized_shape 非法: {norm_shape}")
    axes = list(range(len(in_shape) - len(norm_shape), len(in_shape)))
    weight = _arg(args, node.kwargs, 2, "weight")
    eps = float(_arg(args, node.kwargs, 3, "eps", 1e-6))

    sq = b._tmp("sq")
    b.op("Mul", [x, x], sq, shape=in_shape)
    ms = b._tmp("ms")
    b.op("ReduceMean", [sq], ms, attrs={"axes": axes, "keepdims": 1}, shape=in_shape)
    ep = b._tmp("eps")
    epc = b.const(float(eps), "eps")
    b.op("Add", [ms, epc], ep, shape=in_shape)
    st = b._tmp("sqrt")
    b.op("Sqrt", [ep], st, shape=in_shape)
    dv = b._tmp("norm")
    b.op("Div", [x, st], dv, shape=in_shape)
    if weight is None:
        b.op("Reshape", [dv], node.name, attrs={"shape": list(b.out_shape)})
    else:
        b.op("Mul", [dv, _operand(b, weight, "gamma")], node.name, shape=in_shape)
    return b.finish()


# ---- 矩阵 / 注意力 ----

@register("einsum.default", "einsum")
def _lower_einsum(node, weights):
    """双操作数 einsum → Transpose + Reshape + MatMul。

    覆盖 attention/低秩分解的常见形式（bnd,bmd->bnm、ij,jk->ik、bhqd,bhkd->bhqk …）。
    单输入重复下标（对角）、三操作数、省略号一律回退，不猜语义。
    """
    b = _Builder(node, weights)
    args = node.args
    eq = _arg(args, node.kwargs, 0, "equation")
    if not isinstance(eq, str):
        raise LoweringUnsupported("einsum 方程不是字符串")
    ops = _arg(args, node.kwargs, 1, "operands")
    if not isinstance(ops, (list, tuple)) or len(ops) != 2:
        raise LoweringUnsupported("einsum 仅支持双操作数")
    sa, sb, so = _parse_einsum(eq)
    a_val, b_val = ops[0], ops[1]
    sa_shape = _arg_shape(a_val, "einsum A")
    sb_shape = _arg_shape(b_val, "einsum B")
    if len(sa) != len(sa_shape) or len(sb) != len(sb_shape):
        raise LoweringUnsupported(f"einsum 下标数与维度不符: {eq}")

    dims: dict[str, int] = {}
    for ch, d in zip(sa, sa_shape):
        dims[ch] = int(d)
    for ch, d in zip(sb, sb_shape):
        if ch in dims and dims[ch] != int(d):
            raise LoweringUnsupported(f"einsum 下标 {ch} 两输入维度不一致")
        dims[ch] = int(d)

    batch = [c for c in sa if c in sb and c in so]
    contracted = [c for c in sa if c in sb and c not in so]
    free_a = [c for c in sa if c not in sb]
    free_b = [c for c in sb if c not in sa]
    if any(c not in so for c in free_a + free_b):
        raise LoweringUnsupported(f"einsum 输出缺少自由下标: {eq}")
    if sorted(so) != sorted(batch + free_a + free_b):
        raise LoweringUnsupported(f"einsum 输出下标集合非法: {eq}")

    def _prod(chs):
        n = 1
        for c in chs:
            n *= dims[c]
        return n

    bt, m, k, n = _prod(batch), _prod(free_a), _prod(contracted), _prod(free_b)
    names_a = batch + free_a + contracted
    names_b = batch + contracted + free_b
    perm_a = [sa.index(c) for c in names_a]
    perm_b = [sb.index(c) for c in names_b]

    def _prep(val, perm, src_names, tag):
        cur = _operand(b, val, tag)
        shape = [dims[c] for c in src_names]
        if perm != list(range(len(perm))):
            tp = b._tmp(f"{tag}_perm")
            b.op("Transpose", [cur], tp, attrs={"perm": perm}, shape=shape)
            cur = tp
        rs = b._tmp(f"{tag}_3d")
        target = [bt, m, k] if tag == "A" else [bt, k, n]
        b.op("Reshape", [cur], rs, attrs={"shape": target}, shape=tuple(target))
        return rs

    a3 = _prep(a_val, perm_a, names_a, "A")
    b3 = _prep(b_val, perm_b, names_b, "B")
    c3 = b._tmp("mm")
    b.op("MatMul", [a3, b3], c3, attrs={"transpose_a": False, "transpose_b": False},
         shape=(bt, m, n))

    cur = c3
    cur_shape = (bt, m, n)
    # names_c 的轴序是 batch + free_a + free_b
    names_c = batch + free_a + free_b
    order = [names_c.index(c) for c in so]
    if order != list(range(len(names_c))):
        tp = b._tmp("out_perm")
        b.op("Transpose", [cur], tp, attrs={"perm": order},
             shape=tuple(dims[c] for c in so))
        cur = tp
        cur_shape = tuple(dims[c] for c in so)
    if tuple(cur_shape) != tuple(b.out_shape):
        b.op("Reshape", [cur], node.name, attrs={"shape": list(b.out_shape)})
    else:
        b.op("Reshape", [cur], node.name, attrs={"shape": [int(d) for d in b.out_shape]})
    return b.finish()


def _parse_einsum(eq: str):
    eq = eq.replace(" ", "")
    if "..." in eq:
        raise LoweringUnsupported("einsum 省略号暂不展开")
    if "->" in eq:
        lhs, rhs = eq.split("->")
    else:
        lhs, rhs = eq, ""
    subs = lhs.split(",")
    if len(subs) != 2:
        raise LoweringUnsupported(f"einsum 仅支持双输入，收到 {len(subs)} 个")
    a, b = subs
    if not rhs:
        seen: dict[str, int] = {}
        for ch in a + b:
            seen[ch] = seen.get(ch, 0) + 1
        rhs = "".join(sorted(ch for ch, cnt in seen.items() if cnt == 1))
    for s in (a, b):
        if len(set(s)) != len(s):
            raise LoweringUnsupported(f"einsum 单输入内重复下标暂不展开: {eq}")
    return a, b, rhs


_SDPA_MASK_FLOOR = -1.0e4
_SDPA_CASUAL_MAX = 4_000_000  # causal 常量掩码元素上限（f32 约 16MB）


def _sdpa_align_mask(b: _Builder, name: str, mshape: tuple, rank: int = 4):
    """把掩码显式 Unsqueeze 到和 scores 同秩，避免 (L,S) 对 4D 的隐式广播出错。"""
    cur, cur_shape = name, tuple(mshape)
    while len(cur_shape) < rank:
        out = b._tmp("mup")
        b.op("Unsqueeze", [cur], out, attrs={"axes": [0]}, shape=(1,) + cur_shape)
        cur, cur_shape = out, (1,) + cur_shape
    return cur, cur_shape


def _sdpa_add_bias(b: _Builder, scaled: str, bias: str, bias_shape, shape) -> str:
    """把偏置加到 scores 上；形状不同先显式 Expand，别指望 IR 隐式广播。"""
    a, c = _broadcast_pair(b, scaled, shape, bias, bias_shape)
    out = b._tmp("masked_scores")
    b.op("Add", [a, c], out, shape=shape)
    return out


def _sdpa_bias(b: _Builder, scaled: str, mask, causal: bool,
               qs: tuple, ks: tuple) -> str:
    """把 causal / attn_mask 折成加在 logits 上的偏置，返回新的 scores 名。"""
    shape = (qs[0], qs[1], qs[2], ks[2])
    if mask is None and not causal:
        return scaled
    if causal:
        L, S = qs[2], ks[2]
        if L != S:
            raise LoweringUnsupported(f"sdpa causal 要求 L==S，收到 {L} vs {S}")
        if L * S > _SDPA_CASUAL_MAX:
            raise LoweringUnsupported(f"sdpa causal 掩码过大: {L}x{S}")
        arr = np.triu(np.full((L, S), _SDPA_MASK_FLOOR, np.float32), k=1)
        c = b.const(arr, tag="causal")
        return _sdpa_add_bias(b, scaled, c, (L, S), shape)
    if _is_node(mask):
        val = mask.meta.get("val") if hasattr(mask, "meta") else None
        dt = _dtype_name(val)
        if dt == "bool":
            m = _mask_operand(b, mask, "sdpa attn_mask")
            m, mshape = _sdpa_align_mask(b, m, _arg_shape(mask, "sdpa attn_mask"))
            inv = b._tmp("minv")
            b.op("Mul", [m, b.const(-1.0, "neg_one")], inv, shape=mshape)
            keep = b._tmp("mkeep")
            b.op("Add", [inv, b.const(1.0, "one")], keep, shape=mshape)
            bias = b._tmp("mbias")
            b.op("Mul", [keep, b.const(_SDPA_MASK_FLOOR, "floor")], bias, shape=mshape)
            return _sdpa_add_bias(b, scaled, bias, mshape, shape)
        if dt not in ("float16", "float32"):
            raise LoweringUnsupported(f"sdpa attn_mask dtype 不支持: {dt}")
        m, mshape = _sdpa_align_mask(b, mask.name, _arg_shape(mask, "sdpa attn_mask"))
        return _sdpa_add_bias(b, scaled, m, mshape, shape)
    if hasattr(mask, "detach") and hasattr(mask, "shape"):
        arr = mask.detach().cpu().numpy()
        if arr.dtype == np.bool_:
            bias = (1.0 - arr.astype(np.float32)) * _SDPA_MASK_FLOOR
        else:
            if arr.dtype not in (np.float32, np.float16):
                raise LoweringUnsupported(f"sdpa attn_mask dtype 不支持: {arr.dtype}")
            bias = arr.astype(np.float32)
        c = b.const(bias, tag="mask")
        return _sdpa_add_bias(b, scaled, c, tuple(bias.shape), shape)
    raise LoweringUnsupported(f"sdpa attn_mask 类型不认识: {type(mask).__name__}")


@register("scaled_dot_product_attention.default")
def _lower_sdpa(node, weights):
    """SDPA → MatMul/Softmax/MatMul；支持 causal 与 bool/float attn_mask。"""
    b = _Builder(node, weights)
    args = node.args
    q_val = _arg(args, node.kwargs, 0, "query")
    k_val = _arg(args, node.kwargs, 1, "key")
    v_val = _arg(args, node.kwargs, 2, "value")
    mask = _arg(args, node.kwargs, 3, "attn_mask")
    dropout = _arg(args, node.kwargs, 4, "dropout_p", 0.0)
    causal = _arg(args, node.kwargs, 5, "is_causal", False)
    scale = _arg(args, node.kwargs, 6, "scale")
    gqa = _arg(args, node.kwargs, 7, "enable_gqa", False)
    if float(dropout or 0.0) != 0.0:
        raise LoweringUnsupported("sdpa dropout_p != 0（训练态）")
    if bool(gqa):
        raise LoweringUnsupported("sdpa enable_gqa=True 暂不展开")
    if causal and mask is not None:
        raise LoweringUnsupported("sdpa causal 与 attn_mask 同时给出（PyTorch 语义不允许）")
    qs = _arg_shape(q_val, "sdpa query")
    ks = _arg_shape(k_val, "sdpa key")
    vs = _arg_shape(v_val, "sdpa value")
    if len(qs) != 4 or len(ks) != 4 or len(vs) != 4:
        raise LoweringUnsupported(f"sdpa 仅支持 4D (B,H,L,E)，收到 {qs},{ks},{vs}")
    if qs[3] != ks[3] or ks[2] != vs[2]:
        raise LoweringUnsupported(f"sdpa 维度不自洽: q{qs} k{ks} v{vs}")
    sc = float(scale) if scale is not None else 1.0 / float(qs[3]) ** 0.5

    q = _operand(b, q_val, "q")
    k = _operand(b, k_val, "k")
    v = _operand(b, v_val, "v")
    kt = b._tmp("kT")
    b.op("Transpose", [k], kt, attrs={"perm": [0, 1, 3, 2]},
         shape=(ks[0], ks[1], ks[3], ks[2]))
    logits = b._tmp("logits")
    b.op("MatMul", [q, kt], logits, attrs={"transpose_a": False, "transpose_b": False},
         shape=(qs[0], qs[1], qs[2], ks[2]))
    sconst = b.const(sc, "scale")
    scaled = b._tmp("scaled")
    b.op("Mul", [logits, sconst], scaled, shape=(qs[0], qs[1], qs[2], ks[2]))
    biased = _sdpa_bias(b, scaled, mask, bool(causal), qs, ks)
    probs = b._tmp("probs")
    b.op("Softmax", [biased], probs, attrs={"axis": 3},
         shape=(qs[0], qs[1], qs[2], ks[2]))
    out_shape = (qs[0], qs[1], qs[2], vs[3])
    if tuple(out_shape) != tuple(b.out_shape):
        raise LoweringUnsupported(f"sdpa 输出 shape 不自洽: {out_shape} vs {b.out_shape}")
    b.op("MatMul", [probs, v], node.name, attrs={"transpose_a": False, "transpose_b": False},
         shape=out_shape)
    return b.finish()


# ---- 卷积 / 池化 ----

@register("conv_transpose2d.input", "conv_transpose2d")
def _lower_conv_transpose2d(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    w = _tensor_node(_arg(args, node.kwargs, 1, "weight"), "conv_transpose2d weight")
    if w.name not in weights:
        raise LoweringUnsupported("conv_transpose2d 权重不是 lifted parameter/buffer")
    w_shape = _arg_shape(w, "conv_transpose2d weight")
    if len(w_shape) != 4:
        raise LoweringUnsupported(f"conv_transpose2d 权重不是 4D: {w_shape}")
    stride = _pair(_arg(args, node.kwargs, 3, "stride", 1), "conv_transpose2d stride")
    pad = _pair(_arg(args, node.kwargs, 4, "padding", 0), "conv_transpose2d padding", 0)
    out_pad = _pair(_arg(args, node.kwargs, 5, "output_padding", 0), "output_padding", 0)
    groups = int(_arg(args, node.kwargs, 6, "groups", 1))
    dil = _pair(_arg(args, node.kwargs, 7, "dilation", 1), "conv_transpose2d dilation")
    if dil != [1, 1]:
        raise LoweringUnsupported("conv_transpose2d dilation != 1 暂不展开")
    inputs = [x, w.name]
    bias = _arg(args, node.kwargs, 2, "bias")
    if bias is not None:
        bn = _tensor_node(bias, "conv_transpose2d bias")
        if bn.name not in weights:
            raise LoweringUnsupported("conv_transpose2d bias 不是 lifted parameter/buffer")
        inputs.append(bn.name)
    attrs = {
        "strides": stride,
        "pads_begin": pad,
        "pads_end": pad,
        "dilations": dil,
        "group": groups,
        "auto_pad": "explicit",
    }
    if out_pad != [0, 0]:
        attrs["output_padding"] = out_pad
        attrs["output_shape"] = [int(b.out_shape[2]), int(b.out_shape[3])]
    b.op("ConvTranspose", inputs, attrs=attrs)
    return b.finish()


@register("adaptive_avg_pool2d.default")
def _lower_adaptive_avg_pool2d(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    size = _pair(_arg(args, node.kwargs, 1, "output_size"), "adaptive_avg_pool2d output_size")
    if size != [1, 1]:
        raise LoweringUnsupported(f"adaptive_avg_pool2d 仅支持输出 1×1，收到 {size}")
    b.op("GlobalAveragePool", [x], attrs={"keep_dims": 1})
    return b.finish()


# ---- 形状 / 索引 ----

@register("stack.default", "stack")
def _lower_stack(node, weights):
    b = _Builder(node, weights)
    args = node.args
    seq = _arg(args, node.kwargs, 0, "tensors")
    if not isinstance(seq, (list, tuple)) or not seq:
        raise LoweringUnsupported("stack 输入不是非空序列")
    first = _arg_shape(seq[0], "stack 输入")
    nd = len(first) + 1
    dim = int(_arg(args, node.kwargs, 1, "dim", 0))
    if dim < 0:
        dim += nd
    if not (0 <= dim < nd):
        raise LoweringUnsupported(f"stack dim={dim} 越界")
    unsq_shape = first[:dim] + (1,) + first[dim:]
    names = []
    for v in seq:
        x = _operand(b, v, "stack 输入")
        u = b._tmp("u")
        b.op("Unsqueeze", [x], u, attrs={"axes": [dim]}, shape=unsq_shape)
        names.append(u)
    b.op("Concat", names, attrs={"axis": dim})
    return b.finish()


def _const_index_array(v, weights, depth: int = 3):
    """从索引节点往上追常量：lifted 权重 / lift_fresh_copy / _to_copy / tensor 常量。"""
    if depth < 0:
        return None
    if not _is_node(v):
        if hasattr(v, "detach"):
            return v.detach().cpu().numpy()
        return None
    if v.name in weights:
        return weights[v.name]
    key = _op_key(v)
    if key in ("lift_fresh_copy.default", "lift_fresh_copy", "_to_copy.default", "_to_copy",
               "detach.default", "detach_.default", "detach", "detach_",
               "t.default", "t", "clone.default", "clone"):
        for arg in v.args:
            arr = _const_index_array(arg, weights, depth - 1)
            if arr is not None:
                return arr
    return None


@register("index_select.default", "index_select")
def _lower_index_select(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "index_select 输入")
    dim = int(_arg(args, node.kwargs, 1, "dim")) % len(in_shape)
    idx_val = _arg(args, node.kwargs, 2, "index")
    arr = _const_index_array(idx_val, weights)
    if arr is None:
        # 动态索引在 NPU 上需要 int64 激活，当前不支持
        raise LoweringUnsupported("index_select 的索引不是常量，暂不展开")
    idx = b.const(np.ascontiguousarray(np.asarray(arr).astype(np.int64)), "index", dtype=np.int64)
    b.op("Gather", [x, idx], attrs={"axis": dim, "batch_dims": 0})
    return b.finish()


@register("narrow.default", "narrow")
def _lower_narrow(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "narrow 输入")
    nd = len(in_shape)
    dim = int(_arg(args, node.kwargs, 1, "dim")) % nd
    dim_size = int(in_shape[dim])
    start = int(_arg(args, node.kwargs, 2, "start"))
    length = int(_arg(args, node.kwargs, 3, "length"))
    if start < 0:
        start += dim_size
    start = max(0, min(start, dim_size))
    end = min(start + length, dim_size)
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



# ---------------------------------------------------------------------------
# X8-1 数值掩码：比较类 / where / masked_fill
# ---------------------------------------------------------------------------
# 这台 NPU 建不出布尔链（见 ``ir_export._emit_round`` 的注释：Greater/Equal/Select
# 三者凑一起编译不出来），所以掩码全程走数值 0/1：
#   gt : m = clamp((x - t) * BIG + 0.5, 0, 1)
#   lt : m = clamp((t - x) * BIG + 0.5, 0, 1)
#   eq : m = 1 - clamp(|x - t| * BIG, 0, 1)
#   ne : m = 1 - eq
#   where(c, a, b)       = b + (a - b) * m
#   masked_fill(x, c, v) = x + (v - x) * m
# BIG 取 4096，与 Round 的实现同口径：f16 在 0.5 附近的最小间隔约 4.9e-4，
# 乘 4096 之后约 2，不会把「接近阈值但不是」判反。恰好等于阈值的样本按
# round-to-nearest 处理，与 PyTorch 的严格比较在边界上可能差一节（已知边界）。

_MASK_BIG = 4096.0

_CMP_SCALAR = ("gt.Scalar", "lt.Scalar", "ge.Scalar", "le.Scalar", "eq.Scalar", "ne.Scalar")
_CMP_TENSOR = ("gt.Tensor", "lt.Tensor", "ge.Tensor", "le.Tensor", "eq.Tensor", "ne.Tensor")


def _mask_const(b: _Builder, v, what: str, dtype: str) -> str:
    """布尔/数值常量 → 同 shape 的 0/1 常量。"""
    arr = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    arr = np.asarray(arr)
    if arr.dtype == np.bool_:
        arr = arr.astype(np.float32)
    return b.const(np.ascontiguousarray(arr.astype(np.float32)),
                   tag=what, dtype=np.float16 if dtype == "float16" else np.float32)


def _lower_compare(node, weights):
    key = _op_key(node)
    b = _Builder(node, weights)
    if not b.mask_mode:
        raise LoweringUnsupported(f"{key} 的布尔结果只支持喂给 where/masked_fill")
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    other = _arg(args, node.kwargs, 1, "other")
    if key.endswith(".Tensor"):
        ref = _operand(b, other, "y")
        try:
            x, ref = _broadcast_pair(b, x, _arg_shape(x_val, "compare x"), ref,
                                     _arg_shape(other, "compare y"))
        except LoweringUnsupported:
            pass
    else:
        if not isinstance(other, (int, float, np.number)):
            raise LoweringUnsupported(f"{key} 的阈值不是标量")
        ref = b.const(np.float32(float(other)), "thr", dtype=np.float32)
    dtype = b.mask_dtype
    big = b.const(np.float32(_MASK_BIG), "big", dtype=np.float32)
    one = b.const(np.float32(1.0), "one", dtype=np.float32)
    base = key.split(".")[0]
    negate = base in ("eq", "ne")
    # le 是 lt 的镜像（t - x），ge/le 在等号处必须给 1：+1 而不是 +0.5。
    # 老实现把 +0.5 当四舍五入用，恰好相等时给出 0.5，causal 掩码的对角线
    # 因此变成「半开」——实测 attention 输出在 [1][1] 处被平均成 8.5。
    swapped = base in ("lt", "le")
    inclusive = base in ("ge", "le")
    d = b._tmp("d")
    b.op("Sub", [ref, x] if swapped else [x, ref], output=d, dtype=dtype)
    if negate:
        a = b._tmp("absd")
        b.op("Abs", [d], output=a, dtype=dtype)
        d = a
    sc = b._tmp("sc")
    b.op("Mul", [d, big], output=sc, dtype=dtype)
    if negate:
        cl = b._tmp("cl")
        b.op("Clip", [sc], output=cl, attrs={"min": 0.0, "max": 1.0}, dtype=dtype)
        if base == "ne":
            # ne 直接用 clamp 的结果：|d| 明显大于 0 才是「不等」
            b.op("Identity", [cl], output=b.node_name, dtype=dtype)
        else:
            b.op("Sub", [one, cl], output=b.node_name, dtype=dtype)
    else:
        cur = sc
        if inclusive:
            sh = b._tmp("sh")
            b.op("Add", [sc, one], output=sh, dtype=dtype)
            cur = sh
        b.op("Clip", [cur], output=b.node_name, attrs={"min": 0.0, "max": 1.0}, dtype=dtype)
    return b.finish()


@register(*_CMP_SCALAR, *_CMP_TENSOR)
def _lower_cmp_dispatch(node, weights):
    return _lower_compare(node, weights)


def _mask_operand(b: _Builder, v, what: str) -> str:
    """掩码位置：边内算出来的布尔节点直接引用；常量布尔张量转成 0/1 常量。"""
    if _is_node(v):
        # 外部喂进来的 bool 张量（placeholder）没有 i1 表示可走，必须回退
        if getattr(v, "op", "") == "placeholder":
            raise LoweringUnsupported(f"{what} 是外部 bool 输入，边界上没有 i1 张量")
        val = v.meta.get("val") if hasattr(v, "meta") else None
        if not (hasattr(v, "meta") and v.meta.get("npux_mask_node")):
            raise LoweringUnsupported(f"{what} 不是边内布尔掩码节点（dtype={_dtype_name(val)}）")
        return v.name
    if hasattr(v, "detach") and hasattr(v, "shape"):
        return _mask_const(b, v, what, b.out_dtype)
    raise LoweringUnsupported(f"{what} 既不是掩码节点也不是常量: {type(v).__name__}")


@register("logical_not.default", "bitwise_not.default", "logical_not", "bitwise_not")
def _lower_mask_not(node, weights):
    """掩码取反：1 - m（只在掩码位置可用）。"""
    b = _Builder(node, weights)
    if not b.mask_mode:
        raise LoweringUnsupported("logical_not 的布尔结果只支持喂给 where/masked_fill")
    m = _mask_operand(b, _arg(node.args, node.kwargs, 0, "self"), "logical_not 输入")
    one = b.const(np.float32(1.0), "one", dtype=np.float32)
    b.op("Sub", [one, m], output=b.node_name, dtype=b.mask_dtype)
    return b.finish()


@register("where.self", "where")
def _lower_where(node, weights):
    b = _Builder(node, weights)
    args = node.args
    m = _mask_operand(b, _arg(args, node.kwargs, 0, "condition"), "where condition")
    a_val = _arg(args, node.kwargs, 1, "input")
    c_val = _arg(args, node.kwargs, 2, "other")
    a = _operand(b, a_val, "a")
    c = _operand(b, c_val, "b")
    try:
        a, c = _broadcast_pair(b, a, _arg_shape(a_val, "where a"), c,
                               _arg_shape(c_val, "where b"))
    except LoweringUnsupported:
        pass
    d = b._tmp("diff")
    b.op("Sub", [a, c], output=d)
    p = b._tmp("prod")
    b.op("Mul", [d, m], output=p)
    b.op("Add", [c, p], output=b.node_name)
    return b.finish()


@register("masked_fill_.Scalar", "masked_fill_.Tensor", "masked_fill.Scalar", "masked_fill.Tensor")
def _lower_masked_fill(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    m = _mask_operand(b, _arg(args, node.kwargs, 1, "mask"), "masked_fill mask")
    val = _arg(args, node.kwargs, 2, "value")
    if _is_node(val):
        raise LoweringUnsupported("masked_fill 的 value 是张量，暂不展开")
    if not isinstance(val, (int, float, np.number)):
        raise LoweringUnsupported(f"masked_fill 的 value 不是标量: {type(val).__name__}")
    v = b.const(np.float32(float(val)), "fill", dtype=np.float32)
    d = b._tmp("diff")
    b.op("Sub", [v, x], output=d)
    p = b._tmp("prod")
    try:
        _, m2 = _broadcast_pair(b, x, _arg_shape(x_val, "masked_fill x"), m,
                                _arg_shape(_arg(args, node.kwargs, 1, "mask"), "masked_fill mask"))
    except LoweringUnsupported:
        m2 = m
    b.op("Mul", [d, m2], output=p)
    b.op("Add", [x, p], output=b.node_name)
    return b.finish()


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
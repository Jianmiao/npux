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


class LoweringDynamicOutput(LoweringUnsupported):
    """输出元素个数随运行时数据变化的算子（X57）。

    NPU IR 只承载静态 shape；`nonzero` / `masked_select` / `unique` / `bincount`
    以及运行时 `repeats` 的 `repeat_interleave` 在导出图里会带未绑定符号
    `u0`。这类节点不是「没写 lowering」，而是数学上需要动态长度——调用方
    应回退 PyTorch，并在切分诊断里看到明确的 `dynamic_output_shape` 原因。
    """


def _dynamic_output_unsupported(op_desc: str) -> LoweringDynamicOutput:
    return LoweringDynamicOutput(
        f"动态输出形状不下沉：{op_desc} 的输出元素个数由运行时数据决定，"
        "静态 NPU IR 无法预分配输出；该节点回退 PyTorch"
    )


def _runtime_index_unsupported(op_desc: str) -> LoweringUnsupported:
    """「运行时整数索引不下沉」的统一显式诊断（X21；X22 起只覆盖剩余索引形态）。

    X22 实测：f16 档里 i32 Parameter、int32 的 Add 中间张量、ArgMax/TopK 的整数输出
    作为 vpux Gather 的索引端口都能编译并跑对（整图精度统一只动浮点/bool）。所以
    1 个运行时索引张量与 2D 满秩两索引（设备上算线性索引）都已下沉。这里留给仍然
    不支持的形态：多索引但索引个数/输入秩超出可线性化范围、且索引含运行期张量。
    """
    return LoweringUnsupported(
        f"运行时整数索引不下沉：{op_desc} 的索引是运行期张量，且属于当前不支持的索引形态"
        "（仅支持 1 个整数索引张量，或 2D 输入的两个满秩整数索引张量）；该节点回退 PyTorch"
    )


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
        if type(d) is not int:
            raise LoweringUnsupported(
                f"dynamic_shape_unsupported: {what} 含符号/动态 shape {tuple(val.shape)}"
            )
        out.append(int(d))
    return tuple(out)


def _is_node(v) -> bool:
    return hasattr(v, "op") and hasattr(v, "name")


def _op_key(node) -> str:
    tgt = node.target
    key = str(tgt)
    if key.startswith('aten.'):
        key = key[5:]
    elif key.startswith('<'):
        nm = getattr(tgt, '__name__', None)
        if not nm:
            parts = key.strip('<>').split()
            nm = parts[1] if len(parts) >= 2 else None
        if nm:
            key = nm
    return key


def _arg(args, kwargs, idx: int, name: str | None = None, default=None):
    if idx < len(args):
        return args[idx]
    if name is not None and name in kwargs:
        return kwargs[name]
    return default


class _Builder:
    def __init__(self, node, weight_arrays: dict[str, np.ndarray], *,
                 out_shape: tuple | None = None):
        self.node = node
        self.node_name = node.name
        self.weight_arrays = weight_arrays
        meta = getattr(node, "meta", {}) or {}
        val = meta.get("val")
        if out_shape is not None:
            self.out_shape = tuple(int(v) for v in out_shape)
        elif meta.get("npux_vmap_shape") is not None:
            self.out_shape = tuple(int(v) for v in meta["npux_vmap_shape"])
        else:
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
        elif meta.get("npux_float_dtype") in ("float16", "float32"):
            # X38：语义上是 int64 但上游其实是 0/1 掩码浮点链（如 XLM 的
            # `ne(...).sum()` 位置计数），IR 里继续沿浮点端口走，不能落回 i32。
            self.out_dtype = meta["npux_float_dtype"]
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
    """FX 节点直接引用；标量/单元素常量变成内存 inline weight。

    X22：整数节点（``b.int_mode``，如索引链上的 ``idx + 1``）的标量常量必须落成
    i32 常量——以前一律落 float32，导出时被压成 f16，vpux 判 ``Add(i32, f16)``
    element type 不一致直接拒。
    """
    if _is_node(v):
        return v.name
    int_mode = bool(getattr(b, "int_mode", False))
    if allow_scalar and isinstance(v, (int, float, bool, np.number)):
        if int_mode:
            return b.const(np.asarray(int(v), dtype=np.int32).reshape(1), tag=what,
                           dtype=np.int32)
        return b.const(float(v), tag=what)
    if allow_scalar and hasattr(v, "detach") and hasattr(v, "shape"):
        arr = v.detach().cpu().numpy()
        if arr.size == 1:
            if int_mode:
                return b.const(arr.astype(np.int32).reshape(1), tag=what, dtype=np.int32)
            return b.const(arr.astype(np.float32).reshape(1), tag=what)
    raise LoweringUnsupported(f"{what} 不是张量节点或标量: {type(v).__name__}")


def _weight_norm_array(v_node, g_node, dim, weights) -> np.ndarray:
    """把静态 ``aten._weight_norm(v, g, dim)`` 折成 float32 权重数组。

    重量归一化只在训练/导出参数上做（v、g 都是 lifted parameter），NPU 上
    无需保留参数化链：按 torch 语义 norm 除 dim 之外的所有轴后乘以 g。
    """
    if not _is_node(v_node) or not _is_node(g_node):
        raise LoweringUnsupported("_weight_norm 参数不是 FX 节点")
    if v_node.name not in weights or g_node.name not in weights:
        raise LoweringUnsupported("_weight_norm 的 v/g 不是 lifted parameter/buffer")
    v = np.asarray(weights[v_node.name], dtype=np.float32)
    g = np.asarray(weights[g_node.name], dtype=np.float32)
    dim = int(dim)
    if dim < 0:
        dim += v.ndim
    if not (0 <= dim < v.ndim):
        raise LoweringUnsupported(f"_weight_norm dim 越界: {dim} rank={v.ndim}")
    moved = np.moveaxis(v, dim, 0).reshape(v.shape[dim], -1)
    norm = np.sqrt(np.sum(moved.astype(np.float64) ** 2, axis=1)).astype(np.float32)
    nshape = [1] * v.ndim
    nshape[dim] = v.shape[dim]
    g_b = np.broadcast_to(g, v.shape)
    return np.ascontiguousarray(v * (g_b / norm.reshape(nshape)), dtype=np.float32)


def _lifted_weight_array(node, weights):
    """取算子权重：直接 lifted parameter/buffer，或静态 ``_weight_norm`` 派生权重。"""
    if node.name in weights:
        return np.asarray(weights[node.name], dtype=np.float32)
    tgt = str(getattr(node, "target", ""))
    if "_weight_norm" in tgt:
        args = getattr(node, "args", ())
        if len(args) >= 3:
            return _weight_norm_array(args[0], args[1], _arg(args, node.kwargs, 2, "dim", 0), weights)
    return None


def _tensor_node(v, what: str):
    if not _is_node(v):
        raise LoweringUnsupported(f"{what} 不是 FX 张量节点")
    return v


def _arg_shape(v, what: str = "输入") -> tuple:
    if _is_node(v):
        meta = getattr(v, "meta", {}) or {}
        if meta.get("npux_vmap_shape") is not None:
            return tuple(int(d) for d in meta["npux_vmap_shape"])
        val = meta.get("val")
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

def _lifted_weight_name(node, weights: dict, depth: int = 4) -> str | None:
    """把包在参数/缓冲外面的透传/转换节点剥掉，返回 lifted 权重名字。

    GLM4-MoE 等路由器显式把 f32 gate 权重 `.to(torch.float32)` 导成
    `aten.to.dtype(get_attr_weight)` 节点；f16 档该 cast 实为同精度透传，
    线性层直接引用底层权重即可。
    """
    cur = node
    for _ in range(depth + 1):
        if not _is_node(cur):
            return None
        if cur.name in weights:
            return cur.name
        if _op_key(cur) not in ("to.dtype", "_to_copy.default", "detach.default",
                                "detach_.default", "clone.default", "alias.default",
                                "lift_fresh_copy.default", "lift_fresh.default"):
            return None
        nxt = cur.args[0] if cur.args else None
        if not _is_node(nxt):
            return None
        cur = nxt
    return None


@register("linear.default", "linear")
def _lower_linear(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "input"), "x")
    w = _tensor_node(_arg(args, node.kwargs, 1, "weight"), "linear weight")
    wname = _lifted_weight_name(w, weights)
    if wname is None:
        raise LoweringUnsupported("linear 权重不是 lifted parameter/buffer")
    inputs = [x, wname]
    bias = _arg(args, node.kwargs, 2, "bias")
    dynamic_bias = None
    if bias is not None:
        bn = _tensor_node(bias, "linear bias")
        bname = _lifted_weight_name(bn, weights)
        if bname is not None:
            inputs.append(bname)
        else:
            # X46：WavLM q/k/v 的 bias 是打包参数经 cat→chunk→getitem 得到的图内张量；
            # 走 Gemm(无 bias) + 显式 Expand + Add。
            dynamic_bias = (_operand(b, bias, "bias"), _arg_shape(bn, "linear bias"))
    if dynamic_bias is None:
        b.op("Gemm", inputs, attrs={"transB": 1, "alpha": 1.0, "beta": 1.0})
        return b.finish()
    mm = b._tmp("mm")
    b.op("Gemm", [x, wname], output=mm, attrs={"transB": 1, "alpha": 1.0, "beta": 1.0},
         shape=b.out_shape, dtype=b.out_dtype)
    bname, bshape = dynamic_bias
    be = _expand_to(b, bname, bshape, b.out_shape, b.out_dtype)
    b.op("Add", [mm, be], output=node.name, shape=b.out_shape, dtype=b.out_dtype)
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
        x_val = _arg(node.args, node.kwargs, 0, "self", node.args[0] if node.args else None)
        x = _operand(b, x_val, "x")
        _adopt_float_input(b, x, source=x_val)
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
    "negative.default": "Neg", "negative": "Neg",
    # Sin/Cos 不在能力表里（vpux 能力表无 Cos/Sin），改走多项式近似，见文末 _lower_trig。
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
        # X40：MPNet 的整数位置 id 链（ne→to(int32)→cumsum→to(int64)→+1）
        # 上游实际是 0/1 掩码浮点。先按输入 meta 继承浮点端口，再生成标量常量，
        # 否则这里按 int_mode 落 i32 常量与 f16 激活撞型（VCL INVALID_ARGUMENT）。
        for _v in (a_val, c_val):
            if _is_node(_v):
                _adopt_float_input(b, getattr(_v, "name", ""), source=_v)
        a = _operand(b, a_val, "a")
        c = _operand(b, c_val, "b")
        # X43（Bros / Canine 的 `aten.index(...) * 100.0`）：整数激活（i32 端口）
        # 被 torch 类型提升到 float 输出时，Mul/Add 的另一个输入是 f16 常量；
        # vpux 对 `Multiply(i32, f16)` 直接 Type::merge 失败。把整数侧 Cast 到
        # 浮点端口，输出仍按 b.out_dtype 走。
        def _kind(v, nm):
            if _is_node(v):
                meta = getattr(v, "meta", {}) or {}
                if meta.get("npux_float_dtype"):
                    return "float"
                dt = _dtype_name(meta.get("val")) if meta.get("val") is not None else ""
                if dt in ("int64", "int32", "int8", "uint8"):
                    return "int"
                dt = b.dtypes.get(nm) or "float32"
                return "int" if dt in ("int64", "int32", "int8", "uint8") else "float"
            dt = b.dtypes.get(nm) or "float32"
            return "int" if dt in ("int64", "int32", "int8", "uint8") else "float"
        ka, kc = _kind(a_val, a), _kind(c_val, c)
        if ka == "int" and kc != "int":
            af = b._tmp("af")
            b.op("Cast", [a], output=af, attrs={"to": 1}, dtype="float32")
            a = af
            b.out_dtype, b.int_mode = "float32", False
            b.node.meta["npux_float_dtype"] = "float32"
        elif kc == "int" and ka != "int":
            cf = b._tmp("cf")
            b.op("Cast", [c], output=cf, attrs={"to": 1}, dtype="float32")
            c = cf
            b.out_dtype, b.int_mode = "float32", False
            b.node.meta["npux_float_dtype"] = "float32"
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
    "multiply.Tensor": "Mul", "multiply.default": "Mul",
    "div.Tensor": "Div", "div.default": "Div",
    "divide.Tensor": "Div", "divide.default": "Div",
    "true_divide.Tensor": "Div", "true_divide.default": "Div",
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
          "reshape.default", "reshape",
          "reshape_as.default", "reshape_as",
          "view_as.default", "view_as",
          "unflatten.int", "unflatten.default")
def _lower_reshape(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("Reshape", [x], attrs={"shape": list(b.out_shape)})
    return b.finish()


@register("glu.default", "glu")
def _lower_glu(node, weights):
    """GLU：沿 dim 拆两半，``a * sigmoid(b)``（Conformer 卷积模块使用）。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "glu 输入")
    nd = len(in_shape)
    dim = int(_arg(args, node.kwargs, 1, "dim", -1))
    if dim < 0:
        dim += nd
    if not (0 <= dim < nd):
        raise LoweringUnsupported(f"glu dim 越界: {dim} rank={nd}")
    size = int(in_shape[dim])
    if size % 2:
        raise LoweringUnsupported(f"glu dim 大小必须为偶数: {size}")
    half = size // 2
    part_shape = list(in_shape)
    part_shape[dim] = half
    a = _add_slice_op(b, x, [0], [half], [dim], [1], shape=tuple(part_shape))
    c = _add_slice_op(b, x, [half], [size], [dim], [1], shape=tuple(part_shape))
    sig = b._tmp("sig")
    b.op("Sigmoid", [c], output=sig, shape=tuple(part_shape))
    b.op("Mul", [a, sig], output=node.name, shape=tuple(part_shape))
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
    if not (0 <= start <= end < nd):
        raise LoweringUnsupported(f"flatten dims 越界: start={start}, end={end}, nd={nd}")
    if end != nd - 1:
        # X23：中间维合并（Falcon new_decoder_architecture 的 `flatten(2, 3)`）——
        # 相邻维合并是连续 view，直接 Reshape 到节点目标 shape。
        b.op("Reshape", [x], attrs={"shape": list(b.out_shape)})
        return b.finish()
    b.op("Flatten", [x], attrs={"axis": start})
    return b.finish()


@register("transpose.int", "transpose.dimname",
          "swapaxes.default", "swapaxes.int", "swapaxes")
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


def _lower_t(node, weights):
    """`torch.t` / `Tensor.T`（aten.t）：仅 2D 矩阵转置，等价 Transpose perm=[1,0]。"""
    b = _Builder(node, weights)
    x_val = _arg(node.args, node.kwargs, 0, "self")
    in_shape = _arg_shape(x_val, "t 输入")
    if len(in_shape) != 2:
        raise LoweringUnsupported(f"t 仅支持 2D 输入，收到 {in_shape}")
    x = _operand(b, x_val, "x")
    b.op("Transpose", [x], attrs={"perm": [1, 0]})
    return b.finish()


@register("t.default", "t")
def _lower_t_reg(node, weights):
    return _lower_t(node, weights)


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


@register("movedim.int", "movedim.intlist")
def _lower_movedim(node, weights):
    """X36：`torch.movedim`（单维与维度列表）统一折叠成一条 Transpose。

    movedim 只是「把 source 维抽出、按 destination 位置插回」的置换；
    负维按 rank 归一化，目的位置升序逐个插入即可还原 ATen 语义
    （与 torch.movedim 对拍覆盖 2D–5D 的单/多维多目标组合）。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "movedim 输入")
    nd = len(in_shape)
    srcs = [d % nd for d in _dims(_arg(args, node.kwargs, 1, "source"), "movedim source")]
    dsts = [d % nd for d in _dims(_arg(args, node.kwargs, 2, "destination"), "movedim destination")]
    if len(srcs) != len(dsts):
        raise LoweringUnsupported(f"movedim source/destination 长度不一致: {srcs} vs {dsts}")
    if len(set(srcs)) != len(srcs) or len(set(dsts)) != len(dsts):
        raise LoweringUnsupported(f"movedim 维度重复: {srcs} -> {dsts}")
    perm = [d for d in range(nd) if d not in srcs]
    for dst, src in sorted(zip(dsts, srcs)):
        perm.insert(dst, src)
    if perm == list(range(nd)):
        _same_shape_copy(b, x)
        return b.finish()
    b.op("Transpose", [x], attrs={"perm": perm})
    return b.finish()


@register("numpy_T.default", "numpy_T")
def _lower_numpy_t(node, weights):
    """`x.T`：dim >= 2 时等价于按维逆序的 permute（1D/0D 是恒等）。

    X22：Falcon 的权重按 [in, out] 存放，`F.linear(x, weight.T)` 在导出图里是
    `aten.numpy_T` 而不是 `aten.t` / `transpose`，直接映射到已有的 Transpose。
    """
    b = _Builder(node, weights)
    x_val = _arg(node.args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    nd = len(_arg_shape(x_val, "numpy_T 输入"))
    if nd < 2:
        _same_shape_copy(b, x)
        return b.finish()
    b.op("Transpose", [x], attrs={"perm": list(reversed(range(nd)))})
    return b.finish()


@register("unsqueeze.default", "unsqueeze")
def _lower_unsqueeze(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    _adopt_float_input(b, x, source=x_val)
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
    _adopt_float_input(b, x, source=x_val)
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


@register("cat.default", "cat", "concat.default", "concat",
          "concatenate.default", "concatenate")
def _lower_cat(node, weights):
    b = _Builder(node, weights)
    args = node.args
    seq = _arg(args, node.kwargs, 0, "tensors")
    if not isinstance(seq, (list, tuple)) or not seq:
        raise LoweringUnsupported("cat 输入不是非空序列")
    inputs = []
    kept_shapes = []
    dim_raw = int(_arg(args, node.kwargs, 1, "dim", 0))
    for v in seq:
        # 空常量（GPT-2 的 `past_key_values` 初值就是 shape [0]）在 Concat 里是恒等项，
        # 留着会被 vpux 判成「rank 不一致」（[0] vs [2,4,16,16]）。
        try:  # 空常量判定是尽力而为，求值失败不影响正常 Concat
            arr = _eval_int_const(v, weights) if _is_node(v) else None
        except Exception:
            arr = None
        if arr is not None and np.asarray(arr).size == 0:
            continue
        inputs.append(_operand(b, v, "cat 输入"))
        kept_shapes.append(_arg_shape(v, "cat 输入"))
    if not inputs:
        raise LoweringUnsupported("cat 全为空常量")
    if len(inputs) == 1:
        _same_shape_copy(b, inputs[0])
        return b.finish()
    dim = dim_raw
    first_shape = kept_shapes[0]
    if first_shape:
        dim = dim % len(first_shape)
    b.op("Concat", inputs, attrs={"axis": dim})
    return b.finish()


# ---------------------------------------------------------------------------
# 卷积 / 归一化 / 池化
# ---------------------------------------------------------------------------

@register("conv3d.default", "conv3d", "conv3d.padding")
def _lower_conv3d(node, weights):
    """Conv3d：整块 patch 走 MatMul；通用形态按时间核切片拆成 kD 个 Conv2D 求和。

    NPU 无原生 Conv3D。对 group=1 的一般 5D 卷积：
    - 输入先按 (pD,pH,pW) Pad，沿 D 轴用常量 Gather 取出每个 kernel 时刻对应的
      Do 帧并折叠为批维 [N*Do, C, Hpad, Wpad]；
    - 每个时间核位置 kd 用 2D Conv（权重 w[:,:,kd,:,:]，strides=(sH,sW)，
      dilation=(dH,dW)）求部分输出；
    - 各 kd 输出 Add 求和，再 [N,Do,C,Ho,Wo]→[N,C,Do,Ho,Wo] 并加 bias。
    整块 patch（kernel==输入空间且 stride==kernel、无 pad/dil）仍走原 MatMul 快路径。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    w_val = _tensor_node(_arg(args, node.kwargs, 1, "weight"), "conv3d weight")
    w_arr = _lifted_weight_array(w_val, weights)
    if w_arr is None:
        raise LoweringUnsupported("conv3d 权重不是 lifted parameter/buffer")
    in_shape = _arg_shape(x_val, "conv3d 输入")
    w_shape = _arg_shape(w_val, "conv3d 权重")
    if len(in_shape) != 5 or w_arr.ndim != 5:
        raise LoweringUnsupported(f"conv3d 仅支持 5D 输入/权重: {in_shape}, {w_arr.shape}")

    def _triple(raw, name, default=1):
        if isinstance(raw, (int, np.integer)):
            v = [int(raw)] * 3
        else:
            v = [int(t) for t in raw]
            if len(v) == 1:
                v = v * 3
        if len(v) != 3:
            raise LoweringUnsupported(f"conv3d {name} 不是 3 元组: {raw!r}")
        return v

    stride = _triple(_arg(args, node.kwargs, 3, "stride", 1), "stride")
    padding_raw = _arg(args, node.kwargs, 4, "padding", 0)
    dil = _triple(_arg(args, node.kwargs, 5, "dilation", 1), "dilation")
    groups = int(_arg(args, node.kwargs, 6, "groups", 1))
    kshape = [int(v) for v in w_shape[2:]]
    if groups < 1:
        raise LoweringUnsupported(f"conv3d groups 非法: {groups}")
    if isinstance(padding_raw, str):
        if padding_raw == "valid":
            pad_b = [0, 0, 0]
            pad_e = [0, 0, 0]
        elif padding_raw == "same":
            if stride != [1, 1, 1]:
                raise LoweringUnsupported(
                    f"conv3d padding='same' 不支持 stride={stride}")
            total = [dil[i] * (kshape[i] - 1) for i in range(3)]
            pad_b = [t // 2 for t in total]
            pad_e = [t - b for t, b in zip(total, pad_b)]
        else:
            raise LoweringUnsupported(f"conv3d padding={padding_raw!r} 暂不支持")
    else:
        pad_b = _triple(padding_raw, "padding", 0)
        pad_e = list(pad_b)
    if min(stride) <= 0 or min(dil) <= 0 or any(p < 0 for p in pad_b + pad_e):
        raise LoweringUnsupported(
            f"conv3d 参数非法: stride={stride} pad_b={pad_b} pad_e={pad_e} dilation={dil}")

    is_whole_patch = (
        groups == 1
        and kshape == [int(v) for v in in_shape[2:]] and stride == kshape
        and not any(pad_b) and not any(pad_e) and all(d == 1 for d in dil)
    )
    if is_whole_patch:
        n = int(in_shape[0])
        kdim = int(np.prod(in_shape[1:]))
        o = int(w_shape[0])
        if int(w_shape[1]) * int(np.prod(kshape)) != kdim:
            raise LoweringUnsupported(f"conv3d 权重输入维与输入不匹配: {w_shape} vs {in_shape}")
        xsh = b.const(np.asarray([n, kdim], dtype=np.int64), "xshape", dtype=np.int64)
        xflat = b._tmp("xflat")
        b.op("Reshape", [x, xsh], xflat, shape=(n, kdim))
        wmat = np.ascontiguousarray(w_arr.reshape(o, kdim).T, dtype=np.float32)
        wname = b.const(wmat, "wmat")
        cur = b._tmp("mm")
        b.op("MatMul", [xflat, wname], cur,
             attrs={"transpose_a": False, "transpose_b": False}, shape=(n, o))
    else:
        n, cin, din, hin, win = (int(v) for v in in_shape)
        cout, cin_w, kd, kh, kw = (int(v) for v in w_arr.shape)
        if cin % groups != 0 or cout % groups != 0 or cin != cin_w * groups:
            raise LoweringUnsupported(
                f"conv3d 分组通道不匹配: in={cin} weight={w_shape} groups={groups}")
        sd, sh, sw = stride
        pbd, pbh, pbw = pad_b
        ped, peh, pew = pad_e
        dd, dh, dw = dil
        do = (din + pbd + ped - dd * (kd - 1) - 1) // sd + 1
        ho = (hin + pbh + peh - dh * (kh - 1) - 1) // sh + 1
        wo = (win + pbw + pew - dw * (kw - 1) - 1) // sw + 1
        if min(do, ho, wo) <= 0:
            raise LoweringUnsupported(
                f"conv3d 输出尺寸非法: in={in_shape} w={w_shape} stride={stride} pad_b={pad_b} pad_e={pad_e} dil={dil}")
        out_shape = (n, cout, do, ho, wo)
        if tuple(int(v) for v in b.out_shape) != out_shape:
            raise LoweringUnsupported(
                f"conv3d 导出形状 {tuple(b.out_shape)} 与推算 {out_shape} 不一致")
        cur = x
        if any(pad_b) or any(pad_e):
            dpad = din + pbd + ped
            hpad = hin + pbh + peh
            wpad = win + pbw + pew
            pads = [0, 0, pbd, pbh, pbw, 0, 0, ped, peh, pew]
            pc = b.const(np.asarray(pads, dtype=np.int64), "pads", dtype=np.int64)
            fc = b.const(0.0, "fill", dtype=np.float32)
            padded = b._tmp("pad")
            b.op("Pad", [cur, pc, fc], padded,
                 attrs={"pads": pads, "mode": "constant", "value": 0.0},
                 shape=(n, cin, dpad, hpad, wpad))
            cur = padded
        else:
            dpad, hpad, wpad = din, hin, win
        ndo = n * do
        acc = None
        for ki in range(kd):
            d_idx = np.asarray([ki * dd + t * sd for t in range(do)], dtype=np.int32)
            sel = _gather_index(b, cur, 2, d_idx, "dsel",
                                shape=(n, cin, do, hpad, wpad))
            tr = b._tmp("trd")
            b.op("Transpose", [sel], tr, attrs={"perm": [0, 2, 1, 3, 4]},
                 shape=(n, do, cin, hpad, wpad))
            folded = _reshape_to(b, tr, (ndo, cin, hpad, wpad), "fold")
            w_slice = np.ascontiguousarray(w_arr[:, :, ki, :, :], dtype=np.float32)
            wn = b.const(w_slice, "w2d")
            part = b._tmp("c2d")
            b.op("Conv", [folded, wn], part, attrs={
                "strides": [sh, sw],
                "pads": [0, 0, 0, 0],
                "dilations": [dh, dw],
                "group": groups,
                "kernel_shape": [kh, kw],
                "auto_pad": "NOTSET",
            }, shape=(ndo, cout, ho, wo))
            if acc is None:
                acc = part
            else:
                nxt = b._tmp("cacc")
                b.op("Add", [acc, part], nxt, shape=(ndo, cout, ho, wo))
                acc = nxt
        acc5 = _reshape_to(b, acc, (n, do, cout, ho, wo), "acc5")
        out5 = b._tmp("out5")
        b.op("Transpose", [acc5], out5, attrs={"perm": [0, 2, 1, 3, 4]}, shape=out_shape)
        cur = out5
        bias = _arg(args, node.kwargs, 2, "bias")
        if bias is not None:
            if _is_node(bias):
                b_arr = _lifted_weight_array(bias, weights)
                if b_arr is None:
                    raise LoweringUnsupported("conv3d bias 不是 lifted parameter/buffer")
            elif hasattr(bias, "detach"):
                b_arr = bias.detach().cpu().numpy()
            else:
                b_arr = np.asarray(bias, dtype=np.float32)
            bn = b.const(np.asarray(b_arr, dtype=np.float32).reshape(1, cout, 1, 1, 1), "bias")
            with_bias = b._tmp("biasa")
            b.op("Add", [cur, bn], with_bias, shape=out_shape)
            cur = with_bias
        b.op("Identity", [cur], output=b.node_name, shape=out_shape)
        return b.finish()

    # 整块 patch 的尾部：bias + reshape 到原始输出形状
    bias = _arg(args, node.kwargs, 2, "bias")
    if bias is not None:
        if _is_node(bias):
            b_arr = _lifted_weight_array(bias, weights)
            if b_arr is None:
                raise LoweringUnsupported("conv3d bias 不是 lifted parameter/buffer")
        elif hasattr(bias, "detach"):
            b_arr = bias.detach().cpu().numpy()
        else:
            b_arr = np.asarray(bias, dtype=np.float32)
        bn = b.const(np.asarray(b_arr, dtype=np.float32).reshape(o), "bias")
        out = b._tmp("add")
        b.op("Add", [cur, bn], out, shape=(n, o))
        cur = out
    out_shape = tuple(int(d) for d in b.out_shape)
    osh = b.const(np.asarray(out_shape, dtype=np.int64), "outshape", dtype=np.int64)
    b.op("Reshape", [cur, osh], node.name, shape=out_shape)
    return b.finish()


@register("conv2d.default", "conv2d", "conv2d.padding")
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
    is_padding_overload = str(node.target).endswith("conv2d.padding")
    stride = _pair(_arg(args, node.kwargs, 3, "stride", 1), "conv2d stride")
    padding = _arg(args, node.kwargs, 4, "padding", "valid" if is_padding_overload else 0)
    dilation = _pair(_arg(args, node.kwargs, 5, "dilation", 1), "conv2d dilation")
    groups = int(_arg(args, node.kwargs, 6, "groups", 1))
    conv_x = x
    if isinstance(padding, str):
        if padding == "valid":
            pad = (0, 0)
        elif padding == "same":
            if stride != [1, 1]:
                raise LoweringUnsupported(
                    f"conv2d padding='same' 不支持 stride={stride}")
            in_shape = _arg_shape(x_val, "conv2d 输入")
            if len(in_shape) != 4:
                raise LoweringUnsupported(f"conv2d 输入不是 4D: {in_shape}")
            kh, kw = int(w_shape[2]), int(w_shape[3])
            tot_h = dilation[0] * (kh - 1)
            tot_w = dilation[1] * (kw - 1)
            pbh, pwh = tot_h // 2, tot_w // 2
            peh, pew = tot_h - pbh, tot_w - pwh
            if tot_h or tot_w:
                n, c, h, w_in = (int(v) for v in in_shape)
                pads = [0, 0, pbh, pwh, 0, 0, peh, pew]
                pc = b.const(np.asarray(pads, dtype=np.int64), "cpads", dtype=np.int64)
                fc = b.const(0.0, "cfill", dtype=np.float32)
                padded = b._tmp("cpad")
                b.op("Pad", [x, pc, fc], padded,
                     attrs={"pads": pads, "mode": "constant", "value": 0.0},
                     shape=(n, c, h + tot_h, w_in + tot_w))
                conv_x = padded
            pad = (0, 0)
        else:
            raise LoweringUnsupported(f"conv2d padding={padding!r} 暂不支持")
    else:
        pad = _pair(padding, "conv2d padding", 0)
    inputs = [conv_x, w.name]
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
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "max_pool2d 输入")
    if len(in_shape) != 4:
        raise LoweringUnsupported(f"max_pool2d 仅支持 4D 输入，收到 {in_shape}")
    n, c, h, w = (int(v) for v in in_shape)
    kernel = _pair(_arg(args, node.kwargs, 1, "kernel_size"), "max_pool2d kernel")
    stride_arg = _arg(args, node.kwargs, 2, "stride")
    stride = kernel if stride_arg is None else _pair(stride_arg, "max_pool2d stride")
    pad_arg = _arg(args, node.kwargs, 3, "padding", 0)
    pad = _pair(pad_arg, "max_pool2d padding", 0)
    dil = _pair(_arg(args, node.kwargs, 4, "dilation", 1), "max_pool2d dilation")
    ceil_mode = bool(_arg(args, node.kwargs, 5, "ceil_mode", False))
    if min(kernel) <= 0 or min(stride) <= 0 or min(dil) <= 0 or any(p < 0 for p in pad):
        raise LoweringUnsupported(
            f"max_pool2d 参数非法: k={kernel} s={stride} p={pad} dil={dil}")
    oh, ow = int(b.out_shape[2]), int(b.out_shape[3])
    eff_h = dil[0] * (kernel[0] - 1) + 1
    eff_w = dil[1] * (kernel[1] - 1) + 1
    if dil != [1, 1]:
        # X56：膨胀窗口不能直接交给 vpux MaxPool（无 dilation 属性）。先显式 Pad
        # （left/top=padding，right/bottom 吸收 ceil 尾垫，用 -30000 模拟 -inf），
        # 再按每个核 tap 用常量 Gather 取采样网格，最后逐 tap Max。
        if ceil_mode:
            tail_h = max(0, (oh - 1) * stride[0] + eff_h - (h + 2 * pad[0]))
            tail_w = max(0, (ow - 1) * stride[1] + eff_w - (w + 2 * pad[1]))
        else:
            formulas = [(h + 2 * pad[0] - eff_h) // stride[0] + 1,
                        (w + 2 * pad[1] - eff_w) // stride[1] + 1]
            if [oh, ow] != formulas:
                raise LoweringUnsupported(
                    f"max_pool2d 输出形状 {(oh, ow)} 与公式 {formulas} 不一致")
            tail_h = tail_w = 0
        hpad = h + 2 * pad[0] + tail_h
        wpad = w + 2 * pad[1] + tail_w
        cur = x
        if any(pad) or tail_h or tail_w:
            pads = [0, 0, pad[0], pad[1], 0, 0, pad[0] + tail_h, pad[1] + tail_w]
            pc = b.const(np.asarray(pads, dtype=np.int64), "mp2_pads", dtype=np.int64)
            fc = b.const(np.float32(-30000.0), "mp2_fill")
            padded = b._tmp("mp2_pad")
            b.op("Pad", [x, pc, fc], padded,
                 attrs={"pads": pads, "mode": "constant", "value": -30000.0},
                 shape=(n, c, hpad, wpad))
            cur = padded
        acc = None
        for hi in range(kernel[0]):
            h_idx = np.asarray([hi * dil[0] + t * stride[0] for t in range(oh)],
                               dtype=np.int32)
            hs = _gather_index(b, cur, 2, h_idx, "mp2_hg", shape=(n, c, oh, wpad))
            for wi in range(kernel[1]):
                w_idx = np.asarray([wi * dil[1] + t * stride[1] for t in range(ow)],
                                   dtype=np.int32)
                ws = _gather_index(b, hs, 3, w_idx, "mp2_wg", shape=(n, c, oh, ow))
                if acc is None:
                    acc = ws
                else:
                    nxt = b._tmp("mp2_tapmax")
                    b.op("Max", [acc, ws], nxt, shape=(n, c, oh, ow))
                    acc = nxt
        b.op("Identity", [acc], output=node.name, shape=(n, c, oh, ow))
        return b.finish()
    if ceil_mode:
        # X47：ceil_mode 的最后一窗会越出输入右侧/下侧（HGNetV2 stem MaxPool2d
        # kernel=2 stride=1 ceil_mode=True）。按目标 out_shape 反推尾部的显式 Pad
        # （常量 -30000 作 -inf 语义），再走普通 MaxPool，避免依赖 IR 的 ceil_mode 支持。
        tail_h = max(0, (oh - 1) * stride[0] + kernel[0] - (h + 2 * pad[0]))
        tail_w = max(0, (ow - 1) * stride[1] + kernel[1] - (w + 2 * pad[1]))
        if tail_h or tail_w:
            full = [0, 0, 0, 0, 0, 0, tail_h, tail_w]
            pc = b.const(np.asarray(full, dtype=np.int64), "mp_pads", dtype=np.int64)
            fc = b.const(np.asarray(-30000.0, dtype=np.float32), "mp_fill", dtype=np.float32)
            padded = b._tmp("mp_pad")
            pshape = (n, c, h + tail_h, w + tail_w)
            b.op("Pad", [x, pc, fc], output=padded,
                 attrs={"pads": full, "mode": "constant", "value": -30000.0}, shape=pshape)
            x = padded
    b.op("MaxPool", [x], attrs={
        "kernel_shape": kernel,
        "strides": stride,
        "pads": [pad[0], pad[1], pad[0], pad[1]],
        "auto_pad": "NOTSET",
    })
    return b.finish()


@register("max_pool1d.default", "max_pool1d")
def _lower_max_pool1d(node, weights):
    """一维最大池化：无 dilation 时 Unsqueeze 复用 MaxPool；膨胀窗口逐 tap Gather+Max。

    X43（Canine 的字符下采样 `MaxPool1d(kernel_size=downsampling_rate)`）。
    X56 起支持 dilation>1（及膨胀路径的 ceil_mode）。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    in_shape = _arg_shape(x_val, "max_pool1d 输入")
    if len(in_shape) != 3:
        raise LoweringUnsupported(f"max_pool1d 仅支持 3D [N,C,L] 输入，收到 {in_shape}")
    x = _operand(b, x_val, "x")
    kv = _arg(args, node.kwargs, 1, "kernel_size")
    k = int(kv[0]) if isinstance(kv, (list, tuple)) else int(kv)
    sv = _arg(args, node.kwargs, 2, "stride")
    if sv is None:
        s = k
    else:
        s = int(sv[0]) if isinstance(sv, (list, tuple)) else int(sv)
    pv = _arg(args, node.kwargs, 3, "padding", 0)
    p = int(pv[0]) if isinstance(pv, (list, tuple)) else int(pv)
    dv = _arg(args, node.kwargs, 4, "dilation", 1)
    d = int(dv[0]) if isinstance(dv, (list, tuple)) else int(dv)
    ceil_mode = bool(_arg(args, node.kwargs, 5, "ceil_mode", False))
    if k <= 0 or s <= 0 or p < 0 or d <= 0:
        raise LoweringUnsupported(
            f"max_pool1d 参数非法: k={k} s={s} p={p} d={d}")
    n, c, l = (int(v) for v in in_shape)
    out_l = int(b.out_shape[-1])
    if d != 1:
        # X56：膨胀窗口先显式 Pad（两端 p + ceil 尾垫，常量 -30000 作 -inf），
        # 再逐核位置用常量 Gather 采样并 Max；避免 vpux MaxPool 无 dilation 支持。
        eff = d * (k - 1) + 1
        if ceil_mode:
            tail = max(0, (out_l - 1) * s + eff - (l + 2 * p))
        else:
            formula = (l + 2 * p - eff) // s + 1
            if out_l != formula:
                raise LoweringUnsupported(
                    f"max_pool1d 输出长度 {out_l} 与公式 {formula} 不一致")
            tail = 0
        lpad = l + 2 * p + tail
        cur = x
        if p or tail:
            pads = [0, 0, p, 0, 0, p + tail]
            pc = b.const(np.asarray(pads, dtype=np.int64), "mp1_pads", dtype=np.int64)
            fc = b.const(np.float32(-30000.0), "mp1_fill")
            padded = b._tmp("mp1_pad")
            b.op("Pad", [x, pc, fc], padded,
                 attrs={"pads": pads, "mode": "constant", "value": -30000.0},
                 shape=(n, c, lpad))
            cur = padded
        acc = None
        for ki in range(k):
            idx = np.asarray([ki * d + t * s for t in range(out_l)], dtype=np.int32)
            tap = _gather_index(b, cur, 2, idx, "mp1_tap", shape=(n, c, out_l))
            if acc is None:
                acc = tap
            else:
                nxt = b._tmp("mp1_tapmax")
                b.op("Max", [acc, tap], nxt, shape=(n, c, out_l))
                acc = nxt
        b.op("Identity", [acc], output=node.name, shape=(n, c, out_l))
        return b.finish()
    if ceil_mode:
        raise LoweringUnsupported("max_pool1d ceil_mode 仅支持 dilation>1 路径")
    xu = b._tmp("xu")
    b.op("Unsqueeze", [x], output=xu, attrs={"axes": [2]}, shape=(n, c, 1, l))
    yp = b._tmp("yp")
    b.op("MaxPool", [xu], output=yp, attrs={
        "kernel_shape": [1, k],
        "strides": [1, s],
        "pads": [0, p, 0, p],
        "auto_pad": "NOTSET",
    }, shape=(n, c, 1, out_l))
    b.op("Squeeze", [yp], output=node.name, attrs={"axes": [2]}, shape=(n, c, out_l))
    return b.finish()


@register("avg_pool1d.default", "avg_pool1d")
def _lower_avg_pool1d(node, weights):
    """一维平均池化：Unsqueeze [N,C,1,L] → AveragePool(kernel=[1,k]) → Squeeze。

    X46（SEW / SEW-D 的 downsample_avg_pool）。仅支持 3D 输入、ceil_mode=False。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    in_shape = _arg_shape(x_val, "avg_pool1d 输入")
    if len(in_shape) != 3:
        raise LoweringUnsupported(f"avg_pool1d 仅支持 3D [N,C,L] 输入，收到 {in_shape}")
    x = _operand(b, x_val, "x")
    kv = _arg(args, node.kwargs, 1, "kernel_size")
    k = int(kv[0]) if isinstance(kv, (list, tuple)) else int(kv)
    sv = _arg(args, node.kwargs, 2, "stride")
    if sv is None:
        s = k
    else:
        s = int(sv[0]) if isinstance(sv, (list, tuple)) else int(sv)
    pv = _arg(args, node.kwargs, 3, "padding", 0)
    p = int(pv[0]) if isinstance(pv, (list, tuple)) else int(pv)
    ceil_mode = bool(_arg(args, node.kwargs, 4, "ceil_mode", False))
    count_include_pad = bool(_arg(args, node.kwargs, 5, "count_include_pad", True))
    if ceil_mode:
        raise LoweringUnsupported("avg_pool1d ceil_mode 暂不展开")
    n, c, l = (int(v) for v in in_shape)
    out_l = int(b.out_shape[-1])
    xu = b._tmp("xu")
    b.op("Unsqueeze", [x], output=xu, attrs={"axes": [2]}, shape=(n, c, 1, l))
    yp = b._tmp("yp")
    b.op("AveragePool", [xu], output=yp, attrs={
        "kernel_shape": [1, k],
        "strides": [1, s],
        "pads": [0, p, 0, p],
        "count_include_pad": int(count_include_pad),
        "auto_pad": "NOTSET",
    }, shape=(n, c, 1, out_l))
    b.op("Squeeze", [yp], output=node.name, attrs={"axes": [2]}, shape=(n, c, out_l))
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
    if divisor is not None:
        raise LoweringUnsupported("avg_pool2d divisor_override 暂不展开")
    if ceil_mode:
        # X13：torch 的 ceil_mode 会把窗口右下越界部分补出来算，但**分母只用窗口内
        # 真实落进输入的个数**（count_include_pad 只管显式 padding）。等价写法是
        # AvgPool 的 pads_end 只补右下、且 exclude-pad=True（分母剔除补出来的部分）。
        # 显式 padding>0 且 count_include_pad=True 时两套口径没法同时表达，直接拒绝。
        if any(pad):
            raise LoweringUnsupported("avg_pool2d ceil_mode 仅支持 padding=0")
        in_shape = _arg_shape(_arg(args, node.kwargs, 0, "self"), "avg_pool2d 输入")
        if len(in_shape) != 4:
            raise LoweringUnsupported(f"avg_pool2d 输入不是 4D: {in_shape}")
        h, w = int(in_shape[2]), int(in_shape[3])
        oh = -(-(h - kernel[0]) // stride[0]) + 1
        ow = -(-(w - kernel[1]) // stride[1]) + 1
        need_h = max(0, (oh - 1) * stride[0] + kernel[0] - h)
        need_w = max(0, (ow - 1) * stride[1] + kernel[1] - w)
        b.op("AveragePool", [x], attrs={
            "kernel_shape": kernel,
            "strides": stride,
            "pads": [0, 0, need_h, need_w],
            "count_include_pad": 0,
            "auto_pad": "NOTSET",
        }, shape=(int(in_shape[0]), int(in_shape[1]), oh, ow))
        return b.finish()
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
    if len(in_shape) != len(out_shape):
        raise LoweringUnsupported(f"upsample 输入输出秩不同: {in_shape} -> {out_shape}")
    # X13：不再限 4D——1D/3D/5D 一样发 scales（N/C 维比例天然是 1）
    scales = [float(o) / float(i) if i else 1.0 for i, o in zip(in_shape, out_shape)]
    sc = b.const(np.asarray(scales, dtype=np.float32), "scales", dtype=np.float32)
    if mode == "nearest":
        attrs = {
            "mode": "nearest",
            "coordinate_transformation_mode": "asymmetric",
            "nearest_mode": "floor",
        }
    elif mode == "nearest-exact":
        # torch 的 nearest-exact = floor((i + 0.5) * scale)
        attrs = {
            "mode": "nearest",
            "coordinate_transformation_mode": "tf_half_pixel_for_nn",
            "nearest_mode": "floor",
        }
    elif mode == "cubic":
        align = bool(_arg(args, node.kwargs, 2, "align_corners", False))
        attrs = {
            "mode": "cubic",
            "coordinate_transformation_mode": "align_corners" if align else "half_pixel",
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


@register("prelu.default", "prelu")
def _lower_prelu(node, weights):
    """PReLU：标量 slope 走 LeakyRelu；逐通道 slope 用 Relu/Sub/Expand/Mul/Add 展开。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    w_val = _arg(args, node.kwargs, 1, "weight")
    x = _operand(b, x_val, "x")
    w_arr = _lifted_weight_array(w_val, weights) if _is_node(w_val) else None
    if w_arr is None:
        raise LoweringUnsupported("prelu 的 weight 不是静态参数")
    w_flat = np.asarray(w_arr, dtype=np.float32).ravel()
    if w_flat.size == 1:
        b.op("LeakyRelu", [x], attrs={"alpha": float(w_flat[0])})
        return b.finish()
    in_shape = _arg_shape(x_val, "prelu 输入")
    if len(in_shape) < 2 or w_flat.size != int(in_shape[1]):
        raise LoweringUnsupported(
            f"prelu weight 形状 {tuple(w_arr.shape)} 与输入 {in_shape} 不匹配")
    slope = w_flat.reshape((1, int(in_shape[1])) + (1,) * (len(in_shape) - 2))
    slope_name = b.const(slope, "slope")
    shape_name = b.const(np.asarray(list(in_shape), dtype=np.int64), "shape", dtype=np.int64)
    slope_exp = b._tmp("slope_exp")
    b.op("Expand", [slope_name, shape_name], slope_exp, shape=in_shape)
    pos = b._tmp("pos")
    b.op("Relu", [x], pos)
    neg = b._tmp("neg")
    b.op("Sub", [x, pos], neg)
    scaled = b._tmp("scaled")
    b.op("Mul", [neg, slope_exp], scaled)
    b.op("Add", [pos, scaled], node.name)
    return b.finish()


@register("upsample_bilinear2d.vec", "upsample_bilinear2d.default", "upsample_bilinear2d")
def _lower_upsample_bilinear(node, weights):
    return _lower_upsample(node, weights, "linear")


@register("upsample_linear1d.vec", "upsample_linear1d.default", "upsample_linear1d")
def _lower_upsample_linear1d(node, weights):
    return _lower_upsample(node, weights, "linear")


@register("expand.default", "expand", "broadcast_to.default", "broadcast_to")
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


@register("outer.default", "outer")
def _lower_outer(node, weights):
    """torch.outer(a, b) → Reshape(m,1)/(1,n) + Expand + Mul。"""
    b = _Builder(node, weights)
    args = node.args
    a_val = _arg(args, node.kwargs, 0, "self", args[0] if args else None)
    c_val = _arg(args, node.kwargs, 1, "vec2", args[1] if len(args) > 1 else None)
    a = _operand(b, a_val, "a")
    c = _operand(b, c_val, "b")
    ash = _arg_shape(a_val, "outer input")
    csh = _arg_shape(c_val, "outer vec2")
    m = int(np.prod(ash))
    n = int(np.prod(csh))
    if tuple(ash) != (m,):
        sh = b.const(np.asarray([m], dtype=np.int64), "ash", dtype=np.int64)
        a2 = b._tmp("aflat")
        b.op("Reshape", [a, sh], a2, shape=(m,))
        a = a2
    if tuple(csh) != (n,):
        sh = b.const(np.asarray([n], dtype=np.int64), "csh", dtype=np.int64)
        c2 = b._tmp("cflat")
        b.op("Reshape", [c, sh], c2, shape=(n,))
        c = c2
    sh1 = b.const(np.asarray([m, 1], dtype=np.int64), "a_col", dtype=np.int64)
    acol = b._tmp("acol")
    b.op("Reshape", [a, sh1], acol, shape=(m, 1))
    sh2 = b.const(np.asarray([1, n], dtype=np.int64), "c_row", dtype=np.int64)
    crow = b._tmp("crow")
    b.op("Reshape", [c, sh2], crow, shape=(1, n))
    ae = _expand_to(b, acol, (m, 1), (m, n))
    ce = _expand_to(b, crow, (1, n), (m, n))
    b.op("Mul", [ae, ce], node.name, shape=(m, n))
    return b.finish()


def _add_slice_op(b: _Builder, x: str, starts, ends, axes, steps,
                  output: str | None = None, shape: tuple | None = None,
                  dtype: str | None = None):
    starts_l = [int(v) for v in starts]
    ends_l = [int(v) for v in ends]
    axes_l = [int(v) for v in axes]
    steps_l = [int(v) for v in steps]
    st = b.const(np.asarray(starts_l, dtype=np.int64), "st", dtype=np.int64)
    en = b.const(np.asarray(ends_l, dtype=np.int64), "en", dtype=np.int64)
    ax = b.const(np.asarray(axes_l, dtype=np.int64), "ax", dtype=np.int64)
    sp = b.const(np.asarray(steps_l, dtype=np.int64), "sp", dtype=np.int64)
    if output is None:
        # 默认不能落节点名：im2col / split 一次会发多个 Slice，落同名会让 vpux 反序列化
        # 建出重名层（`Attempt to access node N that not in graph`）。终态调用要显式传 output。
        output = b._tmp("sl")
    return b.op("Slice", [x, st, en, ax, sp], output, attrs={
        "starts": starts_l, "ends": ends_l, "axes": axes_l, "steps": steps_l,
    }, shape=shape, dtype=dtype)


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
    # X38（GPT-Neo）：bool lifted weight（causal/global attention_bias）不能作为
    # Slice 的输入进 NPU——vpux 折叠后留下 boolean 常量，和 f16 做 Mul 报
    # element type 不一致。这里直接在 host 侧切片并内联成 0/1 浮点常量。
    warr = weights.get(x_val.name) if _is_node(x_val) else None
    if warr is not None and np.asarray(warr).dtype == np.bool_:
        arr = np.asarray(warr)
        if tuple(arr.shape) != tuple(in_shape):
            arr = arr.reshape(in_shape)
        sl = [slice(None)] * nd
        sl[dim] = slice(start, end, step)
        md = b.mask_dtype if b.mask_dtype in ("float16", "float32") else "float16"
        sub = np.ascontiguousarray(arr[tuple(sl)].astype(np.float16 if md == "float16" else np.float32))
        c = b.const(sub, "boolw", dtype=sub.dtype)
        b.op("Identity", [c], output=b.node_name, dtype=b.out_dtype)
        return b.finish()
    _add_slice_op(b, x, [start], [end], [dim], [step], output=b.node_name)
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
    # X40：vpux 的 GatherElements 对整数 data 会产错值（i32 输出变成 f16 位模式垃圾，
    # RoBERTa-PreLayerNorm 的 token_type_ids 全 0 gather 后变成 inf）。整数数据先 Cast
    # 到浮点再 GatherElements，出来后 Cast 回 i32；浮点 data 路径不变。
    dval = getattr(data_val, "meta", {}).get("val") if hasattr(data_val, "meta") else None
    data_dt = _dtype_name(dval) or b.dtypes.get(x)
    int_data = data_dt in ("int64", "int32", "int16", "int8", "uint8", "long", "int")
    fcast_to = _float_cast_to(b)
    fdt = "float16" if fcast_to == 10 else "float32"
    if int_data:
        xf = b._tmp("dataf")
        b.op("Cast", [x], output=xf, attrs={"to": fcast_to},
             shape=data_shape, dtype=fdt)
        x = xf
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
        if dt in ("int32", "int64"):
            # 位置 id 链在 IR 里是浮点（见 `_lower_to_layout` 的注释），Gather* 只吃整数。
            # 形状必须显式给索引自己的 shape：`_Builder.op` 默认落节点输出形状，
            # 会把 (1,16) 的索引写成 (2,16,64)，编译器随后按 broadcast 判成 f16 索引。
            ishape = _arg_shape(idx_val, "gather index")
            curl = b.dtypes.get(idx)
            if curl in ("float16", "float32") or (curl is None and _is_node(idx_val)):
                c = b._tmp("idx32")
                b.op("Cast", [idx], output=c, attrs={"to": 6},
                     shape=ishape, dtype="int32")
                idx = c
    else:
        raise LoweringUnsupported(f"gather index 类型不认识: {type(idx_val).__name__}")
    if int_data:
        gf = b._tmp("gf")
        b.op("GatherElements", [x, idx], output=gf, attrs={"axis": dim},
             shape=b.out_shape, dtype=fdt)
        b.op("Cast", [gf], attrs={"to": 6}, dtype="int32")
    else:
        b.op("GatherElements", [x, idx], attrs={"axis": dim})
    return b.finish()


@register("embedding.default", "embedding")
def _lower_embedding(node, weights):
    b = _Builder(node, weights)
    args = node.args
    w = _tensor_node(_arg(args, node.kwargs, 0, "weight"), "embedding weight")
    if w.name not in weights:
        raise LoweringUnsupported("embedding 权重不是 lifted parameter/buffer")
    idx_val = _arg(args, node.kwargs, 1, "indices")
    idx = _operand(b, idx_val, "indices")
    idx_meta = _dtype_name(getattr(idx_val, "meta", {}).get("val"))
    if idx_meta in ("int64", "int32", "int16", "int8", "uint8", "long", "int"):
        # 掩码/位置 id 链在 IR 里是浮点（序列长度内的整数在 f16 里精确），
        # 但 Gather 的索引端口必须是整数：这里无条件补一次 Convert 到 i32。
        # 常量索引已经在 _const_index_array 里内联过，不会走到这条。
        c = b._tmp("idx32")
        b.op("Cast", [idx], output=c, attrs={"to": 6},
             shape=_arg_shape(idx_val, "embedding indices"), dtype="int32")
        idx = c
    b.op("Gather", [w.name, idx], attrs={"axis": 0, "batch_dims": 0})
    return b.finish()


def _lower_pad_common(node, weights, pad, value, mode: str = "constant"):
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
    if mode != "constant":
        # X13：reflect / replicate / circular 都等价于"沿该维按索引表做一次 Gather"，
        # vpux 没有对应 Pad 模式，但 Gather 是稳的。
        if mode not in ("reflect", "replicate", "circular"):
            raise LoweringUnsupported(f"pad mode={mode!r} 暂不展开")
        if any(v < 0 for v in begins + ends):
            raise LoweringUnsupported("负 padding（裁剪）暂不展开")
        cur, cur_shape = x, list(in_shape)
        for dim in range(nd):
            l, r = begins[dim], ends[dim]
            if l == 0 and r == 0:
                continue
            n = int(in_shape[dim])
            base = np.arange(n, dtype=np.int32)
            if mode == "circular":
                if l > n or r > n:
                    raise LoweringUnsupported(f"circular pad {l}/{r} 超过维度 {n}")
                left = np.arange(n - l, n, dtype=np.int32)
                right = np.arange(0, r, dtype=np.int32)
            else:
                if mode == "reflect":
                    if l >= n or r >= n:
                        raise LoweringUnsupported(f"reflect pad {l}/{r} 需要小于维度 {n}")
                    left = np.arange(l, 0, -1, dtype=np.int32)
                    right = np.arange(n - 2, n - 2 - r, -1, dtype=np.int32)
                else:  # replicate
                    left = np.zeros(l, dtype=np.int32)
                    right = np.full(r, n - 1, dtype=np.int32)
            idx = np.concatenate([left, base, right])
            new_shape = list(cur_shape)
            new_shape[dim] = int(idx.size)
            cur = _gather_index(b, cur, dim, idx, "pidx", tuple(new_shape))
            cur_shape = new_shape
        b.op("Identity", [cur], output=b.node_name, shape=tuple(cur_shape))
        return b.finish()
    # X37：constant pad 支持负 padding（裁剪）——RWKV 的 time_shift
    # `ZeroPad2d((0, 0, 1, -1))` 会导出 pad=[0,0,1,-1]，直接把负数交给 NPU Pad
    # 会静默算错。这里先 Slice 裁掉负 padding 部分（多轴合并成一条 Slice），
    # 再对剩余的正 padding 发普通 Pad；全部是裁剪时只发 Slice。
    if any(v < 0 for v in begins + ends):
        crop_axes: list[int] = []
        crop_starts: list[int] = []
        crop_ends: list[int] = []
        mid_shape = list(in_shape)
        for dim in range(nd):
            n = int(in_shape[dim])
            cb = max(0, -int(begins[dim]))
            ce = n - max(0, -int(ends[dim]))
            if cb or ce != n:
                if ce < cb:
                    raise LoweringUnsupported(
                        f"负 padding 裁剪过多: dim={dim} size={n} begins={begins[dim]} ends={ends[dim]}")
                crop_axes.append(dim)
                crop_starts.append(cb)
                crop_ends.append(ce)
                mid_shape[dim] = ce - cb
        pos_begins = [max(0, int(v)) for v in begins]
        pos_ends = [max(0, int(v)) for v in ends]
        has_pos_pad = any(pos_begins) or any(pos_ends)
        cur_x = x
        slice_out = b._tmp("pad_crop") if has_pos_pad else b.node_name
        _add_slice_op(b, cur_x, crop_starts, crop_ends, crop_axes, [1] * len(crop_axes),
                      output=slice_out, shape=tuple(mid_shape))
        cur_x = slice_out
        if not has_pos_pad:
            return b.finish()
        full = pos_begins + pos_ends
        pc = b.const(np.asarray(full, dtype=np.int64), "pads", dtype=np.int64)
        fc = b.const(value, "fill", dtype=np.float32)
        b.op("Pad", [cur_x, pc, fc], attrs={"pads": full, "mode": "constant", "value": value})
        return b.finish()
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
    """`_to_copy` / `to(dtype=...)` 统一走 `_lower_to_layout` 的 dtype 规则。

    Z24：strict=False 导出图里 `gt.to(int64)` / 浮点位置链 `.to(int64)` 会保留成
    `aten._to_copy.default`（strict=True 则是 `aten.to.dtype`），两者语义等价。
    之前这里只允许浮点/整数→浮点 cast，bool→整数与 float→整数的相对位置掩码链
    被迫回退；复用更完整的 `_lower_to_layout` 可覆盖这些形态且避免两套 cast 规则漂移。
    """
    return _lower_to_layout(node, weights)


def _lower_const_fill(node, weights, fill) -> LoweredNode:
    b = _Builder(node, weights)
    dt = np.int32 if b.int_mode else np.float32
    # X31：f16 通路里 ±inf 常量会在 scatter/mask 的 inf*0 处变 NaN；
    # 常量填充和标量掩码常量一样夹到 ±_F16_SAFE_BIG（softmax 意义下的无穷远）。
    if not b.int_mode and not np.isfinite(fill):
        fill = _safe_f16_scalar(fill)
    arr = np.full(b.out_shape, fill, dtype=dt)
    # X15：把「常量基张量的视图原地写」（zeros→select→fill_）烘进常量值。
    # 消费者读的是基张量本身（FX 别名），不这样折叠就会漏掉那次写、静默算错。
    updates = None
    if hasattr(node, "meta"):
        updates = node.meta.get("npux_inplace_updates")
    if updates:
        arr = arr.copy()
        for dim, idx, val in updates:
            slicer = [slice(None)] * arr.ndim
            slicer[int(dim) % arr.ndim] = int(idx)
            arr[tuple(slicer)] = np.asarray(val, dtype=dt)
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


@register("eye.default", "eye", "eye.m")
def _lower_eye(node, weights):
    """torch.eye(n, m) → 内联单位矩阵常量（GatedDeltaNet 的 chunk 下三角构造）。"""
    b = _Builder(node, weights)
    shape = tuple(int(v) for v in b.out_shape)
    if len(shape) != 2:
        raise LoweringUnsupported(f"eye 输出不是 2D: {shape}")
    arr = np.eye(shape[0], shape[1], dtype=np.float32)
    c = b.const(arr, "eye", dtype=np.float32)
    b.op("Identity", [c], dtype=b.out_dtype)
    return b.finish()


@register("fill_.Scalar", "fill_.Tensor")
def _lower_fill_inplace(node, weights):
    """fill_(v)：整张量填常量。**只允许 self 不是「某个常量基张量的视图」**。

    `mask[..., -1] = -10000.` 在 torch.export 里是 `zeros → select → fill_`，而真正的
    消费者（`add(x, zeros)`）读的是**基张量 zeros**、不是 select 的视图。此时把 fill_ 单独
    下沉会漏掉那次原地写，结果静默算错。这种别名链必须做图重写才能下沉，当前一律回退。
    """
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    if _is_node(self_val) and _op_key(self_val) in ("select.int", "select", "slice.Tensor",
                                                   "slice.default", "as_strided.default"):
        folded = bool(getattr(node, "meta", {}).get("npux_inplace_folded"))
        if not folded:
            raise LoweringUnsupported("fill_ 作用在非常量张量的视图上（原地写别名），暂不展开")
        # 这次写已经在基张量的常量里烘好了（见 _annotate_inplace_mask）；这里只需产出
        # 「更新后的视图」给（可能的）下游用：Slice 出该索引再 Squeeze 掉那一维。
        b = _Builder(node, weights)
        va = self_val.args
        base_val = va[0]
        dim = int(va[1]) % len(_arg_shape(base_val, "fill_ 视图基张量"))
        idx = int(va[2])
        x = _operand(b, base_val, "x")
        in_shape = _arg_shape(base_val, "fill_ 视图基张量")
        keep_shape = list(in_shape)
        keep_shape[dim] = 1
        sl = b._tmp("sl")
        _add_slice_op(b, x, [idx], [idx + 1], [dim], [1], output=sl,
                      shape=tuple(int(v) for v in keep_shape))
        b.op("Squeeze", [sl], output=b.node_name, attrs={"axes": [dim]})
        return b.finish()
    fill = _arg(args, node.kwargs, 1, "value")
    if _is_node(fill):
        arr = _const_index_array(fill, weights)
        if arr is not None and int(np.asarray(arr).size) == 1:
            fill = float(np.asarray(arr).reshape(-1)[0])
    if isinstance(fill, (int, float, bool, np.number)):
        return _lower_const_fill(node, weights, float(fill))
    raise LoweringUnsupported("fill_ 的 value 不是标量")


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


_DYNAMIC_OUTPUT_PRODUCERS = {
    "_unique2.default", "_unique2", "unique.default", "unique",
    "unique_dim.default", "unique_dim",
    "unique_dim_consecutive.default", "unique_dim_consecutive",
    "unique_consecutive.default", "unique_consecutive",
}


def _register_dynamic_output_stub(op_desc: str, detail: str):
    def fn(node, weights):
        raise _dynamic_output_unsupported(f"{op_desc}（{detail}）")
    return fn


for _nm, _desc, _detail in (
    ("nonzero.default", "nonzero", "非零元素个数随运行时数据变化"),
    ("nonzero", "nonzero", "非零元素个数随运行时数据变化"),
    ("masked_select.default", "masked_select", "被选中元素个数由运行时掩码决定"),
    ("masked_select", "masked_select", "被选中元素个数由运行时掩码决定"),
    ("_unique2.default", "unique", "唯一值个数由运行时数据决定"),
    ("_unique2", "unique", "唯一值个数由运行时数据决定"),
    ("unique.default", "unique", "唯一值个数由运行时数据决定"),
    ("unique", "unique", "唯一值个数由运行时数据决定"),
    ("unique_dim.default", "unique(dim=)", "该维唯一值个数由运行时数据决定"),
    ("unique_dim", "unique(dim=)", "该维唯一值个数由运行时数据决定"),
    ("unique_dim_consecutive.default", "unique_consecutive(dim=)", "该维唯一值个数由运行时数据决定"),
    ("unique_dim_consecutive", "unique_consecutive(dim=)", "该维唯一值个数由运行时数据决定"),
    ("unique_consecutive.default", "unique_consecutive", "唯一值个数由运行时数据决定"),
    ("unique_consecutive", "unique_consecutive", "唯一值个数由运行时数据决定"),
    ("bincount.default", "bincount", "输出长度由运行时最大取值决定（minlength 只是下界）"),
    ("bincount", "bincount", "输出长度由运行时最大取值决定（minlength 只是下界）"),
):
    _REGISTRY[_nm] = _register_dynamic_output_stub(_desc, _detail)


def _embedding_bag_index_operand(b: _Builder, val, weights, shape, what: str):
    """embedding_bag 的 indices / offsets：常量链内联 i32，运行时 Cast 到 i32。"""
    arr = _const_index_array(val, weights)
    if arr is None:
        t = _const_eval_torch(val, weights)
        if t is not None:
            try:
                arr = t.detach().cpu().numpy()
            except Exception:
                arr = None
    if arr is not None:
        arr = np.asarray(arr).reshape(-1)
        if tuple(arr.shape) != tuple(shape):
            raise LoweringUnsupported(f"embedding_bag {what} 常 shape 不符: {arr.shape} vs {shape}")
        return b.const(np.ascontiguousarray(arr.astype(np.int32)), what, dtype=np.int32)
    if not _is_node(val):
        raise LoweringUnsupported(f"embedding_bag {what} 不是张量节点")
    dt = _dtype_name(getattr(val, "meta", {}).get("val"))
    if dt not in ("int64", "int32", "int16", "int8", "uint8", "long", "int"):
        raise LoweringUnsupported(f"embedding_bag {what} dtype={dt} 不是整型")
    x = _operand(b, val, what)
    out = b._tmp(f"{what}32")
    b.op("Cast", [x], out, attrs={"to": 6}, shape=tuple(shape), dtype="int32")
    return out


def _lower_embedding_bag_impl(out_node, weights, producer, out_shape):
    """X58：embedding_bag → Gather(weight, indices) + 按 offset 袋掩码归约。

    支持 mode=sum(0)/mean(1)/max(2)、padding_idx、include_last_offset、
    per_sample_weights（仅 sum）、空袋与运行期/常量 offsets。每袋用
    [pos >= start] * [pos < end] 生成 mask 后对 N 行归约，输出 [B, D]。
    """
    b = _Builder(out_node, weights, out_shape=tuple(out_shape))
    pa = producer.args
    pk = producer.kwargs or {}
    w_val = _arg(pa, pk, 0, "weight")
    idx_val = _arg(pa, pk, 1, "indices")
    off_val = _arg(pa, pk, 2, "offsets")
    mode = int(_arg(pa, pk, 4, "mode", 0))
    psw = _arg(pa, pk, 6, "per_sample_weights", None)
    include_last = bool(_arg(pa, pk, 7, "include_last_offset", False))
    pidx = _arg(pa, pk, 8, "padding_idx", None)
    if mode not in (0, 1, 2):
        raise LoweringUnsupported(f"embedding_bag mode={mode} 非法（仅支持 sum/mean/max）")
    w_shape = _arg_shape(w_val, "embedding_bag weight")
    if len(w_shape) != 2:
        raise LoweringUnsupported(f"embedding_bag 权重不是 2D: {w_shape}")
    idx_shape = _arg_shape(idx_val, "embedding_bag indices")
    off_shape = _arg_shape(off_val, "embedding_bag offsets")
    if len(idx_shape) != 1 or len(off_shape) != 1:
        raise LoweringUnsupported(
            f"embedding_bag 仅支持 1D indices/offsets，收到 {idx_shape} / {off_shape}")
    n, d = int(idx_shape[0]), int(w_shape[1])
    m = int(off_shape[0])
    bags = m - 1 if include_last else m
    if bags <= 0:
        raise LoweringUnsupported(f"embedding_bag bags={bags} 非法（offsets 长度 {m}）")
    want_shape = (bags, d)
    if tuple(out_shape) != want_shape:
        raise LoweringUnsupported(
            f"embedding_bag 导出形状 {tuple(out_shape)} 与 {want_shape} 不一致")
    dt = b.out_dtype
    if dt not in ("float16", "float32"):
        raise LoweringUnsupported(f"embedding_bag 输出 dtype={dt} 暂不支持")
    if psw is not None and mode != 0:
        raise LoweringUnsupported("embedding_bag per_sample_weights 仅支持 mode='sum'")

    if n == 0:
        zarr = np.zeros((bags, d), dtype=np.float16 if dt == "float16" else np.float32)
        z = b.const(zarr, "zeros", dtype=dt)
        b.op("Identity", [z], output=b.node_name, shape=want_shape, dtype=dt)
        return b.finish()

    w = _operand(b, w_val, "weight")
    idx32 = _embedding_bag_index_operand(b, idx_val, weights, (n,), "idx")
    emb = b._tmp("emb")
    b.op("Gather", [w, idx32], emb, attrs={"axis": 0, "batch_dims": 0},
         shape=(n, d), dtype=dt)

    off32 = _embedding_bag_index_operand(b, off_val, weights, (m,), "off")
    BIG = b.const(np.asarray([1024.0], dtype=np.float32), "big", dtype=np.float32)
    ONE = b.const(np.asarray([1.0], dtype=np.float32), "one", dtype=np.float32)
    POS = b.const(np.arange(n, dtype=np.float32), "pos", dtype=np.float32)

    def _off_at(j: int, tag: str) -> str:
        ci = b.const(np.asarray([int(j)], dtype=np.int32), f"{tag}_i", dtype=np.int32)
        o = b._tmp(tag)
        b.op("Gather", [off32, ci], o, attrs={"axis": 0, "batch_dims": 0},
             shape=(1,), dtype="int32")
        of = b._tmp(f"{tag}f")
        b.op("Cast", [o], of, attrs={"to": 1}, shape=(1,), dtype="float32")
        return of

    valid_f32 = None
    if pidx is not None:
        if not isinstance(pidx, (int, np.integer)):
            raise LoweringUnsupported(f"embedding_bag padding_idx={pidx!r} 不是整数")
        if int(pidx) < 0 or int(pidx) >= int(w_shape[0]):
            raise LoweringUnsupported(f"embedding_bag padding_idx={pidx} 越界")
        idxf = b._tmp("idxf")
        b.op("Cast", [idx32], idxf, attrs={"to": 1}, shape=(n,), dtype="float32")
        pconst = b.const(np.asarray([float(int(pidx))], dtype=np.float32), "pad", dtype=np.float32)
        diff = b._tmp("padd")
        b.op("Sub", [idxf, pconst], diff, shape=(n,), dtype="float32")
        ad = b._tmp("padabs")
        b.op("Abs", [diff], ad, shape=(n,), dtype="float32")
        sc = b._tmp("padsc")
        b.op("Mul", [ad, BIG], sc, shape=(n,), dtype="float32")
        valid_f32 = b._tmp("padok")
        b.op("Clip", [sc], valid_f32, attrs={"min": 0.0, "max": 1.0},
             shape=(n,), dtype="float32")

    psw_f32 = None
    if psw is not None:
        ps = _operand(b, psw, "per_sample_weights")
        pdt = _dtype_name(getattr(psw, "meta", {}).get("val")) if _is_node(psw) else "float32"
        if pdt != "float32":
            psf = b._tmp("pswf")
            b.op("Cast", [ps], psf, attrs={"to": 1}, shape=(n,), dtype="float32")
            ps = psf
        psw_f32 = ps

    neg_val = float(np.finfo(np.float16).min) if dt == "float16" else -1.0e30
    NEG = b.const(np.asarray([neg_val], dtype=np.float16 if dt == "float16" else np.float32),
                  "neg", dtype=dt)
    ONE_DT = b.const(np.asarray([1.0], dtype=np.float16 if dt == "float16" else np.float32),
                     "one_dt", dtype=dt)

    rows: list[str] = []
    for bi in range(bags):
        s_f = _off_at(bi, f"st{bi}")
        if include_last or bi < bags - 1:
            e_f = _off_at(bi + 1, f"en{bi}")
        else:
            e_f = b.const(np.asarray([float(n)], dtype=np.float32), f"en{bi}", dtype=np.float32)
        # ge = pos >= start, lt = pos < end（整数差先 Clip 到 [-1,1] 防 f32 溢出）
        dp = b._tmp("dp")
        b.op("Sub", [POS, s_f], dp, shape=(n,), dtype="float32")
        cp = b._tmp("cp")
        b.op("Clip", [dp], cp, attrs={"min": -1.0, "max": 1.0}, shape=(n,), dtype="float32")
        mp = b._tmp("mp")
        b.op("Mul", [cp, BIG], mp, shape=(n,), dtype="float32")
        ap = b._tmp("ap")
        b.op("Add", [mp, ONE], ap, shape=(n,), dtype="float32")
        ge = b._tmp("ge")
        b.op("Clip", [ap], ge, attrs={"min": 0.0, "max": 1.0}, shape=(n,), dtype="float32")

        de = b._tmp("de")
        b.op("Sub", [e_f, POS], de, shape=(n,), dtype="float32")
        ce = b._tmp("ce")
        b.op("Clip", [de], ce, attrs={"min": -1.0, "max": 1.0}, shape=(n,), dtype="float32")
        me = b._tmp("me")
        b.op("Mul", [ce, BIG], me, shape=(n,), dtype="float32")
        lt = b._tmp("lt")
        b.op("Clip", [me], lt, attrs={"min": 0.0, "max": 1.0}, shape=(n,), dtype="float32")

        mf = b._tmp("mf")
        b.op("Mul", [ge, lt], mf, shape=(n,), dtype="float32")
        if valid_f32 is not None:
            mf2 = b._tmp("mf2")
            b.op("Mul", [mf, valid_f32], mf2, shape=(n,), dtype="float32")
            mf = mf2
        if psw_f32 is not None:
            mf3 = b._tmp("mf3")
            b.op("Mul", [mf, psw_f32], mf3, shape=(n,), dtype="float32")
            mf = mf3

        if dt == "float32":
            mask_dt = mf
        else:
            mask_dt = b._tmp("maskdt")
            b.op("Cast", [mf], mask_dt, attrs={"to": 10}, shape=(n,), dtype="float16")
        mcol = _reshape_to(b, mask_dt, (n, 1), f"mc{bi}", dtype=dt)
        wemb = b._tmp(f"wemb{bi}")
        b.op("Mul", [emb, mcol], wemb, shape=(n, d), dtype=dt)

        if mode == 0:
            row = b._tmp(f"row{bi}")
            b.op("ReduceSum", [wemb], row, attrs={"axes": [0], "keepdims": 1},
                 shape=(1, d), dtype=dt)
        elif mode == 1:
            sm = b._tmp(f"sm{bi}")
            b.op("ReduceSum", [wemb], sm, attrs={"axes": [0], "keepdims": 1},
                 shape=(1, d), dtype=dt)
            cnt = b._tmp("cntf")
            b.op("ReduceSum", [mf], cnt, attrs={"axes": [0], "keepdims": 1},
                 shape=(1,), dtype="float32")
            cntc = b._tmp("cntc")
            b.op("Clip", [cnt], cntc, attrs={"min": 1.0, "max": float(n) + 1.0},
                 shape=(1,), dtype="float32")
            if dt == "float32":
                cnt_dt = cntc
            else:
                cnt_dt = b._tmp("cntdt")
                b.op("Cast", [cntc], cnt_dt, attrs={"to": 10}, shape=(1,), dtype="float16")
            cnt_r = _reshape_to(b, cnt_dt, (1, 1), "cntr", dtype=dt)
            cnt_e = _expand_to(b, cnt_r, (1, 1), (1, d), dtype=dt, tag="cntx")
            row = b._tmp(f"row{bi}")
            b.op("Div", [sm, cnt_e], row, shape=(1, d), dtype=dt)
        else:
            inv = b._tmp("inv")
            b.op("Sub", [ONE_DT, mask_dt], inv, shape=(n,), dtype=dt)
            inv_col = _reshape_to(b, inv, (n, 1), "invr", dtype=dt)
            nb = b._tmp("nb")
            b.op("Mul", [inv_col, NEG], nb, shape=(n, 1), dtype=dt)
            nbx = _expand_to(b, nb, (n, 1), (n, d), dtype=dt, tag="nbx")
            masked = b._tmp(f"masked{bi}")
            b.op("Add", [wemb, nbx], masked, shape=(n, d), dtype=dt)
            rmax = b._tmp(f"rmax{bi}")
            b.op("ReduceMax", [masked], rmax, attrs={"axes": [0], "keepdims": 1},
                 shape=(1, d), dtype=dt)
            cnt = b._tmp("cntf")
            b.op("ReduceSum", [mf], cnt, attrs={"axes": [0], "keepdims": 1},
                 shape=(1,), dtype="float32")
            has = b._tmp("has")
            b.op("Clip", [cnt], has, attrs={"min": 0.0, "max": 1.0},
                 shape=(1,), dtype="float32")
            if dt == "float32":
                has_dt = has
            else:
                has_dt = b._tmp("hasdt")
                b.op("Cast", [has], has_dt, attrs={"to": 10}, shape=(1,), dtype="float16")
            has_r = _reshape_to(b, has_dt, (1, 1), "hasr", dtype=dt)
            has_e = _expand_to(b, has_r, (1, 1), (1, d), dtype=dt, tag="hasx")
            row = b._tmp(f"row{bi}")
            b.op("Mul", [rmax, has_e], row, shape=(1, d), dtype=dt)
        rows.append(row)

    if len(rows) == 1:
        b.op("Identity", [rows[0]], output=b.node_name, shape=want_shape, dtype=dt)
    else:
        b.op("Concat", rows, output=b.node_name, attrs={"axis": 0},
             shape=want_shape, dtype=dt)
    return b.finish()


@register("embedding_bag.padding_idx", "embedding_bag.default", "embedding_bag")
def _lower_embedding_bag(node, weights):
    pa = node.args
    pk = node.kwargs or {}
    w_val = _arg(pa, pk, 0, "weight")
    off_val = _arg(pa, pk, 2, "offsets")
    include_last = bool(_arg(pa, pk, 7, "include_last_offset", False))
    w_shape = _arg_shape(w_val, "embedding_bag weight")
    off_shape = _arg_shape(off_val, "embedding_bag offsets")
    if len(w_shape) != 2 or len(off_shape) != 1:
        raise LoweringUnsupported(f"embedding_bag 形状不支持: w{w_shape} off{off_shape}")
    bags = int(off_shape[0]) - (1 if include_last else 0)
    return _lower_embedding_bag_impl(node, weights, node, (bags, int(w_shape[1])))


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
    if pkey in _DYNAMIC_OUTPUT_PRODUCERS:
        raise _dynamic_output_unsupported(f"{pkey} 的唯一值/索引输出")
    if pkey in ("embedding_bag.padding_idx", "embedding_bag.default", "embedding_bag"):
        if idx != 0:
            raise LoweringUnsupported(f"embedding_bag 输出下标 {idx} 暂不支持（仅主输出 0）")
        return _lower_embedding_bag_impl(node, weights, producer,
                                         _arg_shape(node, "embedding_bag 输出"))
    if pkey in ("_scaled_dot_product_flash_attention_for_cpu.default",
                "_scaled_dot_product_flash_attention_for_cpu"):
        if idx != 0:
            raise LoweringUnsupported(
                f"flash_attention_for_cpu 输出下标 {idx} 暂不支持（仅主输出 0）")
        return _lower_sdpa_flash_cpu_impl(node, weights, producer)
    sq_dim = None  # unbind 切完还要把这维 Squeeze 掉（unbind 的本义就是降维）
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
        # max/min 的 values(0) / indices(1) 两个输出；带 dim 的 indices 走 ArgMax/ArgMin，
        # 全局 max/min（无 dim）的 indices 是摊平 argmax/argmin，仍不支持。
        if pkey in ("max.default", "min.default"):
            if idx != 0:
                raise LoweringUnsupported(f"{pkey} 的 indices 输出暂不支持")
            dim = None
            keep = False
        else:
            if idx not in (0, 1):
                raise LoweringUnsupported(f"{pkey} 输出下标 {idx} 非法")
            dim = int(pa[1]) if len(pa) > 1 and pa[1] is not None else None
            keep = bool(pa[2]) if len(pa) > 2 else False
        base = pa[0]
        b = _Builder(node, weights)
        x = _operand(b, base, "x")
        in_shape = _arg_shape(base, "max/min 输入") if dim is not None else None
        attrs: dict = {"keepdims": int(keep)}
        if dim is not None:
            attrs["axes"] = [dim % len(in_shape)]
        if idx == 0:
            b.op("ReduceMax" if pkey.startswith("max") else "ReduceMin", [x], attrs=attrs)
        elif pkey.startswith("max"):
            b.op("ArgMax", [x], attrs={"axis": attrs["axes"][0], "keepdims": int(keep)})
        else:
            # min.dim 的 indices = ArgMax(-x)；NPU 能力表只标定了 ArgMax，没有 ArgMin
            xdt = _dtype_name(getattr(base, "meta", {}).get("val"))
            if xdt not in ("float32", "float16"):
                xdt = "float32"
            neg = b._tmp("negx")
            b.op("Neg", [x], output=neg, shape=tuple(in_shape), dtype=xdt)
            b.op("ArgMax", [neg], attrs={"axis": attrs["axes"][0], "keepdims": int(keep)})
        return b.finish()
    elif pkey in ("unbind.int", "unbind"):
        # unbind(dim) 的第 idx 项 = 沿该维切 [idx, idx+1) 的一段
        base = pa[0]
        dim = int(pa[1]) if len(pa) > 1 and pa[1] is not None else 0
        in_shape = _arg_shape(base, "unbind 输入")
        dim %= len(in_shape)
        if idx < 0 or idx >= int(in_shape[dim]):
            raise LoweringUnsupported(f"unbind 第 {idx} 项越界（dim={dim} 长度 {in_shape[dim]}）")
        start = idx
        end = idx + 1
        sq_dim = dim
    elif pkey in ("topk.default", "topk"):
        # topk(values, indices)：idx=0 只取 values；idx=1 取 indices（TopK 双输出，
        # values 端口也一起绑定以满足 vpux TopK 层形状）。
        base = pa[0]
        k = pa[1]
        dim = int(pa[2]) if len(pa) > 2 and pa[2] is not None else -1
        largest = bool(pa[3]) if len(pa) > 3 else True
        srt = bool(pa[4]) if len(pa) > 4 else True
        b = _Builder(node, weights)
        x = _operand(b, base, "x")
        kk = b.const(np.asarray(int(k), dtype=np.int64), "k", dtype=np.int64)
        attrs = {"axis": dim, "largest": int(largest), "sorted": int(srt)}
        if idx == 0:
            b.op("TopK", [x, kk], attrs=attrs)
        elif idx == 1:
            vals = b._tmp("vals")
            out_shape = b.out_shape
            b.ops.append(LoweredOp("TopK", [x, kk], [vals, b.node_name], dict(attrs)))
            in_dtype = _dtype_name(getattr(base, "meta", {}).get("val"))
            b.shapes[vals] = out_shape
            b.dtypes[vals] = in_dtype if in_dtype in ("float32", "float16") else "float32"
            b.shapes[b.node_name] = out_shape
            b.dtypes[b.node_name] = "int32"
        else:
            raise LoweringUnsupported(f"topk 输出下标 {idx} 非法")
        return b.finish()
    elif pkey in ("sort.default", "sort.stable"):
        # sort(values, indices)：同样用全长度 TopK，idx=0 取 values，idx=1 取 indices。
        base = pa[0]
        kw = getattr(producer, "kwargs", {}) or {}
        dim = int(_arg(pa, kw, 1, "dim", -1))
        desc = bool(_arg(pa, kw, 2, "descending", False))
        b = _Builder(node, weights)
        x = _operand(b, base, "x")
        in_shape = _arg_shape(base, "sort 输入")
        if not in_shape:
            raise LoweringUnsupported("sort 不支持 0 维输入")
        dim %= len(in_shape)
        kk = b.const(np.asarray(int(in_shape[dim]), dtype=np.int64), "k", dtype=np.int64)
        attrs = {"axis": dim, "largest": 1 if desc else 0, "sorted": 1}
        if idx == 0:
            b.op("TopK", [x, kk], attrs=attrs)
        elif idx == 1:
            vals = b._tmp("vals")
            out_shape = b.out_shape
            b.ops.append(LoweredOp("TopK", [x, kk], [vals, b.node_name], dict(attrs)))
            in_dt = _dtype_name(getattr(base, "meta", {}).get("val"))
            b.shapes[vals] = out_shape
            b.dtypes[vals] = in_dt if in_dt in ("float32", "float16") else "float32"
            b.shapes[b.node_name] = out_shape
            b.dtypes[b.node_name] = "int32"
        else:
            raise LoweringUnsupported(f"sort 输出下标 {idx} 非法")
        return b.finish()
    elif pkey in ("var_mean.dim", "var_mean.correction", "var_mean"):
        return _lower_var_mean_getitem(node, weights, producer, idx)
    elif pkey in ("cummax.default", "cummax"):
        return _lower_cummax_getitem(node, weights, producer, idx)
    elif pkey.startswith("gradient."):
        return _lower_gradient_getitem(node, weights, producer, idx)
    elif pkey in ("adaptive_max_pool1d.default", "adaptive_max_pool1d",
                  "adaptive_max_pool2d.default", "adaptive_max_pool2d",
                  "adaptive_max_pool3d.default", "adaptive_max_pool3d"):
        return _lower_adaptive_max_pool_getitem(node, weights, producer, idx)
    elif pkey in ("meshgrid.indexing", "meshgrid"):
        # X47：DINOv3 ViT 的 2D RoPE 中心坐标用 torch.meshgrid(a, b, indexing="ij")
        # 生成；meshgrid 本身返回 tuple，导出成 meshgrid + 两个 builtin getitem。
        # 对第 idx 个输出：把第 idx 个 1D 输入在其余维 Unsqueeze 后显式 Expand 成目标形状。
        srcs = pa[0] if pa and isinstance(pa[0], (list, tuple)) else []
        if idx < 0 or idx >= len(srcs):
            raise LoweringUnsupported(f"meshgrid 输出下标 {idx} 越界（共 {len(srcs)} 个）")
        src_val = srcs[idx]
        src_shape = _arg_shape(src_val, "meshgrid 输入")
        b = _Builder(node, weights)
        target = tuple(int(d) for d in b.out_shape)
        if len(target) < 1:
            raise LoweringUnsupported("meshgrid 输出 shape 为空")
        if len(src_shape) != 1:
            raise LoweringUnsupported(f"meshgrid 仅支持 1D 输入，收到 {src_shape}")
        x = _operand(b, src_val, "x")
        u_shape = [1] * len(target)
        u_shape[idx] = int(src_shape[0])
        axes = [d for d in range(len(target)) if d != idx]
        if axes:
            u = b._tmp("mg")
            b.op("Unsqueeze", [x], output=u, attrs={"axes": axes}, shape=tuple(u_shape))
        else:
            u = x
        exp = _expand_to(b, u, tuple(u_shape), target)
        b.op("Identity", [exp], output=b.node_name, shape=target)
        return b.finish()
    else:
        raise LoweringUnsupported(f"getitem 的生产者不是 split/chunk/max: {pkey}")

    b = _Builder(node, weights)
    x = _operand(b, base, "x")
    if sq_dim is None:
        _add_slice_op(b, x, [start], [end], [dim], [1], output=b.node_name)
    else:
        sl = b._tmp("sl")
        in_shape = _arg_shape(base, "unbind 输入")
        keep_shape = list(in_shape)
        keep_shape[dim] = 1
        _add_slice_op(b, x, [start], [end], [dim], [1], output=sl,
                      shape=tuple(int(v) for v in keep_shape))
        b.op("Squeeze", [sl], output=b.node_name, attrs={"axes": [sq_dim]})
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

def _adopt_float_input(b: _Builder, x: str, source=None) -> bool:
    """整数语义节点吃到浮点 IR（掩码链/位置计数链）时，输出继续按浮点走。"""
    dt = b.dtypes.get(x)
    if dt not in ("float16", "float32") and source is not None:
        dt = (getattr(source, "meta", {}) or {}).get("npux_float_dtype")
    if dt in ("float16", "float32") and b.out_dtype == "int32":
        b.out_dtype = dt
        b.int_mode = False
        b.node.meta["npux_float_dtype"] = dt
        return True
    return False


def _same_shape_copy(b: _Builder, x: str, source=None) -> str:
    """同 shape 的 Reshape：承载 clone/contiguous/detach 这类纯别名语义。

    不用 Identity —— 导出器里的 Identity 只是把输出名改成生产者名，
    跨段时生产者未必在本段内；Reshape 是真实 DMA 层，边界行为可预期。
    """
    _adopt_float_input(b, x, source=source)
    return b.op("Reshape", [x], attrs={"shape": list(b.out_shape)})


@register("clone.default", "clone", "contiguous.default", "contiguous",
          "detach.default", "detach", "detach_.default",
          "_assert_tensor_metadata.default", "alias.default", "alias")
def _lower_alias_copy(node, weights):
    b = _Builder(node, weights)
    x_val = _arg(node.args, node.kwargs, 0, "self")
    if _is_node(x_val) and not getattr(b, "mask_mode", False):
        # X46：被 `_absorbed_nodes` 吸收的标量整数常量（SEW-D 的 detach_(lift_fresh_copy)）
        # 需要在这里内联成 i32 权重，否则段输入会引用一个没有产出者的节点名。
        src_dt = _dtype_name((getattr(x_val, "meta", {}) or {}).get("val"))
        arr = (_const_index_array(x_val, weights)
               if src_dt in ("int64", "int32", "int16", "int8", "uint8", "long", "int")
               else None)
        if (arr is not None and np.asarray(arr).dtype.kind in "iu"
                and int(np.asarray(arr).size) == 1):
            c = b.const(np.ascontiguousarray(np.asarray(arr).astype(np.int32)),
                        "constcopy", dtype=np.int32)
            b.op("Reshape", [c], attrs={"shape": list(b.out_shape)}, dtype="int32")
            return b.finish()
    x = _operand(b, x_val, "x")
    _same_shape_copy(b, x, source=x_val)
    return b.finish()


@register("lift_fresh_copy.default")
def _lower_lift_fresh_copy(node, weights):
    """常量张量的 copy_：值直接内联成内存权重，运行时不额外占张量。"""
    b = _Builder(node, weights)
    v = _arg(node.args, node.kwargs, 0, "self")
    if getattr(b, "mask_mode", False):
        # X22：Falcon 的掩码链里 `torch.tensor(True)` 导出成常量 bool 的
        # lift_fresh_copy；数值掩码模式下 True=1，直接把值化成浮点常量内联，
        # 不能让 bool 权重直通到 f16/f32 端口。
        arr = None
        if _is_node(v) and v.name in weights:
            arr = np.asarray(weights[v.name])
        elif hasattr(v, "detach"):
            arr = v.detach().cpu().numpy()
        if arr is None:
            raise LoweringUnsupported("lift_fresh_copy 掩码常量来源不可求值")
        md = np.float16 if b.out_dtype == "float16" else np.float32
        farr = np.ascontiguousarray((arr != 0).astype(md).reshape(b.out_shape))
        c = b.const(farr, "lift", dtype=md)
        b.op("Reshape", [c], attrs={"shape": list(b.out_shape)})
        return b.finish()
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
    """zeros_like/ones_like/full_like：常量 (1,) + Expand，不按元素数内联权重。"""
    b = _Builder(node, weights)
    v = b.const(float(fill), "fill")
    shape = b.const(np.asarray(list(b.out_shape), dtype=np.int64), "shape", dtype=np.int64)
    b.op("Expand", [v, shape])
    return b.finish()


@register("zeros_like.default", "zeros_like")
def _lower_zeros_like(node, weights):
    return _lower_like_fill(node, weights, 0.0)


@register("empty.memory_format", "empty")
def _lower_empty(node, weights):
    """empty：内容未定义，统一产出零张量（整数索引 buffer 走 i32 常量）。"""
    b = _Builder(node, weights)
    if b.int_mode:
        v = b.const(np.asarray(0, dtype=np.int32), "fill", dtype=np.int32)
    else:
        v = b.const(0.0, "fill")
    shape = b.const(np.asarray(list(b.out_shape), dtype=np.int64), "shape", dtype=np.int64)
    b.op("Expand", [v, shape])
    return b.finish()


@register("empty_like.default", "empty_like")
def _lower_empty_like(node, weights):
    """empty_like：内容未定义，统一产出全零（整数 buffer 走 i32 常量）。"""
    return _lower_empty(node, weights)


@register("ones_like.default", "ones_like")
def _lower_ones_like(node, weights):
    return _lower_like_fill(node, weights, 1.0)


@register("zero.default", "zero")
def _lower_zero(node, weights):
    """aten.zero（功能化后的 zero_）：产出同 shape 的全零张量。"""
    return _lower_like_fill(node, weights, 0.0)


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
    """`log(x)`：定义域先钳到 f16 最小正规数。

    vpux 的 Log 在 x<=0 上给 -inf，而我们的 where 是算术实现（c + (a-c)*m），
    一旦某一支是 ±inf 就会 `inf*0 -> NaN` 污染整条链（T5 的相对位置分桶
    就是 `log(0)` 落在被丢弃的那一支）。钳到 6.1e-5 让结果保持有限，
    被丢弃分支的具体取值不影响 select 结果。
    """
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    cl = b._tmp("pos")
    b.op("Clip", [x], cl, attrs={"min": 6.103515625e-05, "max": 3.3895313892515355e38})
    b.op("Log", [cl])
    return b.finish()


@register("expm1.default", "expm1")
def _lower_expm1(node, weights):
    """`expm1(x) = exp(x) - 1`（X24：Apertus 的激活/门控链用到）。"""
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    e = b._tmp("exp")
    b.op("Exp", [x], e)
    one = b.const(1.0, "one")
    b.op("Sub", [e, one], node.name)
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


@register("erfc.default", "erfc")
def _lower_erfc(node, weights):
    """erfc(x) = 1 − erf(x)（Erf 已有标定）。"""
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    e = b._tmp("erf")
    b.op("Erf", [x], e)
    one = b.const(1.0, "one")
    b.op("Sub", [one, e], output=node.name)
    return b.finish()


@register("exp2.default", "exp2")
def _lower_exp2(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    ln2 = b.const(float(np.log(2.0)), "ln2")
    q = b._tmp("q")
    b.op("Mul", [x, ln2], q)
    b.op("Exp", [q], output=node.name)
    return b.finish()


def _emit_log_domain(b: _Builder, x: str) -> str:
    """与 `log.default` 同口径：定义域先钳到 f16 最小正规数。"""
    cl = b._tmp("pos")
    b.op("Clip", [x], cl, attrs={"min": 6.103515625e-05, "max": 3.3895313892515355e38})
    lg = b._tmp("log")
    b.op("Log", [cl], lg)
    return lg


@register("log2.default", "log2")
def _lower_log2(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    lg = _emit_log_domain(b, x)
    ln2 = b.const(float(np.log(2.0)), "ln2")
    b.op("Div", [lg, ln2], output=node.name)
    return b.finish()


@register("log10.default", "log10")
def _lower_log10(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    lg = _emit_log_domain(b, x)
    ln10 = b.const(float(np.log(10.0)), "ln10")
    b.op("Div", [lg, ln10], output=node.name)
    return b.finish()


def _emit_trunc(b: _Builder, x: str) -> str:
    """向零取整：正半轴 Floor、负半轴 Ceil（relu 拆符号，避免 sign 边界误差）。"""
    pos = b._tmp("tr_pos")
    b.op("Relu", [x], pos)
    neg = b._tmp("tr_neg")
    b.op("Sub", [x, pos], neg)
    fl = b._tmp("tr_fl")
    b.op("Floor", [pos], fl)
    ce = b._tmp("tr_ce")
    b.op("Ceil", [neg], ce)
    out = b._tmp("trunc")
    b.op("Add", [fl, ce], out)
    return out


@register("trunc.default", "trunc")
def _lower_trunc(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    tr = _emit_trunc(b, x)
    b.op("Identity", [tr], output=node.name)
    return b.finish()


@register("frac.default", "frac")
def _lower_frac(node, weights):
    """frac(x) = x − trunc(x)（保留 torch 的负数带符号小数语义）。"""
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    tr = _emit_trunc(b, x)
    b.op("Sub", [x, tr], output=node.name)
    return b.finish()


def _emit_sat01(b: _Builder, v: str, big: float = 5e4) -> str:
    """饱和 0/1 掩码：clip(clip(v, 0, 1) · BIG, 0, 1)。

    先夹到 [0,1] 再做乘法，保证乘积 ≤ big 不会在 f16 上溢出成 inf
    （vpux 的 Clip(inf) 给的不是 1，历史上会把象限/符号修正算飞）。
    """
    vc = b._tmp("sat_c")
    b.op("Clip", [v], vc, attrs={"min": 0.0, "max": 1.0})
    bi = b.const(big, "sat_big")
    sc = b._tmp("sat_sc")
    b.op("Mul", [vc, bi], sc)
    m = b._tmp("sat_m")
    b.op("Clip", [sc], m, attrs={"min": 0.0, "max": 1.0})
    return m


def _emit_sign_clip(b: _Builder, x: str, big: float = 5e4) -> str:
    """快速 sign：clip(clip(x, -1, 1)·BIG, -1, 1)，|x|≥2e-5 时精确 ±1。"""
    xc = b._tmp("sign_xc")
    b.op("Clip", [x], xc, attrs={"min": -1.0, "max": 1.0})
    bi = b.const(big, "sign_big")
    sc = b._tmp("sign_sc")
    b.op("Mul", [xc, bi], sc)
    sg = b._tmp("sign")
    b.op("Clip", [sc], sg, attrs={"min": -1.0, "max": 1.0})
    return sg


@register("sinh.default", "sinh")
def _lower_sinh(node, weights):
    """sinh(x) = sign(x)·(e^|x| − e^−|x|)/2（对称化，避免正负指数抵消）。"""
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    ax = b._tmp("ax")
    b.op("Abs", [x], ax)
    ep = b._tmp("ep")
    b.op("Exp", [ax], ep)
    ng = b._tmp("ng")
    b.op("Neg", [ax], ng)
    en = b._tmp("en")
    b.op("Exp", [ng], en)
    d = b._tmp("d")
    b.op("Sub", [ep, en], d)
    half = b.const(0.5, "half")
    h = b._tmp("h")
    b.op("Mul", [d, half], h)
    s = _emit_sign_clip(b, x)
    b.op("Mul", [s, h], output=node.name)
    return b.finish()


@register("cosh.default", "cosh")
def _lower_cosh(node, weights):
    """cosh(x) = (e^|x| + e^−|x|)/2。"""
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    ax = b._tmp("ax")
    b.op("Abs", [x], ax)
    ep = b._tmp("ep")
    b.op("Exp", [ax], ep)
    ng = b._tmp("ng")
    b.op("Neg", [ax], ng)
    en = b._tmp("en")
    b.op("Exp", [ng], en)
    s = b._tmp("s")
    b.op("Add", [ep, en], s)
    half = b.const(0.5, "half")
    b.op("Mul", [s, half], output=node.name)
    return b.finish()


@register("asinh.default", "asinh")
def _lower_asinh(node, weights):
    """asinh(x) = sign(x)·log(|x| + sqrt(x² + 1))。"""
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    ax = b._tmp("ax")
    b.op("Abs", [x], ax)
    sq = b._tmp("sq")
    b.op("Mul", [ax, ax], sq)
    one = b.const(1.0, "one")
    ad = b._tmp("ad")
    b.op("Add", [sq, one], ad)
    rt = b._tmp("rt")
    b.op("Sqrt", [ad], rt)
    sm = b._tmp("sm")
    b.op("Add", [ax, rt], sm)
    lg = b._tmp("lg")
    b.op("Log", [sm], lg)
    s = _emit_sign_clip(b, x)
    b.op("Mul", [s, lg], output=node.name)
    return b.finish()


@register("atanh.default", "atanh")
def _lower_atanh(node, weights):
    """atanh(x) = 0.5·(log(1+x) − log(1−x))，定义域 |x|<1。"""
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    one = b.const(1.0, "one")
    num = b._tmp("num")
    b.op("Add", [one, x], num)
    den = b._tmp("den")
    b.op("Sub", [one, x], den)
    ln = b._tmp("ln")
    b.op("Log", [num], ln)
    ld = b._tmp("ld")
    b.op("Log", [den], ld)
    df = b._tmp("df")
    b.op("Sub", [ln, ld], df)
    half = b.const(0.5, "half")
    b.op("Mul", [df, half], output=node.name)
    return b.finish()


def _emit_atan(b: _Builder, x: str) -> str:
    """atan(x)：|x|>1 折到 1/|x|，再用两次半角把自变量压进 |u|≤tan(π/16)。

    atan(u) = 2·atan(u / (1 + sqrt(1+u²)))，两次后 |u₂|≤0.199；
    Taylor 到 u¹¹ 的截断误差 < 1e-11，后续每步只用 Sqrt/Mul/Add/Sub/Div。
    """
    ax = b._tmp("atan_ax")
    b.op("Abs", [x], ax)
    one = b.const(1.0, "one")
    mx = b._tmp("atan_mx")
    b.op("Max", [ax, one], mx)
    inv = b._tmp("atan_inv")
    b.op("Reciprocal", [mx], inv)
    u = b._tmp("atan_u")
    b.op("Min", [ax, inv], u)
    for tag in ("1", "2"):
        uu = b._tmp(f"atan_sq{tag}")
        b.op("Mul", [u, u], uu)
        ad = b._tmp(f"atan_ad{tag}")
        b.op("Add", [uu, one], ad)
        rt = b._tmp(f"atan_rt{tag}")
        b.op("Sqrt", [ad], rt)
        dn = b._tmp(f"atan_dn{tag}")
        b.op("Add", [rt, one], dn)
        un = b._tmp(f"atan_h{tag}")
        b.op("Div", [u, dn], un)
        u = un
    z2 = b._tmp("atan_z2")
    b.op("Mul", [u, u], z2)
    coefs = (-1.0 / 11.0, 1.0 / 9.0, -1.0 / 7.0, 1.0 / 5.0, -1.0 / 3.0, 1.0)
    cur = b.const(coefs[0], "atan_c5")
    for i, c in enumerate(coefs[1:]):
        pr = b._tmp(f"atan_p{i}")
        b.op("Mul", [cur, z2], pr)
        add = b._tmp(f"atan_a{i}")
        b.op("Add", [pr, b.const(c, f"atan_c{i}")], add)
        cur = add
    uq = b._tmp("atan_uq")
    b.op("Mul", [u, cur], uq)
    four = b.const(4.0, "four")
    au = b._tmp("atan_au")
    b.op("Mul", [uq, four], au)
    # |x|>1 时 atan(|x|) = π/2 − atan(1/|x|)
    dm = b._tmp("atan_dm")
    b.op("Sub", [ax, one], dm)
    m = _emit_sat01(b, dm)
    two = b.const(2.0, "two")
    tm = b._tmp("atan_2m")
    b.op("Mul", [m, two], tm)
    o2m = b._tmp("atan_o2m")
    b.op("Sub", [one, tm], o2m)
    p1 = b._tmp("atan_p1")
    b.op("Mul", [au, o2m], p1)
    s = _emit_sign_clip(b, x)
    # 直接对带符号输入求：先用 |x| 求角度，再乘 sign(x)
    pi2 = b.const(float(np.pi / 2.0), "pi2")
    pm = b._tmp("atan_pm")
    b.op("Mul", [m, pi2], pm)
    ang = b._tmp("atan_ang")
    b.op("Add", [p1, pm], ang)
    out = b._tmp("atan_out")
    b.op("Mul", [s, ang], out)
    return out


@register("atan.default", "atan")
def _lower_atan(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    out = _emit_atan(b, x)
    b.op("Identity", [out], output=node.name)
    return b.finish()


def _emit_asin(b: _Builder, x: str) -> str:
    """asin(x) = sign(x)·(π/2 − 2·asin(u))，u = sqrt((1−|x|)/2) ≤ 0.707。

    用半角公式避开 x→±1 时 sqrt(1−x²) 的微小下限：u²≤0.5，
    1−u²∈[0.5,1] 永远不会触发 f16 Clip 下限，端点 ±1 给精确 ±π/2。
    """
    one = b.const(1.0, "one")
    absx = b._tmp("as_abs")
    b.op("Abs", [x], absx)
    ax = b._tmp("as_ax")
    b.op("Clip", [absx], ax, attrs={"min": 0.0, "max": 1.0})
    dm = b._tmp("as_dm")
    b.op("Sub", [one, ax], dm)
    hd = b._tmp("as_hd")
    b.op("Mul", [dm, b.const(0.5, "half")], hd)
    u = b._tmp("as_u")
    b.op("Sqrt", [hd], u)
    u2 = b._tmp("as_u2")
    b.op("Mul", [u, u], u2)
    den0 = b._tmp("as_den0")
    b.op("Sub", [one, u2], den0)
    den = b._tmp("as_den")
    b.op("Clip", [den0], den, attrs={"min": 0.25, "max": 1.0})
    sq = b._tmp("as_sq")
    b.op("Sqrt", [den], sq)
    ratio = b._tmp("as_ratio")
    b.op("Div", [u, sq], ratio)
    au = _emit_atan(b, ratio)
    ac = b._tmp("as_ac")
    b.op("Mul", [au, b.const(2.0, "two")], ac)
    pi2 = b.const(float(np.pi / 2.0), "pi2")
    aa = b._tmp("as_ax_ang")
    b.op("Sub", [pi2, ac], aa)
    s = _emit_sign_clip(b, x)
    out = b._tmp("as_out")
    b.op("Mul", [s, aa], out)
    return out


@register("asin.default", "asin")
def _lower_asin(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    out = _emit_asin(b, x)
    b.op("Identity", [out], output=node.name)
    return b.finish()


@register("acos.default", "acos")
def _lower_acos(node, weights):
    """acos(x) = π/2 − asin(x)。"""
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    asn = _emit_asin(b, x)
    pi2 = b.const(float(np.pi / 2.0), "pi2")
    b.op("Sub", [pi2, asn], output=node.name)
    return b.finish()


@register("erfinv.default", "erfinv")
def _lower_erfinv(node, weights):
    """erfinv：Winitzki 初值 + 2 步 erf 牛顿迭代。

    定义域 (-1,1)；f16 下 1 附近离散粒度是 0.0005，先把输入夹到 ±0.999，
    避免 log(0) / 指数溢出。典型区间 |x|≤0.99 精度远高于 f16 分辨率。
    """
    b = _Builder(node, weights)
    x_raw = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    x = b._tmp("xc")
    b.op("Clip", [x_raw], x, attrs={"min": -0.999, "max": 0.999})
    one = b.const(1.0, "one")
    x2 = b._tmp("x2")
    b.op("Mul", [x, x], x2)
    om = b._tmp("om")
    b.op("Sub", [one, x2], om)
    ln = b._tmp("ln")
    b.op("Log", [om], ln)
    a = 0.147
    pi = float(np.pi)
    c0 = float(2.0 / (pi * a))
    # t1 = c0 + ln/2
    half_ln = b._tmp("hln")
    b.op("Mul", [ln, b.const(0.5, "half")], half_ln)
    t1 = b._tmp("t1")
    b.op("Add", [b.const(c0, "c0"), half_ln], t1)
    t2 = b._tmp("t2")
    b.op("Div", [ln, b.const(a, "a")], t2)
    t1s = b._tmp("t1s")
    b.op("Mul", [t1, t1], t1s)
    rad = b._tmp("rad")
    b.op("Sub", [t1s, t2], rad)
    radc = b._tmp("radc")
    b.op("Clip", [rad], radc, attrs={"min": 0.0, "max": 1e6})
    rt = b._tmp("rt")
    b.op("Sqrt", [radc], rt)
    u = b._tmp("u")
    b.op("Sub", [rt, t1], u)
    uc = b._tmp("uc")
    b.op("Clip", [u], uc, attrs={"min": 0.0, "max": 1e6})
    um = b._tmp("um")
    b.op("Sqrt", [uc], um)
    s = _emit_sign_clip(b, x)
    x0 = b._tmp("x0")
    b.op("Mul", [s, um], x0)
    k = float(np.sqrt(pi) / 2.0)
    for it in range(2):
        er = b._tmp(f"er{it}")
        b.op("Erf", [x0], er)
        df = b._tmp(f"df{it}")
        b.op("Sub", [er, x], df)
        sq = b._tmp(f"sq{it}")
        b.op("Mul", [x0, x0], sq)
        ex = b._tmp(f"ex{it}")
        b.op("Exp", [sq], ex)
        fac = b._tmp(f"fac{it}")
        b.op("Mul", [df, b.const(k, "sqpi2")], fac)
        st = b._tmp(f"st{it}")
        b.op("Mul", [fac, ex], st)
        nx = b._tmp(f"nx{it}")
        b.op("Sub", [x0, st], nx)
        x0 = nx
    b.op("Identity", [x0], output=node.name)
    return b.finish()


@register("pow.Tensor_Scalar", "pow.Tensor_Tensor", "pow.Scalar", "pow.default")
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


@register("softshrink.default", "softshrink")
def _lower_softshrink(node, weights):
    """softshrink(x) = relu(x - λ) - relu(-x - λ)，纯 Relu/Sub/Add，无掩码近似。"""
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    lambd = float(_arg(args, node.kwargs, 1, "lambd", 0.5))
    if lambd < 0.0:
        raise LoweringUnsupported(f"softshrink lambd={lambd} < 0")
    lc = b.const(lambd, "lambd")
    xp = b._tmp("xp")
    b.op("Sub", [x, lc], xp)
    rp = b._tmp("rp")
    b.op("Relu", [xp], rp)
    nx = b._tmp("nx")
    b.op("Neg", [x], nx)
    xn = b._tmp("xn")
    b.op("Sub", [nx, lc], xn)
    rn = b._tmp("rn")
    b.op("Relu", [xn], rn)
    b.op("Sub", [rp, rn], output=node.name)
    return b.finish()


@register("hardshrink.default", "hardshrink")
def _lower_hardshrink(node, weights):
    """hardshrink(x) = x·[|x| > λ]：算术门控，不在区间内恒 0。"""
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    lambd = float(_arg(args, node.kwargs, 1, "lambd", 0.5))
    if lambd < 0.0:
        raise LoweringUnsupported(f"hardshrink lambd={lambd} < 0")
    ax = b._tmp("ax")
    b.op("Abs", [x], ax)
    lc = b.const(lambd, "lambd")
    d = b._tmp("d")
    b.op("Sub", [ax, lc], d)
    m = _emit_sat01(b, d)
    b.op("Mul", [x, m], output=node.name)
    return b.finish()


@register("celu.default", "celu")
def _lower_celu(node, weights):
    """celu(x) = relu(x) + α·(exp(min(x,0)/α) − 1)。

    只对负半轴做 exp，指数自变量恒 ≤0，f16 下不会溢出（x>0 时 relu 直接
    给 x，负半轴修正项恰好为 0）。
    """
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    alpha = float(_arg(args, node.kwargs, 1, "alpha", 1.0))
    if alpha == 0.0:
        raise LoweringUnsupported("celu alpha=0 无定义")
    pos = b._tmp("pos")
    b.op("Relu", [x], pos)
    neg = b._tmp("neg")
    b.op("Sub", [x, pos], neg)
    ac = b.const(alpha, "alpha")
    q = b._tmp("q")
    b.op("Div", [neg, ac], q)
    e = b._tmp("exp")
    b.op("Exp", [q], e)
    one = b.const(1.0, "one")
    em1 = b._tmp("em1")
    b.op("Sub", [e, one], em1)
    corr = b._tmp("corr")
    b.op("Mul", [em1, ac], corr)
    b.op("Add", [pos, corr], output=node.name)
    return b.finish()


@register("relu6.default", "relu6")
def _lower_relu6(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("Clip", [x], attrs={"min": 0.0, "max": 6.0})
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


@register("logaddexp.default", "logaddexp")
def _lower_logaddexp(node, weights):
    """logaddexp(a,b) = max(a,b) + log1p(exp(−|a−b|))（稳定形式）。"""
    b = _Builder(node, weights)
    args = node.args
    a_val = _arg(args, node.kwargs, 0, "self")
    c_val = _arg(args, node.kwargs, 1, "other")
    a = _operand(b, a_val, "a")
    c = _operand(b, c_val, "b")
    try:
        a, c = _broadcast_pair(b, a, _arg_shape(a_val, "logaddexp a"), c,
                               _arg_shape(c_val, "logaddexp b"))
    except LoweringUnsupported:
        pass
    mx = b._tmp("mx")
    b.op("Max", [a, c], mx)
    d = b._tmp("d")
    b.op("Sub", [a, c], d)
    ad = b._tmp("ad")
    b.op("Abs", [d], ad)
    ng = b._tmp("ng")
    b.op("Neg", [ad], ng)
    ex = b._tmp("ex")
    b.op("Exp", [ng], ex)
    one = b.const(1.0, "one")
    add1 = b._tmp("add1")
    b.op("Add", [ex, one], add1)
    lg = b._tmp("lg")
    b.op("Log", [add1], lg)
    b.op("Add", [mx, lg], output=node.name)
    return b.finish()


@register("hypot.default", "hypot")
def _lower_hypot(node, weights):
    """hypot(a,b) = m·sqrt(1+(n/m)²)，m=max(|a|,|b|)、n=min，避免平方溢出。"""
    b = _Builder(node, weights)
    args = node.args
    a_val = _arg(args, node.kwargs, 0, "self")
    c_val = _arg(args, node.kwargs, 1, "other")
    a = _operand(b, a_val, "a")
    c = _operand(b, c_val, "b")
    try:
        a, c = _broadcast_pair(b, a, _arg_shape(a_val, "hypot a"), c,
                               _arg_shape(c_val, "hypot b"))
    except LoweringUnsupported:
        pass
    aa = b._tmp("aa")
    b.op("Abs", [a], aa)
    bb = b._tmp("bb")
    b.op("Abs", [c], bb)
    m = b._tmp("m")
    b.op("Max", [aa, bb], m)
    n = b._tmp("n")
    b.op("Min", [aa, bb], n)
    eps = b.const(1e-4, "eps")
    den = b._tmp("den")
    b.op("Max", [m, eps], den)
    r = b._tmp("r")
    b.op("Div", [n, den], r)
    r2 = b._tmp("r2")
    b.op("Mul", [r, r], r2)
    one = b.const(1.0, "one")
    ad = b._tmp("ad")
    b.op("Add", [r2, one], ad)
    sq = b._tmp("sq")
    b.op("Sqrt", [ad], sq)
    b.op("Mul", [m, sq], output=node.name)
    return b.finish()


@register("atan2.default", "atan2")
def _lower_atan2(node, weights):
    """atan2(y,x)：atan(y/x) + π·[x<0]·sign(y) + π·[x<0]·[y=0]。

    x=0 时把分母替换成小正数 1e-3，让 atan(y/1e-3) 给 ±π/2（误差 <1e-3 rad）；
    其余象限用饱和掩码修正。阈值外的极小值按掩码平滑过渡，绝对误差有限。
    """
    b = _Builder(node, weights)
    args = node.args
    y_val = _arg(args, node.kwargs, 0, "self")
    x_val = _arg(args, node.kwargs, 1, "other")
    y = _operand(b, y_val, "y")
    x = _operand(b, x_val, "x")
    try:
        y, x = _broadcast_pair(b, y, _arg_shape(y_val, "atan2 y"), x,
                               _arg_shape(x_val, "atan2 x"))
    except LoweringUnsupported:
        pass
    ax = b._tmp("ax")
    b.op("Abs", [x], ax)
    ay = b._tmp("ay")
    b.op("Abs", [y], ay)
    caz = _emit_sat01(b, ax)
    one = b.const(1.0, "one")
    m_zero = b._tmp("m_zero")
    b.op("Sub", [one, caz], m_zero)
    tiny = b.const(1e-3, "tiny")
    mz = b._tmp("mz")
    b.op("Mul", [m_zero, tiny], mz)
    xs = b._tmp("xs")
    b.op("Add", [ax, mz], xs)
    # 分母恒为正（|x| + [x==0]·1e-3）；实测 vpux 对「负分母」的 Divide 结果会飞
    # （-3 / -4 被算成 -30000），改成 y/|x| 再乘 sign(x)，并把 x=0 单独补 ±π/2。
    sx = _emit_sign_clip(b, x)
    rpos = b._tmp("rpos")
    b.op("Div", [y, xs], rpos)
    ratio = b._tmp("ratio")
    b.op("Mul", [rpos, sx], ratio)
    at = _emit_atan(b, ratio)
    sy = _emit_sign_clip(b, y)
    pi_c = b.const(float(np.pi), "pi")
    pi2_c = b.const(float(np.pi / 2.0), "pi2")
    # x < 0 象限修正
    nx = b._tmp("nx")
    b.op("Neg", [x], nx)
    m_negx = _emit_sat01(b, nx)
    c1 = b._tmp("c1")
    b.op("Mul", [m_negx, sy], c1)
    c2 = b._tmp("c2")
    b.op("Mul", [c1, pi_c], c2)
    # x==0 → sign(y)·π/2
    z1 = b._tmp("z1")
    b.op("Mul", [m_zero, sy], z1)
    z2 = b._tmp("z2")
    b.op("Mul", [z1, pi2_c], z2)
    # y == 0 且 x < 0 → +π
    cay = _emit_sat01(b, ay)
    m_yz = b._tmp("m_yz")
    b.op("Sub", [one, cay], m_yz)
    c3 = b._tmp("c3")
    b.op("Mul", [m_negx, m_yz], c3)
    c4 = b._tmp("c4")
    b.op("Mul", [c3, pi_c], c4)
    s0 = b._tmp("s0")
    b.op("Add", [at, c2], s0)
    s1 = b._tmp("s1")
    b.op("Add", [s0, z2], s1)
    b.op("Add", [s1, c4], output=node.name)
    return b.finish()


# ---- 归约 ----

def _adopt_masked_sum(b: _Builder, node, x_val) -> None:
    """bool 掩码求和（如 XLM 的 `ne(pad).sum()` 位置计数）：输入 IR 是 0/1 浮点，
    ReduceSum 输出也必须声明成同一浮点精度，否则下游 Unsqueeze/Sub 撞型。"""
    meta = getattr(x_val, "meta", {}) or {}
    if meta.get("npux_mask_node"):
        md = meta.get("npux_mask_dtype") or b.mask_dtype or "float16"
        if md in ("float16", "float32"):
            b.out_dtype = md
            b.int_mode = False
            node.meta["npux_float_dtype"] = md


@register("sum.dim_IntList", "sum.dim_DimnameList")
def _lower_sum_dim(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    _adopt_masked_sum(b, node, x_val)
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
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    _adopt_masked_sum(b, node, x_val)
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
    # X59：ord=±inf → 绝对值 ReduceMax/ReduceMin（F.normalize p=inf 依赖）
    if np.isinf(float(ordv)):
        dims_i = _arg(args, node.kwargs, 2, "dim")
        keep_i = bool(_arg(args, node.kwargs, 3, "keepdim", False))
        attrs_i: dict = {"keepdims": int(keep_i)}
        if dims_i is not None:
            dli = _dims(dims_i, "norm dim")
            if dli:
                attrs_i["axes"] = dli
        abi = b._tmp("abs")
        b.op("Abs", [x], output=abi, shape=_arg_shape(_arg(args, node.kwargs, 0, "self"), "norm x"))
        red = "ReduceMax" if float(ordv) > 0 else "ReduceMin"
        b.op(red, [abi], attrs=attrs_i)
        return b.finish()
    if float(ordv) == 1.0:
        # X13：ord=1 走 |x| 的 ReduceSum（Abs/ReduceSum 都已标定）
        dims1 = _arg(args, node.kwargs, 2, "dim")
        keep1 = bool(_arg(args, node.kwargs, 3, "keepdim", False))
        attrs1: dict = {"keepdims": int(keep1)}
        if dims1 is not None:
            dl1 = _dims(dims1, "norm dim")
            if dl1:
                attrs1["axes"] = dl1
        ab = b._tmp("abs")
        b.op("Abs", [x], output=ab, shape=_arg_shape(_arg(args, node.kwargs, 0, "self"), "norm x"))
        b.op("ReduceSum", [ab], attrs=attrs1)
        return b.finish()
    if float(ordv) != 2.0:
        raise LoweringUnsupported(f"linalg_vector_norm ord={ordv} 仅支持 1/2")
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

    覆盖 attention/低秩分解的常见形式（bnd,bmd->bnm、ij,jk->ik、bhqd,bhkd->bhqk …），
    以及 ``...`` 省略号形式（``...qc,...kc->...qk``、``...hqk,...hkc->...qhc`` 等
    attention/RoPE/感知机里的常见写法）。省略号维按右对齐展开成显式下标，单边
    省略号与 1 维广播显式 Expand 对齐。
    单输入重复下标（对角）、三操作数一律回退，不猜语义。
    """
    b = _Builder(node, weights)
    args = node.args
    eq = _arg(args, node.kwargs, 0, "equation")
    if not isinstance(eq, str):
        raise LoweringUnsupported("einsum 方程不是字符串")
    ops = _arg(args, node.kwargs, 1, "operands")
    if not isinstance(ops, (list, tuple)) or len(ops) != 2:
        raise LoweringUnsupported("einsum 仅支持双操作数")
    a_val, b_val = ops[0], ops[1]
    sa_shape = _arg_shape(a_val, "einsum A")
    sb_shape = _arg_shape(b_val, "einsum B")
    sa, sb, so = _parse_einsum(eq, (sa_shape, sb_shape))
    if len(sa) != len(sa_shape) or len(sb) != len(sb_shape):
        raise LoweringUnsupported(f"einsum 下标数与维度不符: {eq}")

    dims: dict[str, int] = {}
    for ch, d in zip(sa, sa_shape):
        d = int(d)
        if ch in dims and dims[ch] != d:
            if dims[ch] == 1:
                dims[ch] = d
            elif d != 1:
                raise LoweringUnsupported(f"einsum 下标 {ch} 两输入维度不一致")
        else:
            dims[ch] = d
    for ch, d in zip(sb, sb_shape):
        d = int(d)
        if ch in dims and dims[ch] != d:
            if dims[ch] == 1:
                dims[ch] = d
            elif d != 1:
                raise LoweringUnsupported(f"einsum 下标 {ch} 两输入维度不一致")
        else:
            dims[ch] = d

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

    def _prep(val, actual_shape, orig_names, perm, src_names, tag):
        cur = _operand(b, val, tag)
        # X58：省略号 / 1 维广播：先把操作数显式 Expand 到统一 dims，再做 Transpose。
        full = tuple(dims[c] for c in orig_names)
        actual = tuple(int(d) for d in actual_shape)
        if actual != full:
            if len(actual) != len(full) or any(a != t and a != 1 for a, t in zip(actual, full)):
                raise LoweringUnsupported(f"einsum 省略号广播形状不兼容: {actual} vs {full}")
            cur = _expand_to(b, cur, actual, full, tag=f"{tag}_bc")
        shape = [dims[c] for c in src_names]
        if perm != list(range(len(perm))):
            tp = b._tmp(f"{tag}_perm")
            b.op("Transpose", [cur], tp, attrs={"perm": perm}, shape=shape)
            cur = tp
        rs = b._tmp(f"{tag}_3d")
        target = [bt, m, k] if tag == "A" else [bt, k, n]
        b.op("Reshape", [cur], rs, attrs={"shape": target}, shape=tuple(target))
        return rs

    a3 = _prep(a_val, sa_shape, sa, perm_a, names_a, "A")
    b3 = _prep(b_val, sb_shape, sb, perm_b, names_b, "B")
    c3 = b._tmp("mm")
    b.op("MatMul", [a3, b3], c3, attrs={"transpose_a": False, "transpose_b": False},
         shape=(bt, m, n))

    cur = c3
    cur_shape = (bt, m, n)
    # names_c 的轴序是 batch + free_a + free_b；MatMul 输出已经被压成 3D
    # (bt, m, n)。若输出要求别的下标顺序，必须先把 3D 还原成 names_c 的完整
    # 形状再做 Transpose（否则会生成 perm 长度 > 3 的非法 3D Transpose，
    # 例如 XLNet 的 4 维 einsum 输出重排会被 vpux 编译器拒绝）。
    names_c = batch + free_a + free_b
    order = [names_c.index(c) for c in so]
    if order != list(range(len(names_c))):
        full_shape = tuple(dims[c] for c in names_c)
        src = cur
        if full_shape != cur_shape:
            rs = b._tmp("out_pre")
            b.op("Reshape", [cur], rs, attrs={"shape": list(full_shape)}, shape=full_shape)
            src = rs
        tp = b._tmp("out_perm")
        out_shape = tuple(dims[c] for c in so)
        b.op("Transpose", [src], tp, attrs={"perm": order}, shape=out_shape)
        cur = tp
        cur_shape = out_shape
    if tuple(cur_shape) != tuple(b.out_shape):
        b.op("Reshape", [cur], node.name, attrs={"shape": list(b.out_shape)})
    else:
        b.op("Reshape", [cur], node.name, attrs={"shape": [int(d) for d in b.out_shape]})
    return b.finish()


_EINSUM_LABELS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _parse_einsum(eq: str, shapes=None):
    """解析双操作数 einsum，展开 ``...`` 为显式唯一字母。"""
    eq = eq.replace(" ", "")
    if "->" in eq:
        lhs, rhs = eq.split("->", 1)
    else:
        lhs, rhs = eq, None
    subs = lhs.split(",")
    if len(subs) != 2:
        raise LoweringUnsupported(f"einsum 仅支持双输入，收到 {len(subs)} 个")

    used: set[str] = set()
    parsed: list[tuple[bool, str]] = []
    ell_ranks: list[int] = []
    for i, sub in enumerate(subs):
        if sub.count("...") > 1:
            raise LoweringUnsupported(f"einsum 省略号在单个输入内重复: {eq}")
        has_ell = "..." in sub
        ex = sub.replace("...", "")
        if any(ch in ".->," for ch in ex):
            raise LoweringUnsupported(f"einsum 方程字符非法: {eq}")
        if len(set(ex)) != len(ex):
            raise LoweringUnsupported(f"einsum 单输入内重复下标暂不展开: {eq}")
        used.update(ex)
        parsed.append((has_ell, ex))
        if shapes is not None:
            shape_i = shapes[i]
            if has_ell:
                r = len(shape_i) - len(ex)
                if r < 0:
                    raise LoweringUnsupported(f"einsum 省略号与输入维度不符: {eq}")
            else:
                if len(shape_i) != len(ex):
                    raise LoweringUnsupported(f"einsum 下标数与维度不符: {eq}")
                r = 0
            ell_ranks.append(r)
        else:
            # 兼容直接调用（无 shape）：没有省略号时照旧；省略号无法展开
            if has_ell:
                raise LoweringUnsupported("einsum 省略号需要输入 shape 才能展开")
            ell_ranks.append(0)

    n_ell = max(ell_ranks) if any(h for h, _ in parsed) else 0
    ell_labels = ""
    if n_ell:
        pool = [c for c in _EINSUM_LABELS if c not in used]
        if len(pool) < n_ell:
            raise LoweringUnsupported(f"einsum 省略号维数过多: {n_ell}")
        ell_labels = "".join(pool[:n_ell])

    expanded: list[str] = []
    for (has_ell, ex), r in zip(parsed, ell_ranks):
        if has_ell:
            expanded.append((ell_labels[n_ell - r:] if r else "") + ex)
        else:
            expanded.append(ex)
    a, b = expanded

    if rhs is None:
        seen: dict[str, int] = {}
        for ch in a + b:
            seen[ch] = seen.get(ch, 0) + 1
        if n_ell:
            # PyTorch 隐式输出：省略号维永远排最前，其余只出现一次的显式下标排序
            singles = sorted(
                ch for ch, cnt in seen.items() if cnt == 1 and ch not in ell_labels
            )
            rhs = ell_labels + "".join(singles)
        else:
            rhs = "".join(sorted(ch for ch, cnt in seen.items() if cnt == 1))
    else:
        if rhs.count("...") > 1:
            raise LoweringUnsupported(f"einsum 输出省略号重复: {eq}")
        if "..." in rhs:
            rhs = rhs.replace("...", ell_labels)
        elif n_ell:
            raise LoweringUnsupported(f"einsum 显式输出缺少省略号: {eq}")
        if any(ch in ".->," for ch in rhs):
            raise LoweringUnsupported(f"einsum 输出字符非法: {eq}")
    for s in (a, b, rhs):
        if len(set(s)) != len(s):
            raise LoweringUnsupported(f"einsum 下标重复暂不展开: {eq}")
    return a, b, rhs


_SDPA_MASK_FLOOR = -1.0e4
_SDPA_CASUAL_MAX = 4_000_000  # causal 常量掩码元素上限（f32 约 16MB）


def _sdpa_align_mask(b: _Builder, name: str, mshape: tuple, rank: int = 4,
                     scores_shape: tuple | None = None):
    """把掩码显式 Unsqueeze 到和 scores 同秩，避免 (L,S) 对 4D 的隐式广播出错。

    X58：3D query 的 (B,L,S) 掩码需要插在 head 维（轴 1）而不是前面补 1，
    否则 (1,B,L,S) 对 (B,1,L,S) 无法广播。
    """
    cur, cur_shape = name, tuple(int(d) for d in mshape)
    if scores_shape is not None and len(cur_shape) == 3 and len(scores_shape) == 4:
        target = tuple(int(d) for d in scores_shape)
        if (cur_shape[0] == target[0] and target[1] == 1
                and cur_shape[1:] == target[2:]):
            out = b._tmp("mup")
            b.op("Unsqueeze", [cur], out, attrs={"axes": [1]},
                 shape=(cur_shape[0], 1, cur_shape[1], cur_shape[2]))
            return out, (cur_shape[0], 1, cur_shape[1], cur_shape[2])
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
        # X58：PyTorch 允许 L != S 的矩形 causal（左上对齐：row i 只可见 j<=i）。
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
            m, mshape = _sdpa_align_mask(b, m, _arg_shape(mask, "sdpa attn_mask"),
                                         scores_shape=shape)
            inv = b._tmp("minv")
            b.op("Mul", [m, b.const(-1.0, "neg_one")], inv, shape=mshape)
            keep = b._tmp("mkeep")
            b.op("Add", [inv, b.const(1.0, "one")], keep, shape=mshape)
            bias = b._tmp("mbias")
            b.op("Mul", [keep, b.const(_SDPA_MASK_FLOOR, "floor")], bias, shape=mshape)
            return _sdpa_add_bias(b, scaled, bias, mshape, shape)
        if dt not in ("float16", "float32"):
            raise LoweringUnsupported(f"sdpa attn_mask dtype 不支持: {dt}")
        m, mshape = _sdpa_align_mask(b, mask.name, _arg_shape(mask, "sdpa attn_mask"),
                                     scores_shape=shape)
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


def _build_sdpa(b: _Builder, node, q_val, k_val, v_val, mask, dropout,
                causal, scale, gqa):
    """SDPA 公共下沉：MatMul/Softmax/MatMul，支持 GQA、causal、bool/float mask。

    X58 扩展：
    - 真 GQA：``enable_gqa=True`` 且 kv head 数整除 q head 数时，把 k/v 沿 head 轴
      按 ``repeat_interleave`` 语义 Gather 重复，再走普通 4D SDPA；
    - 3D 输入 (B,L,E) 允许携带 (L,S)/(B,L,S) mask；
    - 矩形 causal（L!=S，左上对齐）与 PyTorch 一致。
    """
    if float(dropout or 0.0) != 0.0:
        raise LoweringUnsupported("sdpa dropout_p != 0（训练态）")
    if causal and mask is not None:
        raise LoweringUnsupported("sdpa causal 与 attn_mask 同时给出（PyTorch 语义不允许）")
    qs = _arg_shape(q_val, "sdpa query")
    ks = _arg_shape(k_val, "sdpa key")
    vs = _arg_shape(v_val, "sdpa value")
    # SDXL/DiT 里常见 3D 形式 (B,L,E)：补一个 head 维当 1 头处理，算完再 Squeeze 回去。
    rank3 = len(qs) == 3 and len(ks) == 3 and len(vs) == 3
    if rank3:
        qs = (qs[0], 1, qs[1], qs[2])
        ks = (ks[0], 1, ks[1], ks[2])
        vs = (vs[0], 1, vs[1], vs[2])
    elif len(qs) != 4 or len(ks) != 4 or len(vs) != 4:
        raise LoweringUnsupported(f"sdpa 仅支持 3D/4D，收到 {qs},{ks},{vs}")
    if qs[3] != ks[3] or ks[2] != vs[2]:
        raise LoweringUnsupported(f"sdpa 维度不自洽: q{qs} k{ks} v{vs}")
    if qs[0] != ks[0] or ks[0] != vs[0]:
        raise LoweringUnsupported(f"sdpa batch 维不一致: q{qs} k{ks} v{vs}")
    heads_ok = (ks[1] == qs[1] and vs[1] == qs[1])
    if ks[1] != vs[1]:
        raise LoweringUnsupported(f"sdpa k/v head 数不一致: k{ks} v{vs}")
    # PyTorch SDPA 支持 kv 只有 1 个头时自动广播到 q 的所有头（Falcon MQA 等
    # 不传 enable_gqa）；保留旧 MatMul 的 numpy 广播路径，不走显式 Gather。
    kv_broadcast = (not bool(gqa)) and ks[1] == 1 and vs[1] == 1
    if not heads_ok and not kv_broadcast and not bool(gqa):
        raise LoweringUnsupported(
            f"sdpa k/v head 数与 q 不一致且未开启 enable_gqa: q{qs} k{ks} v{vs}")
    sc = float(scale) if scale is not None else 1.0 / float(qs[3]) ** 0.5

    q = _operand(b, q_val, "q")
    k = _operand(b, k_val, "k")
    v = _operand(b, v_val, "v")
    if rank3:
        def _unsq(x, shape, tag):
            o = b._tmp(tag)
            b.op("Unsqueeze", [x], o, attrs={"axes": [1]}, shape=tuple(shape))
            return o
        q = _unsq(q, qs, "q4")
        k = _unsq(k, ks, "k4")
        v = _unsq(v, vs, "v4")
    if bool(gqa) and ks[1] != qs[1]:
        # transformers 的 sdpa wrapper 即便没有真实 GQA 也会透传 enable_gqa=True；
        # q/k/v head 数一致时是 no-op，只有确实需要重复 kv 头才展开。
        if qs[1] % ks[1] != 0:
            raise LoweringUnsupported(
                f"sdpa enable_gqa=True 要求 q head 数能被 kv head 数整除: q{qs} k{ks}")
        reps = qs[1] // ks[1]
        gidx = np.repeat(np.arange(int(ks[1]), dtype=np.int32), reps)
        k = _gather_index(b, k, 1, gidx, "kgqa",
                          shape=(ks[0], qs[1], ks[2], ks[3]))
        v = _gather_index(b, v, 1, gidx, "vgqa",
                          shape=(vs[0], qs[1], vs[2], vs[3]))
        ks = (ks[0], qs[1], ks[2], ks[3])
        vs = (vs[0], qs[1], vs[2], vs[3])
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
    expect = out_shape if not rank3 else (out_shape[0], out_shape[2], out_shape[3])
    if tuple(expect) != tuple(b.out_shape):
        raise LoweringUnsupported(f"sdpa 输出 shape 不自洽: {expect} vs {b.out_shape}")
    if rank3:
        raw = b._tmp("sdpa4")
        b.op("MatMul", [probs, v], raw, attrs={"transpose_a": False, "transpose_b": False},
             shape=out_shape)
        b.op("Squeeze", [raw], output=node.name, attrs={"axes": [1]}, shape=expect)
    else:
        b.op("MatMul", [probs, v], node.name, attrs={"transpose_a": False, "transpose_b": False},
             shape=out_shape)
    return b.finish()


@register("scaled_dot_product_attention.default")
def _lower_sdpa(node, weights):
    """SDPA → MatMul/Softmax/MatMul；支持 causal、bool/float attn_mask、GQA、3D 输入。"""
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
    return _build_sdpa(b, node, q_val, k_val, v_val, mask, dropout, causal, scale, gqa)


def _parse_flash_attention_cpu_args(producer):
    pa = producer.args
    pk = producer.kwargs or {}
    q_val = _arg(pa, pk, 0, "query")
    k_val = _arg(pa, pk, 1, "key")
    v_val = _arg(pa, pk, 2, "value")
    dropout = _arg(pa, pk, 3, "dropout_p", 0.0)
    causal = _arg(pa, pk, 4, "is_causal", False)
    mask = _arg(pa, pk, 5, "attn_mask", None)
    scale = _arg(pa, pk, 6, "scale", None)
    return q_val, k_val, v_val, mask, dropout, causal, scale


def _lower_sdpa_flash_cpu_impl(out_node, weights, producer):
    b = _Builder(out_node, weights)
    q_val, k_val, v_val, mask, dropout, causal, scale = _parse_flash_attention_cpu_args(producer)
    return _build_sdpa(b, out_node, q_val, k_val, v_val, mask, dropout, causal, scale, False)


@register("_scaled_dot_product_flash_attention_for_cpu.default",
          "_scaled_dot_product_flash_attention_for_cpu")
def _lower_sdpa_flash_cpu(node, weights):
    """CPU flash attention 变体：经 getitem 0 取主输出时与普通 SDPA 等价下沉。

    该 ATen 算子返回 (output, logsumexp)；推理主路径只需要 output。
    logsumexp 由下游 getitem 1 单独取用，目前不做下沉。
    """
    q_val = _arg(node.args, node.kwargs, 0, "query")
    out_shape = _arg_shape(q_val, "flash_attention query")
    b = _Builder(node, weights, out_shape=out_shape)
    qdt = _dtype_name(getattr(q_val, "meta", {}).get("val"))
    b.out_dtype = qdt if qdt in ("float16", "float32") else "float32"
    q_val, k_val, v_val, mask, dropout, causal, scale = _parse_flash_attention_cpu_args(node)
    return _build_sdpa(b, node, q_val, k_val, v_val, mask, dropout, causal, scale, False)


# ---- 卷积 / 池化 ----

@register("conv_transpose2d.input", "conv_transpose2d")
def _lower_conv_transpose2d(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "conv_transpose2d 输入")
    if len(in_shape) != 4:
        raise LoweringUnsupported(f"conv_transpose2d 输入不是 4D: {in_shape}")
    w = _tensor_node(_arg(args, node.kwargs, 1, "weight"), "conv_transpose2d weight")
    w_arr = _lifted_weight_array(w, weights)
    if w_arr is None or w.name not in weights:
        raise LoweringUnsupported("conv_transpose2d 权重不是 lifted parameter/buffer")
    w_shape = _arg_shape(w, "conv_transpose2d weight")
    if w_arr.ndim != 4 or len(w_shape) != 4:
        raise LoweringUnsupported(f"conv_transpose2d 权重不是 4D: {w_shape}")
    stride = _pair(_arg(args, node.kwargs, 3, "stride", 1), "conv_transpose2d stride")
    pad = _pair(_arg(args, node.kwargs, 4, "padding", 0), "conv_transpose2d padding", 0)
    out_pad = _pair(_arg(args, node.kwargs, 5, "output_padding", 0), "output_padding", 0)
    groups = int(_arg(args, node.kwargs, 6, "groups", 1))
    dil = _pair(_arg(args, node.kwargs, 7, "dilation", 1), "conv_transpose2d dilation")
    if groups < 1 or min(stride) <= 0 or min(dil) <= 0 or any(p < 0 for p in pad + out_pad):
        raise LoweringUnsupported(
            f"conv_transpose2d 参数非法: s={stride} p={pad} op={out_pad} dil={dil} g={groups}")
    n, cin, hin, win = (int(v) for v in in_shape)
    cin_w, cout_g, kh, kw = (int(v) for v in w_arr.shape)
    if cin != cin_w:
        raise LoweringUnsupported(
            f"conv_transpose2d 输入通道 {cin} 与权重 {cin_w} 不匹配")
    if cin % groups != 0:
        raise LoweringUnsupported(
            f"conv_transpose2d 输入通道 {cin} 不能被 groups={groups} 整除")
    cin_g = cin // groups
    cout = cout_g * groups
    oh = (hin - 1) * stride[0] - 2 * pad[0] + dil[0] * (kh - 1) + out_pad[0] + 1
    ow = (win - 1) * stride[1] - 2 * pad[1] + dil[1] * (kw - 1) + out_pad[1] + 1
    out_shape = tuple(int(d) for d in b.out_shape)
    if out_shape != (n, cout, oh, ow):
        raise LoweringUnsupported(
            f"conv_transpose2d 导出形状 {out_shape} 与 {(n, cout, oh, ow)} 不一致")
    bias = _arg(args, node.kwargs, 2, "bias")
    if groups == 1 and dil == [1, 1]:
        bias_name = None
        if bias is not None:
            bn = _tensor_node(bias, "conv_transpose2d bias")
            if bn.name not in weights:
                raise LoweringUnsupported("conv_transpose2d bias 不是 lifted parameter/buffer")
            bias_name = bn.name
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
        # X47：VCL 的 ConvolutionBackpropData 第 3 个输入端口是可选 output_shape（整型），
        # 直接塞 f16 bias 会报 `output_shape element type should be integer`。bias 改走
        # ConvTranspose → Reshape[1,C,1,1] → Expand → Add，与 torch ConvTranspose2d 等价。
        if bias_name is None:
            b.op("ConvTranspose", [x, w.name], attrs=attrs)
            return b.finish()
        conv_out = b._tmp("ct")
        b.op("ConvTranspose", [x, w.name], output=conv_out, attrs=attrs, shape=out_shape)
        out_c = int(out_shape[1])
        br = _reshape_to(b, bias_name, (1, out_c, 1, 1), "bias")
        be = _expand_to(b, br, (1, out_c, 1, 1), out_shape)
        b.op("Add", [conv_out, be], output=node.name, shape=out_shape)
        return b.finish()
    # X56：VCL ConvTranspose group>1 会把输出通道压成 Cout/groups，故按组独立计算再
    # Concat；dilation>1 用核零插值展开成有效核（与 X54 ConvTranspose1d 同一策略），
    # 这样分组与膨胀可同时生效，底层始终是 group=1、dilation=1 的原生 ConvTranspose。
    kh_eff = dil[0] * (kh - 1) + 1
    kw_eff = dil[1] * (kw - 1) + 1
    outs = []
    for gi in range(groups):
        if groups == 1:
            xg = x
        else:
            xg = b._tmp("ct2_sl")
            _add_slice_op(b, x, [gi * cin_g], [(gi + 1) * cin_g], [1], [1],
                          output=xg, shape=(n, cin_g, hin, win))
        wg = w_arr[gi * cin_g:(gi + 1) * cin_g] if groups > 1 else w_arr
        if dil != [1, 1]:
            wd = np.zeros((cin_g, cout_g, kh_eff, kw_eff), dtype=np.float32)
            wd[:, :, ::dil[0], ::dil[1]] = wg
            wg = wd
        w2d = np.ascontiguousarray(wg.reshape(cin_g, cout_g, kh_eff, kw_eff), dtype=np.float32)
        wn = b.const(w2d, f"ct2_w{gi}")
        attrs = {
            "strides": stride,
            "pads_begin": pad,
            "pads_end": pad,
            "dilations": [1, 1],
            "group": 1,
            "auto_pad": "explicit",
        }
        if out_pad != [0, 0]:
            attrs["output_padding"] = out_pad
        og = b._tmp("ct2")
        b.op("ConvTranspose", [xg, wn], og, attrs=attrs,
             shape=(n, cout_g, oh, ow))
        outs.append(og)
    if len(outs) == 1:
        cur = outs[0]
    else:
        cur = b._tmp("ct2_cat")
        b.op("Concat", outs, cur, attrs={"axis": 1}, shape=out_shape)
    if bias is not None:
        if _is_node(bias):
            b_arr = _lifted_weight_array(bias, weights)
            if b_arr is None:
                raise LoweringUnsupported("conv_transpose2d bias 不是 lifted parameter/buffer")
        elif hasattr(bias, "detach"):
            b_arr = bias.detach().cpu().numpy()
        else:
            b_arr = np.asarray(bias, dtype=np.float32)
        bn = b.const(np.asarray(b_arr, dtype=np.float32).reshape(1, cout, 1, 1), "bias")
        be = _expand_to(b, bn, (1, cout, 1, 1), out_shape)
        summed = b._tmp("ct2b")
        b.op("Add", [cur, be], summed, shape=out_shape)
        cur = summed
    b.op("Identity", [cur], output=node.name, shape=out_shape)
    return b.finish()


@register("adaptive_avg_pool1d.default")
def _lower_adaptive_avg_pool1d(node, weights):
    """adaptive_avg_pool1d：目前覆盖输出长度 1（= 全局均值）与等长（恒等）。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    size = _arg(args, node.kwargs, 1, "output_size")
    out_len = int(size[0]) if isinstance(size, (list, tuple)) else int(size)
    in_shape = _arg_shape(x_val, "adaptive_avg_pool1d 输入")
    if len(in_shape) != 3:
        raise LoweringUnsupported(f"adaptive_avg_pool1d 输入不是 3D: {in_shape}")
    n, c, length = (int(v) for v in in_shape)
    if out_len == length:
        b.op("Identity", [x])
        return b.finish()
    if out_len == 1:
        b.op("ReduceMean", [x], attrs={"axes": [2], "keepdims": 1}, shape=(n, c, 1))
        return b.finish()
    raise LoweringUnsupported(f"adaptive_avg_pool1d 输出 {out_len}（输入 {length}）暂不展开")


@register("adaptive_avg_pool2d.default")
def _lower_adaptive_avg_pool2d(node, weights):
    """adaptive_avg_pool2d：任意输出尺寸。

    torch 的分箱规则是 ``start=floor(i*H/oh)``、``end=ceil((i+1)*H/oh)``，箱宽可能不等，
    所以不能一律用 AveragePool。三条路径：
    1) 1×1 → ``GlobalAveragePool``（最省）；
    2) H/oh、W/ow 整除 → ``AveragePool(kernel=H/oh, stride=H/oh)``，与 adaptive 完全等价；
    3) 其余（含 oh>h / ow>w 的上采样分箱）→ 逐箱 ``Slice + ReduceMean`` 再
       ``Concat``（箱数个 Slice，图会大一点，但严格按 torch 的 floor/ceil 分箱，
       输出大于输入时同一输入像素会被多个箱重复采样，等价于 torch 行为）。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    size = _pair(_arg(args, node.kwargs, 1, "output_size"), "adaptive_avg_pool2d output_size")
    in_shape = _arg_shape(x_val, "adaptive_avg_pool2d 输入")
    if len(in_shape) != 4:
        raise LoweringUnsupported(f"adaptive_avg_pool2d 输入不是 4D: {in_shape}")
    n, c, h, w = (int(v) for v in in_shape)
    oh, ow = int(size[0]), int(size[1])
    if oh <= 0 or ow <= 0:
        raise LoweringUnsupported(f"adaptive_avg_pool2d 输出尺寸非法: {size}")
    if oh == 1 and ow == 1:
        b.op("GlobalAveragePool", [x], attrs={"keep_dims": 1})
        return b.finish()
    if h % oh == 0 and w % ow == 0:
        kh, kw = h // oh, w // ow
        b.op("AveragePool", [x], attrs={
            "kernel_shape": [kh, kw],
            "strides": [kh, kw],
            "pads": [0, 0, 0, 0],
            "count_include_pad": 1,
            "auto_pad": "NOTSET",
        }, shape=(n, c, oh, ow))
        return b.finish()
    rows = []
    for i in range(oh):
        h0 = (i * h) // oh
        h1 = -(-((i + 1) * h) // oh)
        cells = []
        for j in range(ow):
            w0 = (j * w) // ow
            w1 = -(-((j + 1) * w) // ow)
            sl = b._tmp("sl")
            _add_slice_op(b, x, [h0, w0], [h1, w1], [2, 3], [1, 1], output=sl,
                          shape=(n, c, h1 - h0, w1 - w0))
            cell = b._tmp("cell")
            b.op("ReduceMean", [sl], output=cell, attrs={"axes": [2, 3], "keepdims": 1},
                 shape=(n, c, 1, 1))
            cells.append(cell)
        if len(cells) == 1:
            rows.append(cells[0])
        else:
            row = b._tmp("row")
            b.op("Concat", cells, output=row, attrs={"axis": 3}, shape=(n, c, 1, ow))
            rows.append(row)
    if len(rows) == 1:
        grid = rows[0]
    else:
        grid = b._tmp("grid")
        b.op("Concat", rows, output=grid, attrs={"axis": 2}, shape=(n, c, oh, ow))
    if grid != b.node_name:
        # 单行/单列时拼出来的已经是对的形状，只是名字不是本节点名：乘 1 收口。
        one = b.const(np.float32(1.0), "one")
        b.op("Mul", [grid, one], attrs={}, shape=(n, c, oh, ow))
    return b.finish()


# ---- X52：3D 池化（沿时间核折叠成 2D 池化）与 ConvTranspose1D ----

def _triple(v, what: str, default=1) -> list[int]:
    if v is None:
        return [int(default)] * 3
    if isinstance(v, (int, np.integer)):
        return [int(v)] * 3
    if isinstance(v, (list, tuple)):
        vals = [int(x) for x in v]
        if len(vals) == 1:
            return vals * 3
        if len(vals) == 3:
            return vals
    raise LoweringUnsupported(f"{what} 不是 1/3 元组: {v!r}")


def _pad5d_pool(b: _Builder, x: str, in_shape, begins, ends, fill: float, tag: str):
    """对 5D 输入做显式常量 Pad；begins/ends 都是 (d,h,w) 尾端长度（含 ceil_mode 尾垫）。"""
    n, c, d, h, w = (int(v) for v in in_shape)
    bd, bh, bw = (int(v) for v in begins)
    ed, eh, ew = (int(v) for v in ends)
    new_shape = (n, c, d + bd + ed, h + bh + eh, w + bw + ew)
    if not (bd or bh or bw or ed or eh or ew):
        return x, new_shape
    pads = [0, 0, bd, bh, bw, 0, 0, ed, eh, ew]
    pc = b.const(np.asarray(pads, dtype=np.int64), tag + "_pads", dtype=np.int64)
    fc = b.const(np.float32(fill), tag + "_fill")
    out = b._tmp(tag + "_pad")
    b.op("Pad", [x, pc, fc], out,
         attrs={"pads": pads, "mode": "constant", "value": float(fill)}, shape=new_shape)
    return out, new_shape


def _pool3d_fold_frame(b: _Builder, cur: str, n: int, c: int, do: int,
                       hpad: int, wpad: int, d_idx, tag: str) -> str:
    """沿 D 轴 Gather 出 do 帧，把 N*Do 折到批维：返回 [N*Do, C, Hpad, Wpad]。"""
    sel = _gather_index(b, cur, 2, np.asarray(d_idx, dtype=np.int32), "dsel",
                        shape=(n, c, do, hpad, wpad))
    tr = b._tmp(tag + "_tr")
    b.op("Transpose", [sel], tr, attrs={"perm": [0, 2, 1, 3, 4]},
         shape=(n, do, c, hpad, wpad))
    return _reshape_to(b, tr, (n * do, c, hpad, wpad), tag + "_fold")


def _pool3d_sum2d_frames(b: _Builder, cur: str, n: int, c: int, do: int,
                         hpad: int, wpad: int, kd: int, dd: int, sd: int,
                         kh: int, kw: int, sh: int, sw: int, ho: int, wo: int,
                         tag: str) -> str:
    """对每个时间核位置做 2D AveragePool（无 pad），跨 kd 用 Add 求和。

    返回 [N*Do, C, Ho, Wo]；其值是「窗口总和 / (kh*kw)」。
    """
    acc = None
    for ki in range(kd):
        d_idx = [ki * dd + t * sd for t in range(do)]
        frame = _pool3d_fold_frame(b, cur, n, c, do, hpad, wpad, d_idx, tag + f"_k{ki}")
        part = b._tmp(tag + "_ap")
        b.op("AveragePool", [frame], part, attrs={
            "kernel_shape": [kh, kw], "strides": [sh, sw], "pads": [0, 0, 0, 0],
            "count_include_pad": 1, "auto_pad": "NOTSET",
        }, shape=(n * do, c, ho, wo))
        if acc is None:
            acc = part
        else:
            nxt = b._tmp(tag + "_sum")
            b.op("Add", [acc, part], nxt, shape=(n * do, c, ho, wo))
            acc = nxt
    return acc


def _pool3d_restore(b: _Builder, acc: str, n: int, c: int, do: int,
                    ho: int, wo: int, out_shape) -> str:
    """[N*Do, C, Ho, Wo] → [N, Do, C, Ho, Wo] → [N, C, Do, Ho, Wo]。"""
    acc5 = _reshape_to(b, acc, (n, do, c, ho, wo), "acc5")
    out5 = b._tmp("out5")
    b.op("Transpose", [acc5], out5, attrs={"perm": [0, 2, 1, 3, 4]}, shape=out_shape)
    return out5


@register("max_pool3d.default", "max_pool3d")
def _lower_max_pool3d(node, weights):
    """MaxPool3D：显式 Pad（ceil_mode 尾垫用 -30000 模拟 -inf）→ 时间核折叠 → 2D MaxPool → Max 求和。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "max_pool3d 输入")
    if len(in_shape) != 5:
        raise LoweringUnsupported(f"max_pool3d 输入不是 5D: {in_shape}")
    n, c, din, hin, win = (int(v) for v in in_shape)
    k = _triple(_arg(args, node.kwargs, 1, "kernel_size"), "max_pool3d kernel_size")
    st_raw = _arg(args, node.kwargs, 2, "stride", None)
    s = _triple(st_raw, "max_pool3d stride") if st_raw is not None else list(k)
    p = _triple(_arg(args, node.kwargs, 3, "padding", 0), "max_pool3d padding", 0)
    dil = _triple(_arg(args, node.kwargs, 4, "dilation", 1), "max_pool3d dilation")
    ceil_mode = bool(_arg(args, node.kwargs, 5, "ceil_mode", False))
    if min(k) <= 0 or min(s) <= 0 or any(v < 0 for v in p) or min(dil) <= 0:
        raise LoweringUnsupported(
            f"max_pool3d 参数非法: k={k} s={s} p={p} dil={dil}")
    out_shape = tuple(int(v) for v in b.out_shape)
    if len(out_shape) != 5 or out_shape[0] != n or out_shape[1] != c:
        raise LoweringUnsupported(f"max_pool3d 输出形状异常: {out_shape}")
    do, ho, wo = (int(v) for v in out_shape[2:])
    kd, kh, kw = k
    sd, sh, sw = s
    pd, ph, pw = p
    dd, dh, dw = dil
    eff_kd = dd * (kd - 1) + 1
    eff_kh = dh * (kh - 1) + 1
    eff_kw = dw * (kw - 1) + 1
    if kd * kh * kw > 125:
        raise LoweringUnsupported(f"max_pool3d 核体积 {k} > 125，暂不展开")
    if ceil_mode:
        tails = [max(0, (o - 1) * st + kk - (L + 2 * pp))
                 for o, st, kk, L, pp in ((do, sd, eff_kd, din, pd),
                                          (ho, sh, eff_kh, hin, ph),
                                          (wo, sw, eff_kw, win, pw))]
    else:
        formulas = [(din + 2 * pd - eff_kd) // sd + 1,
                    (hin + 2 * ph - eff_kh) // sh + 1,
                    (win + 2 * pw - eff_kw) // sw + 1]
        if [do, ho, wo] != formulas:
            raise LoweringUnsupported(
                f"max_pool3d 输出形状 {out_shape} 与公式 {formulas} 不一致")
        tails = [0, 0, 0]
    cur, (n2, c2, dp, hp, wp) = _pad5d_pool(
        b, x, in_shape, (pd, ph, pw),
        (pd + tails[0], ph + tails[1], pw + tails[2]), -30000.0, "mp3")
    acc = None
    spatial_dil = (dh != 1 or dw != 1)
    for ki in range(kd):
        d_idx = [ki * dd + t * sd for t in range(do)]
        frame = _pool3d_fold_frame(b, cur, n, c, do, hp, wp, d_idx, f"mp3_k{ki}")
        if not spatial_dil:
            part = b._tmp("mp3_part")
            b.op("MaxPool", [frame], part, attrs={
                "kernel_shape": [kh, kw], "strides": [sh, sw], "pads": [0, 0, 0, 0],
                "auto_pad": "NOTSET",
            }, shape=(n * do, c, ho, wo))
        else:
            # 空间轴膨胀：按 (hj,wj) 核位置用常量 Gather 取出采样网格再 Max
            # （嵌套带步 Slice 在 vpux 下会触发 Max striding levels exceeded）
            part = None
            for hj in range(kh):
                h_idx = np.asarray([hj * dh + t * sh for t in range(ho)], dtype=np.int32)
                hs = _gather_index(b, frame, 2, h_idx, "mp3_hg",
                                   shape=(n * do, c, ho, wp))
                for wj in range(kw):
                    w_idx = np.asarray([wj * dw + t * sw for t in range(wo)], dtype=np.int32)
                    ws = _gather_index(b, hs, 3, w_idx, "mp3_wg",
                                       shape=(n * do, c, ho, wo))
                    if part is None:
                        part = ws
                    else:
                        nxt = b._tmp("mp3_tapmax")
                        b.op("Max", [part, ws], nxt, shape=(n * do, c, ho, wo))
                        part = nxt
        if acc is None:
            acc = part
        else:
            nxt = b._tmp("mp3_max")
            b.op("Max", [acc, part], nxt, shape=(n * do, c, ho, wo))
            acc = nxt
    out5 = _pool3d_restore(b, acc, n, c, do, ho, wo, out_shape)
    b.op("Identity", [out5], output=node.name, shape=out_shape)
    return b.finish()


@register("avg_pool3d.default", "avg_pool3d")
def _lower_avg_pool3d(node, weights):
    """AvgPool3D：显式 Pad + 时间核折叠成 2D AveragePool 求和；

    支持 ceil_mode / count_include_pad / divisor_override：
    - 有 divisor_override：按 override 固定除数；
    - 无 ceil 且 count_include_pad=True：直接除以 kd；
    - 其余（含 count_include_pad=False，或 ceil_mode 的尾垫）：构造有效像素 0/1 mask，
      用同样的折叠池化求「有效元素比例」再相除（acc_raw / acc_mask 恰好等于 sum/count）。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "avg_pool3d 输入")
    if len(in_shape) != 5:
        raise LoweringUnsupported(f"avg_pool3d 输入不是 5D: {in_shape}")
    n, c, din, hin, win = (int(v) for v in in_shape)
    k = _triple(_arg(args, node.kwargs, 1, "kernel_size"), "avg_pool3d kernel_size")
    st_raw = _arg(args, node.kwargs, 2, "stride", None)
    s = _triple(st_raw, "avg_pool3d stride") if st_raw is not None else list(k)
    p = _triple(_arg(args, node.kwargs, 3, "padding", 0), "avg_pool3d padding", 0)
    ceil_mode = bool(_arg(args, node.kwargs, 4, "ceil_mode", False))
    count_include_pad = bool(_arg(args, node.kwargs, 5, "count_include_pad", True))
    divisor_override = _arg(args, node.kwargs, 6, "divisor_override", None)
    if min(k) <= 0 or min(s) <= 0 or any(v < 0 for v in p):
        raise LoweringUnsupported(f"avg_pool3d 参数非法: k={k} s={s} p={p}")
    out_shape = tuple(int(v) for v in b.out_shape)
    if len(out_shape) != 5 or out_shape[0] != n or out_shape[1] != c:
        raise LoweringUnsupported(f"avg_pool3d 输出形状异常: {out_shape}")
    do, ho, wo = (int(v) for v in out_shape[2:])
    kd, kh, kw = k
    sd, sh, sw = s
    pd, ph, pw = p
    if ceil_mode:
        tails = [max(0, (o - 1) * st + kk - (L + 2 * pp))
                 for o, st, kk, L, pp in ((do, sd, kd, din, pd),
                                          (ho, sh, kh, hin, ph),
                                          (wo, sw, kw, win, pw))]
    else:
        formulas = [(din + 2 * pd - kd) // sd + 1,
                    (hin + 2 * ph - kh) // sh + 1,
                    (win + 2 * pw - kw) // sw + 1]
        if [do, ho, wo] != formulas:
            raise LoweringUnsupported(
                f"avg_pool3d 输出形状 {out_shape} 与公式 {formulas} 不一致")
        tails = [0, 0, 0]
    cur, (_, _, dp, hp, wp) = _pad5d_pool(
        b, x, in_shape, (pd, ph, pw),
        (pd + tails[0], ph + tails[1], pw + tails[2]), 0.0, "ap3")
    acc = _pool3d_sum2d_frames(
        b, cur, n, c, do, hp, wp, kd, 1, sd, kh, kw, sh, sw, ho, wo, "ap3")

    if divisor_override is not None:
        factor = float(kh * kw) / float(divisor_override)
        one = b.const(np.float32(factor), "divscale")
        res = b._tmp("ap3_div")
        b.op("Mul", [acc, one], res, shape=(n * do, c, ho, wo))
    elif (not ceil_mode) and count_include_pad:
        inv = b.const(np.float32(1.0 / kd), "invkd")
        res = b._tmp("ap3_avg")
        b.op("Mul", [acc, inv], res, shape=(n * do, c, ho, wo))
    else:
        # 有效元素 mask 直接画在 padded 域里：ceil 尾垫永远无效；count_include_pad
        # 决定显式 padding 位是否有贡献。
        def _axis_mask(length: int, pad0: int, pad1: int, orig: int) -> np.ndarray:
            idx = np.arange(length)
            if count_include_pad:
                ok = idx < orig + 2 * pad0
            else:
                ok = (idx >= pad0) & (idx < pad0 + orig)
            return ok.astype(np.float32)
        md = _axis_mask(dp, pd, pd + tails[0], din)
        mh = _axis_mask(hp, ph, ph + tails[1], hin)
        mw = _axis_mask(wp, pw, pw + tails[2], win)
        mask = (md[:, None, None] * mh[None, :, None] * mw[None, None, :])[None, None, ...]
        mn = b.const(np.asarray(mask, dtype=np.float32), "mask")
        mask_acc = _pool3d_sum2d_frames(
            b, mn, 1, 1, do, hp, wp, kd, 1, sd, kh, kw, sh, sw, ho, wo, "ap3m")
        res = b._tmp("ap3_corr")
        b.op("Div", [acc, mask_acc], res, shape=(n * do, c, ho, wo))

    out5 = _pool3d_restore(b, res, n, c, do, ho, wo, out_shape)
    b.op("Identity", [out5], output=node.name, shape=out_shape)
    return b.finish()


@register("adaptive_avg_pool3d.default", "adaptive_avg_pool3d")
def _lower_adaptive_avg_pool3d(node, weights):
    """AdaptiveAvgPool3D：1×1×1 → ReduceMean；整除 → 折叠等分箱；其余逐箱 Slice+ReduceMean。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "adaptive_avg_pool3d 输入")
    if len(in_shape) != 5:
        raise LoweringUnsupported(f"adaptive_avg_pool3d 输入不是 5D: {in_shape}")
    n, c, din, hin, win = (int(v) for v in in_shape)
    raw = _arg(args, node.kwargs, 1, "output_size")
    if isinstance(raw, (int, np.integer)):
        size = [int(raw)] * 3
    else:
        size = [int(v) if v is not None else None for v in raw]
        if len(size) != 3:
            raise LoweringUnsupported(f"adaptive_avg_pool3d output_size 非 3 元: {raw!r}")
        size = [size[i] if size[i] is not None else (din, hin, win)[i] for i in range(3)]
    od, oh, ow = size
    if min(od, oh, ow) <= 0:
        raise LoweringUnsupported(f"adaptive_avg_pool3d 输出尺寸非法: {size}")
    out_shape = tuple(int(v) for v in b.out_shape)
    if out_shape != (n, c, od, oh, ow):
        raise LoweringUnsupported(
            f"adaptive_avg_pool3d 输出形状 {out_shape} 与 {(n, c, od, oh, ow)} 不一致")
    if od == 1 and oh == 1 and ow == 1:
        b.op("ReduceMean", [x], attrs={"axes": [2, 3, 4], "keepdims": 1}, shape=out_shape)
        return b.finish()
    if din % od == 0 and hin % oh == 0 and win % ow == 0:
        kd, kh, kw = din // od, hin // oh, win // ow
        acc = _pool3d_sum2d_frames(
            b, x, n, c, od, hin, win, kd, 1, kd, kh, kw, kh, kw, oh, ow, "aap3")
        inv = b.const(np.float32(1.0 / kd), "invkd")
        avg = b._tmp("aap3_avg")
        b.op("Mul", [acc, inv], avg, shape=(n * od, c, oh, ow))
        grid = _pool3d_restore(b, avg, n, c, od, oh, ow, out_shape)
        b.op("Identity", [grid], output=node.name, shape=out_shape)
        return b.finish()
    # 任意分箱：5D 多轴 Slice 会撞 vpux "Max striding levels exceeded"，
    # 先把空间三维压平成 [N,C,D*H*W]，每个箱用常量 Gather 取下标集合再 ReduceMean。
    xflat = _reshape_to(b, x, (n, c, din * hin * win), "aap3_flat")
    boxes = []
    for i in range(od):
        d0 = (i * din) // od
        d1 = -(-((i + 1) * din) // od)
        for j in range(oh):
            h0 = (j * hin) // oh
            h1 = -(-((j + 1) * hin) // oh)
            for kk in range(ow):
                w0 = (kk * win) // ow
                w1 = -(-((kk + 1) * win) // ow)
                idx = [((d * hin + h) * win + w)
                       for d in range(d0, d1) for h in range(h0, h1)
                       for w in range(w0, w1)]
                g = _gather_index(b, xflat, 2, np.asarray(idx, dtype=np.int32), "box",
                                  shape=(n, c, len(idx)))
                cell = b._tmp("cell")
                b.op("ReduceMean", [g], output=cell,
                     attrs={"axes": [2], "keepdims": 1}, shape=(n, c, 1))
                boxes.append(cell)
    total = od * oh * ow
    flat = b._tmp("flat")
    b.op("Concat", boxes, output=flat, attrs={"axis": 2}, shape=(n, c, total))
    grid = _reshape_to(b, flat, out_shape, "aap3_grid")
    b.op("Identity", [grid], output=node.name, shape=out_shape)
    return b.finish()


@register("conv_transpose1d.default", "conv_transpose1d")
def _lower_conv_transpose1d(node, weights):
    """ConvTranspose1D：把 L 当 2D 的 W（H=1），复用原生 ConvolutionBackpropData。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    w_val = _tensor_node(_arg(args, node.kwargs, 1, "weight"), "conv_transpose1d weight")
    w_arr = _lifted_weight_array(w_val, weights)
    if w_arr is None:
        raise LoweringUnsupported("conv_transpose1d 权重不是 lifted parameter/buffer")
    in_shape = _arg_shape(x_val, "conv_transpose1d 输入")
    if len(in_shape) != 3 or w_arr.ndim != 3:
        raise LoweringUnsupported(f"conv_transpose1d 仅支持 3D: {in_shape}, {w_arr.shape}")
    n, cin, lin = (int(v) for v in in_shape)
    cin_w, cout_g, kl = (int(v) for v in w_arr.shape)
    stride = _triple(_arg(args, node.kwargs, 3, "stride", 1), "conv_transpose1d stride")
    pad = _triple(_arg(args, node.kwargs, 4, "padding", 0), "conv_transpose1d padding", 0)
    out_pad = _triple(_arg(args, node.kwargs, 5, "output_padding", 0), "output_padding", 0)
    groups = int(_arg(args, node.kwargs, 6, "groups", 1))
    if groups < 1:
        raise LoweringUnsupported(f"conv_transpose1d groups 非法: {groups}")
    dil = _triple(_arg(args, node.kwargs, 7, "dilation", 1), "conv_transpose1d dilation")
    if stride[1] != stride[2] or pad[1] != pad[2] or out_pad[1] != out_pad[2] or dil[1] != dil[2]:
        raise LoweringUnsupported("conv_transpose1d 参数不是 1D 一致的三元组")
    s, p, op, d = stride[0], pad[0], out_pad[0], dil[0]
    if s <= 0 or p < 0 or op < 0 or d <= 0:
        raise LoweringUnsupported(f"conv_transpose1d 参数非法: s={s} p={p} op={op} d={d}")
    if cin != cin_w:
        raise LoweringUnsupported(f"conv_transpose1d 输入通道 {cin} 与权重 {cin_w} 不匹配")
    if cin % groups != 0:
        raise LoweringUnsupported(f"conv_transpose1d 输入通道 {cin} 不能被 groups={groups} 整除")
    cin_g = cin // groups
    cout = cout_g * groups
    lout = (lin - 1) * s - 2 * p + d * (kl - 1) + op + 1
    out_shape = tuple(int(v) for v in b.out_shape)
    if out_shape != (n, cout, lout):
        raise LoweringUnsupported(
            f"conv_transpose1d 输出形状 {out_shape} 与 {(n, cout, lout)} 不一致")
    # dilation 等价于把核沿 L 轴零插值成有效核宽 d*(kl-1)+1，再按 dilation=1 做
    kl_eff = d * (kl - 1) + 1
    mid_shape = (n, cout, 1, lout)
    outs = []
    for gi in range(groups):
        if groups == 1:
            xg4 = _reshape_to(b, x, (n, cin, 1, lin), "x4")
        else:
            xg = b._tmp("ct1_sl")
            _add_slice_op(b, x, [gi * cin_g], [(gi + 1) * cin_g], [1], [1],
                          output=xg, shape=(n, cin_g, lin))
            xg4 = _reshape_to(b, xg, (n, cin_g, 1, lin), "x4")
        wg = w_arr[gi * cin_g:(gi + 1) * cin_g, :, :] if groups > 1 else w_arr
        if d != 1:
            wd = np.zeros((cin_g, cout_g, kl_eff), dtype=np.float32)
            wd[:, :, ::d] = wg
            wg = wd
        w2d = np.ascontiguousarray(wg.reshape(cin_g, cout_g, 1, kl_eff), dtype=np.float32)
        wn = b.const(w2d, f"w2d{gi}")
        attrs = {
            "strides": [1, s], "pads_begin": [0, p], "pads_end": [0, p],
            "dilations": [1, 1], "group": 1, "auto_pad": "explicit",
        }
        if op != 0:
            attrs["output_padding"] = [0, op]
        og = b._tmp("ct1")
        b.op("ConvTranspose", [xg4, wn], og, attrs=attrs,
             shape=(n, cout_g, 1, lout))
        outs.append(og)
    if groups == 1:
        conv_out = outs[0]
    else:
        conv_out = b._tmp("ct1_cat")
        b.op("Concat", outs, conv_out, attrs={"axis": 1}, shape=mid_shape)
    bias = _arg(args, node.kwargs, 2, "bias")
    cur = conv_out
    if bias is not None:
        if _is_node(bias):
            b_arr = _lifted_weight_array(bias, weights)
            if b_arr is None:
                raise LoweringUnsupported("conv_transpose1d bias 不是 lifted parameter/buffer")
        elif hasattr(bias, "detach"):
            b_arr = bias.detach().cpu().numpy()
        else:
            b_arr = np.asarray(bias, dtype=np.float32)
        bn = b.const(np.asarray(b_arr, dtype=np.float32).reshape(1, cout, 1, 1), "bias")
        be = _expand_to(b, bn, (1, cout, 1, 1), mid_shape)
        summed = b._tmp("ct1b")
        b.op("Add", [cur, be], summed, shape=mid_shape)
        cur = summed
    out = _reshape_to(b, cur, out_shape, "ct1_out", out=node.name)
    return b.finish()


def _zero_insert_3d(b: _Builder, x: str, shape, stride, tag: str) -> tuple[str, tuple]:
    """沿 D/H/W 每格插入 stride-1 个零，得到 [N,C,D*sD,H*sH,W*sW]。

    全程保持张量 ≤5D（vpux 不接受 8D reshape）：先 D 维插零，再把 D 折进
    批维处理 H/W，最后折回 5D。
    """
    n, c, din, hin, win = (int(v) for v in shape)
    sd, sh, sw = (int(v) for v in stride)
    cur = x
    if sd > 1:
        r = _reshape_to(b, cur, (n, c, din, 1, hin * win), tag + "_d0")
        pc = b.const(np.asarray([0, 0, 0, 0, 0, 0, 0, 0, sd - 1, 0], dtype=np.int64),
                     tag + "_dp", dtype=np.int64)
        fc = b.const(np.float32(0.0), tag + "_df")
        pd = b._tmp(tag + "_dpad")
        b.op("Pad", [r, pc, fc], pd,
             attrs={"pads": [0, 0, 0, 0, 0, 0, 0, 0, sd - 1, 0],
                    "mode": "constant", "value": 0.0},
             shape=(n, c, din, sd, hin * win))
        cur = _reshape_to(b, pd, (n, c, din * sd, hin, win), tag + "_d1")
    dp = din * sd
    if sh > 1 or sw > 1:
        tr = b._tmp(tag + "_tr")
        b.op("Transpose", [cur], tr, attrs={"perm": [0, 2, 1, 3, 4]},
             shape=(n, dp, c, hin, win))
        cur4 = _reshape_to(b, tr, (n * dp, c, hin, win), tag + "_flat")
        if sh > 1:
            r = _reshape_to(b, cur4, (n * dp, c, hin, 1, win), tag + "_h0")
            pc = b.const(np.asarray([0, 0, 0, 0, 0, 0, 0, 0, sh - 1, 0], dtype=np.int64),
                         tag + "_hp", dtype=np.int64)
            fc = b.const(np.float32(0.0), tag + "_hf")
            ph = b._tmp(tag + "_hpad")
            b.op("Pad", [r, pc, fc], ph,
                 attrs={"pads": [0, 0, 0, 0, 0, 0, 0, 0, sh - 1, 0],
                        "mode": "constant", "value": 0.0},
                 shape=(n * dp, c, hin, sh, win))
            cur4 = _reshape_to(b, ph, (n * dp, c, hin * sh, win), tag + "_h1")
        hp = hin * sh
        if sw > 1:
            r = _reshape_to(b, cur4, (n * dp, c, hp, win, 1), tag + "_w0")
            pc = b.const(np.asarray([0, 0, 0, 0, 0, 0, 0, 0, 0, sw - 1], dtype=np.int64),
                         tag + "_wp", dtype=np.int64)
            fc = b.const(np.float32(0.0), tag + "_wf")
            pw = b._tmp(tag + "_wpad")
            b.op("Pad", [r, pc, fc], pw,
                 attrs={"pads": [0, 0, 0, 0, 0, 0, 0, 0, 0, sw - 1],
                        "mode": "constant", "value": 0.0},
                 shape=(n * dp, c, hp, win, sw))
            cur4 = _reshape_to(b, pw, (n * dp, c, hp, win * sw), tag + "_w1")
        wp = win * sw
        tr2 = _reshape_to(b, cur4, (n, dp, c, hp, wp), tag + "_back0")
        back = b._tmp(tag + "_back")
        b.op("Transpose", [tr2], back, attrs={"perm": [0, 2, 1, 3, 4]},
             shape=(n, c, dp, hp, wp))
        cur = back
    else:
        hp, wp = hin, win
    return cur, (n, c, dp, hp, wp)


def _conv3d_general_2d(b: _Builder, cur: str, in_shape, w_arr: np.ndarray,
                       pad, dil, tag: str, groups: int = 1) -> str:
    """5D 卷积（stride=1，pad 已显式给出）：按 kD 折成 2D Conv 求和，支持分组。

    w_arr 为标准 ONNX/PyTorch Conv 权重 [Cout, Cin/groups, kD, kH, kW]；
    分组时直接透传 2D Conv 的 group 属性（权重布局天然一致）。
    """
    n, cin, din, hin, win = (int(v) for v in in_shape)
    cout, cin_w, kd, kh, kw = (int(v) for v in w_arr.shape)
    if cin != cin_w * groups:
        raise LoweringUnsupported(
            f"conv3d_general_2d 分组不匹配: cin={cin} w={w_arr.shape} groups={groups}")
    pd, ph, pw = (int(v) for v in pad)
    dd, dh, dw = (int(v) for v in dil)
    do = (din + 2 * pd - dd * (kd - 1) - 1) + 1
    ho = (hin + 2 * ph - dh * (kh - 1) - 1) + 1
    wo = (win + 2 * pw - dw * (kw - 1) - 1) + 1
    if min(do, ho, wo) <= 0:
        raise LoweringUnsupported(
            f"conv_transpose3d 中间卷积输出非法: in={in_shape} pad={pad} dil={dil}")
    pad_x, (_, _, dp, hp, wp) = _pad5d_pool(
        b, cur, in_shape, (pd, ph, pw), (pd, ph, pw), 0.0, tag + "_p")
    acc = None
    for ki in range(kd):
        d_idx = [ki * dd + t for t in range(do)]
        frame = _pool3d_fold_frame(b, pad_x, n, cin, do, hp, wp, d_idx, tag + f"_k{ki}")
        w_slice = np.ascontiguousarray(w_arr[:, :, ki, :, :], dtype=np.float32)
        wn = b.const(w_slice, tag + f"_w2d{ki}")
        part = b._tmp(tag + "_c2d")
        b.op("Conv", [frame, wn], part, attrs={
            "strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [dh, dw],
            "group": groups, "kernel_shape": [kh, kw], "auto_pad": "NOTSET",
        }, shape=(n * do, cout, ho, wo))
        if acc is None:
            acc = part
        else:
            nxt = b._tmp(tag + "_csum")
            b.op("Add", [acc, part], nxt, shape=(n * do, cout, ho, wo))
            acc = nxt
    acc5 = _reshape_to(b, acc, (n, do, cout, ho, wo), tag + "_acc5")
    out5 = b._tmp(tag + "_out5")
    b.op("Transpose", [acc5], out5, attrs={"perm": [0, 2, 1, 3, 4]},
         shape=(n, cout, do, ho, wo))
    return out5


@register("conv_transpose3d.input", "conv_transpose3d.default", "conv_transpose3d")
def _lower_conv_transpose3d(node, weights):
    """ConvTranspose3D（groups=1）：零插值 + 翻转核的 Conv3D 拆 2D，最后裁到目标尺寸。

    标准等价关系：ConvTranspose(x,w) = Conv(zero_insert(x, stride), flip(w^T))，
    其中 conv 的 pad' = dilation*(k-1) - padding；零插值在末尾多出的 sd-1 帧
    用切片裁掉，output_padding 只要满足 op <= stride-1 就落在该范围内。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    w_val = _tensor_node(_arg(args, node.kwargs, 1, "weight"), "conv_transpose3d weight")
    w_arr = _lifted_weight_array(w_val, weights)
    if w_arr is None:
        raise LoweringUnsupported("conv_transpose3d 权重不是 lifted parameter/buffer")
    in_shape = _arg_shape(x_val, "conv_transpose3d 输入")
    if len(in_shape) != 5 or w_arr.ndim != 5:
        raise LoweringUnsupported(f"conv_transpose3d 仅支持 5D: {in_shape}, {w_arr.shape}")
    n, cin, din, hin, win = (int(v) for v in in_shape)
    cin_w, cout_g, kd, kh, kw = (int(v) for v in w_arr.shape)
    s = _triple(_arg(args, node.kwargs, 3, "stride", 1), "conv_transpose3d stride")
    p = _triple(_arg(args, node.kwargs, 4, "padding", 0), "conv_transpose3d padding", 0)
    op = _triple(_arg(args, node.kwargs, 5, "output_padding", 0), "output_padding", 0)
    groups = int(_arg(args, node.kwargs, 6, "groups", 1))
    dil = _triple(_arg(args, node.kwargs, 7, "dilation", 1), "conv_transpose3d dilation")
    if groups < 1:
        raise LoweringUnsupported(f"conv_transpose3d groups 非法: {groups}")
    if cin != cin_w:
        raise LoweringUnsupported(f"conv_transpose3d 输入通道 {cin} 与权重 {cin_w} 不匹配")
    if cin % groups != 0:
        raise LoweringUnsupported(f"conv_transpose3d 输入通道 {cin} 不能被 groups={groups} 整除")
    if min(s) <= 0 or min(dil) <= 0 or any(v < 0 for v in p) or any(v < 0 for v in op):
        raise LoweringUnsupported(f"conv_transpose3d 参数非法: s={s} p={p} op={op} dil={dil}")
    for i in range(3):
        if op[i] > s[i] - 1:
            raise LoweringUnsupported(
                f"conv_transpose3d output_padding={op} 需 <= stride-1（stride={s}）")
    cin_g = cin // groups
    cout = cout_g * groups
    od = (din - 1) * s[0] - 2 * p[0] + dil[0] * (kd - 1) + op[0] + 1
    oh = (hin - 1) * s[1] - 2 * p[1] + dil[1] * (kh - 1) + op[1] + 1
    ow = (win - 1) * s[2] - 2 * p[2] + dil[2] * (kw - 1) + op[2] + 1
    out_shape = tuple(int(v) for v in b.out_shape)
    if out_shape != (n, cout, od, oh, ow):
        raise LoweringUnsupported(
            f"conv_transpose3d 输出形状 {out_shape} 与 {(n, cout, od, oh, ow)} 不一致")
    pad_conv = [dil[i] * ((kd, kh, kw)[i] - 1) - p[i] for i in range(3)]
    if any(v < 0 for v in pad_conv):
        raise LoweringUnsupported(
            f"conv_transpose3d padding={p} 过大（kernel={(kd, kh, kw)}），暂不展开")
    z, zshape = _zero_insert_3d(b, x, in_shape, s, "ct3")
    # Conv3D 标准权重 [Cout,Cin/g,kD,kH,kW]：按组从 [Cin, Cout/g, ...]
    # 重排为 [g, Cout/g, Cin/g, ...] → [Cout, Cin/g, ...]，再翻转空间核。
    w_conv = np.ascontiguousarray(
        w_arr.reshape(groups, cin_g, cout_g, kd, kh, kw)
        .transpose(0, 2, 1, 3, 4, 5)
        .reshape(cout, cin_g, kd, kh, kw)[:, :, ::-1, ::-1, ::-1],
        dtype=np.float32)
    full = _conv3d_general_2d(b, z, zshape, w_conv, pad_conv, dil, "ct3",
                              groups=groups)
    full_d = zshape[2] + 2 * pad_conv[0] - dil[0] * (kd - 1)
    full_h = zshape[3] + 2 * pad_conv[1] - dil[1] * (kh - 1)
    full_w = zshape[4] + 2 * pad_conv[2] - dil[2] * (kw - 1)
    cur = full
    cur_shape = (n, cout, full_d, full_h, full_w)
    # 按轴逐个切片（单轴 Slice 避免 vpux 多轴 striding 限制）。
    if full_d != od:
        sl = b._tmp("ct3_sd")
        _add_slice_op(b, cur, [0], [od], [2], [1], output=sl, shape=(n, cout, od, full_h, full_w))
        cur, cur_shape = sl, (n, cout, od, full_h, full_w)
    if full_h != oh:
        sl = b._tmp("ct3_sh")
        _add_slice_op(b, cur, [0], [oh], [3], [1], output=sl,
                      shape=(n, cout, cur_shape[2], oh, full_w))
        cur, cur_shape = sl, (n, cout, cur_shape[2], oh, full_w)
    if full_w != ow:
        sl = b._tmp("ct3_sw")
        _add_slice_op(b, cur, [0], [ow], [4], [1], output=sl,
                      shape=(n, cout, cur_shape[2], cur_shape[3], ow))
        cur, cur_shape = sl, (n, cout, cur_shape[2], cur_shape[3], ow)
    bias = _arg(args, node.kwargs, 2, "bias")
    if bias is not None:
        if _is_node(bias):
            b_arr = _lifted_weight_array(bias, weights)
            if b_arr is None:
                raise LoweringUnsupported("conv_transpose3d bias 不是 lifted parameter/buffer")
        elif hasattr(bias, "detach"):
            b_arr = bias.detach().cpu().numpy()
        else:
            b_arr = np.asarray(bias, dtype=np.float32)
        bn = b.const(np.asarray(b_arr, dtype=np.float32).reshape(1, cout, 1, 1, 1), "bias")
        summed = b._tmp("ct3b")
        b.op("Add", [cur, bn], summed, shape=out_shape)
        cur = summed
    b.op("Identity", [cur], output=node.name, shape=out_shape)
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
    if arr is not None:
        idx = b.const(np.ascontiguousarray(np.asarray(arr).astype(np.int64)), "index", dtype=np.int64)
    else:
        # X22：运行期索引直接下沉。整图精度统一（_norm_dtype）只动浮点和 bool，整数端口
        # 保得住；f16 档里 i32 Parameter / 整数中间张量（Add / ArgMax / TopK 输出等）
        # 已实测能被 vpux Gather 的索引端口接受。与 gather / embedding 一致，无条件补
        # 一次 Convert 到 i32（索引链若被记成浮点也在这里拉回整数）。
        tval = getattr(idx_val, "meta", {}).get("val") if hasattr(idx_val, "meta") else None
        dt = _dtype_name(tval)
        if dt not in ("int64", "int32", "int16", "int8", "uint8", "long", "int"):
            raise LoweringUnsupported(f"index_select 索引 dtype={dt} 不是整型")
        idx = _operand(b, idx_val, "index")
        ishape = _arg_shape(idx_val, "index_select 索引")
        c = b._tmp("idx32")
        b.op("Cast", [idx], output=c, attrs={"to": 6}, shape=ishape, dtype="int32")
        idx = c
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
    _add_slice_op(b, x, [start], [end], [dim], [1], output=b.node_name)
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
# f16 最大 65504；给掩码常量留出加减余量，超出这个界的有限大数（典型是
# torch.finfo(torch.float32).min = -3.4028e38）在 f16 里会变 ±inf，
# 进而 `inf * 0` 出 NaN。夹到 ±30000 后仍是 softmax 意义下的“无穷远”。
_F16_SAFE_BIG = 30000.0


def _safe_f16_scalar(v):
    """把标量事件钳进 f16 可表示且留有余量的范围；nan 原样保留。"""
    f = float(v)
    if np.isnan(f):
        return f
    if f > _F16_SAFE_BIG:
        return _F16_SAFE_BIG
    if f < -_F16_SAFE_BIG:
        return -_F16_SAFE_BIG
    return f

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
    _ints = ("int64", "int32", "int16", "int8", "uint8", "long", "int")
    _floats = ("float16", "float32")
    # 整数输入（token id、位置索引）不能直接和浮点阈值做 Sub：端口是 i32，常量是 f16，
    # vpux 会报 element type 不一致（RoBERTa 的 `ids.ne(pad)` 就踩在这）。
    # X38：两边都要查；掩码/计数链已经以浮点 IR 承载的节点（meta npux_float_dtype）不再重复 Cast。
    if (_dtype_name(getattr(x_val, "meta", {}).get("val")) in _ints
            and (getattr(x_val, "meta", {}) or {}).get("npux_float_dtype") not in _floats):
        xt = b._tmp("xf")
        b.op("Cast", [x], output=xt, dtype=b.mask_dtype)
        x = xt
    other = _arg(args, node.kwargs, 1, "other")
    if key.endswith(".Tensor"):
        ref = _operand(b, other, "y")
        if (_dtype_name(getattr(other, "meta", {}).get("val")) in _ints
                and (getattr(other, "meta", {}) or {}).get("npux_float_dtype") not in _floats):
            yf = b._tmp("yf")
            b.op("Cast", [ref], output=yf, dtype=b.mask_dtype)
            ref = yf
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
        val = v.meta.get("val") if hasattr(v, "meta") else None
        if not (hasattr(v, "meta") and v.meta.get("npux_mask_node")):
            if getattr(v, "op", "") == "placeholder":
                raise LoweringUnsupported(f"{what} 是未被标记为数值掩码的外部 bool 输入")
            raise LoweringUnsupported(f"{what} 不是边内布尔掩码节点（dtype={_dtype_name(val)}）")
        # Z29：外部 bool placeholder 被分区器标记为 0/1 数值掩码后，边界直接以
        # float16/f32 输入承载，这里与图内掩码节点同样引用。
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


@register("min.other", "minimum.default", "min.elementwise")
def _lower_elementwise_min(node, weights):
    return _lower_elementwise_minmax(node, weights, "Min")


@register("max.other", "maximum.default", "max.elementwise")
def _lower_elementwise_max(node, weights):
    return _lower_elementwise_minmax(node, weights, "Max")


@register("max.default", "min.default")
def _lower_full_reduce_maxmin(node, weights):
    """全张量 max/min（无 dim、返回单个 0-D 张量）：ReduceMax/ReduceMin 全轴归约。

    Nystromformer 的 ``torch.max(torch.sum(key, dim=-2))`` 在 torch 2.14 导出图
    直接是单输出的 ``aten.max.default``，不是 old-style 两输出 tuple。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    opname = "ReduceMin" if _op_key(node).startswith("min") else "ReduceMax"
    b.op(opname, [x], attrs={"keepdims": 0})
    return b.finish()


def _lower_elementwise_minmax(node, weights, opname):
    """torch.minimum/maximum：逐元素 Min/Max（标量另一支铺成同形状常量）。"""
    b = _Builder(node, weights)
    args = node.args
    a_val = _arg(args, node.kwargs, 0, "self")
    o_val = _arg(args, node.kwargs, 1, "other")
    a = _operand(b, a_val, "a")
    if _is_node(o_val):
        o = _operand(b, o_val, "b")
    elif isinstance(o_val, (int, float, bool, np.number)):
        shape = tuple(int(v) for v in _arg_shape(a_val, f"{opname} self"))
        o = b.const(np.full(shape, float(o_val), dtype=np.float32), "cst", dtype=np.float32)
    else:
        raise LoweringUnsupported(f"{opname} 的 other 既不是张量也不是标量")
    try:
        a, o = _broadcast_pair(b, a, _arg_shape(a_val, f"{opname} a"), o,
                               _arg_shape(o_val, f"{opname} b"))
    except LoweringUnsupported:
        pass
    b.op(opname, [a, o], output=b.node_name)
    return b.finish()


@register("where.self", "where", "where.ScalarOther", "where.ScalarSelf")
def _lower_where(node, weights):
    b = _Builder(node, weights)
    args = node.args
    m = _mask_operand(b, _arg(args, node.kwargs, 0, "condition"), "where condition")
    a_val = _arg(args, node.kwargs, 1, "input")
    c_val = _arg(args, node.kwargs, 2, "other")
    # where.ScalarOther / ScalarSelf：一支是 Python 标量（T5 的相对位置分桶、
    # MPT 的 finfo.min 注意力掩码）。标量直接铺成同形状常量——vpux 的非标量隐式
    # 广播会把首行复制到所有行。±finfo.max 这类值在 f16 里会变 ±inf，
    # 后续 `(a - b) * 0` 产生 inf*0=NaN（MPT 整图 NaN 的根因），先夹到 f16 安全值。
    a_is_node = _is_node(a_val)
    c_is_node = _is_node(c_val)
    if a_is_node and c_is_node:
        a = _operand(b, a_val, "a")
        c = _operand(b, c_val, "b")
    elif a_is_node:
        a = _operand(b, a_val, "a")
        shape = tuple(int(v) for v in _arg_shape(a_val, "where a"))
        c = b.const(np.full(shape, _safe_f16_scalar(c_val), dtype=np.float32), "cst", dtype=np.float32)
    elif c_is_node:
        # where.ScalarSelf 的参数顺序是 (condition, scalar_self, tensor_other)，
        # 标量在索引 1、张量在索引 2，必须按各自是否为节点分别处理。
        c = _operand(b, c_val, "b")
        shape = tuple(int(v) for v in _arg_shape(c_val, "where b"))
        a = b.const(np.full(shape, _safe_f16_scalar(a_val), dtype=np.float32), "cst", dtype=np.float32)
    else:
        raise LoweringUnsupported("where 两支都是标量")
    try:
        a, c = _broadcast_pair(b, a, _arg_shape(a_val, "where a"), c,
                               _arg_shape(c_val, "where b"))
    except LoweringUnsupported:
        pass
    # X38（GPT-Neo）：`c + (a - c) * m` 在 c=-30000 且 a 很小时，f16 下
    # a-c 会吞掉 a（相对精度 ~16），m=1 的位置算回 0。改用
    # `a*m + c*(1-m)`：m=1 时 c*0 精确为 0，a 原样保留；m=0 时 c 原样保留。
    # X43（ProphetNet 相对位置分桶）：整数输出的 where（如
    # `where(max_exact < n, exact, ...)` 产生 i32 位置 bucket）不能把 i32 分支
    # 直接乘 f16 掩码——vpux 会按输入推成 f16 而下游 i32 常量 Add 撞型。
    # 分支先 Cast 到浮点做 0/1 掩码线性组合（整数 < 2048 在 f16 精确），
    # 最后 Cast 回 i32，临时端口也显式声明浮点。
    out_is_int = b.int_mode

    def _float_port(name: str, v=None) -> str:
        dt = b.dtypes.get(name)
        is_int = dt == "int32"
        if dt is None and _is_node(v):
            meta = getattr(v, "meta", {}) or {}
            if meta.get("npux_float_dtype") not in ("float16", "float32"):
                is_int = _dtype_name(meta.get("val")) in ("int64", "int32", "int16", "int8", "uint8")
        if is_int:
            t = b._tmp("xf")
            b.op("Cast", [name], output=t, attrs={"to": 1}, dtype="float32")
            return t
        return name

    if out_is_int:
        a = _float_port(a, a_val)
        c = _float_port(c, c_val)
    tmp_dt = "float32" if out_is_int else None
    one = b.const(np.float32(1.0), "one", dtype=np.float32)
    inv = b._tmp("inv")
    b.op("Sub", [one, m], output=inv, dtype=tmp_dt)
    pa = b._tmp("proda")
    b.op("Mul", [a, m], output=pa, dtype=tmp_dt)
    pc = b._tmp("prodc")
    b.op("Mul", [c, inv], output=pc, dtype=tmp_dt)
    if out_is_int:
        res = b._tmp("res")
        b.op("Add", [pa, pc], output=res, dtype="float32")
        b.op("Cast", [res], output=b.node_name, attrs={"to": 6}, dtype="int32")
    else:
        b.op("Add", [pa, pc], output=b.node_name)
    return b.finish()


@register("copy.default", "copy")
def _lower_copy(node, weights):
    """功能化图里的纯 copy(self, src)：输出是 src 按 self.shape 广播后的副本。"""
    b = _Builder(node, weights)
    src_val = _arg(node.args, node.kwargs, 1, "src")
    src = _operand(b, src_val, "src")
    src_shape = _arg_shape(src_val, "copy src")
    if tuple(src_shape) == tuple(b.out_shape):
        _same_shape_copy(b, src)
    else:
        try:
            np.broadcast_shapes(tuple(src_shape), tuple(b.out_shape))
        except ValueError:
            raise LoweringUnsupported(
                f"copy 无法把 src {src_shape} 广播到 {b.out_shape}") from None
        shape = b.const(np.asarray(list(b.out_shape), dtype=np.int64),
                        "shape", dtype=np.int64)
        b.op("Expand", [src, shape])
    return b.finish()


@register("slice_scatter.default", "slice_scatter")
def _lower_slice_scatter(node, weights):
    """slice_scatter(self, src, dim, start, end, step=1)：沿单维区间替换。

    Qwen3-Next 的 GatedDeltaNet 原地写经 torch.export 功能化后会落到这个算子；
    用单个 ScatterNDUpdate（indices 静态常量）把 src 写回 self，避免展开成
    63 轮 × 多层 Slice/Concat 把 VPUX 编译器压垮。
    """
    b = _Builder(node, weights)
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    src_val = _arg(args, node.kwargs, 1, "src")
    dim = int(_arg(args, node.kwargs, 2, "dim", 0))
    start = _arg(args, node.kwargs, 3, "start", None)
    end = _arg(args, node.kwargs, 4, "end", None)
    step = _arg(args, node.kwargs, 5, "step", 1)
    step = 1 if step is None else int(step)
    if step == 0:
        raise LoweringUnsupported("slice_scatter step=0 无效")
    self_shape = _arg_shape(self_val, "slice_scatter self")
    src_shape = _arg_shape(src_val, "slice_scatter src")
    nd = len(self_shape)
    if nd == 0:
        raise LoweringUnsupported("slice_scatter 不支持 0 维")
    dim %= nd
    dim_size = int(self_shape[dim])
    start = 0 if start is None else int(start)
    end = dim_size if end is None else int(end)
    # 按 Python/torch slice 语义统一处理 start/end/step（正负 step 与越界钳位）。
    norm_start, norm_stop, norm_step = slice(start, end, step).indices(dim_size)
    selected = np.arange(norm_start, norm_stop, norm_step, dtype=np.int64)
    expect_src = list(self_shape)
    expect_src[dim] = int(selected.size)
    if tuple(src_shape) != tuple(expect_src):
        raise LoweringUnsupported(
            f"slice_scatter src 形状 {src_shape} 与期望 {tuple(expect_src)} 不一致")
    x = _operand(b, self_val, "self")
    s = _operand(b, src_val, "src")
    full_span = (selected.size == dim_size
                 and np.array_equal(selected, np.arange(dim_size, dtype=np.int64)))
    if full_span:
        _same_shape_copy(b, s)
        return b.finish()
    if selected.size == 0:
        _same_shape_copy(b, x)
        return b.finish()
    # indices 形状 = src_shape + (rank,)，最后一维是目标张量的多维坐标。
    # 用静态网格生成，写回区域是 dim 维的 selected 索引序列。
    ranges = [selected if j == dim
              else np.arange(int(self_shape[j]), dtype=np.int64)
              for j in range(nd)]
    grids = np.meshgrid(*ranges, indexing="ij")
    idx = np.stack([np.broadcast_to(g, src_shape) for g in grids], axis=-1)
    idx = np.ascontiguousarray(idx.astype(np.int64))
    idx_name = b.const(idx, "sidx", dtype=np.int64)
    b.op("ScatterND", [x, idx_name, s], attrs={"axis": 0})
    return b.finish()


@register("select_scatter.default", "select_scatter")
def _lower_select_scatter(node, weights):
    """select_scatter(self, src, dim, index)：把 self 沿 dim 的单个切片替换成 src。"""
    b = _Builder(node, weights)
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    src_val = _arg(args, node.kwargs, 1, "src")
    dim = int(_arg(args, node.kwargs, 2, "dim"))
    index = int(_arg(args, node.kwargs, 3, "index"))
    self_shape = _arg_shape(self_val, "select_scatter self")
    src_shape = _arg_shape(src_val, "select_scatter src")
    nd = len(self_shape)
    if nd == 0:
        raise LoweringUnsupported("select_scatter 不支持 0 维")
    dim %= nd
    dim_size = int(self_shape[dim])
    if index < 0:
        index += dim_size
    if not (0 <= index < dim_size):
        raise LoweringUnsupported(f"select_scatter index={index} 越界")
    expect_src = list(self_shape[:dim]) + list(self_shape[dim + 1:])
    if tuple(src_shape) != tuple(expect_src):
        raise LoweringUnsupported(
            f"select_scatter src 形状 {src_shape} 与期望 {tuple(expect_src)} 不一致")
    x = _operand(b, self_val, "self")
    s = _operand(b, src_val, "src")
    # src 是被 select 掉 dim 后的切片；indices 的最后一维按 base 秩给坐标。
    base_ranges = [np.arange(int(d), dtype=np.int64) for d in self_shape]
    src_axes = [j for j in range(nd) if j != dim]
    grids = np.meshgrid(*[base_ranges[j] for j in src_axes], indexing="ij")
    cols = []
    ga = 0
    for j in range(nd):
        if j == dim:
            cols.append(np.full(src_shape, index, dtype=np.int64))
        else:
            cols.append(np.broadcast_to(grids[ga], src_shape))
            ga += 1
    idx = np.ascontiguousarray(np.stack(cols, axis=-1).astype(np.int64))
    idx_name = b.const(idx, "sidx", dtype=np.int64)
    b.op("ScatterND", [x, idx_name, s], attrs={"axis": 0})
    return b.finish()


@register("scatter_.value", "scatter.value")
def _lower_scatter_value(node, weights):
    """scatter_(self, dim, index, value) 的单索引切片形态（MoE 分组路由掩码）。

    典型：`zeros_like(scores).scatter_(1, topk_group_idx[:, None], 1.0)`，
    输出与 self 同形；沿 dim 每个切片只有一个 index 位置被写成 value。
    用数值 one-hot 掩码实现：eq = 1 - clip(|idx - arange| * BIG, 0, 1)，
    out = self + (value - self) * eq。标量 value 经 _safe_f16_scalar 钳位，
    避免 -inf 在 mask=0 处产生 inf*0=NaN（Phimoe sparsemixer 的 -inf 掩码）。
    """
    b = _Builder(node, weights)
    args = node.args
    base_val = _arg(args, node.kwargs, 0, "self")
    dim = int(_arg(args, node.kwargs, 1, "dim"))
    idx_val = _arg(args, node.kwargs, 2, "index")
    val = _arg(args, node.kwargs, 3, "value")
    if _is_node(val) or not isinstance(val, (int, float, bool, np.number)):
        raise LoweringUnsupported("scatter value 不是标量")
    base = _operand(b, base_val, "x")
    idx = _operand(b, idx_val, "idx")
    base_shape = _arg_shape(base_val, "scatter self")
    idx_shape = _arg_shape(idx_val, "scatter index")
    rank = len(base_shape)
    if rank == 0 or len(idx_shape) != rank:
        raise LoweringUnsupported("scatter index 与 self 秩不一致")
    dim %= rank
    if any(int(idx_shape[i]) != int(base_shape[i]) for i in range(rank) if i != dim):
        raise LoweringUnsupported("scatter 仅支持非 scatter 维与 self 同形的 index")
    k_len = int(idx_shape[dim])
    if k_len < 1:
        raise LoweringUnsupported("scatter 的 index 在 scatter 维为空")
    dtype = b.out_dtype
    # index 是整数端口，先 Cast 到浮点再做数值比较（输出形状仍是 index 形状）
    idx_f = b._tmp("idxf")
    b.op("Cast", [idx], output=idx_f, attrs={"to": 10 if dtype == "float16" else 1},
         dtype=dtype, shape=tuple(idx_shape))
    rng_shape = [1] * rank
    rng_shape[dim] = int(base_shape[dim])
    rng_arr = np.arange(int(base_shape[dim]), dtype=np.float32).reshape(rng_shape)
    rng = b.const(rng_arr, "rng", dtype=np.float32)
    big = b.const(np.float32(4096.0), "big", dtype=np.float32)
    one = b.const(np.float32(1.0), "one", dtype=np.float32)
    # X31：多索引（index 在 scatter 维长度 K>1）逐切片做 one-hot 再并集。
    # 重复索引写的是同一个标量 value，所以 union 掩码与 scatter 语义一致。
    mask = None
    for k in range(k_len):
        if k_len == 1:
            cur = idx_f
            cur_shape = tuple(idx_shape)
        else:
            cur = b._tmp("idxs")
            sl_shape = list(idx_shape)
            sl_shape[dim] = 1
            _add_slice_op(b, idx_f, [k], [k + 1], [dim], [1], output=cur,
                          shape=tuple(sl_shape))
            cur_shape = tuple(sl_shape)
        a, r = _broadcast_pair(b, cur, cur_shape, rng, tuple(rng_shape), dtype=dtype)
        d = b._tmp("d")
        b.op("Sub", [a, r], output=d, shape=b.out_shape, dtype=dtype)
        ad = b._tmp("absd")
        b.op("Abs", [d], output=ad, shape=b.out_shape, dtype=dtype)
        sc = b._tmp("sc")
        b.op("Mul", [ad, big], output=sc, shape=b.out_shape, dtype=dtype)
        cl = b._tmp("cl")
        b.op("Clip", [sc], output=cl, attrs={"min": 0.0, "max": 1.0}, shape=b.out_shape, dtype=dtype)
        eq = b._tmp("eq")
        b.op("Sub", [one, cl], output=eq, shape=b.out_shape, dtype=dtype)
        if mask is None:
            mask = eq
        else:
            macc = b._tmp("macc")
            b.op("Add", [mask, eq], output=macc, shape=b.out_shape, dtype=dtype)
            mask = macc
    if k_len > 1:
        mcl = b._tmp("mcl")
        b.op("Clip", [mask], output=mcl, attrs={"min": 0.0, "max": 1.0},
             shape=b.out_shape, dtype=dtype)
        mask = mcl
    v = b.const(np.float32(_safe_f16_scalar(val)), "val", dtype=np.float32)
    diff = b._tmp("vdiff")
    b.op("Sub", [v, base], output=diff, shape=b.out_shape, dtype=dtype)
    prod = b._tmp("prod")
    b.op("Mul", [diff, mask], output=prod, shape=b.out_shape, dtype=dtype)
    b.op("Add", [base, prod], output=b.node_name, shape=b.out_shape, dtype=dtype)
    return b.finish()


@register("scatter_.src", "scatter.src")
def _lower_scatter_src(node, weights):
    """scatter_(dim, index, src)：按 index 的逐位置源张量写回（后写覆盖先写）。

    用「one-hot 掩码 + 逐源切片覆盖」实现：对源 dim 上每个位置 j 取
    index[...,j] 与 src[...,j]，构造目标位置 one-hot mask，执行
    ``out = out * (1-mask) + src_j * mask``；后写的 j 会覆盖先前的重复索引，
    与 PyTorch scatter 的确定性语义一致。要求 self/index/src 同形（Reformer
    LSH 的 undo-sort 正好是该形态），源维长度静态且 ≤ 64；整数张量先转浮点
    计算掩码，再 Cast 回 i32。
    """
    b = _Builder(node, weights)
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    dim = int(_arg(args, node.kwargs, 1, "dim"))
    idx_val = _arg(args, node.kwargs, 2, "index")
    src_val = _arg(args, node.kwargs, 3, "src")
    self_shape = _arg_shape(self_val, "scatter src self")
    idx_shape = _arg_shape(idx_val, "scatter src index")
    src_shape = _arg_shape(src_val, "scatter src src")
    if len(self_shape) == 0:
        raise LoweringUnsupported("scatter src 不支持 0 维")
    if tuple(idx_shape) != tuple(self_shape) or tuple(src_shape) != tuple(self_shape):
        raise LoweringUnsupported(
            f"scatter src 暂只支持 self/index/src 同形: self={self_shape} index={idx_shape} src={src_shape}"
        )
    rank = len(self_shape)
    dim %= rank
    s_len = int(self_shape[dim])
    if s_len <= 0:
        raise LoweringUnsupported("scatter src 的 scatter 维为空")
    if s_len > 64:
        raise LoweringUnsupported(f"scatter src 源维长度 {s_len} > 64，暂不展开")
    op_dt = "float32" if b.int_mode else b.out_dtype
    self_x = _operand(b, self_val, "x")
    idx_x = _operand(b, idx_val, "idx")
    src_x = _operand(b, src_val, "src")

    def _to_float(name, dt_name, tag):
        if dt_name in ("float16", "float32"):
            return name
        out = b._tmp(tag)
        b.op("Cast", [name], out, attrs={"to": 10 if op_dt == "float16" else 1},
             dtype=op_dt, shape=tuple(self_shape))
        return out

    self_dt = _dtype_name(getattr(self_val, "meta", {}).get("val"))
    idx_dt = _dtype_name(getattr(idx_val, "meta", {}).get("val"))
    src_dt = _dtype_name(getattr(src_val, "meta", {}).get("val"))
    cur = _to_float(self_x, self_dt, "xf")
    idx_f = _to_float(idx_x, idx_dt, "idxf")
    src_f = _to_float(src_x, src_dt, "srcf")
    rshape = [1] * rank
    rshape[dim] = int(self_shape[dim])
    rng_arr = np.arange(int(self_shape[dim]), dtype=np.float32).reshape(rshape)
    rng = b.const(rng_arr, "rng", dtype=np.float32)
    big = b.const(np.float32(4096.0), "big", dtype=np.float32)
    one = b.const(np.float32(1.0), "one", dtype=np.float32)
    for j in range(s_len):
        sl_shape = list(self_shape)
        sl_shape[dim] = 1
        ij = b._tmp("ij")
        _add_slice_op(b, idx_f, [j], [j + 1], [dim], [1], output=ij,
                      shape=tuple(sl_shape))
        sj = b._tmp("sj")
        _add_slice_op(b, src_f, [j], [j + 1], [dim], [1], output=sj,
                      shape=tuple(sl_shape))
        # 把索引切片显式 Expand 到目标 dim 长度；rng 也 Expand 到完整形状
        ij_shape_full = list(self_shape)
        ij_shape_full[dim] = int(self_shape[dim])
        a = _expand_to(b, ij, tuple(sl_shape), tuple(ij_shape_full), op_dt)
        r = _expand_to(b, rng, tuple(rshape), tuple(ij_shape_full), op_dt)
        d = b._tmp("d")
        b.op("Sub", [a, r], d, shape=tuple(self_shape), dtype=op_dt)
        ad = b._tmp("absd")
        b.op("Abs", [d], ad, shape=tuple(self_shape), dtype=op_dt)
        sc = b._tmp("sc")
        b.op("Mul", [ad, big], sc, shape=tuple(self_shape), dtype=op_dt)
        cl = b._tmp("cl")
        b.op("Clip", [sc], cl, attrs={"min": 0.0, "max": 1.0},
             shape=tuple(self_shape), dtype=op_dt)
        mask = b._tmp("mask")
        b.op("Sub", [one, cl], mask, shape=tuple(self_shape), dtype=op_dt)
        keep = b._tmp("keep")
        b.op("Sub", [one, mask], keep, shape=tuple(self_shape), dtype=op_dt)
        o1 = b._tmp("o1")
        b.op("Mul", [cur, keep], o1, shape=tuple(self_shape), dtype=op_dt)
        s_exp = _expand_to(b, sj, tuple(sl_shape), tuple(self_shape), op_dt)
        term = b._tmp("term")
        b.op("Mul", [s_exp, mask], term, shape=tuple(self_shape), dtype=op_dt)
        nxt = b._tmp("nxt")
        b.op("Add", [o1, term], nxt, shape=tuple(self_shape), dtype=op_dt)
        cur = nxt
    if b.int_mode:
        b.op("Cast", [cur], output=b.node_name, attrs={"to": 6},
             dtype="int32", shape=tuple(self_shape))
    else:
        b.op("Identity", [cur], output=b.node_name, shape=tuple(self_shape))
    return b.finish()


def _x53_arg_dtype(v) -> str:
    return _dtype_name(getattr(v, "meta", {}).get("val"))


def _x53_cast(b: _Builder, x: str, shape, dt_from: str, dt_to: str, tag: str) -> str:
    """"X53：按目标 dtype 发 Cast；float64/bf16 落到 float32，整数统一走 int32。"""
    if dt_from == dt_to:
        return x
    to = {"float32": 1, "float16": 10, "int32": 6, "int64": 6, "int16": 6,
          "int8": 6, "uint8": 6, "bool": 6}.get(dt_to, 1)
    out = b._tmp(tag)
    b.op("Cast", [x], out, attrs={"to": to}, dtype=dt_to, shape=tuple(shape))
    return out


def _x53_float_operand(b: _Builder, name: str, v, shape, tag: str) -> str:
    """X53：把整数/低精度输入转到当前浮点运算 dtype（i32 模式统一 fp32）。"""
    op_dt = "float32" if b.int_mode else b.out_dtype
    dt = _x53_arg_dtype(v)
    return _x53_cast(b, name, shape, dt, op_dt, tag)


def _x53_onehot_axis(b: _Builder, idx_f: str, idx_shape, axis: int, dim_len: int,
                     out_shape, dtype: str, tag: str) -> str:
    """X53：数值 one-hot 掩码，形状 out_shape。

    idx_f 只有 axis 维可为 1（其他维是目标维度或维度 1），与 arange(dim_len)
    显式广播后按 ``1 - clip(|idx - rng| * 4096, 0, 1)`` 得到 0/1 掩码。
    不用循环，任意静态序列长度都只需常数个 IR op。
    """
    rank = len(out_shape)
    ishape = tuple(idx_shape)
    if len(ishape) == 1 and rank > 1:
        if int(ishape[0]) == 1:
            idx = _reshape_to(b, idx_f, (1,) * rank, tag + "ir", dtype=dtype)
            ishape = (1,) * rank
        elif rank == 2 and axis == 1:
            idx = _reshape_to(b, idx_f, (int(ishape[0]), 1), tag + "ir", dtype=dtype)
            ishape = (int(ishape[0]), 1)
        else:
            raise LoweringUnsupported(f"{tag}: 1D 索引形状 {ishape} 不能对齐秩 {rank}")
    elif len(ishape) == rank:
        idx = idx_f
    else:
        raise LoweringUnsupported(f"{tag}: 索引形状 {ishape} 与输出秩 {rank} 不兼容")
    rshape = [1] * rank
    rshape[axis] = int(dim_len)
    rng_arr = np.arange(int(dim_len), dtype=np.float32).reshape(rshape)
    rng = b.const(rng_arr, tag + "rng", dtype=np.float32)
    bshape = tuple(np.broadcast_shapes(ishape, tuple(rshape)))
    # 显式 Expand 到广播形状，避免 numel==1 时依赖 IR 隐式广播
    a = _expand_to(b, idx, ishape, bshape, dtype, tag + "ia")
    r = _expand_to(b, rng, tuple(rshape), bshape, dtype, tag + "ra")
    big = b.const(np.float32(4096.0), tag + "big", dtype=np.float32)
    one = b.const(np.float32(1.0), tag + "one", dtype=np.float32)
    d = b._tmp(tag + "d")
    b.op("Sub", [a, r], d, shape=bshape, dtype=dtype)
    ad = b._tmp(tag + "ad")
    b.op("Abs", [d], ad, shape=bshape, dtype=dtype)
    sc = b._tmp(tag + "sc")
    b.op("Mul", [ad, big], sc, shape=bshape, dtype=dtype)
    cl = b._tmp(tag + "cl")
    b.op("Clip", [sc], cl, attrs={"min": 0.0, "max": 1.0}, shape=bshape, dtype=dtype)
    eq = b._tmp(tag + "eq")
    b.op("Sub", [one, cl], eq, shape=bshape, dtype=dtype)
    if bshape != tuple(out_shape):
        eq = _expand_to(b, eq, bshape, out_shape, dtype, tag + "me")
    return eq


def _x53_index_add_core(b: _Builder, self_x: str, self_shape, dim: int,
                        idx_val, src_x: str, src_val, out_shape, tag: str,
                        alpha: float = 1.0):
    """X53：index_add 核心 = one-hot 矩阵 [K,N] × 源张量展平 [K,R] → [N,R]。

    把 dim 挪到最前，其余维合并成 R；对任意静态 K 只用一次 MatMul，
    不按 K 展开循环（MoE 的 token 数可能上千）。返回 (贡献结果名, shape)。
    """
    op_dt = "float32" if b.int_mode else b.out_dtype
    idx_shape = _arg_shape(idx_val, "index_add index")
    if len(idx_shape) != 1:
        raise LoweringUnsupported(f"index_add index 仅支持 1D: {idx_shape}")
    k_len = int(idx_shape[0])
    if k_len < 0:
        raise LoweringUnsupported("index_add index 长度为负")
    src_shape = _arg_shape(src_val, "index_add source")
    if len(src_shape) != len(self_shape):
        raise LoweringUnsupported("index_add source 与 self 秩不一致")
    for i in range(len(self_shape)):
        if i == dim:
            if int(src_shape[i]) != k_len:
                raise LoweringUnsupported(
                    f"index_add source 在 dim={dim} 长度 {src_shape[i]} != index 长度 {k_len}")
        elif int(src_shape[i]) != int(self_shape[i]):
            raise LoweringUnsupported("index_add source 非 dim 维与 self 不一致")
    s_dim = int(self_shape[dim])
    rank = len(self_shape)
    rest = [i for i in range(rank) if i != dim]
    perm = [dim] + rest
    rest_shape = tuple(int(self_shape[i]) for i in rest)
    r_size = int(np.prod(rest_shape)) if rest_shape else 1
    # 调用方保证 self_x/src_x 已是 op_dt；这里只转 index
    idx_f = _x53_float_operand(b, _operand(b, idx_val, "index_add index"),
                               idx_val, idx_shape, tag + "idxf")
    if k_len == 0:
        return b._tmp(tag + "zero_contrib"), self_shape
    if alpha != 1.0:
        av = b.const(np.float32(alpha), tag + "alpha", dtype=np.float32)
        sm = b._tmp(tag + "amul")
        b.op("Mul", [src_x, av], sm, shape=tuple(src_shape), dtype=op_dt)
        src_x = sm
    # 源张量转到 [K, R]
    src_perm = _x53_transpose(b, src_x, src_shape, perm, tag + "sp", op_dt)
    src_flat = _reshape_to(b, src_perm, (k_len, r_size), tag + "sf", dtype=op_dt)
    # one-hot 矩阵 [N, K]：w[n, j] = 1 当且仅当 index[j] == n
    # MatMul 收缩 K 维：w[N,K] @ src_flat[K,R] -> [N,R]
    idx_row = _reshape_to(b, idx_f, (1, k_len), tag + "ic", dtype=op_dt)
    w = _x53_onehot_axis(b, idx_row, (1, k_len), 0, s_dim, (s_dim, k_len), op_dt, tag + "oh")
    contrib = b._tmp(tag + "mm")
    b.op("MatMul", [w, src_flat], contrib, shape=(s_dim, r_size), dtype=op_dt)
    contrib = _reshape_to(b, contrib, (s_dim,) + rest_shape, tag + "cr", dtype=op_dt)
    if perm != list(range(rank)):
        inv = [0] * rank
        for i, p in enumerate(perm):
            inv[p] = i
        contrib_t = _x53_transpose(b, contrib, (s_dim,) + rest_shape, inv,
                                   tag + "ct", op_dt)
    else:
        contrib_t = contrib
    return contrib_t, tuple(self_shape)


def _x53_transpose(b: _Builder, x: str, shape, perm, tag: str, dtype: str) -> str:
    perm = list(perm)
    if perm == list(range(len(shape))):
        return x
    oshape = tuple(int(shape[p]) for p in perm)
    out = b._tmp(tag)
    b.op("Transpose", [x], out, attrs={"perm": perm}, shape=oshape, dtype=dtype)
    return out


def _x53_finalize(b: _Builder, cur: str, shape, tag: str):
    """X53：整数模式 Cast 回 i32，否则 Identity 落到节点输出名。"""
    if b.int_mode:
        b.op("Cast", [cur], output=b.node_name, attrs={"to": 6},
             dtype="int32", shape=tuple(shape))
    else:
        b.op("Identity", [cur], output=b.node_name, shape=tuple(shape))
    return b.finish()


@register("index_add_.default", "index_add.default")
def _lower_index_add(node, weights):
    """index_add(self, dim, index[1D], source, alpha=1)：用 one-hot × 源矩阵求和。

    支持任意静态 K（不展开循环），要求 source 与 self 同秩、非 dim 维一致、
    dim 维长度等于 index 长度；任意 dim 通过 Transpose 把 dim 挪到最前。
    """
    b = _Builder(node, weights)
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    dim = int(_arg(args, node.kwargs, 1, "dim"))
    idx_val = _arg(args, node.kwargs, 2, "index")
    src_val = _arg(args, node.kwargs, 3, "source")
    alpha = _arg(args, node.kwargs, 4, "alpha", 1)
    if _is_node(alpha) or not isinstance(alpha, (int, float, np.number)):
        raise LoweringUnsupported("index_add alpha 不是标量")
    self_shape = _arg_shape(self_val, "index_add self")
    if len(self_shape) == 0:
        raise LoweringUnsupported("index_add 不支持 0 维")
    dim %= len(self_shape)
    op_dt = "float32" if b.int_mode else b.out_dtype
    self_x = _x53_float_operand(b, _operand(b, self_val, "self"), self_val,
                                self_shape, "idxadd_xf")
    src_x = _x53_float_operand(b, _operand(b, src_val, "source"), src_val,
                               _arg_shape(src_val, "source"), "idxadd_sf")
    if int(_arg_shape(idx_val, "index_add index")[0]) == 0:
        # K=0：无贡献，直接返回 self
        return _x53_finalize(b, self_x, self_shape, "idxadd")
    contrib, cshape = _x53_index_add_core(b, self_x, self_shape, dim, idx_val, src_x,
                                          src_val, self_shape, "idxadd", float(alpha))
    out = b._tmp("idxadd_out")
    b.op("Add", [self_x, contrib], out, shape=tuple(self_shape), dtype=op_dt)
    return _x53_finalize(b, out, self_shape, "idxadd")


@register("scatter_add_.default", "scatter_add.default")
def _lower_scatter_add(node, weights):
    """scatter_add(self, dim, index, src)：逐 j 取源切片 one-hot 累加。

    要求 index/src 同形、非 dim 维与 self 一致、src 的 dim 维长度 ≤ 256；
    重复索引累加所有项，不覆盖（与 scatter 的覆盖语义区分）。
    源维按 64 一块顺序累加，避免单次展开图过大。
    """
    b = _Builder(node, weights)
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    dim = int(_arg(args, node.kwargs, 1, "dim"))
    idx_val = _arg(args, node.kwargs, 2, "index")
    src_val = _arg(args, node.kwargs, 3, "src")
    self_shape = _arg_shape(self_val, "scatter_add self")
    idx_shape = _arg_shape(idx_val, "scatter_add index")
    src_shape = _arg_shape(src_val, "scatter_add src")
    if len(self_shape) == 0 or len(idx_shape) != len(self_shape) or \
            tuple(src_shape) != tuple(idx_shape):
        raise LoweringUnsupported(
            f"scatter_add 暂只支持 index/src 同形且与 self 同秩: self={self_shape} "
            f"index={idx_shape} src={src_shape}")
    rank = len(self_shape)
    dim %= rank
    for i in range(rank):
        if i != dim and int(idx_shape[i]) != int(self_shape[i]):
            raise LoweringUnsupported("scatter_add 非 scatter 维与 self 不一致")
    s_len = int(idx_shape[dim])
    if s_len <= 0:
        raise LoweringUnsupported("scatter_add 的 src dim 为空")
    if s_len > 256:
        raise LoweringUnsupported(f"scatter_add src dim 长度 {s_len} > 256，暂不展开")
    op_dt = "float32" if b.int_mode else b.out_dtype
    cur = _x53_float_operand(b, _operand(b, self_val, "self"), self_val,
                             self_shape, "sadd_xf")
    idx_x = _operand(b, idx_val, "index")
    idx_f = _x53_float_operand(b, idx_x, idx_val, idx_shape, "sadd_idxf")
    src_f = _x53_float_operand(b, _operand(b, src_val, "src"), src_val,
                               src_shape, "sadd_sf")
    sl_shape = list(idx_shape)
    sl_shape[dim] = 1
    sl_shape = tuple(sl_shape)
    for c0 in range(0, s_len, 64):
        for j in range(c0, min(c0 + 64, s_len)):
            ij = b._tmp("sadd_ij")
            _add_slice_op(b, idx_f, [j], [j + 1], [dim], [1], output=ij, shape=sl_shape)
            sj = b._tmp("sadd_sj")
            _add_slice_op(b, src_f, [j], [j + 1], [dim], [1], output=sj, shape=sl_shape)
            mask = _x53_onehot_axis(b, ij, sl_shape, dim, int(self_shape[dim]),
                                    self_shape, op_dt, f"sadd{j}")
            s_exp = _expand_to(b, sj, sl_shape, self_shape, op_dt, f"sadd{sj}")
            term = b._tmp("sadd_term")
            b.op("Mul", [s_exp, mask], term, shape=tuple(self_shape), dtype=op_dt)
            nxt = b._tmp("sadd_nxt")
            b.op("Add", [cur, term], nxt, shape=tuple(self_shape), dtype=op_dt)
            cur = nxt
    return _x53_finalize(b, cur, self_shape, "sadd")


@register("index_put_.default", "index_put.default")
def _lower_index_put(node, weights):
    """index_put(self, indices, values, accumulate=False)。

    支持 indices 为 1..rank 个 1D 整数张量（等长 K，对应前 len 个轴）：
    - accumulate=True 且单索引：复用 one-hot MatMul 求和（任意 K）；
    - 其余：逐 k 构造多维 one-hot 掩码，覆盖写用 cur*(1-m) + v*m（后写覆盖）。
    """
    b = _Builder(node, weights)
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    indices = _arg(args, node.kwargs, 1, "indices")
    val_val = _arg(args, node.kwargs, 2, "values")
    accumulate = bool(_arg(args, node.kwargs, 3, "accumulate", False))
    self_shape = _arg_shape(self_val, "index_put self")
    rank = len(self_shape)
    if rank == 0:
        raise LoweringUnsupported("index_put 不支持 0 维")
    if not isinstance(indices, (list, tuple)) or len(indices) == 0:
        raise LoweringUnsupported("index_put 仅支持非空 indices 元组")
    if any(not _is_node(iv) for iv in indices):
        raise LoweringUnsupported("index_put indices 仅支持张量节点（不支持 None/slice）")
    if len(indices) > rank:
        raise LoweringUnsupported("index_put indices 数量超过 self 秩")
    idx_shapes = [_arg_shape(iv, "index_put index") for iv in indices]
    if any(len(sh) != 1 for sh in idx_shapes):
        raise LoweringUnsupported(f"index_put 仅支持 1D 索引: {idx_shapes}")
    k_len = int(idx_shapes[0][0])
    if any(int(sh[0]) != k_len for sh in idx_shapes[1:]):
        raise LoweringUnsupported(f"index_put 各索引长度不一致: {idx_shapes}")
    op_dt = "float32" if b.int_mode else b.out_dtype
    val_shape = _arg_shape(val_val, "index_put values")
    self_x = _x53_float_operand(b, _operand(b, self_val, "self"), self_val,
                                self_shape, "iput_xf")
    val_x = _x53_float_operand(b, _operand(b, val_val, "values"), val_val,
                               val_shape, "iput_vf")
    if k_len == 0:
        return _x53_finalize(b, self_x, self_shape, "iput")
    naxes = len(indices)
    if accumulate and naxes == 1:
        # 单轴行更新：values 需能摊成 [K, R]（常见 [K, *rest] 或 [K] 广播）
        rest_shape = tuple(int(d) for d in self_shape[1:])
        r_size = int(np.prod(rest_shape)) if rest_shape else 1
        if len(val_shape) == 1 and int(val_shape[0]) == k_len:
            v2 = _reshape_to(b, val_x, (k_len, 1), "iput_v2", dtype=op_dt)
            vflat = _expand_to(b, v2, (k_len, 1), (k_len, r_size), op_dt, "iput_ve")
        elif len(val_shape) == rank and int(val_shape[0]) == k_len:
            for i in range(1, rank):
                if int(val_shape[i]) != int(self_shape[i]):
                    raise LoweringUnsupported("index_put values 非索引维与 self 不一致")
            vflat = _reshape_to(b, val_x, (k_len, r_size), "iput_vf2", dtype=op_dt)
        else:
            raise LoweringUnsupported(
                f"index_put(accumulate=True) values 形状 {val_shape} 不支持")
        idx_f = _x53_float_operand(b, _operand(b, indices[0], "index"), indices[0],
                                   idx_shapes[0], "iput_idxf")
        idx_row = _reshape_to(b, idx_f, (1, k_len), "iput_ir", dtype=op_dt)
        w = _x53_onehot_axis(b, idx_row, (1, k_len), 0, int(self_shape[0]),
                             (int(self_shape[0]), k_len), op_dt, "iput_oh")
        contrib = b._tmp("iput_mm")
        b.op("MatMul", [w, vflat], contrib, shape=(int(self_shape[0]), r_size),
             dtype=op_dt)
        contrib = _reshape_to(b, contrib, tuple(self_shape), "iput_cr", dtype=op_dt)
        out = b._tmp("iput_out")
        b.op("Add", [self_x, contrib], out, shape=tuple(self_shape), dtype=op_dt)
        return _x53_finalize(b, out, self_shape, "iput")
    if k_len > 64:
        raise LoweringUnsupported(f"index_put 逐项展开 K={k_len} > 64")
    # 逐 k 构造 mask
    one_c = b.const(np.float32(1.0), "iput_one", dtype=np.float32)
    idx_fs = []
    for iv, sh in zip(indices, idx_shapes):
        x = _operand(b, iv, "index")
        idx_fs.append(_x53_float_operand(b, x, iv, sh, "iput_if"))
    # values 形状：首维必须为 K；后续维数可少于 self 秩（尾维从 1 广播），
    # 也支持单索引时 [K] 的形式（广播到全部非索引维）。
    if len(val_shape) < 1 or int(val_shape[0]) != k_len:
        raise LoweringUnsupported(
            f"index_put values 形状 {val_shape} 与索引长度 K={k_len} 不匹配")
    val_tail = tuple(int(d) for d in val_shape[1:])
    self_tail = tuple(int(d) for d in self_shape[naxes:])
    if len(val_tail) > len(self_tail):
        raise LoweringUnsupported(
            f"index_put values 尾维 {val_tail} 超过 self 尾维 {self_tail}")
    # 右侧对齐广播：values 尾维逐个匹配 self 尾维（1 或相等）
    for vd, sd in zip(val_tail, self_tail[len(self_tail) - len(val_tail):]):
        if vd != 1 and vd != sd:
            raise LoweringUnsupported(
                f"index_put values 尾维 {val_tail} 不能广播到 self 尾维 {self_tail}")
    single_reshape_scalar = (len(val_shape) == 1)
    for k in range(k_len):
        mask = None
        for ax in range(naxes):
            sh = idx_shapes[ax]
            ik = b._tmp("iput_ik")
            _add_slice_op(b, idx_fs[ax], [k], [k + 1], [0], [1], output=ik,
                          shape=(1,))
            mk = _x53_onehot_axis(b, ik, (1,), ax, int(self_shape[ax]),
                                  self_shape, op_dt, f"iput{ax}_{k}")
            if mask is None:
                mask = mk
            else:
                mm = b._tmp("iput_mul")
                b.op("Mul", [mask, mk], mm, shape=tuple(self_shape), dtype=op_dt)
                mask = mm
        if single_reshape_scalar:
            vk = b._tmp("iput_vk")
            _add_slice_op(b, val_x, [k], [k + 1], [0], [1], output=vk, shape=(1,))
            vk = _reshape_to(b, vk, (1,) * rank, "iput_vkr", dtype=op_dt)
            v_exp = _expand_to(b, vk, (1,) * rank, self_shape, op_dt, "iput_ve")
        else:
            vk_shape = (1,) + val_tail
            vk = b._tmp("iput_vk")
            _add_slice_op(b, val_x, [k], [k + 1], [0], [1], output=vk,
                          shape=vk_shape)
            # 把 values 切片形状 [1, *val_tail] 对齐到 self 的 [1]*naxes + self_tail，
            # 再显式 Expand 到完整 self_shape。
            pad = (1,) * (len(self_tail) - len(val_tail))
            tail_full = pad + val_tail
            aligned_shape = (1,) * naxes + tail_full
            vk_al = vk
            if aligned_shape != vk_shape:
                vk_al = _reshape_to(b, vk, aligned_shape, "iput_var", dtype=op_dt)
            target_shape = (1,) * naxes + self_tail
            v_al = _expand_to(b, vk_al, aligned_shape, target_shape, op_dt, "iput_vae")
            v_exp = _expand_to(b, v_al, target_shape, self_shape, op_dt, "iput_ve")
        term = b._tmp("iput_term")
        b.op("Mul", [v_exp, mask], term, shape=tuple(self_shape), dtype=op_dt)
        if accumulate:
            nxt = b._tmp("iput_add")
            b.op("Add", [self_x, term], nxt, shape=tuple(self_shape), dtype=op_dt)
        else:
            keep = b._tmp("iput_keep")
            b.op("Sub", [one_c, mask], keep, shape=tuple(self_shape), dtype=op_dt)
            o1 = b._tmp("iput_o1")
            b.op("Mul", [self_x, keep], o1, shape=tuple(self_shape), dtype=op_dt)
            nxt = b._tmp("iput_nxt")
            b.op("Add", [o1, term], nxt, shape=tuple(self_shape), dtype=op_dt)
        self_x = nxt
    return _x53_finalize(b, self_x, self_shape, "iput")


@register("masked_scatter_.default", "masked_scatter.default")
def _lower_masked_scatter(node, weights):
    """masked_scatter(self, mask, source)：按行优先顺序把 source 填到 mask 处。

    mask 与 self 同形（或可广播）；把两者展平后按 256 一块做 mask 前缀和，
    块内用上三角常矩阵 MatMul 求 inclusive cumsum，块间用上一块累加总数做
    偏移，得到全局 1-based 序号，再减 1 clip 到 [0,M-1] 后 Gather 展平 source；
    out = self*(1-mask) + gathered*mask。支持任意静态 N（分段只让每块常矩阵
    大小固定为 256×256）。
    """
    b = _Builder(node, weights)
    if b.int_mode:
        raise LoweringUnsupported("masked_scatter 暂不支持整数输出")
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    mask_val = _arg(args, node.kwargs, 1, "mask")
    src_val = _arg(args, node.kwargs, 2, "source")
    self_shape = _arg_shape(self_val, "masked_scatter self")
    if len(self_shape) == 0:
        raise LoweringUnsupported("masked_scatter 不支持 0 维 self")
    mask_shape = _arg_shape(mask_val, "masked_scatter mask")
    src_shape = _arg_shape(src_val, "masked_scatter source")
    n_elems = int(np.prod(self_shape))
    m_elems = int(np.prod(src_shape)) if src_shape else 1
    if n_elems <= 0:
        raise LoweringUnsupported("masked_scatter 展平长度 N 为空")
    if m_elems <= 0:
        raise LoweringUnsupported("masked_scatter source 为空")
    out_dt = b.out_dtype
    self_x = _operand(b, self_val, "self")
    src_x = _operand(b, src_val, "source")
    src_dt = _x53_arg_dtype(src_val)
    if src_dt not in ("float16", "float32"):
        src_x = _x53_cast(b, src_x, src_shape, src_dt, out_dt, "ms_srcf")
    elif src_dt != out_dt:
        src_x = _x53_cast(b, src_x, src_shape, src_dt, out_dt, "ms_srct")
    m = _mask_operand(b, mask_val, "masked_scatter mask")
    rank = len(self_shape)
    if tuple(mask_shape) == tuple(self_shape):
        m_exp = m
    elif mask_shape and int(np.prod(mask_shape)) == 1:
        if len(mask_shape) == 0:
            m_rs = _reshape_to(b, m, (1,) * rank, "ms_mr", dtype=out_dt)
            m_exp = _expand_to(b, m_rs, (1,) * rank, self_shape, out_dt, "ms_me")
        else:
            m_exp = _expand_to(b, m, mask_shape, self_shape, out_dt, "ms_me")
    elif len(mask_shape) == rank:
        m_exp = _expand_to(b, m, mask_shape, self_shape, out_dt, "ms_me")
    else:
        raise LoweringUnsupported(
            f"masked_scatter mask 形状 {mask_shape} 不能广播到 self={self_shape}")
    self_flat = _reshape_to(b, self_x, (n_elems,), "ms_self_flat", dtype=out_dt)
    m_flat = _reshape_to(b, m_exp, (n_elems,), "ms_m_flat", dtype=out_dt)
    src_flat = _reshape_to(b, src_x, (m_elems,), "ms_src_flat", dtype=out_dt)
    one = b.const(np.float32(1.0), "ms_one", dtype=np.float32)
    chunks = []
    offset = None
    for ci, c0 in enumerate(range(0, n_elems, 256)):
        c_len = min(256, n_elems - c0)
        tag = f"ms{ci}"
        sc = b._tmp(tag + "_self")
        _add_slice_op(b, self_flat, [c0], [c0 + c_len], [0], [1], output=sc,
                      shape=(c_len,))
        mc = b._tmp(tag + "_m")
        _add_slice_op(b, m_flat, [c0], [c0 + c_len], [0], [1], output=mc,
                      shape=(c_len,))
        # 块内前缀和：mask 的 inclusive cumsum（256×256 固定上三角矩阵）
        m2 = _reshape_to(b, mc, (1, c_len), tag + "_m2", dtype=out_dt)
        tri_const = np.triu(np.ones((c_len, c_len), dtype=np.float32))
        tri = b.const(tri_const, tag + "_tri", dtype=np.float32)
        cs2 = b._tmp(tag + "_cs2")
        b.op("MatMul", [m2, tri], cs2, shape=(1, c_len), dtype=out_dt)
        cs = _reshape_to(b, cs2, (c_len,), tag + "_cs", dtype=out_dt)
        if offset is not None:
            off_exp = _expand_to(b, offset, (1,), (c_len,), out_dt, tag + "_off")
            cs_g = b._tmp(tag + "_csg")
            b.op("Add", [cs, off_exp], cs_g, shape=(c_len,), dtype=out_dt)
        else:
            cs_g = cs
        rk = b._tmp(tag + "_rk")
        b.op("Sub", [cs_g, one], rk, shape=(c_len,), dtype=out_dt)
        rk_clip = b._tmp(tag + "_rkc")
        b.op("Clip", [rk], rk_clip, attrs={"min": 0.0, "max": float(m_elems - 1)},
             shape=(c_len,), dtype=out_dt)
        rk_i = b._tmp(tag + "_rki")
        b.op("Cast", [rk_clip], rk_i, attrs={"to": 6}, dtype="int32",
             shape=(c_len,))
        gathered = b._tmp(tag + "_gth")
        b.op("Gather", [src_flat, rk_i], gathered, attrs={"axis": 0, "batch_dims": 0},
             shape=(c_len,), dtype=out_dt)
        keep = b._tmp(tag + "_keep")
        b.op("Sub", [one, mc], keep, shape=(c_len,), dtype=out_dt)
        o1 = b._tmp(tag + "_o1")
        b.op("Mul", [sc, keep], o1, shape=(c_len,), dtype=out_dt)
        term = b._tmp(tag + "_term")
        b.op("Mul", [gathered, mc], term, shape=(c_len,), dtype=out_dt)
        oc = b._tmp(tag + "_out")
        b.op("Add", [o1, term], oc, shape=(c_len,), dtype=out_dt)
        chunks.append(oc)
        # 下一块偏移 = 截至当前块的累计 mask 数（当前块最后一个 inclusive 前缀和）
        offset = b._tmp(tag + "_offset")
        _add_slice_op(b, cs_g, [c_len - 1], [c_len], [0], [1], output=offset,
                      shape=(1,))
    if len(chunks) == 1:
        out = chunks[0]
    else:
        out = b._tmp("ms_out")
        b.op("Concat", chunks, out, attrs={"axis": 0}, shape=(n_elems,),
             dtype=out_dt)
    _reshape_to(b, out, self_shape, "ms_final", out=b.node_name, dtype=out_dt)
    return b.finish()


def _x55_full_const(b: _Builder, value: float, shape, dtype: str, tag: str) -> str:
    """X55：生成填满 shape 的标量常量（显式 Reshape + Expand，避免隐式广播）。"""
    c = b.const(np.float32(value), tag, dtype=np.float32)
    rshape = (1,) * len(shape)
    r = _reshape_to(b, c, rshape, tag + "r", dtype=dtype)
    return _expand_to(b, r, rshape, tuple(shape), dtype, tag + "e")


def _x55_axis_mask(b: _Builder, idx_f: str, k_len: int, dim: int, dim_len: int,
                   self_shape, dtype: str, tag: str) -> str:
    """X55：1D 索引沿 dim 的 0/1 目标掩码（重复索引取并集）。"""
    idx_row = _reshape_to(b, idx_f, (1, k_len), tag + "row", dtype=dtype)
    w = _x53_onehot_axis(b, idx_row, (1, k_len), 0, dim_len, (dim_len, k_len),
                         dtype, tag + "oh")
    ones = b.const(np.ones((k_len, 1), dtype=np.float32), tag + "ones",
                   dtype=np.float32)
    s = b._tmp(tag + "sum")
    b.op("MatMul", [w, ones], s, shape=(dim_len, 1), dtype=dtype)
    cl = b._tmp(tag + "clip")
    b.op("Clip", [s], cl, attrs={"min": 0.0, "max": 1.0},
         shape=(dim_len, 1), dtype=dtype)
    rshape = [1] * len(self_shape)
    rshape[dim] = dim_len
    row = _reshape_to(b, cl, tuple(rshape), tag + "rs", dtype=dtype)
    return _expand_to(b, row, tuple(rshape), self_shape, dtype, tag + "exp")


@register("index_fill_.int_Scalar", "index_fill.int_Scalar",
          "index_fill_.int_Tensor", "index_fill.int_Tensor")
def _lower_index_fill(node, weights):
    """index_fill(self, dim, index[1D], value)：沿 dim 用 one-hot 掩码填充。"""
    b = _Builder(node, weights)
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    dim = int(_arg(args, node.kwargs, 1, "dim"))
    idx_val = _arg(args, node.kwargs, 2, "index")
    val_val = _arg(args, node.kwargs, 3, "value")
    self_shape = _arg_shape(self_val, "index_fill self")
    if len(self_shape) == 0:
        raise LoweringUnsupported("index_fill 不支持 0 维")
    idx_shape = _arg_shape(idx_val, "index_fill index")
    if len(idx_shape) != 1:
        raise LoweringUnsupported(f"index_fill 仅支持 1D index: {idx_shape}")
    k_len = int(idx_shape[0])
    rank = len(self_shape)
    dim %= rank
    op_dt = "float32" if b.int_mode else b.out_dtype
    self_x = _x53_float_operand(b, _operand(b, self_val, "self"), self_val,
                                self_shape, "ifill_xf")
    if k_len == 0:
        return _x53_finalize(b, self_x, self_shape, "ifill")
    # value：标量常量 / 图内 0 维标量节点 / lifted 标量参数
    val_scalar = None
    val_node = None
    if _is_node(val_val):
        vn = _lifted_weight_name(val_val, weights)
        arr = weights.get(vn) if vn is not None else None
        if arr is not None and arr.size == 1:
            val_scalar = float(arr.reshape(-1)[0])
        else:
            vsh = _arg_shape(val_val, "index_fill value")
            if (int(np.prod(vsh)) if vsh else 1) != 1:
                raise LoweringUnsupported("index_fill 的 value 不是标量")
            val_node = _x53_float_operand(b, _operand(b, val_val, "value"),
                                          val_val, vsh, "ifill_vf")
            v_r = _reshape_to(b, val_node, (1,) * rank, "ifill_vr", dtype=op_dt)
            val_full = _expand_to(b, v_r, (1,) * rank, self_shape, op_dt, "ifill_ve")
    else:
        if not isinstance(val_val, (int, float, bool, np.number)):
            raise LoweringUnsupported("index_fill 的 value 不是标量")
        val_scalar = float(_safe_f16_scalar(val_val))
    if val_scalar is not None:
        val_full = _x55_full_const(b, val_scalar, self_shape, op_dt, "ifill_v")
    idx_f = _x53_float_operand(b, _operand(b, idx_val, "index"), idx_val,
                               idx_shape, "ifill_idxf")
    mask = _x55_axis_mask(b, idx_f, k_len, dim, int(self_shape[dim]), self_shape,
                          op_dt, "ifill")
    one = _x55_full_const(b, 1.0, self_shape, op_dt, "ifill_one")
    keep = b._tmp("ifill_keep")
    b.op("Sub", [one, mask], keep, shape=tuple(self_shape), dtype=op_dt)
    o1 = b._tmp("ifill_o1")
    b.op("Mul", [self_x, keep], o1, shape=tuple(self_shape), dtype=op_dt)
    term = b._tmp("ifill_term")
    b.op("Mul", [val_full, mask], term, shape=tuple(self_shape), dtype=op_dt)
    out = b._tmp("ifill_out")
    b.op("Add", [o1, term], out, shape=tuple(self_shape), dtype=op_dt)
    return _x53_finalize(b, out, self_shape, "ifill")


@register("index_copy_.default", "index_copy.default")
def _lower_index_copy(node, weights):
    """index_copy(self, dim, index[1D], source)：沿 dim 逐位置覆盖写。

    source 与 self 同秩，非 dim 维一致，dim 维长度等于 index 长度 K。
    逐 j 取 source 的 dim 切片与 one-hot 掩码覆盖，后写覆盖先写；K≤64。
    """
    b = _Builder(node, weights)
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    dim = int(_arg(args, node.kwargs, 1, "dim"))
    idx_val = _arg(args, node.kwargs, 2, "index")
    src_val = _arg(args, node.kwargs, 3, "source")
    self_shape = _arg_shape(self_val, "index_copy self")
    if len(self_shape) == 0:
        raise LoweringUnsupported("index_copy 不支持 0 维")
    idx_shape = _arg_shape(idx_val, "index_copy index")
    src_shape = _arg_shape(src_val, "index_copy source")
    if len(idx_shape) != 1 or len(src_shape) != len(self_shape):
        raise LoweringUnsupported(
            f"index_copy 形状不支持: self={self_shape} index={idx_shape} source={src_shape}")
    rank = len(self_shape)
    dim %= rank
    k_len = int(idx_shape[0])
    if int(src_shape[dim]) != k_len:
        raise LoweringUnsupported(
            f"index_copy source dim={dim} 长度 {src_shape[dim]} != K={k_len}")
    for i in range(rank):
        if i != dim and int(src_shape[i]) != int(self_shape[i]):
            raise LoweringUnsupported("index_copy source 非 dim 维与 self 不一致")
    if k_len > 64:
        raise LoweringUnsupported(f"index_copy K={k_len} > 64")
    op_dt = "float32" if b.int_mode else b.out_dtype
    cur = _x53_float_operand(b, _operand(b, self_val, "self"), self_val,
                             self_shape, "icopy_xf")
    if k_len == 0:
        return _x53_finalize(b, cur, self_shape, "icopy")
    idx_f = _x53_float_operand(b, _operand(b, idx_val, "index"), idx_val,
                               idx_shape, "icopy_idxf")
    src_f = _x53_float_operand(b, _operand(b, src_val, "source"), src_val,
                               src_shape, "icopy_sf")
    sl_shape = list(self_shape)
    sl_shape[dim] = 1
    sl_shape = tuple(sl_shape)
    for j in range(k_len):
        ij = b._tmp("icopy_ij")
        _add_slice_op(b, idx_f, [j], [j + 1], [0], [1], output=ij, shape=(1,))
        mask = _x53_onehot_axis(b, ij, (1,), dim, int(self_shape[dim]),
                                self_shape, op_dt, f"icopy{j}")
        sj = b._tmp("icopy_sj")
        _add_slice_op(b, src_f, [j], [j + 1], [dim], [1], output=sj,
                      shape=sl_shape)
        s_exp = _expand_to(b, sj, sl_shape, self_shape, op_dt, f"icopy_s{j}")
        one = _x55_full_const(b, 1.0, self_shape, op_dt, f"icopy_one{j}")
        keep = b._tmp("icopy_keep")
        b.op("Sub", [one, mask], keep, shape=tuple(self_shape), dtype=op_dt)
        o1 = b._tmp("icopy_o1")
        b.op("Mul", [cur, keep], o1, shape=tuple(self_shape), dtype=op_dt)
        term = b._tmp("icopy_term")
        b.op("Mul", [s_exp, mask], term, shape=tuple(self_shape), dtype=op_dt)
        nxt = b._tmp("icopy_nxt")
        b.op("Add", [o1, term], nxt, shape=tuple(self_shape), dtype=op_dt)
        cur = nxt
    return _x53_finalize(b, cur, self_shape, "icopy")


@register("take.default", "take")
def _lower_take(node, weights):
    """torch.take(self, index)：展平 self 后按 index 形状 Gather，支持负索引。"""
    b = _Builder(node, weights)
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    idx_val = _arg(args, node.kwargs, 1, "index")
    self_shape = _arg_shape(self_val, "take self")
    idx_shape = _arg_shape(idx_val, "take index")
    n_elems = int(np.prod(self_shape)) if self_shape else 1
    m_elems = int(np.prod(idx_shape)) if idx_shape else 1
    if n_elems <= 0 or m_elems <= 0:
        raise LoweringUnsupported(f"take 空输入: self={self_shape} index={idx_shape}")
    op_dt = "float32" if b.int_mode else b.out_dtype
    x = _x53_float_operand(b, _operand(b, self_val, "self"), self_val,
                           self_shape, "take_xf")
    x_flat = _reshape_to(b, x, (n_elems,), "take_xflat", dtype=op_dt)
    idx_f = _x53_float_operand(b, _operand(b, idx_val, "index"), idx_val,
                               idx_shape, "take_idxf")
    # 负索引归一化：idx + (idx < 0) * N，再 clip 到 [0, N-1]
    neg_one = b.const(np.float32(-1.0), "take_neg1", dtype=np.float32)
    neg = b._tmp("take_neg")
    b.op("Mul", [idx_f, neg_one], neg, shape=tuple(idx_shape), dtype=op_dt)
    nmask = b._tmp("take_nmask")
    b.op("Clip", [neg], nmask, attrs={"min": 0.0, "max": 1.0},
         shape=tuple(idx_shape), dtype=op_dt)
    n_c = b.const(np.float32(float(n_elems)), "take_n", dtype=np.float32)
    add_n = b._tmp("take_addn")
    b.op("Mul", [nmask, n_c], add_n, shape=tuple(idx_shape), dtype=op_dt)
    norm = b._tmp("take_norm")
    b.op("Add", [idx_f, add_n], norm, shape=tuple(idx_shape), dtype=op_dt)
    norm_clip = b._tmp("take_nclip")
    b.op("Clip", [norm], norm_clip, attrs={"min": 0.0, "max": float(n_elems - 1)},
         shape=tuple(idx_shape), dtype=op_dt)
    idx_i = b._tmp("take_i32")
    b.op("Cast", [norm_clip], idx_i, attrs={"to": 6}, dtype="int32",
         shape=tuple(idx_shape))
    idx_flat = _reshape_to(b, idx_i, (m_elems,), "take_iflat", dtype="int32")
    g = b._tmp("take_gth")
    b.op("Gather", [x_flat, idx_flat], g, attrs={"axis": 0, "batch_dims": 0},
         shape=(m_elems,), dtype=op_dt)
    gr = _reshape_to(b, g, idx_shape, "take_out", dtype=op_dt)
    return _x53_finalize(b, gr, idx_shape, "take")


@register("scatter_reduce_.two", "scatter_reduce.two",
          "scatter_reduce_.default", "scatter_reduce.default")
def _lower_scatter_reduce(node, weights):
    """scatter_reduce(self, dim, index, src, reduce, include_self=True)。

    支持 sum / mean / amax / amin / prod；index/src 同形且非 scatter 维与 self
    一致。逐源位置 j 构造 one-hot 掩码；include_self=False 时命中位置不参与
    初始 self，未命中位置保留 self（与 PyTorch 语义一致）。源维长度 ≤128。
    """
    b = _Builder(node, weights)
    args = node.args
    self_val = _arg(args, node.kwargs, 0, "self")
    dim = int(_arg(args, node.kwargs, 1, "dim"))
    idx_val = _arg(args, node.kwargs, 2, "index")
    src_val = _arg(args, node.kwargs, 3, "src")
    reduce = str(_arg(args, node.kwargs, 4, "reduce"))
    include_self = bool(_arg(args, node.kwargs, 5, "include_self", True))
    if reduce not in ("sum", "mean", "amax", "amin", "prod"):
        raise LoweringUnsupported(f"scatter_reduce reduce={reduce} 暂不支持")
    self_shape = _arg_shape(self_val, "scatter_reduce self")
    idx_shape = _arg_shape(idx_val, "scatter_reduce index")
    src_shape = _arg_shape(src_val, "scatter_reduce src")
    if len(self_shape) == 0 or len(idx_shape) != len(self_shape) or \
            tuple(src_shape) != tuple(idx_shape):
        raise LoweringUnsupported(
            f"scatter_reduce 仅支持 index/src 同形且与 self 同秩: self={self_shape} "
            f"index={idx_shape} src={src_shape}")
    rank = len(self_shape)
    dim %= rank
    for i in range(rank):
        if i != dim and int(idx_shape[i]) != int(self_shape[i]):
            raise LoweringUnsupported("scatter_reduce 非 scatter 维与 self 不一致")
    s_len = int(idx_shape[dim])
    if s_len <= 0:
        return _x53_finalize(b, _x53_float_operand(
            b, _operand(b, self_val, "self"), self_val, self_shape, "sred_xf"),
            self_shape, "sred")
    if s_len > 128:
        raise LoweringUnsupported(f"scatter_reduce 源维长度 {s_len} > 128")
    op_dt = "float32" if b.int_mode else b.out_dtype
    cur = _x53_float_operand(b, _operand(b, self_val, "self"), self_val,
                             self_shape, "sred_xf")
    idx_f = _x53_float_operand(b, _operand(b, idx_val, "index"), idx_val,
                               idx_shape, "sred_idxf")
    src_f = _x53_float_operand(b, _operand(b, src_val, "src"), src_val,
                               src_shape, "sred_sf")
    sl_shape = list(idx_shape)
    sl_shape[dim] = 1
    sl_shape = tuple(sl_shape)
    one_full = _x55_full_const(b, 1.0, self_shape, op_dt, "sred_one")
    acc_sum = None
    cnt = None
    hit = None
    for j in range(s_len):
        ij = b._tmp("sred_ij")
        _add_slice_op(b, idx_f, [j], [j + 1], [dim], [1], output=ij, shape=sl_shape)
        sj = b._tmp("sred_sj")
        _add_slice_op(b, src_f, [j], [j + 1], [dim], [1], output=sj, shape=sl_shape)
        mask = _x53_onehot_axis(b, ij, sl_shape, dim, int(self_shape[dim]),
                                self_shape, op_dt, f"sred{j}")
        s_exp = _expand_to(b, sj, sl_shape, self_shape, op_dt, f"sred_s{j}")
        if reduce in ("sum", "mean"):
            if acc_sum is None:
                acc_sum = b._tmp("sred_term")
                b.op("Mul", [s_exp, mask], acc_sum, shape=tuple(self_shape),
                     dtype=op_dt)
                cnt = mask
            else:
                term = b._tmp("sred_term")
                b.op("Mul", [s_exp, mask], term, shape=tuple(self_shape), dtype=op_dt)
                nacc = b._tmp("sred_acc")
                b.op("Add", [acc_sum, term], nacc, shape=tuple(self_shape),
                     dtype=op_dt)
                acc_sum = nacc
                ncnt = b._tmp("sred_cnt")
                b.op("Add", [cnt, mask], ncnt, shape=tuple(self_shape), dtype=op_dt)
                cnt = ncnt
        elif reduce in ("amax", "amin"):
            if include_self:
                keep = b._tmp("sred_keep")
                b.op("Sub", [one_full, mask], keep, shape=tuple(self_shape),
                     dtype=op_dt)
                c1 = b._tmp("sred_c1")
                b.op("Mul", [cur, keep], c1, shape=tuple(self_shape), dtype=op_dt)
                c2 = b._tmp("sred_c2")
                b.op("Mul", [s_exp, mask], c2, shape=tuple(self_shape), dtype=op_dt)
                cand = b._tmp("sred_cand")
                b.op("Add", [c1, c2], cand, shape=tuple(self_shape), dtype=op_dt)
                nxt = b._tmp("sred_red")
                b.op("Max" if reduce == "amax" else "Min", [cur, cand], nxt,
                     shape=tuple(self_shape), dtype=op_dt)
                cur = nxt
            else:
                if hit is None:
                    new = mask
                else:
                    k1 = b._tmp("sred_k1")
                    b.op("Sub", [one_full, hit], k1, shape=tuple(self_shape),
                         dtype=op_dt)
                    new = b._tmp("sred_new")
                    b.op("Mul", [mask, k1], new, shape=tuple(self_shape), dtype=op_dt)
                # first = cur*(1-new) + src_exp*new（首次命中替换 self，不把 self 计进去）
                fkeep = b._tmp("sred_fkeep")
                b.op("Sub", [one_full, new], fkeep, shape=tuple(self_shape),
                     dtype=op_dt)
                f1 = b._tmp("sred_f1")
                b.op("Mul", [cur, fkeep], f1, shape=tuple(self_shape), dtype=op_dt)
                f2 = b._tmp("sred_f2")
                b.op("Mul", [s_exp, new], f2, shape=tuple(self_shape), dtype=op_dt)
                first = b._tmp("sred_first")
                b.op("Add", [f1, f2], first, shape=tuple(self_shape), dtype=op_dt)
                mkeep = b._tmp("sred_mkeep")
                b.op("Sub", [one_full, mask], mkeep, shape=tuple(self_shape),
                     dtype=op_dt)
                c1 = b._tmp("sred_c1")
                b.op("Mul", [first, mkeep], c1, shape=tuple(self_shape), dtype=op_dt)
                c2 = b._tmp("sred_c2")
                b.op("Mul", [s_exp, mask], c2, shape=tuple(self_shape), dtype=op_dt)
                cand = b._tmp("sred_cand")
                b.op("Add", [c1, c2], cand, shape=tuple(self_shape), dtype=op_dt)
                nxt = b._tmp("sred_red")
                b.op("Max" if reduce == "amax" else "Min", [first, cand], nxt,
                     shape=tuple(self_shape), dtype=op_dt)
                cur = nxt
                if hit is None:
                    hit = mask
                else:
                    hsum = b._tmp("sred_hsum")
                    b.op("Add", [hit, mask], hsum, shape=tuple(self_shape),
                         dtype=op_dt)
                    hclip = b._tmp("sred_hclip")
                    b.op("Clip", [hsum], hclip, attrs={"min": 0.0, "max": 1.0},
                         shape=tuple(self_shape), dtype=op_dt)
                    hit = hclip
        else:  # prod
            if include_self:
                mkeep = b._tmp("sred_mkeep")
                b.op("Sub", [one_full, mask], mkeep, shape=tuple(self_shape),
                     dtype=op_dt)
                c2 = b._tmp("sred_c2")
                b.op("Mul", [s_exp, mask], c2, shape=tuple(self_shape), dtype=op_dt)
                factor = b._tmp("sred_factor")
                b.op("Add", [mkeep, c2], factor, shape=tuple(self_shape), dtype=op_dt)
                if cur is None:
                    cur = factor
                else:
                    nxt = b._tmp("sred_mul")
                    b.op("Mul", [cur, factor], nxt, shape=tuple(self_shape),
                         dtype=op_dt)
                    cur = nxt
            else:
                if hit is None:
                    new = mask
                else:
                    k1 = b._tmp("sred_k1")
                    b.op("Sub", [one_full, hit], k1, shape=tuple(self_shape),
                         dtype=op_dt)
                    new = b._tmp("sred_new")
                    b.op("Mul", [mask, k1], new, shape=tuple(self_shape), dtype=op_dt)
                fkeep = b._tmp("sred_fkeep")
                b.op("Sub", [one_full, new], fkeep, shape=tuple(self_shape),
                     dtype=op_dt)
                f1 = b._tmp("sred_f1")
                b.op("Mul", [cur, fkeep], f1, shape=tuple(self_shape), dtype=op_dt)
                f2 = b._tmp("sred_f2")
                b.op("Mul", [s_exp, new], f2, shape=tuple(self_shape), dtype=op_dt)
                first = b._tmp("sred_first")
                b.op("Add", [f1, f2], first, shape=tuple(self_shape), dtype=op_dt)
                apply = b._tmp("sred_apply")
                b.op("Sub", [mask, new], apply, shape=tuple(self_shape), dtype=op_dt)
                akeep = b._tmp("sred_akeep")
                b.op("Sub", [one_full, apply], akeep, shape=tuple(self_shape),
                     dtype=op_dt)
                af = b._tmp("sred_af")
                b.op("Mul", [s_exp, apply], af, shape=tuple(self_shape), dtype=op_dt)
                factor = b._tmp("sred_factor")
                b.op("Add", [akeep, af], factor, shape=tuple(self_shape), dtype=op_dt)
                nxt = b._tmp("sred_mul")
                b.op("Mul", [first, factor], nxt, shape=tuple(self_shape), dtype=op_dt)
                cur = nxt
                if hit is None:
                    hit = mask
                else:
                    hsum = b._tmp("sred_hsum")
                    b.op("Add", [hit, mask], hsum, shape=tuple(self_shape), dtype=op_dt)
                    hclip = b._tmp("sred_hclip")
                    b.op("Clip", [hsum], hclip, attrs={"min": 0.0, "max": 1.0},
                         shape=tuple(self_shape), dtype=op_dt)
                    hit = hclip
    if reduce in ("sum", "mean"):
        orig = _x53_float_operand(b, _operand(b, self_val, "self"), self_val,
                                  self_shape, "sred_self")
        if include_self:
            num = b._tmp("sred_num")
            b.op("Add", [orig, acc_sum], num, shape=tuple(self_shape), dtype=op_dt)
            if reduce == "sum":
                out = num
            else:
                den = b._tmp("sred_den")
                b.op("Add", [one_full, cnt], den, shape=tuple(self_shape), dtype=op_dt)
                out = b._tmp("sred_div")
                b.op("Div", [num, den], out, shape=tuple(self_shape), dtype=op_dt)
        else:
            hclip = b._tmp("sred_hit")
            b.op("Clip", [cnt], hclip, attrs={"min": 0.0, "max": 1.0},
                 shape=tuple(self_shape), dtype=op_dt)
            keep = b._tmp("sred_keep")
            b.op("Sub", [one_full, hclip], keep, shape=tuple(self_shape), dtype=op_dt)
            o1 = b._tmp("sred_o1")
            b.op("Mul", [orig, keep], o1, shape=tuple(self_shape), dtype=op_dt)
            if reduce == "sum":
                contrib = acc_sum
            else:
                den = b._tmp("sred_den")
                b.op("Clip", [cnt], den, attrs={"min": 1.0, "max": float(s_len)},
                     shape=tuple(self_shape), dtype=op_dt)
                contrib = b._tmp("sred_div")
                b.op("Div", [acc_sum, den], contrib, shape=tuple(self_shape),
                     dtype=op_dt)
            out = b._tmp("sred_out")
            b.op("Add", [o1, contrib], out, shape=tuple(self_shape), dtype=op_dt)
    else:
        out = cur
    return _x53_finalize(b, out, self_shape, "sred")


@register("masked_fill_.Scalar", "masked_fill_.Tensor", "masked_fill.Scalar", "masked_fill.Tensor")
def _lower_masked_fill(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    m = _mask_operand(b, _arg(args, node.kwargs, 1, "mask"), "masked_fill mask")
    val = _arg(args, node.kwargs, 2, "value")
    if _is_node(val):
        # X46：SEW-D 的 masked_fill 值是 detach_(lift_fresh_copy(标量常量)) 导出的
        # 图内常量节点；从 lifted 权重组里取回标量数值。
        vname = _lifted_weight_name(val, weights)
        arr = weights.get(vname) if vname is not None else None
        if arr is None or arr.size != 1:
            raise LoweringUnsupported("masked_fill 的 value 是张量，暂不展开")
        val = float(arr.reshape(-1)[0])
    if not isinstance(val, (int, float, np.number)):
        raise LoweringUnsupported(f"masked_fill 的 value 不是标量: {type(val).__name__}")
    v = b.const(np.float32(_safe_f16_scalar(val)), "fill", dtype=np.float32)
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


# ---------------------------------------------------------------------------
# X13 批次 A：取整 / 余数 / 统计归约 / argmax / topk / triu
# ---------------------------------------------------------------------------


def _axes_attrs(b: _Builder, dims, keep: bool, what: str) -> dict:
    attrs: dict = {"keepdims": int(bool(keep))}
    if dims is not None:
        dl = _dims(dims, what)
        if dl:
            attrs["axes"] = dl
    return attrs


@register("round.default")
def _lower_round(node, weights):
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b.op("Round", [x])
    return b.finish()


@register("silu_.default", "silu_")
def _lower_silu_inplace(node, weights):
    return _lower_silu(node, weights)


@register("threshold.default", "threshold_")
def _lower_threshold(node, weights):
    """threshold(x, t, v) = x (x > t) / v：数值掩码，不建布尔链。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    thr = _arg(args, node.kwargs, 1, "threshold")
    val = _arg(args, node.kwargs, 2, "value")
    dtype = b.out_dtype
    t = b.const(np.float32(float(thr)), "thr", dtype=np.float32)
    d = b._tmp("d")
    b.op("Sub", [x, t], output=d, dtype=dtype)
    big = b.const(np.float32(_MASK_BIG), "big", dtype=np.float32)
    sc = b._tmp("sc")
    b.op("Mul", [d, big], output=sc, dtype=dtype)
    m = b._tmp("m")
    b.op("Clip", [sc], output=m, attrs={"min": 0.0, "max": 1.0}, dtype=dtype)
    keep = b._tmp("keep")
    b.op("Mul", [x, m], output=keep, dtype=dtype)
    rest = b._tmp("rest")
    b.op("Sub", [b.const(np.float32(1.0), "one", dtype=np.float32), m], output=rest, dtype=dtype)
    dropped = b._tmp("drop")
    v = b.const(np.float32(float(val)), "val", dtype=np.float32)
    b.op("Mul", [rest, v], output=dropped, dtype=dtype)
    b.op("Add", [keep, dropped], output=b.node_name, dtype=dtype)
    return b.finish()


@register("div.Tensor_mode")
def _lower_div_mode(node, weights):
    """div(x, y, rounding_mode="floor") → Floor(Div(x, y))；trunc 暂不展开。"""
    b = _Builder(node, weights)
    args = node.args
    mode = _arg(args, node.kwargs, 2, "rounding_mode")
    mode = None if mode is None else str(mode)
    if mode not in (None, "floor"):
        raise LoweringUnsupported(f"div rounding_mode={mode!r} 暂不展开")
    x_val = _arg(args, node.kwargs, 0, "self")
    y_val = _arg(args, node.kwargs, 1, "other")
    x = _operand(b, x_val, "x")
    if _is_node(y_val):
        y = _operand(b, y_val, "y")
        xs, ys = _arg_shape(x_val, "div x"), _arg_shape(y_val, "div y")
        x, y = _broadcast_pair(b, x, xs, y, ys, b.out_dtype)
    elif isinstance(y_val, (int, float, np.number)):
        # div(x, 2.0, rounding_mode="floor")：y 是标量字面量
        y = b.const(np.float32(float(y_val)), "y", dtype=np.float32)
    else:
        raise LoweringUnsupported(f"div 的 other 不认识: {type(y_val).__name__}")
    d = b._tmp("div")
    b.op("Div", [x, y], output=d)
    if mode is None:
        b.op("Identity", [d], output=b.node_name)
    else:
        b.op("Floor", [d], output=b.node_name)
    return b.finish()


@register("fmod.Scalar", "fmod.Tensor", "remainder.Scalar", "remainder.Tensor")
def _lower_mod_scalar(node, weights):
    """fmod（截断余数）与 remainder（向下取整余数）都落 IR Mod，靠 fmod 属性区分。"""
    key = _op_key(node)
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    other = _arg(args, node.kwargs, 1, "other")
    x = _operand(b, x_val, "x")
    int_mode = bool(b.int_mode) and not _is_node(other)
    if _is_node(other):
        y = _operand(b, other, "other")
        x, y = _broadcast_pair(b, x, _arg_shape(x_val, "x"), y, _arg_shape(other, "other"),
                               b.out_dtype)
    elif int_mode:
        # X43（Canine 字符哈希 `(id * k + pos) % num_hash_buckets`）：整数 remainder
        # 不能把 i32 激活直接喂给浮点常量（vpux Divide/Mul Type::merge 拒）。
        # 整数先 Cast 到浮点算精确 floor 余数（哈希/位置值远小于 2^24），再 Cast 回 i32。
        xf = b._tmp("xf")
        b.op("Cast", [x], output=xf, attrs={"to": 1}, dtype="float32")
        x = xf
        y = b.const(np.float32(float(other)), "mod", dtype=np.float32)
    else:
        y = b.const(np.float32(float(other)), "mod", dtype=np.float32)
    if key.startswith("fmod"):
        if int_mode:
            res = b._tmp("res")
            b.op("Mod", [x, y], output=res, attrs={"fmod": 1}, dtype="float32")
            b.op("Cast", [res], output=node.name, attrs={"to": 6}, dtype="int32")
        else:
            b.op("Mod", [x, y], attrs={"fmod": 1})
        return b.finish()
    # remainder 是向下取整语义（结果的符号跟着除数）：IR Mod 的 fmod=0 在 vpux 上
    # 实测仍按 C 的 fmod 算（负输入出负余数），所以改成 x − floor(x/y)·y。
    shape = tuple(b.out_shape)
    res_dtype = "float32" if int_mode else None
    dv = b._tmp("div")
    b.op("Div", [x, y], output=dv, shape=shape, dtype=res_dtype)
    fl = b._tmp("floor")
    b.op("Floor", [dv], output=fl, shape=shape, dtype=res_dtype)
    ml = b._tmp("mul")
    b.op("Mul", [fl, y], output=ml, shape=shape, dtype=res_dtype)
    if int_mode:
        res = b._tmp("res")
        b.op("Sub", [x, ml], output=res, shape=shape, dtype="float32")
        b.op("Cast", [res], output=node.name, attrs={"to": 6}, dtype="int32")
    else:
        b.op("Sub", [x, ml])
    return b.finish()


@register("clamp.Tensor", "clip.default", "clip.Tensor")
def _lower_clamp_tensor(node, weights):
    """clamp/clip(x, min_t, max_t)：Min(Max(x, lo), hi)，两端显式 Expand。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    xs = _arg_shape(x_val, "clamp x")
    lo = _arg(args, node.kwargs, 1, "min")
    hi = _arg(args, node.kwargs, 2, "max")
    cur = x
    if lo is not None:
        if _is_node(lo):
            lname = _operand(b, lo, "min")
            cur, lname = _broadcast_pair(b, cur, xs, lname, _arg_shape(lo, "clamp min"))
        elif b.int_mode:
            lname = b.const(np.int32(int(lo)), "lo", dtype=np.int32)
        else:
            lname = b.const(np.float32(float(lo)), "lo", dtype=np.float32)
        o = b._tmp("mx")
        b.op("Max", [cur, lname], output=o)
        cur = o
    if hi is not None:
        if _is_node(hi):
            hname = _operand(b, hi, "max")
            cur, hname = _broadcast_pair(b, cur, xs, hname, _arg_shape(hi, "clamp max"))
        elif b.int_mode:
            hname = b.const(np.int32(int(hi)), "hi", dtype=np.int32)
        else:
            hname = b.const(np.float32(float(hi)), "hi", dtype=np.float32)
        o = b._tmp("mn")
        b.op("Min", [cur, hname], output=o)
        cur = o
    b.op("Identity", [cur], output=b.node_name)
    return b.finish()


def _keep_shape(shape, axes) -> tuple:
    """keepdims=1 时的归约结果形状。"""
    out = list(shape)
    for a in axes:
        out[int(a) % len(shape)] = 1
    return tuple(out)


@register("logsumexp.default", "logsumexp")
def _lower_logsumexp(node, weights):
    """logsumexp = log(sum(exp(x − max))) + max：先减最大值，避免 exp 溢出。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    shape = _arg_shape(x_val, "logsumexp x")
    dims = _arg(args, node.kwargs, 1, "dim")
    keep = bool(_arg(args, node.kwargs, 2, "keepdim", False))
    attrs = _axes_attrs(b, dims, True, "logsumexp dim")
    ax = attrs.get("axes") or list(range(len(shape)))
    kshape = _keep_shape(shape, ax)
    mx = b._tmp("mx")
    b.op("ReduceMax", [x], output=mx, attrs=attrs, shape=kshape)
    mxb = _expand_to(b, mx, kshape, shape)
    d = b._tmp("sub")
    b.op("Sub", [x, mxb], output=d, shape=shape)
    e = b._tmp("exp")
    b.op("Exp", [d], output=e, shape=shape)
    s = b._tmp("sum")
    b.op("ReduceSum", [e], output=s, attrs=attrs, shape=kshape)
    l = b._tmp("log")
    b.op("Log", [s], output=l, shape=kshape)
    o = b._tmp("add")
    b.op("Add", [l, mx], output=o, shape=kshape)
    if keep:
        b.op("Identity", [o], output=b.node_name, shape=kshape)
    else:
        b.op("Squeeze", [o], output=b.node_name, attrs={"axes": ax})
    return b.finish()


def _lower_var_std(node, weights, sqrt: bool) -> LoweredNode:
    """var = E[x²] − E[x]²（再乘 n/(n−c) 做无偏修正）；std 再开方。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    shape = _arg_shape(x_val, "var x")
    dims = _arg(args, node.kwargs, 1, "dim")
    key = _op_key(node)
    if key.endswith(".correction"):
        correction = _arg(args, node.kwargs, 2, "correction")
        keep = bool(_arg(args, node.kwargs, 3, "keepdim", False))
    else:  # var.dim / std.dim：(self, dim, unbiased=True, keepdim=False)
        unbiased = bool(_arg(args, node.kwargs, 2, "unbiased", True))
        correction = 1.0 if unbiased else 0.0
        keep = bool(_arg(args, node.kwargs, 3, "keepdim", False))
    attrs = _axes_attrs(b, dims, True, "var dim")
    ax = attrs.get("axes") or list(range(len(shape)))
    kshape = _keep_shape(shape, ax)
    n = 1
    for a in ax:
        n *= int(shape[int(a) % len(shape)])
    mean = b._tmp("mean")
    b.op("ReduceMean", [x], output=mean, attrs=attrs, shape=kshape)
    sq = b._tmp("sq")
    b.op("Mul", [x, x], output=sq, shape=shape)
    msq = b._tmp("msq")
    b.op("ReduceMean", [sq], output=msq, attrs=attrs, shape=kshape)
    m2 = b._tmp("m2")
    b.op("Mul", [mean, mean], output=m2, shape=kshape)
    v = b._tmp("var")
    b.op("Sub", [msq, m2], output=v, shape=kshape)
    c = 0.0 if correction is None else float(correction)
    if c:
        if n <= c:
            raise LoweringUnsupported(f"var correction={c} 不小于样本数 {n}")
        k = b.const(np.float32(n / (n - c)), "corr", dtype=np.float32)
        vv = b._tmp("varc")
        b.op("Mul", [v, k], output=vv, shape=kshape)
        v = vv
    if sqrt:
        s = b._tmp("std")
        b.op("Sqrt", [v], output=s, shape=kshape)
        v = s
    if keep:
        b.op("Identity", [v], output=b.node_name, shape=kshape)
    else:
        b.op("Squeeze", [v], output=b.node_name, attrs={"axes": ax})
    return b.finish()


@register("var.dim", "var.correction")
def _lower_var(node, weights):
    return _lower_var_std(node, weights, sqrt=False)


@register("std.dim", "std.correction")
def _lower_std(node, weights):
    return _lower_var_std(node, weights, sqrt=True)


@register("prod.dim_int")
def _lower_prod_dim(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    dims = _arg(args, node.kwargs, 1, "dim")
    keep = bool(_arg(args, node.kwargs, 2, "keepdim", False))
    b.op("ReduceProd", [x], attrs=_axes_attrs(b, dims, keep, "prod dim"))
    return b.finish()


@register("argmax.default", "argmax")
def _lower_argmax(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    dim = _arg(args, node.kwargs, 1, "dim")
    keep = bool(_arg(args, node.kwargs, 2, "keepdim", False))
    if dim is None:
        raise LoweringUnsupported("argmax 不带 dim（全局摊平）暂不展开")
    b.op("ArgMax", [x], attrs={"axis": int(dim), "keepdims": int(keep)})
    return b.finish()


@register("topk.default", "topk")
def _lower_topk(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    k = _arg(args, node.kwargs, 1, "k")
    dim = _arg(args, node.kwargs, 2, "dim", -1)
    largest = bool(_arg(args, node.kwargs, 3, "largest", True))
    srt = bool(_arg(args, node.kwargs, 4, "sorted", True))
    kk = b.const(np.asarray(int(k), dtype=np.int64), "k", dtype=np.int64)
    b.op("TopK", [x, kk], attrs={"axis": int(dim), "largest": int(largest),
                                 "sorted": int(srt)})
    return b.finish()


@register("argsort.default", "argsort")
def _lower_argsort(node, weights):
    """argsort = 全长度 TopK 取 indices（升序用 mode=min，降序用 mode=max）。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "argsort 输入")
    if not in_shape:
        raise LoweringUnsupported("argsort 不支持 0 维输入")
    dim = int(_arg(args, node.kwargs, 1, "dim", -1)) % len(in_shape)
    desc = bool(_arg(args, node.kwargs, 2, "descending", False))
    kk = b.const(np.asarray(int(in_shape[dim]), dtype=np.int64), "k", dtype=np.int64)
    vals = b._tmp("vals")
    attrs = {"axis": dim, "largest": 1 if desc else 0, "sorted": 1}
    b.ops.append(LoweredOp("TopK", [x, kk], [vals, b.node_name], dict(attrs)))
    in_dt = _dtype_name(getattr(x_val, "meta", {}).get("val"))
    b.shapes[vals] = b.out_shape
    b.dtypes[vals] = in_dt if in_dt in ("float32", "float16") else "float32"
    b.shapes[b.node_name] = b.out_shape
    b.dtypes[b.node_name] = "int32"
    return b.finish()


@register("sort.default", "sort.stable")
def _lower_sort(node, weights):
    """sort 的 values 输出走全长度 TopK；indices 由下游 getitem 分支取第二输出。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "sort 输入")
    if not in_shape:
        raise LoweringUnsupported("sort 不支持 0 维输入")
    dim = int(_arg(args, node.kwargs, 1, "dim", -1)) % len(in_shape)
    desc = bool(_arg(args, node.kwargs, 2, "descending", False))
    kk = b.const(np.asarray(int(in_shape[dim]), dtype=np.int64), "k", dtype=np.int64)
    b.op("TopK", [x, kk], attrs={"axis": dim, "largest": 1 if desc else 0, "sorted": 1})
    return b.finish()


@register("triu.default", "tril.default")
def _lower_triu(node, weights):
    key = _op_key(node)
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    diag = _arg(args, node.kwargs, 1, "diagonal", 0)
    k = b.const(np.asarray(int(diag), dtype=np.int64), "k", dtype=np.int64)
    b.op("Trilu", [x, k], attrs={"upper": 1 if key.startswith("triu") else 0})
    return b.finish()


# ---------------------------------------------------------------------------
# X13 批次 B：形状族（flip/roll/repeat/repeat_interleave/unbind/pixel_shuffle/
# unfold）、conv1d、上采样变体、非零 pad 模式
# ---------------------------------------------------------------------------


def _reshape_to(b: _Builder, x: str, shape, tag: str = "rs", out: str | None = None,
                dtype: str | None = None) -> str:
    """发一次显式 Reshape（静态目标形状，pattern 是常量）。"""
    pat = b.const(np.asarray(list(shape), dtype=np.int64), tag, dtype=np.int64)
    o = out or b._tmp("rs")
    b.op("Reshape", [x, pat], o, shape=tuple(shape), dtype=dtype)
    return o


def _gather_index(b: _Builder, x: str, axis: int, idx: np.ndarray, tag: str = "gidx",
                  shape=None) -> str:
    """沿 axis 按常量索引表做一次 Gather（flip/roll/pad 模式都用它）。"""
    i = b.const(np.asarray(idx, dtype=np.int32), tag, dtype=np.int32)
    o = b._tmp("gth")
    b.op("Gather", [x, i], o, attrs={"axis": int(axis), "batch_dims": 0}, shape=shape)
    return o


@register("flip.default", "flip")
def _lower_flip(node, weights):
    """flip = 沿每个 dim 用倒序索引做 Gather（vpux 没有 Reverse 层）。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    shape = _arg_shape(x_val, "flip 输入")
    dims = _dims(_arg(args, node.kwargs, 1, "dims"), "flip dims")
    cur, cur_shape = x, list(shape)
    for d in dims:
        d %= len(shape)
        rev = np.arange(int(shape[d]) - 1, -1, -1, dtype=np.int32)
        cur = _gather_index(b, cur, d, rev, "rev", tuple(cur_shape))
    b.op("Identity", [cur], output=b.node_name, shape=tuple(shape))
    return b.finish()


@register("roll.default", "roll")
def _lower_roll(node, weights):
    """roll = 沿 dim 切两段再拼：cat(x[..., -n:], x[..., :-n])。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    shape = _arg_shape(x_val, "roll 输入")
    shifts = _arg(args, node.kwargs, 1, "shifts")
    dims = _arg(args, node.kwargs, 2, "dims")
    if not isinstance(shifts, (list, tuple)):
        shifts = [shifts]
        if dims is None:
            dims = [0]
        else:
            dims = [dims]
    if dims is None:
        dims = list(range(len(shape)))
    dims = _dims(dims, "roll dims")
    if len(shifts) != len(dims):
        raise LoweringUnsupported("roll 的 shifts/dims 长度不一致")
    cur, cur_shape = x, list(shape)
    for sh, d in zip(shifts, dims):
        d %= len(shape)
        n = int(sh) % int(shape[d])
        if n == 0:
            continue
        tail = list(cur_shape)
        tail[d] = n
        head = list(cur_shape)
        head[d] = int(shape[d]) - n
        t = _add_slice_op(b, cur, [int(shape[d]) - n], [int(shape[d])], [d], [1],
                          shape=tuple(tail))
        h = _add_slice_op(b, cur, [0], [int(shape[d]) - n], [d], [1], shape=tuple(head))
        cur = b._tmp("cat")
        b.op("Concat", [t, h], cur, attrs={"axis": d}, shape=tuple(cur_shape))
    b.op("Identity", [cur], output=b.node_name, shape=tuple(shape))
    return b.finish()


@register("histc.default", "histc")
def _lower_histc(node, weights):
    """X57：histc 静态输出 `[bins]`，用「分箱号 + one-hot + 轴向 ReduceSum」下沉。

    PyTorch 语义：显式 ``min < max`` 时等宽分箱，
    ``floor((x-min)*bins/(max-min))`` 定箱号，区间外丢弃，最大值夹进最后一箱。
    默认 ``min==max==0`` 会自动取运行时数据 min/max，箱边界不是静态常量，
    这里明确回退并给诊断。
    """
    args = node.args
    b = _Builder(node, weights)
    x_val = _arg(args, node.kwargs, 0, "self")
    bins = int(_arg(args, node.kwargs, 1, "bins", 100))
    lo = float(_arg(args, node.kwargs, 2, "min", 0.0) or 0.0)
    hi = float(_arg(args, node.kwargs, 3, "max", 0.0) or 0.0)
    if bins <= 0:
        raise LoweringUnsupported(f"histc bins={bins} 非法")
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise LoweringUnsupported("histc min/max 必须是有限标量")
    if lo == hi:
        raise LoweringUnsupported(
            f"histc min==max=={lo}：含默认 0/0 自动量程，需按运行时数据求范围，暂不静态展开"
        )
    if lo > hi:
        raise LoweringUnsupported("histc 要求 min <= max")
    x = _operand(b, x_val, "x")
    dtype = b.out_dtype
    shape = _arg_shape(x_val, "histc 输入")
    n = int(np.prod(shape)) if shape else 1
    if n == 0:
        z = b.const(np.zeros(bins, dtype=np.float32), "zeros", dtype=np.float32)
        b.op("Identity", [z], shape=(bins,), dtype=dtype)
        return b.finish()

    flat = _reshape_to(b, x, (n,), "flat", dtype=dtype)
    c_lo = b.const(lo, "lo")
    diff = b._tmp("diff")
    b.op("Sub", [flat, c_lo], diff, shape=(n,), dtype=dtype)
    c_scale = b.const(float(bins) / (hi - lo), "scale")
    scaled = b._tmp("scaled")
    b.op("Mul", [diff, c_scale], scaled, shape=(n,), dtype=dtype)
    fl = b._tmp("floor")
    b.op("Floor", [scaled], fl, shape=(n,), dtype=dtype)
    idx = b._tmp("idx")
    b.op("Clip", [fl], idx, attrs={"min": 0.0, "max": float(bins - 1)},
         shape=(n,), dtype=dtype)

    # 区间内有效掩码：diff >= 0 且 hi - flat >= 0（沿用比较 lowering 的 BIG 夹取法）。
    c_big = b.const(4096.0, "big")
    c_one = b.const(1.0, "one")
    lo_m = b._tmp("lom")
    b.op("Mul", [diff, c_big], lo_m, shape=(n,), dtype=dtype)
    lo_s = b._tmp("los")
    b.op("Add", [lo_m, c_one], lo_s, shape=(n,), dtype=dtype)
    lo_c = b._tmp("loc")
    b.op("Clip", [lo_s], lo_c, attrs={"min": 0.0, "max": 1.0}, shape=(n,), dtype=dtype)
    c_hi = b.const(hi, "hi")
    rev = b._tmp("rev")
    b.op("Sub", [c_hi, flat], rev, shape=(n,), dtype=dtype)
    hi_m = b._tmp("him")
    b.op("Mul", [rev, c_big], hi_m, shape=(n,), dtype=dtype)
    hi_s = b._tmp("his")
    b.op("Add", [hi_m, c_one], hi_s, shape=(n,), dtype=dtype)
    hi_c = b._tmp("hic")
    b.op("Clip", [hi_s], hi_c, attrs={"min": 0.0, "max": 1.0}, shape=(n,), dtype=dtype)
    valid = b._tmp("valid")
    b.op("Mul", [lo_c, hi_c], valid, shape=(n,), dtype=dtype)

    # IR 的 Expand 按 numpy 右对齐广播，先在末尾补一维再扩到 (n, bins)。
    idx_col = _reshape_to(b, idx, (n, 1), "idxcol", dtype=dtype)
    valid_col = _reshape_to(b, valid, (n, 1), "valcol", dtype=dtype)
    idx2 = _expand_to(b, idx_col, (n, 1), (n, bins), dtype=dtype)
    valid2 = _expand_to(b, valid_col, (n, 1), (n, bins), dtype=dtype)
    centers = b.const(np.arange(bins, dtype=np.float32).reshape(1, bins), "centers")
    centers2 = _expand_to(b, centers, (1, bins), (n, bins), dtype=dtype)
    dist = b._tmp("dist")
    b.op("Sub", [idx2, centers2], dist, shape=(n, bins), dtype=dtype)
    adist = b._tmp("adist")
    b.op("Abs", [dist], adist, shape=(n, bins), dtype=dtype)
    oh = b._tmp("oh")
    b.op("Sub", [c_one, adist], oh, shape=(n, bins), dtype=dtype)
    ohc = b._tmp("ohc")
    b.op("Clip", [oh], ohc, attrs={"min": 0.0, "max": 1.0},
         shape=(n, bins), dtype=dtype)
    prod = b._tmp("prod")
    b.op("Mul", [ohc, valid2], prod, shape=(n, bins), dtype=dtype)
    b.op("ReduceSum", [prod], attrs={"axes": [0], "keepdims": 0},
         shape=(bins,), dtype=dtype)
    return b.finish()


@register("repeat_interleave.Tensor")
def _lower_repeat_interleave_tensor(node, weights):
    out_size = _arg(node.args, node.kwargs, 1, "output_size", None)
    if out_size is None:
        raise _dynamic_output_unsupported(
            "repeat_interleave(repeats) 的输出长度等于 repeats 之和，随运行时 repeats 变化"
        )
    raise LoweringUnsupported(
        "repeat_interleave(repeats, output_size=...) 的运行期索引展开暂不实现"
    )


@register("repeat_interleave.self_int", "repeat_interleave.self_Tensor")
def _lower_repeat_interleave(node, weights):
    """repeat_interleave(x, r, dim) = 沿 dim 用 [0,0,1,1,...] 索引 Gather。

    X57：Tensor repeats 若是编译期常量（字面量 lifted 常量 / buffer / 常量链），
    用 `_const_eval_torch` 求出 repeats 并在前端推导静态输出 shape，再展开成
    Gather——绕开 torch.export 对 self_Tensor 输出打的未绑定符号 `u0`。
    repeats 是运行时张量时输出长度随数据变化，给 `dynamic_output_shape` 诊断。
    """
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    shape = _arg_shape(x_val, "repeat_interleave 输入")
    r = _arg(args, node.kwargs, 1, "repeats")
    dim = _arg(args, node.kwargs, 2, "dim")
    out_size_arg = _arg(args, node.kwargs, 3, "output_size", None)
    rep_val = _const_eval_torch(r, weights)
    if rep_val is None:
        if out_size_arg is not None:
            raise LoweringUnsupported(
                "repeat_interleave 的 repeats 是运行时张量；即使给了 output_size，"
                "索引仍依赖运行期 repeats，暂不展开"
            )
        raise _dynamic_output_unsupported(
            "repeat_interleave 的 repeats 是运行时张量，输出长度等于 repeats 之和"
        )

    scalar_rep = None
    rep_arr = None
    if isinstance(rep_val, (int, np.integer)):
        scalar_rep = int(rep_val)
    elif hasattr(rep_val, "detach") and hasattr(rep_val, "cpu"):
        arr = rep_val.detach().cpu().numpy()
        if arr.size == 1 and arr.ndim <= 1:
            # torch.repeat_interleave 把单元素张量（0D 或 [r]）当标量广播
            scalar_rep = int(arr.reshape(-1)[0])
        elif arr.ndim == 1:
            if not np.issubdtype(arr.dtype, np.integer):
                raise LoweringUnsupported(f"repeat_interleave repeats dtype 非整数: {arr.dtype}")
            if np.any(arr < 0):
                raise LoweringUnsupported("repeat_interleave repeats 含负数")
            rep_arr = arr.astype(np.int64, copy=False)
        else:
            raise LoweringUnsupported(f"repeat_interleave repeats 不是标量/1D: shape={arr.shape}")
    else:
        raise LoweringUnsupported(f"repeat_interleave repeats 类型不支持: {type(rep_val).__name__}")
    if scalar_rep is not None and scalar_rep < 0:
        raise LoweringUnsupported("repeat_interleave repeats 含负数")

    if dim is None:
        n = int(np.prod(shape)) if shape else 1
        if scalar_rep is not None:
            idx = np.repeat(np.arange(n, dtype=np.int32), scalar_rep)
        else:
            if len(rep_arr) != n:
                raise LoweringUnsupported(
                    f"repeat_interleave repeats 长度 {len(rep_arr)} != 输入元素数 {n}"
                )
            idx = np.repeat(np.arange(n, dtype=np.int32), rep_arr)
        out_shape = (int(idx.size),)
        if out_shape[0] == 0:
            raise LoweringUnsupported("repeat_interleave 输出长度为 0，NPU 静态图不承载空张量")
        if out_size_arg is not None and int(out_size_arg) != out_shape[0]:
            raise LoweringUnsupported(
                f"repeat_interleave output_size={out_size_arg} 与常量 repeats 推导的 {out_shape[0]} 不一致"
            )
        b = _Builder(node, weights, out_shape=out_shape)
        x = _operand(b, x_val, "x")
        flat = _reshape_to(b, x, (n,), "flat")
        g = _gather_index(b, flat, 0, idx, "rep", out_shape)
        b.op("Identity", [g], output=b.node_name, shape=out_shape)
        return b.finish()

    d = int(dim) % len(shape)
    axis_n = int(shape[d])
    if scalar_rep is not None:
        idx = np.repeat(np.arange(axis_n, dtype=np.int32), scalar_rep)
    else:
        if len(rep_arr) != axis_n:
            raise LoweringUnsupported(
                f"repeat_interleave repeats 长度 {len(rep_arr)} != 输入第 {d} 维 {axis_n}"
            )
        idx = np.repeat(np.arange(axis_n, dtype=np.int32), rep_arr)
    new_shape = list(shape)
    new_shape[d] = int(idx.size)
    out_shape = tuple(new_shape)
    if any(int(s) == 0 for s in out_shape):
        raise LoweringUnsupported("repeat_interleave 输出含 0 维，NPU 静态图不承载空张量")
    if out_size_arg is not None and int(out_size_arg) != out_shape[d]:
        raise LoweringUnsupported(
            f"repeat_interleave output_size={out_size_arg} 与常量 repeats 推导的 {out_shape[d]} 不一致"
        )
    b = _Builder(node, weights, out_shape=out_shape)
    x = _operand(b, x_val, "x")
    g = _gather_index(b, x, d, idx, "rep", out_shape)
    b.op("Identity", [g], output=b.node_name, shape=out_shape)
    return b.finish()


@register("repeat.default", "repeat", "tile.default", "tile")
def _lower_repeat(node, weights):
    """repeat = Tile（重复次数是常量；Tile 已在能力表里）。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    shape = _arg_shape(x_val, "repeat 输入")
    repeats = _dims(_arg(args, node.kwargs, 1, "repeats"), "repeat repeats")
    if len(repeats) < len(shape):
        # torch.repeat 在 repeats 比输入短时左侧补 1（与 numpy.tile 一致）
        repeats = [1] * (len(shape) - len(repeats)) + list(repeats)
    elif len(repeats) > len(shape):
        # repeats 比输入长时输入左侧补一维（GPT-J 的 embed_positions.repeat(1,1,1)）
        shape = (1,) * (len(repeats) - len(shape)) + tuple(shape)
        x = _reshape_to(b, x, shape, "pad")
    rp = b.const(np.asarray(repeats, dtype=np.int64), "reps", dtype=np.int64)
    b.op("Tile", [x, rp], attrs=None,
         shape=tuple(int(s) * int(r) for s, r in zip(shape, repeats)))
    return b.finish()


@register("pixel_shuffle.default", "pixel_shuffle")
def _lower_pixel_shuffle(node, weights):
    """pixel_shuffle：(N, C·r², H, W) → Reshape → Transpose → Reshape。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    shape = _arg_shape(x_val, "pixel_shuffle 输入")
    if len(shape) != 4:
        raise LoweringUnsupported(f"pixel_shuffle 仅支持 4D，收到 {shape}")
    r = int(_arg(args, node.kwargs, 1, "upscale_factor"))
    n, c, h, w = (int(v) for v in shape)
    if c % (r * r):
        raise LoweringUnsupported(f"pixel_shuffle C={c} 不能被 r²={r * r} 整除")
    c2 = c // (r * r)
    mid = _reshape_to(b, x, (n, c2, r, r, h, w), "mid")
    tr = b._tmp("tr")
    b.op("Transpose", [mid], tr, attrs={"perm": [0, 1, 4, 2, 5, 3]},
         shape=(n, c2, h, r, w, r))
    _reshape_to(b, tr, (n, c2, h * r, w * r), "out", out=b.node_name)
    return b.finish()


@register("im2col.default", "im2col")
def _lower_im2col(node, weights):
    """im2col（4D 通用滑窗）：Pad + 按 kernel 偏移滑窗 Slice + Concat + Reshape。

    ``aten.im2col(self, kernel, dilation, padding, stride)`` 输出
    ``[N, C * kH * kW, L]``，通道内按 kernel 行优先展开，``L = out_h * out_w``。
    vpux 没有 im2col 层，这里对每个 kernel 偏移沿 H/W 做带步长 Slice，得到
    ``[N,C,out_h,out_w]``，沿新 kernel 轴拼接后再 flatten。覆盖 MobileViTV2
    等真正的正方形/矩形窗口，不再只限宽度维为 1 的 ConvBERT 形态。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "im2col 输入")
    if len(in_shape) != 4:
        raise LoweringUnsupported(f"im2col 仅支持 4D，收到 {in_shape}")
    n, c, h, w = (int(v) for v in in_shape)
    kernel = [int(v) for v in _arg(args, node.kwargs, 1, "kernel_size")]
    dilation = [int(v) for v in _arg(args, node.kwargs, 2, "dilation", [1, 1])]
    padding = [int(v) for v in _arg(args, node.kwargs, 3, "padding", [0, 0])]
    stride = [int(v) for v in _arg(args, node.kwargs, 4, "stride", [1, 1])]
    if not (len(kernel) == len(dilation) == len(padding) == len(stride) == 2):
        raise LoweringUnsupported("im2col 参数不是 2D 核")
    kh, kw = kernel
    dh, dw = dilation
    ph, pw = padding
    sh, sw = stride
    if min(kh, kw, dh, dw, sh, sw) <= 0 or ph < 0 or pw < 0:
        raise LoweringUnsupported(
            f"im2col 参数非法: kernel={kernel} dilation={dilation} pad={padding} stride={stride}"
        )
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if oh <= 0 or ow <= 0:
        raise LoweringUnsupported(
            f"im2col 输出尺寸非法: input={in_shape} kernel={kernel} pad={padding} stride={stride}"
        )
    cur = x
    if ph or pw:
        pads = [0, 0, ph, pw, 0, 0, ph, pw]
        pc = b.const(np.asarray(pads, dtype=np.int64), "pads", dtype=np.int64)
        fc = b.const(0.0, "fill", dtype=np.float32)
        padded = b._tmp("pad")
        b.op("Pad", [cur, pc, fc], padded,
             attrs={"pads": pads, "mode": "constant", "value": 0.0},
             shape=(n, c, h + 2 * ph, w + 2 * pw))
        cur = padded
    L = oh * ow
    pieces = []
    wpad = w + 2 * pw
    for ki in range(kh):
        h_idx = np.asarray([ki * dh + p * sh for p in range(oh)], dtype=np.int32)
        h_sel = _gather_index(b, cur, 2, h_idx, "hsel", shape=(n, c, oh, wpad))
        for kj in range(kw):
            w_idx = np.asarray([kj * dw + q * sw for q in range(ow)], dtype=np.int32)
            sl = _gather_index(b, h_sel, 3, w_idx, "wsel", shape=(n, c, oh, ow))
            pieces.append(_reshape_to(b, sl, (n, c, L), "col"))
    if len(pieces) == 1:
        _reshape_to(b, pieces[0], (n, c * kh * kw, L), "im2col", out=b.node_name)
        return b.finish()
    ups = []
    for piece in pieces:
        u = b._tmp("uk")
        b.op("Unsqueeze", [piece], u, attrs={"axes": [2]}, shape=(n, c, 1, L))
        ups.append(u)
    stacked = b._tmp("cat")
    b.op("Concat", ups, stacked, attrs={"axis": 2}, shape=(n, c, kh * kw, L))
    _reshape_to(b, stacked, (n, c * kh * kw, L), "im2col", out=b.node_name)
    return b.finish()


@register("col2im.default", "col2im")
def _lower_col2im(node, weights):
    """col2im（im2col 的逆折叠）：按 kernel 偏移把列块铺回输出网格并求和。

    对每个 kernel 位置 (ki,kj) 取 ``col[:, c*kH*kW + ki*kW + kj, :]``（通道步长
    ``kH*kW``），reshape 成 ``[N,C,out_h,out_w]``；用 unsqueeze 插入 size=1 的
    H/W 间隙后 Pad 成 ``[N,C,out_h*sH,out_w*sW]``（等价于在采样点之间插零），
    裁剪到有效网格，再按 ``(ki*dH-pH, kj*dW-pW)`` 平移并 Pad 回 ``[N,C,H,W]``，
    最后逐 kernel 偏移相加。全程只有 Slice/Reshape/Pad/Add，不依赖 ScatterND。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "col2im 输入")
    if len(in_shape) != 3:
        raise LoweringUnsupported(f"col2im 仅支持 3D，收到 {in_shape}")
    n, ck, L = (int(v) for v in in_shape)
    output_size = [int(v) for v in _arg(args, node.kwargs, 1, "output_size")]
    kernel = [int(v) for v in _arg(args, node.kwargs, 2, "kernel_size")]
    dilation = [int(v) for v in _arg(args, node.kwargs, 3, "dilation", [1, 1])]
    padding = [int(v) for v in _arg(args, node.kwargs, 4, "padding", [0, 0])]
    stride = [int(v) for v in _arg(args, node.kwargs, 5, "stride", [1, 1])]
    if len(output_size) != 2 or not (len(kernel) == len(dilation) == len(padding) == len(stride) == 2):
        raise LoweringUnsupported("col2im 参数不是 2D 核/2D 输出")
    H, W = output_size
    kh, kw = kernel
    dh, dw = dilation
    ph, pw = padding
    sh, sw = stride
    if H <= 0 or W <= 0 or min(kh, kw, dh, dw, sh, sw) <= 0 or ph < 0 or pw < 0:
        raise LoweringUnsupported(
            f"col2im 参数非法: output_size={output_size} kernel={kernel} pad={padding} stride={stride}"
        )
    kk = kh * kw
    if ck % kk:
        raise LoweringUnsupported(f"col2im 输入通道 {ck} 不能被 kH*kW={kk} 整除")
    c = ck // kk
    oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if oh <= 0 or ow <= 0 or oh * ow != L:
        raise LoweringUnsupported(
            f"col2im L={L} 与输出网格 {oh}x{ow} 不一致（H={H} W={W}）"
        )
    gh = (oh - 1) * sh + 1
    gw = (ow - 1) * sw + 1
    acc = None
    for ki in range(kh):
        for kj in range(kw):
            k = ki * kw + kj
            sl_ch = b._tmp("ch")
            _add_slice_op(b, x, [k], [ck], [1], [kk], output=sl_ch, shape=(n, c, L))
            plane = _reshape_to(b, sl_ch, (n, c, oh, ow), "grid")
            u1 = b._tmp("u1")
            b.op("Unsqueeze", [plane], u1, attrs={"axes": [3]}, shape=(n, c, oh, 1, ow))
            u2 = b._tmp("u2")
            b.op("Unsqueeze", [u1], u2, attrs={"axes": [-1]}, shape=(n, c, oh, 1, ow, 1))
            if sh > 1 or sw > 1:
                pads = [0, 0, 0, 0, 0, 0, 0, 0, 0, sh - 1, 0, sw - 1]
                pc = b.const(np.asarray(pads, dtype=np.int64), "pads", dtype=np.int64)
                fc = b.const(0.0, "fill", dtype=np.float32)
                padded = b._tmp("pad")
                b.op("Pad", [u2, pc, fc], padded,
                     attrs={"pads": pads, "mode": "constant", "value": 0.0},
                     shape=(n, c, oh, sh, ow, sw))
                wide = _reshape_to(b, padded, (n, c, oh * sh, ow * sw), "wide")
            else:
                wide = _reshape_to(b, u2, (n, c, oh, ow), "wide")
            grid = wide if (gh == oh * sh and gw == ow * sw) else None
            if grid is None:
                grid = b._tmp("crop")
                _add_slice_op(b, wide, [0, 0], [gh, gw], [2, 3], [1, 1],
                              output=grid, shape=(n, c, gh, gw))
            oh0 = ki * dh - ph
            ow0 = kj * dw - pw
            sr0, sc0 = max(0, -oh0), max(0, -ow0)
            sr1 = min(gh, H - oh0)
            sc1 = min(gw, W - ow0)
            if sr1 <= sr0 or sc1 <= sc0:
                continue
            vh, vw = sr1 - sr0, sc1 - sc0
            dr0, dc0 = oh0 + sr0, ow0 + sc0
            if (sr0, sc0, sr1, sc1) == (0, 0, gh, gw):
                part = grid
            else:
                part = b._tmp("part")
                _add_slice_op(b, grid, [sr0, sc0], [sr1, sc1], [2, 3], [1, 1],
                              output=part, shape=(n, c, vh, vw))
            pads = [0, 0, dr0, dc0, 0, 0, H - dr0 - vh, W - dc0 - vw]
            pc = b.const(np.asarray(pads, dtype=np.int64), "pads", dtype=np.int64)
            fc = b.const(0.0, "fill", dtype=np.float32)
            shifted = b._tmp("shift")
            b.op("Pad", [part, pc, fc], shifted,
                 attrs={"pads": pads, "mode": "constant", "value": 0.0},
                 shape=(n, c, H, W))
            if acc is None:
                acc = shifted
            else:
                nxt = b._tmp("acc")
                b.op("Add", [acc, shifted], nxt, shape=(n, c, H, W))
                acc = nxt
    if acc is None:
        v = b.const(np.asarray(0.0, dtype=np.float32), "zero", dtype=np.float32)
        shape = b.const(np.asarray([n, c, H, W], dtype=np.int64), "shape", dtype=np.int64)
        acc = b._tmp("zeroout")
        b.op("Expand", [v, shape], acc, shape=(n, c, H, W))
    b.op("Identity", [acc], output=b.node_name, shape=(n, c, H, W))
    return b.finish()


@register("unfold.default", "unfold")
def _lower_unfold(node, weights):
    """unfold(dim, size, step)：size 次带步长切片 + 末轴 Unsqueeze + Concat。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    shape = _arg_shape(x_val, "unfold 输入")
    dim = int(_arg(args, node.kwargs, 1, "dimension")) % len(shape)
    size = int(_arg(args, node.kwargs, 2, "size"))
    step = int(_arg(args, node.kwargs, 3, "step"))
    if size <= 0 or step <= 0 or size > int(shape[dim]):
        raise LoweringUnsupported(f"unfold size={size} step={step} 与 dim 长度 {shape[dim]} 不符")
    n = (int(shape[dim]) - size) // step + 1
    pieces = []
    for o in range(size):
        sl_shape = list(shape)
        sl_shape[dim] = n
        piece = _add_slice_op(b, x, [o], [o + n * step], [dim], [step], shape=tuple(sl_shape))
        up_shape = list(sl_shape) + [1]
        u = b._tmp("usq")
        b.op("Unsqueeze", [piece], u, attrs={"axes": [-1]}, shape=tuple(up_shape))
        pieces.append(u)
    out_shape = tuple(list(shape[:dim]) + [n] + list(shape[dim + 1:]) + [size])
    if len(pieces) == 1:
        b.op("Identity", [pieces[0]], output=b.node_name, shape=out_shape)
    else:
        b.op("Concat", pieces, attrs={"axis": -1}, shape=out_shape)
    return b.finish()


@register("_weight_norm.default", "_weight_norm")
def _lower_weight_norm(node, weights):
    """静态 weight_norm 参数化折成常量权重（Audio 编码器 pos_conv 使用）。"""
    b = _Builder(node, weights)
    args = node.args
    v = _tensor_node(_arg(args, node.kwargs, 0, "v"), "_weight_norm v")
    g = _tensor_node(_arg(args, node.kwargs, 1, "g"), "_weight_norm g")
    dim = _arg(args, node.kwargs, 2, "dim", 0)
    arr = _weight_norm_array(v, g, dim, weights)
    c = b.const(arr, "wn", dtype=np.float32)
    b.op("Identity", [c], output=b.node_name, shape=tuple(arr.shape), dtype="float32")
    return b.finish()


@register("conv1d.default", "conv1d", "conv1d.padding")
def _lower_conv1d(node, weights):
    """conv1d = im2col + MatMul。

    不走 4D Conv：把 (N,C,L) 补成 (N,C,1,L) 交给 Conv 时，vpux 在 H=1 的
    布局上只算对 batch 0（实测 batch1 全错，误差 ~2.1）。改成 unfold 展开
    感受野再乘权重，全程只有 Pad/Unfold/Reshape/Permute/MatMul/Add。
    X56 起支持字符串 padding（valid/same，same 允许偶有效核非对称补齐）、
    任意 dilation，以及分组/深度卷积与这些形态组合。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    x = _operand(b, x_val, "x")
    in_shape = _arg_shape(x_val, "conv1d 输入")
    if len(in_shape) != 3:
        raise LoweringUnsupported(f"conv1d 输入不是 3D: {in_shape}")
    n, c, length = (int(v) for v in in_shape)
    w = _tensor_node(_arg(args, node.kwargs, 1, "weight"), "conv1d weight")
    w_arr = _lifted_weight_array(w, weights)
    if w_arr is None:
        raise LoweringUnsupported("conv1d 权重不是 lifted parameter/buffer")
    if w_arr.ndim != 3:
        raise LoweringUnsupported(f"conv1d 权重不是 3D: {w_arr.shape}")
    o_ch, c_in, k = (int(v) for v in w_arr.shape)
    st_v = _arg(args, node.kwargs, 3, "stride", 1)
    stride = int(st_v[0]) if isinstance(st_v, (list, tuple)) else int(st_v)
    dil_v = _arg(args, node.kwargs, 5, "dilation", 1)
    dil = int(dil_v[0]) if isinstance(dil_v, (list, tuple)) else int(dil_v)
    pad_v = _arg(args, node.kwargs, 4, "padding", 0)
    if isinstance(pad_v, str):
        if pad_v == "valid":
            pad_b = pad_e = 0
        elif pad_v == "same":
            if stride != 1:
                raise LoweringUnsupported(f"conv1d padding='same' 不支持 stride={stride}")
            total = dil * (k - 1)
            pad_b = total // 2
            pad_e = total - pad_b
        else:
            raise LoweringUnsupported(f"conv1d padding={pad_v!r} 暂不支持")
    else:
        p = int(pad_v[0]) if isinstance(pad_v, (list, tuple)) else int(pad_v)
        pad_b = pad_e = p
    groups = int(_arg(args, node.kwargs, 6, "groups", 1))
    if k <= 0 or stride <= 0 or dil <= 0 or pad_b < 0 or pad_e < 0:
        raise LoweringUnsupported(
            f"conv1d 参数非法: k={k} s={stride} d={dil} pad=({pad_b},{pad_e})")
    if groups < 1 or c_in * groups != c:
        raise LoweringUnsupported(f"conv1d groups 不匹配: C={c} weight={w_arr.shape}")
    depthwise = groups == c and c_in == 1 and o_ch == c
    grouped = groups != 1 and not depthwise
    if grouped:
        if c % groups or o_ch % groups or c_in != c // groups:
            raise LoweringUnsupported(
                f"conv1d 分组卷积仅支持均匀分组: C={c} out={o_ch} c_in={c_in} k={k} groups={groups}"
            )

    xin = x
    if pad_b or pad_e:
        pads = [0, 0, pad_b, 0, 0, pad_e]
        pc = b.const(np.asarray(pads, dtype=np.int64), "pads", dtype=np.int64)
        fc = b.const(0.0, "fill", dtype=np.float32)
        padded = b._tmp("pad")
        b.op("Pad", [xin, pc, fc], padded,
             attrs={"pads": pads, "mode": "constant", "value": 0.0},
             shape=(n, c, length + pad_b + pad_e))
        xin = padded
    lp = length + pad_b + pad_e
    eff_k = dil * (k - 1) + 1
    n_win = (lp - eff_k) // stride + 1
    if n_win <= 0:
        raise LoweringUnsupported(
            f"conv1d 窗口算不出输出长度: L={lp} k_eff={eff_k} s={stride}")
    if tuple(int(v) for v in b.out_shape) != (n, o_ch, n_win):
        raise LoweringUnsupported(
            f"conv1d 导出形状 {tuple(b.out_shape)} 与 {(n, o_ch, n_win)} 不一致")
    if grouped and k == 1:
        # X42：SqueezeBERT 的分组 1x1 卷积（groups=4，weight [out, C/groups, 1]）。
        # 按组切输入通道 → 组内 MatMul → 沿输出通道 Concat，最后加 bias。
        cur_x = xin
        if stride != 1:
            cur_x = _add_slice_op(b, xin, [0], [n_win * stride], [2], [stride],
                                  shape=(n, c, n_win))
        c_per = c // groups
        o_per = o_ch // groups
        pieces = []
        for g in range(groups):
            xs = _add_slice_op(b, cur_x, [g * c_per], [(g + 1) * c_per], [1], [1],
                               shape=(n, c_per, n_win))
            tr = b._tmp("gtr")
            b.op("Transpose", [xs], tr, attrs={"perm": [0, 2, 1]}, shape=(n, n_win, c_per))
            wg = np.ascontiguousarray(w_arr[g * o_per:(g + 1) * o_per, :, 0].T)
            wc = b.const(wg, "gw", dtype=np.float32)
            mm = b._tmp("gmm")
            b.op("MatMul", [tr, wc], mm, shape=(n, n_win, o_per))
            mmt = b._tmp("gmmt")
            b.op("Transpose", [mm], mmt, attrs={"perm": [0, 2, 1]}, shape=(n, o_per, n_win))
            pieces.append(mmt)
        acc = pieces[0] if len(pieces) == 1 else b._tmp("gcat")
        if len(pieces) > 1:
            b.op("Concat", pieces, acc, attrs={"axis": 1}, shape=(n, o_ch, n_win))
        bias = _arg(args, node.kwargs, 2, "bias")
        if bias is not None:
            bn = _tensor_node(bias, "conv1d bias")
            if bn.name not in weights:
                raise LoweringUnsupported("conv1d bias 不是 lifted parameter/buffer")
            bc = b.const(np.asarray(weights[bn.name], dtype=np.float32).reshape(1, o_ch, 1),
                         "bias", dtype=np.float32)
            be = _expand_to(b, bc, (1, o_ch, 1), (n, o_ch, n_win), b.out_dtype)
            hit = b._tmp("bias")
            b.op("Add", [acc, be], hit, shape=(n, o_ch, n_win), dtype=b.out_dtype)
            acc = hit
        b.op("Identity", [acc], output=b.node_name, shape=(n, o_ch, n_win), dtype=b.out_dtype)
        return b.finish()
    if grouped:
        # X46：任意 kernel 的均匀分组 conv1d（wav2vec2 族 pos_conv：C=64, groups=2,
        # c_in=32, k=16）。逐组切输入通道 → 组内 im2col → MatMul → 输出通道 Concat。
        c_per = c // groups
        o_per = o_ch // groups
        pieces = []
        for g in range(groups):
            xs = _add_slice_op(b, xin, [g * c_per], [(g + 1) * c_per], [1], [1],
                               shape=(n, c_per, lp))
            parts = []
            for off in range(k):
                sl = _add_slice_op(b, xs, [off * dil], [off * dil + n_win * stride], [2], [stride],
                                   shape=(n, c_per, n_win))
                u = b._tmp("gusq")
                b.op("Unsqueeze", [sl], u, attrs={"axes": [-1]}, shape=(n, c_per, n_win, 1))
                parts.append(u)
            pat = b._tmp("gpat")
            b.op("Concat", parts, pat, attrs={"axis": -1}, shape=(n, c_per, n_win, k))
            tr = b._tmp("gtr")
            b.op("Transpose", [pat], tr, attrs={"perm": [0, 2, 1, 3]}, shape=(n, n_win, c_per, k))
            col = _reshape_to(b, tr, (n, n_win, c_per * k), "gcol")
            wg = np.ascontiguousarray(w_arr[g * o_per:(g + 1) * o_per].reshape(o_per, c_per * k).T)
            wc = b.const(wg, "gw", dtype=np.float32)
            mm = b._tmp("gmm")
            b.op("MatMul", [col, wc], mm, shape=(n, n_win, o_per))
            mmt = b._tmp("gmmt")
            b.op("Transpose", [mm], mmt, attrs={"perm": [0, 2, 1]}, shape=(n, o_per, n_win))
            pieces.append(mmt)
        acc = pieces[0] if len(pieces) == 1 else b._tmp("gcat")
        if len(pieces) > 1:
            b.op("Concat", pieces, acc, attrs={"axis": 1}, shape=(n, o_ch, n_win))
        bias = _arg(args, node.kwargs, 2, "bias")
        if bias is not None:
            bn = _tensor_node(bias, "conv1d bias")
            if bn.name not in weights:
                raise LoweringUnsupported("conv1d bias 不是 lifted parameter/buffer")
            bc = b.const(np.asarray(weights[bn.name], dtype=np.float32).reshape(1, o_ch, 1),
                         "bias", dtype=np.float32)
            be = _expand_to(b, bc, (1, o_ch, 1), (n, o_ch, n_win), b.out_dtype)
            hit = b._tmp("bias")
            b.op("Add", [acc, be], hit, shape=(n, o_ch, n_win), dtype=b.out_dtype)
            acc = hit
        b.op("Identity", [acc], output=b.node_name, shape=(n, o_ch, n_win), dtype=b.out_dtype)
        return b.finish()
    if groups != 1:
        # X32：depthwise conv1d（groups==C, weight [C,1,k]）直接按 kernel 偏移拆成
        # k 次 Slice + 逐通道权重 Expand/Mul 再累加；避免 im2col 后的分组 MatMul。
        acc = None
        for off in range(k):
            sl_shape = (n, c, n_win)
            piece = _add_slice_op(b, xin, [off * dil], [off * dil + n_win * stride], [2], [stride],
                                  shape=sl_shape)
            wc = b.const(np.asarray(w_arr[:, 0, off], dtype=np.float32).reshape(1, c, 1),
                         "dw", dtype=np.float32)
            we = _expand_to(b, wc, (1, c, 1), sl_shape, b.out_dtype)
            prod = b._tmp("dwprod")
            b.op("Mul", [piece, we], prod, shape=sl_shape, dtype=b.out_dtype)
            if acc is None:
                acc = prod
            else:
                hit = b._tmp("dwacc")
                b.op("Add", [acc, prod], hit, shape=sl_shape, dtype=b.out_dtype)
                acc = hit
        bias = _arg(args, node.kwargs, 2, "bias")
        if bias is not None:
            bn = _tensor_node(bias, "conv1d bias")
            if bn.name not in weights:
                raise LoweringUnsupported("conv1d bias 不是 lifted parameter/buffer")
            bc = b.const(np.asarray(weights[bn.name], dtype=np.float32).reshape(1, c, 1),
                         "bias", dtype=np.float32)
            be = _expand_to(b, bc, (1, c, 1), (n, c, n_win), b.out_dtype)
            hit = b._tmp("bias")
            b.op("Add", [acc, be], hit, shape=(n, c, n_win), dtype=b.out_dtype)
            acc = hit
        b.op("Identity", [acc], output=b.node_name, shape=(n, c, n_win), dtype=b.out_dtype)
        return b.finish()
    # im2col：(N,C,L) → (N,C,n_win,k) → (N,C,k,n_win) → (N, C·k, n_win)
    pieces = []
    for off in range(k):
        sl_shape = (n, c, n_win)
        piece = _add_slice_op(b, xin, [off * dil], [off * dil + n_win * stride], [2], [stride],
                              shape=sl_shape)
        u = b._tmp("usq")
        b.op("Unsqueeze", [piece], u, attrs={"axes": [-1]}, shape=(n, c, n_win, 1))
        pieces.append(u)
    pat = b._tmp("pat")
    b.op("Concat", pieces, pat, attrs={"axis": -1}, shape=(n, c, n_win, k))
    # (N,C,n_win,k) → (N,n_win,C,k) → (N,n_win,C·k)：行是窗口、列是感受野，
    # 这样才和 (C·k, out_ch) 的权重对上（(N,C·k,n_win)@(C·k,out_ch) 维度不成立）。
    tr = b._tmp("tr")
    b.op("Transpose", [pat], tr, attrs={"perm": [0, 2, 1, 3]}, shape=(n, n_win, c, k))
    col = _reshape_to(b, tr, (n, n_win, c * k), "col")
    w2 = np.ascontiguousarray(w_arr.reshape(o_ch, c * k).T)
    wname = b.const(w2, "w2", dtype=np.float32)
    mm = b._tmp("mm")
    b.op("MatMul", [col, wname], mm, shape=(n, n_win, o_ch))
    mm_t = b._tmp("mmt")
    b.op("Transpose", [mm], mm_t, attrs={"perm": [0, 2, 1]}, shape=(n, o_ch, n_win))
    mm = mm_t
    bias = _arg(args, node.kwargs, 2, "bias")
    if bias is not None:
        bn = _tensor_node(bias, "conv1d bias")
        if bn.name not in weights:
            raise LoweringUnsupported("conv1d bias 不是 lifted parameter/buffer")
        bc = b.const(np.asarray(weights[bn.name], dtype=np.float32).reshape(1, o_ch, 1),
                     "bias", dtype=np.float32)
        hit = b._tmp("bias")
        b.op("Add", [mm, bc], hit, shape=(n, o_ch, n_win))
        b.op("Identity", [hit], output=b.node_name)
    else:
        b.op("Identity", [mm], output=b.node_name)
    return b.finish()


@register("upsample_bicubic2d.vec", "upsample_bicubic2d.default", "upsample_bicubic2d")
def _lower_upsample_bicubic(node, weights):
    return _lower_upsample(node, weights, "cubic")


@register("_upsample_nearest_exact2d.vec", "_upsample_nearest_exact2d.default",
          "upsample_nearest_exact2d")
def _lower_upsample_nearest_exact(node, weights):
    return _lower_upsample(node, weights, "nearest-exact")


@register("upsample_nearest1d.vec", "upsample_nearest1d.default", "upsample_nearest1d")
def _lower_upsample_nearest1d(node, weights):
    return _lower_upsample(node, weights, "nearest")


@register("sign.default", "sign")
def _lower_sign(node, weights):
    """sign = clamp(x·BIG, 0, 1) − clamp(−x·BIG, 0, 1)。

    已知边界：|x| < 1/BIG（约 1e-4）时给出的是中间值而不是 ±1；f16 上本来就
    没有比这更细的分辨能力。
    """
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    dtype = b.out_dtype
    big = b.const(np.float32(1e4), "big", dtype=np.float32)
    pos = b._tmp("pos")
    b.op("Mul", [x, big], output=pos, dtype=dtype)
    m1 = b._tmp("m1")
    b.op("Clip", [pos], output=m1, attrs={"min": 0.0, "max": 1.0}, dtype=dtype)
    neg = b._tmp("neg")
    b.op("Mul", [pos, b.const(np.float32(-1.0), "neg1", dtype=np.float32)], output=neg, dtype=dtype)
    m2 = b._tmp("m2")
    b.op("Clip", [neg], output=m2, attrs={"min": 0.0, "max": 1.0}, dtype=dtype)
    b.op("Sub", [m1, m2], output=b.node_name, dtype=dtype)
    return b.finish()


@register("cumsum.default", "cumsum")
def _lower_cumsum(node, weights):
    """cumsum = 目标维挪到最后一维后乘 triu(ones)。

    注意方向：cumsum[j] = Σ_{i≤j} x_i，需要**上三角**权重；用 tril 得到的是
    后缀和（x·L 的第 j 项 = Σ_{i≥j} x_i），X13 首版就栽在这里。
    X35：非最后一维（Zamba2 的 mamba 块对 dim=2/3 求前缀和）先 Transpose 到
    最后一维，MatMul 后再 Transpose 回去。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    _adopt_float_input(b, x, source=x_val)
    shape = _arg_shape(x_val, "cumsum 输入")
    dim = _arg(args, node.kwargs, 1, "dim")
    dim = 0 if dim is None else int(dim) % len(shape)
    n = int(shape[dim])
    mat = np.triu(np.ones((n, n), dtype=np.float32))
    w = b.const(mat, "tri", dtype=np.float32)
    if dim == len(shape) - 1:
        b.op("MatMul", [x, w])
        return b.finish()
    nd = len(shape)
    perm = [i for i in range(nd) if i != dim] + [dim]
    perm_shape = tuple(shape[i] for i in perm)
    xp = b.op("Transpose", [x], output=b._tmp("cumsum_perm"),
              attrs={"perm": perm}, shape=perm_shape, dtype=b.out_dtype)
    mm = b.op("MatMul", [xp, w], output=b._tmp("cumsum_mm"),
              shape=perm_shape, dtype=b.out_dtype)
    inv = [0] * nd
    for i, p in enumerate(perm):
        inv[p] = i
    b.op("Transpose", [mm], attrs={"perm": inv}, shape=tuple(shape),
         dtype=b.out_dtype)
    return b.finish()


def _const_eval_torch(node, weights, _cache=None, _depth: int = 0):
    """X23：把「只依赖常量/权重」的节点在 CPU 上用 torch 真算出来（不落盘）。

    Falcon alibi 的位置/斜率链是纯常量：`ones → arange → pow → cumsum → sub → mul
    → unsqueeze → to(bfloat16) → mul → reshape → to(float32)`。NPU IR 不承载 bf16，
    但这条链按真实 torch 语义（含 bf16 舍入）求值后就是一个 f32 常量，直接内联即可
    逐位对齐 PyTorch。只对「输出/输入涉及 bf16」的节点尝试，求解失败返回 None，
    仍走原 guard 回退（bf16 模型权重/激活不会被静默截断）。
    """
    import torch

    if _cache is None:
        _cache = {}
    if not _is_node(node):
        if hasattr(node, "detach"):
            return node.detach().cpu()
        if isinstance(node, (bool, int, float)):
            return node
        return None
    if node.name in _cache:
        return _cache[node.name]
    if _depth > 48:
        return None
    _cache[node.name] = None  # 防环
    res = None
    try:
        if node.op == "placeholder":
            if node.name in weights:
                arr = np.asarray(weights[node.name])
                res = torch.from_numpy(np.ascontiguousarray(arr))
        elif node.op == "call_function":
            args = []
            ok = True
            for a in node.args:
                if _is_node(a):
                    v = _const_eval_torch(a, weights, _cache, _depth + 1)
                    if v is None:
                        ok = False
                        break
                    args.append(v)
                elif isinstance(a, (list, tuple)):
                    vals = []
                    for item in a:
                        if _is_node(item):
                            v = _const_eval_torch(item, weights, _cache, _depth + 1)
                            if v is None:
                                ok = False
                                break
                            vals.append(v)
                        else:
                            vals.append(item)
                    if not ok:
                        break
                    args.append(type(a)(vals))
                else:
                    args.append(a)
            kwargs = {}
            if ok:
                for k, a in (node.kwargs or {}).items():
                    if _is_node(a):
                        v = _const_eval_torch(a, weights, _cache, _depth + 1)
                        if v is None:
                            ok = False
                            break
                        kwargs[k] = v
                    else:
                        kwargs[k] = a
            if ok and callable(node.target):
                with torch.no_grad():
                    out = node.target(*args, **kwargs)
                if isinstance(out, torch.Tensor):
                    if out.numel() <= 1_000_000:
                        res = out.detach().cpu()
    except Exception:
        res = None
    _cache[node.name] = res
    return res


def _fold_bf16_const_node(node, weights):
    """把涉及 bf16 的纯常量节点折叠成 f32 常量（真实 torch 语义，含 bf16 舍入）。"""
    import torch

    val = node.meta.get("val") if hasattr(node, "meta") else None
    out_dt = _dtype_name(val)
    touch_bf16 = out_dt == "bfloat16"
    if not touch_bf16:
        refs: list = []
        _iter_tensor_nodes(node.args, refs)
        _iter_tensor_nodes(node.kwargs, refs)
        for ref in refs:
            if _dtype_name(ref.meta.get("val") if hasattr(ref, "meta") else None) == "bfloat16":
                touch_bf16 = True
                break
    if not touch_bf16:
        return None
    res = _const_eval_torch(node, weights)
    if res is None:
        return None
    out_shape = _static_shape(val, f"节点 {node.name}")
    arr = np.ascontiguousarray(res.float().numpy().reshape(out_shape))
    wname = f"{node.name}__c0_fold"
    reshaped = arr.reshape(1) if arr.ndim == 0 else arr
    return LoweredNode(
        node=node.name,
        ops=[LoweredOp("Reshape", [wname], [node.name], {"shape": list(out_shape)})],
        shapes={wname: tuple(reshaped.shape), node.name: out_shape},
        dtypes={wname: "float32", node.name: "float32"},
        inline_weights={wname: np.ascontiguousarray(reshaped)},
    )


@register("nan_to_num.default", "nan_to_num", "nan_to_num_.default", "nan_to_num_")
def _lower_nan_to_num(node, weights):
    b = _Builder(node, weights)
    x_val = _arg(node.args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    is_f16 = b.out_dtype == "float16"
    default_max = 65504.0 if is_f16 else 3.4028234663852886e38
    nan_v = _arg(node.args, node.kwargs, 1, "nan", None)
    pos_v = _arg(node.args, node.kwargs, 2, "posinf", None)
    neg_v = _arg(node.args, node.kwargs, 3, "neginf", None)
    for val, label in ((nan_v, "nan"), (pos_v, "posinf"), (neg_v, "neginf")):
        if val is not None and _is_node(val):
            raise LoweringUnsupported(f"nan_to_num {label} 仅支持编译期标量")
    attrs = {
        "nan": 0.0 if nan_v is None else float(nan_v),
        "posinf": default_max if pos_v is None else float(pos_v),
        "neginf": -default_max if neg_v is None else float(neg_v),
    }
    b.op("NanToNum", [x], attrs=attrs)
    return b.finish()


@register("index_reduce.default", "index_reduce",
          "index_reduce_.default", "index_reduce_")
def _lower_index_reduce(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "self")
    dim_raw = _arg(args, node.kwargs, 1, "dim")
    dim = int(dim_raw)
    if dim < 0:
        dim += len(b.out_shape)
    index = _operand(b, _arg(args, node.kwargs, 2, "index"), "index")
    source = _operand(b, _arg(args, node.kwargs, 3, "source"), "source")
    mode = str(_arg(args, node.kwargs, 4, "reduce")).lower()
    if mode not in ("prod", "mean", "amax", "amin"):
        raise LoweringUnsupported(f"index_reduce reduce={mode!r} 不支持")
    include_self = bool(_arg(args, node.kwargs, 5, "include_self", True))
    b.op("IndexReduce", [x, index, source],
         attrs={"dim": dim, "reduce": mode, "include_self": int(include_self)})
    return b.finish()


_GRID_INTERP = {0: "bilinear", 1: "nearest", 2: "bicubic",
                "bilinear": "bilinear", "nearest": "nearest", "bicubic": "bicubic"}
_GRID_PADDING = {0: "zeros", 1: "border", 2: "reflection",
                 "zeros": "zeros", "border": "border", "reflection": "reflection"}


@register("grid_sampler.default", "grid_sampler",
          "grid_sampler_2d.default", "grid_sampler_2d",
          "grid_sampler_3d.default", "grid_sampler_3d")
def _lower_grid_sampler(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "input"), "input")
    grid = _operand(b, _arg(args, node.kwargs, 1, "grid"), "grid")
    interp_raw = _arg(args, node.kwargs, 2, "interpolation_mode", 0)
    pad_raw = _arg(args, node.kwargs, 3, "padding_mode", 0)
    interp = _GRID_INTERP.get(interp_raw)
    pad = _GRID_PADDING.get(pad_raw)
    if interp is None:
        raise LoweringUnsupported(f"grid_sample interpolation_mode={interp_raw!r} 不支持")
    if pad is None:
        raise LoweringUnsupported(f"grid_sample padding_mode={pad_raw!r} 不支持")
    align = bool(_arg(args, node.kwargs, 4, "align_corners", False))
    b.op("GridSample", [x, grid],
         attrs={"interpolation": interp, "padding": pad, "align_corners": int(align)})
    return b.finish()


def lower_aten(node, weight_arrays: dict[str, np.ndarray]) -> LoweredNode:
    """按 ``aten::<op>.<overload>`` 注册表翻译一个 FX 节点。"""
    key = _op_key(node)
    fn = _REGISTRY.get(key)
    if fn is None:
        raise LoweringUnsupported(f"未适配的 ATen 算子 {key}")
    folded = _fold_bf16_const_node(node, weight_arrays)
    if folded is not None:
        return folded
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

# ---- X17：原地变体（`add_` / `relu_` 等）按 out-of-place 语义下沉 ----
#
# 真实模型（torchvision ResNet / MobileNetV3、transformers BERT …）大量用 `out += identity`
# 和 `relu(inplace=True)`，torch.export 原样保留成 `aten.add_.Tensor` / `aten.relu_.default`。
# FX 图是**有序 DAG**：原地节点自身就是「写完之后的值」，更晚的读者引用的也是这个节点，
# 所以把原地改写当成「产出一个新张量、基张量不再变」在按序执行时数值等价
# （更早的读者排在原地节点之前，本来就该读到写前的值）。
# 唯一不成立的情形是「基张量本身是图输出又被原地改写」，那种图在导出阶段就已被
# `partition_exported` 的别名检查挡掉，这里不重复实现。
_INPLACE_ALIASES = {
    "add_.Tensor": "add.Tensor",
    "add_.Scalar": "add.Scalar",
    "sub_.Tensor": "sub.Tensor",
    "sub_.Scalar": "sub.Scalar",
    "mul_.Tensor": "mul.Tensor",
    "mul_.Scalar": "mul.Scalar",
    "div_.Tensor": "div.Tensor",
    "div_.Scalar": "div.Scalar",
    "relu_.default": "relu.default",
    "relu_": "relu.default",
    "sigmoid_.default": "sigmoid.default",
    "tanh_.default": "tanh.default",
    "neg_.default": "neg.default",
    "abs_.default": "abs.default",
    "sqrt_.default": "sqrt.default",
    "rsqrt_.default": "rsqrt.default",
    "clamp_.default": "clamp.default",
    "clamp_.Tensor": "clamp.Tensor",
    "hardtanh_.default": "hardtanh.default",
    "leaky_relu_.default": "leaky_relu.default",
    "pow_.Tensor_Scalar": "pow.Tensor_Scalar",
    "pow_.Tensor_Tensor": "pow.Tensor_Tensor",
    "hardswish_.default": "hardswish.default",
    "hardsigmoid_.default": "hardsigmoid.default",
    "dropout_.default": "dropout.default",
    "feature_dropout_.default": "dropout.default",
}

for _alias, _base in _INPLACE_ALIASES.items():
    if _base in _REGISTRY and _alias not in _REGISTRY:
        _REGISTRY[_alias] = _REGISTRY[_base]

# ---- X18：transformers 的 bool 掩码链（to / new_ones / __and__ / index） ----
# BERT 传显式 padding attention_mask 时，transformers 会拼一条纯 bool 的链：
#   to.device → new_ones → ge → to.dtype_layout → __and__ → index.Tensor → to → __and__ → expand → sdpa
# vpux 建不出布尔链，全部按 0/1 数值承载（与 X8 的数值掩码通道一致）。


def _dst_dtype_name(node) -> str | None:
    kw = dict(getattr(node, "kwargs", {}) or {})
    dt = kw.get("dtype")
    if dt is None and len(getattr(node, "args", ()) or ()) > 1:
        dt = node.args[1]
    return _dtype_name_of(dt) if dt is not None else None


def _dtype_name_of(dt) -> str | None:
    if isinstance(dt, str):
        return None
    name = getattr(dt, "__name__", None)
    if isinstance(name, str) and name.endswith("bool"):
        return "bool"
    text = str(dt)
    for cand in ("float32", "float16", "int64", "int32", "bool"):
        if cand in text:
            return cand
    return None


def _float_cast_to(b) -> int:
    """整图浮点精度对应的 Cast destination_type（10=f16，1=f32）。

    以权重缓冲区的实际 dtype 为准：TorchExportRunner 默认按 f32 编译，
    分区器给的 mask_dtype 可能还是 f16，写死一边就会和常量撞型。
    """
    for arr in b.weight_arrays.values():
        a = np.asarray(arr)
        if a.dtype == np.float16:
            return 10
        if a.dtype in (np.float32, np.float64):
            return 1
    return 1


@register("to.dtype_layout", "to.device", "to.dtype")
def _lower_to_layout(node, weights):
    """`to(dtype=...)` / `to(device=...)`：同 dtype 或 bool 目标一律当恒等拷贝。

    bool 目标在数值掩码模式下就是「0/1 float 不动」，所以直接同 shape Reshape。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    x_float = (getattr(x_val, "meta", {}) or {}).get("npux_float_dtype") in ("float16", "float32")
    _adopt_float_input(b, x, source=x_val)
    src = _dtype_name(x_val.meta.get("val")) if hasattr(x_val, "meta") else None
    dst = _dst_dtype_name(node)
    _int_names = ("int64", "int32", "int16", "int8", "uint8", "long", "int")
    if (dst is None or dst == src) and src in _int_names and b.int_mode:
        # X46：`to(device='cpu', dtype=int64)` 对位置 id 链是纯设备搬运，必须保持
        # i32 端口；之前一律 Cast 成浮点会让下游 `neg+256` 的整数常量撞型。
        _same_shape_copy(b, x)
        return b.finish()
    if dst == "bool" and src in ("float16", "float32"):
        # 浮点张量转 bool 按「非零」语义：`x != 0` 的数值掩码写法。
        # MPT 的 `where(...).to(bool)` 把 0 / finfo.min 变成 False / True，
        # 不能当恒等（否则 -30000 会被 masked_fill 当作扩展系数，整图溢出 NaN）。
        dtype = b.mask_dtype
        zero = b.const(np.float32(0.0), "zero", dtype=np.float32)
        big = b.const(np.float32(_MASK_BIG), "big", dtype=np.float32)
        d = b._tmp("zd")
        b.op("Sub", [x, zero], output=d, dtype=dtype)
        a = b._tmp("absd")
        b.op("Abs", [d], output=a, dtype=dtype)
        sc = b._tmp("sc")
        b.op("Mul", [a, big], output=sc, dtype=dtype)
        b.op("Clip", [sc], output=b.node_name, attrs={"min": 0.0, "max": 1.0}, dtype=dtype)
        return b.finish()
    if dst in (None, "bool") or dst == src or b.mask_mode:
        # bool 目标在数值掩码模式下就是「0/1 不动」。但输入是整数（int64 的
        # attention_mask、int32 索引）时不能只做 Reshape——搬数据层会沿用整数精度，
        # 后面的 Mul/Expand 就和 f16 常量撞型（X18：Multiply f32 vs i32）。
        src_int = src in ("int64", "int32", "int16", "int8", "uint8", "long", "int")
        if (src_int and not x_float) or src is None:
            # Cast 的目标要跟整图精度一致：TorchExportRunner 默认按 f32 编译，
            # 这时写死 f16 会和 f32 常量按 Mul 配型时报 element type 不一致。
            b.op("Cast", [x], attrs={"to": _float_cast_to(b)})
        else:
            _same_shape_copy(b, x)
        return b.finish()
    if (src, dst) in {("float32", "float16"), ("float16", "float32")}:
        b.op("Cast", [x], attrs={"to": 10 if dst == "float16" else 1})
        return b.finish()
    if src == "bool":
        # RoBERTa 的 `ids.ne(pad).to(long)`：布尔在 IR 里就是 0/1 浮点，转整数只是
        # 「换个名字」——整条位置 id 链（cumsum/add/mul）继续在浮点上跑，
        # 真正要当索引时由消费端（embedding）补一次 Convert。
        md = getattr(x_val, "meta", {}).get("npux_mask_dtype") or b.mask_dtype
        if md not in ("float16", "float32"):
            to_type = _float_cast_to(b)
            md = "float16" if to_type == 10 else "float32"
        b.op("Cast", [x], attrs={"to": 10 if md == "float16" else 1}, dtype=md)
        b.node.meta["npux_float_dtype"] = md
        return b.finish()
    ints = {"int8", "int16", "int32", "int64", "uint8", "long", "int"}
    if src in ("float16", "float32") and dst in ints:
        # `.to(int64)`（T5 的相对位置分桶）：真截断一次（Convert→i32 是截断），
        # 再回到浮点继续算——整条 id 链仍然只走浮点端口。
        # vpux 会把 Convert(f32→i32→f32) 整条链优化成恒等（实测 -1.7 原值返回、
        # 后续 +0.5 / ×2 全部按未截断算），所以不能靠 Cast 做截断。改成
        # trunc(x) = x − fmod(x, 1)：两个原生层，负值也朝零截断。
        # X43（LayoutLMv3 注意力掩码 `to_12`）：这条分支实际输出浮点端口，
        # 必须给 meta 打 npux_float_dtype，否则下游 `add_8` 把 +16 当整数常量撞型。
        md = "float16" if _float_cast_to(b) == 10 else "float32"
        b.out_dtype, b.int_mode = md, False
        b.node.meta["npux_float_dtype"] = md
        fone = b.const(np.asarray([1.0], np.float32), "one")
        t = b._tmp("trunc")
        b.op("Mod", [x, fone], output=t, attrs={"auto_broadcast": "numpy", "fmod": 1})
        # 能力表里只有 IR 短名（Sub/Mul），写 "Subtract" 会被判 unsupported 直接回退
        b.op("Sub", [x, t], attrs={"auto_broadcast": "numpy"})
        return b.finish()
        b.op("Cast", [x], output=t, attrs={"to": 6}, dtype="int32")
    if src in ints and dst in ("float16", "float32"):
        b.op("Cast", [x], attrs={"to": 10 if dst == "float16" else 1}, dtype=dst)
        return b.finish()
    if src in ints and dst in ints:
        # 整数之间互转同理：IR 里整数只承载「索引/计数」，位宽换名不影响取值。
        # 但上游可能已经被数值化成浮点（掩码链），这时保持浮点更安全。
        if b.dtypes.get(x) in ("float16", "float32"):
            _same_shape_copy(b, x)
            return b.finish()
        _same_shape_copy(b, x)
        return b.finish()
    raise LoweringUnsupported(f"to {src}->{dst} 暂不展开")


@register("type_as.default")
def _lower_type_as(node, weights):
    """`x.type_as(y)`：把 x 转成 y 的精度。

    RoBERTa 的 mask 链里 `type_as` 的节点 meta 可能记成 int（`ne().int()` 之后接
    `new_ones`/`type_as`），但语义上它就是「0/1 掩码换个精度」。所以这里按**目标
    张量**的 dtype 决定：目标是浮点就 Cast 成那个浮点精度（端口也声明成浮点），
    目标是整数就做恒等拷贝。
    """
    b = _Builder(node, weights)
    x_val = _arg(node.args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    other = _arg(node.args, node.kwargs, 1, "other")
    od = _dtype_name(getattr(other, "meta", {}).get("val"))
    if od in ("int64", "int32", "int16", "int8", "uint8", "long", "int"):
        _same_shape_copy(b, x, source=x_val)
        return b.finish()
    md = od if od in ("float16", "float32") else (
        getattr(x_val, "meta", {}).get("npux_mask_dtype") or b.mask_dtype)
    if md not in ("float16", "float32"):
        to_type = _float_cast_to(b)
        md = "float16" if to_type == 10 else "float32"
    b.op("Cast", [x], attrs={"to": 10 if md == "float16" else 1}, dtype=md)
    b.node.meta["npux_float_dtype"] = md
    return b.finish()


@register("new_ones.default", "new_zeros.default")
def _lower_new_fill(node, weights):
    b = _Builder(node, weights)
    fill = 1.0 if _op_key(node).startswith("new_ones") else 0.0
    return _lower_const_fill(node, weights, fill)


def _peel_true_and(v, weights):
    """`(ones & x)` 这种链里剥出 x（只剥「值可求且全 1」的那一侧）。"""
    if not _is_node(v):
        return None
    key = _op_key(v)
    if key not in ("__and__.Tensor", "__and__", "and.Tensor", "and"):
        return None
    left = _arg(v.args, v.kwargs, 0, "self")
    right = _arg(v.args, v.kwargs, 1, "other")
    lv = _eval_int_const(left, weights)
    rv = _eval_int_const(right, weights)
    if lv is not None and lv.size and np.all(lv == 1):
        return right
    if rv is not None and rv.size and np.all(rv == 1):
        return left
    return None


@register("__and__.Tensor", "and.Tensor")
def _lower_bool_and(node, weights):
    """bool 与 = 0/1 相乘（掩码语义下 True=1、False=0）。"""
    b = _Builder(node, weights)
    a_val = _arg(node.args, node.kwargs, 0, "self")
    c_val = _arg(node.args, node.kwargs, 1, "other")
    # 常量真值直接吃掉：`ones & x` 就是 x。这不只是省一次 Mul——vpux 会把常量
    # 折叠成 f32，跟 f16 的运行时掩码按 Mul 配型时报 element type 不一致（X18）。
    av = _eval_int_const(a_val, weights)
    cv = _eval_int_const(c_val, weights)
    if av is None or cv is None:
        # 只能求出一边时，把另一边按「and 链」剥一层：`(ones & x) & y` → `x & y`
        pa = _peel_true_and(a_val, weights)
        pc = _peel_true_and(c_val, weights)
        if pa is not None and _eval_int_const(pa, weights) is not None:
            a_val = pa
        if pc is not None and _eval_int_const(pc, weights) is not None:
            c_val = pc
        av = _eval_int_const(a_val, weights)
        cv = _eval_int_const(c_val, weights)
    for self_val, other_val in ((av, c_val), (cv, a_val)):
        if self_val is not None and self_val.size:
            if np.all(self_val == 1):
                op_name = _operand(b, other_val, "x")
                op_name = _expand_to(b, op_name, _arg_shape(other_val, "and 恒等"), b.out_shape)
                # 收口到本节点名：段边界按节点名找张量，temp 名会让下游“缺少输入”
                _same_shape_copy(b, op_name)
                return b.finish()
            if np.all(self_val == 0):
                b.const(np.zeros(b.out_shape, dtype=np.float32), "zero")
                return b.finish()
    a = _operand(b, a_val, "a")
    c = _operand(b, c_val, "c")
    a, c = _broadcast_pair(b, a, _arg_shape(a_val, "and 左"), c, _arg_shape(c_val, "and 右"))
    b.op("Mul", [a, c])
    return b.finish()


@register("__or__.Tensor", "or.Tensor", "logical_or.default")
def _lower_bool_or(node, weights):
    b = _Builder(node, weights)
    a_val = _arg(node.args, node.kwargs, 0, "self")
    c_val = _arg(node.args, node.kwargs, 1, "other")
    a = _operand(b, a_val, "a")
    c = _operand(b, c_val, "c")
    a, c = _broadcast_pair(b, a, _arg_shape(a_val, "or 左"), c, _arg_shape(c_val, "or 右"))
    total = b._tmp("sum")
    b.op("Add", [a, c], total)
    one = b.const(float(1.0), "one")
    b.op("Min", [total, one])
    return b.finish()


@register("__xor__.Tensor", "xor.Tensor", "logical_xor.default")
def _lower_bool_xor(node, weights):
    b = _Builder(node, weights)
    a_val = _arg(node.args, node.kwargs, 0, "self")
    c_val = _arg(node.args, node.kwargs, 1, "other")
    a = _operand(b, a_val, "a")
    c = _operand(b, c_val, "c")
    a, c = _broadcast_pair(b, a, _arg_shape(a_val, "xor 左"), c, _arg_shape(c_val, "xor 右"))
    b.op("Abs", [b.op("Sub", [a, c], b._tmp("d"))])
    return b.finish()


def _eval_int_const(v, weights, depth: int = 8):
    """把「由 arange/常量拼出来的整数索引张量」在 lowering 期算成 numpy 数组。

    transformers 的 `mask[:, None, None, :]` 导出成
    `index.Tensor(mask, [unsqueeze(arange(2)), unsqueeze(arange(16))])`——
    索引全是静态值，本该直接内联成 Gather 的 i32 权重；如果走运行时索引算术，
    中间张量会被整图精度统一成 f16，编译器随即拒绝（索引必须是整数）。
    """
    if depth < 0:
        return None
    if not _is_node(v):
        if hasattr(v, "detach"):
            return np.asarray(v.detach().cpu().numpy())
        if isinstance(v, (int, float, bool)):
            return np.asarray(v)
        return None
    if v.name in weights:
        return np.asarray(weights[v.name])
    key = _op_key(v)
    a = v.args
    kw = v.kwargs
    if key in ("lift_fresh_copy.default", "lift_fresh_copy", "detach.default", "detach_.default",
               "clone.default", "clone", "_to_copy.default", "_to_copy",
               "to.dtype_layout", "to.device", "to.dtype", "contiguous.default"):
        return _eval_int_const(_arg(a, kw, 0, "self"), weights, depth - 1)
    if key in ("new_ones.default", "new_ones", "ones.default", "ones", "new_full.default",
               "full.default", "new_zeros.default", "new_zeros", "zeros.default", "zeros"):
        one = key.split(".")[0] not in ("new_zeros", "zeros")
        if key.split(".")[0] in ("new_full", "full"):
            fill = _arg(a, kw, 1, "fill_value", 1)
            one = float(fill) == 1.0
        return np.ones((1,), dtype=np.int64) if one else np.zeros((1,), dtype=np.int64)
    if key.startswith("arange"):
        if key.endswith("start_step"):
            start_v = float(_arg(a, kw, 0, "start"))
            end_v = float(_arg(a, kw, 1, "end"))
            step = float(_arg(a, kw, 2, "step", 1))
        elif key.endswith("start"):
            start_v = float(_arg(a, kw, 0, "start"))
            end_v = float(_arg(a, kw, 1, "end"))
            step = 1.0
        else:
            end_v = float(_arg(a, kw, 0, "end"))
            start_v, step = 0.0, 1.0
        if step == 0:
            return None
        return np.arange(start_v, end_v, step).astype(np.int64)
    if key in ("unsqueeze.default", "unsqueeze"):
        base = _eval_int_const(_arg(a, kw, 0, "self"), weights, depth - 1)
        if base is None:
            return None
        return np.expand_dims(base, int(_arg(a, kw, 1, "dim")))
    if key in ("squeeze.default", "squeeze", "squeeze.dim"):
        base = _eval_int_const(_arg(a, kw, 0, "self"), weights, depth - 1)
        if base is None:
            return None
        dim = _arg(a, kw, 1, "dim", None)
        return np.squeeze(base) if dim is None else np.squeeze(base, int(dim))
    if key in ("view.default", "view", "reshape.default", "reshape"):
        base = _eval_int_const(_arg(a, kw, 0, "self"), weights, depth - 1)
        if base is None:
            return None
        shape = _arg(a, kw, 1, "shape")
        shape = [int(x) for x in _dims(shape, "eval reshape")]
        return base.reshape(shape)
    if key in ("empty.memory_format", "empty.default", "new_empty.default", "new_empty"):
        # 只认「零元素」的空张量（GPT-2 的 past_key_values 初值）；空张量里的值是垃圾，
        # 非零元素的情况下求值没有意义，直接放弃。
        arg_i = 1 if key.startswith("new_empty") else 0
        size = [int(x) for x in _dims(_arg(a, kw, arg_i, "size"), "eval empty")]
        if int(np.prod(size)) != 0:
            return None
        return np.zeros(size, dtype=np.float32)
    if key in ("expand.default", "expand"):
        base = _eval_int_const(_arg(a, kw, 0, "self"), weights, depth - 1)
        if base is None:
            return None
        size = [int(x) for x in _dims(_arg(a, kw, 1, "size"), "eval expand")]
        # expand 里的 -1 是「保留原维度」（PyTorch 语义），numpy 的 broadcast_to 不认
        target = []
        for j, dim_v in enumerate(size):
            src_axis = base.ndim - (len(size) - j)
            if dim_v == -1 and 0 <= src_axis < base.ndim:
                target.append(int(base.shape[src_axis]))
            else:
                target.append(dim_v)
        return np.broadcast_to(base, tuple(target)).copy()
    if key in ("t.default", "t", "transpose.int"):
        base = _eval_int_const(_arg(a, kw, 0, "self"), weights, depth - 1)
        if base is None:
            return None
        if key.startswith("transpose"):
            d0 = int(_arg(a, kw, 1, "dim0"))
            d1 = int(_arg(a, kw, 2, "dim1"))
            return np.swapaxes(base, d0, d1)
        return base.T
    if key in ("add.Tensor", "add.Scalar", "add.default", "sub.Tensor", "sub.Scalar",
               "mul.Tensor", "mul.Scalar"):
        left = _eval_int_const(_arg(a, kw, 0, "self"), weights, depth - 1)
        right = _eval_int_const(_arg(a, kw, 1, "other"), weights, depth - 1)
        if left is None or right is None:
            return None
        if key.startswith("add"):
            return left + right
        if key.startswith("sub"):
            return left - right
        return left * right
    if key in ("__and__.Tensor", "__and__", "and.Tensor", "__or__.Tensor", "__or__", "or.Tensor",
               "__xor__.Tensor", "__xor__"):
        left = _eval_int_const(_arg(a, kw, 0, "self"), weights, depth - 1)
        right = _eval_int_const(_arg(a, kw, 1, "other"), weights, depth - 1)
        if left is None or right is None:
            return None
        if key.startswith("__and__") or key.startswith("and"):
            return np.bitwise_and(left.astype(np.int64), right.astype(np.int64))
        if key.startswith("__or__") or key.startswith("or"):
            return np.bitwise_or(left.astype(np.int64), right.astype(np.int64))
        return np.bitwise_xor(left.astype(np.int64), right.astype(np.int64))
    if key in ("ge.Scalar", "gt.Scalar", "le.Scalar", "lt.Scalar", "eq.Scalar", "ne.Scalar",
               "ge.Tensor", "gt.Tensor", "le.Tensor", "lt.Tensor", "eq.Tensor", "ne.Tensor"):
        left = _eval_int_const(_arg(a, kw, 0, "self"), weights, depth - 1)
        right = _eval_int_const(_arg(a, kw, 1, "other"), weights, depth - 1)
        if left is None or right is None:
            return None
        op = key.split(".")[0]
        table = {"ge": np.greater_equal, "gt": np.greater, "le": np.less_equal,
                 "lt": np.less, "eq": np.equal, "ne": np.not_equal}
        return table[op](left, right).astype(np.int64)
    if key in ("logical_not.default", "logical_not"):
        base = _eval_int_const(_arg(a, kw, 0, "self"), weights, depth - 1)
        return None if base is None else (~base.astype(bool)).astype(np.int64)
    if key in ("slice.Tensor", "slice.default"):
        base = _eval_int_const(_arg(a, kw, 0, "self"), weights, depth - 1)
        if base is None:
            return None
        dim = int(_arg(a, kw, 1, "dim"))
        start_v = _arg(a, kw, 2, "start", None)
        end_v = _arg(a, kw, 3, "end", None)
        step_v = _arg(a, kw, 4, "step", 1)
        sl = [slice(None)] * base.ndim
        sl[dim] = slice(None if start_v is None else int(start_v),
                        None if end_v is None else int(end_v),
                        None if step_v is None else int(step_v))
        return base[tuple(sl)]
    return None


@register("index.Tensor")
def _lower_index_tensor(node, weights):
    """``x[i0, i1]`` → Gather。

    - 索引可静态求值：``lin = i0 * n1 + i1`` 在 lowering 期算成常量 i32 权重；
    - 索引含运行期张量（X22）：1 个索引走 Gather(axis=0)；2D 输入的两个满秩索引
      在设备上以 i32 算 ``lin = i0 * n1 + i1``（Cast → 乘系数 → Expand 广播 → Add）
      再 Gather。i32 Parameter / 整数中间张量在 f16 档 IR 里能保住整数端口。
    - 其余「多索引 + 运行期」形态（非 2D 输入、索引个数 > 2）仍回退并给显式诊断。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    idx_list = _arg(args, node.kwargs, 1, "indices")
    if not isinstance(idx_list, (list, tuple)) or not idx_list:
        raise LoweringUnsupported("index.Tensor 只支持索引张量列表")
    if any(v is not None and not (_is_node(v) or hasattr(v, "detach")) for v in idx_list):
        raise LoweringUnsupported("index.Tensor 不支持 slice 步长 / 非张量索引")
    xshape = _arg_shape(x_val, "index 输入")
    non_none = [(pos, v) for pos, v in enumerate(idx_list) if v is not None]
    if not non_none:
        x = _operand(b, x_val, "x")
        _same_shape_copy(b, x)
        return b.finish()
    if len(non_none) == 1 and non_none[0][0] > 0:
        # X23：`x[:, :, idx]` / `x[:, idx]`（导出成 [None, None, idx]）——非首维单索引，
        # Gather(axis=dim) 直接选该维；idx 可为常量或运行期整数张量，多元素形状最后补 Reshape。
        dim = int(non_none[0][0])
        if dim >= len(xshape):
            raise LoweringUnsupported(f"index.Tensor 索引维 {dim} 超出输入秩 {len(xshape)}")
        idx_val = non_none[0][1]
        out_shape = tuple(int(v) for v in b.out_shape)
        const = _eval_int_const(idx_val, weights)
        if const is not None:
            idx_arr = np.asarray(const, dtype=np.int64)
            ishape = tuple(int(v) for v in idx_arr.shape)
            head = int(np.prod(ishape)) if ishape else 1
            idx_c = b.const(np.ascontiguousarray(idx_arr.reshape(-1).astype(np.int32)),
                            "lin", dtype=np.int32)
        else:
            ishape = _arg_shape(idx_val, "index.Tensor 索引")
            head = int(np.prod(ishape)) if ishape else 1
            dt = _dtype_name(idx_val.meta.get("val") if hasattr(idx_val, "meta") else None)
            if dt not in ("int64", "int32", "int16", "int8", "uint8", "long", "int"):
                raise LoweringUnsupported(f"index.Tensor 索引 dtype={dt} 不是整型")
            cur = _operand(b, idx_val, "idx")
            c = b._tmp("idx32")
            b.op("Cast", [cur], output=c, attrs={"to": 6}, shape=ishape, dtype="int32")
            idx_flat = b._tmp("idxflat")
            b.op("Reshape", [c], idx_flat, attrs={"shape": [head]}, shape=(head,), dtype="int32")
            idx_c = idx_flat
        gshape = tuple(int(v) for v in xshape[:dim]) + (head,) + tuple(int(v) for v in xshape[dim + 1:])
        x = _operand(b, x_val, "x")
        gth = b._tmp("gth")
        b.op("Gather", [x, idx_c], gth, attrs={"axis": dim, "batch_dims": 0}, shape=gshape)
        if out_shape != gshape:
            b.op("Reshape", [gth], attrs={"shape": list(out_shape)})
        else:
            _same_shape_copy(b, gth)
        return b.finish()
    if len(non_none) == 1 and len(xshape) >= 1:
        # x[idx]：等价 Gather(axis=0)，索引可以是常数也可以是运行期张量（任意秩输入）
        idx_val = non_none[0][1]
        x = _operand(b, x_val, "x")
        out_shape = tuple(int(v) for v in b.out_shape)
        row_shape = tuple(int(v) for v in xshape[1:])
        const = _eval_int_const(idx_val, weights)
        if const is not None:
            idx_c = b.const(np.asarray(const.reshape(-1), dtype=np.int32), "lin",
                            dtype=np.int32)
            head = int(np.prod(const.shape))
        else:
            idx_c = _operand(b, idx_val, "idx")
            idx_shape = _arg_shape(idx_val, "index.Tensor 索引")
            dt = b.dtypes.get(idx_c) or _dtype_name(
                idx_val.meta.get("val") if hasattr(idx_val, "meta") else None)
            if dt not in ("int32", "int64"):
                raise LoweringUnsupported(f"index.Tensor 索引 dtype={dt} 不是整型")
            if b.dtypes.get(idx_c) in ("float16", "float32") or b.dtypes.get(idx_c) is None:
                c = b._tmp("idx32")
                b.op("Cast", [idx_c], output=c, attrs={"to": 6},
                     shape=idx_shape, dtype="int32")
                idx_c = c
            head = int(np.prod(idx_shape))
        gth = b._tmp("gth")
        gshape = (head,) + row_shape
        if out_shape != gshape:
            b.op("Gather", [x, idx_c], gth, attrs={"axis": 0, "batch_dims": 0}, shape=gshape)
            b.op("Reshape", [gth], attrs={"shape": list(out_shape)})
        else:
            b.op("Gather", [x, idx_c], attrs={"axis": 0, "batch_dims": 0}, shape=gshape)
        return b.finish()
    any_runtime = any(_eval_int_const(v, weights) is None for _, v in non_none)
    if len(non_none) != 2 or len(idx_list) != 2:
        if any_runtime:
            raise _runtime_index_unsupported("index.Tensor（多索引形态）")
        raise LoweringUnsupported("index.Tensor 只支持 1~2 个整数索引张量")
    if len(xshape) != 2:
        if any_runtime:
            raise _runtime_index_unsupported(f"index.Tensor（{len(xshape)}D 输入两索引）")
        raise LoweringUnsupported(f"index.Tensor 仅支持 2D 输入，收到 {xshape}")
    n0, n1 = int(xshape[0]), int(xshape[1])
    out_shape = tuple(int(v) for v in b.out_shape)
    i0 = _eval_int_const(idx_list[0], weights)
    i1 = _eval_int_const(idx_list[1], weights)
    x = _operand(b, x_val, "x")
    x_flat = b._tmp("xf")
    b.op("Reshape", [x], x_flat, attrs={"shape": [n0 * n1]}, shape=(n0 * n1,))
    if i0 is not None and i1 is not None:
        i0b = np.broadcast_to(i0, out_shape)
        i1b = np.broadcast_to(i1, out_shape)
        lin = (i0b.astype(np.int64) * n1 + i1b.astype(np.int64)).reshape(-1)
        idx_c = b.const(lin.astype(np.int32), "lin", dtype=np.int32)
        gth = b._tmp("gth")
        b.op("Gather", [x_flat, idx_c], gth, attrs={"axis": 0, "batch_dims": 0},
             shape=(int(lin.size),))
        b.op("Reshape", [gth], attrs={"shape": list(out_shape)})
        return b.finish()
    # X22：至少一方是运行期索引。常数一方直接广播成 out_shape 的 i32 常量；运行期
    # 一方 Cast 到 i32 → 乘系数（i0 乘 n1）→ 显式 Expand 到 out_shape，最后 Add。
    parts: list[str] = []
    for val, scale in ((idx_list[0], n1), (idx_list[1], 1)):
        carr = _eval_int_const(val, weights)
        if carr is not None:
            arr = np.broadcast_to(np.asarray(carr, dtype=np.int64), out_shape) * scale
            parts.append(b.const(np.ascontiguousarray(arr.astype(np.int32)),
                                 "lin", dtype=np.int32))
            continue
        t = _tensor_node(val, "index.Tensor 索引")
        dt = _dtype_name(t.meta.get("val") if hasattr(t, "meta") else None)
        if dt not in ("int64", "int32", "int16", "int8", "uint8", "long", "int"):
            raise LoweringUnsupported(f"index.Tensor 索引 dtype={dt} 不是整型")
        ishape = _arg_shape(t, "index.Tensor 索引")
        cur = _operand(b, t, "idx")
        c = b._tmp("idx32")
        b.op("Cast", [cur], output=c, attrs={"to": 6}, shape=ishape, dtype="int32")
        cur = c
        if scale != 1:
            sn = b.const(np.asarray(scale, dtype=np.int32), "scale", dtype=np.int32)
            m = b._tmp("mul")
            b.op("Mul", [cur, sn], output=m, attrs={}, shape=ishape, dtype="int32")
            cur = m
        parts.append(_expand_to(b, cur, ishape, out_shape, dtype="int32"))
    if len(parts) == 2:
        lin = b._tmp("lin")
        b.op("Add", [parts[0], parts[1]], output=lin, attrs={}, shape=out_shape, dtype="int32")
        lin_name = lin
    else:
        lin_name = parts[0]
    b.op("Gather", [x_flat, lin_name], attrs={"axis": 0, "batch_dims": 0}, shape=out_shape)
    return b.finish()


# ---- X21：decoder 架构补链（diff / cumsum 掩码链） ----
# transformers 5.x 的 `find_packed_sequence_indices`（masking_utils）在导出态会留下：
#   diff(position_ids, prepend=position_ids[:, :1]-1) → ne(1) → cumsum(-1) → index/eq
# 这条链最终是 SDPA 的 attn_mask（bool），属于 X18 数值掩码通道的延伸：
# diff 展开成 Slice+Sub 差分；ne 的比较结果按 0/1 数值掩码喂给 cumsum（x @ triu(ones)）。


@register("diff.default", "diff")
def _lower_diff(node, weights):
    """``torch.diff(x, n=1, dim=-1, prepend=None, append=None)`` → Slice + Sub 差分链。

    语义：有 prepend/append 先沿 dim Concat，再逐阶 ``slice(1..) - slice(..-1)``。
    只支持静态 shape、正向 dim；n 阶差分就是 n 次一阶差分。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    n = int(_arg(args, node.kwargs, 1, "n", 1) or 1)
    dim_raw = _arg(args, node.kwargs, 2, "dim", -1)
    prepend = _arg(args, node.kwargs, 3, "prepend", None)
    append = _arg(args, node.kwargs, 4, "append", None)
    if n < 1:
        raise LoweringUnsupported(f"diff n={n} 不支持")
    x_shape = _arg_shape(x_val, "diff 输入")
    nd = len(x_shape)
    if nd == 0:
        raise LoweringUnsupported("diff 不支持 0 维输入")
    dim = (0 if dim_raw is None else int(dim_raw)) % nd
    cur = _operand(b, x_val, "x")
    cur_shape = list(x_shape)
    parts = []
    if prepend is not None:
        parts.append(_operand(b, prepend, "prepend"))
        cur_shape[dim] += int(_arg_shape(prepend, "diff prepend")[dim])
    parts.append(cur)
    if append is not None:
        parts.append(_operand(b, append, "append"))
        cur_shape[dim] += int(_arg_shape(append, "diff append")[dim])
    if len(parts) > 1:
        cat = b._tmp("cat")
        b.op("Concat", parts, output=cat, attrs={"axis": dim}, shape=tuple(cur_shape))
        cur = cat
    cur_len = int(cur_shape[dim])
    for step in range(n):
        if cur_len < 2:
            raise LoweringUnsupported(f"diff 输入在 dim={dim} 上长度不够: {cur_len}")
        out_shape = list(cur_shape)
        out_shape[dim] = cur_len - 1
        hi = b._tmp("hi")
        _add_slice_op(b, cur, [1], [cur_len], [dim], [1], output=hi, shape=tuple(out_shape))
        lo = b._tmp("lo")
        _add_slice_op(b, cur, [0], [cur_len - 1], [dim], [1], output=lo, shape=tuple(out_shape))
        d = b._tmp("d") if step < n - 1 else b.node_name
        b.op("Sub", [hi, lo], output=d, shape=tuple(out_shape))
        cur = d
        cur_shape = list(out_shape)
        cur_len -= 1
    return b.finish()


# ---- X21：Cos / Sin（vpux 能力表没有 Cos/Sin）→ 象限归约 + 偶次多项式 ----
# RoPE 要算 cos/sin(θ)。能力表里 Cos/Sin 都不在，用 Mul/Add/Sub/Abs/Floor/Clip 拼：
#   k = floor(x·2/π + 0.5)        象限号（|x| 在合理范围内时 f16 里是精确整数）
#   r = x − k·π/2                 |r| ≤ π/2
#   S(r) = r·(1 + r²(−1/6 + r²(1/120 + r²(−1/5040 + r²/362880))))      截断 < 4e-6
#   C(r) = 1 + r²(−1/2 + r²(1/24 + r²(−1/720 + r²(1/40320 − r²/3628800))))   截断 < 5e-7
#   象限符号：a = [q=0]−[q=2]，b = [q=1]−[q=3]
#   sin(x) = a·S + b·C    cos(x) = a·C − b·S
# 掩码 [q=c] 用 clamp(1−|q−c|, 0, 1)：q 是精确整数，不在该象限时差 ≥1 → 恰好 0。

_TRIG_SIN_COEF = (1.0, -1.0 / 6.0, 1.0 / 120.0, -1.0 / 5040.0, 1.0 / 362880.0)
_TRIG_COS_COEF = (1.0, -0.5, 1.0 / 24.0, -1.0 / 720.0, 1.0 / 40320.0, -1.0 / 3628800.0)


def _trig_poly(b: _Builder, r2: str, coeffs, tag: str) -> str:
    """偶次多项式 Σ c_i·r2^i 的 Horner 求值。"""
    cur = b.const(np.float32(coeffs[-1]), f"{tag}{len(coeffs) - 1}")
    for i in range(len(coeffs) - 2, -1, -1):
        m = b._tmp(f"{tag}m{i}")
        b.op("Mul", [cur, r2], output=m)
        c = b.const(np.float32(coeffs[i]), f"{tag}c{i}")
        a = b._tmp(f"{tag}a{i}")
        b.op("Add", [m, c], output=a)
        cur = a
    return cur


def _quad_mask(b: _Builder, q: str, c: int, tag: str) -> str:
    """[q == c] 的 0/1 数值掩码。"""
    cc = b.const(np.float32(float(c)), f"{tag}c")
    d = b._tmp(f"{tag}d")
    b.op("Sub", [q, cc], output=d)
    ab = b._tmp(f"{tag}abs")
    b.op("Abs", [d], output=ab)
    one = b.const(np.float32(1.0), f"{tag}one")
    t = b._tmp(f"{tag}t")
    b.op("Sub", [one, ab], output=t)
    m = b._tmp(f"{tag}m")
    b.op("Clip", [t], output=m, attrs={"min": 0.0, "max": 1.0})
    return m


def _emit_trig(b: _Builder, x: str, which: str, out: str | None = None) -> str:
    """象限归约 + 偶次多项式求 sin/cos；返回输出节点名。"""
    kp = b._tmp("kp")
    b.op("Mul", [x, b.const(np.float32(2.0 / np.pi), "inv_halfpi")], output=kp)
    ks = b._tmp("ks")
    b.op("Add", [kp, b.const(np.float32(0.5), "half")], output=ks)
    k = b._tmp("k")
    b.op("Floor", [ks], output=k)
    kh = b._tmp("kh")
    b.op("Mul", [k, b.const(np.float32(np.pi / 2.0), "halfpi")], output=kh)
    r = b._tmp("r")
    b.op("Sub", [x, kh], output=r)
    r2 = b._tmp("r2")
    b.op("Mul", [r, r], output=r2)
    # q = k - 4*floor(k/4)
    kq = b._tmp("kq")
    b.op("Mul", [k, b.const(np.float32(0.25), "qtr")], output=kq)
    kf = b._tmp("kf")
    b.op("Floor", [kq], output=kf)
    k4 = b._tmp("k4")
    b.op("Mul", [kf, b.const(np.float32(4.0), "four")], output=k4)
    q = b._tmp("q")
    b.op("Sub", [k, k4], output=q)
    m0 = _quad_mask(b, q, 0, "m0")
    m1 = _quad_mask(b, q, 1, "m1")
    m2 = _quad_mask(b, q, 2, "m2")
    m3 = _quad_mask(b, q, 3, "m3")
    qa = b._tmp("qa")
    b.op("Sub", [m0, m2], output=qa)
    qb = b._tmp("qb")
    b.op("Sub", [m1, m3], output=qb)
    s_even = _trig_poly(b, r2, _TRIG_SIN_COEF, "s")
    s_val = b._tmp("sv")
    b.op("Mul", [s_even, r], output=s_val)
    c_val = _trig_poly(b, r2, _TRIG_COS_COEF, "c")
    t1 = b._tmp("t1")
    t2 = b._tmp("t2")
    dst = out or b._tmp("trig")
    if which == "sin":
        b.op("Mul", [qa, s_val], output=t1)
        b.op("Mul", [qb, c_val], output=t2)
        b.op("Add", [t1, t2], output=dst)
    else:
        b.op("Mul", [qa, c_val], output=t1)
        b.op("Mul", [qb, s_val], output=t2)
        b.op("Sub", [t1, t2], output=dst)
    return dst


def _lower_trig(which: str):
    def fn(node, weights):
        b = _Builder(node, weights)
        x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
        _emit_trig(b, x, which, out=b.node_name)
        return b.finish()
    return fn


_REGISTRY["sin.default"] = _lower_trig("sin")
_REGISTRY["sin"] = _REGISTRY["sin.default"]
_REGISTRY["cos.default"] = _lower_trig("cos")
_REGISTRY["cos"] = _REGISTRY["cos.default"]


@register("sinc.default", "sinc")
def _lower_sinc(node, weights):
    """归一化 sinc(x) = sin(πx)/(πx)，sinc(0)=1。

    零点附近用算术掩码把分母 x 换成 1，避免 0/0 产生 NaN 污染；sin 复用
    X21 的象限多项式。|x|>1e-6 时走正常分支，|x|≤1e-6 输出 1。
    """
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    b = _Builder(node, weights)
    x = _operand(b, _arg(node.args, node.kwargs, 0, "self"), "x")
    ax = b._tmp("ax")
    b.op("Abs", [x], ax)
    caz = _emit_sat01(b, ax)
    one = b.const(1.0, "one")
    m_zero = b._tmp("m_zero")
    b.op("Sub", [one, caz], m_zero)
    # 零点附近把 x 平移 1e-3（该处 sinc≈1）；避免分母 0 产生 NaN，
    # 且平滑掩码在极小区间只引入 O(1e-6) 误差。
    tiny = b.const(1e-3, "tiny")
    add = b._tmp("add")
    b.op("Mul", [m_zero, tiny], add)
    xs = b._tmp("xs")
    b.op("Add", [x, add], xs)
    pi_c = b.const(float(np.pi), "pi")
    pix = b._tmp("pix")
    b.op("Mul", [xs, pi_c], pix)
    sp = _emit_trig(b, pix, "sin")
    b.op("Div", [sp, pix], output=node.name)
    return b.finish()


# ---- X59：伪量化（QAT fake quantize，输出仍为浮点） ----

def _const_param_array(val, weights, what: str) -> np.ndarray:
    """读取量化参数（scale/zero_point）的静态常量数组：标量/缓冲区/常量节点均可。"""
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val)
    cur = val
    for _ in range(8):
        if not _is_node(cur):
            break
        arr = weights.get(cur.name)
        if arr is not None:
            return np.asarray(arr)
        nxt = cur.args[0] if cur.args else None
        if not _is_node(nxt):
            break
        cur = nxt
    if hasattr(val, "detach") and hasattr(val, "shape"):
        return val.detach().cpu().numpy()
    raise LoweringUnsupported(f"{what} 不是静态量化参数: {type(val).__name__}")


def _emit_fake_quant(b: _Builder, x: str, scale: str, zp: str,
                     qmin: int, qmax: int) -> None:
    """q = clip(round_even(x/scale) + zp, qmin, qmax); y = (q − zp)·scale。"""
    if qmax <= qmin:
        raise LoweringUnsupported(f"fake_quantize 量化范围非法: [{qmin}, {qmax}]")
    dv = b._tmp("fq_div")
    b.op("Div", [x, scale], dv)
    rd = b._tmp("fq_round")
    b.op("Round", [dv], rd)
    ad = b._tmp("fq_add")
    b.op("Add", [rd, zp], ad)
    cl = b._tmp("fq_clip")
    b.op("Clip", [ad], cl, attrs={"min": float(qmin), "max": float(qmax)})
    sb = b._tmp("fq_sub")
    b.op("Sub", [cl, zp], sb)
    b.op("Mul", [sb, scale], output=b.node_name)


@register("fake_quantize_per_tensor_affine.default",
          "fake_quantize_per_tensor_affine.tensor_qparams",
          "fake_quantize_per_tensor_affine")
def _lower_fake_quant_per_tensor(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x = _operand(b, _arg(args, node.kwargs, 0, "self"), "x")
    key = _op_key(node)
    scale_v = _arg(args, node.kwargs, 1, "scale")
    zp_v = _arg(args, node.kwargs, 2, "zero_point")
    qmin = int(_arg(args, node.kwargs, 3, "quant_min"))
    qmax = int(_arg(args, node.kwargs, 4, "quant_max"))
    if key.endswith(".tensor_qparams"):
        sarr = _const_param_array(scale_v, weights, "fake_quant scale")
        zarr = _const_param_array(zp_v, weights, "fake_quant zero_point")
        if sarr.size != 1 or zarr.size != 1:
            raise LoweringUnsupported("fake_quantize per_tensor tensor_qparams 需单元素 scale/zero_point")
        sv = float(np.asarray(sarr).reshape(-1)[0])
        if sv <= 0.0:
            raise LoweringUnsupported("fake_quantize per_tensor scale 必须 >0")
        scale = b.const(sv, "scale")
        zp = b.const(float(np.asarray(zarr).reshape(-1)[0]), "zp")
    else:
        if not isinstance(scale_v, (int, float, np.number)) or float(scale_v) <= 0.0:
            raise LoweringUnsupported(f"fake_quantize per_tensor scale 非法: {scale_v!r}")
        scale = b.const(float(scale_v), "scale")
        zp = b.const(float(int(zp_v)), "zp")
    _emit_fake_quant(b, x, scale, zp, qmin, qmax)
    return b.finish()


@register("fake_quantize_per_channel_affine.default",
          "fake_quantize_per_channel_affine")
def _lower_fake_quant_per_channel(node, weights):
    """per-channel fake quantize：scale/zero_point 沿 axis 广播（1D 常量参数）。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    x = _operand(b, x_val, "x")
    shape = _arg_shape(x_val, "fake_quantize per_channel x")
    rank = len(shape)
    axis = int(_arg(args, node.kwargs, 3, "axis"))
    if axis < 0:
        axis += rank
    if axis < 0 or axis >= rank:
        raise LoweringUnsupported(f"fake_quantize per_channel axis={axis} 越界 rank={rank}")
    channels = shape[axis]
    sarr = np.asarray(_const_param_array(_arg(args, node.kwargs, 1, "scale"), weights,
                                         "fake_quant_channel scale"), dtype=np.float32).reshape(-1)
    zarr = np.asarray(_const_param_array(_arg(args, node.kwargs, 2, "zero_point"), weights,
                                         "fake_quant_channel zero_point"), dtype=np.float32).reshape(-1)
    if sarr.size != channels or zarr.size != channels:
        raise LoweringUnsupported(
            f"fake_quantize per_channel 参数长度与通道数不符: axis={axis} C={channels} "
            f"scale={sarr.size} zp={zarr.size}")
    if np.any(sarr <= 0):
        raise LoweringUnsupported("fake_quantize per_channel scale 必须 >0")
    qmin = int(_arg(args, node.kwargs, 4, "quant_min"))
    qmax = int(_arg(args, node.kwargs, 5, "quant_max"))
    bshape = [1] * rank
    bshape[axis] = channels
    sres = b.const(sarr.reshape(bshape), "scale_ch")
    zres = b.const(zarr.reshape(bshape), "zp_ch")
    _emit_fake_quant(b, x, sres, zres, qmin, qmax)
    return b.finish()


# ---------------------------------------------------------------------------
# Z24：vmap 批次维原语、grouped_mm_fallback
# ---------------------------------------------------------------------------

@register("_add_batch_dim")
def _lower_add_batch_dim(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = args[0]
    x = _operand(b, x_val, "x")
    xs = _arg_shape(x_val, "add_batch_dim 输入")
    nd = len(xs)
    batch_dim = int(args[1])
    if batch_dim < 0:
        batch_dim += nd
    if not (0 <= batch_dim < nd):
        raise LoweringUnsupported(f"add_batch_dim batch_dim={batch_dim} 越界 rank={nd}")
    if batch_dim == 0:
        b.op("Identity", [x], shape=b.out_shape, dtype=b.out_dtype)
    else:
        perm = [batch_dim] + [i for i in range(nd) if i != batch_dim]
        b.op("Transpose", [x], attrs={"perm": perm}, shape=b.out_shape, dtype=b.out_dtype)
    return b.finish()


@register("_remove_batch_dim")
def _lower_remove_batch_dim(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = args[0]
    x = _operand(b, x_val, "x")
    xs = _arg_shape(x_val, "remove_batch_dim 输入")
    batch = int(args[2])
    out_dim = int(args[3])
    nd = len(xs)
    if nd == 0 or xs[0] != batch:
        raise LoweringUnsupported(f"remove_batch_dim 输入显式形状 {xs} 与 batch={batch} 不一致")
    logical = xs[1:]
    if out_dim < 0:
        out_dim += nd
    if not (0 <= out_dim < nd):
        raise LoweringUnsupported(f"remove_batch_dim out_dim={out_dim} 越界 rank={nd}")
    out_shape = logical[:out_dim] + (batch,) + logical[out_dim:]
    if out_dim == 0:
        b.op("Identity", [x], shape=out_shape, dtype=b.out_dtype)
    else:
        perm = list(range(1, out_dim + 1)) + [0] + list(range(out_dim + 1, nd))
        b.op("Transpose", [x], attrs={"perm": perm}, shape=out_shape, dtype=b.out_dtype)
    return b.finish()


@register("transformers.grouped_mm_fallback.default", "transformers.grouped_mm_fallback",
          "grouped_mm_fallback.default", "grouped_mm_fallback")
def _lower_grouped_mm_fallback(node, weights):
    """MoE 分组矩阵乘静态展开：每专家 Masked MatMul 再求和。

    input 形状 (S, Din)，weight 形状 (E, Din, Dout)，offs 形状 (E,) 是运行时
    累计 token 数（int32/int64）。语义为按 offs 边界把 input 的行分给各专家乘
    对应 weight[e]。不依赖动态切片：对每个专家 e 用行号与 offs[e-1]/offs[e]
    生成 0/1 行掩码，与 `input @ weight[e]` 相乘后累加，E 由静态权重形状决定。
    """
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "input")
    w_val = _arg(args, node.kwargs, 1, "weight")
    off_val = _arg(args, node.kwargs, 2, "offs")
    x = _operand(b, x_val, "input")
    w = _operand(b, w_val, "weight")
    offs = _operand(b, off_val, "offs")
    xs = _arg_shape(x_val, "grouped_mm input")
    ws = _arg_shape(w_val, "grouped_mm weight")
    os_ = _arg_shape(off_val, "grouped_mm offs")
    if len(xs) != 2 or len(ws) != 3 or len(os_) != 1:
        raise LoweringUnsupported(f"grouped_mm 形状不支持: x{xs} w{ws} offs{os_}")
    S, Din = xs
    E, w_in, Dout = ws
    if E != os_[0] or w_in != Din or S <= 0 or Dout <= 0:
        raise LoweringUnsupported(f"grouped_mm 维度不匹配: x{xs} w{ws} offs{os_}")
    out_dt = b.out_dtype
    arr_dt = np.float16 if out_dt == "float16" else np.float32
    cast_to = 10 if out_dt == "float16" else 1
    off_dt = _dtype_name(getattr(off_val, "meta", {}).get("val")) if _is_node(off_val) else "int32"
    if off_dt in ("int32", "int64", "int16", "int8", "uint8"):
        of = b._tmp("ofs_f")
        b.op("Cast", [offs], output=of, attrs={"to": cast_to}, shape=(E,), dtype=out_dt)
    else:
        of = offs
    row = b.const(np.ascontiguousarray(np.arange(S, dtype=arr_dt).reshape(S, 1)),
                  "row", dtype=arr_dt)
    one = b.const(np.asarray(1.0, dtype=arr_dt), "one", dtype=arr_dt)
    zero = b.const(np.asarray(0.0, dtype=arr_dt), "zero", dtype=arr_dt)
    contribs = []
    for e in range(E):
        sl = b._tmp(f"w{e}")
        _add_slice_op(b, w, [e], [e + 1], [0], [1], output=sl,
                      shape=(1, w_in, Dout))
        we = b._tmp(f"we{e}")
        b.op("Reshape", [sl], output=we, attrs={"shape": [w_in, Dout]},
             shape=(w_in, Dout), dtype=out_dt)
        mm = b._tmp(f"mm{e}")
        b.op("MatMul", [x, we], output=mm,
             attrs={"transpose_a": False, "transpose_b": False},
             shape=(S, Dout), dtype=out_dt)
        end_sl = b._tmp(f"off{e}")
        _add_slice_op(b, of, [e], [e + 1], [0], [1], output=end_sl, shape=(1,))
        end_e = _expand_to(b, end_sl, (1,), (S, 1), out_dt)
        if e == 0:
            start_e = _expand_to(b, zero, (1,), (S, 1), out_dt)
        else:
            start_sl = b._tmp(f"st{e}")
            _add_slice_op(b, of, [e - 1], [e], [0], [1], output=start_sl, shape=(1,))
            start_e = _expand_to(b, start_sl, (1,), (S, 1), out_dt)
        d1 = b._tmp(f"d1_{e}")
        b.op("Sub", [row, start_e], output=d1, shape=(S, 1), dtype=out_dt)
        a1 = b._tmp(f"a1_{e}")
        b.op("Add", [d1, one], output=a1, shape=(S, 1), dtype=out_dt)
        m1 = b._tmp(f"m1_{e}")
        b.op("Clip", [a1], output=m1, attrs={"min": 0.0, "max": 1.0},
             shape=(S, 1), dtype=out_dt)
        d2 = b._tmp(f"d2_{e}")
        b.op("Sub", [end_e, row], output=d2, shape=(S, 1), dtype=out_dt)
        m2 = b._tmp(f"m2_{e}")
        b.op("Clip", [d2], output=m2, attrs={"min": 0.0, "max": 1.0},
             shape=(S, 1), dtype=out_dt)
        mask = b._tmp(f"mask{e}")
        b.op("Mul", [m1, m2], output=mask, shape=(S, 1), dtype=out_dt)
        mask_e = _expand_to(b, mask, (S, 1), (S, Dout), out_dt)
        contrib = b._tmp(f"contrib{e}")
        b.op("Mul", [mm, mask_e], output=contrib, shape=(S, Dout), dtype=out_dt)
        contribs.append(contrib)
    acc = contribs[0]
    if len(contribs) == 1:
        b.op("Identity", [acc], output=b.node_name, shape=b.out_shape, dtype=out_dt)
    else:
        for i, c in enumerate(contribs[1:]):
            last = i == len(contribs) - 2
            outn = b.node_name if last else b._tmp(f"acc{i}")
            b.op("Add", [acc, c], output=outn, shape=b.out_shape, dtype=out_dt)
            acc = outn
    return b.finish()


# ---------------------------------------------------------------------------
# Z25：缺失 ATen 算子族与长尾补齐
# ---------------------------------------------------------------------------
# 约定：所有实现只用现有 68 个 IR 算子做形状无关分解（不建 shape 桶、不新增 NPU
# 编译产物）；数据依赖动态输出仍走 X57 的显式边界诊断。测试覆盖任意轴/任意秩，
# 并断言 compile_calls == 0。

_Z25_INTS = ("int64", "int32", "int16", "int8", "uint8", "long", "int")


def _z25_val_dtype(v) -> str:
    if _is_node(v):
        return _dtype_name((getattr(v, "meta", {}) or {}).get("val"))
    if hasattr(v, "dtype"):
        return _dtype_name(v)
    return "float32"


def _z25_float_dtype(v, default: str = "float32") -> str:
    dt = _z25_val_dtype(v)
    if dt == "float16":
        return "float16"
    if dt in ("float32", "float64"):
        return "float32"
    return default


def _z25_cast(b: _Builder, name: str, shape: tuple, target: str) -> str:
    cur = b.dtypes.get(name)
    if cur == target:
        return name
    attrs = {"to": 10 if target == "float16" else (1 if target == "float32" else 6)}
    out = b._tmp(f"c_{target}")
    b.op("Cast", [name], output=out, attrs=attrs, shape=tuple(shape), dtype=target)
    return out


def _z25_move_dim_last(b: _Builder, x: str, shape, dim: int, tag: str, dtype: str):
    nd = len(shape)
    dim %= nd
    if dim == nd - 1:
        return x, tuple(shape), None
    perm = [i for i in range(nd) if i != dim] + [dim]
    pshape = tuple(int(shape[i]) for i in perm)
    y = b._tmp(tag)
    b.op("Transpose", [x], output=y, attrs={"perm": perm}, shape=pshape, dtype=dtype)
    return y, pshape, perm


def _z25_restore_dim_last(b: _Builder, y: str, orig_shape, perm, tag: str,
                          dtype: str, out: str | None = None) -> str:
    if perm is None:
        if out is None:
            return y
        b.op("Identity", [y], output=out, shape=tuple(orig_shape), dtype=dtype)
        return out
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    o = out or b._tmp(tag)
    b.op("Transpose", [y], output=o, attrs={"perm": inv},
         shape=tuple(orig_shape), dtype=dtype)
    return o


def _z25_slice_last(b: _Builder, x: str, shape, start: int, end: int,
                    tag: str, dtype: str) -> str:
    nd = len(shape)
    oshape = tuple(shape[:-1]) + (int(end) - int(start),)
    o = b._tmp(tag)
    _add_slice_op(b, x, [start], [end], [nd - 1], [1],
                  output=o, shape=oshape, dtype=dtype)
    return o


def _z25_cat(b: _Builder, parts, axis: int, shape, dtype: str,
             out: str | None = None) -> str:
    if len(parts) == 1:
        if out is None:
            return parts[0]
        b.op("Identity", [parts[0]], output=out, shape=tuple(shape), dtype=dtype)
        return out
    o = out or b._tmp("cat")
    b.op("Concat", list(parts), output=o, attrs={"axis": int(axis)},
         shape=tuple(shape), dtype=dtype)
    return o


def _z25_finish_reshape(b: _Builder, x: str, shape, dtype: str,
                        out: str | None = None) -> str:
    """把中间张量落到目标 shape（同 shape 用 Identity，避免多余 Reshape）。"""
    target = tuple(int(v) for v in shape)
    dst = out or b.node_name
    cur_shape = tuple(b.shapes.get(x, target))
    if cur_shape == target:
        b.op("Identity", [x], output=dst, shape=target, dtype=dtype)
        return dst
    return _reshape_to(b, x, target, "rs25", out=dst, dtype=dtype)


# ---- var_mean（tuple getitem：values=方差，indices=均值） ----

def _lower_var_mean_getitem(node, weights, producer, idx: int):
    b = _Builder(node, weights)
    args = producer.args
    kw = getattr(producer, "kwargs", None) or {}
    key = _op_key(producer)
    x_val = _arg(args, kw, 0, "self")
    x = _operand(b, x_val, "x")
    shape = _arg_shape(x_val, "var_mean x")
    if not shape:
        raise LoweringUnsupported("var_mean 不支持 0 维输入")
    dims = _arg(args, kw, 1, "dim", None)
    if key.endswith(".correction"):
        corr = _arg(args, kw, 2, "correction", None)
        correction = 1.0 if corr is None else float(corr)
        keep = bool(_arg(args, kw, 3, "keepdim", False))
    else:
        unbiased = bool(_arg(args, kw, 2, "unbiased", True))
        correction = 1.0 if unbiased else 0.0
        keep = bool(_arg(args, kw, 3, "keepdim", False))
    if idx not in (0, 1):
        raise LoweringUnsupported(f"var_mean 输出下标 {idx} 非法")
    dt = _z25_float_dtype(x_val)
    x = _z25_cast(b, x, shape, dt)
    attrs = _axes_attrs(b, dims, True, "var_mean dim")
    ax = attrs.get("axes") or list(range(len(shape)))
    kshape = _keep_shape(shape, ax)
    n = 1
    for a in ax:
        n *= int(shape[int(a) % len(shape)])
    mean = b._tmp("mean")
    b.op("ReduceMean", [x], output=mean, attrs=attrs, shape=kshape, dtype=dt)
    sq = b._tmp("sq")
    b.op("Mul", [x, x], output=sq, shape=shape, dtype=dt)
    msq = b._tmp("msq")
    b.op("ReduceMean", [sq], output=msq, attrs=attrs, shape=kshape, dtype=dt)
    m2 = b._tmp("m2")
    b.op("Mul", [mean, mean], output=m2, shape=kshape, dtype=dt)
    var = b._tmp("var")
    b.op("Sub", [msq, m2], output=var, shape=kshape, dtype=dt)
    if correction:
        if n <= correction:
            raise LoweringUnsupported(f"var_mean correction={correction} 不小于样本数 {n}")
        corrn = b.const(np.float32(n / (n - correction)), "corr", dtype=np.float32)
        vv = b._tmp("varc")
        b.op("Mul", [var, corrn], output=vv, shape=kshape, dtype=dt)
        var = vv
    src = var if idx == 0 else mean
    if keep:
        b.op("Identity", [src], output=b.node_name, shape=kshape, dtype=dt)
    else:
        b.op("Squeeze", [src], output=b.node_name, attrs={"axes": ax},
             shape=tuple(b.out_shape), dtype=dt)
    return b.finish()


# ---- cummax（tuple：values/indices）、cumprod、logcumsumexp ----

def _lower_cummax_getitem(node, weights, producer, idx: int):
    b = _Builder(node, weights)
    args = producer.args
    kw = getattr(producer, "kwargs", None) or {}
    x_val = _arg(args, kw, 0, "self")
    dim = int(_arg(args, kw, 1, "dim", -1))
    shape = _arg_shape(x_val, "cummax 输入")
    if not shape:
        raise LoweringUnsupported("cummax 不支持 0 维输入")
    if idx not in (0, 1):
        raise LoweringUnsupported(f"cummax 输出下标 {idx} 非法")
    nd = len(shape)
    dim %= nd
    n = int(shape[dim])
    if n <= 0:
        raise LoweringUnsupported("cummax 输入在该维长度为 0")
    dt = _z25_float_dtype(x_val)
    x = _z25_cast(b, _operand(b, x_val, "x"), shape, dt)
    xm, mshape, perm = _z25_move_dim_last(b, x, shape, dim, "cm_mv", dt)
    prefix = tuple(mshape[:-1])
    prefix1 = prefix + (1,)
    if idx == 0:
        parts = []
        last = None
        for i in range(n):
            vi = _z25_slice_last(b, xm, mshape, i, i + 1, f"v{i}", dt)
            if last is None:
                last = vi
            else:
                nm = b._tmp(f"mx{i}")
                b.op("Max", [last, vi], output=nm, shape=prefix1, dtype=dt)
                last = nm
            parts.append(last)
        res = _z25_cat(b, parts, len(mshape) - 1, mshape, dt)
        _z25_restore_dim_last(b, res, shape, perm, "cm_rs", dt, out=b.node_name)
        return b.finish()
    # indices：每个前缀用 ArgMax，保证与 torch 的 first-max 语义一致。
    parts = []
    z = b.const(np.asarray(0, dtype=np.int32), "z0", dtype=np.int32)
    parts.append(_expand_to(b, z, (1,), prefix1, dtype="int32"))
    for i in range(1, n):
        pref = _z25_slice_last(b, xm, mshape, 0, i + 1, f"pf{i}", dt)
        # torch.cummax 遇到相等最大值时取**最后**一次出现的位置；把前缀反转后
        # 取 ArgMax（ArgMax 取首个最大值）再换算回原下标即可精确对齐。
        rv = np.arange(i, -1, -1, dtype=np.int32)
        rvc = b.const(rv, f"rv{i}", dtype=np.int32)
        rv_t = b._tmp(f"rvt{i}")
        b.op("Gather", [pref, rvc], output=rv_t,
             attrs={"axis": len(prefix), "batch_dims": 0},
             shape=prefix + (i + 1,), dtype=dt)
        am = b._tmp(f"am{i}")
        b.op("ArgMax", [rv_t], output=am,
             attrs={"axis": len(prefix), "keepdims": 1},
             shape=prefix1, dtype="int32")
        ic = b.const(np.asarray(i, dtype=np.int32), f"i{i}", dtype=np.int32)
        orig = b._tmp(f"oi{i}")
        b.op("Sub", [ic, am], output=orig, shape=prefix1, dtype="int32")
        parts.append(orig)
    res = _z25_cat(b, parts, len(mshape) - 1, mshape, "int32")
    _z25_restore_dim_last(b, res, shape, perm, "cm_rs", "int32", out=b.node_name)
    return b.finish()


@register("cumprod.default", "cumprod")
def _lower_cumprod(node, weights):
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    dim = int(_arg(args, node.kwargs, 1, "dim", -1))
    shape = _arg_shape(x_val, "cumprod 输入")
    if not shape:
        raise LoweringUnsupported("cumprod 不支持 0 维输入")
    nd = len(shape)
    dim %= nd
    n = int(shape[dim])
    if n <= 0:
        raise LoweringUnsupported("cumprod 输入在该维长度为 0")
    dt = b.out_dtype
    x = _z25_cast(b, _operand(b, x_val, "x"), shape, dt)
    xm, mshape, perm = _z25_move_dim_last(b, x, shape, dim, "cp_mv", dt)
    prefix1 = tuple(mshape[:-1]) + (1,)
    parts = []
    last = None
    for i in range(n):
        vi = _z25_slice_last(b, xm, mshape, i, i + 1, f"v{i}", dt)
        if last is None:
            last = vi
        else:
            nm = b._tmp(f"mul{i}")
            b.op("Mul", [last, vi], output=nm, shape=prefix1, dtype=dt)
            last = nm
        parts.append(last)
    res = _z25_cat(b, parts, len(mshape) - 1, mshape, dt)
    _z25_restore_dim_last(b, res, shape, perm, "cp_rs", dt, out=b.node_name)
    return b.finish()


@register("logcumsumexp.default", "logcumsumexp")
def _lower_logcumsumexp(node, weights):
    """稳定递推：logaddexp(a,b)=max(a,b)+log(1+exp(-|a-b|))。"""
    b = _Builder(node, weights)
    args = node.args
    x_val = _arg(args, node.kwargs, 0, "self")
    dim = int(_arg(args, node.kwargs, 1, "dim", -1))
    shape = _arg_shape(x_val, "logcumsumexp 输入")
    if not shape:
        raise LoweringUnsupported("logcumsumexp 不支持 0 维输入")
    nd = len(shape)
    dim %= nd
    n = int(shape[dim])
    if n <= 0:
        raise LoweringUnsupported("logcumsumexp 输入在该维长度为 0")
    dt = b.out_dtype
    x = _z25_cast(b, _operand(b, x_val, "x"), shape, dt)
    xm, mshape, perm = _z25_move_dim_last(b, x, shape, dim, "lce_mv", dt)
    prefix1 = tuple(mshape[:-1]) + (1,)
    one = b.const(np.float32(1.0), "one", dtype=np.float32)
    parts = []
    last = None
    for i in range(n):
        vi = _z25_slice_last(b, xm, mshape, i, i + 1, f"v{i}", dt)
        if last is None:
            last = vi
        else:
            mx = b._tmp(f"mx{i}")
            b.op("Max", [last, vi], output=mx, shape=prefix1, dtype=dt)
            d = b._tmp(f"d{i}")
            b.op("Sub", [last, vi], output=d, shape=prefix1, dtype=dt)
            ad = b._tmp(f"ad{i}")
            b.op("Abs", [d], output=ad, shape=prefix1, dtype=dt)
            ng = b._tmp(f"ng{i}")
            b.op("Neg", [ad], output=ng, shape=prefix1, dtype=dt)
            ex = b._tmp(f"ex{i}")
            b.op("Exp", [ng], output=ex, shape=prefix1, dtype=dt)
            e1 = b._tmp(f"e1{i}")
            b.op("Add", [ex, one], output=e1, shape=prefix1, dtype=dt)
            lg = b._tmp(f"lg{i}")
            b.op("Log", [e1], output=lg, shape=prefix1, dtype=dt)
            nl = b._tmp(f"nl{i}")
            b.op("Add", [mx, lg], output=nl, shape=prefix1, dtype=dt)
            last = nl
        parts.append(last)
    res = _z25_cat(b, parts, len(mshape) - 1, mshape, dt)
    _z25_restore_dim_last(b, res, shape, perm, "lce_rs", dt, out=b.node_name)
    return b.finish()


# ---- trapezoid / gradient ----

@register("trapezoid.dx", "trapezoid.x", "trapezoid")
def _lower_trapezoid(node, weights):
    b = _Builder(node, weights)
    key = _op_key(node)
    args = node.args
    kw = node.kwargs or {}
    y_val = _arg(args, kw, 0, "y")
    y_shape = _arg_shape(y_val, "trapezoid y")
    if not y_shape:
        raise LoweringUnsupported("trapezoid 不支持 0 维输入")
    nd = len(y_shape)
    # schema: trapezoid.x(y, x, *, dim=-1) / trapezoid.dx(y, *, dx=1, dim=-1)
    dim = int(_arg(args, kw, 2, "dim", -1)) % nd
    if "dim" in kw and kw.get("dim") is not None:
        dim = int(kw["dim"]) % nd
    n = int(y_shape[dim])
    if n < 2:
        raise LoweringUnsupported(f"trapezoid 输入在 dim={dim} 上长度 {n} < 2")
    dt = b.out_dtype
    y = _z25_cast(b, _operand(b, y_val, "y"), y_shape, dt)
    ym, mshape, _ = _z25_move_dim_last(b, y, y_shape, dim, "tz_mv", dt)
    y0 = _z25_slice_last(b, ym, mshape, 0, n - 1, "y0", dt)
    y1 = _z25_slice_last(b, ym, mshape, 1, n, "y1", dt)
    sm = b._tmp("sumy")
    b.op("Add", [y0, y1], output=sm, shape=mshape[:-1] + (n - 1,), dtype=dt)
    half = b.const(np.float32(0.5), "half", dtype=np.float32)
    h = b._tmp("halfsum")
    b.op("Mul", [sm, half], output=h, shape=mshape[:-1] + (n - 1,), dtype=dt)
    if key == "trapezoid.x":
        x_val = _arg(args, kw, 1, "x")
        x_shape = _arg_shape(x_val, "trapezoid x")
        if len(x_shape) != nd:
            raise LoweringUnsupported(f"trapezoid x 秩不匹配: {x_shape} vs {y_shape}")
        x = _z25_cast(b, _operand(b, x_val, "x"), x_shape, dt)
        xm, xms, _ = _z25_move_dim_last(b, x, x_shape, dim, "tzx_mv", dt)
        x0 = _z25_slice_last(b, xm, xms, 0, n - 1, "x0", dt)
        x1 = _z25_slice_last(b, xm, xms, 1, n, "x1", dt)
        dxs = b._tmp("dxs")
        b.op("Sub", [x1, x0], output=dxs, shape=mshape[:-1] + (n - 1,), dtype=dt)
        prod = b._tmp("prod")
        b.op("Mul", [h, dxs], output=prod, shape=mshape[:-1] + (n - 1,), dtype=dt)
        term = prod
    else:
        dx = _arg(args, kw, 1, "dx", 1.0)
        dx = 1.0 if dx is None else float(dx)
        if dx == 1.0:
            term = h
        else:
            cdx = b.const(np.float32(dx), "dx", dtype=np.float32)
            term = b._tmp("term")
            b.op("Mul", [h, cdx], output=term,
                 shape=mshape[:-1] + (n - 1,), dtype=dt)
    axes = len(mshape) - 1
    b.op("ReduceSum", [term], output=b.node_name,
         attrs={"axes": [axes], "keepdims": 0},
         shape=tuple(b.out_shape), dtype=dt)
    return b.finish()


def _lower_gradient_getitem(node, weights, producer, idx: int):
    b = _Builder(node, weights)
    pa = producer.args
    pk = getattr(producer, "kwargs", None) or {}
    x_val = _arg(pa, pk, 0, "self")
    shape = _arg_shape(x_val, "gradient 输入")
    if not shape:
        raise LoweringUnsupported("gradient 不支持 0 维输入")
    nd = len(shape)
    spacing = _arg(pa, pk, 1, "spacing", None)
    if _is_node(spacing) or spacing is None:
        spacing = 1.0
    if isinstance(spacing, (list, tuple)):
        raise LoweringUnsupported("gradient 仅支持标量 spacing")
    spacing = float(spacing)
    if spacing <= 0:
        raise LoweringUnsupported(f"gradient spacing={spacing} 非法")
    dim_arg = _arg(pa, pk, 2, "dim", None)
    if dim_arg is None:
        dims = list(range(nd))
    elif isinstance(dim_arg, (list, tuple)):
        dims = [int(d) % nd for d in dim_arg]
    else:
        dims = [int(dim_arg) % nd]
    if idx < 0 or idx >= len(dims):
        raise LoweringUnsupported(f"gradient 输出下标 {idx} 越界（共 {len(dims)} 项）")
    edge = int(_arg(pa, pk, 3, "edge_order", 1))
    if edge not in (1, 2):
        raise LoweringUnsupported(f"gradient edge_order={edge} 暂不支持")
    dim = dims[idx]
    n = int(shape[dim])
    if n < 2 or (edge == 2 and n < 3):
        raise LoweringUnsupported(
            f"gradient dim={dim} 长度 {n} 不足以支持 edge_order={edge}")
    dt = b.out_dtype
    x = _z25_cast(b, _operand(b, x_val, "x"), shape, dt)
    xm, mshape, perm = _z25_move_dim_last(b, x, shape, dim, "gd_mv", dt)
    p1 = tuple(mshape[:-1]) + (1,)
    inv_dx = 1.0 / spacing
    inv_2dx = 0.5 / spacing
    c_inv = b.const(np.float32(inv_dx), "invd", dtype=np.float32)
    c_inv2 = b.const(np.float32(inv_2dx), "inv2d", dtype=np.float32)

    def _scaled(src, c, tag, out=None):
        o = out or b._tmp(tag)
        b.op("Mul", [src, c], output=o, shape=p1, dtype=dt)
        return o

    x0 = _z25_slice_last(b, xm, mshape, 0, 1, "x0", dt)
    x1 = _z25_slice_last(b, xm, mshape, 1, 2, "x1", dt)
    if edge == 2 and n >= 3:
        x2 = _z25_slice_last(b, xm, mshape, 2, 3, "x2", dt)
        # (-3x0 + 4x1 - x2) / (2 dx)
        a = _scaled(x0, b.const(np.float32(-3.0), "m3", dtype=np.float32), "a")
        c4 = _scaled(x1, b.const(np.float32(4.0), "p4", dtype=np.float32), "b")
        c1 = _scaled(x2, b.const(np.float32(-1.0), "m1", dtype=np.float32), "c")
        t = b._tmp("num0")
        b.op("Add", [a, c4], output=t, shape=p1, dtype=dt)
        num0 = b._tmp("num0b")
        b.op("Add", [t, c1], output=num0, shape=p1, dtype=dt)
        edge0 = _scaled(num0, c_inv2, "e0")
    else:
        d0 = b._tmp("d0")
        b.op("Sub", [x1, x0], output=d0, shape=p1, dtype=dt)
        edge0 = _scaled(d0, c_inv, "e0")

    xl = _z25_slice_last(b, xm, mshape, n - 1, n, "xl", dt)
    xl1 = _z25_slice_last(b, xm, mshape, n - 2, n - 1, "xl1", dt)
    if edge == 2 and n >= 3:
        xl2 = _z25_slice_last(b, xm, mshape, n - 3, n - 2, "xl2", dt)
        a = _scaled(xl, b.const(np.float32(3.0), "p3", dtype=np.float32), "a")
        c4 = _scaled(xl1, b.const(np.float32(-4.0), "m4", dtype=np.float32), "b")
        c1 = _scaled(xl2, b.const(np.float32(1.0), "p1", dtype=np.float32), "c")
        t = b._tmp("numl")
        b.op("Add", [a, c4], output=t, shape=p1, dtype=dt)
        numl = b._tmp("numlb")
        b.op("Add", [t, c1], output=numl, shape=p1, dtype=dt)
        edge_l = _scaled(numl, c_inv2, "el")
    else:
        dl = b._tmp("dl")
        b.op("Sub", [xl, xl1], output=dl, shape=p1, dtype=dt)
        edge_l = _scaled(dl, c_inv, "el")

    parts = [edge0]
    if n > 2:
        hi = _z25_slice_last(b, xm, mshape, 2, n, "hi", dt)
        lo = _z25_slice_last(b, xm, mshape, 0, n - 2, "lo", dt)
        di = b._tmp("di")
        b.op("Sub", [hi, lo], output=di, shape=tuple(mshape[:-1]) + (n - 2,), dtype=dt)
        mid = b._tmp("mid")
        b.op("Mul", [di, c_inv2], output=mid,
             shape=tuple(mshape[:-1]) + (n - 2,), dtype=dt)
        parts.append(mid)
    parts.append(edge_l)
    res = _z25_cat(b, parts, len(mshape) - 1, mshape, dt)
    _z25_restore_dim_last(b, res, shape, perm, "gd_rs", dt, out=b.node_name)
    return b.finish()


# ---- diagonal / diag_embed ----

@register("diagonal.default", "diagonal")
def _lower_diagonal(node, weights):
    b = _Builder(node, weights)
    args = node.args
    kw = node.kwargs or {}
    x_val = _arg(args, kw, 0, "self")
    offset = int(_arg(args, kw, 1, "offset", 0))
    shape = _arg_shape(x_val, "diagonal 输入")
    if len(shape) < 2:
        raise LoweringUnsupported(f"diagonal 输入秩 {len(shape)} < 2")
    nd = len(shape)
    d1 = int(_arg(args, kw, 2, "dim1", 0)) % nd
    d2 = int(_arg(args, kw, 3, "dim2", 1)) % nd
    if d1 == d2:
        raise LoweringUnsupported("diagonal dim1 == dim2")
    rows, cols = int(shape[d1]), int(shape[d2])
    if offset >= 0:
        L = min(rows, cols - offset)
        i_idx = np.arange(L, dtype=np.int64)
        j_idx = i_idx + offset
    else:
        L = min(rows + offset, cols)
        j_idx = np.arange(L, dtype=np.int64)
        i_idx = j_idx - offset
    if L <= 0:
        raise LoweringUnsupported(
            f"diagonal offset={offset} 超出矩阵尺寸 ({rows},{cols})")
    dt = b.out_dtype
    x = _z25_cast(b, _operand(b, x_val, "x"), shape, dt)
    others = [i for i in range(nd) if i not in (d1, d2)]
    perm = others + [d1, d2]
    prefix = tuple(int(shape[i]) for i in others)
    if perm != list(range(nd)):
        xt = b._tmp("dg_tr")
        pshape = prefix + (rows, cols)
        b.op("Transpose", [x], output=xt, attrs={"perm": perm},
             shape=pshape, dtype=dt)
    else:
        xt = x
    flat = _reshape_to(b, xt, prefix + (rows * cols,), "dg_flat", dtype=dt)
    lin = (i_idx * cols + j_idx).astype(np.int32)
    idxc = b.const(np.ascontiguousarray(lin), "dg_idx", dtype=np.int32)
    out_shape = prefix + (L,)
    b.op("Gather", [flat, idxc], output=b.node_name,
         attrs={"axis": len(prefix), "batch_dims": 0},
         shape=out_shape, dtype=dt)
    return b.finish()


@register("diag_embed.default", "diag_embed")
def _lower_diag_embed(node, weights):
    b = _Builder(node, weights)
    args = node.args
    kw = node.kwargs or {}
    x_val = _arg(args, kw, 0, "self")
    offset = int(_arg(args, kw, 1, "offset", 0))
    shape = _arg_shape(x_val, "diag_embed 输入")
    if not shape:
        raise LoweringUnsupported("diag_embed 不支持 0 维输入")
    in_rank = len(shape)
    out_rank = in_rank + 1
    d1 = int(_arg(args, kw, 2, "dim1", -2))
    d2 = int(_arg(args, kw, 3, "dim2", -1))
    if d1 < 0:
        d1 += out_rank
    if d2 < 0:
        d2 += out_rank
    if (d1, d2) != (out_rank - 2, out_rank - 1):
        raise LoweringUnsupported(
            f"diag_embed 仅支持默认末尾两维，收到 dim1={d1} dim2={d2} rank={out_rank}")
    L = int(shape[-1])
    prefix = tuple(int(v) for v in shape[:-1])
    M = L + abs(offset)
    if M <= 0:
        raise LoweringUnsupported("diag_embed 输出尺寸为 0")
    dt = b.out_dtype
    x = _z25_cast(b, _operand(b, x_val, "x"), shape, dt)
    zero = b.const(np.asarray(0.0, dtype=np.float32), "z", dtype=np.float32)
    zero_exp = _expand_to(b, zero, (1,), prefix + (1,), dtype=dt)
    padded_shape = prefix + (L + 1,)
    padded = b._tmp("padded")
    b.op("Concat", [x, zero_exp], output=padded, attrs={"axis": in_rank - 1},
         shape=padded_shape, dtype=dt)
    idx = np.full((M, M), L, dtype=np.int32)
    for l in range(L):
        if offset >= 0:
            idx[l, l + offset] = l
        else:
            idx[l - offset, l] = l
    idxc = b.const(np.ascontiguousarray(idx), "dg_map", dtype=np.int32)
    out_shape = prefix + (M, M)
    b.op("Gather", [padded, idxc], output=b.node_name,
         attrs={"axis": in_rank - 1, "batch_dims": 0},
         shape=out_shape, dtype=dt)
    return b.finish()


# ---- 线性代数/成对距离/张量收缩 ----

@register("dot.default", "dot")
def _lower_dot(node, weights):
    b = _Builder(node, weights)
    args = node.args
    kw = node.kwargs or {}
    a_val = _arg(args, kw, 0, "self")
    c_val = _arg(args, kw, 1, "tensor")
    sa = _arg_shape(a_val, "dot a")
    sc = _arg_shape(c_val, "dot b")
    if len(sa) != 1 or len(sc) != 1 or sa[0] != sc[0]:
        raise LoweringUnsupported(f"dot 需要同长度 1D 张量，收到 {sa} 和 {sc}")
    n = int(sa[0])
    dt = b.out_dtype
    a = _z25_cast(b, _operand(b, a_val, "a"), sa, dt)
    c = _z25_cast(b, _operand(b, c_val, "b"), sc, dt)
    prod = b._tmp("prod")
    b.op("Mul", [a, c], output=prod, shape=(n,), dtype=dt)
    b.op("ReduceSum", [prod], output=b.node_name,
         attrs={"axes": [0], "keepdims": 0}, shape=tuple(b.out_shape), dtype=dt)
    return b.finish()


@register("ger.default", "ger")
def _lower_ger(node, weights):
    return _lower_outer(node, weights)


@register("tensordot.default", "tensordot")
def _lower_tensordot(node, weights):
    b = _Builder(node, weights)
    args = node.args
    kw = node.kwargs or {}
    a_val = _arg(args, kw, 0, "self")
    b_val = _arg(args, kw, 1, "other")
    sa = _arg_shape(a_val, "tensordot self")
    sb = _arg_shape(b_val, "tensordot other")
    da = _dims(_arg(args, kw, 2, "dims_self"), "tensordot dims_self")
    db = _dims(_arg(args, kw, 3, "dims_other"), "tensordot dims_other")
    if len(da) != len(db):
        raise LoweringUnsupported(f"tensordot 收缩维数量不一致: {da} vs {db}")
    da = [int(d) % len(sa) for d in da]
    db = [int(d) % len(sb) for d in db]
    if len(set(da)) != len(da) or len(set(db)) != len(db):
        raise LoweringUnsupported("tensordot 收缩维重复")
    for x, y in zip(da, db):
        if int(sa[x]) != int(sb[y]):
            raise LoweringUnsupported(
                f"tensordot 收缩维尺寸不匹配: a{sa}[{x}] vs b{sb}[{y}]")
    dt = b.out_dtype
    a = _z25_cast(b, _operand(b, a_val, "a"), sa, dt)
    c = _z25_cast(b, _operand(b, b_val, "b"), sb, dt)
    free_a = [i for i in range(len(sa)) if i not in set(da)]
    free_b = [i for i in range(len(sb)) if i not in set(db)]
    perm_a = free_a + da
    perm_b = db + free_b
    psa = tuple(int(sa[i]) for i in perm_a)
    psb = tuple(int(sb[i]) for i in perm_b)
    if perm_a != list(range(len(sa))):
        at = b._tmp("td_at")
        b.op("Transpose", [a], output=at, attrs={"perm": perm_a}, shape=psa, dtype=dt)
    else:
        at = a
    if perm_b != list(range(len(sb))):
        bt = b._tmp("td_bt")
        b.op("Transpose", [c], output=bt, attrs={"perm": perm_b}, shape=psb, dtype=dt)
    else:
        bt = c
    Ma = int(np.prod([psa[i] for i in range(len(free_a))])) if free_a else 1
    K = int(np.prod([psa[len(free_a) + i] for i in range(len(da))])) if da else 1
    Kb = int(np.prod([psb[i] for i in range(len(db))])) if db else 1
    Nb = int(np.prod([psb[len(db) + i] for i in range(len(free_b))])) if free_b else 1
    if K != Kb:
        raise LoweringUnsupported(f"tensordot 收缩元素数不匹配: {K} vs {Kb}")
    a2 = _reshape_to(b, at, (Ma, K), "td_a2", dtype=dt)
    b2 = _reshape_to(b, bt, (K, Nb), "td_b2", dtype=dt)
    mm = b._tmp("td_mm")
    b.op("MatMul", [a2, b2], output=mm,
         attrs={"transpose_a": False, "transpose_b": False},
         shape=(Ma, Nb), dtype=dt)
    out_shape = tuple(int(sa[i]) for i in free_a) + tuple(int(sb[i]) for i in free_b)
    if not out_shape:
        b.op("ReduceSum", [mm], output=b.node_name,
             attrs={"axes": [0, 1], "keepdims": 0}, shape=(), dtype=dt)
    else:
        _reshape_to(b, mm, out_shape, "td_out", out=b.node_name, dtype=dt)
    return b.finish()


def _emit_cdist_pair(b: _Builder, a_val, b_val, p: float, out_dtype: str) -> str:
    sa = _arg_shape(a_val, "cdist x1")
    sb = _arg_shape(b_val, "cdist x2")
    if len(sa) not in (2, 3) or len(sb) != len(sa) or sa[-1] != sb[-1]:
        raise LoweringUnsupported(f"cdist 输入形状不支持: {sa} vs {sb}")
    if len(sa) == 2:
        B, P, M = 1, int(sa[0]), int(sa[1])
        R = int(sb[0])
        sa3, sb3 = (1, P, M), (1, R, M)
    else:
        B, P, M = int(sa[0]), int(sa[1]), int(sa[2])
        if int(sb[0]) != B:
            raise LoweringUnsupported(f"cdist 批大小不匹配: {sa} vs {sb}")
        R = int(sb[1])
        sa3, sb3 = sa, sb
    a = _z25_cast(b, _operand(b, a_val, "a"), sa3, out_dtype)
    c = _z25_cast(b, _operand(b, b_val, "b"), sb3, out_dtype)
    a3 = _reshape_to(b, a, (B, P, 1, M), "cd_a", dtype=out_dtype)
    c3 = _reshape_to(b, c, (B, 1, R, M), "cd_b", dtype=out_dtype)
    big = (B, P, R, M)
    a4 = _expand_to(b, a3, (B, P, 1, M), big, dtype=out_dtype)
    c4 = _expand_to(b, c3, (B, 1, R, M), big, dtype=out_dtype)
    diff = b._tmp("cd_diff")
    b.op("Sub", [a4, c4], output=diff, shape=big, dtype=out_dtype)
    if p == 2.0:
        sq = b._tmp("cd_sq")
        b.op("Mul", [diff, diff], output=sq, shape=big, dtype=out_dtype)
        sm = b._tmp("cd_sm")
        b.op("ReduceSum", [sq], output=sm,
             attrs={"axes": [3], "keepdims": 0},
             shape=(B, P, R), dtype=out_dtype)
        res = b._tmp("cd_res")
        b.op("Sqrt", [sm], output=res, shape=(B, P, R), dtype=out_dtype)
    elif p == 1.0:
        ab = b._tmp("cd_abs")
        b.op("Abs", [diff], output=ab, shape=big, dtype=out_dtype)
        res = b._tmp("cd_res")
        b.op("ReduceSum", [ab], output=res,
             attrs={"axes": [3], "keepdims": 0},
             shape=(B, P, R), dtype=out_dtype)
    elif p == float("inf"):
        ab = b._tmp("cd_abs")
        b.op("Abs", [diff], output=ab, shape=big, dtype=out_dtype)
        res = b._tmp("cd_res")
        b.op("ReduceMax", [ab], output=res,
             attrs={"axes": [3], "keepdims": 1},
             shape=(B, P, R, 1), dtype=out_dtype)
        sq = b._tmp("cd_sq")
        b.op("Squeeze", [res], output=sq, attrs={"axes": [3]},
             shape=(B, P, R), dtype=out_dtype)
        res = sq
    else:
        raise LoweringUnsupported(f"cdist 仅支持 p∈{{1,2,inf}}，收到 p={p}")
    if len(sa) == 2:
        return _reshape_to(b, res, (P, R), "cd_out", dtype=out_dtype)
    return res


@register("cdist.default", "cdist")
def _lower_cdist(node, weights):
    b = _Builder(node, weights)
    args = node.args
    kw = node.kwargs or {}
    a_val = _arg(args, kw, 0, "x1")
    c_val = _arg(args, kw, 1, "x2")
    p = float(_arg(args, kw, 2, "p", 2.0))
    dt = b.out_dtype
    res = _emit_cdist_pair(b, a_val, c_val, p, dt)
    _z25_finish_reshape(b, res, b.out_shape, dt)
    return b.finish()


@register("pdist.default", "pdist")
def _lower_pdist(node, weights):
    b = _Builder(node, weights)
    args = node.args
    kw = node.kwargs or {}
    x_val = _arg(args, kw, 0, "self")
    p = float(_arg(args, kw, 1, "p", 2.0))
    shape = _arg_shape(x_val, "pdist 输入")
    if len(shape) != 2 or int(shape[0]) < 2:
        raise LoweringUnsupported(f"pdist 需要 (N>=2, D) 输入，收到 {shape}")
    N = int(shape[0])
    dt = b.out_dtype
    full = _emit_cdist_pair(b, x_val, x_val, p, dt)
    flat = _reshape_to(b, full, (N * N,), "pd_flat", dtype=dt)
    idx = np.asarray([i * N + j for i in range(N) for j in range(i + 1, N)],
                     dtype=np.int32)
    idxc = b.const(np.ascontiguousarray(idx), "pd_idx", dtype=np.int32)
    b.op("Gather", [flat, idxc], output=b.node_name,
         attrs={"axis": 0, "batch_dims": 0}, shape=(int(idx.size),), dtype=dt)
    return b.finish()


# ---- searchsorted / bucketize ----

def _z25_lower_searchsorted(node, weights, seq_pos: int, val_pos: int,
                            is_searchsorted: bool):
    b = _Builder(node, weights)
    args = node.args
    kw = node.kwargs or {}
    seq_val = _arg(args, kw, seq_pos, "sorted_sequence")
    val_val = _arg(args, kw, val_pos, "self" if not is_searchsorted else "values")
    if is_searchsorted and kw.get("sorter") is not None:
        raise LoweringUnsupported("searchsorted 带 sorter 暂不展开")
    right = bool(_arg(args, kw, 2 if is_searchsorted else 2, "right", False))
    if is_searchsorted:
        side = kw.get("side")
        if side == "left":
            right = False
        elif side == "right":
            right = True
    seq_shape = _arg_shape(seq_val, "searchsorted sorted_sequence")
    val_shape = _arg_shape(val_val, "searchsorted values")
    if len(seq_shape) != 1:
        raise LoweringUnsupported(f"searchsorted 边界必须是 1D，收到 {seq_shape}")
    K = int(seq_shape[0])
    out_shape = tuple(int(v) for v in b.out_shape)
    # 选择公共浮点 dtype：两侧都是 f16 才走 f16，其余统一 f32。
    d_seq = _z25_val_dtype(seq_val)
    d_val = _z25_val_dtype(val_val)
    dt = "float16" if (d_seq == "float16" and d_val == "float16") else "float32"
    val = _operand(b, val_val, "x")
    seq = _operand(b, seq_val, "seq")
    val = _z25_cast(b, val, val_shape, dt)
    seq = _z25_cast(b, seq, seq_shape, dt)
    if K == 0:
        z = b.const(np.zeros(out_shape, dtype=np.float32), "zero", dtype=np.float32)
        zi = _z25_cast(b, z, out_shape, "int32")
        b.op("Identity", [zi], output=b.node_name, shape=out_shape, dtype="int32")
        return b.finish()
    full_shape = out_shape + (K,)
    seq_t = (1,) * len(out_shape) + (K,)
    if tuple(seq_shape) != seq_t:
        seq_r = _reshape_to(b, seq, seq_t, "ss_seq", dtype=dt)
    else:
        seq_r = seq
    val_t = out_shape + (1,)
    if tuple(val_shape) != val_t:
        val_r = _reshape_to(b, val, val_t, "ss_val", dtype=dt)
    else:
        val_r = val
    seq_e = _expand_to(b, seq_r, seq_t, full_shape, dtype=dt)
    val_e = _expand_to(b, val_r, val_t, full_shape, dtype=dt)
    d = b._tmp("ss_d")
    b.op("Sub", [val_e, seq_e], output=d, shape=full_shape, dtype=dt)
    big = b.const(np.float32(_MASK_BIG), "big", dtype=np.float32)
    sc = b._tmp("ss_sc")
    b.op("Mul", [d, big], output=sc, shape=full_shape, dtype=dt)
    if right:
        one = b.const(np.float32(1.0), "one", dtype=np.float32)
        sh = b._tmp("ss_sh")
        b.op("Add", [sc, one], output=sh, shape=full_shape, dtype=dt)
        cur = sh
    else:
        cur = sc
    mask = b._tmp("ss_mask")
    b.op("Clip", [cur], output=mask, attrs={"min": 0.0, "max": 1.0},
         shape=full_shape, dtype=dt)
    if dt != "float32":
        mask = _z25_cast(b, mask, full_shape, "float32")
    sm = b._tmp("ss_sum")
    b.op("ReduceSum", [mask], output=sm,
         attrs={"axes": [len(full_shape) - 1], "keepdims": 0},
         shape=out_shape, dtype="float32")
    ii = b._tmp("ss_i")
    b.op("Cast", [sm], output=ii, attrs={"to": 6}, shape=out_shape, dtype="int32")
    b.op("Identity", [ii], output=b.node_name, shape=out_shape, dtype="int32")
    return b.finish()


@register("searchsorted.Tensor", "searchsorted")
def _lower_searchsorted(node, weights):
    return _z25_lower_searchsorted(node, weights, 0, 1, True)


@register("bucketize.Tensor", "bucketize")
def _lower_bucketize(node, weights):
    return _z25_lower_searchsorted(node, weights, 1, 0, False)


# ---- take_along_dim ----

@register("take_along_dim.default", "take_along_dim")
def _lower_take_along_dim(node, weights):
    b = _Builder(node, weights)
    args = node.args
    kw = node.kwargs or {}
    x_val = _arg(args, kw, 0, "self")
    idx_val = _arg(args, kw, 1, "indices")
    dim_arg = _arg(args, kw, 2, "dim", None)
    xs = _arg_shape(x_val, "take_along_dim input")
    ixs = _arg_shape(idx_val, "take_along_dim indices")
    out_shape = tuple(int(v) for v in b.out_shape)
    dt = b.out_dtype
    x = _z25_cast(b, _operand(b, x_val, "x"), xs, dt)
    idx = _operand(b, idx_val, "idx")
    idt = b.dtypes.get(idx) or _z25_val_dtype(idx_val)
    if idt != "int32":
        idx = _z25_cast(b, idx, ixs, "int32")
    if dim_arg is None:
        n = int(np.prod(xs)) if xs else 1
        flat = _reshape_to(b, x, (n,), "ta_flat", dtype=dt)
        if tuple(ixs) != (int(np.prod(out_shape)) if out_shape else 1,):
            idx = _reshape_to(b, idx, (int(np.prod(out_shape)),), "ta_idx", dtype="int32")
        g = b._tmp("ta_g")
        b.op("Gather", [flat, idx], output=g, attrs={"axis": 0, "batch_dims": 0},
             shape=(int(np.prod(out_shape)),), dtype=dt)
        _z25_finish_reshape(b, g, out_shape, dt)
        return b.finish()
    if len(xs) != len(ixs) or len(xs) == 0:
        raise LoweringUnsupported(f"take_along_dim 秩不匹配: {xs} vs {ixs}")
    dim = int(dim_arg) % len(xs)
    if tuple(ixs) != out_shape:
        # torch.gather 输出形状就是 indices 形状；这里只接受 meta 直接一致
        if int(np.prod(ixs)) != int(np.prod(out_shape)):
            raise LoweringUnsupported(f"take_along_dim 索引形状不支持: {ixs} -> {out_shape}")
    for d in range(len(xs)):
        if d == dim:
            continue
        if int(xs[d]) < int(ixs[d]):
            raise LoweringUnsupported(
                f"take_along_dim 非目标维尺寸不足: input{xs} idx{ixs} dim={dim}")
    if tuple(ixs) != out_shape:
        idx = _reshape_to(b, idx, out_shape, "ta_idx", dtype="int32")
    strides = [1] * len(xs)
    for d in range(len(xs) - 2, -1, -1):
        strides[d] = strides[d + 1] * int(xs[d + 1])
    base = np.zeros(out_shape, dtype=np.int64)
    for d in range(len(xs)):
        if d == dim:
            continue
        arr = np.arange(int(out_shape[d]), dtype=np.int64) * strides[d]
        sh = [1] * len(out_shape)
        sh[d] = int(out_shape[d])
        base = base + arr.reshape(sh)
    stride_dim = strides[dim]
    lin = idx
    if stride_dim != 1:
        sc = b.const(np.asarray(stride_dim, dtype=np.int32), "ta_sc", dtype=np.int32)
        lm = b._tmp("ta_mul")
        b.op("Mul", [lin, sc], output=lm, shape=out_shape, dtype="int32")
        lin = lm
    if np.any(base != 0):
        bc = b.const(np.ascontiguousarray(base.astype(np.int32)), "ta_base", dtype=np.int32)
        la = b._tmp("ta_add")
        b.op("Add", [lin, bc], output=la, shape=out_shape, dtype="int32")
        lin = la
    nin = int(np.prod(xs)) if xs else 1
    flat = _reshape_to(b, x, (nin,), "ta_flat", dtype=dt)
    b.op("Gather", [flat, lin], output=b.node_name,
         attrs={"axis": 0, "batch_dims": 0}, shape=out_shape, dtype=dt)
    return b.finish()


# ---- pixel_unshuffle / channel_shuffle / trilinear upsample ----

@register("pixel_unshuffle.default", "pixel_unshuffle")
def _lower_pixel_unshuffle(node, weights):
    b = _Builder(node, weights)
    args = node.args
    kw = node.kwargs or {}
    x_val = _arg(args, kw, 0, "self")
    r = int(_arg(args, kw, 1, "downscale_factor"))
    shape = _arg_shape(x_val, "pixel_unshuffle 输入")
    if len(shape) != 4:
        raise LoweringUnsupported(f"pixel_unshuffle 仅支持 4D，收到 {shape}")
    if r <= 0:
        raise LoweringUnsupported(f"pixel_unshuffle downscale_factor={r} 非法")
    n, c, h, w = (int(v) for v in shape)
    if h % r or w % r:
        raise LoweringUnsupported(f"pixel_unshuffle H/W={h}/{w} 不能被 {r} 整除")
    dt = b.out_dtype
    x = _z25_cast(b, _operand(b, x_val, "x"), shape, dt)
    mid = _reshape_to(b, x, (n, c, h // r, r, w // r, r), "pu_mid", dtype=dt)
    tr = b._tmp("pu_tr")
    b.op("Transpose", [mid], output=tr, attrs={"perm": [0, 1, 3, 5, 2, 4]},
         shape=(n, c, r, r, h // r, w // r), dtype=dt)
    _reshape_to(b, tr, (n, c * r * r, h // r, w // r), "pu_out",
                out=b.node_name, dtype=dt)
    return b.finish()


@register("channel_shuffle.default", "channel_shuffle")
def _lower_channel_shuffle(node, weights):
    b = _Builder(node, weights)
    args = node.args
    kw = node.kwargs or {}
    x_val = _arg(args, kw, 0, "self")
    groups = int(_arg(args, kw, 1, "groups"))
    shape = _arg_shape(x_val, "channel_shuffle 输入")
    if len(shape) < 2:
        raise LoweringUnsupported(f"channel_shuffle 输入秩 {len(shape)} < 2")
    c = int(shape[1])
    if groups <= 0 or c % groups:
        raise LoweringUnsupported(f"channel_shuffle C={c} 不能被 groups={groups} 整除")
    dt = b.out_dtype
    x = _z25_cast(b, _operand(b, x_val, "x"), shape, dt)
    rest = tuple(int(v) for v in shape[2:])
    mid_shape = (int(shape[0]), groups, c // groups) + rest
    mid = _reshape_to(b, x, mid_shape, "cs_mid", dtype=dt)
    perm = [0, 2, 1] + list(range(3, len(shape) + 1))
    tr_shape = (int(shape[0]), c // groups, groups) + rest
    tr = b._tmp("cs_tr")
    b.op("Transpose", [mid], output=tr, attrs={"perm": perm}, shape=tr_shape, dtype=dt)
    _reshape_to(b, tr, tuple(int(v) for v in shape), "cs_out",
                out=b.node_name, dtype=dt)
    return b.finish()


@register("upsample_trilinear3d.vec", "upsample_trilinear3d.default",
          "upsample_trilinear3d")
def _lower_upsample_trilinear(node, weights):
    return _lower_upsample(node, weights, "linear")


# ---- affine_grid_generator（2D/3D 通用坐标栅格） ----

@register("affine_grid_generator.default", "affine_grid_generator")
def _lower_affine_grid_generator(node, weights):
    b = _Builder(node, weights)
    args = node.args
    kw = node.kwargs or {}
    theta_val = _arg(args, kw, 0, "theta")
    size_raw = _arg(args, kw, 1, "size")
    align = bool(_arg(args, kw, 2, "align_corners", False))
    tshape = _arg_shape(theta_val, "affine_grid theta")
    if len(tshape) != 3:
        raise LoweringUnsupported(f"affine_grid theta 需 3D，收到 {tshape}")
    N, Dout = int(tshape[0]), int(tshape[1])
    in_dim = Dout + 1
    if Dout not in (2, 3) or int(tshape[2]) != in_dim:
        raise LoweringUnsupported(f"affine_grid theta 形状不支持: {tshape}")
    size = [int(v) for v in size_raw]
    if len(size) != Dout + 2 or size[0] != N:
        # size 也可显式给出 [N,C,*spatial]；按 theta 批大小取 N
        if len(size) == Dout + 2:
            if int(size[0]) != N:
                raise LoweringUnsupported(f"affine_grid theta batch={N} 与 size={size} 不符")
        else:
            raise LoweringUnsupported(f"affine_grid size 长度非法: {size}")
    spatial = [int(v) for v in size[2:]]
    if any(v <= 0 for v in spatial):
        raise LoweringUnsupported(f"affine_grid 空间尺寸非法: {spatial}")

    def _axis_coord(n: int):
        if n <= 1:
            return np.zeros(1, dtype=np.float64)
        if align:
            return np.linspace(-1.0, 1.0, n, dtype=np.float64)
        return (np.arange(n, dtype=np.float64) * 2.0 + 1.0) / n - 1.0

    if Dout == 2:
        H, W = spatial
        xs = _axis_coord(W)
        ys = _axis_coord(H)
        # grid 顺序 (N, H, W, 2)，每列 [x(w), y(h), 1]
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        base = np.stack([gx.reshape(-1), gy.reshape(-1),
                         np.ones(H * W, dtype=np.float64)], axis=0)
        out_shape = (N, H, W, 2)
    else:
        D, H, W = spatial
        xs = _axis_coord(W)
        ys = _axis_coord(H)
        zs = _axis_coord(D)
        gz, gy, gx = np.meshgrid(zs, ys, xs, indexing="ij")
        base = np.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1),
                         np.ones(D * H * W, dtype=np.float64)], axis=0)
        out_shape = (N, D, H, W, 3)
    HW = base.shape[1]
    dt = b.out_dtype
    theta = _z25_cast(b, _operand(b, theta_val, "theta"), tshape, dt)
    cdt = np.float16 if dt == "float16" else np.float32
    base_c = b.const(np.ascontiguousarray(base.astype(cdt)), "ag_base", dtype=cdt)
    mm = b._tmp("ag_mm")
    b.op("MatMul", [theta, base_c], output=mm,
         attrs={"transpose_a": False, "transpose_b": False},
         shape=(N, Dout, HW), dtype=dt)
    tr = b._tmp("ag_tr")
    b.op("Transpose", [mm], output=tr, attrs={"perm": [0, 2, 1]},
         shape=(N, HW, Dout), dtype=dt)
    _reshape_to(b, tr, out_shape, "ag_out", out=b.node_name, dtype=dt)
    return b.finish()


# ---- adaptive_max_pool1d/2d/3d（values + indices，任意输出网格） ----

def _lower_adaptive_max_pool_getitem(node, weights, producer, idx: int):
    b = _Builder(node, weights)
    args = producer.args
    kw = getattr(producer, "kwargs", None) or {}
    key = _op_key(producer)
    x_val = _arg(args, kw, 0, "input")
    out_raw = _arg(args, kw, 1, "output_size")
    shape = _arg_shape(x_val, "adaptive_max_pool 输入")
    sp = 1 if key.startswith("adaptive_max_pool1d") else (
        2 if key.startswith("adaptive_max_pool2d") else 3)
    if len(shape) not in (sp + 1, sp + 2):
        raise LoweringUnsupported(f"{key} 输入秩不支持: {shape}")
    if isinstance(out_raw, (list, tuple)):
        outs = [int(v) for v in out_raw]
    else:
        outs = [int(out_raw)]
    if len(outs) == 1 and sp > 1:
        outs = outs * sp
    if len(outs) != sp or any(v <= 0 for v in outs):
        raise LoweringUnsupported(f"{key} output_size 非法: {out_raw!r}")
    if idx not in (0, 1):
        raise LoweringUnsupported(f"{key} 输出下标 {idx} 非法")
    in_sp = tuple(int(v) for v in shape[-sp:])
    prefix = tuple(int(v) for v in shape[:-sp])
    spatial_axes = list(range(len(shape) - sp, len(shape)))
    x_dt = _z25_float_dtype(x_val)
    x = _z25_cast(b, _operand(b, x_val, "x"), shape, x_dt)
    out_dt = x_dt if idx == 0 else "int32"
    in_strides = [1] * sp
    for d in range(sp - 2, -1, -1):
        in_strides[d] = in_strides[d + 1] * int(in_sp[d + 1])

    cells: dict[tuple, str] = {}
    for coord in np.ndindex(*outs):
        starts = [int(coord[d]) * int(in_sp[d]) // int(outs[d]) for d in range(sp)]
        ends = [((int(coord[d]) + 1) * int(in_sp[d]) + int(outs[d]) - 1) // int(outs[d])
                for d in range(sp)]
        if any(ends[d] <= starts[d] for d in range(sp)):
            raise LoweringUnsupported(
                f"{key} 自适应窗口为空: coord={coord} in={in_sp} out={outs}")
        region = tuple(ends[d] - starts[d] for d in range(sp))
        rshape = prefix + region
        cell = b._tmp(f"ap_{'_'.join(str(c) for c in coord)}")
        _add_slice_op(b, x, starts, ends, spatial_axes, [1] * sp,
                      output=cell, shape=rshape, dtype=x_dt)
        if idx == 0:
            rm = b._tmp(f"am_{'_'.join(str(c) for c in coord)}")
            b.op("ReduceMax", [cell], output=rm,
                 attrs={"axes": spatial_axes, "keepdims": 1},
                 shape=prefix + (1,) * sp, dtype=x_dt)
            cells[tuple(coord)] = rm
        else:
            R = int(np.prod(region))
            flat = _reshape_to(b, cell, prefix + (R,), "ap_flat", dtype=x_dt)
            am = b._tmp(f"ai_{'_'.join(str(c) for c in coord)}")
            b.op("ArgMax", [flat], output=am,
                 attrs={"axis": len(prefix), "keepdims": 1},
                 shape=prefix + (1,), dtype="int32")
            offs = np.empty(R, dtype=np.int64)
            for lin in range(R):
                mult = np.unravel_index(lin, region)
                offs[lin] = sum((starts[d] + int(mult[d])) * in_strides[d]
                                for d in range(sp))
            oc = b.const(np.ascontiguousarray(offs.astype(np.int32)),
                         "ap_off", dtype=np.int32)
            gi = b._tmp(f"ag_{'_'.join(str(c) for c in coord)}")
            b.op("Gather", [oc, am], output=gi,
                 attrs={"axis": 0, "batch_dims": 0},
                 shape=prefix + (1,), dtype="int32")
            cells[tuple(coord)] = _reshape_to(
                b, gi, prefix + (1,) * sp, "ap_idx", dtype="int32")

    def _combine(level: int, coords: tuple) -> str:
        if level == sp:
            return cells[coords]
        parts = [_combine(level + 1, coords + (k,)) for k in range(int(outs[level]))]
        axis = -(sp - level)
        new_shape = prefix + (1,) * level + tuple(int(v) for v in outs[level:])
        return _z25_cat(b, parts, axis, new_shape, out_dt)

    res = _combine(0, ())
    _z25_finish_reshape(b, res, b.out_shape, out_dt)
    return b.finish()

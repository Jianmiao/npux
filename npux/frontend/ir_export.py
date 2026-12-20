"""NPGraph → OpenVINO IR (v11) 序列化器。

为什么自己写而不是用 openvino 的 Python API 造图：那等于把前端重新绑回
OpenVINO，自研后端就退化成「OpenVINO 的一个调用方」。这里只借 IR 的**文件格式**
（开源、稳定、文档齐全），图本身完全由我们的 IR 生成。

产出：
  xml     —— 网络结构
  weights —— 权重二进制，Const 层用 offset/size 引用

VCL 只吃这两样拼出来的内存包（见 npux/vcl.py: pack_ir）。
"""

from __future__ import annotations

import os
import struct
from xml.sax.saxutils import escape, quoteattr

import numpy as np

# dtype -> (IR element_type, IR precision)
PRECISION = {
    "float16": ("f16", "FP16"),
    "bfloat16": ("bf16", "BF16"),
    "float32": ("f32", "FP32"),
    "int8": ("i8", "I8"),
    "uint8": ("u8", "U8"),
    "int32": ("i32", "I32"),
    "int64": ("i64", "I64"),
    "bool": ("boolean", "BOOL"),
}

ALIGN = 64

# 直通白名单：这些算子尚未写专用导出器，但层名与 vpux 方言同名，
# 先按原名发出去，由 QueryNetwork + 数值对拍决定它到底算不算支持。
_PASSTHROUGH_TYPES = frozenset({
    "LeakyRelu", "Elu", "Selu", "HardSigmoid", "HardSwish", "Softplus", "Softsign",
    "Sign", "Floor", "Ceil", "Round", "Reciprocal", "PRelu", "LRN",
    "Cos", "Sin", "Tan", "Asin", "Acos", "Atan",
    "AveragePool", "ReduceProd", "ArgMax", "ArgMin", "LogSoftmax",
    "Split", "Expand", "Tile", "Pad", "GatherElements", "ScatterND", "NonZero",
    "CumSum", "Range", "ConstantOfShape", "Size", "Trilu", "TopK",
    "Where", "Equal", "Greater", "Less", "Not",
    "BatchNormalization", "InstanceNormalization", "GroupNormalization",
    "ConvTranspose", "DepthToSpace", "SpaceToDepth",
    "Resize", "RoiAlign", "QuantizeLinear", "DequantizeLinear", "LSTM", "GRU",
    "GridSample", "NonMaxSuppression",
})

# 外部图算子名 -> IR 布局层名（词汇不同但语义相同，改名即可）。
# 映射来自历史实测对照，不是猜的（记录见 docs/roadmap.md）。
_LAYER_VERSION = {"LogSoftmax": 5, "GatherElements": 6, "ScatterNDUpdate": 11,
                  "CumSum": 3, "TopK": 11, "GroupNormalization": 12, "MVN": 6,
                  "Pad": 12, "Interpolate": 11, "RoiAlign": 9, "ROIAlign": 9, "NonZero": 3}

_IR_LAYER_RENAME = {
    "Ceil": "Ceiling",
    "AveragePool": "AvgPool",
    "HardSwish": "HSwish",
    "Softplus": "SoftPlus",
    "Softsign": "SoftSign",
    "Cast": "Convert",
    "Where": "Select",
    "Not": "LogicalNot",
    "Expand": "Broadcast",
    "ScatterND": "ScatterNDUpdate",
    "PRelu": "PReLU",
    "Resize": "Interpolate",
    "ConvTranspose": "ConvolutionBackpropData",
    "ArgMax": None,      # 需 TopK+Squeeze，走专门导出器
    "ArgMin": None,
    "BatchNormalization": None,
    "Reciprocal": None,  # 需 Divide(1, x)
    "LeakyRelu": None,   # 需 PReLU + slope 常量
}

# 外部图属性名 -> IR 属性名（vgpu/vpux 用的是 keep_dims 与负斜率这类叫法）
_IR_ATTR_RENAME = {
    "kernel_shape": "kernel",
    "blocksize": "block_size",
    "keepdims": "keep_dims",
    "alpha": "negative_slope",   # LeakyRelu/PRelu 专属；Elu/Selu 的 alpha 另有语义
}


class IrExportError(RuntimeError):
    pass


def _ir_attrs(op) -> dict:
    """把外部图 attrs 转成 IR data 属性（只做名字映射，不发明语义）。"""
    out = {}
    for k, v in (op.attrs or {}).items():
        if k == "alpha" and op.type in ("Elu", "Selu", "HardSigmoid"):
            out["alpha"] = v
            continue
        nk = _IR_ATTR_RENAME.get(k, k)
        if isinstance(v, (list, tuple)):
            out[nk] = list(v)
        else:
            out[nk] = v
    return out


def _fmt_dims(shape) -> str:
    # 0 维标量在 OV IR 里写成空串（实测 OV 自己就是这样），不能写 "1"
    return ", ".join(str(int(d)) for d in shape)


def _attr_str(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return ",".join(str(int(x)) if isinstance(x, (int, np.integer)) else str(x) for x in v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, float):
        return repr(float(v))
    return str(v)


class _Layer:
    __slots__ = ("id", "name", "type", "version", "data", "layer_attrs", "inputs",
                 "outputs", "port_names", "out_names")

    def __init__(self, lid: int, name: str, ltype: str,
                 data: dict | None = None, layer_attrs: dict | None = None):
        self.id = lid
        self.name = name
        self.type = ltype
        self.version = "opset1"   # Slice/Gather 必须是 opset8
        self.data = dict(data or {})
        self.layer_attrs = dict(layer_attrs or {})
        self.inputs = []          # [(tensor_name, shape, dtype)]
        self.outputs = []         # [(tensor_name, shape, dtype)]
        self.port_names = []      # 与 outputs 对齐，可空
        self.out_names = []       # Result 层用


class IrExporter:
    """把一张静态 NPGraph 导出成 IR v11。"""

    def __init__(self, weight_dtype: str = "float16", net_version: int = 11,
                 net_name: str | None = None, external_weights=None):
        self.weight_dtype = weight_dtype
        self.net_version = net_version
        self.net_name = net_name
        self.passthrough = True
        self.passthrough_used: list[str] = []
        # 外置权重：这些 graph.weights 里的张量不落 Const，而是发成图的 Parameter
        # 输入端口（裸权重 blob，不含权重字节）；运行期把 host 池地址绑到端口上。
        self.external_weights = set(external_weights or ())
        self._external_set: set[str] = set()
        self._reset()

    def _reset(self):
        self._layers: list[_Layer] = []
        self._producer: dict[str, tuple[int, int, str, tuple]] = {}  # tensor -> (lid, port, dtype, shape)
        self._bin = bytearray()
        self._graph = None
        self._consts: dict[str, str] = {}
        self._const_vals: dict[str, np.ndarray] = {}
        self.fold_log: dict[str, int] = {}

    # ------------------------------------------------------------- 基础
    @property
    def _next_id(self) -> int:
        return len(self._layers)

    def _new_layer(self, ltype, name, data=None, layer_attrs=None) -> _Layer:
        lay = _Layer(self._next_id, name, ltype, data, layer_attrs)
        v = _LAYER_VERSION.get(ltype)
        if v:
            # vpux 按每层声明的 opset 版本校验算子存在性，版本写错就报
            # "Opset opset1 doesn't contain the operation with type: X"
            lay.version = f"opset{v}"
        self._layers.append(lay)
        return lay

    def _norm_dtype(self, dtype: str) -> str:
        """整图精度统一：f16 档里所有浮点端口都写 f16，f32 档里都写 f32。

        外部图 value_info 常把中间张量记成 f32，而常量已按 weight_dtype 转成
        f16；不统一的话 OV 校验会直接报 elementwise 混型（实测 Add(f32, f16)）。
        """
        d = str(dtype)
        # bool 也并进整图浮点精度：数值掩码模式下布尔链就是 0/1 的浮点，真正的
        # boolean 端口 vpux 建不出来（"Failed to find BOOLEAN"）。
        is_float = d in ("float32", "float64", "float16", "bfloat16", "bool")
        if not is_float:
            return d
        return "float16" if self.weight_dtype == "float16" else "float32"

    # 这些层只搬数据不改元素类型，输出精度必须跟着输入走。此前一律按 weight_dtype
    # 绑定，构造函数里传错（或图里本来记的是整数）时会把 mask/索引链写成 f16 或 i32，
    # 编译器随后报 element type 不匹配 / 索引不是整数（X18 连续踩了两次）。
    _DTYPE_PRESERVING = frozenset({
        "Expand", "Broadcast", "Reshape", "Squeeze", "Unsqueeze", "Transpose", "Slice",
        "Concat", "Split", "Gather", "GatherElements", "Tile", "Identity", "StridedSlice",
    })

    _INT_TYPES = frozenset({"int32", "int64", "int8", "uint8"})

    def _bind_out(self, lay: _Layer, tensor: str, shape, dtype: str, port_names=None):
        # 图里显式声明成整数的张量（位置 id / 索引链）必须保住整数端口：vpux 的
        # Gather/TopK 索引端口只接受整数，一旦被整图浮点覆盖就报
        # "Indices element type must be of an integral number type"。
        decl = None
        g = getattr(self, "_graph", None)
        if g is not None:
            decl = (getattr(g, "dtypes", {}) or {}).get(tensor)
        forced = (getattr(self, "_const_dtype", {}) or {}).get(tensor)
        if forced is not None:
            dtype = forced
        elif decl in self._INT_TYPES:
            dtype = decl
        elif getattr(lay, "type", None) in self._DTYPE_PRESERVING and lay.inputs:
            dtype = lay.inputs[0][2]
        dtype = self._norm_dtype(dtype)
        port = len(lay.inputs) + len(lay.outputs)
        lay.outputs.append((tensor, tuple(shape), dtype))
        lay.port_names.append(port_names)
        self._producer[tensor] = (lay.id, port, dtype, tuple(shape))

    def _tref(self, tensor: str):
        """返回 (layer_id, port_id, shape, dtype)。"""
        if tensor not in self._producer and tensor in self._const_vals:
            # 常量也可以被当普通输入引用（如 Trilu 的 input0 是一个 Constant 全 1
            # 矩阵）。此前只有 _ensure_const 的路径会落 Const 层，直接 _tref 会
            # 误判成“图不完整”。这里统一兜底，让常量在首次被引用时落层。
            self._const(tensor, self._const_vals[tensor])
        if tensor not in self._producer:
            raise IrExportError(f"张量 {tensor!r} 没有生产者（图不完整或前端漏了节点）")
        lid, port, dtype, shape = self._producer[tensor]
        return lid, port, shape, dtype

    def _shape_of(self, tensor: str) -> tuple:
        return self._tref(tensor)[2]

    def _dtype_of(self, tensor: str) -> str:
        return self._tref(tensor)[3]

    def _append_weight(self, arr: np.ndarray) -> tuple[int, int]:
        blob = np.ascontiguousarray(arr).tobytes()
        pad = (-len(self._bin)) % ALIGN
        if pad:
            self._bin.extend(b"\x00" * pad)
        offset = len(self._bin)
        self._bin.extend(blob)
        return offset, len(blob)

    def _const(self, name_hint: str, array: np.ndarray, force_dtype: str | None = None) -> str:
        """造一个 Const 层，返回张量名。相同内容的常量只造一次。"""
        arr = np.asarray(array)
        # 0 维标量必须保住 ndim=0：np.ascontiguousarray 会把 () 拉成 (1,)，
        # 而 vpux 的 Selu/HardSigmoid/Split 明确要求标量输入，shape 一变就报
        # "A scalar is expected for the 'alpha' input. Got: [1]"
        if arr.ndim:
            arr = np.ascontiguousarray(arr)
        if self.weight_dtype == "float16" and arr.dtype in (np.float32, np.float64):
            # X38（GPT-Neo 的 torch.finfo(dtype).min 注意力掩码常量）：
            # ±3.4e38 直接 astype(f16) 会变 ±inf，随后 where 的 (a-c)*m 产生
            # inf-inf=NaN。f16 溢出的有限值先夹到 30000（与前端 _safe_f16_scalar
            # 一致），确保落盘常量不会变成无穷。
            if arr.size:
                bad = np.abs(arr.astype(np.float64)) > 65504.0
                if bad.any():
                    a64 = arr.astype(np.float64)
                    arr = np.where(bad, np.sign(a64) * 30000.0, a64)
            arr = arr.astype(np.float16)
        if array.ndim == 0:
            arr = arr.reshape(())
        key = f"{name_hint}|{arr.dtype}|{arr.shape}"
        if key in self._consts:
            return self._consts[key]

        if force_dtype:
            arr = arr.astype(force_dtype)
        elif arr.dtype == np.int64:
            # 图内已统一降位（由 export_ir 边界统一降位）
            arr = arr.astype(np.int32)
        offset, size = self._append_weight(arr)
        # Const 的实际写入精度必须和端口一致：i64 会被降成 i32 落盘，端口若还按
        # graph.dtypes 声明 I64，vpux 里就是「常量 i32 / 端口 i64」不一致，
        # TileActShaveKernelTask 直接失败（T5 的 Broadcast 形状常量踩的就是这个）。
        if not hasattr(self, "_const_dtype"):
            self._const_dtype = {}
        self._const_dtype[name_hint] = str(arr.dtype)
        et, _ = PRECISION.get(str(arr.dtype), ("f32", "FP32"))
        lay = self._new_layer("Const", f"{name_hint}",
                              data={"element_type": et,
                                    "shape": arr.shape if arr.ndim else "",
                                    "offset": offset, "size": size})
        self._bind_out(lay, name_hint, arr.shape, str(arr.dtype))
        self._consts[key] = name_hint
        return name_hint

    def _ensure_const(self, name: str):
        """常量张量在被当输入引用时才落成 Const 层，避免导出无用权重。"""
        if name in self._producer:
            return
        arr = self._const_vals.get(name)
        if arr is None:
            raise IrExportError(f"张量 {name!r} 既没有生产者也不是常量，图不完整")
        self._const(name, arr)

    # ------------------------------------------------------------- 算子
    def _emit_topk(self, op):
        """TopK → vpux TopK。K 必须是 0 维 I64 标量（1-D [k] 会被拒绝）。

        K 通常是 Constant(shape=[1])，这里读出数值后重新造成标量；
        索引输出在图内是 i32，边界由 loader 转 int64。
        """
        in_shape = self._shape_of(op.inputs[0])
        k = int(self._const_arr(op, 1, default=[1])[0])
        axis = int(op.attrs.get("axis", -1)) % len(in_shape)
        largest = bool(int(op.attrs.get("largest", 1)))
        srt = bool(int(op.attrs.get("sorted", 1)))
        kname = self._const(f"{op.name}/k",
                            np.asarray(k, dtype=np.int64).reshape(()), force_dtype="int64")
        lay = self._new_layer("TopK", op.name,
                              data={"axis": axis, "mode": "max" if largest else "min",
                                    "sort": "value" if srt else "none",
                                    "index_element_type": "i32", "stable": False})
        lay.version = "opset11"
        self._bind_inputs(lay, [op.inputs[0], kname])
        out_shape = list(in_shape)
        out_shape[axis] = k
        # 直接绑到层端口 —— vpux 的 opset1 里没有 Identity 这个层名
        vname = op.outputs[0] if op.outputs and op.outputs[0] else f"{op.name}/values"
        self._bind_out(lay, vname, tuple(out_shape), self._dtype_of(op.inputs[0]))
        if len(op.outputs) > 1:
            iname = op.outputs[1] if op.outputs[1] else f"{op.name}/indices"
            self._bind_out(lay, iname, tuple(out_shape), "int32")

    def _norm_core(self, op, src, shape, axes, eps, scale_name=None, bias_name=None):
        """均值/方差归一化，全用已验证的层：ReduceMean/Subtract/Multiply/Add/Sqrt/Divide。

        MVN 那条路（OV 自己的 IR 用它）在 vpux 报 index '1' out of range，
        改成拆开算更稳，代价是多 4 个层。
        """
        n = len(shape)
        ax = self._const(f"{op.name}/axes",
                         np.asarray(axes, dtype=np.int64).reshape((len(axes),)), force_dtype="int64")

        def rmean(inp, tag):
            lay = self._new_layer("ReduceMean", f"{op.name}/{tag}", data={"keep_dims": True})
            self._bind_inputs(lay, [inp, ax])
            out = f"{op.name}/{tag}"
            self._bind_out(lay, out, tuple(shape), self.weight_dtype)
            return out

        mean = rmean(src, "mean")
        sub = self._new_layer("Subtract", f"{op.name}/xc")
        self._bind_inputs(sub, [src, mean])
        xc = f"{op.name}/xc"
        self._bind_out(sub, xc, tuple(shape), self.weight_dtype)
        sq = self._new_layer("Multiply", f"{op.name}/sq")
        self._bind_inputs(sq, [xc, xc])
        sqo = f"{op.name}/sq"
        self._bind_out(sq, sqo, tuple(shape), self.weight_dtype)
        var = rmean(sqo, "var")
        ec = self._const(f"{op.name}/eps", np.asarray(eps, dtype=np.float32).reshape(()),
                         force_dtype=self.weight_dtype)
        ad = self._new_layer("Add", f"{op.name}/ve")
        self._bind_inputs(ad, [var, ec])
        ve = f"{op.name}/ve"
        self._bind_out(ad, ve, tuple(shape), self.weight_dtype)
        srt = self._new_layer("Sqrt", f"{op.name}/std")
        self._bind_inputs(srt, [ve])
        std = f"{op.name}/std"
        self._bind_out(srt, std, tuple(shape), self.weight_dtype)
        dv = self._new_layer("Divide", f"{op.name}/nrm")
        self._bind_inputs(dv, [xc, std])
        cur = f"{op.name}/nrm"
        self._bind_out(dv, cur, tuple(shape), self.weight_dtype)
        bshape = (1, shape[1]) + (1,) * (n - 2)
        if scale_name:
            self._ensure_const(scale_name)
            sc = self._const(f"{op.name}/scale",
                             np.asarray(self._const_vals[scale_name], dtype=np.float32).reshape(bshape))
            mul = self._new_layer("Multiply", f"{op.name}/aff")
            self._bind_inputs(mul, [cur, sc])
            cur = f"{op.name}/aff"
            self._bind_out(mul, cur, tuple(shape), self.weight_dtype)
        if bias_name:
            self._ensure_const(bias_name)
            bi = self._const(f"{op.name}/bias",
                             np.asarray(self._const_vals[bias_name], dtype=np.float32).reshape(bshape))
            add = self._new_layer("Add", f"{op.name}/bias_add")
            self._bind_inputs(add, [cur, bi])
            cur = f"{op.name}/biased"
            self._bind_out(add, cur, tuple(shape), self.weight_dtype)
        return cur

    def _emit_instancenorm(self, op):
        """InstanceNormalization → 按空间维 [2..n-1] 归一化后仿射。"""
        in_shape = tuple(self._shape_of(op.inputs[0]))
        eps = float(op.attrs.get("epsilon", 1e-5))
        sc = op.inputs[1] if len(op.inputs) > 1 and op.inputs[1] else None
        bi = op.inputs[2] if len(op.inputs) > 2 and op.inputs[2] else None
        cur = self._norm_core(op, op.inputs[0], in_shape, list(range(2, len(in_shape))), eps, sc, bi)
        self._alias_out(cur, op.outputs[0])

    def _alias_out(self, from_name: str, to_name: str):
        """把某个已算出的张量改名为图的输出名（vpux 没有 Identity 层，不能靠它）。"""
        for lay in self._layers:
            for i, (t, sh, dt) in enumerate(list(lay.outputs)):
                if t == from_name:
                    lay.outputs[i] = (to_name, sh, dt)
                    self._producer[to_name] = self._producer.pop(from_name)
                    return
        raise IrExportError(f"找不到张量 {from_name}，无法改名为 {to_name}")

    def _emit_size(self, op):
        """Size → 直接算出常量（形状是静态的，没必要在图上跑 ShapeOf+ReduceProd）。"""
        in_shape = self._shape_of(op.inputs[0])
        val = int(np.prod([int(d) for d in in_shape])) if in_shape else 1
        # 图内 int64 已统一降成 i32，这里也必须写 i32，否则层说 i64、端口按 4 字节读 → 读出来是 0
        cn = self._const(f"{op.name}/size", np.asarray(val, dtype=np.int32).reshape(()),
                         force_dtype="int32")
        self._alias_out(cn, op.outputs[0])

    def _emit_dequantize(self, op):
        """DequantizeLinear。

        如果输入是**权重常量**（量化模型里绝大多数情况），直接在导出时算成常量：
        `(xq - zp) * scale`，绕开 u8 Const + Convert 那条 vpux 建可执行会失败的路。
        只有输入是图上张量时才走 Convert→Subtract→Multiply。
        """
        xq = op.inputs[0]
        in_shape = tuple(self._shape_of(xq))
        scale_raw, zp = np.asarray(1.0, dtype=np.float32), 0
        if len(op.inputs) > 1 and op.inputs[1]:
            self._ensure_const(op.inputs[1])
            scale_raw = np.asarray(self._const_vals[op.inputs[1]], dtype=np.float32).reshape(-1)
        if len(op.inputs) > 2 and op.inputs[2]:
            self._ensure_const(op.inputs[2])
            zp = int(np.asarray(self._const_vals[op.inputs[2]]).ravel()[0])
        axis = int((op.attrs or {}).get("axis", 1))
        if scale_raw.size == 1:
            scale = float(scale_raw[0])
        else:
            ndim = len(in_shape)
            ax = axis % ndim if ndim else axis
            if ndim == 0 or scale_raw.size != int(in_shape[ax]):
                raise IrExportError(
                    f"DequantizeLinear 节点 {op.name} 的 per-channel scale 长度 "
                    f"{scale_raw.size} 与输入 shape {in_shape} 的 axis={ax} 不匹配"
                )
            bshape = [1] * ndim
            bshape[ax] = int(scale_raw.size)
            scale = scale_raw.reshape(bshape)

        if xq in self._const_vals:
            xqv = np.asarray(self._const_vals[xq], dtype=np.float32)
            folded = (xqv - float(zp)) * np.asarray(scale, dtype=np.float32)
            cn = self._const(f"{op.name}/dq", folded.astype(np.float32))
            self._alias_out(cn, op.outputs[0])
            return

        qdq_wd = self.weight_dtype
        dst_dt = {"float16": "f16", "float32": "f32", "bfloat16": "bf16"}.get(qdq_wd, "f16")
        cv1 = self._new_layer("Convert", f"{op.name}/cv1", data={"destination_type": dst_dt})
        self._bind_inputs(cv1, [xq])
        c1 = f"{op.name}/cv1"
        self._bind_out(cv1, c1, in_shape, qdq_wd)
        zcst = self._const(f"{op.name}/zp", np.asarray(float(zp), dtype=np.float32).reshape(()),
                           force_dtype=qdq_wd)
        sub = self._new_layer("Subtract", f"{op.name}/sub")
        self._bind_inputs(sub, [c1, zcst])
        s1 = f"{op.name}/sub"
        self._bind_out(sub, s1, in_shape, qdq_wd)
        scc = self._const(f"{op.name}/scale", np.asarray(scale, dtype=np.float32),
                          force_dtype=qdq_wd)
        mul_data = {} if np.isscalar(scale) else {"auto_broadcast": "numpy"}
        mul = self._new_layer("Multiply", f"{op.name}/mul", data=mul_data)
        self._bind_inputs(mul, [s1, scc])
        out = f"{op.name}/out"
        self._bind_out(mul, out, in_shape, qdq_wd)
        self._alias_out(out, op.outputs[0])

    def _emit_quantize(self, op):
        """QuantizeLinear → FakeQuantize(levels) + Convert（照 OV 的 IR）。

        FakeQuantize 内部自带四舍五入，正好绕开我们没实现 nearest-even 的 Round。
        """
        in_shape = tuple(self._shape_of(op.inputs[0]))
        scale, zp = 1.0, 0
        if len(op.inputs) > 1 and op.inputs[1]:
            self._ensure_const(op.inputs[1])
            scale = float(np.asarray(self._const_vals[op.inputs[1]]).ravel()[0])
        if len(op.inputs) > 2 and op.inputs[2]:
            self._ensure_const(op.inputs[2])
            zp = int(np.asarray(self._const_vals[op.inputs[2]]).ravel()[0])
        levels = 256
        lo = -float(zp) * scale
        hi = (levels - 1 - float(zp)) * scale
        outs = [lo, hi, 0.0, float(levels - 1)]

        def cst(tag, v):
            return self._const(f"{op.name}/{tag}", np.asarray(float(v), dtype=np.float32).reshape(()),
                               force_dtype=self.weight_dtype)

        fq = self._new_layer("FakeQuantize", op.name,
                             data={"levels": levels, "auto_broadcast": "numpy"})
        self._bind_inputs(fq, [op.inputs[0], cst("il", outs[0]), cst("ih", outs[1]),
                               cst("ol", outs[2]), cst("oh", outs[3])])
        q = f"{op.name}/fq"
        self._bind_out(fq, q, in_shape, self.weight_dtype)
        dt = "u8" if zp >= 0 and hi <= 255 else "i8"
        cv = self._new_layer("Convert", f"{op.name}/cv", data={"destination_type": dt})
        self._bind_inputs(cv, [q])
        o = f"{op.name}/cv"
        self._bind_out(cv, o, in_shape, "uint8" if dt == "u8" else "int8")
        self._alias_out(o, op.outputs[0])

    def _emit_trilu(self, op):
        """Trilu → 乘一个常量三角掩码。

        形状和 k 都是静态的，所以掩码可以在导出时用 numpy 直接算好，不必在图上
        跑 Range/Gather/GreaterEqual/Select 那一串（OV 生成 17 层）。
        """
        in_shape = tuple(self._shape_of(op.inputs[0]))
        in_dtype = self._tref(op.inputs[0])[3]
        upper = int(op.attrs.get("upper", 1))
        kname = op.inputs[1] if len(op.inputs) > 1 and op.inputs[1] else None
        k = 0
        if kname:
            self._ensure_const(kname)
            k = int(np.asarray(self._const_vals[kname]).ravel()[0])
        h, w = in_shape[-2], in_shape[-1]
        base = np.triu(np.ones((h, w), dtype=np.float32), k) if upper else \
               np.tril(np.ones((h, w), dtype=np.float32), k)
        mask = np.broadcast_to(base, in_shape)
        if in_dtype == "bool":
            # Trilu(bool) 仍是 bool；vpux 没有 bool Multiply，先转 f32 乘
            # 三角掩码，再转回 boolean。transformers 的 causal mask 正是这条链。
            mask = mask.astype(np.float32)
            mc = self._const(f"{op.name}/mask", mask, force_dtype="float32")
            cv_in = self._new_layer("Convert", f"{op.name}/in_f32",
                                    data={"destination_type": "f32"})
            self._bind_inputs(cv_in, [op.inputs[0]])
            self._bind_out(cv_in, f"{op.name}/in_f32", in_shape, "float32")
            mul = self._new_layer("Multiply", op.name)
            self._bind_inputs(mul, [f"{op.name}/in_f32", mc])
            mul_out = f"{op.name}/mul"
            self._bind_out(mul, mul_out, in_shape, "float32")
            cv_out = self._new_layer("Convert", f"{op.name}/out_bool",
                                     data={"destination_type": "boolean"})
            self._bind_inputs(cv_out, [mul_out])
            self._bind_out(cv_out, op.outputs[0], in_shape, "bool")
            return
        mask = mask.astype(np.float16 if self.weight_dtype == "float16" else np.float32)
        mc = self._const(f"{op.name}/mask", mask)
        mul = self._new_layer("Multiply", op.name)
        self._bind_inputs(mul, [op.inputs[0], mc])
        out = f"{op.name}/out"
        self._bind_out(mul, out, in_shape, self.weight_dtype)
        self._alias_out(out, op.outputs[0])

    def _emit_logsoftmax(self, op):
        """LogSoftmax → Softmax + Log（vpux 的原生 LogSoftmax 会报 AlignDimensionsForDPU）。

        这和 OV 神谕撞的是同一个编译器 bug（神谕在 NPU 上直接编不过 LogSoftmax）。
        """
        in_shape = tuple(self._shape_of(op.inputs[0]))
        axis = int(op.attrs.get("axis", -1)) % len(in_shape)
        sf = self._new_layer("Softmax", f"{op.name}/sm", data={"axis": str(axis)})
        self._bind_inputs(sf, [op.inputs[0]])
        sm = f"{op.name}/sm"
        self._bind_out(sf, sm, in_shape, self.weight_dtype)
        lg = self._new_layer("Log", f"{op.name}/log")
        self._bind_inputs(lg, [sm])
        out = f"{op.name}/log"
        self._bind_out(lg, out, in_shape, self.weight_dtype)
        self._alias_out(out, op.outputs[0])

    def _emit_roialign(self, op):
        """RoiAlign → ROIAlign(opset9)。层名全大写，属性跟外部图不同（照 OV 的 IR）。

        外部图: output_height/output_width/sampling_ratio/spatial_scale/mode/coordinate_transformation_mode
        IR:   pooled_h/pooled_w/sampling_ratio/spatial_scale/mode/aligned_mode

        **sampling_ratio 必须传 0**：外部图与 OV 对“每个 bin 采几个点、点落在哪”的
        约定不一致，传原值 cos 只有 0.987；传 0（自适应）实测 cos 0.990–0.991，
        与参考实现对齐。语义上 sr>0 的采样点位置仍可能有极小偏差，
        标注为“自适应采样等价”，不声称逐点相同。
        """
        oh = int(op.attrs.get("output_height", 1))
        ow = int(op.attrs.get("output_width", 1))
        ss = float(op.attrs.get("spatial_scale", 1.0))
        mode = op.attrs.get("mode", "avg")
        if isinstance(mode, bytes):
            mode = mode.decode()
        coord = op.attrs.get("coordinate_transformation_mode", "half_pixel")
        if isinstance(coord, bytes):
            coord = coord.decode()
        aligned = "half_pixel" if coord == "half_pixel" else "asymmetric"
        data = {"pooled_h": oh, "pooled_w": ow, "sampling_ratio": 0,
                "spatial_scale": ss, "mode": str(mode), "aligned_mode": aligned}
        batch, ch = self._shape_of(op.inputs[0])[:2]
        nroi = self._shape_of(op.inputs[1])[0]
        out_shape = (int(nroi), int(ch), oh, ow)
        lay = self._new_layer("ROIAlign", op.name, data=data)
        self._bind_inputs(lay, [op.inputs[0], op.inputs[1], op.inputs[2]])
        self._bind_out(lay, op.outputs[0], out_shape, self.weight_dtype)

    def _emit_groupnorm(self, op):
        """GroupNormalization → 原生 GroupNormalization 层（opset12）。

        自己拆 Reshape+MVN 那条路连 OV 的 IR reader 都读不过（index '1' out of range）；
        vpux 本身有 GroupNormalization 层（OV 神谕就是这么用的），直接用。
        """
        in_shape = tuple(self._shape_of(op.inputs[0]))
        g = int(op.attrs.get("num_groups", 1))
        eps = float(op.attrs.get("epsilon", 1e-5))
        c = int(in_shape[1])
        if c % g:
            raise IrExportError(f"GroupNormalization {op.name}: C={c} 不能被 groups={g} 整除")
        sc = op.inputs[1] if len(op.inputs) > 1 and op.inputs[1] else None
        bi = op.inputs[2] if len(op.inputs) > 2 and op.inputs[2] else None
        lay = self._new_layer("GroupNormalization", op.name,
                              data={"num_groups": g, "epsilon": eps})
        self._bind_inputs(lay, [op.inputs[0], sc, bi])
        self._bind_out(lay, op.outputs[0], in_shape, self.weight_dtype)
    def _emit_op(self, op):
        t = op.type
        if t in ("Identity", "Dropout"):
            return self._emit_identity(op)
        if t == "Clip":
            return self._emit_clip(op)
        if t == "Conv":
            return self._emit_conv(op)
        if t in ("Relu", "ReLU"):
            return self._emit_unary(op, "ReLU")
        if t == "Add":
            return self._emit_binary(op, "Add")
        if t == "MaxPool":
            return self._emit_maxpool(op)
        if t == "GlobalAveragePool":
            return self._emit_reduce(op, "mean")
        if t == "GlobalMaxPool":
            return self._emit_reduce(op, "max")
        if t == "Flatten":
            return self._emit_flatten(op)
        if t == "Gemm":
            return self._emit_gemm(op)
        if t == "MatMul":
            return self._emit_matmul(op)
        if t == "InstanceNormalization":
            return self._emit_instancenorm(op)
        if t in ("GroupNormalization", "GroupNorm"):
            return self._emit_groupnorm(op)
        if t in ("RoiAlign", "ROIAlign"):
            return self._emit_roialign(op)
        if t == "LogSoftmax":
            return self._emit_logsoftmax(op)
        if t == "Trilu":
            return self._emit_trilu(op)
        if t == "Size":
            return self._emit_size(op)
        if t == "DequantizeLinear":
            return self._emit_dequantize(op)
        if t == "QuantizeLinear":
            return self._emit_quantize(op)
        if t == "TopK":
            return self._emit_topk(op)
        if t == "Softmax":
            return self._emit_softmax(op)
        if t in ("LayerNormalization", "LayerNorm"):
            return self._emit_layernorm(op)
        if t == "Transpose":
            return self._emit_transpose(op)
        if t in ("Reshape", "Squeeze", "Unsqueeze"):
            return self._emit_reshape_generic(op)
        if t == "Concat":
            return self._emit_concat(op)
        if t in ("Div", "Mul", "Sub", "Pow", "Max", "Min"):
            return self._emit_elementwise(op, {"Div": "Divide", "Mul": "Multiply",
                                               "Sub": "Subtract", "Pow": "Power",
                                               "Max": "Maximum", "Min": "Minimum"}[t])
        if t in ("Sqrt", "Erf", "Exp", "Log", "Abs"):
            lay = self._new_layer(t, op.name)
            self._bind_inputs(lay, op.inputs)
            self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)
            return
        if t in ("Sigmoid", "Tanh"):
            return self._emit_unary(op, t)
        if t == "Neg":
            # vpux 的 opset1 里没有 Neg 层（实测报 "Opset opset1 doesn't contain ... Neg"）
            return self._emit_neg(op)
        if t in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin",
                 "ReduceProd", "ReduceL2"):
            return self._emit_reduce_generic(op, t)
        if t == "Mod":
            return self._emit_mod(op)
        if t == "Cast":
            return self._emit_cast(op)
        if t == "Slice":
            return self._emit_slice(op)
        if t == "Gather":
            return self._emit_gather(op)
        # 语义要换输入结构的，走专门导出器（历史对照配方见 docs/roadmap.md）
        if t == "LeakyRelu":
            return self._emit_leaky(op)
        if t == "Reciprocal":
            return self._emit_reciprocal(op)
        if t == "ArgMax" or t == "ArgMin":
            return self._emit_argmax(op, t == "ArgMin")
        if t == "BatchNormalization":
            return self._emit_batchnorm(op)
        if t == "Selu":
            return self._emit_scalar2(op, "Selu",
                                      float(op.attrs.get("alpha", 1.6732632423543772)),
                                      float(op.attrs.get("gamma", 1.0507009873554805)))
        if t == "HardSigmoid":
            return self._emit_scalar2(op, "HardSigmoid",
                                      float(op.attrs.get("alpha", 0.2)),
                                      float(op.attrs.get("beta", 0.5)))
        if t == "Split":
            return self._emit_split(op)
        if t == "AveragePool":
            return self._emit_avgpool(op)
        if t in ("DepthToSpace", "SpaceToDepth"):
            return self._emit_block_permute(op)
        if t == "LRN":
            return self._emit_lrn(op)
        if t == "Resize":
            return self._emit_resize(op)
        if t == "Pad":
            return self._emit_pad(op)
        if t in ("HardSwish", "Hardswish"):
            return self._emit_hswish(op)
        if t in ("Silu", "Swish"):
            return self._emit_silu(op)
        if t == "Softsign":
            return self._emit_softsign(op)
        if t == "Softplus":
            return self._emit_softplus(op)
        if t == "Round":
            return self._emit_round(op)
        if t == "ConstantOfShape":
            return self._emit_const_of_shape(op)
        if self.passthrough and t in _PASSTHROUGH_TYPES:
            return self._emit_passthrough(op)
        raise IrExportError(f"IR 导出器还没实现算子 {t}（节点 {op.name}）")

    # --- 直通层：把算子名当成 IR 层名直接发出去 ---------------------------------
    # 这套 vpux 方言里大多数 elementwise / reduction 层名与外部图同名（Relu/Erf/Softmax/
    # Transpose…已经这样跑通了）。对还没写过导出器的算子，先用直通试一把：
    #   · vclQueryNetwork 认这个层名 + 数值对拍过关 → 就是支持，补个映射表即可
    #   · 不认 → 记 npu_unsupported，转成拆解或回退，不硬凑
    # 直通默认开着，但只在 _PASSTHROUGH_OK 白名单内生效，避免把不认识的算子乱发。
    def _emit_scalar2(self, op, ltype, p1, p2):
        """Selu / HardSigmoid：两个标量参数是「输入」，不是属性（实测 OV IR）。"""
        a = self._const(f"{op.name}/p1", np.asarray(p1, dtype=np.float32).reshape(()))
        b = self._const(f"{op.name}/p2", np.asarray(p2, dtype=np.float32).reshape(()))
        lay = self._new_layer(ltype, op.name)
        self._bind_inputs(lay, [op.inputs[0], a, b])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_split(self, op):
        """Split/VariadicSplit：axis 是 OV 属性，不是输入端口；不等分走 VariadicSplit。"""
        in_shape = self._shape_of(op.inputs[0])
        axis = op.attrs.get("axis")
        if axis is None and len(op.inputs) > 1 and self._graph is not None:
            w1 = self._graph.weights.get(op.inputs[1])
            if w1 is not None and np.asarray(w1).size == 1:
                axis = int(np.asarray(w1).ravel()[0])
        axis = int(axis or 0) % len(in_shape)
        sizes = op.attrs.get("split")
        if sizes is None and len(op.inputs) > 1 and self._graph is not None:
            # Split-13: 第二输入是各段长度；老版本可能是 axis。
            w1 = self._graph.weights.get(op.inputs[1])
            if w1 is not None:
                arr = np.asarray(w1).ravel()
                if arr.size == len(op.outputs):
                    sizes = [int(x) for x in arr]
        if sizes is None and len(op.inputs) > 2 and self._graph is not None:
            w = self._graph.weights.get(op.inputs[2])
            if w is not None:
                sizes = [int(x) for x in np.asarray(w).ravel()]
        if sizes is None:
            n = len(op.outputs)
            base = in_shape[axis] // n
            sizes = [base] * n
        sizes = [int(x) for x in sizes]
        if sum(sizes) != in_shape[axis]:
            n = len(op.outputs)
            sizes = [in_shape[axis] // n] * n
        if len(set(sizes)) == 1:
            aname = self._const(f"{op.name}/axis", np.asarray(axis, dtype=np.int64).reshape(()),
                                force_dtype="int64")
            lay = self._new_layer("Split", op.name,
                                  data={"num_splits": len(op.outputs)})
            self._bind_inputs(lay, [op.inputs[0], aname])
        else:
            aname = self._const(f"{op.name}/axis", np.asarray(axis, dtype=np.int64).reshape(()),
                                force_dtype="int64")
            lname = self._const(f"{op.name}/len", np.asarray(sizes, dtype=np.int64),
                                force_dtype="int64")
            lay = self._new_layer("VariadicSplit", op.name)
            self._bind_inputs(lay, [op.inputs[0], aname, lname])
        for i, out in enumerate(op.outputs):
            self._bind_out(lay, out, self._shape_of_op_out(op, i), self.weight_dtype,
                           port_names=out)

    def _emit_avgpool(self, op):
        """AveragePool → AvgPool：kernel 用属性，pads_* 显式给出。"""
        kernel = list(op.attrs.get("kernel_shape") or [])
        strides = list(op.attrs.get("strides") or [1] * len(kernel))
        pads = list(op.attrs.get("pads") or [0] * (2 * len(kernel)))
        data = {"kernel": kernel, "strides": strides,
                "pads_begin": pads[:len(kernel)], "pads_end": pads[len(kernel):],
                "auto_pad": "explicit", "rounding_type": "floor",
                "exclude-pad": bool(int(op.attrs.get("count_include_pad", 0)) == 0)}
        lay = self._new_layer("AvgPool", op.name, data=data)
        self._bind_inputs(lay, op.inputs)
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_block_permute(self, op):
        """DepthToSpace / SpaceToDepth：只要 block_size 与 mode 两个属性。"""
        bs = int(op.attrs.get("blocksize", 1))
        data = {"block_size": bs}
        if op.type == "DepthToSpace":
            mode = op.attrs.get("mode", "DCR")
            data["mode"] = "depth_first" if mode == "CRD" else "blocks_first"
        lay = self._new_layer(op.type, op.name, data=data)
        self._bind_inputs(lay, op.inputs)
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_lrn(self, op):
        """LRN：alpha/beta/bias/size 属性 + 输入[1] 是 channel 轴（i64）。"""
        in_shape = self._shape_of(op.inputs[0])
        n = op.attrs.get("size", 5)
        data = {"alpha": float(op.attrs.get("alpha", 1e-4)),
                "beta": float(op.attrs.get("beta", 0.75)),
                "bias": float(op.attrs.get("bias", 1.0)), "size": int(n)}
        ax = self._const(f"{op.name}/axis", np.asarray([1], dtype=np.int64))
        lay = self._new_layer("LRN", op.name, data=data)
        self._bind_inputs(lay, [op.inputs[0], ax])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_resize(self, op):
        """Resize → Interpolate(opset11)，照 OV 的配方。

        两个坑：① scales 必须是 **F32** 常量，走 weight_dtype 会被存成 f16，
        1.9998 就不是整数了 → 报 output shape must be an integral number；
        ② pads 要写成 "0, 0, 0, 0" 这种整数串，列表会被格式化成浮点。
        """
        in_shape = self._shape_of(op.inputs[0])
        n = len(in_shape)
        mode = op.attrs.get("mode", "nearest")
        if isinstance(mode, bytes):
            mode = mode.decode()
        coord = op.attrs.get("coordinate_transformation_mode", "half_pixel")
        if isinstance(coord, bytes):
            coord = coord.decode()
        nearest = op.attrs.get("nearest_mode", "round_prefer_floor")
        if isinstance(nearest, bytes):
            nearest = nearest.decode()
        sc = op.attrs.get("_scales")
        if sc is None:
            # IR 里 Resize 只剩两个输入（X 和 scales，空的 roi 被丢掉了），
            # 不能再按固定位置去取 inputs[2]，否则会退化成"用错误的 shape 表反推"
            for nm in reversed(op.inputs[1:]):
                if not nm:
                    continue
                try:
                    self._ensure_const(nm)
                except Exception:
                    break
                v = np.asarray(self._const_vals[nm], dtype=np.float32).ravel()
                if v.size == n:
                    sc = v
                    break
        if sc is None:
            out_shape = self._shape_of_op_out(op)
            sc = [float(o) / float(i) if i else 1.0 for i, o in zip(in_shape, out_shape)]
        sc = np.asarray(sc, dtype=np.float32).ravel()
        if sc.size != n:
            raise IrExportError(f"Resize {op.name} scales 长度 {sc.size} 与 rank {n} 不符")
        # 输出形状自己算：shape 表里这条 Resize 曾被记成 [1,1,2,2]（scales 的形状），
        # 照它发会让下游卷积的输入通道变成 1，vpux 报 channel count 不匹配
        if all(isinstance(v, int) and v > 0 for v in in_shape):
            oshape = [int(round(float(v) * float(s))) for v, s in zip(in_shape, sc)]
        else:
            oshape = self._shape_of_op_out(op)
        sname = self._const(f"{op.name}/scales", sc, force_dtype="float32")
        zeros = ", ".join(["0"] * n)
        data = {"mode": str(mode),
                "shape_calculation_mode": "scales",
                "coordinate_transformation_mode": str(coord),
                "nearest_mode": str(nearest), "antialias": False,
                "pads_begin": zeros, "pads_end": zeros, "cube_coeff": "-0.75"}
        lay = self._new_layer("Interpolate", op.name, data=data)
        lay.version = "opset11"
        self._bind_inputs(lay, [op.inputs[0], sname])
        self._bind_out(lay, op.outputs[0], oshape, self.weight_dtype)


    def _emit_pad(self, op):
        """Pad → OV 的 Pad(opset12)：data + pads_begin + pads_end(+ fill)。

        照 OV 自己的 IR（实测）：pads 拆成 **两个 I64 常量输入**，属性里只留
        pad_mode。写成属性会被当成浮点，报 pads_end must be an integral number。
        """
        in_shape = self._shape_of(op.inputs[0])
        n = len(in_shape)
        pads_name = op.inputs[1] if len(op.inputs) > 1 else None
        if pads_name:
            self._ensure_const(pads_name)
            pads = np.asarray(self._const_vals[pads_name]).ravel().astype(int).tolist()
        elif op.attrs.get("pads"):
            pads = [int(x) for x in op.attrs["pads"]]
        else:
            raise IrExportError(f"Pad {op.name} 没有 pads")
        mode = op.attrs.get("mode", "constant")
        if isinstance(mode, bytes):
            mode = mode.decode()
        pb = self._const(f"{op.name}/pb", np.asarray(pads[:n], dtype=np.int64).reshape((n,)),
                         force_dtype="int64")
        pe = self._const(f"{op.name}/pe", np.asarray(pads[n:], dtype=np.int64).reshape((n,)),
                         force_dtype="int64")
        fill = 0.0
        if len(op.inputs) > 2 and op.inputs[2]:
            self._ensure_const(op.inputs[2])
            fill = float(np.asarray(self._const_vals[op.inputs[2]]).ravel()[0])
        elif "value" in op.attrs:
            fill = float(op.attrs["value"])
        # 填充值必须跟数据同精度（数据走 f16），否则报 arg element types do not match
        fv = self._const(f"{op.name}/fill", np.asarray(fill, dtype=np.float32).reshape(()),
                         force_dtype=self.weight_dtype)
        lay = self._new_layer("Pad", op.name, data={"pad_mode": str(mode)})
        lay.version = "opset12"
        self._bind_inputs(lay, [op.inputs[0], pb, pe, fv])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)


    def _emit_silu(self, op):
        """SiLU/Swish = x · sigmoid(x)。vpux 没有 Silu 层，拆成 Sigmoid + Multiply。

        SDXL 的 UNet 每个 ResBlock 都是 SiLU，缺了它整张图连编译都进不去。
        拆成两个原生层比自造近似稳：Sigmoid 是精确实现，量化和范围行为都可预期。
        """
        in_shape = self._shape_of(op.inputs[0])
        sig = self._new_layer("Sigmoid", f"{op.name}/sig")
        self._bind_inputs(sig, [op.inputs[0]])
        t1 = f"{op.name}/sig_out"
        self._bind_out(sig, t1, in_shape, self.weight_dtype)
        mul = self._new_layer("Multiply", op.name, data={"auto_broadcast": "numpy"})
        self._bind_inputs(mul, [op.inputs[0], t1])
        self._bind_out(mul, op.outputs[0], in_shape, self.weight_dtype)

    def _emit_hswish(self, op):
        """HardSwish = x * Clip(x+3, 0, 6) / 6。vpux 没有 HSwish 层（实测）。"""
        in_shape = self._shape_of(op.inputs[0])
        c3 = self._const(f"{op.name}/c3", np.asarray([3.0], np.float32))
        c0 = self._const(f"{op.name}/c0", np.asarray([0.0], np.float32))
        c6 = self._const(f"{op.name}/c6", np.asarray([6.0], np.float32))
        c16 = self._const(f"{op.name}/c16", np.asarray([1.0 / 6.0], np.float32))
        add = self._new_layer("Add", f"{op.name}/add", data={"auto_broadcast": "numpy"})
        self._bind_inputs(add, [op.inputs[0], c3])
        t1 = f"{op.name}/add_out"
        self._bind_out(add, t1, in_shape, self.weight_dtype)
        clip = self._new_layer("Clamp", f"{op.name}/clip", data={"min": 0.0, "max": 6.0})
        self._bind_inputs(clip, [t1])
        t2 = f"{op.name}/clip_out"
        self._bind_out(clip, t2, in_shape, self.weight_dtype)
        mul = self._new_layer("Multiply", f"{op.name}/mul", data={"auto_broadcast": "numpy"})
        self._bind_inputs(mul, [op.inputs[0], t2])
        t3 = f"{op.name}/mul_out"
        self._bind_out(mul, t3, in_shape, self.weight_dtype)
        mul2 = self._new_layer("Multiply", op.name, data={"auto_broadcast": "numpy"})
        self._bind_inputs(mul2, [t3, c16])
        self._bind_out(mul2, op.outputs[0], in_shape, self.weight_dtype)

    def _emit_softsign(self, op):
        """SoftSign = x / (1 + |x|)。"""
        in_shape = self._shape_of(op.inputs[0])
        one = self._const(f"{op.name}/one", np.asarray([1.0], np.float32))
        ab = self._new_layer("Abs", f"{op.name}/abs")
        self._bind_inputs(ab, [op.inputs[0]])
        t1 = f"{op.name}/abs_out"
        self._bind_out(ab, t1, in_shape, self.weight_dtype)
        ad = self._new_layer("Add", f"{op.name}/add", data={"auto_broadcast": "numpy"})
        self._bind_inputs(ad, [t1, one])
        t2 = f"{op.name}/add_out"
        self._bind_out(ad, t2, in_shape, self.weight_dtype)
        dv = self._new_layer("Divide", op.name, data={"auto_broadcast": "numpy"})
        self._bind_inputs(dv, [op.inputs[0], t2])
        self._bind_out(dv, op.outputs[0], in_shape, self.weight_dtype)

    def _emit_softplus(self, op):
        """SoftPlus = Log(1 + Exp(x))。"""
        in_shape = self._shape_of(op.inputs[0])
        one = self._const(f"{op.name}/one", np.asarray([1.0], np.float32))
        ex = self._new_layer("Exp", f"{op.name}/exp")
        self._bind_inputs(ex, [op.inputs[0]])
        t1 = f"{op.name}/exp_out"
        self._bind_out(ex, t1, in_shape, self.weight_dtype)
        ad = self._new_layer("Add", f"{op.name}/add", data={"auto_broadcast": "numpy"})
        self._bind_inputs(ad, [t1, one])
        t2 = f"{op.name}/add_out"
        self._bind_out(ad, t2, in_shape, self.weight_dtype)
        lg = self._new_layer("Log", op.name)
        self._bind_inputs(lg, [t2])
        self._bind_out(lg, op.outputs[0], in_shape, self.weight_dtype)

    def _emit_round(self, op):
        """Round → nearest-even，**全程数值层**，不产生布尔中间张量。

        布尔（Greater/Equal/Select）这条链在这台 NPU 上建不出可执行，所以用
        数值 clamp 代替判定：
          y=floor(x), f=x-y∈[0,1)
          gt01 = clamp((f-0.5)*BIG, 0, 1)        # f>0.5 → 1
          eq01 = 1 - clamp(|f-0.5|*BIG, 0, 1)    # f==0.5 → 1
          odd  = y - 2*floor(y/2)                # y 为奇数 → 1
          out  = y + gt01 + eq01*odd
        BIG 取 4096：f16 在 0.5 附近的最小间隔约 4.9e-4，4096*4.9e-4≈2 → clamp 后
        不会把「接近 0.5 但不是」误判成 tie。

        **已知边界（实测）**：f32 输入先被量化到 f16，若真实值距 .5 小于 f16 半格
        （如 -27.4990，f16 下就是 -27.5），会按 tie 规则取偶，与 f32 参考结果
        差 1。这是 f16 表示粒度问题，不是本实现的逻辑错；随机 32×4 组对拍里
        只出现 1/128 这种样本。
        """
        in_shape = tuple(self._shape_of(op.inputs[0]))
        src = op.inputs[0]
        BIG = 4096.0

        def c(tag, v, shape=()):
            a = np.asarray(v, dtype=np.float32)
            if shape:
                a = a.reshape(shape)
            return self._const(f"{op.name}/{tag}", a, force_dtype=self.weight_dtype)

        def lay(t, tag, ins):
            l = self._new_layer(t, f"{op.name}/{tag}")
            self._bind_inputs(l, ins)
            n = f"{op.name}/{tag}"
            self._bind_out(l, n, in_shape, self.weight_dtype)
            return n

        y = lay("Floor", "floor", [src])
        f = lay("Subtract", "frac", [src, y])
        p = lay("Subtract", "p", [f, c("half", 0.5)])
        pm = lay("Multiply", "pm", [p, c("big1", BIG)])
        gt = lay("Maximum", "gt0", [pm, c("zero", 0.0)])
        gt = lay("Minimum", "gt", [gt, c("one", 1.0)])
        ap = lay("Abs", "ap", [p])
        am = lay("Multiply", "am", [ap, c("big2", BIG)])
        a0 = lay("Maximum", "a0", [am, c("zero2", 0.0)])
        a1 = lay("Minimum", "a1", [a0, c("one2", 1.0)])
        eq = lay("Subtract", "eq", [c("one3", 1.0), a1])
        h2 = lay("Divide", "h2", [y, c("two", 2.0)])
        fl2 = lay("Floor", "fl2", [h2])
        d2 = lay("Multiply", "d2", [fl2, c("two2", 2.0)])
        odd = lay("Subtract", "odd", [y, d2])
        tie = lay("Multiply", "tie", [eq, odd])
        up = lay("Add", "up", [gt, tie])
        res = lay("Add", "res", [y, up])
        self._alias_out(res, op.outputs[0])

    def _emit_const_of_shape(self, op):
        """ConstantOfShape → Broadcast(标量常量, shape)。"""
        shp_name = op.inputs[0]
        self._ensure_const(shp_name)
        shape = tuple(int(x) for x in np.asarray(self._const_vals[shp_name]).ravel())
        val = op.attrs.get("value")
        if val is None:
            fill = np.asarray([0.0], np.float32)
        else:
            arr = np.asarray(val)
            fill = np.asarray([arr.ravel()[0]]).astype(arr.dtype)
        cname = self._const(f"{op.name}/fill", fill)
        sn = self._const(f"{op.name}/shape", np.asarray(shape, np.int64))
        lay = self._new_layer("Broadcast", op.name, data={"mode": "numpy"})
        self._bind_inputs(lay, [cname, sn])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_passthrough(self, op):
        ltype = _IR_LAYER_RENAME.get(op.type) or op.type
        lay = self._new_layer(ltype, op.name, data=_ir_attrs(op))
        self._bind_inputs(lay, op.inputs)
        for i, name in enumerate(op.outputs):
            self._bind_out(lay, name, self._shape_of_op_out(op, i), self.weight_dtype)
        self.passthrough_used.append(ltype)

    def _emit_elementwise(self, op, ltype):
        lay = self._new_layer(ltype, op.name, data={"auto_broadcast": "numpy"})
        self._bind_inputs(lay, op.inputs)
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_transpose(self, op):
        perm = op.attrs.get("perm")
        if perm is None:
            s = self._shape_of(op.inputs[0])
            perm = list(range(len(s)))[::-1]
        # v11 IR 里 order 是第二输入（I64 张量），写属性会被忽略并导致 port 越界
        order = self._const(f"{op.name}/order", np.asarray(perm, np.int64))
        lay = self._new_layer("Transpose", op.name)
        self._bind_inputs(lay, [op.inputs[0], order])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_reshape_generic(self, op):
        out_shape = self._shape_of_op_out(op)
        if op.type == "Reshape" and len(op.inputs) > 1:
            self._ensure_const(op.inputs[1])
            pat = self._const_vals.get(op.inputs[1])
            pat = None if pat is None else np.asarray(pat).ravel()
            # 0=沿用输入维度、-1=推算，OV 的 IR reader 在静态图上不认这种
            # 组合（实测 Reshape(0,-1,128) 报 "Cannot infer '-1' ... zero-size"）。
            # 图本来就是静态的，直接把目标形状算成具体数字。
            #
            # 优先按「常量目标 + 输入形状」自己解析，而不是信 shape 表里的 out_shape：
            # value_info 在多头拆分的 Reshape 上会给成转置后的形状
            # （/tr/blocks.0/a1/v 那条实测记成 [1,640,10,64]，元素数都对不上），
            # 照它发常量，vpux 会报 "Requested output shape ... incompatible"。
            resolved = None
            src_shape = self._shape_of(op.inputs[0])
            if pat is not None and src_shape and all(d > 0 for d in src_shape):
                try:
                    total = int(np.prod(src_shape))
                    o = []
                    for i, v in enumerate(pat):
                        v = int(v)
                        if v == 0:
                            o.append(int(src_shape[i]) if i < len(src_shape) else 1)
                        elif v == -1:
                            known = int(np.prod([x for x in o])) if o else 1
                            o.append(total // known if known else -1)
                        else:
                            o.append(v)
                    if all(d > 0 for d in o) and int(np.prod(o)) == total:
                        resolved = o
                except Exception:
                    resolved = None
            if resolved is not None and np.any(pat == 0):
                # 有 0（沿用输入维度）时必须换成具体数字，OV 静态图上不认 0。
                concrete = self._const(f"{op.name}/shape_abs",
                                       np.asarray(resolved, dtype=np.int64))
                lay = self._new_layer("Reshape", op.name, data={"special_zero": False})
                self._bind_inputs(lay, [op.inputs[0], concrete])
            elif (resolved is not None and np.any(pat == -1)
                    and (not out_shape or not all(d > 0 for d in out_shape))):
                # 只有 -1、且 shape 表里没有可信的输出形状：用自己解析的结果。
                concrete = self._const(f"{op.name}/shape_abs",
                                       np.asarray(resolved, dtype=np.int64))
                lay = self._new_layer("Reshape", op.name, data={"special_zero": False})
                self._bind_inputs(lay, [op.inputs[0], concrete])
            elif (pat is not None and out_shape and all(d > 0 for d in out_shape)
                    and np.any(pat == 0)):
                concrete = self._const(f"{op.name}/shape_abs",
                                       np.asarray(out_shape, dtype=np.int64))
                lay = self._new_layer("Reshape", op.name, data={"special_zero": False})
                self._bind_inputs(lay, [op.inputs[0], concrete])
            else:
                # 只剩 -1 或纯静态目标：原样交给 OV，它按 IR 端口上的静态维度能自己推。
                # 千万别拿 shape 表里的 out_shape 来覆盖——多头拆分那几处
                # value_info 是错的（元素数都对不上），覆盖了反而编译不过。
                lay = self._new_layer("Reshape", op.name, data={"special_zero": False})
                self._bind_inputs(lay, op.inputs[:2])
        elif op.type in ("Squeeze", "Unsqueeze"):
            src = tuple(self._shape_of(op.inputs[0]))
            axes = None
            if len(op.inputs) > 1 and op.inputs[1]:
                self._ensure_const(op.inputs[1])
                axes = np.asarray(self._const_vals[op.inputs[1]]).ravel().tolist()
            elif op.attrs.get("axes") is not None:
                axes = list(op.attrs["axes"])
            if axes is None:
                if op.type == "Squeeze":
                    axes = [i for i, d in enumerate(src) if d == 1]
                else:
                    axes = [len(src)]
            an = self._const(f"{op.name}/axes", np.asarray(axes, np.int64))
            lay = self._new_layer(op.type, op.name)
            self._bind_inputs(lay, [op.inputs[0], an])
        else:
            pattern = self._const(f"{op.name}/shape", np.array(out_shape, dtype=np.int64))
            lay = self._new_layer("Reshape", op.name, data={"special_zero": False})
            self._bind_inputs(lay, [op.inputs[0], pattern])
        self._bind_out(lay, op.outputs[0], out_shape, self.weight_dtype)

    def _emit_concat(self, op):
        axis = int(op.attrs.get("axis", 0))
        out_shape = self._shape_of_op_out(op)
        in_shapes = [self._shape_of(t) for t in op.inputs]
        rank = len(in_shapes[0]) if in_shapes else 0
        ax = axis if axis >= 0 else axis + rank
        if rank == 3 and ax == 2 and len(op.inputs) >= 2:
            # X32：vpux 对「Slice→Reshape→Concat(axis=2)」的 3D 激活链会写错输出布局
            # （实测 (1,8,32)×3→(1,8,96) 被按 16 通道块交错成 in0/in1/in2 片），
            # 单独输出前驱 Reshape 都正确；转置成 (N,C,last) 沿 axis=1 拼接再转回可绕开。
            perm = [0, 2, 1]
            order = self._const(f"{op.name}/tcat_order", np.asarray(perm, np.int64),
                                 force_dtype="int64")
            tr_ins = []
            for i, t in enumerate(op.inputs):
                self._ensure_const(t)
                s = self._shape_of(t)
                tin = f"{op.name}__tcat_in{i}"
                lay_in = self._new_layer("Transpose", f"{op.name}__tcat_in{i}")
                self._bind_inputs(lay_in, [t, order])
                self._bind_out(lay_in, tin, (s[0], s[2], s[1]), self.weight_dtype)
                tr_ins.append(tin)
            cat_t = f"{op.name}__tcat"
            cat_shape = (out_shape[0], out_shape[2], out_shape[1]) if len(out_shape) == 3 else out_shape
            lay_cat = self._new_layer("Concat", f"{op.name}__tcat", data={"axis": 1})
            self._bind_inputs(lay_cat, tr_ins)
            self._bind_out(lay_cat, cat_t, cat_shape, self.weight_dtype)
            lay_out = self._new_layer("Transpose", op.name)
            self._bind_inputs(lay_out, [cat_t, order])
            self._bind_out(lay_out, op.outputs[0], out_shape, self.weight_dtype)
            return
        lay = self._new_layer("Concat", op.name, data={"axis": axis})
        self._bind_inputs(lay, op.inputs)
        self._bind_out(lay, op.outputs[0], out_shape, self.weight_dtype)

    def _emit_mod(self, op):
        fmod = bool(int(op.attrs.get("fmod", 0)))
        lay = self._new_layer("Mod", op.name,
                              data={"auto_broadcast": "numpy", "fmod": fmod})
        self._bind_inputs(lay, op.inputs)
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_cast(self, op):
        to = int(op.attrs.get("to", 1))
        et = {1: "f32", 10: "f16", 6: "i32", 7: "i64", 9: "boolean",
              2: "u8", 3: "i8"}.get(to, "f32")
        # 图内 int64 已统一降成 i32，这里以图上的 dtype 为准，否则层写 i64、
        # 端口的元素宽度却是 4 字节，读出来全是垃圾
        if self._graph is not None:
            gdt = self._graph.dtype_of(op.outputs[0]) if hasattr(self._graph, "dtype_of") else None
            if gdt in ("int32", "float32", "float16", "int8", "uint8", "bool"):
                et = {"int32": "i32", "float32": "f32", "float16": "f16",
                      "int8": "i8", "uint8": "u8",
                      "bool": "f16" if self.weight_dtype == "float16" else "f32"}[gdt]
        # 权重存 f16 时，torch 导出的图里还散落着「整数形状 → Cast 到 f32」的
        # 标量链（var 的 1/N 就是这条链）。它们会和已经被存成 f16 的常量直接做
        # 减法/乘法，vpux 的元素类型合并直接拒（f32 vs f16）。所以除真实权重
        # 外的浮点 Cast 一律并到权重精度，图上只留一种浮点类型。
        # 例外：真正的 f16→f32 上采样（显式 .to(float32)）必须保留 f32，
        # 否则回程精度会被压成 f16（X12 实测 roundtrip 差 5e-4）。
        in_dt = None
        if self._graph is not None and hasattr(self._graph, "dtype_of"):
            in_dt = self._graph.dtype_of(op.inputs[0])
        if et == "f32" and in_dt == "float16":
            pass
        elif et == "f32" and self.weight_dtype in ("float16", "bfloat16"):
            et = "f16" if self.weight_dtype == "float16" else "bf16"
        lay = self._new_layer("Convert", op.name, data={"destination_type": et})
        self._bind_inputs(lay, op.inputs[:1])
        dt = {"f32": "float32", "f16": "float16", "bf16": "bfloat16", "i32": "int32",
              "i64": "int64", "u8": "uint8", "i8": "int8"}.get(et, "float32")
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), dt)

    def _emit_slice(self, op):
        starts = self._const_arr(op, 1)
        ends = self._const_arr(op, 2)
        axes = self._const_arr(op, 3, default=list(range(len(starts))))
        steps = self._const_arr(op, 4, default=[1] * len(starts))
        # 全范围 Slice 等价于 Identity。Swin 的窗口 attention 有 Slice(0:56)+Slice(0:56)
        # 这种整段切片，vpux 在形状推导里会把它算成 28（layout 推断 bug），
        # 直接发 Reshape(同 shape) 绕开；vpux opset1 没有 Identity 层。
        xs = self._shape_of(op.inputs[0])
        if xs:
            full = True
            for i, ax in enumerate(axes):
                ax %= len(xs)
                dim = int(xs[ax])
                st = int(starts[i])
                en = int(ends[i])
                sp = int(steps[i])
                st = st + dim if st < 0 else st
                en = en + dim if en < 0 else en
                if not (sp == 1 and st <= 0 and en >= dim):
                    full = False
                    break
            if full:
                shape = self._const(f"{op.name}/shape", np.asarray(xs, np.int64))
                lay = self._new_layer("Reshape", op.name)
                self._bind_inputs(lay, [op.inputs[0], shape])
                self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)
                return
        ins = [op.inputs[0],
               self._const(f"{op.name}/st", np.asarray(starts, np.int64), force_dtype="int64"),
               self._const(f"{op.name}/en", np.asarray(ends, np.int64), force_dtype="int64"),
               self._const(f"{op.name}/sp", np.asarray(steps, np.int64), force_dtype="int64"),
               self._const(f"{op.name}/ax", np.asarray(axes, np.int64), force_dtype="int64")]
        # Slice 的 5 个参数都是输入张量，且需要 opset8
        lay = self._new_layer("Slice", op.name)
        lay.version = "opset8"
        self._bind_inputs(lay, ins)
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_gather(self, op):
        axis = int(op.attrs.get("axis", 0))
        batch_dims = int(op.attrs.get("batch_dims", 0))
        if batch_dims:
            raise IrExportError(f"Gather {op.name} 的 batch_dims={batch_dims} 暂不支持")
        # opset8 的 Gather 是 3 输入：data / indices / axis；axis 写成属性不生效
        ax = self._const(f"{op.name}/axis", np.array(axis, np.int64))
        lay = self._new_layer("Gather", op.name, data={"batch_dims": 0})
        lay.version = "opset8"
        self._bind_inputs(lay, [op.inputs[0], op.inputs[1], ax])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _const_arr(self, op, idx, default=None):
        if len(op.inputs) > idx and op.inputs[idx]:
            self._ensure_const(op.inputs[idx])
            return np.asarray(self._const_vals[op.inputs[idx]]).ravel().tolist()
        if default is None:
            raise IrExportError(f"{op.name} 缺少第 {idx} 个输入且无默认值")
        return default

    def _emit_layernorm(self, op):
        """LayerNormalization 展开成 primitive。

        IR 的 LN 层在 v11 里语义和外部图不完全对齐（axis/eps 传递方式不同），
        而 primitive 序列在任何 NPU 版本上行为都确定。
        """
        a = op.attrs
        eps = float(a.get("epsilon", 1e-5))
        xin = op.inputs[0]
        xs = tuple(self._shape_of(xin))
        axis = int(a.get("axis", -1))
        if axis < 0:
            axis += len(xs)
        axes = list(range(axis, len(xs)))
        red = tuple(1 if i in axes else d for i, d in enumerate(xs))
        out_shape = self._shape_of_op_out(op)
        p = op.name
        an = self._const(f"{p}/axes", np.array(axes, np.int64))

        m1 = self._new_layer("ReduceMean", f"{p}/mean", data={"keep_dims": True})
        self._bind_inputs(m1, [xin, an])
        self._bind_out(m1, f"{p}/mean_o", red, self.weight_dtype)

        sb = self._new_layer("Subtract", f"{p}/center",
                             data={"auto_broadcast": "numpy"})
        self._bind_inputs(sb, [xin, f"{p}/mean_o"])
        self._bind_out(sb, f"{p}/dev", xs, self.weight_dtype)

        sq = self._new_layer("Multiply", f"{p}/square",
                             data={"auto_broadcast": "numpy"})
        self._bind_inputs(sq, [f"{p}/dev", f"{p}/dev"])
        self._bind_out(sq, f"{p}/dev2", xs, self.weight_dtype)

        m2 = self._new_layer("ReduceMean", f"{p}/var", data={"keep_dims": True})
        self._bind_inputs(m2, [f"{p}/dev2", an])
        self._bind_out(m2, f"{p}/var_o", red, self.weight_dtype)

        ep = self._const(f"{p}/eps", np.array(eps, np.float32))
        ad = self._new_layer("Add", f"{p}/var_eps", data={"auto_broadcast": "numpy"})
        self._bind_inputs(ad, [f"{p}/var_o", ep])
        self._bind_out(ad, f"{p}/var_eps_o", red, self.weight_dtype)

        sr = self._new_layer("Sqrt", f"{p}/sqrt")
        self._bind_inputs(sr, [f"{p}/var_eps_o"])
        self._bind_out(sr, f"{p}/std", red, self.weight_dtype)

        dv = self._new_layer("Divide", f"{p}/norm", data={"auto_broadcast": "numpy"})
        self._bind_inputs(dv, [f"{p}/dev", f"{p}/std"])
        self._bind_out(dv, f"{p}/normed", xs, self.weight_dtype)

        cur = f"{p}/normed"
        if len(op.inputs) > 1 and op.inputs[1]:
            mu = self._new_layer("Multiply", f"{p}/scale",
                                 data={"auto_broadcast": "numpy"})
            self._bind_inputs(mu, [cur, op.inputs[1]])
            nxt = out_shape if len(op.inputs) <= 2 or not op.inputs[2] else f"{p}/scaled"
            self._bind_out(mu, nxt, out_shape, self.weight_dtype)
            cur = nxt
        if len(op.inputs) > 2 and op.inputs[2]:
            ad2 = self._new_layer("Add", p, data={"auto_broadcast": "numpy"})
            self._bind_inputs(ad2, [cur, op.inputs[2]])
            self._bind_out(ad2, op.outputs[0], out_shape, self.weight_dtype)
        elif cur != op.outputs[0]:
            self._producer[op.outputs[0]] = self._producer[cur]

    def _emit_identity(self, op):
        """Identity 不出层，直接把输出名指向同名生产者。"""
        src = op.inputs[0]
        self._ensure_const(src)
        self._producer[op.outputs[0]] = self._producer[src]

    def _emit_clip(self, op):
        a = op.attrs
        mn = a.get("min")
        mx = a.get("max")
        # opset11+ 把上下界做成输入常量
        if len(op.inputs) > 1 and op.inputs[1]:
            self._ensure_const(op.inputs[1])
            mn = float(np.asarray(self._const_vals[op.inputs[1]]).ravel()[0])
        if len(op.inputs) > 2 and op.inputs[2]:
            self._ensure_const(op.inputs[2])
            mx = float(np.asarray(self._const_vals[op.inputs[2]]).ravel()[0])
        fmax = 65504.0 if self.weight_dtype == "float16" else 3.4028234663852886e38
        lay = self._new_layer("Clamp", op.name, data={
            "min": -fmax if mn is None else float(mn),
            "max": fmax if mx is None else float(mx),
        })
        self._bind_inputs(lay, op.inputs[:1])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_conv(self, op):
        a = op.attrs
        pads = list(a.get("pads", [0, 0, 0, 0]))
        strides = list(a.get("strides", [1, 1]))
        dils = list(a.get("dilations", [1, 1]))
        auto_pad = a.get("auto_pad", "NOTSET")
        if auto_pad not in ("NOTSET", "VALID", None):
            raise IrExportError(f"Conv {op.name} 的 auto_pad={auto_pad} 暂不支持，请先在前端展开")

        group = int(a.get("group", 1))
        w = np.asarray(self._graph.weights[op.inputs[1]]) if (
            self._graph is not None and op.inputs[1] in self._graph.weights) else None
        w_shape = tuple(w.shape) if w is not None else tuple(self._shape_of(op.inputs[1]))
        if w_shape and group == 1:
            in_c = int(self._shape_of(op.inputs[0])[1])
            w_ic = int(w_shape[1])
            if w_ic != in_c and w_ic > 0 and in_c % w_ic == 0:
                # torch 的 depthwise Conv1d 有时不写 group 属性；权重 [C,1,1,k]
                # 与输入 C 已经能唯一确定 groups=C。
                group = in_c // w_ic
        out_shape = self._shape_of_op_out(op)
        if w_shape:
            out_shape = (int(out_shape[0]), int(w_shape[0])) + tuple(out_shape[2:])
        has_bias = len(op.inputs) > 2 and self._has(op.inputs[2])

        data = {
            "strides": strides,
            "pads_begin": pads[:2],
            "pads_end": pads[2:],
            "dilations": dils,
            "auto_pad": "explicit",
        }

        if group > 1:
            # IR 里分组卷积是独立层 GroupConvolution，filters 必须是
            # [G, O/G, I/G, kH, kW]；写 Convolution+group= 会被 IR reader 忽略成 group=1。
            w_arr = None if self._graph is None else self._graph.weights.get(op.inputs[1])
            if op.inputs[1] in self._external_set:
                # 外置权重必须走动态 Reshape 分支，不能折成 Const
                w_arr = None
            O, Ig = int(w_shape[0]), int(w_shape[1])
            if O % group or Ig * group != int(self._shape_of(op.inputs[0])[1]):
                raise IrExportError(
                    f"Conv {op.name} 的分组参数与权重形状不自洽: "
                    f"W={w_shape} group={group} in={self._shape_of(op.inputs[0])}")
            wgshape = (group, O // group, Ig, *w_shape[2:])
            if w_arr is not None:
                wg = np.asarray(w_arr).reshape(wgshape)
                wname = self._const(f"{op.name}/W", wg)
            else:
                # 动态分组卷积权重：权重输入原始布局是 [O, I/G, kH, kW]，
                # 用 Reshape 零拷贝视图化成 GroupConvolution 要的 [G, O/G, I/G, kH, kW]。
                pattern = self._const(f"{op.name}/Wshape",
                                      np.array(wgshape, dtype=np.int64))
                rs_w = self._new_layer("Reshape", f"{op.name}/Wreshape",
                                       data={"special_zero": False})
                self._bind_inputs(rs_w, [op.inputs[1], pattern])
                wname = f"{op.name}/W_dyn"
                self._bind_out(rs_w, wname, wgshape, self.weight_dtype)
            lay = self._new_layer("GroupConvolution",
                                  op.name if not has_bias else f"{op.name}/Conv", data=data)
            self._bind_inputs(lay, [op.inputs[0], wname])
        else:
            data["group"] = 1
            lay = self._new_layer("Convolution",
                                  op.name if not has_bias else f"{op.name}/Conv", data=data)
            self._bind_inputs(lay, op.inputs[:2])

        conv_out = op.outputs[0] if not has_bias else f"{op.name}/conv_out"
        self._bind_out(lay, conv_out, out_shape, self.weight_dtype)

        # Conv 的 bias 不塞给 Convolution 的第三个输入：IR reader 对这条路径的
        # 端口处理会报 node index out of range，拆成独立 Add 更稳，NPU 侧也是标配算子。
        if has_bias:
            if op.inputs[2] in self._graph.weights and op.inputs[2] not in self._external_set:
                arr = np.asarray(self._graph.weights[op.inputs[2]])
                bshape = (1, arr.size, 1, 1) if arr.ndim == 1 else arr.shape
                bname = self._const(f"{op.name}/bias",
                                   arr.reshape(bshape).astype(
                                       np.float16 if self.weight_dtype == "float16" else np.float32))
                add = self._new_layer("Add", op.name, data={"auto_broadcast": "numpy"})
                self._bind_inputs(add, [conv_out, bname])
                self._bind_out(add, op.outputs[0], out_shape, self.weight_dtype)
            else:
                # 动态 bias：Conv bias 是 [C]，IR Add 按 numpy 广播需要 [1,C,1,1]
                bshape = (1, int(out_shape[1]), 1, 1)
                pattern = self._const(f"{op.name}/bias_shape",
                                      np.array(bshape, dtype=np.int64))
                rs = self._new_layer("Reshape", f"{op.name}/bias_reshape",
                                     data={"special_zero": False})
                self._bind_inputs(rs, [op.inputs[2], pattern])
                b4 = f"{op.name}/bias4d"
                self._bind_out(rs, b4, bshape, self.weight_dtype)
                add = self._new_layer("Add", op.name, data={"auto_broadcast": "numpy"})
                self._bind_inputs(add, [conv_out, b4])
                self._bind_out(add, op.outputs[0], out_shape, self.weight_dtype)

    def _emit_maxpool(self, op):
        a = op.attrs
        k = list(a.get("kernel_shape", [2, 2]))
        pads = list(a.get("pads", [0, 0, 0, 0]))
        lay = self._new_layer("MaxPool", op.name, data={
            "kernel": k,
            "strides": list(a.get("strides", k)),
            "pads_begin": pads[:2],
            "pads_end": pads[2:],
            "rounding_type": "floor",
            "auto_pad": "explicit",
        })
        self._bind_inputs(lay, op.inputs)
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_unary(self, op, ltype):
        lay = self._new_layer(ltype, op.name)
        self._bind_inputs(lay, op.inputs)
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_binary(self, op, ltype):
        # VPUX 高层级张量（rank≥4）上同形逐元素 Add 的布局推理有坑：
        # Qwen3-Next UT 逆循环里的 Add(shape=[1,2,1,2]) 会把 head1 两个元素算错
        # （CPU-IR 与 FX 一致，单独 2D/1D 展平后 NPU 数值正确）。同形小张量先
        # 展平成 1D 做逐元素，再 Reshape 回原形状，绕开该布局融合 bug。
        if len(op.inputs) >= 2:
            s0 = tuple(self._shape_of(op.inputs[0]))
            s1 = tuple(self._shape_of(op.inputs[1]))
            so = tuple(self._shape_of_op_out(op))
            if (s0 == s1 == so and len(s0) >= 4
                    and all(int(d) > 0 for d in s0)):
                flat = (int(np.prod(s0)),)
                fshape = self._const(f"{op.name}/flat_shape",
                                     np.asarray(flat, np.int64))
                fa = f"{op.name}/flat_a"
                fb = f"{op.name}/flat_b"
                for src, dst in ((op.inputs[0], fa), (op.inputs[1], fb)):
                    rl = self._new_layer("Reshape", f"{dst}_reshape",
                                         data={"special_zero": False})
                    self._bind_inputs(rl, [src, fshape])
                    self._bind_out(rl, dst, flat, self.weight_dtype)
                fo = f"{op.name}/flat_out"
                fl = self._new_layer(ltype, f"{op.name}/flat",
                                     data={"auto_broadcast": "numpy"})
                self._bind_inputs(fl, [fa, fb])
                self._bind_out(fl, fo, flat, self.weight_dtype)
                oshape = self._const(f"{op.name}/orig_shape",
                                     np.asarray(so, np.int64))
                back = self._new_layer("Reshape", op.name,
                                       data={"special_zero": False})
                self._bind_inputs(back, [fo, oshape])
                self._bind_out(back, op.outputs[0], so, self.weight_dtype)
                return
        ins = list(op.inputs)
        if ltype in ("Add", "Subtract") and len(ins) >= 2:
            # VPUX 的布局/常量折叠路径会把「常量全形状 + 动态张量广播」的
            # Add/Sub 改写坏（例如 ReduceSum 得到的 mask 广播加到常量上，
            # ConvertGroupConvToConv 报 input channel 0）。这里把动态小张量
            # 显式 Tile 到输出形状再逐元素相加，绕开该广播融合。
            s0 = tuple(self._shape_of(ins[0]))
            s1 = tuple(self._shape_of(ins[1]))
            so = tuple(self._shape_of_op_out(op))
            c0 = self._is_const_tensor(ins[0])
            c1 = self._is_const_tensor(ins[1])
            if c0 and not c1 and s0 == so and s1 != so:
                ins[1] = self._materialize_broadcast(ins[1], s1, so, f"{op.name}/bcast1")
            elif c1 and not c0 and s1 == so and s0 != so:
                ins[0] = self._materialize_broadcast(ins[0], s0, so, f"{op.name}/bcast0")
        lay = self._new_layer(ltype, op.name, data={"auto_broadcast": "numpy"})
        self._bind_inputs(lay, ins)
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _is_const_tensor(self, tensor: str) -> bool:
        if tensor in self._const_vals and tensor not in self._producer:
            return True
        prod = self._producer.get(tensor)
        return prod is not None and self._layers[prod[0]].type == "Const"

    def _materialize_broadcast(self, tensor: str, in_shape, out_shape,
                               name_hint: str) -> str:
        shp = tuple(int(d) for d in in_shape)
        out = tuple(int(d) for d in out_shape)
        cur = tensor
        if len(shp) < len(out):
            new_shape = (1,) * (len(out) - len(shp)) + shp
            c = self._const(f"{name_hint}/shape",
                            np.asarray(new_shape, np.int64), force_dtype="int64")
            lay = self._new_layer("Reshape", f"{name_hint}/reshape",
                                  data={"special_zero": False})
            self._bind_inputs(lay, [cur, c])
            cur = f"{name_hint}/reshaped"
            self._bind_out(lay, cur, new_shape, self.weight_dtype)
            shp = new_shape
        if len(shp) != len(out):
            return tensor
        repeats = []
        for i, o in zip(shp, out):
            if i == o:
                repeats.append(1)
            elif i == 1:
                repeats.append(o)
            else:
                return tensor
        if all(r == 1 for r in repeats):
            return cur
        rc = self._const(f"{name_hint}/repeats",
                         np.asarray(repeats, np.int64), force_dtype="int64")
        lay = self._new_layer("Tile", name_hint)
        self._bind_inputs(lay, [cur, rc])
        out_name = f"{name_hint}/tiled"
        self._bind_out(lay, out_name, out, self.weight_dtype)
        return out_name

    def _emit_reduce(self, op, mode):
        """ReduceMean/ReduceMax：axes 必须是第二个输入（opset1 定义），不能写成属性。"""
        ltype = "ReduceMean" if mode == "mean" else "ReduceMax"
        in_shape = self._shape_of(op.inputs[0])
        axes = np.array(list(range(2, len(in_shape))), dtype=np.int64)
        aname = self._const(f"{op.name}/axes", axes)
        lay = self._new_layer(ltype, op.name, data={"keep_dims": True})
        self._bind_inputs(lay, [op.inputs[0], aname])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_neg(self, op):
        """Neg 落成 0 − x 或 Multiply(-1)：vpux opset1 没有 Neg 层。

        X21：输入直接来自 Slice 时改落 Subtract(0, x)。用 Multiply(-1) 时 vpux 的
        UnrollPermuteDMA pass 会把 "Transpose→Slice→Multiply(-1 标量)→Concat" 整条
        RoPE rotate_half 链（GQA num_key_value_heads=2，张量 (1,2,8,16)）当成子输出
        融合，随后报 `merged sub output shape [8, 16] is not equal to 3` 编译失败
        （VCL INVALID_ARGUMENT）。换成 Subtract(0, x) 数值等价，且不触发这条融合。
        """
        src = op.inputs[0]
        prod = self._producer.get(src)
        if prod is not None and self._layers[prod[0]].type == "Slice":
            c = self._const(f"{op.name}/zero", np.array([0.0], np.float32))
            lay = self._new_layer("Subtract", op.name, data={"auto_broadcast": "numpy"})
            self._bind_inputs(lay, [c, src])
        else:
            c = self._const(f"{op.name}/neg_one", np.array([-1.0], np.float32))
            lay = self._new_layer("Multiply", op.name, data={"auto_broadcast": "numpy"})
            self._bind_inputs(lay, [src, c])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_reduce_generic(self, op, ltype):
        """ReduceMean/Sum/Max 通用版：axes 从第二输入或属性取，keep_dims 跟 keepdims。"""
        in_shape = self._shape_of(op.inputs[0])
        nd = len(in_shape)
        axes = None
        if len(op.inputs) > 1 and op.inputs[1]:
            self._ensure_const(op.inputs[1])
            axes = np.asarray(self._const_vals[op.inputs[1]]).ravel().tolist()
        elif op.attrs.get("axes") is not None:
            axes = list(op.attrs["axes"])
        if axes is None:
            axes = list(range(nd))
        axes = [int(a) % nd for a in axes]
        keep = bool(int(op.attrs.get("keepdims", 1)))
        aname = self._const(f"{op.name}/axes", np.asarray(axes, np.int64))
        lay = self._new_layer(ltype, op.name, data={"keep_dims": keep})
        self._bind_inputs(lay, [op.inputs[0], aname])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_flatten(self, op):
        out_shape = self._shape_of_op_out(op)
        pattern = self._const(f"{op.name}/shape", np.array(out_shape, dtype=np.int64))
        lay = self._new_layer("Reshape", op.name, data={"special_zero": False})
        self._bind_inputs(lay, [op.inputs[0], pattern])
        self._bind_out(lay, op.outputs[0], out_shape, self.weight_dtype)

    def _emit_matmul(self, op):
        a = op.attrs
        lay = self._new_layer("MatMul", op.name, data={
            "transpose_a": bool(int(a.get("transA", 0))),
            "transpose_b": bool(int(a.get("transB", 0))),
        })
        self._bind_inputs(lay, op.inputs)
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_softmax(self, op):
        axis = int(op.attrs.get("axis", -1))
        in_shape = self._shape_of(op.inputs[0])
        if axis < 0:
            axis += len(in_shape)
        lay = self._new_layer("Softmax", op.name, data={"axis": axis})
        self._bind_inputs(lay, op.inputs)
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_gemm(self, op):
        """GemM 在 IR v11 里没有对应层，展开成 MatMul(+Add)。

        alpha/beta 不为 1 时再补 Mul，ResNet18/BERT 都是 1，先按需展开。
        """
        a = op.attrs
        alpha = float(a.get("alpha", 1.0))
        beta = float(a.get("beta", 1.0))
        out_shape = self._shape_of_op_out(op)
        out_name = op.outputs[0]

        mm = self._new_layer("MatMul", f"{op.name}/MatMul", data={
            "transpose_a": bool(int(a.get("transA", 0))),
            "transpose_b": bool(int(a.get("transB", 0))),
        })
        self._bind_inputs(mm, op.inputs[:2])
        has_bias = len(op.inputs) > 2 and self._has(op.inputs[2])
        tail = out_name if (not has_bias and alpha == 1.0) else f"{op.name}/mm_out"
        self._bind_out(mm, tail, out_shape, self.weight_dtype)
        cur = tail

        if alpha != 1.0:
            c = self._const(f"{op.name}/alpha", np.array(alpha, dtype=np.float32))
            mul = self._new_layer("Multiply", f"{op.name}/Mul")
            self._bind_inputs(mul, [cur, c])
            nxt = out_name if not has_bias else f"{op.name}/mul_out"
            self._bind_out(mul, nxt, out_shape, self.weight_dtype)
            cur = nxt

        if has_bias:
            add = self._new_layer("Add", f"{op.name}/Bias", data={"auto_broadcast": "numpy"})
            if beta != 1.0:
                bc = self._const(f"{op.name}/beta", np.array(beta, dtype=np.float32))
                bm = self._new_layer("Multiply", f"{op.name}/BetaMul")
                self._bind_inputs(bm, [op.inputs[2], bc])
                bias_name = f"{op.name}/beta_out"
                self._bind_out(bm, bias_name, self._shape_of(op.inputs[2]), self.weight_dtype)
            else:
                bias_name = op.inputs[2]
            self._bind_inputs(add, [cur, bias_name])
            self._bind_out(add, out_name, out_shape, self.weight_dtype)

    # ------------------------------------------------------------- 辅助
    def _has(self, name: str) -> bool:
        # 权重/常量在落成 Const 层之前只存在于 _const_vals，
        # 只查 _producer 会把 Conv/Gemm 的 bias 当成"不存在"而静默丢掉。
        return name in self._producer or name in self._const_vals

    def _bind_inputs(self, lay: _Layer, tensors):
        for t in tensors:
            self._ensure_const(t)
            lid, port, shape, dtype = self._tref(t)
            lay.inputs.append((t, shape, dtype))

    def _shape_any(self, name: str):
        """张量 shape：优先取已建层的端口，其次图上的记录，最后看常量值。"""
        if name in self._producer:
            return self._producer[name][3]
        g = self._graph
        if g is not None and name in g.shapes:
            return tuple(g.shapes[name])
        if name in self._const_vals:
            return tuple(np.asarray(self._const_vals[name]).shape)
        return None

    def _infer_shape(self, op):
        """兜底 shape 推导：value_info 并不保证覆盖所有中间张量。"""
        T = op.type
        S = self._shape_any

        if T == "Reshape":
            src = S(op.inputs[0])
            pat = self._const_vals.get(op.inputs[1]) if len(op.inputs) > 1 else None
            if src is None or pat is None:
                return None
            total = int(np.prod(src))
            out, neg = [], None
            for i, v in enumerate(np.asarray(pat).ravel().tolist()):
                v = int(v)
                if v == 0:
                    out.append(src[i] if i < len(src) else 1)
                elif v == -1:
                    neg = i
                    out.append(1)
                else:
                    out.append(v)
            if neg is not None:
                p = int(np.prod(out)) or 1
                out[neg] = total // p
            return tuple(out)

        if T == "Transpose":
            s = S(op.inputs[0])
            perm = op.attrs.get("perm")
            if s is None:
                return None
            perm = list(perm) if perm is not None else list(range(len(s)))[::-1]
            return tuple(s[i] for i in perm)

        if T == "Unsqueeze":
            s = S(op.inputs[0])
            if s is None:
                return None
            axes = self._const_vals.get(op.inputs[1]) if len(op.inputs) > 1 else op.attrs.get("axes")
            if axes is None:
                axes = [len(s)]
            axes = [int(a) for a in np.asarray(axes).ravel().tolist()]
            out_rank = len(s) + len(axes)
            ax = sorted(a if a >= 0 else a + out_rank for a in axes)
            out = list(s)
            for a in ax:
                out.insert(a, 1)
            return tuple(out)

        if T == "Squeeze":
            s = S(op.inputs[0])
            if s is None:
                return None
            axes = self._const_vals.get(op.inputs[1]) if len(op.inputs) > 1 else op.attrs.get("axes")
            if axes is None:
                return tuple(d for d in s if d != 1)
            ax = {a if a >= 0 else a + len(s)
                  for a in np.asarray(axes).ravel().tolist()}
            return tuple(d for i, d in enumerate(s) if i not in ax)

        if T == "Flatten":
            s = S(op.inputs[0])
            return (int(np.prod(s)),) if s else None

        if T in ("MatMul",):
            a, b = S(op.inputs[0]), S(op.inputs[1])
            if not a or not b:
                return None
            if len(a) == 2 and len(b) == 2:
                return (a[0], b[1])
            # batch matmul：按 numpy 广播规则拼
            return tuple(np.broadcast_shapes(a[:-2] or (1,), b[:-2] or (1,))) + (a[-2], b[-1])

        if T == "Gemm":
            a, b = S(op.inputs[0]), S(op.inputs[1])
            if not a or not b:
                return None
            m = a[0]
            n = b[0] if int(op.attrs.get("transB", 0)) else b[1]
            return (m, n)

        if T in ("Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Mod"):
            shapes = [S(x) for x in op.inputs[:2]]
            if any(s is None for s in shapes):
                return None
            try:
                return tuple(np.broadcast_shapes(*shapes))
            except Exception:
                return None

        if T == "Concat":
            ss = [S(x) for x in op.inputs]
            if any(s is None for s in ss):
                return None
            ax = int(op.attrs.get("axis", 0))
            ax = ax if ax >= 0 else ax + len(ss[0])
            out = list(ss[0])
            out[ax] = sum(s[ax] for s in ss)
            return tuple(out)

        if T == "Slice":
            src = S(op.inputs[0])
            if src is None:
                return None
            starts = self._const_vals.get(op.inputs[1]) if len(op.inputs) > 1 else None
            ends = self._const_vals.get(op.inputs[2]) if len(op.inputs) > 2 else None
            axes = self._const_vals.get(op.inputs[3]) if len(op.inputs) > 3 else None
            steps = self._const_vals.get(op.inputs[4]) if len(op.inputs) > 4 else None
            if starts is None or ends is None:
                return None
            st = np.asarray(starts).ravel().tolist()
            en = np.asarray(ends).ravel().tolist()
            ax = np.asarray(axes).ravel().tolist() if axes is not None else list(range(len(st)))
            sp = np.asarray(steps).ravel().tolist() if steps is not None else [1] * len(st)
            out = list(src)
            for i, a in enumerate(ax):
                a = a if a >= 0 else a + len(src)
                out[a] = len(range(*slice(st[i], en[i], sp[i]).indices(src[a])))
            return tuple(out)

        if T == "Gather":
            d, idx = S(op.inputs[0]), S(op.inputs[1])
            if d is None or idx is None:
                return None
            ax = int(op.attrs.get("axis", 0))
            ax = ax if ax >= 0 else ax + len(d)
            return tuple(d[:ax]) + tuple(idx) + tuple(d[ax + 1:])

        if T in ("Conv", "GroupConvolution"):
            src, w = S(op.inputs[0]), S(op.inputs[1])
            if src is None or w is None:
                return None
            st = list(op.attrs.get("strides", [1, 1]))
            pads = list(op.attrs.get("pads", [0, 0, 0, 0]))
            dils = list(op.attrs.get("dilations", [1, 1]))
            n, cout = src[0], w[0]
            out = [n, cout]
            for i in range(2, len(src)):
                k = w[i] if i < len(w) else 1
                num = src[i] + pads[i - 2] + pads[i] - dils[i - 2] * (k - 1) - 1
                out.append(num // st[i - 2] + 1)
            return tuple(out)

        if T in ("MaxPool", "AveragePool"):
            src = S(op.inputs[0])
            if src is None:
                return None
            k = list(op.attrs.get("kernel_shape", [1, 1]))
            st = list(op.attrs.get("strides", k))
            pads = list(op.attrs.get("pads", [0, 0, 0, 0]))
            out = list(src[:2])
            for i in range(2, len(src)):
                num = src[i] + pads[i - 2] + pads[i] - k[i - 2]
                out.append(num // st[i - 2] + 1)
            return tuple(out)

        if T == "GlobalAveragePool" or T == "GlobalMaxPool":
            src = S(op.inputs[0])
            return tuple(list(src[:2]) + [1] * (len(src) - 2)) if src else None

        if T in ("ReduceMean", "ReduceMax", "ReduceSum"):
            src = S(op.inputs[0])
            if src is None:
                return None
            axes = self._const_vals.get(op.inputs[1]) if len(op.inputs) > 1 else None
            keep = bool(op.attrs.get("keepdims", 1))
            if axes is None:
                return tuple(1 for _ in src) if keep else ()
            ax = [a if a >= 0 else a + len(src) for a in np.asarray(axes).ravel().tolist()]
            if keep:
                return tuple(1 if i in ax else d for i, d in enumerate(src))
            return tuple(d for i, d in enumerate(src) if i not in ax)

        if T == "Softmax":
            return S(op.inputs[0])

        ONE = {"Relu", "Sigmoid", "Tanh", "Gelu", "Silu", "Erf", "Sqrt", "Exp",
               "Log", "Abs", "Neg", "Identity", "Dropout", "Clip", "Cast",
               "LayerNormalization", "LayerNorm"}
        if T in ONE:
            return S(op.inputs[0])

        return None

    def _emit_leaky(self, op):
        """LeakyRelu → PReLU(x, slope)（与历史对照的图转换结果一致）。"""
        alpha = float(op.attrs.get("alpha", 0.01))
        shp = self._shape_of(op.inputs[0])
        slope = np.full((1, shp[1]) + (1,) * (len(shp) - 2), alpha, dtype=np.float32)
        sname = self._const(f"{op.name}/slope", slope)
        lay = self._new_layer("PReLU", op.name)
        self._bind_inputs(lay, [op.inputs[0], sname])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_reciprocal(self, op):
        """Reciprocal → Divide(1, x)。OV 实测走 Divide，不用 Power(-1)。"""
        shp = self._shape_of(op.inputs[0])
        one = self._const(f"{op.name}/one", np.ones(shape=(1,), dtype=np.float32))
        lay = self._new_layer("Divide", op.name, data={"auto_broadcast": "numpy"})
        self._bind_inputs(lay, [one, op.inputs[0]])
        self._bind_out(lay, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_batchnorm(self, op):
        """BatchNorm → Mul(scale) + Add(offset)。OV 实测就是折成逐通道仿射。

        scale = gamma / sqrt(var + eps)，offset = beta - mean * scale。
        输入约定：x, gamma, beta, mean, var。
        """
        vals = self._const_vals
        shp = self._shape_of(op.inputs[0])
        eps = float(op.attrs.get("epsilon", 1e-5))
        if any(x in self._external_set for x in op.inputs[1:5]):
            self._emit_batchnorm_dynamic(op, shp, eps)
            return
        g = np.asarray(vals[op.inputs[1]], dtype=np.float32)
        b = np.asarray(vals[op.inputs[2]], dtype=np.float32)
        m = np.asarray(vals[op.inputs[3]], dtype=np.float32)
        v = np.asarray(vals[op.inputs[4]], dtype=np.float32)
        eps = float(op.attrs.get("epsilon", 1e-5))
        scale = (g / np.sqrt(v + eps)).astype(np.float32)
        offset = (b - m * scale).astype(np.float32)
        c = shp[1] if len(shp) > 1 else 1
        shape = (1, c) + (1,) * (len(shp) - 2)
        sn = self._const(f"{op.name}/scale", scale.reshape(shape))
        on = self._const(f"{op.name}/offset", offset.reshape(shape))
        mul = self._new_layer("Multiply", f"{op.name}/mul", data={"auto_broadcast": "numpy"})
        self._bind_inputs(mul, [op.inputs[0], sn])
        mid = f"{op.name}/mul_out"
        self._bind_out(mul, mid, self._shape_of_op_out(op), self.weight_dtype)
        add = self._new_layer("Add", op.name, data={"auto_broadcast": "numpy"})
        self._bind_inputs(add, [mid, on])
        self._bind_out(add, op.outputs[0], self._shape_of_op_out(op), self.weight_dtype)

    def _emit_batchnorm_dynamic(self, op, shp, eps):
        """BatchNorm 的外置权重版：gamma/beta/mean/var 是图 Parameter，按
        y = (x - mean) / sqrt(var + eps) * gamma + beta 现场算（不折常量）。"""
        out_shape = self._shape_of_op_out(op)
        c = shp[1] if len(shp) > 1 else 1
        bshape = (1, c) + (1,) * (len(shp) - 2)
        bpat = self._const(f"{op.name}/bn_shape", np.asarray(bshape, np.int64))

        def _rs(src, tag):
            rs = self._new_layer("Reshape", f"{op.name}/{tag}_rs",
                                 data={"special_zero": False})
            self._bind_inputs(rs, [src, bpat])
            nm = f"{op.name}/{tag}_b"
            self._bind_out(rs, nm, bshape, self.weight_dtype)
            return nm

        x = op.inputs[0]
        gn = _rs(op.inputs[1], "gamma")
        bn = _rs(op.inputs[2], "beta")
        mn = _rs(op.inputs[3], "mean")
        vn = _rs(op.inputs[4], "var")
        sub = self._new_layer("Subtract", f"{op.name}/xc", data={"auto_broadcast": "numpy"})
        self._bind_inputs(sub, [x, mn])
        self._bind_out(sub, f"{op.name}/xc_o", out_shape, self.weight_dtype)
        ec = self._const(f"{op.name}/eps", np.asarray(eps, np.float32))
        ad = self._new_layer("Add", f"{op.name}/v_eps", data={"auto_broadcast": "numpy"})
        self._bind_inputs(ad, [vn, ec])
        self._bind_out(ad, f"{op.name}/v_eps_o", bshape, self.weight_dtype)
        sq = self._new_layer("Sqrt", f"{op.name}/std")
        self._bind_inputs(sq, [f"{op.name}/v_eps_o"])
        self._bind_out(sq, f"{op.name}/std_o", bshape, self.weight_dtype)
        dv = self._new_layer("Divide", f"{op.name}/norm", data={"auto_broadcast": "numpy"})
        self._bind_inputs(dv, [f"{op.name}/xc_o", f"{op.name}/std_o"])
        self._bind_out(dv, f"{op.name}/norm_o", out_shape, self.weight_dtype)
        mu = self._new_layer("Multiply", f"{op.name}/scale", data={"auto_broadcast": "numpy"})
        self._bind_inputs(mu, [f"{op.name}/norm_o", gn])
        self._bind_out(mu, f"{op.name}/scale_o", out_shape, self.weight_dtype)
        add = self._new_layer("Add", op.name, data={"auto_broadcast": "numpy"})
        self._bind_inputs(add, [f"{op.name}/scale_o", bn])
        self._bind_out(add, op.outputs[0], out_shape, self.weight_dtype)

    def _emit_argmax(self, op, is_min=False):
        """ArgMax/ArgMin → TopK(k=1) + Reshape。OV 实测走 TopK，不是 ArgMax 层。

        索引输出在图内是 i32（int64 已在图上统一降位），边界由 loader 转 int64。
        """
        in_shape = self._shape_of(op.inputs[0])
        axis = int(op.attrs.get("axis", 0)) % len(in_shape)
        keep = bool(int(op.attrs.get("keepdims", 1)))
        # K 必须是 I64 标量、层版本 opset11 —— 照 OV 自己的 TopK 层（实测），
        # 用 i32 的 K 会报 index '1' out of range
        kname = self._const(f"{op.name}/k",
                           np.asarray(1, dtype=np.int64).reshape(()), force_dtype="int64")
        lay = self._new_layer("TopK", op.name,
                              data={"axis": axis, "mode": "min" if is_min else "max",
                                    "sort": "value", "index_element_type": "i32",
                                    "stable": False})
        lay.version = "opset11"
        self._bind_inputs(lay, [op.inputs[0], kname])
        vname, iname = f"{op.name}/values", f"{op.name}/indices"
        top_shape = list(in_shape)
        top_shape[axis] = 1
        self._bind_out(lay, vname, tuple(top_shape), self.weight_dtype)
        self._bind_out(lay, iname, tuple(top_shape), "int32")
        # TopK 只给 1 个索引，语义是丢掉这一维（keepdims=0）或保留 1（keepdims=1）
        out_shape = tuple(self._shape_of_op_out(op))
        if tuple(top_shape) != out_shape:
            # Squeeze(axes) —— OV 的 ArgMax 就是 TopK + Squeeze；
            # 用 Reshape 只有 1 个输入会被 IR 判成 index '1' out of range
            ax = self._const(f"{op.name}/sq_ax",
                             np.asarray([axis], dtype=np.int64), force_dtype="int64")
            rs = self._new_layer("Squeeze", f"{op.name}/rs")
            self._bind_inputs(rs, [iname, ax])
            self._bind_out(rs, op.outputs[0], out_shape, "int32")
        else:
            # keepdims=1 时 TopK 的 [.., 1, ..] 形状就是输出形状，直接改名，不能发 Identity 层
            self._alias_out(iname, op.outputs[0])

    def _shape_of_op_out(self, op, idx: int = 0) -> tuple:
        name = op.outputs[idx]
        if self._graph is not None and name in self._graph.shapes:
            return tuple(self._graph.shapes[name])
        s = self._infer_shape(op)
        if s is not None:
            self._graph.shapes[name] = s  # 回填，后续消费者复用同一份
            return s
        raise IrExportError(
            f"节点 {op.name}({op.type}) 的输出 {name} 没有 shape 记录，也无法推导")

    # ------------------------------------------------------------- 常量折叠
    def _fold_constants(self, graph):
        """把所有输入都是常量的节点直接算掉。

        Transformer 图里 Shape/Slice/Gather/Concat/Unsqueeze/Squeeze/Mod 这一大票
        只跟维度有关，静态图下全是常量。折掉以后 IR 里只剩真正的数值计算，
        既少编译节点，也避开 vpux 对 shape 算子的支持差异。
        """
        from ..backends.cpu.executor import OPS

        live = []
        for op in graph.topo():
            if self._fold_one(op, OPS):
                self.fold_log[op.type] = self.fold_log.get(op.type, 0) + 1
                continue
            live.append(op)
        return live

    def _fold_one(self, op, OPS) -> bool:
        # Shape 的输出只依赖输入维度，不看数值，运行时张量也能折
        if op.type == "Shape":
            shp = self._graph.shapes.get(op.inputs[0])
            if shp is None:
                return False
            self._const_vals[op.outputs[0]] = np.array(shp, dtype=np.int64)
            return True

        if self._external_set and any(n in self._external_set for n in op.inputs):
            # 外置权重是运行期才绑定的 Parameter，不能当常量折进图里
            return False
        if not op.inputs or not all(n in self._const_vals for n in op.inputs):
            return False
        fn = OPS.get(op.type)
        if fn is None:
            return False
        vals = dict(self._const_vals)
        for n in op.inputs:
            v = vals[n]
            if v.dtype == np.float16:
                vals[n] = v.astype(np.float32)
        try:
            out = fn(op, vals)
        except Exception:
            return False
        if not out or op.outputs[0] not in out:
            return False
        for k, v in out.items():
            if k in op.outputs:
                self._const_vals[k] = np.asarray(v)
        return True

    # ------------------------------------------------------------- 主流程
    def export(self, graph) -> tuple[bytes, bytes]:
        self._reset()
        self._graph = graph
        if not self.net_name:
            self.net_name = graph.name

        self._external_set = set(self.external_weights) & set(graph.weights)
        self._const_vals = {
            k: np.asarray(v) for k, v in graph.weights.items()
            if k not in self._external_set
        }
        live_ops = self._fold_constants(graph)

        # Parameter：图内统一按 weight_dtype（默认 f16）算，input 也按同一精度声明
        for t in graph.inputs:
            # 段间边界张量常被记成 f16（图内统一精度），f32 档编译时要一起抬回 f32，
            # 否则 Parameter 端口 f16 与段内 f32 常量直接混型（X18 实测 sdpa 段）。
            dt = self.weight_dtype if t.dtype in (
                "float32", "float64", "float16", "bfloat16", "bool") else t.dtype
            lay = self._new_layer("Parameter", t.name, data={
                "shape": t.shape, "element_type": PRECISION.get(dt, ("f32",))[0]})
            self._bind_out(lay, t.name, t.shape, dt, port_names=t.name)

        # 外置权重：作为额外 Parameter 端口挂在激活输入之后（顺序固定为名字排序），
        # blob 本身不带权重字节；运行期由 NpuCompiled 通过 bindings 绑定 host 池地址。
        for name in sorted(self._external_set):
            arr = np.asarray(graph.weights[name])
            if str(arr.dtype) in ("float32", "float64", "float16", "bfloat16"):
                dt = self.weight_dtype
                shape = tuple(arr.shape)
            else:
                dt = str(arr.dtype)
                shape = tuple(arr.shape)
            lay = self._new_layer("Parameter", name, data={
                "shape": shape, "element_type": PRECISION.get(dt, ("f32",))[0]})
            self._bind_out(lay, name, shape, dt, port_names=name)

        for op in live_ops:
            self._emit_op(op)

        # Result：port 的 precision 必须跟生产者一致，不能沿用外部图原始的 f32
        for t in graph.outputs:
            self._ensure_const(t.name)
            lay = self._new_layer("Result", f"{t.name}/sink")
            src = self._producer[t.name]
            lay.inputs.append((t.name, src[3], src[2]))
            lay.out_names.append(t.name)

        return self._serialize()

    # ------------------------------------------------------------- 序列化
    def _serialize(self) -> tuple[bytes, bytes]:
        out = ['<?xml version="1.0"?>']
        out.append(f'<net name={quoteattr(self.net_name or "npux")} version="{self.net_version}">')
        out.append("\t<layers>")

        for lay in self._layers:
            attrs = "".join(f' {k}={quoteattr(str(v))}' for k, v in lay.layer_attrs.items())
            if lay.out_names:
                attrs += f' output_names={quoteattr(",".join(lay.out_names))}'
            out.append(f'\t\t<layer id="{lay.id}" name={quoteattr(lay.name)} '
                       f'type="{lay.type}" version="{lay.version}"{attrs}>')

            if lay.data:
                pairs = []
                for k, v in lay.data.items():
                    if k == "shape":
                        pairs.append(f'shape="{_fmt_dims(v)}"')
                    elif isinstance(v, bool):
                        pairs.append(f'{k}="{"true" if v else "false"}"')
                    else:
                        pairs.append(f'{k}="{_attr_str(v)}"')
                out.append(f"\t\t\t<data {' '.join(pairs)} />")

            if lay.inputs:
                out.append("\t\t\t<input>")
                for i, (name, shape, dtype) in enumerate(lay.inputs):
                    prec = PRECISION.get(dtype, ("f32", "FP32"))[1]
                    out.append(f'\t\t\t\t<port id="{i}" precision="{prec}">')
                    for d in shape:
                        out.append(f"\t\t\t\t\t<dim>{int(d)}</dim>")
                    out.append("\t\t\t\t</port>")
                out.append("\t\t\t</input>")

            if lay.outputs:
                out.append("\t\t\t<output>")
                base = len(lay.inputs)
                for i, (name, shape, dtype) in enumerate(lay.outputs):
                    prec = PRECISION.get(dtype, ("f32", "FP32"))[1]
                    nm = ""
                    pn = lay.port_names[i] if i < len(lay.port_names) else None
                    if pn:
                        nm = f' names={quoteattr(str(pn))}'
                    out.append(f'\t\t\t\t<port id="{base + i}" precision="{prec}"{nm}>')
                    for d in shape:
                        out.append(f"\t\t\t\t\t<dim>{int(d)}</dim>")
                    out.append("\t\t\t\t</port>")
                out.append("\t\t\t</output>")

            out.append("\t\t</layer>")

        out.append("\t</layers>")
        out.append("\t<edges>")
        for lay in self._layers:
            for i, (name, shape, dtype) in enumerate(lay.inputs):
                src = self._producer.get(name)
                if src is None:
                    raise IrExportError(f"边 {name} 没有源")
                out.append(f'\t\t<edge from-layer="{src[0]}" from-port="{src[1]}" '
                           f'to-layer="{lay.id}" to-port="{i}" />')
        out.append("\t</edges>")
        out.append("</net>")

        xml = ("\n".join(out) + "\n").encode("utf-8")
        return xml, bytes(self._bin)


def _downcast_int64_io(graph):
    """图输入/输出边界把 int64 统一降成 int32（NPU IO 端口只认 i32）。"""
    from ..ir import Graph, Tensor

    def _fix(tensors, dtypes):
        changed = False
        out = []
        for t in tensors:
            if str(getattr(t, "dtype", "")) == "int64":
                out.append(Tensor(t.name, tuple(t.shape), "int32"))
                dtypes[t.name] = "int32"
                changed = True
            else:
                out.append(t)
        return changed, out

    dtypes = dict(getattr(graph, "dtypes", {}) or {})
    ci, inputs = _fix(list(graph.inputs), dtypes)
    co, outputs = _fix(list(graph.outputs), dtypes)
    if not (ci or co):
        return graph
    return Graph(graph.name, inputs, outputs, graph.ops, graph.weights,
                 graph.shapes, dtypes)


def export_ir(graph, weight_dtype="float16", external_weights=None):
    """导出 IR v11。``external_weights`` 里的 graph.weights 不落 Const，发成
    Parameter 端口外置（裸权重模板，任意权重可换、运行期绑 host 池）。"""
    graph = _downcast_int64_io(graph)
    cf = (getattr(graph, "meta", None) or {}).get("control_flow")
    if cf and cf.get("ops"):
        ops = [o.get("op_type", "?") if isinstance(o, dict) else str(o)
               for o in cf["ops"]]
        raise NotImplementedError(
            f"静态 IR 导出不支持子图控制流：{', '.join(ops)}")
    return IrExporter(weight_dtype=weight_dtype,
                      external_weights=external_weights).export(graph)

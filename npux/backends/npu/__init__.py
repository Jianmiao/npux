"""NPU 后端：VCL 编译 + Level Zero 执行。

底层能力已经在 npux.vcl / npux.zero 验证通过（cosine 1.000000）。
本模块只做适配：把 IR 图翻译成 VCL 需要的 IR 包，再包成 CompiledGraph。
"""

from dataclasses import replace
import json
import os
from pathlib import Path

from ... import vcl, zero
from ...backends import Backend, CompiledGraph

# SUPPORTED_OPS 只是「值得去标定的算子清单」，不参与 supports() 判断。
# 真正的能力判据是 bench/s2_op_capability.json —— 那份表里每一项都是用 VCL
# 真编译一次得到的结论（"does support"），比 QueryNetwork 的 "may support" 更强。
SUPPORTED_OPS = {
    "MatMul", "Gemm", "Add", "Mul", "Sub", "Div",
    "Relu", "Sigmoid", "Tanh", "Gelu", "Silu", "Softmax",
    "LayerNormalization", "RMSNorm", "Reshape", "Transpose", "Flatten",
    "Squeeze", "Unsqueeze", "Concat", "Split", "Slice", "Gather", "Cast",
    "Conv", "MaxPool", "AveragePool", "GlobalAveragePool", "Clip",
    "Erf", "Sqrt", "Mod", "Shape", "Identity",
}

_CAP_PATH = Path(__file__).resolve().parents[3] / "bench" / "s2_op_capability.json"
_QN_PATH = Path(__file__).resolve().parents[3] / "bench" / "s2_query_network.json"
_PROBE_PATH = Path(__file__).resolve().parents[3] / "bench" / "s3_op_probe.json"
_X7_PATH = Path(__file__).resolve().parents[3] / "bench" / "x7_op_calib.json"
# X60：四目标（3720/4000/5010/5020）统一探针集 QueryNetwork+真编译标定
_TARGET_CAP_PATH = Path(__file__).resolve().parents[3] / "docs" / "x60_target_capability.json"
_CAP = None
_QN = None
_TARGET_CAP = None
_TARGET_CAP_LOADED = False


def _extra_options() -> list | None:
    """给 VCL 的额外编译选项，空格分隔，例如 NPU_TURBO=YES NPU_TILES=2。"""
    raw = os.environ.get("NPUX_EXTRA_OPTIONS", "").strip()
    return raw.split() if raw else None


def query_table() -> dict:
    """官方 QueryNetwork 的结果（bench/s2_query_network.json + bench/s3_op_probe.json）。

    这是能力的首选判据：`vcl.query_network()` 直接问编译器「这层能不能落在 NPU 上」，
    不编译、不出 blob。S2 的 26 个算子与真编译结论完全一致（0 冲突）。

    S3 补测（bench/s3_op_probe.json）：S2 的 26 个是 5 个基准模型的算子并集，不是 NPU 的
    能力全集。架构构造器用到的 Neg(Sigmoid/ReduceMean/Tanh/Exp/Pow) 单独构最小图查过，
    全部 SUPPORTED —— 只补进没有被 S2 覆盖的项，S2 结论原样保留。
    """
    global _QN
    if _QN is None:
        try:
            _QN = dict(json.loads(_QN_PATH.read_text(encoding="utf-8")).get("ops", {}))
        except Exception:
            _QN = {}
        try:
            probe = json.loads(_PROBE_PATH.read_text(encoding="utf-8"))
            for k, v in probe.items():
                if k not in _QN and v.get("query_ok"):
                    _QN[k] = {"query_ok": True, "source": "s3_op_probe",
                              "n_layers": v.get("n_layers")}
        except Exception:
            pass
        try:
            # X7：ATen lowering 新用到的 IR 算子（激活/归约/卷积转置/实列归一化 …）
            # 逐个最小图跑 QueryNetwork + 真编译，两个都过才算支持。
            x7 = json.loads(_X7_PATH.read_text(encoding="utf-8"))
            for k, v in x7.items():
                if k in _QN:
                    continue
                ok = bool(v.get("query_ok")) and bool(v.get("compile_ok", True))
                _QN[k] = {"query_ok": ok, "source": "x7_op_calib",
                          "n_layers": v.get("n_layers")}
        except Exception:
            pass
    return _QN


def capability_table() -> dict:
    """已标定的算子能力表；缺失时返回空表（回落到 SUPPORTED_OPS）。"""
    global _CAP
    if _CAP is None:
        try:
            _CAP = json.loads(_CAP_PATH.read_text(encoding="utf-8"))
        except Exception:
            _CAP = {}
    return _CAP


def target_capability_doc() -> dict:
    """X60 四目标能力表文档（docs/x60_target_capability.json），缺失返回空 dict。"""
    global _TARGET_CAP, _TARGET_CAP_LOADED
    if not _TARGET_CAP_LOADED:
        try:
            _TARGET_CAP = json.loads(_TARGET_CAP_PATH.read_text(encoding="utf-8"))
        except Exception:
            _TARGET_CAP = {}
        _TARGET_CAP_LOADED = True
    return _TARGET_CAP or {}


def target_capability_table(platform: str | None) -> dict:
    """返回某目标平台（3720/4000/5010/5020）的 IR 算子记录表；没有该目标返回 {}。"""
    if not platform:
        return {}
    doc = target_capability_doc()
    rec = (doc.get("targets") or {}).get(str(platform))
    if not isinstance(rec, dict):
        return {}
    return rec.get("ops") or {}


def target_capability_summary(platform: str | None) -> dict:
    """某目标的标定元数据（编译器版本、支持/失败数量等）。"""
    doc = target_capability_doc()
    rec = (doc.get("targets") or {}).get(str(platform)) if platform else None
    if not isinstance(rec, dict):
        return {}
    return {k: v for k, v in rec.items() if k != "ops"}


class NpuCompiled(CompiledGraph):
    """一段子图在 NPU 上的可执行对象。

    args 来自 zero.Graph：IO 已按 zeMemAllocHost 预分配，run() 只做
    host 内存拷贝 + 一次 graph execute。
    """

    def __init__(self, npu_graph, runtime, meta=None, port_names=None):
        # VCL/IR 会把 Result 层的名字改写成层名（不带 _output_0 后缀），
        # 与图里的张量名不一致。纯整图执行时进出都是 input/output 看不出问题，
        # 多段混合执行必须按位置映射回图上的张量名，否则下游段拿不到值。
        self._in_map = None
        self._out_map = None
        if port_names:
            ins, outs = port_names
            self._in_map = list(ins)
            self._out_map = list(outs)
            input_names = self._in_map
            output_names = self._out_map
        else:
            input_names = [a.name for a in npu_graph.inputs]
            output_names = [a.name for a in npu_graph.outputs]
        super().__init__("npu", npu_graph.handle, input_names, output_names, meta)
        self.rt = runtime
        self.graph = npu_graph

    @property
    def args(self):
        return self.graph.args

    def run(self, feeds: dict, copy: bool = True) -> dict:
        if self._in_map:
            src = dict(feeds)
            feeds = {}
            for a, n in zip(self.graph.inputs, self._in_map):
                if n in src:
                    feeds[a.name] = src[n]
                elif a.name in src:
                    feeds[a.name] = src[a.name]
                else:
                    raise KeyError(f"NPU 段缺少输入 {n}（blob 端口名 {a.name}）")
        res = self.graph.run(feeds, copy=copy)
        if self._out_map:
            keys = list(res)
            return {self._out_map[i] if i < len(self._out_map) else k: res[k]
                    for i, k in enumerate(keys)}
        return res

    def close(self):
        try:
            self.graph.close()
        except Exception:
            pass


class NpuBackend(Backend):
    name = "npu"
    priority = 10

    def __init__(self):
        self._rt = None
        self._err = None
        self._cap_platform = None

    def available(self) -> bool:
        if self._rt is not None:
            return True
        if self._err is not None:
            return False
        try:
            self._rt = zero.Runtime()
            return True
        except Exception as e:  # 驱动缺失时不该让整个引擎挂掉
            self._err = repr(e)
            return False

    def can_execute(self) -> bool:
        return True

    @property
    def runtime(self):
        if self._rt is None:
            self._rt = zero.Runtime()
        return self._rt

    @property
    def compiler(self):
        if not hasattr(self, "_compiler"):
            self._compiler = vcl.Compiler()
        return self._compiler

    @property
    def cache_tag(self) -> str:
        """进程内 blob 缓存键附加项：目标平台 + 编译器版本。"""
        try:
            t = self.compiler.target
            v = self.compiler.info.version
            return f"target={t.platform if t else '?'};compiler={v[0]}.{v[1]}"
        except Exception:  # noqa: BLE001
            return ""

    def _target_platform(self) -> str:
        """当前能力查询所用的目标平台：显式 compiler.target 优先，否则按环境/本机解析。"""
        comp = getattr(self, "_compiler", None)
        t = getattr(comp, "target", None) if comp is not None else None
        if t is not None:
            return t.platform
        if self._cap_platform is None:
            try:
                from ...targets import resolve_target
                self._cap_platform = resolve_target().platform
            except Exception:  # noqa: BLE001
                self._cap_platform = "3720"
        return self._cap_platform

    def supports(self, op) -> bool:
        # 判据优先级：
        #   1. X60 分目标能力表（同探针集四目标真编译；按 compiler.target 或本机目标选表）
        #   2. 官方 QueryNetwork（bench/s2_query_network.json）——直接问编译器，不编译
        #   3. VCL 真编译标定（bench/s2_op_capability.json）——旧 3720 兜底
        #   4. 都没有 -> False
        # 刻意不设手写白名单：回落到人工名单会让 coverage 变成照着自己写的表打勾。
        platform = self._target_platform()
        rec = target_capability_table(platform).get(op.type)
        if rec is not None:
            return bool(rec.get("ok"))
        qn = query_table().get(op.type)
        if qn is not None:
            return bool(qn.get("query_ok"))
        rec = capability_table().get(op.type)
        return bool(rec and rec.get("ok"))

    def uncalibrated(self, graph) -> list:
        """列出图里分目标表与旧能力表都没覆盖的算子，便于接入新算子时先补标。"""
        qn, cap = query_table(), capability_table()
        tcap = target_capability_table(self._target_platform())
        return sorted({op.type for op in graph.ops
                       if op.type not in tcap and op.type not in qn and op.type not in cap})

    def compile_blob(self, graph, shapes: dict = None, dtype: str = "float32"):
        """NPGraph 段 -> VCL blob，返回 ``(blob, meta, port_names)``。

        与 ``compile`` 分开，便于 TorchExportRunner 复用进程内 blob 缓存：
        命中缓存时直接 ``load_blob``，不重复调用 VCL 编译器。
        """
        dtype = os.environ.get("NPUX_COMPILE_DTYPE", dtype)
        from ...frontend.ir_export import export_ir

        shp = dict(graph.shapes)
        if shapes:
            shp.update({k: tuple(v) for k, v in shapes.items()})
        g = replace(graph, shapes=shp)

        prec = "f16" if dtype in ("float16", "f16") else "f32"
        xml, wbin = export_ir(g, weight_dtype="float16" if prec == "f16" else "float32")

        def _io_prec(t):
            """IO 精度不能一律套整图 f32/f16：GPT-2 的 input_ids/attention_mask
            是整型，套成 f16 后 Gather 索引语义直接坏掉（实测 cos 0.54）。"""
            dt = str(t.dtype).lower()
            if dt in ("int32", "int64"):
                return "i32"
            if dt in ("uint8", "int8"):
                return {"uint8": "u8", "int8": "i8"}[dt]
            # 浮点（含内部记成 f16 的布尔掩码）一律跟整图精度走：IR 里的端口精度
            # 已经被 export_ir 统一过，TensorSpec 再按图里原始 dtype 声明会跟 XML
            # 对不上，VCL 在常量折叠后按混型报错（X18：Multiply f32 vs f16）。
            return prec

        ins = [vcl.TensorSpec(i, _io_prec(t), len(t.shape)) for i, t in enumerate(g.inputs)]
        outs = [vcl.TensorSpec(i, _io_prec(t), len(t.shape)) for i, t in enumerate(g.outputs)]

        blob = self.compiler.compile(xml, wbin, ins, outs,
                                     extra_options=_extra_options())
        target = getattr(self.compiler, "target", None)
        meta = {
            "blob_bytes": len(blob),
            "xml_bytes": len(xml),
            "weights_bytes": len(wbin),
            "nodes": len(g.ops),
            "dtype": prec,
            "target": target.platform if target is not None else None,
            "device_id": getattr(self.compiler, "device_id", None),
            "tiles": self.compiler.info.tiles,
        }
        port_names = ([t.name for t in g.inputs], [t.name for t in g.outputs])
        return blob, meta, port_names

    def load_blob(self, blob: bytes, meta: dict, input_names: list, output_names: list):
        """加载已编译 blob，返回一个新的可执行对象（不重新编译）。"""
        npu_graph = self.runtime.load(blob)
        return NpuCompiled(npu_graph, self.runtime, meta=dict(meta or {}),
                           port_names=(list(input_names), list(output_names)))

    def compile(self, graph, shapes: dict = None, dtype: str = "float32") -> CompiledGraph:
        """NPGraph 段 -> IR v11 -> VCL blob -> zeGraph。

        `shapes` 提供段内未被生产者覆盖的张量维度（段输入来自上游时必需）。
        `dtype` 是整图精度。历史实测表明 f32 与 f16 延迟基本持平甚至更快，而 cosine 明显更高，所以默认 f32。
        """
        blob, meta, port_names = self.compile_blob(graph, shapes=shapes, dtype=dtype)
        return self.load_blob(blob, meta, port_names[0], port_names[1])

    def device_cost(self, op, shape):
        # NPU 11 TOPS，相对权重按 1 计；实际标定在 S2 用 profile 数据替换
        return super().device_cost(op, shape)

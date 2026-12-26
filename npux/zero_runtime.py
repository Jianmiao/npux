"""NPUX 零编译运行时：任意权重 / 任意新架构首次运行不调用 VCL 编译器。

设计要点
--------
* **用户侧只读产物**：本模块只加载 ``artifacts/zero_kernels``（或
  ``NPUX_ZERO_KERNEL_DIR``）下的 manifest + 预编译算子 blob，再通过 ``npux.zero``
  直接跑 NPU；运行期不 import ``npux.vcl``，不调用任何 Compiler。
* **固定算子库 + host 侧调度**：内核按固定 tile 形状/dtype 预编译，权重是内核的
  运行期输入端口（不是编进 blob 的常量）；任意线性层/MLP 拓扑由 host 侧循环分块
  组合，大维度不重编、换权重不重编。
* **覆盖边界**：当前算子库覆盖 MatMul/Gemm（带 bias）、基础逐元素
  （Add/Sub/Mul/Div/Max/Min/Pow、Relu/Silu/Sigmoid/Tanh/Exp/Abs/Neg/Sqrt/Log/
  Erf/Reciprocal/Ceil/Floor/Round/Softsign/HardSwish/HardSigmoid/Elu/Selu/
  LeakyRelu、Clip）、任意轴 ReduceSum/Mean/Max/Min/Prod/L2、任意轴/任意宽度
  Softmax 与 LayerNormalization（任意尾部归一化宽度、任意 epsilon），以及
  Reshape/Transpose/Squeeze/Unsqueeze/Flatten/Concat/Slice/Expand/Tile/Pad/
  Gather/GatherElements/Cast/Conv2D（im2col + 预编译线性 kernel）/
  ConvTranspose2D（线性 kernel + host col2im 累加）/
  AveragePool/MaxPool/GlobalAveragePool/GlobalMaxPool（窗口展开 + 预编译归约 kernel）/
  BatchNormalization/GroupNormalization/InstanceNormalization（归约/除/仿射 kernel）/
  Mod/LogSoftmax/ArgMax/TopK/Trilu/ScatterND/Resize（nearest/linear）。
  宽度不为 64 的 Norm/Softmax/Reduce 由固定 64 宽
  Reduce/逐元素/affine 内核在 host 侧分块组合，padding 不参与归约。
  未覆盖算子显式抛 ``UnsupportedOpError``（不会偷偷调用编译器或回退 CPU）。
  形状/索引搬运（Reshape/Transpose/Slice/Gather/Cast 等）走 host 侧 numpy
  视图/拷贝，数学计算仍由预编译 NPU 内核完成。

开发期预编译脚本：``bench/build_zero_kernels.py``。
"""

from __future__ import annotations

import ctypes
import hashlib
import bisect
import itertools
import json
import weakref
import math
import os
import threading
import time
import warnings
import weakref
from pathlib import Path

import numpy as np

_FASTCAST = None
_FASTCAST_TRIED = False


def _strided3d(a):
    """Return (n0, n1, cols, s0, s1) for a contiguous-last-dim 3D view.

    Accepts ndim==3 or ndim==4 with leading dim 1, requiring non-negative
    element strides divisible by itemsize. Strides are returned in elements.
    """
    if not isinstance(a, np.ndarray):
        return None
    es = a.dtype.itemsize
    if es not in (2, 4):
        return None
    if a.ndim == 3:
        sh = a.shape
        st = a.strides
    elif a.ndim == 4 and a.shape[0] == 1:
        sh = a.shape[1:]
        st = a.strides[1:]
    else:
        return None
    if sh[0] <= 0 or sh[1] <= 0 or sh[2] <= 0:
        return None
    if (st[2] != es or st[0] <= 0 or st[1] <= 0
            or st[0] % es != 0 or st[1] % es != 0):
        return None
    return (int(sh[0]), int(sh[1]), int(sh[2]),
            int(st[0] // es), int(st[1] // es))


def _get_fastcast():
    """懒加载可选 native/_fastcast.dll（AVX2+F16C+OpenMP 单趟宿主转换）。

    缺失时所有调用点回退 numpy/torch 慢路径；仅优化 host 数值转换，不涉及
    NPU 内核、权重格式或零编译边界。
    """
    global _FASTCAST, _FASTCAST_TRIED
    if _FASTCAST_TRIED:
        return _FASTCAST
    _FASTCAST_TRIED = True
    try:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "_fastcast.dll")
        lib = ctypes.CDLL(p)
        sig = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        for name in ("fast_f16_to_f32_bf16", "fast_f16_to_f32",
                     "fast_f32_bf16", "fast_f32_to_f16"):
            fn = getattr(lib, name)
            fn.argtypes = sig
            fn.restype = None
        for name in ("fast_all_finite_f16", "fast_all_finite_f32"):
            fn = getattr(lib, name)
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int64]
            fn.restype = ctypes.c_int
        sig2d = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                 ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        for name in ("fast_f16_to_f32_bf16_2d", "fast_f32_to_f16_2d",
                     "fast_f16_to_f32_2d"):
            fn = getattr(lib, name)
            fn.argtypes = sig2d
            fn.restype = None
        fn = lib.fast_scale_f32_to_f16_3d
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                       ctypes.c_int64, ctypes.c_int64,
                       ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
        fn.restype = None
        fn = lib.fast_copy_f16_bf16_round
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        fn.restype = None
        fn = lib.fast_copy_f16_bf16_round_2d
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int64, ctypes.c_int64,
                       ctypes.c_int64, ctypes.c_int64]
        fn.restype = None
        fn = lib.fast_add_f16_f32_bf16
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int64, ctypes.c_int]
        fn.restype = None
        fn = lib.fast_add_f16_f16_to_f16_bf16
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int64, ctypes.c_int]
        fn.restype = None
        fn = lib.fast_add_f16_f32_to_f16_bf16
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int64, ctypes.c_int]
        fn.restype = None
        fn = lib.fast_f16_bf16_round_inplace
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        fn.restype = None
        fn = lib.fast_scale_f16_to_f16_3d
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                       ctypes.c_int64, ctypes.c_int64,
                       ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
        fn.restype = None
        fn = lib.fast_gn_stats
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                       ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = None
        fn = getattr(lib, "fast_add_f16_f32_to_f16_bf16_2d", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int64,
                           ctypes.c_void_p, ctypes.c_int64,
                           ctypes.c_void_p, ctypes.c_int64,
                           ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
            fn.restype = None
        fn = getattr(lib, "fast_add_f16_f16_to_f16_bf16_2d", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int64,
                           ctypes.c_void_p, ctypes.c_int64,
                           ctypes.c_void_p, ctypes.c_int64,
                           ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
            fn.restype = None
        sig3d = [ctypes.c_void_p, ctypes.c_void_p,
                 ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                 ctypes.c_int64, ctypes.c_int64,
                 ctypes.c_int64, ctypes.c_int64]
        for _n3 in ("fast_f16_to_f32_3d", "fast_f16_to_f32_bf16_3d",
                    "fast_f32_to_f16_3d"):
            _f3 = getattr(lib, _n3, None)
            if _f3 is not None:
                _f3.argtypes = sig3d
                _f3.restype = None
        _FASTCAST = lib
    except Exception:  # noqa: BLE001
        _FASTCAST = None
    return _FASTCAST


class ZeroRuntimeError(RuntimeError):
    """零编译运行时错误基类。"""


class KernelLibraryError(ZeroRuntimeError):
    """内核库缺失/损坏/不兼容。"""


class UnsupportedOpError(ZeroRuntimeError):
    """当前预编译内核库未覆盖该算子或形状。"""


SUPPORTED_OPS = (
    "Identity", "MatMul", "Gemm",
    "Add", "Sub", "Mul", "Div", "Max", "Min", "Pow", "Clip",
    "Relu", "Silu", "Sigmoid", "Tanh", "Exp", "Abs", "Neg", "Sqrt", "Log",
    "Erf", "Reciprocal", "Ceil", "Floor", "Round", "Softsign", "HardSwish",
    "HardSigmoid", "Elu", "Selu", "LeakyRelu", "Conv", "ConvTranspose",
    "AveragePool", "MaxPool", "GlobalAveragePool", "GlobalMaxPool",
    "Mod", "LogSoftmax", "ArgMax", "TopK", "Trilu", "ScatterND", "Resize",
    "IndexReduce", "GridSample", "NanToNum",
    "BatchNormalization", "GroupNormalization", "InstanceNormalization",
    "ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL2",
    "Softmax", "LayerNormalization",
    "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten", "Concat",
    "Slice", "Expand", "Tile", "Pad", "Gather", "GatherElements", "Cast",
)
"""当前零编译运行时直接接受的 IR 算子名（用于覆盖诊断/清单）。"""

_SUPPORTED_SET = frozenset(SUPPORTED_OPS)


def diagnose_graph(graph) -> dict:
    """按算子类型统计整图零编译覆盖情况（不编译、不初始化 NPU 运行时）。"""
    counts: dict[str, int] = {}
    for op in graph.topo():
        t = getattr(op, "type", None)
        counts[t] = counts.get(t, 0) + 1
    total = sum(counts.values())
    unsupported_counts = {k: v for k, v in counts.items() if k not in _SUPPORTED_SET}
    supported_counts = {k: v for k, v in counts.items() if k in _SUPPORTED_SET}
    supported_n = sum(supported_counts.values())
    unsupported_n = sum(unsupported_counts.values())
    return {
        "total_ops": total,
        "supported_ops": sorted(supported_counts),
        "supported_count": supported_n,
        "unsupported_ops": sorted(unsupported_counts),
        "unsupported_op_counts": dict(sorted(unsupported_counts.items())),
        "unsupported_count": unsupported_n,
        "op_counts": dict(sorted(counts.items())),
        "coverage": (supported_n / total) if total else 1.0,
        "all_supported": unsupported_n == 0,
    }

_UNARY_KINDS = {
    "Relu": "relu", "Silu": "silu", "Sigmoid": "sigmoid", "Tanh": "tanh",
    "Exp": "exp", "Abs": "abs", "Neg": "neg", "Sqrt": "sqrt", "Log": "log",
    "Erf": "erf", "Reciprocal": "reciprocal", "Ceil": "ceil", "Floor": "floor",
    "Round": "round", "Softsign": "softsign", "HardSwish": "hardswish",
    "HardSigmoid": "hardsigmoid", "Elu": "elu", "Selu": "selu",
    "LeakyRelu": "leakyrelu",
}
_BINARY_KINDS = {
    "Add": "add", "Sub": "sub", "Mul": "mul", "Div": "div",
    "Max": "max", "Min": "min", "Pow": "pow",
}
# Ops that preserve/consume f16 activations without an implicit f32 roundtrip.
_F16_PASSTHROUGH_OPS = frozenset({
    "Identity", "MatMul", "Gemm", "Add", "Cast", "Conv",
    "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten",
    "Expand", "Slice", "Concat",
})


def default_kernel_dir() -> Path:
    env = os.environ.get("NPUX_ZERO_KERNEL_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    # 源码仓库布局：npux/ 的上一级 artifacts/zero_kernels
    cand = here.parent / "artifacts" / "zero_kernels"
    if (cand / "manifest.json").is_file():
        return cand
    # 打包布局：与 npux 包同级的 npux/zero_kernels
    return here / "zero_kernels"


def _array_span(a: np.ndarray):
    """返回 ndarray 元素占用的保守字节地址区间 [lo, hi)。"""
    if a.size == 0:
        return None
    base = int(a.ctypes.data)
    if a.flags["C_CONTIGUOUS"]:
        return base, base + int(a.nbytes)
    lo = hi = base
    for dim, stride in zip(a.shape, a.strides):
        if dim <= 1:
            continue
        off = (int(dim) - 1) * int(stride)
        if stride > 0:
            hi += off
        else:
            lo += off
    return lo, hi + int(a.itemsize)


_BF16_VALUE_PRESERVING_OPS = frozenset({
    "Identity", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten",
    "Concat",
})


class _ProtectedVals(dict):
    """Z18：执行期 vals + 活跃数组地址区间表，判断算子输出能否安全原地舍入。

    新产生的独占输出（与所有已存在输入/权重/中间值内存区间不重叠）可直接
    f32→bf16→f32 原地往返，避免插件进程内分配新页 + 首写缺页的热点开销；
    视图/复用输入缓冲仍走拷贝路径，保持原语义。

    Z41-21：按 key 增量维护区间，删除即同步移除；查询时线性扫描活跃区间。
    旧实现每次删除置脏、下一次查询重建整表并排序合并，80 chunk 1080 前向
    累计约 5.7 万次 _protect 调用（约 0.5 s host 开销）；活跃区间数仅约
    百级，线性扫描更省且语义等价（含重叠/相邻判断）。
    """

    __slots__ = ("_spans",)

    def __init__(self):
        super().__init__()
        self._spans: dict[object, tuple] = {}

    @staticmethod
    def _collect_spans(value, out: list) -> None:
        if isinstance(value, np.ndarray):
            span = _array_span(value)
            if span is not None:
                out.append(span)
        elif isinstance(value, (tuple, list)):
            for v in value:
                _ProtectedVals._collect_spans(v, out)

    def __setitem__(self, key, value):
        dict.__setitem__(self, key, value)
        spans = []
        self._collect_spans(value, spans)
        self._spans[key] = tuple(spans)

    def __delitem__(self, key):
        dict.__delitem__(self, key)
        self._spans.pop(key, None)

    def pop(self, key, *default):
        value = dict.pop(self, key, *default)
        self._spans.pop(key, None)
        return value

    def update(self, *args, **kwargs):
        other = dict(*args, **kwargs)
        for k, v in other.items():
            self[k] = v

    def allows_inplace(self, a) -> bool:
        if (not isinstance(a, np.ndarray) or a.dtype != np.float32
                or a.size == 0 or not a.flags["C_CONTIGUOUS"]
                or not a.flags["WRITEABLE"]):
            return False
        span = _array_span(a)
        if span is None:
            return False
        lo, hi = span
        for spans in self._spans.values():
            for s, e in spans:
                if e > lo and s < hi:
                    return False
        return True


class ZeroCompileRuntime:
    """用预编译通用算子内核执行 IR 图；运行期零编译。"""

    def __init__(self, kernel_dir=None, runtime=None, verify_hashes: bool = True):
        self.kernel_dir = Path(kernel_dir) if kernel_dir is not None else default_kernel_dir()
        mpath = self.kernel_dir / "manifest.json"
        if not mpath.is_file():
            raise KernelLibraryError(
                f"找不到零编译内核库 manifest：{mpath}（开发期先运行 "
                f"bench/build_zero_kernels.py 预编译）")
        try:
            self.manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise KernelLibraryError(f"manifest 读取失败：{mpath}: {exc}") from exc
        self.tile = dict(self.manifest.get("tile") or {})
        self.vec = int(self.tile.get("vec", 64))
        self.kt = int(self.tile.get("k", 64))
        self.nt = int(self.tile.get("n", 64))
        self.mt = int(self.tile.get("m", 1024))
        self.elem_vec = int(self.tile.get("elem_vec", self.vec))
        self.elem_wide_vec = int(self.tile.get("elem_wide_vec", 0) or 0)
        self.elem_4m_vec = int(self.tile.get("elem_4m_vec", 0) or 0)
        self.verify_hashes = bool(verify_hashes)
        self._by_kind = {}
        for key, rec in (self.manifest.get("kernels") or {}).items():
            kind = rec.get("kind")
            if kind:
                self._by_kind[kind] = (key, rec)
        # Z32：标量 scale/bias 的 affine+SiLU 内核档位（按单通道空间尺寸选档）。
        # 仅收 ≤2M 宽的档（4M 标量档实测 per-element 反而慢于满宽 broadcast 档）。
        self._scalar_affine_opts = []
        for kind, (_key, rec) in self._by_kind.items():
            if kind != "affine_silu_scalar" and not kind.startswith("affine_silu_scalar_"):
                continue
            xs = (rec.get("inputs") or {}).get("x")
            if not (isinstance(xs, (list, tuple)) and len(xs) == 2):
                continue
            try:
                vec = int(xs[1])
            except Exception:
                continue
            if vec <= 0 or vec > 2097152:
                continue
            self._scalar_affine_opts.append((kind, vec, 0.55 + 1.8 * vec / 1e6))
        self._scalar_affine_opts.sort(key=lambda t: t[1])
        self._runtime = runtime
        self._graphs = {}
        # Z14-1：多 kernel 图槽位与每次 execute 内静态 feed 缓存的会话标记。
        self._loaded_kinds = set()
        self._feed_session = None
        # BF16 语义软件模拟（默认关闭；ZeroSDXLUNet bf16 模式按次传参开启）。
        self.bf16_activation_rounding = False
        # 当前本次 execute 是否开启 BF16 RNE（供 f16 内核输出写回时把
        # f16→f32 与 BF16 舍入合并成单趟转换，见 _emit_f16_to_f32）。
        self._exec_bf16_round = False
        # Z4-34：按估算 I/O 字节数做 LRU 驱逐，防止 768/1024/1080p 大张量常驻
        # 导致 USM 内存耗尽（实测 1024px 解码 4 个大内核图累计 RSS 约 18GB，
        # 后续图加载/执行会 DEVICE_LOST 0x70000001）。默认预算 4GiB，可用
        # NPUX_ZERO_GRAPH_CACHE_MB 覆盖；小图（任意 31x47 等）全部装下不触发。
        try:
            self.graph_cache_bytes = int(float(os.environ.get(
                "NPUX_ZERO_GRAPH_CACHE_MB", "4096")) * 1024 * 1024)
        except ValueError:
            self.graph_cache_bytes = 4096 * 1024 * 1024
        self._graph_bytes_total = 0
        self._graph_bytes = {}
        self._graph_lru = {}
        # Z14-6：多 K tile 图链的外部绑定依赖。槽位 ki>0 的 b 输入直接绑定到
        # ki-1 输出 USM 指针，省掉部分和 host 往返拷贝；被依赖图禁止驱逐。
        self._graph_dep = {}
        self._graph_pinned = {}
        # Z3-3：从 manifest 收集所有多行 linear tile 档位（M/K/N 与单次耗时估计）。
        # 运行期按 ceil(M/mt)*ceil(K/kt)*ceil(N/nt)*cost 选预计总耗时最低的档位。
        self._linear_opts = []
        for kind, (_key, rec) in self._by_kind.items():
            if (not kind.startswith("linear_mtile") or kind.endswith("_relu")
                    or kind.endswith("_f16")):
                continue
            ins = rec.get("inputs") or {}
            xs, ws = ins.get("x"), ins.get("w")
            if not (isinstance(xs, (list, tuple)) and len(xs) == 2
                    and isinstance(ws, (list, tuple)) and len(ws) == 2):
                continue
            km, kk = int(xs[0]), int(xs[1])
            wk, kn = int(ws[0]), int(ws[1])
            if kk != wk or km <= 0 or kk <= 0 or kn <= 0:
                continue
            relu_kind = None
            rk = kind + "_relu"
            rrec = self._by_kind.get(rk)
            if rrec is not None:
                rx = (rrec[1].get("inputs") or {}).get("x")
                if isinstance(rx, (list, tuple)) and len(rx) == 2 and int(rx[0]) == km and int(rx[1]) == kk:
                    relu_kind = rk
            self._linear_opts.append(
                (kind, km, kk, kn, _linear_kernel_cost_ms(km, kk, kn), relu_kind))
        # Z41-5：f16 线性档位（kind 以 _f16 结尾，输入/权重 dtype 由内核决定）。
        self._linear_f16_opts = []
        for kind, (_key, rec) in self._by_kind.items():
            if not kind.startswith("linear_mtile") or not kind.endswith("_f16"):
                continue
            ins = rec.get("inputs") or {}
            xs, ws = ins.get("x"), ins.get("w")
            if not (isinstance(xs, (list, tuple)) and len(xs) == 2
                    and isinstance(ws, (list, tuple)) and len(ws) == 2):
                continue
            km, kk = int(xs[0]), int(xs[1])
            wk, kn = int(ws[0]), int(ws[1])
            if kk != wk or km <= 0 or kk <= 0 or kn <= 0:
                continue
            self._linear_f16_opts.append(
                (kind, km, kk, kn, _linear_kernel_cost_ms(km, kk, kn) / 1.8))
        self._linear_f16_opts.sort(key=lambda t: t[1])
        # Z41-2：收集 LayerNorm 子块超级内核档位（LN+Gemm / LN+QKV / LN+FFN），
        # 缺少任一档位时对应融合计划自动不启用，保持旧算子链与零编译回退。
        _ln_fused_cost = {
            "layernorm_gemm_m1024_k640_n640": 3.8,
            "layernorm_gemm_m512_k1280_n1280": 5.9,
            "layernorm_gemm_m2048_k1280_n1280": 9.33,
            "layernorm_qkv_m1024_k640_n640": 6.4,
            "layernorm_qkv_m512_k1280_n1280": 9.5,
            "layernorm_qkv_m1024_k1280_n1280": 9.3,
            "layernorm_ffn_m1024_c640_h2560": 13.9,
            "layernorm_ffn_m512_c640_h2560": 11.2,
            "layernorm_ffn_m256_c1280_h5120": 22.9,
            "layernorm_ffn2_m512_c640_h2560": 9.5,
            "layernorm_ffn2_m1024_c640_h2560": 14.0,
            "layernorm_ffn2_m2048_c640_h2560": 19.8,
            "layernorm_ffn2_m256_c1280_h5120": 22.5,
            "layernorm_ffn2_m512_c1280_h5120": 27.1,
            "layernorm_ffn2_m1024_c1280_h5120": 41.5,
            "layernorm_ffn2_m2048_c1280_h5120": 69.0,
        }
        self._ln_gemm_opts = []
        self._ln_qkv_opts = []
        self._ln_qkvcat_opts = {}
        self._ln_qkvcat_weight_cache = []
        self._ln_qkvcat_cost = {
            "layernorm_qkvcat_m2048_k1280_n1280_f16": 21.5,
            "layernorm_qkvcat_m1024_k640_n640_f16": 3.57,
        }
        self._ln_ffn_opts = []
        self._ln_ffn2_opts = []
        for kind, (_key, rec) in self._by_kind.items():
            if ((kind.endswith("_f16") or kind.endswith("_f16_res"))
                    and not kind.startswith("layernorm_qkvcat_")):
                continue
            ins = rec.get("inputs") or {}
            if kind.startswith("layernorm_qkvcat_"):
                xs, ws = ins.get("x"), ins.get("w")
                if not (isinstance(xs, (list, tuple)) and len(xs) == 2
                        and isinstance(ws, (list, tuple)) and len(ws) == 2):
                    continue
                mt, kk = int(xs[0]), int(xs[1])
                wk, n3 = int(ws[0]), int(ws[1])
                if (mt > 0 and kk > 0 and wk == kk and n3 > 0
                        and n3 % 3 == 0):
                    n = n3 // 3
                    self._ln_qkvcat_opts.setdefault((kk, n), []).append(
                        (kind, mt, kk, n,
                         float(self._ln_qkvcat_cost.get(kind, 1e9))))
                continue
            if kind.startswith("layernorm_gemm_"):
                xs, ws = ins.get("x"), ins.get("w")
                if not (isinstance(xs, (list, tuple)) and len(xs) == 2
                        and isinstance(ws, (list, tuple)) and len(ws) == 2):
                    continue
                mt, kk = int(xs[0]), int(xs[1])
                wk, n = int(ws[0]), int(ws[1])
                if mt > 0 and kk > 0 and n > 0 and wk == kk:
                    self._ln_gemm_opts.append(
                        (kind, mt, kk, n, _ln_fused_cost.get(kind, 5.0)))
            elif kind.startswith("layernorm_qkv_"):
                xs, ws = ins.get("x"), ins.get("wq")
                if not (isinstance(xs, (list, tuple)) and len(xs) == 2
                        and isinstance(ws, (list, tuple)) and len(ws) == 2):
                    continue
                mt, kk = int(xs[0]), int(xs[1])
                wk, n = int(ws[0]), int(ws[1])
                if mt > 0 and kk > 0 and n > 0 and wk == kk:
                    self._ln_qkv_opts.append(
                        (kind, mt, kk, n, _ln_fused_cost.get(kind, 8.0)))
            elif kind.startswith("layernorm_ffn_"):
                xs = ins.get("x")
                wvs, wds = ins.get("wv"), ins.get("wd")
                if not (isinstance(xs, (list, tuple)) and len(xs) == 2
                        and isinstance(wvs, (list, tuple)) and len(wvs) == 2
                        and isinstance(wds, (list, tuple)) and len(wds) == 2):
                    continue
                mt, cc = int(xs[0]), int(xs[1])
                wvc, hh = int(wvs[0]), int(wvs[1])
                wdh, wdc = int(wds[0]), int(wds[1])
                if (mt > 0 and cc > 0 and hh > 0 and wvc == cc
                        and wdh == hh and wdc == cc):
                    self._ln_ffn_opts.append(
                        (kind, mt, cc, hh, _ln_fused_cost.get(kind, 15.0)))
            elif kind.startswith("layernorm_ffn2_"):
                xs = ins.get("x")
                wps, wds = ins.get("w_p"), ins.get("w_d")
                if not (isinstance(xs, (list, tuple)) and len(xs) == 2
                        and isinstance(wps, (list, tuple)) and len(wps) == 2
                        and isinstance(wds, (list, tuple)) and len(wds) == 2):
                    continue
                mt, cc = int(xs[0]), int(xs[1])
                wpc, hh2 = int(wps[0]), int(wps[1])
                wdh, wdc = int(wds[0]), int(wds[1])
                if (mt > 0 and cc > 0 and hh2 > 0 and hh2 % 2 == 0
                        and wpc == cc and hh2 // 2 == wdh and wdc == cc):
                    self._ln_ffn2_opts.append(
                        (kind, mt, cc, hh2 // 2,
                         _ln_fused_cost.get(kind, 20.0)))
        # Z41-3：收集 Flash-style 融合注意力 tile 档位（(heads, head_dim) -> (kind, mq, nk)）。
        self._flash_attn_opts = {}
        self._flash_sm_opts = {}
        self._flash_sm_l_opts = {}
        self._flash_sm_l16_opts = {}
        # Z41-22：flash 注意力 K/V 转换缓存。query 分块（或同层多 chunk）会在
        # 同一 fgraph 的 k/v USM 端口上重复写入相同的 K/V；以 (源数组弱引用,
        # fgraph 身份, key 长度) 校验命中后跳过重复 f32→f16/布局写入。
        self._flash_kv_cache = {}
        # Z42-G：可选的 iGPU(XPU) 异构卸载缓存。默认关闭；仅当
        # NPUX_ZERO_GPU_OFFLOAD=1 且当前进程 torch.xpu 可用时启用。权重/设备
        # 句柄按 (类别, call_id) 缓存，保留宿主权重引用防止 id 复用误命中。
        self._gpu_offload_state = None
        self._gpu_device = None
        self._gpu_weight_cache = {}
        self._gpu_offload_warned = False
        for kind, (_key, rec) in self._by_kind.items():
            if kind.startswith("flash_attn_sml_"):
                # Z41-18：无 mask Add 变体：Q/K 多 1 维承载补零 key 的 -BIG
                # 掩码（Q 尾维 -BIG，K 真实行尾维 0、补零行尾维 1），V 仍为 d 维。
                ins = rec.get("inputs") or {}
                outs = rec.get("outputs") or {}
                qs, ks, vs = ins.get("q"), ins.get("k"), ins.get("v")
                if (isinstance(qs, (list, tuple)) and len(qs) == 3
                        and isinstance(ks, (list, tuple)) and len(ks) == 4
                        and isinstance(vs, (list, tuple)) and len(vs) == 4
                        and ks[0] == 1 and vs[0] == 1 and outs):
                    hb, mq, dq = (int(v) for v in qs)
                    _, nk, kh, kd = (int(v) for v in ks)
                    _, vn, vh, dv = (int(v) for v in vs)
                    if (hb > 0 and hb == kh == vh and dv > 0
                            and dq == kd == dv + 1 and mq > 0 and nk > 0 and vn == nk):
                        target = (self._flash_sm_l16_opts
                                  if str(rec.get("dtype", "")).startswith("float16")
                                  else self._flash_sm_l_opts)
                        # 同一 (heads, d, nk) 可保留多个 query tile 档位（如
                        # mq1024/mq2048）；匹配时按查询行数与补齐浪费择优。
                        target.setdefault((hb, dv), {}).setdefault(
                            nk, []).append((kind, mq))
                continue
            if kind.startswith("flash_attn_sm_"):
                ins = rec.get("inputs") or {}
                qs, ks, vs = ins.get("q"), ins.get("k"), ins.get("v")
                ms = ins.get("mask")
                if isinstance(qs, (list, tuple)) and len(qs) == 3 and isinstance(ks, (list, tuple)) and len(ks) == 4:
                    # Z41-7：混合布局——Q head-major `(h, mq, d)`，K/V token-major
                    # `(1, nk, h, d)`，内核输出 token-major `(1, mq, h, d)`。
                    if not (ks[0] == 1 and isinstance(vs, (list, tuple))
                            and len(vs) == 4 and vs[0] == 1):
                        continue
                    hb, mq, d = (int(v) for v in qs)
                    _, nk, kh, kd = (int(v) for v in ks)
                    _, vn, vh, vd = (int(v) for v in vs)
                    if (hb > 0 and hb == kh == vh and d > 0 and d == kd == vd
                            and mq > 0 and nk > 0 and vn == nk
                            and isinstance(ms, (list, tuple)) and len(ms) == 4):
                        self._flash_sm_opts.setdefault((hb, d), {})[nk] = (kind, mq)
                    continue
                kts = ins.get("kt")
                if not (isinstance(qs, (list, tuple)) and len(qs) == 3
                        and isinstance(kts, (list, tuple)) and len(kts) == 3
                        and isinstance(vs, (list, tuple)) and len(vs) == 3):
                    continue
                hb, mq, d = (int(v) for v in qs)
                kh, kd, nk = (int(v) for v in kts)
                vh, vn, vd = (int(v) for v in vs)
                if (hb > 0 and hb == kh == vh and d > 0 and d == kd == vd
                        and mq > 0 and nk > 0 and vn == nk):
                    self._flash_sm_opts.setdefault((hb, d), {})[nk] = (kind, mq)
            if not kind.startswith("flash_attn_"):
                continue
            if kind.startswith("flash_attn_sm_"):
                continue
            ins = rec.get("inputs") or {}
            qs, kts, vs = ins.get("q"), ins.get("kt"), ins.get("v")
            if not (isinstance(qs, (list, tuple)) and len(qs) == 3
                    and isinstance(kts, (list, tuple)) and len(kts) == 3
                    and isinstance(vs, (list, tuple)) and len(vs) == 3):
                continue
            hb, mq, d = (int(v) for v in qs)
            kh, kd, nk = (int(v) for v in kts)
            vh, vn, vd = (int(v) for v in vs)
            if (hb > 0 and hb == kh == vh and d > 0 and d == kd == vd
                    and mq > 0 and nk > 0 and vn == nk):
                self._flash_attn_opts[(hb, d)] = (kind, mq, nk)
        # Z4-3：收集 batched MatMul 档位（固定 batch/m/k/n tile，运行期端口无权重）。
        self._bmm_opts = []
        for kind, (_key, rec) in self._by_kind.items():
            if not kind.startswith("bmm_"):
                continue
            ins = rec.get("inputs") or {}
            xs, ws = ins.get("x"), ins.get("w")
            if not (isinstance(xs, (list, tuple)) and len(xs) == 3
                    and isinstance(ws, (list, tuple)) and len(ws) == 3):
                continue
            b0, m0, k0 = (int(v) for v in xs)
            b1, k1, n0 = (int(v) for v in ws)
            if b0 > 0 and b0 == b1 and k0 == k1 and m0 > 0 and k0 > 0 and n0 > 0:
                self._bmm_opts.append((kind, b0, m0, k0, n0))
        self._bmm_opts.sort(key=lambda t: (t[1], t[2], t[3], t[4]))
        # Z4-26：原生 Conv2D 桶（固定 x/w/b[/r] 运行期端口）；未命中的任意卷积形状
        # 继续走下面的 im2col + linear 组合，因此任意架构仍保持零编译。
        self._conv_native = {}
        self._conv_native16 = {}
        for kind, (_key, rec) in self._by_kind.items():
            cm = rec.get("conv")
            if not isinstance(cm, dict):
                continue
            try:
                nx = tuple(int(v) for v in cm["x"])
                nw = tuple(int(v) for v in cm["w"])
                ny = tuple(int(v) for v in cm["y"])
                st = tuple(int(v) for v in cm["strides"])
                pd = tuple(int(v) for v in cm["pads"])
                nres = bool(cm.get("residual", False))
            except Exception:
                continue
            _dst = (self._conv_native16
                    if str(rec.get("dtype", "")).lower() in ("float16", "f16")
                    else self._conv_native)
            _dst[(nx, nw, st, pd, nres, ny)] = kind
        # Z4-34：把原生 Conv2D 桶按 (C,O,kH,kW,pad,residual) 建空间 tile 索引。
        # 任意 H/W（不要求等于桶的 S×S）时用带 halo 的固定 S×S 图分块跑，
        # 只取内部 S-2p 的精确有效区，边界用零画布补齐；从而任意分辨率都
        # 复用已有原生卷积内核、零编译且与整图卷积数学等价。
        self._conv_tile_opts = {}
        self._conv_tile_opts16 = {}
        for _src_native, _dst_opts in (
                (self._conv_native, self._conv_tile_opts),
                (self._conv_native16, self._conv_tile_opts16)):
            for (nx, nw, st, pd, nres, ny), kind in _src_native.items():
                try:
                    if (nx[0] != 1 or nx[2] != nx[3] or ny[2] != ny[3]
                            or ny[2] != nx[2] or ny[3] != nx[3]):
                        continue
                    if st != (1, 1) or len(pd) != 4 or len(set(pd)) != 1:
                        continue
                    S = int(nx[2])
                    if S <= 0:
                        continue
                    key = (int(nx[1]), int(nw[0]), int(nw[2]), int(nw[3]),
                           int(pd[0]), bool(nres))
                    # Z32：manifest 带 conv_ms（由 bench/calibrate_conv_costs.py 标定）时
                    # 优先按实测单次耗时选桶；缺失时 None，运行时用字节量感知代价模型。
                    rec = self._by_kind.get(kind, (None, {}))[1]
                    cms = rec.get("conv_ms")
                    cms = float(cms) if isinstance(cms, (int, float)) and cms > 0 else None
                    _dst_opts.setdefault(key, []).append((S, kind, cms))
                except Exception:
                    continue
            for _k, _v in _dst_opts.items():
                _v.sort(key=lambda t: t[0])
        # Z38：affine+SiLU 融合进 tiled Conv 的内核索引，同 (C,O,kH,kW,pad,res)
        # 键；仅覆盖 manifest 已预编译的热 tile 形状，未命中自动走旧三算子链。
        # Z41-14：f16 权重融合档按 dtype 分表，避免 f32 路径误选 f16 内核。
        self._affine_conv_tile_opts = {}
        self._affine_conv_tile_opts16 = {}
        for kind, (_key, rec) in self._by_kind.items():
            cm = rec.get("affine_conv")
            if not isinstance(cm, dict):
                continue
            try:
                nx = tuple(int(v) for v in cm["x"])
                nw = tuple(int(v) for v in cm["w"])
                ny = tuple(int(v) for v in cm["y"])
                st = tuple(int(v) for v in cm["strides"])
                pd = tuple(int(v) for v in cm["pads"])
                nres = bool(cm.get("residual", False))
                if (nx[0] != 1 or nx[2] != nx[3] or ny[2] != ny[3]
                        or ny[2] != nx[2] or ny[3] != nx[3]
                        or st != (1, 1) or len(pd) != 4
                        or len(set(pd)) != 1 or nx[2] <= 0):
                    continue
                S = int(nx[2])
                key = (int(nx[1]), int(nw[0]), int(nw[2]), int(nw[3]),
                       int(pd[0]), bool(nres))
                cms = rec.get("conv_ms")
                cms = float(cms) if isinstance(cms, (int, float)) and cms > 0 else None
                dst = (self._affine_conv_tile_opts16
                       if str(rec.get("dtype", "")).lower() in ("float16", "f16")
                       else self._affine_conv_tile_opts)
                dst.setdefault(key, []).append((S, kind, cms))
            except Exception:
                continue
        for _k, _v in self._affine_conv_tile_opts.items():
            _v.sort(key=lambda t: t[0])
        for _k, _v in self._affine_conv_tile_opts16.items():
            _v.sort(key=lambda t: t[0])
        # Z4-28：GN+SiLU+Conv2D[+residual] 融合桶（x/scale/bias/w/cb[/r] 运行期端口）
        self._gn_silu_conv_native = {}
        for kind, (_key, rec) in self._by_kind.items():
            gm = rec.get("gn_conv")
            if not isinstance(gm, dict):
                continue
            try:
                nx = tuple(int(v) for v in gm["x"])
                nw = tuple(int(v) for v in gm["w"])
                ny = tuple(int(v) for v in gm["y"])
                st = tuple(int(v) for v in gm["strides"])
                pd = tuple(int(v) for v in gm["pads"])
                nres = bool(gm.get("residual", False))
                groups = int(gm.get("groups", 32))
                eps = float(gm.get("eps", 1e-5))
                eps_tag = format(eps, ".0e").replace("-", "m")
            except Exception:
                continue
            self._gn_silu_conv_native[
                (nx, nw, st, pd, nres, groups, eps_tag, ny)] = kind
        # Z3-3：收集多行归约档位（reduce_{sum,max,min,prod}_mrow[_mM]），按行数选最省档位。
        self._mrow_opts = {}
        for kind, (_key, rec) in self._by_kind.items():
            parts = kind.split("_")
            if len(parts) < 3 or parts[0] != "reduce" or not kind.startswith("reduce_"):
                continue
            if "mrow" not in parts:
                continue
            mode = parts[1]
            if mode not in ("sum", "max", "min", "prod"):
                continue
            xs = (rec.get("inputs") or {}).get("x")
            if not (isinstance(xs, (list, tuple)) and len(xs) == 2 and int(xs[1]) == self.vec):
                continue
            km = int(xs[0])
            self._mrow_opts.setdefault(mode, []).append(
                (km, kind, _mrow_kernel_cost_ms(km)))
        # Z4-36：融合 GroupNorm 统计内核档位（gn_sum/gn_stats mrow），按
        # ceil(rows/M) × 实测双内核耗时选最省档位。
        self._gn_stat_opts = []
        _gn_stat_cost = {16384: (1.46, 2.62), 65536: (4.79, 8.56)}
        for _k, (_key, _rec) in self._by_kind.items():
            if not _k.startswith("gn_sum_mrow_m"):
                continue
            try:
                _m = int(_k.rsplit("_m", 1)[1])
            except (ValueError, IndexError):
                continue
            _tk = f"gn_stats_mrow_m{_m}"
            if _tk not in self._by_kind:
                continue
            _sc, _tc = _gn_stat_cost.get(_m, (2.0 * _m / 16384.0,
                                              3.5 * _m / 16384.0))
            self._gn_stat_opts.append((_m, _k, _tk, _sc + _tc))
        self._stats = {
            "compile_calls": 0,
            "graphs_loaded": 0,
            "kernel_calls": 0,
            "per_kind": {},
            "load_seconds": 0.0,
        }

    # ------------------------------------------------------------ 内核加载
    def _ensure_runtime(self):
        if self._runtime is None:
            # 只加载 Level Zero 执行器；不触碰 VCL。
            from .zero import Runtime as _ZeroRuntime
            t0 = time.perf_counter()
            self._runtime = _ZeroRuntime()
            self._stats["load_seconds"] += time.perf_counter() - t0
        return self._runtime

    @staticmethod
    def _rec_io_bytes(rec: dict) -> int:
        total = 0
        for group in ("inputs", "outputs"):
            shapes = rec.get(group) or {}
            for sh in shapes.values():
                try:
                    n = 1
                    for d in sh:
                        n *= int(d)
                    total += max(0, n) * 4  # 零编译内核库均为 f32 I/O 槽位
                except Exception:
                    pass
        return int(total)

    def _evict_graph(self, kind: str):
        if kind in self._graph_pinned:
            return
        hit = self._graphs.pop(kind, None)
        self._graph_lru.pop(kind, None)
        dep = self._graph_dep.pop(kind, None)
        if dep is not None:
            cnt = self._graph_pinned.get(dep, 0)
            if cnt <= 1:
                self._graph_pinned.pop(dep, None)
            else:
                self._graph_pinned[dep] = cnt - 1
        self._graph_bytes_total -= self._graph_bytes.pop(kind, 0)
        if hit is not None:
            try:
                hit[0].close()
            except Exception:
                pass
            self._stats["graphs_evicted"] = self._stats.get("graphs_evicted", 0) + 1

    def _kernel_graph(self, kind: str, slot: int = 0, bind_prev=None):
        # Z14-2：同一内核可开多个图槽位（各自独立 USM 输入/输出端口），
        # 用于线性层固定 (n_tile, k_tile) 跨 M 行块复用权重端口，跳过重复 feed。
        # Z14-6：bind_prev 指定依赖图 key，将本图 b 输入绑定到其输出 USM 指针，
        # 多 K tile 部分和直接片上接力，省掉 host→USM 往返。
        gkey = kind if not slot else (kind, int(slot))
        hit = self._graphs.get(gkey)
        if hit is not None:
            self._graph_lru[gkey] = self._graph_lru.get(gkey, 0.0) + 1.0
            return hit
        rec_pair = self._by_kind.get(kind)
        if rec_pair is None:
            raise UnsupportedOpError(f"内核库没有 kind={kind!r} 的预编译内核")
        key, rec = rec_pair
        need = self._rec_io_bytes(rec)
        bindings = None
        if bind_prev is not None:
            prev = self._graphs.get(bind_prev)
            if prev is None:
                raise UnsupportedOpError(f"多 K 图链缺少前驱图 {bind_prev!r}")
            ptr = prev[0].output_pointer()
            if not ptr:
                raise UnsupportedOpError("多 K 图链前驱图没有输出 USM 指针")
            bindings = {"b": ptr}
        # 加载前先腾出预算，避免大内核图堆积撑爆 USM；被链式绑定的图不可驱逐。
        while (self._graph_lru and self._graph_bytes_total + need > self.graph_cache_bytes):
            cand = [k for k in self._graph_lru if k not in self._graph_pinned]
            if not cand:
                break
            oldest = min(cand, key=lambda k: self._graph_lru[k])
            self._evict_graph(oldest)
        path = self.kernel_dir / rec["file"]
        if not path.is_file():
            raise KernelLibraryError(f"内核 blob 缺失：{path}")
        blob = path.read_bytes()
        if self.verify_hashes:
            want = rec.get("sha256")
            got = hashlib.sha256(blob).hexdigest()
            if want and got != want:
                raise KernelLibraryError(
                    f"内核 {key} 校验失败：manifest {want[:12]} != 实际 {got[:12]}")
        t0 = time.perf_counter()
        graph = self._ensure_runtime().load(blob, bindings=bindings)
        self._stats["load_seconds"] += time.perf_counter() - t0
        if kind not in self._loaded_kinds:
            self._loaded_kinds.add(kind)
            self._stats["graphs_loaded"] += 1
        self._graphs[gkey] = (graph, rec)
        self._graph_bytes[gkey] = need
        self._graph_bytes_total += need
        self._graph_lru[gkey] = self._graph_lru.get(gkey, 0.0) + 1.0
        if bind_prev is not None:
            self._graph_dep[gkey] = bind_prev
            self._graph_pinned[bind_prev] = self._graph_pinned.get(bind_prev, 0) + 1
        return graph, rec

    def _call(self, kind: str, *, _static=None, _slot: int = 0,
              _no_b: bool = False, _b_prev=None, _graph=None,
              _prefilled=None, _stable: bool = False, **feeds) -> np.ndarray:
        if _graph is None:
            graph, rec = self._kernel_graph(kind, _slot, bind_prev=_b_prev)
        else:
            graph, rec = _graph
        gkey = kind if not _slot else (kind, int(_slot))
        self._graph_lru[gkey] = self._graph_lru.get(gkey, 0.0) + 1.0
        # Z4-17：直接返回映射输出视图（copy=False），由各调用点把结果写入自己的
        # 输出缓冲后再复用该内核；省掉每次内核调用后整块输出拷贝（attn stage 约 16ms/run）。
        # 仅把结果原样长期保留的少数路径（softmax/layernorm/groupnorm 直返）显式复制。
        # Z14-1：_static 声明本次输入端口中语义不可变的源名（权重/偏置/零缓冲），
        # execute 会话内同源指针/shape/strides 重复 feed 跳过 host→USM 拷贝。
        if _no_b:
            feeds.pop("b", None)
        session = self.__dict__.get(
            "_stable_feed_session" if _stable else "_feed_session")
        if _stable and session is None:
            self._stable_feed_session = session = object()
        if _static is not None and session is not None:
            out = graph.run(feeds, copy=False, static_feeds=_static,
                            feed_session=session, prefilled=_prefilled)
        else:
            out = graph.run(feeds, copy=False, prefilled=_prefilled)
        out_port = (rec.get("port_out") or ["y"])[0]
        if out_port not in out:
            out_port = next(iter(out))
        arr = np.asarray(out[out_port])
        self._remember_usm_span(arr)
        self._stats["kernel_calls"] += 1
        self._stats["per_kind"][kind] = self._stats["per_kind"].get(kind, 0) + 1
        return arr

    def _remember_usm_span(self, arr) -> None:
        """记录内核输出 USM 视图地址区间，BF16 原地舍入时禁止写这些共享缓冲。"""
        span = _array_span(arr)
        if span is None:
            return
        spans = self.__dict__.get("_usm_spans")
        if spans is None:
            self._usm_spans = spans = {}
        spans.setdefault(span[0], span[1])

    def _is_usm_span(self, arr) -> bool:
        spans = self.__dict__.get("_usm_spans")
        if not spans:
            return False
        span = _array_span(arr)
        if span is None:
            return False
        lo, hi = span
        for s0, s1 in spans.items():
            if s0 < hi and lo < s1:
                return True
        return False

    def _call_multi(self, kind: str, *, _static=None, _prefilled=None,
                    _stable: bool = False, **feeds) -> list:
        """调用多输出超级内核，按 manifest 的 port_out 顺序返回输出数组列表。"""
        graph, rec = self._kernel_graph(kind, 0)
        self._graph_lru[kind] = self._graph_lru.get(kind, 0.0) + 1.0
        session = self.__dict__.get(
            "_stable_feed_session" if _stable else "_feed_session")
        if _stable and session is None:
            self._stable_feed_session = session = object()
        if _static is not None and session is not None:
            out = graph.run(feeds, copy=False, static_feeds=_static,
                            feed_session=session, prefilled=_prefilled)
        else:
            out = graph.run(feeds, copy=False, prefilled=_prefilled)
        names = rec.get("port_out") or list(out.keys())
        res = [np.asarray(out[nm]) for nm in names if nm in out]
        if not res:
            res = [np.asarray(v) for v in out.values()]
        for r0 in res:
            self._remember_usm_span(r0)
        self._stats["kernel_calls"] += 1
        self._stats["per_kind"][kind] = self._stats["per_kind"].get(kind, 0) + 1
        return res

    def _fused_bias_buf(self, key, bias, mt: int, n: int) -> np.ndarray:
        buf = self._scratch_buf(key, (mt, n))
        if bias is None:
            buf.fill(0.0)
            return buf
        b = _f32(bias).reshape(-1)
        if b.size == 1:
            buf.fill(float(b[0]))
        elif b.size == n:
            buf[:] = b[None, :]
        else:
            raise UnsupportedOpError(
                f"融合内核 bias 形状不支持：{b.shape} vs n={n}")
        return buf

    def _fused_bias_buf16(self, key, bias, mt: int, n: int) -> np.ndarray:
        """Z41-5：f16 超级内核的 bias 广播缓冲（直接 f32→f16 写入）。"""
        buf = self._scratch_buf16(key, (mt, n))
        if bias is None:
            buf.fill(0.0)
            return buf
        b = _f32(bias).reshape(-1)
        if b.size == 1:
            buf.fill(float(b[0]))
        elif b.size == n:
            try:
                t = _torch_mod()
                t.from_numpy(buf).copy_(t.from_numpy(b).reshape(1, n))
            except Exception:  # noqa: BLE001
                buf[:] = b
        else:
            raise UnsupportedOpError(
                f"融合内核 bias 形状不支持：{b.shape} vs n={n}")
        return buf

    def _bias_vec16(self, key, bias, nt: int, nw=None) -> np.ndarray:
        """Z41-15：f16 融合内核的 (1, nt) 向量偏置端口，内核内广播 Add。

        只填一行 f16（约 1–20 KB），替代原先每次调用铺开并馈送 mt×nt 整块
        偏置矩阵；nw < nt 时把尾部补零以保持内核固定端口形状。
        """
        nw = nt if nw is None else int(nw)
        buf = self._scratch_buf16(key, (1, nt))
        if bias is None:
            buf.fill(0.0)
            return buf
        b = _f32(bias).reshape(-1)
        slot = buf[:, :nw]
        if b.size == 1:
            slot.fill(float(b[0]))
        elif b.size == nw:
            try:
                t = _torch_mod()
                srcb = b if b.flags.writeable else b.copy()
                t.from_numpy(slot).copy_(t.from_numpy(srcb).reshape(1, nw))
            except Exception:  # noqa: BLE001
                slot[:] = b
        else:
            raise UnsupportedOpError(
                f"融合内核 bias 形状不支持：{b.shape} vs nw={nw}")
        if nw < nt:
            buf[:, nw:].fill(0.0)
        return buf

    @staticmethod
    def _write_f16_to_f32(dst: np.ndarray, src: np.ndarray) -> None:
        """f16 源写入 f32 目标切片（大块走 torch cast copy）。"""
        if dst.size >= 65536:
            lib = _get_fastcast()
            if (lib is not None and dst.dtype == np.float32
                    and src.dtype == np.float16 and dst.size == src.size
                    and dst.flags["C_CONTIGUOUS"]
                    and src.flags["C_CONTIGUOUS"]):
                try:
                    lib.fast_f16_to_f32(dst.ctypes.data, src.ctypes.data,
                                        int(dst.size))
                    return
                except Exception:  # noqa: BLE001
                    pass
            if (lib is not None and dst.dtype == np.float32
                    and src.dtype == np.float16 and dst.size == src.size
                    and hasattr(lib, "fast_f16_to_f32_3d")):
                try:
                    d3 = _strided3d(dst)
                    s3 = _strided3d(src)
                    if d3 is not None and s3 is not None and d3[:3] == s3[:3]:
                        lib.fast_f16_to_f32_3d(
                            dst.ctypes.data, src.ctypes.data,
                            d3[0], d3[1], d3[2], d3[3], d3[4], s3[3], s3[4])
                        return
                except Exception:  # noqa: BLE001
                    pass
            try:
                t = _torch_mod()
                t.from_numpy(dst).copy_(t.from_numpy(src))
                return
            except Exception:  # noqa: BLE001
                pass
        dst[...] = src

    @staticmethod
    def _write_f16_to_f32_bf16(dst: np.ndarray, src: np.ndarray) -> None:
        """f16 源一步写入 f32 目标并完成 BF16 RNE 舍入。

        原路径是 f16→f32 一次 copy，随后 execute 再 f32→bf16→f32 两次
        copy；f16 值在 f32 中精确可表示，直接 f16→bf16→f32 与两段舍入
        逐位一致（有限值），少一次整块读写。
        """
        lib = _get_fastcast()
        if (lib is not None and dst.dtype == np.float32
                and src.dtype == np.float16 and dst.size == src.size):
            try:
                if dst.flags["C_CONTIGUOUS"] and src.flags["C_CONTIGUOUS"]:
                    lib.fast_f16_to_f32_bf16(dst.ctypes.data, src.ctypes.data,
                                             int(dst.size))
                    return
                if (dst.ndim == 2 and src.ndim == 2 and dst.shape == src.shape
                        and dst.strides[1] == 4 and src.strides[1] == 2
                        and dst.strides[0] >= 0 and src.strides[0] >= 0):
                    rows, cols = dst.shape
                    if rows > 0 and cols > 0:
                        lib.fast_f16_to_f32_bf16_2d(
                            dst.ctypes.data, src.ctypes.data, rows, cols,
                            dst.strides[0] // 4, src.strides[0] // 2)
                        return
                if hasattr(lib, "fast_f16_to_f32_bf16_3d"):
                    d3 = _strided3d(dst)
                    s3 = _strided3d(src)
                    if d3 is not None and s3 is not None and d3[:3] == s3[:3]:
                        lib.fast_f16_to_f32_bf16_3d(
                            dst.ctypes.data, src.ctypes.data,
                            d3[0], d3[1], d3[2], d3[3], d3[4], s3[3], s3[4])
                        return
            except Exception:  # noqa: BLE001
                pass
        try:
            t = _torch_mod()
            dst_t = t.from_numpy(dst)
            # Z41-19：torch 的 f16→bf16 直接转换走慢路径（实测约 0.9 ms
            # /2.6M 元素，比 f32→bf16 慢 6 倍）。先做硬件友好的
            # f16→f32，再 f32→bf16→f32：对全 65536 个 f16 位型验证与
            # 直接 f16→bf16→f32 的有限值/Inf 逐位一致、NaN 仍为 NaN，
            # 整体约快 1.9×。
            dst_t.copy_(t.from_numpy(src))
            bf = _bf16_cast_scratch(t, int(dst.size)).view(dst.shape)
            bf.copy_(dst_t)
            dst_t.copy_(bf)
            return
        except Exception:  # noqa: BLE001
            pass
        tmp = np.asarray(src).astype(np.float32)
        dst[...] = _bf16_round_f32(tmp, inplace=False)

    def _emit_f16_to_f32(self, dst: np.ndarray, src: np.ndarray) -> None:
        """f16 内核输出写回 f32：BF16 模拟开启时合并舍入并标记已完成。"""
        if self._exec_bf16_round:
            self._write_f16_to_f32_bf16(dst, src)
        else:
            self._write_f16_to_f32(dst, src)

    @staticmethod
    def _write_f32_to_f32_bf16(dst: np.ndarray, src: np.ndarray) -> None:
        """f32 源写入 f32 目标并合并 BF16 RNE 舍入（少一趟目标回读）。"""
        lib = _get_fastcast()
        if (lib is not None and dst.dtype == np.float32
                and src.dtype == np.float32 and dst.size == src.size
                and dst.flags["C_CONTIGUOUS"] and src.flags["C_CONTIGUOUS"]):
            try:
                lib.fast_f32_bf16(dst.ctypes.data, src.ctypes.data,
                                  int(dst.size))
                return
            except Exception:  # noqa: BLE001
                pass
        try:
            t = _torch_mod()
            bf = _bf16_cast_scratch(t, int(dst.size)).view(dst.shape)
            bf.copy_(t.from_numpy(src))
            t.from_numpy(dst).copy_(bf)
            return
        except Exception:  # noqa: BLE001
            pass
        dst[...] = _bf16_round_f32(np.asarray(src), inplace=False)

    def _emit_f32_to_f32(self, dst: np.ndarray, src: np.ndarray) -> None:
        """f32 内核输出写回：BF16 模拟开启时合并舍入并标记旧值已失效。"""
        if self._exec_bf16_round:
            self._write_f32_to_f32_bf16(dst, src)
        else:
            _fast_copy(dst, src)

    @staticmethod
    def _write_f32_to_f16(dst: np.ndarray, src: np.ndarray) -> None:
        """f32 源写入 f16 目标切片（大块走 torch cast copy）。"""
        if dst.size >= 65536:
            lib = _get_fastcast()
            if (lib is not None and dst.dtype == np.float16
                    and src.dtype == np.float32 and dst.size == src.size):
                try:
                    if (dst.flags["C_CONTIGUOUS"]
                            and src.flags["C_CONTIGUOUS"]):
                        lib.fast_f32_to_f16(dst.ctypes.data, src.ctypes.data,
                                            int(dst.size))
                        return
                    if (dst.ndim == 2 and src.ndim == 2
                            and dst.shape == src.shape
                            and dst.strides[1] == 2 and src.strides[1] == 4
                            and dst.strides[0] >= 0 and src.strides[0] >= 0):
                        rows, cols = dst.shape
                        if rows > 0 and cols > 0:
                            lib.fast_f32_to_f16_2d(
                                dst.ctypes.data, src.ctypes.data, rows, cols,
                                dst.strides[0] // 2, src.strides[0] // 4)
                            return
                    if (hasattr(lib, "fast_f32_to_f16_3d")
                            and dst.ndim in (3, 4) and src.ndim in (3, 4)):
                        d3 = _strided3d(dst)
                        s3 = _strided3d(src)
                        if (d3 is not None and s3 is not None
                                and d3[:3] == s3[:3]):
                            lib.fast_f32_to_f16_3d(
                                dst.ctypes.data, src.ctypes.data,
                                d3[0], d3[1], d3[2],
                                d3[3], d3[4], s3[3], s3[4])
                            return
                except Exception:  # noqa: BLE001
                    pass
            try:
                t = _torch_mod()
                t.from_numpy(dst).copy_(t.from_numpy(src))
                return
            except Exception:  # noqa: BLE001
                pass
        dst[...] = src

    @staticmethod
    def _transpose_contig(a):
        """2D f32 转置并保证 C 连续：torch 分块转置比 numpy 快约 3–4×。"""
        a = np.asarray(a, dtype=np.float32)
        if a.size == 0:
            return a
        try:
            import torch
            return torch.from_numpy(a).transpose(-2, -1).contiguous().numpy()
        except Exception:  # noqa: BLE001
            return np.ascontiguousarray(np.swapaxes(a, -2, -1), dtype=np.float32)

    def _ln_ffn_weights(self, wp, wd, c: int, h: int):
        """FFN 超级内核权重准备：原 proj 权重 [2h,c] 拆成 val/gate 两个 [c,h]，
        down 权重 [c,h] 转 [h,c]；按底层数组身份缓存，换权重自动重建（零编译）。"""
        cache = getattr(self, "_ln_ffn_weight_cache", None)
        if cache is None:
            self._ln_ffn_weight_cache = cache = {}
        wp_a = np.asarray(wp)
        wd_a = np.asarray(wd)
        wp_ptr = int(wp_a.__array_interface__["data"][0])
        wd_ptr = int(wd_a.__array_interface__["data"][0])
        # 流式 f16→f32 时权重是复用 arena 上的临时视图（地址在各块间相同），
        # 不能只按裸地址缓存，否则会把上一块的排版权重误用到当前块；按视图
        # 对象身份 + 弱引用校验，单次 execute 内多 tile 复用仍命中。
        key = (id(wp_a), wp_ptr, tuple(wp_a.shape), tuple(wp_a.strides),
               id(wd_a), wd_ptr, tuple(wd_a.shape), tuple(wd_a.strides), c, h)
        ent = cache.get(key)
        if ent is not None and ent[0]() is wp_a and ent[1]() is wd_a:
            return ent[2]
        wp_f = _f32(wp_a)
        wd_f = _f32(wd_a)
        wv = self._transpose_contig(wp_f[:h])
        wg = self._transpose_contig(wp_f[h:2 * h])
        wdc = self._transpose_contig(wd_f)
        # 保证连续布局供 Graph.run 静态 feed 快路径使用。
        wv = np.ascontiguousarray(wv, dtype=np.float32)
        wg = np.ascontiguousarray(wg, dtype=np.float32)
        wdc = np.ascontiguousarray(wdc, dtype=np.float32)
        holder = [None]
        def _evict(_ref, _key=key, _cache=cache, _holder=holder):
            if _cache.get(_key) is _holder[0]:
                _cache.pop(_key, None)
        try:
            r_wp = weakref.ref(wp_a, _evict)
            r_wd = weakref.ref(wd_a, _evict)
        except TypeError:
            return wv, wg, wdc
        entry = (r_wp, r_wd, (wv, wg, wdc))
        holder[0] = entry
        cache[key] = entry
        return wv, wg, wdc

    def _exec_ln_gemm_fused(self, plan: dict, vals: dict) -> np.ndarray:
        kind = plan["kind"]; mt = int(plan["mt"])
        _wraw = vals[plan["w"]]
        if (isinstance(_wraw, np.ndarray) and _wraw.dtype == np.float16
                and (kind + "_f16") in self._by_kind):
            return self._exec_ln_gemm_fused_f16(plan, vals, kind + "_f16")
        x = _f32(vals[plan["x"]])
        c = int(plan["c"]); n = int(plan["n"])
        rows = int(np.prod(plan["in_shape"][:-1]))
        if not x.flags["C_CONTIGUOUS"]:
            x = np.ascontiguousarray(x, dtype=np.float32)
        x2 = x.reshape(rows, c)
        ln_s = np.ascontiguousarray(_f32(vals[plan["ln_s"]]).reshape(c))
        ln_b = np.ascontiguousarray(_f32(vals[plan["ln_b"]]).reshape(c))
        w = _f32(vals[plan["w"]])
        w_c = self._linear_weight_c(np.swapaxes(w, -2, -1))
        call_id = plan["call_id"]
        bias = None if plan["b"] is None else vals[plan["b"]]
        b_buf = self._fused_bias_buf(("ln_gemm_b", call_id, kind), bias, mt, n)
        out = _alloc_f32((rows, n))
        xt = self._scratch_buf(("ln_fused_xt", call_id, kind), (mt, c))
        for r0 in range(0, rows, mt):
            rr = min(mt, rows - r0)
            if rr == mt:
                xv = x2[r0:r0 + mt]
            else:
                _fast_copy(xt[:rr], x2[r0:r0 + rr])
                xt[rr:] = 0.0
                xv = xt
            y = self._call(kind, _static=("ln_s", "ln_b", "w", "b"),
                           x=xv, ln_s=ln_s, ln_b=ln_b, w=w_c, b=b_buf)
            if rr * n >= 65536:
                _fast_copy(out[r0:r0 + rr], y[:rr])
            else:
                out[r0:r0 + rr] = y[:rr]
        return out.reshape(tuple(plan["out_shape"]))

    def _exec_ln_gemm_fused_f16(self, plan: dict, vals: dict, kind16: str,
                                _split_guard: bool = False) -> np.ndarray:
        if not _split_guard and self._gpu_part_enabled("spgemm"):
            res_split = self._exec_ln_gemm_split_f16(plan, vals, kind16)
            if res_split is not None:
                return res_split
        mt = int(plan["mt"])
        xr = vals[plan["x"]]
        x_is_f16 = isinstance(xr, np.ndarray) and xr.dtype == np.float16
        x = xr if x_is_f16 else _f32(xr)
        c = int(plan["c"]); n = int(plan["n"])
        rows = int(np.prod(plan["in_shape"][:-1]))
        if self._gpu_part_enabled("gemm"):
            try:
                res_gpu = self._gpu_ln_gemm_f16(plan, vals)
                if res_gpu is not None:
                    return res_gpu
            except Exception as exc:  # noqa: BLE001
                self._gpu_offload_fail(exc)
        if not x.flags["C_CONTIGUOUS"]:
            x = np.ascontiguousarray(
                x, dtype=np.float16 if x_is_f16 else np.float32)
        x2 = x.reshape(rows, c)
        ln_s = _f32(vals[plan["ln_s"]]).reshape(c).astype(np.float16)
        ln_b = _f32(vals[plan["ln_b"]]).reshape(c).astype(np.float16)
        ln_s = np.ascontiguousarray(ln_s); ln_b = np.ascontiguousarray(ln_b)
        w_c = np.swapaxes(vals[plan["w"]], -2, -1)
        if tuple(w_c.shape) != (c, n):
            raise UnsupportedOpError(
                f"LN+GEMM f16 权重形状不支持：{w_c.shape} vs {(c, n)}")
        if not w_c.flags["C_CONTIGUOUS"]:
            w_c = np.ascontiguousarray(w_c)
        call_id = plan["call_id"]
        bias = None if plan["b"] is None else vals[plan["b"]]
        b_buf = self._bias_vec16(("ln_gemm_b16", call_id, kind16), bias, n)
        f16_lib = _get_fastcast()
        f16_out = bool(self._exec_bf16_round and f16_lib is not None
                       and not os.environ.get("NPUX_NO_F16_CHAIN"))
        out = (_alloc_f16((rows, n)) if f16_out
               else _alloc_f32((rows, n)))
        f16_all = True
        fgraph, frec = self._kernel_graph(kind16, 0)
        xbuf = fgraph.input_array("x")
        if tuple(xbuf.shape) == (mt, c):
            xt = None
        else:
            xbuf = None
            xt = self._scratch_buf16(("ln_fused_xt16", call_id, kind16),
                                     (mt, c))
        for r0 in range(0, rows, mt):
            rr = min(mt, rows - r0)
            if xbuf is not None:
                if x_is_f16:
                    if rr == mt:
                        _fast_copy(xbuf, x2[r0:r0 + mt])
                    else:
                        xbuf[rr:].fill(0.0)
                        _fast_copy(xbuf[:rr], x2[r0:r0 + rr])
                elif rr == mt:
                    self._write_f32_to_f16(xbuf, x2[r0:r0 + mt])
                else:
                    xbuf[rr:].fill(0.0)
                    self._write_f32_to_f16(xbuf[:rr], x2[r0:r0 + rr])
                y = self._call(kind16, _graph=(fgraph, frec),
                               _prefilled=("x",), _static=("w",), _stable=True,
                               ln_s=ln_s, ln_b=ln_b, w=w_c, b=b_buf)
            else:
                if x_is_f16:
                    if rr == mt:
                        _fast_copy(xt, x2[r0:r0 + mt])
                    else:
                        xt[:rr].fill(0.0); xt[rr:].fill(0.0)
                        _fast_copy(xt[:rr], x2[r0:r0 + rr])
                elif rr == mt:
                    self._write_f32_to_f16(xt, x2[r0:r0 + mt])
                else:
                    xt[:rr].fill(0.0); xt[rr:].fill(0.0)
                    self._write_f32_to_f16(xt[:rr], x2[r0:r0 + rr])
                y = self._call(kind16, _static=("w",), _stable=True,
                               x=xt, ln_s=ln_s, ln_b=ln_b, w=w_c, b=b_buf)
            if f16_out:
                dst_blk = out[r0:r0 + rr]
                src_blk = y[:rr]
                did = False
                if (dst_blk.flags["C_CONTIGUOUS"]
                        and src_blk.flags["C_CONTIGUOUS"]
                        and dst_blk.dtype == np.float16
                        and src_blk.dtype == np.float16):
                    try:
                        f16_lib.fast_copy_f16_bf16_round(
                            dst_blk.ctypes.data, src_blk.ctypes.data,
                            int(dst_blk.size))
                        did = True
                    except Exception:  # noqa: BLE001
                        did = False
                if not did:
                    dst_blk[...] = src_blk
                    f16_all = False
            else:
                self._emit_f16_to_f32(out[r0:r0 + rr], y[:rr])
        res = out.reshape(tuple(plan["out_shape"]))
        if f16_out:
            if not f16_all:
                try:
                    f16_lib.fast_f16_bf16_round_inplace(
                        out.ctypes.data, int(out.size))
                except Exception:  # noqa: BLE001
                    pass
            self._mark_bf16_done(res)
            return res
        if self._exec_bf16_round:
            self._mark_bf16_done(res)
        return res

    def _exec_ln_qkv_fused(self, plan: dict, vals: dict) -> list:
        kind = plan["kind"]; mt = int(plan["mt"])
        _wraw = vals[plan["gemms"][0]["w"]]
        if (isinstance(_wraw, np.ndarray) and _wraw.dtype == np.float16
                and (kind + "_f16") in self._by_kind):
            return self._exec_ln_qkv_fused_f16(plan, vals, kind + "_f16")
        x = _f32(vals[plan["x"]])
        c = int(plan["c"]); n = int(plan["n"])
        rows = int(np.prod(plan["in_shape"][:-1]))
        if not x.flags["C_CONTIGUOUS"]:
            x = np.ascontiguousarray(x, dtype=np.float32)
        x2 = x.reshape(rows, c)
        ln_s = np.ascontiguousarray(_f32(vals[plan["ln_s"]]).reshape(c))
        ln_b = np.ascontiguousarray(_f32(vals[plan["ln_b"]]).reshape(c))
        ws = []
        bs = []
        call_id = plan["call_id"]
        for ti, gm in enumerate(plan["gemms"]):
            w = _f32(vals[gm["w"]])
            ws.append(self._linear_weight_c(np.swapaxes(w, -2, -1)))
            bias = None if gm["b"] is None else vals[gm["b"]]
            bs.append(self._fused_bias_buf(
                ("ln_qkv_b", call_id, ti, kind), bias, mt, n))
        outs = [_alloc_f32(rows * n) for _ in plan["gemms"]]
        xt = self._scratch_buf(("ln_fused_xt", call_id, kind), (mt, c))
        feeds_base = {"ln_s": ln_s, "ln_b": ln_b}
        wnames = ("wq", "wk", "wv")
        bnames = ("bq", "bk", "bv")
        for r0 in range(0, rows, mt):
            rr = min(mt, rows - r0)
            if rr == mt:
                xv = x2[r0:r0 + mt]
            else:
                _fast_copy(xt[:rr], x2[r0:r0 + rr])
                xt[rr:] = 0.0
                xv = xt
            feeds = dict(feeds_base)
            feeds["x"] = xv
            for ti in range(3):
                feeds[wnames[ti]] = ws[ti]
                feeds[bnames[ti]] = bs[ti]
            ys = self._call_multi(
                kind, _static=("ln_s", "ln_b", "wq", "wk", "wv", "bq", "bk", "bv"),
                **feeds)
            for ti, y in enumerate(ys):
                o2 = outs[ti].reshape(rows, n)
                if rr * n >= 65536:
                    _fast_copy(o2[r0:r0 + rr], y[:rr])
                else:
                    o2[r0:r0 + rr] = y[:rr]
        return [outs[ti].reshape(tuple(gm["out_shape"]))
                for ti, gm in enumerate(plan["gemms"])]

    def _pick_qkv_cat_kind(self, c: int, n: int, rows: int, old_mt: int,
                           old_kind: str):
        if not (self.__dict__.get("_qkv_cat_enabled", False)
                or os.environ.get("NPUX_QKV_CAT") == "1"):
            return None
        opts = (self.__dict__.get("_ln_qkvcat_opts") or {}).get((int(c), int(n)))
        if not opts or rows <= 0 or old_mt <= 0:
            return None
        old_cost = {
            "layernorm_qkv_m1024_k640_n640": 4.27,
            "layernorm_qkv_m512_k1280_n1280": 9.73,
        }.get(old_kind, 8.0)
        old_total = old_cost * ((rows + old_mt - 1) // old_mt)
        best = None
        for kind, mt, _kk, _nn, cost in opts:
            total = float(cost) * ((rows + mt - 1) // mt)
            if total < old_total - 1e-6 and (best is None or total < best[0]):
                best = (total, kind, mt)
        return None if best is None else (best[1], int(best[2]))

    def _qkv_cat_weight(self, key, ws, c: int, n: int):
        cache = self.__dict__.get("_ln_qkvcat_weight_cache")
        if cache is None:
            self._ln_qkvcat_weight_cache = cache = []
        for ent in cache:
            if ent[0] == key and ent[1] is not None:
                refs = ent[1]
                if all(r() is w for r, w in zip(refs, ws)):
                    return ent[2]
        for i in range(len(cache) - 1, -1, -1):
            if cache[i][0] == key:
                cache.pop(i)
        wcat = np.concatenate(ws, axis=1)
        if not wcat.flags["C_CONTIGUOUS"]:
            wcat = np.ascontiguousarray(wcat)
        try:
            refs = tuple(weakref.ref(w) for w in ws)
        except TypeError:
            refs = None
        if refs is not None:
            cache.append((key, refs, wcat))
            if len(cache) > 256:
                del cache[:len(cache) - 256]
        return wcat

    def _exec_ln_qkv_cat_f16(self, plan: dict, vals: dict, kindcat: str,
                             mt: int) -> list:
        c = int(plan["c"]); n = int(plan["n"])
        rows = int(np.prod(plan["in_shape"][:-1]))
        xr = vals[plan["x"]]
        x_is_f16 = isinstance(xr, np.ndarray) and xr.dtype == np.float16
        x = xr if x_is_f16 else _f32(xr)
        if not x.flags["C_CONTIGUOUS"]:
            x = np.ascontiguousarray(
                x, dtype=np.float16 if x_is_f16 else np.float32)
        x2 = x.reshape(rows, c)
        f16_chain = False
        if not os.environ.get("NPUX_NO_F16_CHAIN"):
            for (h0, d0) in (getattr(self, "_flash_sm_l16_opts", None) or {}):
                if int(h0) * int(d0) == n:
                    f16_chain = True
                    break
        ln_s = np.ascontiguousarray(
            _f32(vals[plan["ln_s"]]).reshape(c).astype(np.float16))
        ln_b = np.ascontiguousarray(
            _f32(vals[plan["ln_b"]]).reshape(c).astype(np.float16))
        ws = []; bs = []
        call_id = plan["call_id"]
        for ti, gm in enumerate(plan["gemms"]):
            w_c = np.swapaxes(vals[gm["w"]], -2, -1)
            if tuple(w_c.shape) != (c, n):
                raise UnsupportedOpError(
                    f"LN+QKV 合并权重形状不支持：{w_c.shape} vs {(c, n)}")
            if not w_c.flags["C_CONTIGUOUS"]:
                w_c = np.ascontiguousarray(w_c)
            ws.append(w_c)
            bias = None if gm["b"] is None else vals[gm["b"]]
            bs.append(self._bias_vec16(
                ("ln_qkv_b16", call_id, ti, kindcat), bias, n))
        wcat = self._qkv_cat_weight((call_id, kindcat), ws, c, n)
        bcat = self._scratch_buf16(("ln_qkvcat_b16", call_id, kindcat),
                                    (1, 3 * n))
        try:
            t = _torch_mod()
            bt = t.from_numpy(bcat)
            for ti, b in enumerate(bs):
                bt[:, ti * n:(ti + 1) * n].copy_(t.from_numpy(b))
        except Exception:  # noqa: BLE001
            for ti, b in enumerate(bs):
                bcat[:, ti * n:(ti + 1) * n] = b
        outs = ([_alloc_f16((rows, n)) for _ in plan["gemms"]]
                if f16_chain else
                [_alloc_f32((rows, n)) for _ in plan["gemms"]])
        fgraph, frec = self._kernel_graph(kindcat, 0)
        xbuf = fgraph.input_array("x")
        if tuple(xbuf.shape) == (mt, c):
            xt = None
        else:
            xbuf = None
            xt = self._scratch_buf16(("ln_fused_xt16", call_id, kindcat),
                                     (mt, c))
        f16_all = True
        f16_lib = _get_fastcast() if (f16_chain and self._exec_bf16_round) else None
        for r0 in range(0, rows, mt):
            rr = min(mt, rows - r0)
            if xbuf is not None:
                if x_is_f16:
                    if rr == mt:
                        _fast_copy(xbuf, x2[r0:r0 + mt])
                    else:
                        xbuf[rr:].fill(0.0)
                        _fast_copy(xbuf[:rr], x2[r0:r0 + rr])
                elif rr == mt:
                    self._write_f32_to_f16(xbuf, x2[r0:r0 + mt])
                else:
                    xbuf[rr:].fill(0.0)
                    self._write_f32_to_f16(xbuf[:rr], x2[r0:r0 + rr])
                y = self._call(
                    kindcat, _graph=(fgraph, frec), _prefilled=("x",),
                    _static=("w",), _stable=True,
                    ln_s=ln_s, ln_b=ln_b, w=wcat, b=bcat)
            else:
                if x_is_f16:
                    if rr == mt:
                        _fast_copy(xt, x2[r0:r0 + mt])
                    else:
                        xt[:rr].fill(0.0); xt[rr:].fill(0.0)
                        _fast_copy(xt[:rr], x2[r0:r0 + rr])
                elif rr == mt:
                    self._write_f32_to_f16(xt, x2[r0:r0 + mt])
                else:
                    xt[:rr].fill(0.0); xt[rr:].fill(0.0)
                    self._write_f32_to_f16(xt[:rr], x2[r0:r0 + rr])
                y = self._call(
                    kindcat, _graph=(fgraph, frec), _static=("w",),
                    _stable=True, x=xt, ln_s=ln_s, ln_b=ln_b,
                    w=wcat, b=bcat)
            for ti in range(3):
                dst_blk = outs[ti][r0:r0 + rr]
                src_blk = y[:rr, ti * n:(ti + 1) * n]
                if f16_chain:
                    did = False
                    if (f16_lib is not None
                            and dst_blk.flags["C_CONTIGUOUS"]
                            and src_blk.flags["C_CONTIGUOUS"]
                            and dst_blk.dtype == np.float16
                            and src_blk.dtype == np.float16):
                        try:
                            f16_lib.fast_copy_f16_bf16_round(
                                dst_blk.ctypes.data, src_blk.ctypes.data,
                                int(dst_blk.size))
                            did = True
                        except Exception:  # noqa: BLE001
                            did = False
                    if not did:
                        dst_blk[...] = src_blk
                        f16_all = False
                else:
                    self._emit_f16_to_f32(dst_blk, src_blk)
        res = [outs[ti].reshape(tuple(gm["out_shape"]))
               for ti, gm in enumerate(plan["gemms"])]
        if f16_chain:
            if self._exec_bf16_round:
                if not f16_all or f16_lib is None:
                    lib = _get_fastcast()
                    if lib is not None:
                        for arr in res:
                            if arr.flags["C_CONTIGUOUS"]:
                                lib.fast_f16_bf16_round_inplace(
                                    arr.ctypes.data, int(arr.size))
                self._mark_bf16_done(res)
        elif self._exec_bf16_round:
            self._mark_bf16_done(res)
        return res

    def _exec_ln_qkv_fused_f16(self, plan: dict, vals: dict, kind16: str,
                               _split_guard: bool = False) -> list:
        if not _split_guard and self._gpu_part_enabled("spqkv"):
            res_split = self._exec_ln_qkv_split_f16(plan, vals, kind16)
            if res_split is not None:
                return res_split
        mt = int(plan["mt"])
        xr = vals[plan["x"]]
        x_is_f16 = isinstance(xr, np.ndarray) and xr.dtype == np.float16
        x = xr if x_is_f16 else _f32(xr)
        c = int(plan["c"]); n = int(plan["n"])
        rows = int(np.prod(plan["in_shape"][:-1]))
        c = int(plan["c"]); n = int(plan["n"])
        if self._gpu_part_enabled("qkv"):
            try:
                res = self._gpu_ln_qkv_f16(plan, vals)
                if res is not None:
                    return res
            except Exception as exc:  # noqa: BLE001
                self._gpu_offload_fail(exc)
        picked = self._pick_qkv_cat_kind(c, n, rows, mt, plan["kind"])
        if picked is not None:
            return self._exec_ln_qkv_cat_f16(plan, vals, picked[0], picked[1])
        # Z43-1：QKV→self-attention→proj_out 保持 f16（已做完 BF16 RNE
        # 的数值在 f16 内可无损承载），跳过每层 QKV/attn 的 f32 中转与
        # 两次 f32↔f16 转换。仅当本模型存在对应 (h,d) 的 f16 注意力档时启用；
        # 任意非 f16 下游仍可经既有 np.asarray(..., float32) 自动提升。
        f16_chain = False
        if not os.environ.get("NPUX_NO_F16_CHAIN"):
            for (h0, d0) in (getattr(self, "_flash_sm_l16_opts", None) or {}):
                if int(h0) * int(d0) == n:
                    f16_chain = True
                    break
        if not x.flags["C_CONTIGUOUS"]:
            x = np.ascontiguousarray(
                x, dtype=np.float16 if x_is_f16 else np.float32)
        x2 = x.reshape(rows, c)
        ln_s = np.ascontiguousarray(
            _f32(vals[plan["ln_s"]]).reshape(c).astype(np.float16))
        ln_b = np.ascontiguousarray(
            _f32(vals[plan["ln_b"]]).reshape(c).astype(np.float16))
        ws = []; bs = []
        call_id = plan["call_id"]
        for ti, gm in enumerate(plan["gemms"]):
            w_c = np.swapaxes(vals[gm["w"]], -2, -1)
            if tuple(w_c.shape) != (c, n):
                raise UnsupportedOpError(
                    f"LN+QKV f16 权重形状不支持：{w_c.shape} vs {(c, n)}")
            if not w_c.flags["C_CONTIGUOUS"]:
                w_c = np.ascontiguousarray(w_c)
            ws.append(w_c)
            bias = None if gm["b"] is None else vals[gm["b"]]
            bs.append(self._bias_vec16(
                ("ln_qkv_b16", call_id, ti, kind16), bias, n))
        outs = ([_alloc_f16((rows, n)) for _ in plan["gemms"]]
                if f16_chain else
                [_alloc_f32(rows * n) for _ in plan["gemms"]])
        fgraph, _frec = self._kernel_graph(kind16, 0)
        xbuf = fgraph.input_array("x")
        if tuple(xbuf.shape) == (mt, c):
            xt = None
        else:
            xbuf = None
            xt = self._scratch_buf16(("ln_fused_xt16", call_id, kind16), (mt, c))
        wnames = ("wq", "wk", "wv")
        bnames = ("bq", "bk", "bv")
        f16_fused_all = True
        f16_lib = _get_fastcast() if (f16_chain and self._exec_bf16_round) else None
        for r0 in range(0, rows, mt):
            rr = min(mt, rows - r0)
            if xbuf is not None:
                if x_is_f16:
                    if rr == mt:
                        _fast_copy(xbuf, x2[r0:r0 + mt])
                    else:
                        xbuf[rr:].fill(0.0)
                        _fast_copy(xbuf[:rr], x2[r0:r0 + rr])
                elif rr == mt:
                    self._write_f32_to_f16(xbuf, x2[r0:r0 + mt])
                else:
                    xbuf[rr:].fill(0.0)
                    self._write_f32_to_f16(xbuf[:rr], x2[r0:r0 + rr])
            elif x_is_f16:
                if rr == mt:
                    _fast_copy(xt, x2[r0:r0 + mt])
                else:
                    xt[:rr].fill(0.0); xt[rr:].fill(0.0)
                    _fast_copy(xt[:rr], x2[r0:r0 + rr])
            elif rr == mt:
                self._write_f32_to_f16(xt, x2[r0:r0 + mt])
            else:
                xt[:rr].fill(0.0); xt[rr:].fill(0.0)
                self._write_f32_to_f16(xt[:rr], x2[r0:r0 + rr])
            feeds = {"ln_s": ln_s, "ln_b": ln_b}
            if xbuf is None:
                feeds["x"] = xt
            for ti in range(3):
                feeds[wnames[ti]] = ws[ti]
                feeds[bnames[ti]] = bs[ti]
            ys = self._call_multi(
                kind16, _static=("wq", "wk", "wv"), _stable=True,
                _prefilled=(("x",) if xbuf is not None else None), **feeds)
            for ti, y in enumerate(ys):
                if f16_chain:
                    dst_blk = outs[ti][r0:r0 + rr]
                    src_blk = y[:rr]
                    did = False
                    if (f16_lib is not None
                            and dst_blk.flags["C_CONTIGUOUS"]
                            and src_blk.flags["C_CONTIGUOUS"]
                            and dst_blk.dtype == np.float16
                            and src_blk.dtype == np.float16):
                        try:
                            f16_lib.fast_copy_f16_bf16_round(
                                dst_blk.ctypes.data, src_blk.ctypes.data,
                                int(dst_blk.size))
                            did = True
                        except Exception:  # noqa: BLE001
                            did = False
                    if not did:
                        dst_blk[...] = src_blk
                        f16_fused_all = False
                else:
                    o2 = outs[ti].reshape(rows, n)
                    self._emit_f16_to_f32(o2[r0:r0 + rr], y[:rr])
        if f16_chain:
            res = [outs[ti].reshape(tuple(gm["out_shape"]))
                   for ti, gm in enumerate(plan["gemms"])]
            if self._exec_bf16_round:
                if not f16_fused_all or f16_lib is None:
                    lib = _get_fastcast()
                    if lib is not None:
                        for arr in res:
                            if arr.flags["C_CONTIGUOUS"]:
                                lib.fast_f16_bf16_round_inplace(
                                    arr.ctypes.data, int(arr.size))
                self._mark_bf16_done(res)
            return res
        res = [outs[ti].reshape(tuple(gm["out_shape"]))
               for ti, gm in enumerate(plan["gemms"])]
        if self._exec_bf16_round:
            self._mark_bf16_done(res)
        return res

    def _exec_ln_ffn_fused(self, plan: dict, vals: dict) -> np.ndarray:
        kind = plan["kind"]; mt = int(plan["mt"])
        c = int(plan["c"]); h = int(plan["h"])
        x = _f32(vals[plan["x"]])
        rows = int(np.prod(plan["in_shape"][:-1]))
        if not x.flags["C_CONTIGUOUS"]:
            x = np.ascontiguousarray(x, dtype=np.float32)
        x2 = x.reshape(rows, c)
        ln_s = np.ascontiguousarray(_f32(vals[plan["ln_s"]]).reshape(c))
        ln_b = np.ascontiguousarray(_f32(vals[plan["ln_b"]]).reshape(c))
        wv, wg, wd = self._ln_ffn_weights(vals[plan["w_proj"]], vals[plan["w_down"]], c, h)
        call_id = plan["call_id"]
        b_proj = plan.get("b_proj")
        if b_proj is None:
            bv_buf = self._fused_bias_buf(("ln_ffn_bv", call_id, kind), None, mt, h)
            bg_buf = self._fused_bias_buf(("ln_ffn_bg", call_id, kind), None, mt, h)
        else:
            bp = _f32(vals[b_proj]).reshape(-1)
            if bp.size != 2 * h:
                raise UnsupportedOpError(
                    f"FFN 融合 proj bias 形状不支持：{bp.shape} vs 2h={2*h}")
            bv_buf = self._fused_bias_buf(("ln_ffn_bv", call_id, kind), bp[:h], mt, h)
            bg_buf = self._fused_bias_buf(("ln_ffn_bg", call_id, kind), bp[h:2 * h], mt, h)
        b_down = plan.get("b_down")
        bd_buf = self._fused_bias_buf(
            ("ln_ffn_bd", call_id, kind),
            None if b_down is None else vals[b_down], mt, c)
        out = _alloc_f32((rows, c))
        xt = self._scratch_buf(("ln_fused_xt", call_id, kind), (mt, c))
        for r0 in range(0, rows, mt):
            rr = min(mt, rows - r0)
            if rr == mt:
                xv = x2[r0:r0 + mt]
            else:
                _fast_copy(xt[:rr], x2[r0:r0 + rr])
                xt[rr:] = 0.0
                xv = xt
            y = self._call(
                kind,
                _static=("ln_s", "ln_b", "wv", "wg", "wd", "bv", "bg", "bd"),
                x=xv, ln_s=ln_s, ln_b=ln_b, wv=wv, wg=wg, wd=wd,
                bv=bv_buf, bg=bg_buf, bd=bd_buf)
            if rr * c >= 65536:
                _fast_copy(out[r0:r0 + rr], y[:rr])
            else:
                out[r0:r0 + rr] = y[:rr]
        return out.reshape(tuple(plan["out_shape"]))

    def _exec_ln_ffn2_fused(self, plan: dict, vals: dict) -> np.ndarray:
        """Z41-3b：单 MatMul+Slice FFN 超核；权重直接消费线性层预排版布局
        （w_proj 逻辑 F 连续 / w_down 逻辑 C 连续，均由 f16 预排版保证），
        正常全量路径下 swapaxes 后零拷贝、零 transpose。"""
        kind = plan["kind"]; mt = int(plan["mt"])
        c = int(plan["c"]); h = int(plan["h"])
        _wpraw = vals[plan["w_proj"]]
        if (isinstance(_wpraw, np.ndarray) and _wpraw.dtype == np.float16
                and (kind + "_f16") in self._by_kind):
            return self._exec_ln_ffn2_fused_f16(plan, vals, kind + "_f16")
        x = _f32(vals[plan["x"]])
        rows = int(np.prod(plan["in_shape"][:-1]))
        if not x.flags["C_CONTIGUOUS"]:
            x = np.ascontiguousarray(x, dtype=np.float32)
        x2 = x.reshape(rows, c)
        ln_s = np.ascontiguousarray(_f32(vals[plan["ln_s"]]).reshape(c))
        ln_b = np.ascontiguousarray(_f32(vals[plan["ln_b"]]).reshape(c))
        wp = _f32(vals[plan["w_proj"]])
        w_p = self._linear_weight_c(np.swapaxes(wp, -2, -1))
        if tuple(w_p.shape) != (c, 2 * h):
            raise UnsupportedOpError(
                f"FFN2 proj 权重形状不支持：{w_p.shape} vs {(c, 2 * h)}")
        wd = _f32(vals[plan["w_down"]])
        w_d = self._linear_weight_c(np.swapaxes(wd, -2, -1))
        if tuple(w_d.shape) != (h, c):
            raise UnsupportedOpError(
                f"FFN2 down 权重形状不支持：{w_d.shape} vs {(h, c)}")
        call_id = plan["call_id"]
        b_proj = plan.get("b_proj")
        bp = None
        if b_proj is not None:
            bp = _f32(vals[b_proj]).reshape(-1)
            if bp.size != 2 * h:
                raise UnsupportedOpError(
                    f"FFN2 融合 proj bias 形状不支持：{bp.shape} vs 2h={2 * h}")
        bp_buf = self._fused_bias_buf(
            ("ln_ffn2_bp", call_id, kind), bp, mt, 2 * h)
        b_down = plan.get("b_down")
        bd_buf = self._fused_bias_buf(
            ("ln_ffn2_bd", call_id, kind),
            None if b_down is None else vals[b_down], mt, c)
        out = _alloc_f32((rows, c))
        xt = self._scratch_buf(("ln_fused_xt", call_id, kind), (mt, c))
        for r0 in range(0, rows, mt):
            rr = min(mt, rows - r0)
            if rr == mt:
                xv = x2[r0:r0 + mt]
            else:
                _fast_copy(xt[:rr], x2[r0:r0 + rr])
                xt[rr:] = 0.0
                xv = xt
            y = self._call(
                kind,
                _static=("ln_s", "ln_b", "w_p", "b_p", "w_d", "b_d"),
                x=xv, ln_s=ln_s, ln_b=ln_b, w_p=w_p, b_p=bp_buf,
                w_d=w_d, b_d=bd_buf)
            if rr * c >= 65536:
                _fast_copy(out[r0:r0 + rr], y[:rr])
            else:
                out[r0:r0 + rr] = y[:rr]
        res_name = plan.get("residual")
        if res_name is not None:
            r = _f32(vals[res_name])
            if not r.flags["C_CONTIGUOUS"]:
                r = np.ascontiguousarray(r, dtype=np.float32)
            out += r.reshape(rows, c)
        return out.reshape(tuple(plan["out_shape"]))

    def _exec_ln_ffn2_fused_f16(self, plan: dict, vals: dict, kind16: str,
                                _split_guard: bool = False) -> np.ndarray:
        if not _split_guard and self._gpu_part_enabled("spffn"):
            res_split = self._exec_ln_ffn2_split_f16(plan, vals, kind16)
            if res_split is not None:
                return res_split
        if self._gpu_part_enabled("ffn"):
            try:
                res = self._gpu_ln_ffn2_f16(plan, vals, kind16)
                if res is not None:
                    return res
            except Exception as exc:  # noqa: BLE001
                self._gpu_offload_fail(exc)
        mt = int(plan["mt"])
        c = int(plan["c"]); h = int(plan["h"])
        xr = vals[plan["x"]]
        x_is_f16 = isinstance(xr, np.ndarray) and xr.dtype == np.float16
        x = xr if x_is_f16 else _f32(xr)
        rows = int(np.prod(plan["in_shape"][:-1]))
        if not x.flags["C_CONTIGUOUS"]:
            x = np.ascontiguousarray(
                x, dtype=np.float16 if x_is_f16 else np.float32)
        x2 = x.reshape(rows, c)
        ln_s = np.ascontiguousarray(
            _f32(vals[plan["ln_s"]]).reshape(c).astype(np.float16))
        ln_b = np.ascontiguousarray(
            _f32(vals[plan["ln_b"]]).reshape(c).astype(np.float16))
        w_p = np.swapaxes(vals[plan["w_proj"]], -2, -1)
        if tuple(w_p.shape) != (c, 2 * h):
            raise UnsupportedOpError(
                f"FFN2 f16 proj 权重形状不支持：{w_p.shape} vs {(c, 2 * h)}")
        if not w_p.flags["C_CONTIGUOUS"]:
            w_p = np.ascontiguousarray(w_p)
        w_d = np.swapaxes(vals[plan["w_down"]], -2, -1)
        if tuple(w_d.shape) != (h, c):
            raise UnsupportedOpError(
                f"FFN2 f16 down 权重形状不支持：{w_d.shape} vs {(h, c)}")
        if not w_d.flags["C_CONTIGUOUS"]:
            w_d = np.ascontiguousarray(w_d)
        call_id = plan["call_id"]
        b_proj = plan.get("b_proj")
        bp = None
        if b_proj is not None:
            bp = _f32(vals[b_proj]).reshape(-1)
            if bp.size != 2 * h:
                raise UnsupportedOpError(
                    f"FFN2 融合 proj bias 形状不支持：{bp.shape} vs 2h={2 * h}")
        bp_buf = self._bias_vec16(
            ("ln_ffn2_bp16", call_id, kind16), bp, 2 * h)
        b_down = plan.get("b_down")
        bd_buf = self._bias_vec16(
            ("ln_ffn2_bd16", call_id, kind16),
            None if b_down is None else vals[b_down], c)
        out = None
        f16_out = False
        f16_lib = _get_fastcast()
        res_name = plan.get("residual")
        kind16_res = kind16 + "_res"
        use_res = (res_name is not None and res_name in vals
                   and kind16_res in self._by_kind)
        if (self._exec_bf16_round and f16_lib is not None
                and not os.environ.get("NPUX_NO_F16_CHAIN")
                and (res_name is None or use_res)):
            # Z43-2：FFN 输出保持 f16（已做 BF16 RNE），由后续残差 Add 的
            # 原生融合内核直接读 f16 并与 f32 残差相加，省去 f32 中转。
            f16_out = True
            out = _alloc_f16((rows, c))
        else:
            out = _alloc_f32((rows, c))
        f16_all = True
        # Z41-15：宿主直接按 f32→f16 写入内核图 x 输入端口的 USM 缓冲并
        # prefilled 执行，省掉「写 scratch → Graph.run 再拷进 USM」的重复搬运。
        fgraph, frec = self._kernel_graph(kind16, 0)
        xbuf = fgraph.input_array("x")
        if tuple(xbuf.shape) != (mt, c):
            fgraph = None
            xbuf = None
        r2 = rgraph = rrec = rbuf = None
        if use_res:
            r_raw = np.asarray(vals[res_name])
            r_is_f16 = r_raw.dtype == np.float16
            if r_is_f16:
                r = r_raw if r_raw.flags["C_CONTIGUOUS"] else np.ascontiguousarray(r_raw)
            else:
                r = _f32(r_raw)
                if not r.flags["C_CONTIGUOUS"]:
                    r = np.ascontiguousarray(r, dtype=np.float32)
            r2 = r.reshape(rows, c)
            rgraph, rrec = self._kernel_graph(kind16_res, 0)
            rbuf = rgraph.input_array("r")
            rxbuf = rgraph.input_array("x")
            if (tuple(rbuf.shape) != (mt, c)
                    or tuple(rxbuf.shape) != (mt, c)):
                use_res = False
            else:
                # 残差内核是独立图实例，x 端口缓冲也属于 rgraph；不能沿用
                # 非残差 fgraph 的 xbuf，否则 prefilled 的 x 写错缓冲。
                xbuf = rxbuf
        for r0 in range(0, rows, mt):
            rr = min(mt, rows - r0)
            if xbuf is not None:
                if x_is_f16:
                    if rr == mt:
                        _fast_copy(xbuf, x2[r0:r0 + mt])
                    else:
                        xbuf[rr:].fill(0.0)
                        _fast_copy(xbuf[:rr], x2[r0:r0 + rr])
                elif rr == mt:
                    self._write_f32_to_f16(xbuf, x2[r0:r0 + mt])
                else:
                    xbuf[rr:].fill(0.0)
                    self._write_f32_to_f16(xbuf[:rr], x2[r0:r0 + rr])
            else:
                xt = self._scratch_buf16(("ln_fused_xt16", call_id, kind16),
                                         (mt, c))
                if x_is_f16:
                    if rr == mt:
                        _fast_copy(xt, x2[r0:r0 + mt])
                    else:
                        xt[:rr].fill(0.0); xt[rr:].fill(0.0)
                        _fast_copy(xt[:rr], x2[r0:r0 + rr])
                elif rr == mt:
                    self._write_f32_to_f16(xt, x2[r0:r0 + mt])
                else:
                    xt[:rr].fill(0.0); xt[rr:].fill(0.0)
                    self._write_f32_to_f16(xt[:rr], x2[r0:r0 + rr])
            if use_res:
                if xbuf is not None:
                    if r_is_f16:
                        if rr == mt:
                            _fast_copy(rbuf, r2[r0:r0 + mt])
                        else:
                            rbuf[rr:].fill(0.0)
                            _fast_copy(rbuf[:rr], r2[r0:r0 + rr])
                    elif rr == mt:
                        self._write_f32_to_f16(rbuf, r2[r0:r0 + mt])
                    else:
                        rbuf[rr:].fill(0.0)
                        self._write_f32_to_f16(rbuf[:rr], r2[r0:r0 + rr])
                    y = self._call(
                        kind16_res, _graph=(rgraph, rrec),
                        _prefilled=("x", "r"),
                        _static=("w_p", "w_d"), _stable=True,
                        ln_s=ln_s, ln_b=ln_b, w_p=w_p, b_p=bp_buf,
                        w_d=w_d, b_d=bd_buf)
                else:
                    rt = self._scratch_buf16(
                        ("ln_fused_rt16", call_id, kind16_res), (mt, c))
                    if r_is_f16:
                        if rr == mt:
                            _fast_copy(rt, r2[r0:r0 + mt])
                        else:
                            rt[:rr].fill(0.0); rt[rr:].fill(0.0)
                            _fast_copy(rt[:rr], r2[r0:r0 + rr])
                    elif rr == mt:
                        self._write_f32_to_f16(rt, r2[r0:r0 + mt])
                    else:
                        rt[:rr].fill(0.0); rt[rr:].fill(0.0)
                        self._write_f32_to_f16(rt[:rr], r2[r0:r0 + rr])
                    y = self._call(
                        kind16_res, _static=("w_p", "w_d"), _stable=True,
                        x=xt, ln_s=ln_s, ln_b=ln_b, w_p=w_p, b_p=bp_buf,
                        w_d=w_d, b_d=bd_buf, r=rt)
            else:
                if xbuf is not None:
                    y = self._call(
                        kind16, _graph=(fgraph, frec), _prefilled=("x",),
                        _static=("w_p", "w_d"), _stable=True,
                        ln_s=ln_s, ln_b=ln_b, w_p=w_p, b_p=bp_buf,
                        w_d=w_d, b_d=bd_buf)
                else:
                    y = self._call(
                        kind16, _static=("w_p", "w_d"), _stable=True,
                        x=xt, ln_s=ln_s, ln_b=ln_b, w_p=w_p, b_p=bp_buf,
                        w_d=w_d, b_d=bd_buf)
            if f16_out:
                dst_blk = out[r0:r0 + rr]
                src_blk = y[:rr]
                did = False
                if (dst_blk.flags["C_CONTIGUOUS"]
                        and src_blk.flags["C_CONTIGUOUS"]
                        and dst_blk.dtype == np.float16
                        and src_blk.dtype == np.float16):
                    try:
                        f16_lib.fast_copy_f16_bf16_round(
                            dst_blk.ctypes.data, src_blk.ctypes.data,
                            int(dst_blk.size))
                        did = True
                    except Exception:  # noqa: BLE001
                        did = False
                if not did:
                    dst_blk[...] = src_blk
                    f16_all = False
            else:
                self._emit_f16_to_f32(out[r0:r0 + rr], y[:rr])
        res = out.reshape(tuple(plan["out_shape"]))
        if f16_out:
            if not f16_all:
                try:
                    f16_lib.fast_f16_bf16_round_inplace(
                        out.ctypes.data, int(out.size))
                except Exception:  # noqa: BLE001
                    pass
            self._mark_bf16_done(res)
            return res
        if self._exec_bf16_round:
            self._mark_bf16_done(res)
        return res

    def _flash_key_tiles(self, k_arr, v_arr, nk: int, h: int, d: int):
        """按 nk 切分 K/V 为连续的 batched tile（尾部补零 + additive mask），
        同一 execute 内跨 query chunk 复用（键按底层数组地址/形状/步长）。"""
        cache = self.__dict__.get("_flash_tile_cache")
        if cache is None:
            self._flash_tile_cache = cache = {}
        ka = np.asarray(k_arr)
        va = np.asarray(v_arr)
        try:
            key = (int(ka.__array_interface__["data"][0]), tuple(ka.shape),
                   tuple(ka.strides), int(va.__array_interface__["data"][0]),
                   tuple(va.shape), tuple(va.strides), int(nk))
        except Exception:
            key = None
        if key is not None:
            hit = cache.get(key)
            if hit is not None:
                return hit
        if ka.ndim != 4 or va.ndim != 4 or ka.shape[0] != 1 or va.shape[0] != 1:
            raise UnsupportedOpError(
                f"Flash 注意力 K/V 需要 [1,H,*,*]，得到 {ka.shape} / {va.shape}")
        if va.shape[1] != h or va.shape[3] != d:
            raise UnsupportedOpError(f"Flash 注意力 V 形状不支持：{va.shape}")
        n = int(va.shape[2])
        if ka.shape[1] == h and ka.shape[2] == d and ka.shape[3] == n:
            kt_all = ka[0]  # 已是 [H,D,N]（K^T 视图）
        elif ka.shape[1] == h and ka.shape[2] == n and ka.shape[3] == d:
            kt_all = np.swapaxes(ka[0], -2, -1)
        else:
            raise UnsupportedOpError(
                f"Flash 注意力 K 形状不支持：{ka.shape} vs H={h} D={d} N={n}")
        v_all = va[0]
        tiles = []
        for k0 in range(0, n, nk):
            nn = min(nk, n - k0)
            if nn == nk and kt_all.flags["C_CONTIGUOUS"] and v_all.flags["C_CONTIGUOUS"]:
                tiles.append((kt_all[:, :, k0:k0 + nn].copy(),
                              v_all[:, k0:k0 + nn, :].copy(),
                              np.zeros((1, 1, nk), np.float32)))
                continue
            kt_t = np.zeros((h, d, nk), np.float32)
            v_t = np.zeros((h, nk, d), np.float32)
            _fast_copy(kt_t[:, :, :nn], kt_all[:, :, k0:k0 + nn])
            _fast_copy(v_t[:, :nn, :], v_all[:, k0:k0 + nn, :])
            mask = np.zeros((1, 1, nk), np.float32)
            if nn < nk:
                mask[0, 0, nn:] = -1e30
            tiles.append((kt_t, v_t, mask))
        res = (tiles, n)
        if key is not None:
            cache[key] = res
        return res

    def _exec_flash_attention(self, plan: dict, vals: dict) -> np.ndarray:
        kind = plan["kind"]
        mq = int(plan["mq"]); nk = int(plan["nk"])
        q_raw = vals[plan["q"]]
        k_raw = vals[plan["kt"]]
        v_raw = vals[plan["v"]]
        gpu_attn = (self._gpu_part_enabled("attn")
                    and not plan.get("_gpu_disable"))
        verify_gpu = (gpu_attn and not plan.get("_gpu_disable")
                      and os.environ.get("NPUX_GPU_ATTN_VERIFY") == "1")
        native16 = (isinstance(q_raw, np.ndarray)
                    and isinstance(k_raw, np.ndarray)
                    and isinstance(v_raw, np.ndarray)
                    and q_raw.dtype == np.float16
                    and k_raw.dtype == np.float16
                    and v_raw.dtype == np.float16)
        f16_chain = False
        if plan.get("sm_l16") and native16:
            f16_chain = True
            q, k, v = q_raw, k_raw, v_raw
        elif gpu_attn and native16:
            q, k, v = q_raw, k_raw, v_raw
        else:
            q = np.asarray(q_raw, dtype=np.float32)
            k = np.asarray(k_raw, dtype=np.float32)
            v = np.asarray(v_raw, dtype=np.float32)
        sc = 1.0
        if plan.get("scale_name") is not None:
            sc = float(np.asarray(vals[plan["scale_name"]], np.float32).reshape(-1)[0])
        if q.ndim != 4 or q.shape[0] != 1:
            raise UnsupportedOpError(f"Flash 注意力 Q 形状不支持：{q.shape}")
        h, m, d = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
        split_attn = False
        split_pending = None
        split_rows = 0
        split_kind = None
        if (gpu_attn and f16_chain and native16 and plan.get("sm_l16")
                and not plan.get("_gpu_disable")
                and isinstance(v, np.ndarray) and v.ndim == 4
                and v.shape[1] == h and v.shape[3] == d):
            n_actual = int(v.shape[2])
            sk = kind.replace("_m2048_", "_m1024_")
            if (sk != kind and 1024 < m <= 2048
                    and 1024 < n_actual <= 2048
                    and sk in self._by_kind):
                try:
                    pend = self._gpu_flash_attention(
                        plan, vals, q, k, v, h, m, d, sc,
                        f16_out=True, row_slice=(1024, m), defer=True)
                except Exception as exc:  # noqa: BLE001
                    self._gpu_offload_fail(exc)
                    pend = None
                if pend is not None:
                    split_attn = True
                    split_pending = pend
                    split_rows = 1024
                    split_kind = sk
            elif (plan.get("sm") and m > mq and 0 < mq <= 2048
                  and n_actual > 2048 and kind in self._by_kind):
                # 高分辨率长序列自注意力（如 1080 档 m=8160,n=8160,mq=1024）：
                # 尾 1/2 query tile 交给 iGPU 按 NPU f16 语义并发计算，
                # NPU 保留前缀 1/2 tile，避免整段 GPU SDPA 精度漂移且保留 NPU
                # 实质参与。形状或内存上限不满足时自动跳过，保持通用。
                tiles = (m + mq - 1) // mq
                gpu_tiles = int(tiles * 0.5 + 0.5)
                npu_tiles = tiles - gpu_tiles
                npu_rows = min(m, npu_tiles * mq)
                ec = 0
                for cand_chunk in (1024, 512, 256):
                    if (cand_chunk <= mq
                            and h * cand_chunk * n_actual <= 96_000_000):
                        ec = cand_chunk
                        break
                if (gpu_tiles >= 1 and npu_tiles >= 1 and npu_rows > 0
                        and m - npu_rows > 0 and ec > 0):
                    try:
                        pend = self._gpu_flash_attention(
                            plan, vals, q, k, v, h, m, d, sc,
                            f16_out=True, row_slice=(npu_rows, m),
                            defer=True, semantic_emul=True,
                            emul_chunk=ec)
                    except Exception as exc:  # noqa: BLE001
                        self._gpu_offload_fail(exc)
                        pend = None
                    if pend is not None:
                        split_attn = True
                        split_pending = pend
                        split_rows = npu_rows
        if gpu_attn:
            try:
                r_gpu = self._gpu_flash_attention(
                    plan, vals, q, k, v, h, m, d, sc, f16_out=f16_chain)
                if r_gpu is not None:
                    if verify_gpu:
                        r_npu = self._exec_flash_attention(
                            dict(plan, _gpu_disable=True), vals)
                        a = np.asarray(r_npu, np.float32).ravel()
                        b = np.asarray(r_gpu, np.float32).ravel()
                        diff = np.abs(a - b)
                        dot = float(np.dot(a.astype(np.float64),
                                           b.astype(np.float64)))
                        na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
                        cos = dot / (na * nb + 1e-30)
                        print(f"[attnverify] {kind} m={m} n={int(v.shape[2])} h={h} "
                              f"native16={native16} f16chain={f16_chain} "
                              f"npu={r_npu.dtype} gpu={r_gpu.dtype} "
                              f"max={float(diff.max()):.5f} mean={float(diff.mean()):.6f} "
                              f"cos={cos:.7f} qc={q.flags['C_CONTIGUOUS']} "
                              f"kc={k.flags['C_CONTIGUOUS']} vc={v.flags['C_CONTIGUOUS']} "
                              f"qs={q.strides} ks={k.strides} vs={v.strides}",
                              flush=True)
                        return r_npu
                    return r_gpu
            except Exception as exc:  # noqa: BLE001
                self._gpu_offload_fail(exc)
            if native16 and not plan.get("sm_l16"):
                # 非 f16 链回退 NPU 时需要 f32 输入视图。
                q = np.asarray(q_raw, dtype=np.float32)
                k = np.asarray(k_raw, dtype=np.float32)
                v = np.asarray(v_raw, dtype=np.float32)
        # Z41-4：q 端口同一 USM 缓冲跨所有 key tile 复用；每个 query tile 直接
        # 写入 graph 输入 USM 后以 prefilled 执行，省掉每次 kernel 调用 1.3MB
        # 级 host→USM 重复拷贝（c640 单 chunk 256 次调用可省约 0.4s）。
        npu_m = m
        if split_attn:
            # split query 行：NPU 只算前 split_rows 行（mid 用 m1024 内核；
            # 高分辨率复用原 mq 内核），其余行已由 iGPU 排队并发计算。
            if split_kind is not None:
                kind = split_kind
                mq = 1024
            npu_m = split_rows
        fgraph, _frec = self._kernel_graph(kind, 0)
        qbuf = fgraph.input_array("q")
        out_shape = tuple(plan["out_shape"])
        if plan.get("sm"):
            # Z41-7：token-major 布局融合路径。内核输入/输出均为 `(1, len, h, d)`
            # 连续内存，图内 Transpose 由 VCL 融合；host 逐 tile 拷贝全部是整块
            # 连续内存，不再需要转置视图或逐 tile 跨步拷贝。
            # Z41-18：sm_l=True 时内核无 mask 输入，Q/K 各多 1 维承载补零
            # key 的 -BIG 掩码，输出直接是归一化结果（无宿主除法/校正）。
            sm_l = bool(plan.get("sm_l"))
            f16_attn = bool(plan.get("sm_l16"))
            if v.ndim != 4 or v.shape[0] != 1 or v.shape[1] != h or v.shape[3] != d:
                raise UnsupportedOpError(f"Flash 注意力 V 形状不支持：{v.shape}")
            n = int(v.shape[2])
            if n <= 0:
                raise UnsupportedOpError("Flash 注意力 key 长度为 0")
            if n > nk:
                raise UnsupportedOpError(
                    f"Softmax 融合注意力需要单 key tile n={n} > nk={nk}")
            if k.ndim != 4 or k.shape[0] != 1:
                raise UnsupportedOpError(f"Flash 注意力 K 形状不支持：{k.shape}")
            if k.shape[1] == h and k.shape[2] == d and k.shape[3] == n:
                k_orient = 0
            elif k.shape[1] == h and k.shape[2] == n and k.shape[3] == d:
                k_orient = 1
            else:
                raise UnsupportedOpError(
                    f"Flash 注意力 K 形状不支持：{k.shape} vs H={h} D={d} N={n}")
            q_tm = None
            # Z41-23：Q 常是 token-major→head-major 的正步长转置视图；逐只
            # query tile 从该视图拷到 USM q 端口，torch/numpy 本身就支持正
            # 步长源，无需先整块 ascontiguousarray（每层白白多拷贝一份 Q）。
            # 仅负步长（from_numpy 不支持）才归一整块。
            if any(s < 0 for s in q.strides):
                q = _fast_ascontiguous(q)
            k_tm = None
            v_tm = None
            if q.shape != (1, h, m, d):
                raise UnsupportedOpError(f"Flash 注意力 Q 布局无法还原：{q.shape}")
            kt_buf = fgraph.input_array("k")
            v_buf = fgraph.input_array("v")
            qbuf = fgraph.input_array("q")
            mask_buf = None if sm_l else fgraph.input_array("mask")
            q_want = (h, mq, d + 1) if sm_l else (h, mq, d)
            k_want = (1, nk, h, d + 1) if sm_l else (1, nk, h, d)
            v_want = (1, nk, h, d)
            if (tuple(qbuf.shape) != q_want
                    or tuple(kt_buf.shape) != k_want
                    or tuple(v_buf.shape) != v_want
                    or (mask_buf is not None and int(mask_buf.size) != nk)):
                raise UnsupportedOpError(
                    f"Softmax 注意力混合布局端口形状不匹配："
                    f"{qbuf.shape} {kt_buf.shape} {v_buf.shape} "
                    f"{None if mask_buf is None else mask_buf.shape}")
            if f16_attn and (str(qbuf.dtype) != "float16"
                             or str(kt_buf.dtype) != "float16"
                             or str(v_buf.dtype) != "float16"):
                raise UnsupportedOpError(
                    f"f16 注意力内核端口 dtype 不匹配：{qbuf.dtype} "
                    f"{kt_buf.dtype} {v_buf.dtype}")
            # Z41-22：同一层 query 分块复用同一 K/V（源数组对象相同、fgraph
            # 端口未换、n/h/d 一致）时，端口里仍是上一次写入的同一份 f16/f32
            # K/V 及补零布局，跳过转置、类型转换与尾部清零。弱引用保证源数组
            # 释放后自动失效；fgraph 身份校验覆盖图缓存驱逐/重载。
            wk = wv = None
            try:
                wk = weakref.ref(k_raw)
                wv = weakref.ref(v_raw)
            except TypeError:
                pass
            kv_hit = False
            if wk is not None:
                ent = self._flash_kv_cache.get(kind)
                if (ent is not None and ent[0] is fgraph
                        and ent[1]() is k_raw and ent[2]() is v_raw
                        and ent[3] == n and ent[4] == h and ent[5] == d):
                    kv_hit = True
            if not kv_hit:
                # Z41-23：torch 单趟完成非连续 K/V 的转置 + f32→f16 转换 + 写入
                # USM 布局（源直接 permute 视图，目标允许尾维 d+1 空洞/尾部补零）。
                # 旧的 numpy ascontiguousarray 转置是单线程拷贝，实测 b20 self
                # 7.4ms→0.84ms、b10 f16 14.6ms→1.44ms，60+10 层合计省约 0.5s。
                kv_fused = False
                try:
                    t = _torch_mod()
                    k0 = np.asarray(k[0])
                    v0 = np.asarray(v[0])
                    if k_orient == 0:
                        ks = t.from_numpy(k0).permute(2, 0, 1).unsqueeze(0)
                    else:
                        ks = t.from_numpy(k0).permute(1, 0, 2).unsqueeze(0)
                    vs = t.from_numpy(v0).permute(1, 0, 2).unsqueeze(0)
                    if sm_l:
                        kdst = t.from_numpy(kt_buf[:, :n, :, :d])
                        t.from_numpy(kt_buf[:, :n, :, d]).zero_()
                        if n < nk:
                            t.from_numpy(kt_buf[:, n:, :, :]).zero_()
                            t.from_numpy(kt_buf[:, n:, :, d]).fill_(1.0)
                    else:
                        kdst = t.from_numpy(kt_buf[:, :n])
                        if n < nk:
                            t.from_numpy(kt_buf[:, n:]).zero_()
                    kdst.copy_(ks)
                    vdst = t.from_numpy(v_buf[:, :n])
                    vdst.copy_(vs)
                    if n < nk:
                        t.from_numpy(v_buf[:, n:]).zero_()
                    if mask_buf is not None:
                        if n < nk:
                            mask_buf[...] = 0.0
                            mask_buf[..., n:] = -1e30
                        else:
                            mask_buf[...] = 0.0
                    kv_fused = True
                except Exception:  # noqa: BLE001
                    kv_fused = False
                if not kv_fused:
                    if k_orient == 0:
                        k_tm = k.transpose(0, 3, 1, 2)      # (1, n, h, d)
                    else:
                        k_tm = np.swapaxes(k, 1, 2)         # (1, n, h, d)
                    v_tm = np.swapaxes(v, 1, 2)             # (1, n, h, d)
                    if not k_tm.flags["C_CONTIGUOUS"]:
                        k_tm = np.ascontiguousarray(k_tm)
                    if not v_tm.flags["C_CONTIGUOUS"]:
                        v_tm = np.ascontiguousarray(v_tm)
                    if sm_l:
                        # Q/K 多 1 维承载补零 key 掩码：Q 尾维恒为 -BIG；K 真实行
                        # 尾维 0、补零行尾维 1，使补零 score=-BIG 而真实 score 不变。
                        # Z41-19：目标切片尾维步长为 d+1，numpy 赋值/乘法会退化成
                        # 逐元素跨步循环；大块统一走 torch copy_/mul（保留精确位）。
                        if f16_attn and k.dtype != np.float16:
                            self._write_f32_to_f16(kt_buf[:, :n, :, :d], k_tm[:, :n])
                        else:
                            _fast_copy(kt_buf[:, :n, :, :d], k_tm[:, :n])
                        kt_buf[:, :n, :, d].fill(0.0)
                        if n < nk:
                            kt_buf[:, n:, :, :].fill(0.0)
                            kt_buf[:, n:, :, d].fill(1.0)
                    else:
                        _fast_copy(kt_buf[:, :n], k_tm[:, :n])
                        if n < nk:
                            kt_buf[:, n:].fill(0.0)
                    if f16_attn and v.dtype != np.float16:
                        self._write_f32_to_f16(v_buf[:, :n], v_tm[:, :n])
                    else:
                        _fast_copy(v_buf[:, :n], v_tm[:, :n])
                    if mask_buf is not None:
                        if n < nk:
                            v_buf[:, n:].fill(0.0)
                            mask_buf[...] = 0.0
                            mask_buf[..., n:] = -1e30
                        else:
                            mask_buf[...] = 0.0
                    elif n < nk:
                        v_buf[:, n:].fill(0.0)
                if wk is not None:
                    self._flash_kv_cache[kind] = (
                        fgraph, wk, wv, n, h, d)
            if sm_l:
                qbuf[..., d] = (np.float16(-1e4) if f16_attn
                                 else np.float32(-1e4))
            pref = ("q", "k", "v") if sm_l else ("q", "k", "v", "mask")
            out_tm = (_alloc_f16((1, m, h, d))
                      if f16_chain else _alloc_f32((1, m, h, d)))
            fb_state = None
            fb_kind = plan.get("fallback_kind") if sm_l else None
            attn_all_finite = True
            f16_out_fused_all = True
            f16_attn_lib = _get_fastcast() if (
                f16_chain and self._exec_bf16_round) else None
            for m0 in range(0, npu_m, mq):
                mm = min(mq, npu_m - m0)
                if sm_l:
                    src_q = q[0, :, m0:m0 + mm, :]
                    if f16_attn:
                        qdst = qbuf[:, :mm, :d]
                        done_q = False
                        lib = _get_fastcast()
                        if (lib is not None and src_q.ndim == 3
                                and qbuf.dtype == np.float16
                                and src_q.strides[2] == src_q.itemsize
                                and src_q.strides[0] >= 0
                                and src_q.strides[1] >= 0
                                and qdst.strides[2] == 2
                                and src_q.dtype in (np.float32, np.float16)):
                            try:
                                if src_q.dtype == np.float32:
                                    lib.fast_scale_f32_to_f16_3d(
                                        qdst.ctypes.data, src_q.ctypes.data,
                                        h, mm, d,
                                        qdst.strides[0] // 2,
                                        qdst.strides[1] // 2,
                                        src_q.strides[0] // 4,
                                        src_q.strides[1] // 4,
                                        float(np.float32(sc)))
                                else:
                                    lib.fast_scale_f16_to_f16_3d(
                                        qdst.ctypes.data, src_q.ctypes.data,
                                        h, mm, d,
                                        qdst.strides[0] // 2,
                                        qdst.strides[1] // 2,
                                        src_q.strides[0] // 2,
                                        src_q.strides[1] // 2,
                                        float(np.float32(sc)))
                                done_q = True
                            except Exception:  # noqa: BLE001
                                done_q = False
                        if not done_q:
                            try:
                                t = _torch_mod()
                                src_t = t.from_numpy(src_q)
                                if src_q.dtype == np.float16:
                                    st = (src_t.to(t.float32).mul(
                                        float(np.float32(sc))).to(t.float16)
                                        if sc != 1.0 else src_t)
                                    t.from_numpy(qdst).copy_(st)
                                elif sc != 1.0:
                                    qcache = self.__dict__.get("_flash_q_f32_tmp")
                                    if qcache is None:
                                        self._flash_q_f32_tmp = qcache = {}
                                    key = (h, mq, d)
                                    qnp = qcache.get(key)
                                    if qnp is None:
                                        qnp = np.empty((h, mq, d), dtype=np.float32)
                                        qcache[key] = qnp
                                    qt = t.from_numpy(qnp[:, :mm, :])
                                    t.mul(src_t, float(np.float32(sc)), out=qt)
                                    t.from_numpy(qdst).copy_(qt)
                                else:
                                    t.from_numpy(qdst).copy_(src_t)
                            except Exception:  # noqa: BLE001
                                if src_q.dtype == np.float16:
                                    if sc != 1.0:
                                        qdst[...] = (src_q.astype(np.float32)
                                                     * np.float32(sc)).astype(np.float16)
                                    else:
                                        qdst[...] = src_q
                                elif sc != 1.0:
                                    qdst[...] = np.multiply(src_q, np.float32(sc))
                                else:
                                    qdst[...] = src_q
                        if mm < mq:
                            qbuf[:, mm:, :d].fill(0.0)
                    elif mm == mq:
                        if sc != 1.0:
                            _fast_copy_scale(qbuf[:, :, :d], src_q, sc)
                        else:
                            _fast_copy(qbuf[:, :, :d], src_q)
                    else:
                        _fast_copy(qbuf[:, :mm, :d], src_q)
                        qbuf[:, mm:, :d] = 0.0
                        if sc != 1.0:
                            try:
                                t = _torch_mod()
                                t.mul(t.from_numpy(qbuf[:, :mm, :d]),
                                      float(np.float32(sc)),
                                      out=t.from_numpy(qbuf[:, :mm, :d]))
                            except Exception:  # noqa: BLE001
                                qbuf[:, :mm, :d] *= np.float32(sc)
                elif mm == mq:
                    if sc != 1.0:
                        # 复制 Q 与乘注意力缩放合并成单趟 f32 乘法，省一遍 qbuf 读写。
                        src = q[0, :, m0:m0 + mq, :]
                        try:
                            t = _torch_mod()
                            t.mul(t.from_numpy(src), float(np.float32(sc)),
                                  out=t.from_numpy(qbuf))
                        except Exception:  # noqa: BLE001
                            np.multiply(src, np.float32(sc), out=qbuf)
                    else:
                        _fast_copy(qbuf, q[0, :, m0:m0 + mq, :])
                else:
                    qbuf[:, :mm, :] = q[0, :, m0:m0 + mm, :]
                    qbuf[:, mm:, :] = 0.0
                    if sc != 1.0:
                        qbuf *= np.float32(sc)
                if sm_l:
                    y = self._call(kind, _prefilled=pref)
                    ya = np.asarray(y) if f16_attn else np.asarray(y, np.float32)
                    if ya.shape != (1, mq, h, d):
                        raise UnsupportedOpError(
                            f"maskless 注意力内核 {kind} 输出形状不支持：{ya.shape}")
                    if f16_attn:
                        # 非有限护栏：在每个 query tile 的 f16 输出上检查（只扫
                        # 2B/元素，避免整次结束后重扫 f32 大缓冲）；命中后整次
                        # 回退 masked f32 重算，保持任意形状通用。
                        if attn_all_finite and not _all_finite_fast(ya[0, :mm]):
                            attn_all_finite = False
                        if f16_chain:
                            dst_tile = out_tm[0, m0:m0 + mm]
                            src_tile = ya[0, :mm]
                            did = False
                            if (f16_attn_lib is not None
                                    and dst_tile.flags["C_CONTIGUOUS"]
                                    and src_tile.flags["C_CONTIGUOUS"]
                                    and dst_tile.dtype == np.float16
                                    and src_tile.dtype == np.float16):
                                try:
                                    f16_attn_lib.fast_copy_f16_bf16_round(
                                        dst_tile.ctypes.data,
                                        src_tile.ctypes.data,
                                        int(dst_tile.size))
                                    did = True
                                except Exception:  # noqa: BLE001
                                    did = False
                            if not did:
                                dst_tile[...] = src_tile
                                f16_out_fused_all = False
                        else:
                            self._emit_f16_to_f32(out_tm[0, m0:m0 + mm],
                                                  ya[0, :mm])
                    elif _all_finite_fast(ya[0, :mm]):
                        self._emit_f32_to_f32(out_tm[0, m0:m0 + mm],
                                              ya[0, :mm])
                    else:
                        # 数值护栏：真实 key logits 极负时补零 key 的 exp(0)=1
                        # 会压过真实权重，l 极小/非有限；该 tile 回退带 mask 内核。
                        if fb_kind is None:
                            raise UnsupportedOpError(
                                f"maskless 注意力输出非有限且无回退内核：{kind}")
                        if f16_attn or int(plan.get("fallback_mq", mq)) != mq:
                            # 大 tile / f16 与回退 masked 内核的 tile 宽度可能
                            # 不同；整次退回 masked f32 路径重算，避免宿主
                            # 逐 tile 跨宽度拼接，保持任意形状通用。
                            fb_mq = int(plan.get("fallback_mq", mq))
                            fb_plan = dict(plan, kind=fb_kind, mq=fb_mq,
                                           sm_l=False, sm_l16=False)
                            fb_plan.pop("fallback_kind", None)
                            fb_plan.pop("fallback_mq", None)
                            return self._exec_flash_attention(fb_plan, vals)
                        if fb_state is None:
                            fg, _ = self._kernel_graph(fb_kind, 0)
                            fb_q = fg.input_array("q")
                            fb_k = fg.input_array("k")
                            fb_v = fg.input_array("v")
                            fb_m = fg.input_array("mask")
                            if (tuple(fb_q.shape) != (h, mq, d)
                                    or tuple(fb_k.shape) != (1, nk, h, d)
                                    or tuple(fb_v.shape) != (1, nk, h, d)
                                    or int(fb_m.size) != nk):
                                raise UnsupportedOpError(
                                    f"maskless 回退内核 {fb_kind} 端口形状不匹配")
                            if k_tm is None:
                                if k_orient == 0:
                                    k_tm = k.transpose(0, 3, 1, 2)
                                else:
                                    k_tm = np.swapaxes(k, 1, 2)
                                v_tm = np.swapaxes(v, 1, 2)
                                if not k_tm.flags["C_CONTIGUOUS"]:
                                    k_tm = np.ascontiguousarray(k_tm)
                                if not v_tm.flags["C_CONTIGUOUS"]:
                                    v_tm = np.ascontiguousarray(v_tm)
                            _fast_copy(fb_k[:, :n], k_tm[:, :n])
                            _fast_copy(fb_v[:, :n], v_tm[:, :n])
                            if n < nk:
                                fb_k[:, n:].fill(0.0)
                                fb_v[:, n:].fill(0.0)
                                fb_m[...] = 0.0
                                fb_m[..., n:] = -1e30
                            else:
                                fb_m[...] = 0.0
                            fb_state = (fg, fb_q)
                        fg, fb_q = fb_state
                        if mm == mq:
                            if sc != 1.0:
                                src = q[0, :, m0:m0 + mq, :]
                                try:
                                    t = _torch_mod()
                                    t.mul(t.from_numpy(src), float(np.float32(sc)),
                                          out=t.from_numpy(fb_q))
                                except Exception:  # noqa: BLE001
                                    np.multiply(src, np.float32(sc), out=fb_q)
                            else:
                                _fast_copy(fb_q, q[0, :, m0:m0 + mq, :])
                        else:
                            fb_q[:, :mm, :] = q[0, :, m0:m0 + mm, :]
                            fb_q[:, mm:, :] = 0.0
                            if sc != 1.0:
                                fb_q *= np.float32(sc)
                        yf = self._call(fb_kind, _prefilled=("q", "k", "v", "mask"))
                        yfa = np.asarray(yf, np.float32)
                        self._emit_f32_to_f32(out_tm[0, m0:m0 + mm], yfa[0, :mm])
                else:
                    y = self._call(kind, _prefilled=pref)
                    ya = np.asarray(y, np.float32)
                    self._emit_f32_to_f32(out_tm[0, m0:m0 + mm], ya[0, :mm])
            if sm_l and f16_attn and not attn_all_finite:
                if fb_kind is None:
                    raise UnsupportedOpError(
                        f"maskless 注意力输出非有限且无回退内核：{kind}")
                fb_mq = int(plan.get("fallback_mq", mq))
                fb_plan = dict(plan, kind=fb_kind, mq=fb_mq,
                               sm_l=False, sm_l16=False)
                fb_plan.pop("fallback_kind", None)
                fb_plan.pop("fallback_mq", None)
                return self._exec_flash_attention(fb_plan, vals)
            if split_attn:
                g_res = self._gpu_flash_attention_finish(split_pending)
                if (g_res is None
                        or tuple(g_res.shape) != (1, h, m - split_rows, d)):
                    return self._exec_flash_attention(
                        dict(plan, _gpu_disable=True), vals)
                g_tm = np.swapaxes(g_res, 1, 2)[0]
                if not g_tm.flags["C_CONTIGUOUS"]:
                    g_tm = np.ascontiguousarray(g_tm)
                _fast_copy(out_tm[0, split_rows:m], g_tm)
            # 返回 head-major 逻辑视图；底层仍是连续 token-major，舍入与下游
            # 转置都可在原布局上完成（execute 对非连续结果做保布局舍入）。
            res = np.swapaxes(out_tm, 1, 2)
            if self._exec_bf16_round:
                if f16_chain:
                    if not (f16_out_fused_all and f16_attn_lib is not None):
                        lib = _get_fastcast()
                        done = False
                        if lib is not None:
                            try:
                                lib.fast_f16_bf16_round_inplace(
                                    out_tm.ctypes.data, int(out_tm.size))
                                done = True
                            except Exception:  # noqa: BLE001
                                done = False
                        if not done:
                            out_tm[...] = _bf16_round_f32(
                                out_tm.astype(np.float32), inplace=False).astype(np.float16)
                    self._mark_bf16_done(out_tm)
                self._mark_bf16_done(res)
            return res
        if not q.flags["C_CONTIGUOUS"]:
            q = _fast_ascontiguous(q)
        if not k.flags["C_CONTIGUOUS"]:
            k = _fast_ascontiguous(k)
        if not v.flags["C_CONTIGUOUS"]:
            v = _fast_ascontiguous(v)
        out_full = _alloc_f32(out_shape)
        tiles, n = self._flash_key_tiles(k, v, nk, h, d)
        if not tiles:
            raise UnsupportedOpError("Flash 注意力 key 长度为 0")
        for m0 in range(0, m, mq):
            mm = min(mq, m - m0)
            if mm == mq:
                _fast_copy(qbuf, q[0, :, m0:m0 + mq, :])
            else:
                qbuf[:, :mm, :] = q[0, :, m0:m0 + mm, :]
                qbuf[:, mm:, :] = 0.0
            if sc != 1.0:
                qbuf *= np.float32(sc)
            o_run = None
            m_run = None
            l_run = None
            for kt_t, v_t, mask in tiles:
                ys = self._call_multi(
                    kind, _static=("kt", "v", "mask"), _prefilled=("q",),
                    kt=kt_t, v=v_t, mask=mask)
                acc_t, m_t, l_t = ys[0], ys[1], ys[2]
                if o_run is None:
                    o_run = acc_t.copy()
                    m_run = m_t.copy()
                    l_run = l_t.copy()
                else:
                    m_new = np.maximum(m_run, m_t)
                    a = np.exp(m_run - m_new)
                    b = np.exp(m_t - m_new)
                    l_run = a * l_run + b * l_t
                    o_run = a * o_run + b * acc_t
                    m_run = m_new
            out = o_run / l_run
            out_full[0, :, m0:m0 + mm, :] = out[:, :mm, :]
        return out_full

    def _flash_attn_match(self, graph, ops, producer_idx, consumers_ops,
                          out_names, vals, fuse_idxs, anchor, score_name,
                          scale_name, v_name, y_name, skip_idx):
        """尝试把自注意力长 key 链（QK MatMul + 缩放 Mul + 整条 softmax 链
        + PV MatMul + Div）折叠为 Flash-style tiled 融合内核计划。"""
        opts = getattr(self, "_flash_attn_opts", None)
        if not opts:
            return None
        qk_pi = producer_idx.get(score_name, -1)
        if (qk_pi < 0 or qk_pi >= anchor or qk_pi in skip_idx
                or qk_pi in fuse_idxs):
            return None
        qk_op = ops[qk_pi]
        if (getattr(qk_op, "type", None) != "MatMul"
                or len(qk_op.inputs) != 2 or len(qk_op.outputs) != 1
                or qk_op.outputs[0] != score_name
                or score_name in out_names):
            return None
        cons = set(consumers_ops.get(score_name, ()))
        if not cons or not cons <= (set(fuse_idxs) | {anchor}):
            return None
        q_name, k_name = qk_op.inputs
        try:
            qs = tuple(int(v) for v in graph.shape_of(q_name))
            ks = tuple(int(v) for v in graph.shape_of(k_name))
            vs = tuple(int(v) for v in graph.shape_of(v_name))
            ys = tuple(int(v) for v in graph.shape_of(y_name))
        except Exception:  # noqa: BLE001
            return None
        if (len(qs) != 4 or qs[0] != 1 or len(ks) != 4 or ks[0] != 1
                or len(vs) != 4 or vs[0] != 1):
            return None
        h, m, d = qs[1], qs[2], qs[3]
        if h <= 0 or m <= 0 or d <= 0:
            return None
        if vs[1] != h or vs[3] != d:
            return None
        n = vs[2]
        if n <= 0 or ys != (1, h, m, d):
            return None
        kt_layout = (ks[1] == h and ks[2] == d and ks[3] == n)
        k_layout = (ks[1] == h and ks[2] == n and ks[3] == d)
        if not (kt_layout or k_layout):
            return None
        # Z41-6：优先选 Softmax 原语单 tile 内核（覆盖 n <= nk 的任意长度，
        # 包括 cross attention 的短 context）；更长序列回退 online Flash 分解。
        # Z41-18：同一 nk 档若有无 mask+l 变体（flash_attn_sml_*），优先选它；
        # 保留同档带 mask 内核作为 l 异常时的数值回退路径。
        sm_sel = None
        sm_l = False
        sm_l16 = False
        sm_l_fb = None
        sm_by_nk = (getattr(self, "_flash_sm_opts", None) or {}).get((h, d))
        sml_by_nk = (getattr(self, "_flash_sm_l_opts", None) or {}).get((h, d))
        sml16_by_nk = (getattr(self, "_flash_sm_l16_opts", None) or {}).get((h, d))
        if sm_by_nk:
            fits = [(nk0, sm_by_nk[nk0]) for nk0 in sm_by_nk if n <= nk0]
            if fits:
                nk0, (kind0, mq0) = min(fits, key=lambda t: t[0])
                lopt = None
                if sml_by_nk and sml_by_nk.get(nk0) is not None:
                    lopt = sml_by_nk[nk0]
                if lopt:
                    # Z41-21/25：同 (heads,d,nk) 可同时存在 f32 与 f16 多个
                    # query tile 档位。按「补齐后总计算行数最少」统一择优，
                    # 平手优先 f16（同 tile 宽度下实测 f16 内核更快）；任意 m
                    # 自动按所选 tile 分块，不枚举分辨率。
                    def _pick_tile(cands):
                        return min(cands, key=lambda km: (
                            (m + km[1] - 1) // km[1] * km[1], -km[1]))

                    fkind, fmq = _pick_tile(lopt)
                    l16 = (sml16_by_nk.get(nk0)
                           if sml16_by_nk is not None else None)
                    if l16:
                        k16, mq16 = _pick_tile(l16)
                        fpad = (m + fmq - 1) // fmq * fmq
                        pad16 = (m + mq16 - 1) // mq16 * mq16
                        if pad16 <= fpad:
                            lkind, lmq = k16, mq16
                            sm_l16 = True
                        else:
                            lkind, lmq = fkind, fmq
                    else:
                        lkind, lmq = fkind, fmq
                    sm_sel = (lkind, lmq, nk0)
                    sm_l = True
                    sm_l_fb = (kind0, mq0)
                else:
                    sm_sel = (kind0, mq0, nk0)
        if sm_sel is None:
            # 短 key 且无 Softmax 融合档时保持现有逐算子/融合链。
            if n < 512:
                return None
            opt = opts.get((h, d))
            if opt is None:
                return None
            kind, mq, nk = opt
            use_sm = False
        else:
            kind, mq, nk = sm_sel
            use_sm = True
        if scale_name is not None:
            if scale_name not in vals:
                return None
            try:
                if np.asarray(vals[scale_name]).size != 1:
                    return None
            except Exception:  # noqa: BLE001
                return None
        plan = {
            "kind": kind, "heads": h, "mq": mq, "nk": nk, "sm": use_sm,
            "sm_l": sm_l, "sm_l16": sm_l16,
            "q": q_name, "kt": k_name, "v": v_name,
            "scale_name": scale_name, "out_name": y_name,
            "out_shape": ys,
        }
        if sm_l and sm_l_fb is not None:
            plan["fallback_kind"], plan["fallback_mq"] = sm_l_fb
        return plan

    def warmup(self):
        """加载全部内核 blob（只加载，不执行）。"""
        for kind in self._by_kind:
            self._kernel_graph(kind)
        return self.stats()

    def stats(self) -> dict:
        d = dict(self._stats)
        d["per_kind"] = dict(d["per_kind"])
        d["kernel_dir"] = str(self.kernel_dir)
        return d

    def close(self):
        for graph, _ in self._graphs.values():
            try:
                graph.close()
            except Exception:  # noqa: BLE001
                pass
        self._graphs.clear()
        self._graph_dep.clear()
        self._graph_pinned.clear()
        self._flash_kv_cache.clear()
        for ent in list(self._gpu_weight_cache.values()):
            try:
                ent[2] = None
                ent[3] = None
            except Exception:  # noqa: BLE001
                pass
        self._gpu_weight_cache.clear()

    # ------------------------------------------------------------ 可选 iGPU 异构卸载
    def _gpu_offload_ready(self) -> bool:
        """返回是否启用/可用 XPU 异构卸载；环境变量显式开启才生效。"""
        st = self._gpu_offload_state
        if st is not None:
            return bool(st)
        env = os.environ.get("NPUX_ZERO_GPU_OFFLOAD", "0").strip().lower()
        _all = env in ("1", "true", "yes", "on", "all")
        _valid = {"all", "attn", "attnmid", "qkv", "ffn", "gemm", "linear",
                  "conv", "split", "splitall", "splitffn", "splitqkv",
                  "splitgemm", "splitattn", "splitconv"}
        _parts = [p for p in env.split("_") if p]
        ok = _all or (bool(_parts) and all(p in _valid for p in _parts))
        self._gpu_offload_mode = "all" if _all else env
        if ok:
            try:
                t = _torch_mod()
                if not (hasattr(t, "xpu") and t.xpu.is_available()):
                    ok = False
                else:
                    t.xpu.set_device(0)
                    self._gpu_device = t.device("xpu")
            except Exception:  # noqa: BLE001
                ok = False
        self._gpu_offload_state = bool(ok)
        return bool(ok)

    def _gpu_part_enabled(self, part: str) -> bool:
        """按 NPUX_ZERO_GPU_OFFLOAD 模式判断某一类算子是否走 iGPU。"""
        if not self._gpu_offload_ready():
            return False
        mode = getattr(self, "_gpu_offload_mode", "all") or "all"
        parts = mode.split("_")
        if part.startswith("sp"):
            sub = part[2:]
            if sub == "ffn":
                return ("split" in parts or "splitall" in parts
                        or "splitffn" in parts)
            # split/splitall 只收敛到有净收益的 FFN+注意力行拆分；
            # QKV/GEMM 行拆分需显式指定 splitqkv/splitgemm。
            return ("split" + sub) in parts
        if mode == "all":
            return True
        if part == "attn":
            if any(t in parts for t in
                   ("attn", "attnmid", "split", "splitall", "splitattn")):
                return True
        if part == "conv":
            if any(t in parts for t in
                   ("conv", "splitconv", "split", "splitall")):
                return True
        return part in parts

    def _gpu_offload_fail(self, exc: Exception) -> None:
        """XPU 路径异常时一次性告警并整体回退纯 NPU，避免半途结果污染。"""
        if not self._gpu_offload_warned:
            self._gpu_offload_warned = True
            warnings.warn(
                f"Z42 iGPU 卸载不可用，回退纯 NPU：{type(exc).__name__}: {exc}",
                RuntimeWarning)
        self._gpu_offload_state = False

    def _gpu_weight(self, name, raw_hosts, builder):
        """按宿主张量指针集合缓存 XPU f16 权重；换权重或多层复用自动区分。

        不同 block 的局部 call_id 会重复，因此不能用 (name, call_id) 做全局键；
        以宿主张量数据指针集合为键，并持有宿主引用防止指针复用。
        """
        raws = [np.asarray(r) for r in raw_hosts]
        ptrs = tuple(int(r.__array_interface__["data"][0]) for r in raws)
        key = (name,) + ptrs
        ent = self._gpu_weight_cache.get(key)
        if ent is not None and len(ent[0]) == len(raws) and all(
                a is b for a, b in zip(ent[0], raws)):
            return ent[1]
        t = _torch_mod(); dev = self._gpu_device
        built = builder(t, raws, dev)
        if not isinstance(built, tuple):
            built = (built,)
        if len(self._gpu_weight_cache) >= 800:
            self._gpu_weight_cache.clear()
        self._gpu_weight_cache[key] = (raws, built)
        return built

    def _f16_chain_qkv(self, n: int) -> bool:
        """与 NPU 融合 LN+QKV 保持同一 f16 链判定口径。"""
        if os.environ.get("NPUX_NO_F16_CHAIN"):
            return False
        for h0, d0 in (getattr(self, "_flash_sm_l16_opts", None) or {}):
            if int(h0) * int(d0) == int(n):
                return True
        return False

    def _gpu_ln_qkv_f16(self, plan, vals, row_slice=None, defer=False):
        """LN+QKV 三路线性在 XPU 上执行；f16 链下直接返回 BF16-RNE f16。"""
        t = _torch_mod(); dev = self._gpu_device
        f16 = t.float16
        rows = int(np.prod(plan["in_shape"][:-1]))
        c = int(plan["c"]); n = int(plan["n"])
        xr = vals[plan["x"]]
        x_is16 = isinstance(xr, np.ndarray) and xr.dtype == np.float16
        if x_is16:
            x2 = xr if xr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(xr)
        else:
            x = _f32(xr)
            if not x.flags["C_CONTIGUOUS"]:
                x = np.ascontiguousarray(x, dtype=np.float32)
            x2 = x
        x2 = x2.reshape(rows, c)
        if row_slice is not None:
            r0s, r1s = int(row_slice[0]), int(row_slice[1])
            x2 = np.ascontiguousarray(x2[r0s:r1s])
            rows = r1s - r0s
        ln_s = _f32(vals[plan["ln_s"]]).reshape(c)
        ln_b = _f32(vals[plan["ln_b"]]).reshape(c)
        raws = [vals[gm["w"]] for gm in plan["gemms"]]
        braws = [vals[gm["b"]] for gm in plan["gemms"] if gm["b"] is not None]
        lay_key = id(np.asarray(raws[0]))
        # GPU 线性权重布局 (out, in) = (3n, c)，偏置 f16 (3n,)。
        def build(torch, raws_, dev_):
            ws = []
            bs = []
            for ti, gm in enumerate(plan["gemms"]):
                w_c = np.swapaxes(np.asarray(raws_[ti]), -2, -1)
                if tuple(w_c.shape) != (c, n):
                    raise UnsupportedOpError(
                        f"LN+QKV GPU 权重形状不支持：{w_c.shape} vs {(c, n)}")
                ws.append(np.ascontiguousarray(w_c.T, dtype=np.float16))
                bias = None if gm["b"] is None else vals[gm["b"]]
                bb = self._bias_vec16(
                    ("ln_qkv_b16_gpu", lay_key, ti), bias, n)
                bs.append(np.ascontiguousarray(bb.reshape(-1), dtype=np.float16))
            wcat = torch.from_numpy(
                np.ascontiguousarray(np.concatenate(ws, axis=0))).to(dev_)
            bcat = torch.from_numpy(
                np.ascontiguousarray(np.concatenate(bs, axis=0))).to(dev_)
            return wcat, bcat
        W, B = self._gpu_weight("ln_qkv", list(raws) + list(braws), build)
        xg = t.from_numpy(x2).to(dev)
        if not x_is16:
            xn_in = xg
        else:
            xn_in = xg.to(t.float32)
        ls = t.from_numpy(np.ascontiguousarray(ln_s)).to(dev)
        lb = t.from_numpy(np.ascontiguousarray(ln_b)).to(dev)
        mean = xn_in.mean(-1, keepdim=True)
        var = xn_in.var(-1, unbiased=False, keepdim=True)
        xn = (xn_in - mean) * t.rsqrt(var + 1e-5) * ls + lb
        xh = xn.to(f16)
        y = t.nn.functional.linear(xh, W, B)
        if defer:
            return y
        f16_chain = self._f16_chain_qkv(n)
        lib = _get_fastcast() if (f16_chain and self._exec_bf16_round) else None
        if f16_chain:
            outs = []
            parts = y.split(n, dim=1)
            for ti, gm in enumerate(plan["gemms"]):
                yh = np.ascontiguousarray(
                    parts[ti].contiguous().cpu().numpy(), dtype=np.float16)
                if not _all_finite_fast(yh):
                    return None
                arr = yh.reshape(tuple(gm["out_shape"]))
                if lib is not None:
                    lib.fast_f16_bf16_round_inplace(
                        arr.ctypes.data, int(arr.size))
                outs.append(arr)
        else:
            yh = np.asarray(y.cpu().numpy(), dtype=np.float16)
            if not _all_finite_fast(yh):
                return None
            outs = [_alloc_f32((rows, n)) for _ in plan["gemms"]]
            for ti in range(3):
                self._emit_f16_to_f32(
                    outs[ti], yh[:, ti * n:(ti + 1) * n])
            outs = [outs[ti].reshape(tuple(gm["out_shape"]))
                    for ti, gm in enumerate(plan["gemms"])]
        if self._exec_bf16_round:
            self._mark_bf16_done(outs)
        return outs

    def _gpu_ln_gemm_f16(self, plan, vals, row_slice=None, defer=False):
        """LN+GEMM 在 XPU 上执行；f16 链下直接返回 BF16-RNE f16。"""
        t = _torch_mod(); dev = self._gpu_device
        f16 = t.float16
        rows = int(np.prod(plan["in_shape"][:-1]))
        c = int(plan["c"]); n = int(plan["n"])
        xr = vals[plan["x"]]
        x_is16 = isinstance(xr, np.ndarray) and xr.dtype == np.float16
        if x_is16:
            x2 = xr if xr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(xr)
        else:
            x = _f32(xr)
            if not x.flags["C_CONTIGUOUS"]:
                x = np.ascontiguousarray(x, dtype=np.float32)
            x2 = x
        x2 = x2.reshape(rows, c)
        if row_slice is not None:
            r0s, r1s = int(row_slice[0]), int(row_slice[1])
            x2 = np.ascontiguousarray(x2[r0s:r1s])
            rows = r1s - r0s
        ln_s = _f32(vals[plan["ln_s"]]).reshape(c)
        ln_b = _f32(vals[plan["ln_b"]]).reshape(c)
        raw_w = vals[plan["w"]]
        bname = plan.get("b")
        raw_b = None if bname is None else vals[bname]
        lay_key = id(np.asarray(raw_w))

        def build(torch, raws_, dev_):
            w_c = np.swapaxes(np.asarray(raws_[0]), -2, -1)
            if tuple(w_c.shape) != (c, n):
                raise UnsupportedOpError(
                    f"LN+GEMM GPU 权重形状不支持：{w_c.shape} vs {(c, n)}")
            wg = torch.from_numpy(
                np.ascontiguousarray(w_c.T, dtype=np.float16)).to(dev_)
            b_buf = self._bias_vec16(
                ("ln_gemm_b16_gpu", lay_key), raw_b, n)
            bg = torch.from_numpy(
                np.ascontiguousarray(b_buf.reshape(-1), dtype=np.float16)).to(dev_)
            return wg, bg
        raw_list = [raw_w] + ([raw_b] if raw_b is not None else [])
        W, B = self._gpu_weight("ln_gemm", raw_list, build)
        xg = t.from_numpy(x2).to(dev)
        xn_in = xg if not x_is16 else xg.to(t.float32)
        ls = t.from_numpy(np.ascontiguousarray(ln_s)).to(dev)
        lb = t.from_numpy(np.ascontiguousarray(ln_b)).to(dev)
        mean = xn_in.mean(-1, keepdim=True)
        var = xn_in.var(-1, unbiased=False, keepdim=True)
        xn = (xn_in - mean) * t.rsqrt(var + 1e-5) * ls + lb
        xh = xn.to(f16)
        y = t.nn.functional.linear(xh, W, B)
        if defer:
            return y
        yh = np.ascontiguousarray(y.cpu().numpy(), dtype=np.float16)
        if not _all_finite_fast(yh):
            return None
        f16_lib = _get_fastcast()
        f16_out = bool(self._exec_bf16_round and f16_lib is not None
                       and not os.environ.get("NPUX_NO_F16_CHAIN"))
        if f16_out:
            f16_lib.fast_f16_bf16_round_inplace(yh.ctypes.data, int(yh.size))
            res = yh.reshape(tuple(plan["out_shape"]))
        else:
            out = _alloc_f32((rows, n))
            self._emit_f16_to_f32(out, yh)
            res = out.reshape(tuple(plan["out_shape"]))
        if self._exec_bf16_round:
            self._mark_bf16_done(res)
        return res

    def _gpu_ln_ffn2_f16(self, plan, vals, kind16, row_slice=None, defer=False,
                         temp_weights=False):
        """LN+proj(2h)+GEGLU+down 在 XPU 上执行；f16 链下直接返回 f16。

        ``temp_weights=True`` 时权重仅本次调用驻留 XPU（按需从宿主持久 f16 拷贝），
        避免 60 个 mid 层每层约 39MB 的 GPU 权重缓存（~2.3GB）挤压系统内存/生图服务。
        """
        if plan.get("residual") is not None:
            return None
        t = _torch_mod(); dev = self._gpu_device
        f16 = t.float16
        rows = int(np.prod(plan["in_shape"][:-1]))
        c = int(plan["c"]); h = int(plan["h"])
        xr = vals[plan["x"]]
        x_is16 = isinstance(xr, np.ndarray) and xr.dtype == np.float16
        if x_is16:
            x2 = xr if xr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(xr)
        else:
            x = _f32(xr)
            if not x.flags["C_CONTIGUOUS"]:
                x = np.ascontiguousarray(x, dtype=np.float32)
            x2 = x
        x2 = x2.reshape(rows, c)
        if row_slice is not None:
            r0s, r1s = int(row_slice[0]), int(row_slice[1])
            x2 = np.ascontiguousarray(x2[r0s:r1s])
            rows = r1s - r0s
        ln_s = _f32(vals[plan["ln_s"]]).reshape(c)
        ln_b = _f32(vals[plan["ln_b"]]).reshape(c)
        raw_p = vals[plan["w_proj"]]
        raw_d = vals[plan["w_down"]]
        b_proj = plan.get("b_proj")
        b_down = plan.get("b_down")
        bp = None if b_proj is None else _f32(vals[b_proj]).reshape(-1)
        bd = None if b_down is None else _f32(vals[b_down]).reshape(-1)
        lay_key = id(np.asarray(raw_p))

        def build(torch, raws_, dev_):
            w_p = np.swapaxes(np.asarray(raws_[0]), -2, -1)
            if tuple(w_p.shape) != (c, 2 * h):
                raise UnsupportedOpError(
                    f"FFN2 GPU proj 权重形状不支持：{w_p.shape} vs {(c, 2 * h)}")
            w_d = np.swapaxes(np.asarray(raws_[1]), -2, -1)
            if tuple(w_d.shape) != (h, c):
                raise UnsupportedOpError(
                    f"FFN2 GPU down 权重形状不支持：{w_d.shape} vs {(h, c)}")
            wp_g = torch.from_numpy(
                np.ascontiguousarray(w_p.T, dtype=np.float16)).to(dev_)
            wd_g = torch.from_numpy(
                np.ascontiguousarray(w_d.T, dtype=np.float16)).to(dev_)
            bp_buf = self._bias_vec16(
                ("ln_ffn2_bp16_gpu", lay_key), bp, 2 * h)
            bd_buf = self._bias_vec16(
                ("ln_ffn2_bd16_gpu", lay_key), bd, c)
            bp_g = torch.from_numpy(
                np.ascontiguousarray(bp_buf.reshape(-1), dtype=np.float16)).to(dev_)
            bd_g = torch.from_numpy(
                np.ascontiguousarray(bd_buf.reshape(-1), dtype=np.float16)).to(dev_)
            return wp_g, wd_g, bp_g, bd_g
        raw_list = [raw_p, raw_d]
        if b_proj is not None:
            raw_list.append(vals[b_proj])
        if b_down is not None:
            raw_list.append(vals[b_down])
        if temp_weights:
            # 持久 f16 权重已在宿主常驻；按需 to(dev) 保持原步长（F 布局），
            # XPU linear 原生支持该布局，省掉 numpy 转置拷贝且不堆积 GPU 缓存。
            wp_arr = np.asarray(raw_p)
            wd_arr = np.asarray(raw_d)
            if tuple(wp_arr.shape) != (2 * h, c):
                raise UnsupportedOpError(
                    f"FFN2 GPU proj 权重形状不支持：{wp_arr.shape} vs {(2 * h, c)}")
            if tuple(wd_arr.shape) != (c, h):
                raise UnsupportedOpError(
                    f"FFN2 GPU down 权重形状不支持：{wd_arr.shape} vs {(c, h)}")

            def _to_gpu16(a):
                if a.dtype != np.float16 or any(s < 0 for s in a.strides):
                    a = np.ascontiguousarray(a, dtype=np.float16)
                return t.from_numpy(a).to(dev)

            wp_g = _to_gpu16(wp_arr)
            wd_g = _to_gpu16(wd_arr)
            bp_buf = self._bias_vec16(
                ("ln_ffn2_bp16_gpu", lay_key), bp, 2 * h)
            bd_buf = self._bias_vec16(
                ("ln_ffn2_bd16_gpu", lay_key), bd, c)
            bp_g = t.from_numpy(
                np.ascontiguousarray(bp_buf.reshape(-1),
                                     dtype=np.float16)).to(dev)
            bd_g = t.from_numpy(
                np.ascontiguousarray(bd_buf.reshape(-1),
                                     dtype=np.float16)).to(dev)
        else:
            wp_g, wd_g, bp_g, bd_g = self._gpu_weight(
                "ln_ffn2", raw_list, build)
        xg = t.from_numpy(x2).to(dev)
        xn_in = xg if not x_is16 else xg.to(t.float32)
        ls = t.from_numpy(np.ascontiguousarray(ln_s)).to(dev)
        lb = t.from_numpy(np.ascontiguousarray(ln_b)).to(dev)
        mean = xn_in.mean(-1, keepdim=True)
        var = xn_in.var(-1, unbiased=False, keepdim=True)
        xn = (xn_in - mean) * t.rsqrt(var + 1e-5) * ls + lb
        xh = xn.to(f16)
        proj = t.nn.functional.linear(xh, wp_g, bp_g)
        pv, pg = proj.chunk(2, dim=-1)
        act = t.nn.functional.gelu(pg) * pv
        y = t.nn.functional.linear(act, wd_g, bd_g)
        if defer:
            return y
        yh = np.ascontiguousarray(y.cpu().numpy(), dtype=np.float16)
        if not _all_finite_fast(yh):
            return None
        f16_lib = _get_fastcast()
        f16_out = (self._exec_bf16_round and f16_lib is not None
                   and not os.environ.get("NPUX_NO_F16_CHAIN"))
        if f16_out:
            if f16_lib is not None:
                f16_lib.fast_f16_bf16_round_inplace(
                    yh.ctypes.data, int(yh.size))
            res = yh.reshape(tuple(plan["out_shape"]))
        else:
            out = _alloc_f32((rows, c))
            self._emit_f16_to_f32(out, yh)
            res = out.reshape(tuple(plan["out_shape"]))
        if self._exec_bf16_round:
            self._mark_bf16_done(res)
        return res

    def _gpu_finish_f16_rows(self, y, rows, cols):
        """收取 XPU 延迟结果（行块），BF16-RNE 舍入后返回 host f16。"""
        yh = np.ascontiguousarray(y.cpu().numpy(), dtype=np.float16)
        if not _all_finite_fast(yh):
            return None
        if yh.size != int(rows) * int(cols):
            return None
        if self._exec_bf16_round:
            lib = _get_fastcast()
            if lib is not None:
                lib.fast_f16_bf16_round_inplace(
                    yh.ctypes.data, int(yh.size))
        return yh.reshape(int(rows), int(cols))

    def _gpu_finish_qkv_rows(self, y, plan, rows, n):
        """收取 XPU LN+QKV 合并 GEMM 结果并按 Q/K/V 三路拆成 host f16。"""
        yh = np.ascontiguousarray(y.cpu().numpy(), dtype=np.float16)
        if not _all_finite_fast(yh):
            return None
        if yh.shape != (int(rows), 3 * int(n)):
            return None
        lib = _get_fastcast() if self._exec_bf16_round else None
        outs = []
        for ti in range(len(plan["gemms"])):
            part = np.ascontiguousarray(
                yh[:, ti * n:(ti + 1) * n], dtype=np.float16)
            if lib is not None:
                lib.fast_f16_bf16_round_inplace(
                    part.ctypes.data, int(part.size))
            outs.append(part)
        return outs

    def _exec_ln_ffn2_split_f16(self, plan, vals, kind16):
        """Z43：FFN2 行块 NPU+GPU 并行拆分；GPU 先异步入队，NPU 同步算另一块。

        失败时返回 None 并由调用方整段回退纯 NPU（一次性关闭 offload）。
        """
        if (not self._exec_bf16_round
                or os.environ.get("NPUX_NO_F16_CHAIN")
                or plan.get("residual") is not None):
            return None
        f16_lib = _get_fastcast()
        if f16_lib is None:
            return None
        mt = int(plan["mt"])
        c = int(plan["c"]); h = int(plan["h"])
        rows = int(np.prod(plan["in_shape"][:-1]))
        alt_kind = kind16
        npu_mt = mt
        if rows > mt:
            # 大行数（hi FFN 8160 行）：NPU 算前 2 个 tile，其余行交给 GPU，
            # 使 NPU 与 GPU 两侧耗时更均衡。
            npu_rows = min(rows, mt * 2)
        elif rows > 1024:
            # 中段 FFN 2040 行：优先 m512 档，NPU 算 512 行、GPU 并行算其余
            # 1528 行；实测比 m1024 拆分快约 4ms/层（GPU 行数增加 512 但 NPU
            # 侧工作量减半，两块完成时间更均衡）。缺档时退回 m1024。
            alt_kind = f"layernorm_ffn2_m512_c{c}_h{h}_f16"
            if alt_kind in self._by_kind:
                npu_mt = 512
                npu_rows = 512
            else:
                alt_kind = f"layernorm_ffn2_m1024_c{c}_h{h}_f16"
                if alt_kind not in self._by_kind:
                    return None
                npu_mt = 1024
                npu_rows = 1024
        else:
            return None
        gpu_rows = rows - npu_rows
        if gpu_rows <= 0:
            return None
        xr = vals[plan["x"]]
        x_is_f16 = isinstance(xr, np.ndarray) and xr.dtype == np.float16
        xf = xr if x_is_f16 else _f32(xr)
        if not xf.flags["C_CONTIGUOUS"]:
            xf = np.ascontiguousarray(
                xf, dtype=np.float16 if x_is_f16 else np.float32)
        x2 = xf.reshape(rows, c)
        raw_p0 = np.asarray(vals[plan["w_proj"]])
        raw_d0 = np.asarray(vals[plan["w_down"]])
        # 单层权重 >16MiB（mid c1280 每层约39MB）时不常驻 GPU，避免 60 层
        # 堆出约2.3GB 权重缓存引发系统内存/页面文件抖动；小权重 hi 层仍缓存。
        temp_w = int(raw_p0.nbytes + raw_d0.nbytes) > 16 * 1024 * 1024
        try:
            yg = self._gpu_ln_ffn2_f16(
                plan, vals, kind16, row_slice=(npu_rows, rows), defer=True,
                temp_weights=temp_w)
        except Exception as exc:  # noqa: BLE001
            self._gpu_offload_fail(exc)
            return None
        try:
            ps = dict(plan)
            ps["in_shape"] = (npu_rows, c)
            ps["out_shape"] = (npu_rows, c)
            ps["mt"] = npu_mt
            vs = dict(vals)
            vs[plan["x"]] = np.ascontiguousarray(x2[:npu_rows])
            npu_res = self._exec_ln_ffn2_fused_f16(
                ps, vs, alt_kind, _split_guard=True)
            yhp = self._gpu_finish_f16_rows(yg, gpu_rows, c)
            if yhp is None or npu_res.dtype != np.float16:
                raise RuntimeError("GPU split FFN 输出无效")
            out = _alloc_f16((rows, c))
            out[:npu_rows] = npu_res.reshape(npu_rows, c)
            out[npu_rows:] = yhp
        except Exception as exc:  # noqa: BLE001
            self._gpu_offload_fail(exc)
            return None
        res = out.reshape(tuple(plan["out_shape"]))
        self._mark_bf16_done(res)
        return res

    def _exec_ln_qkv_split_f16(self, plan, vals, kind16):
        """Z43：c1280 中段 QKV 半行 NPU+GPU 并行拆分。"""
        if (not self._exec_bf16_round
                or os.environ.get("NPUX_NO_F16_CHAIN")):
            return None
        c = int(plan["c"]); n = int(plan["n"])
        rows = int(np.prod(plan["in_shape"][:-1]))
        if not (rows > 1024 and rows <= 2048):
            return None
        if not self._f16_chain_qkv(n):
            return None
        alt_kind = f"layernorm_qkv_m1024_k{c}_n{n}_f16"
        if alt_kind not in self._by_kind:
            return None
        # 存在 m1024 档但只对 c1280 启用（hi c640 GPU 三线性无并发收益）。
        if n != 1280:
            return None
        npu_rows = 1024
        gpu_rows = rows - npu_rows
        if gpu_rows <= 0:
            return None
        xr = vals[plan["x"]]
        x_is_f16 = isinstance(xr, np.ndarray) and xr.dtype == np.float16
        xf = xr if x_is_f16 else _f32(xr)
        if not xf.flags["C_CONTIGUOUS"]:
            xf = np.ascontiguousarray(
                xf, dtype=np.float16 if x_is_f16 else np.float32)
        x2 = xf.reshape(rows, c)
        try:
            yg = self._gpu_ln_qkv_f16(
                plan, vals, row_slice=(npu_rows, rows), defer=True)
        except Exception as exc:  # noqa: BLE001
            self._gpu_offload_fail(exc)
            return None
        try:
            gemms_sub = [dict(gm, out_shape=(npu_rows, n))
                         for gm in plan["gemms"]]
            ps = dict(plan)
            ps["mt"] = 1024
            ps["in_shape"] = (npu_rows, c)
            ps["gemms"] = gemms_sub
            vs = dict(vals)
            vs[plan["x"]] = np.ascontiguousarray(x2[:npu_rows])
            npu_outs = self._exec_ln_qkv_fused_f16(
                ps, vs, alt_kind, _split_guard=True)
            gpu_outs = self._gpu_finish_qkv_rows(yg, plan, gpu_rows, n)
            if gpu_outs is None or len(gpu_outs) != len(plan["gemms"]):
                raise RuntimeError("GPU split QKV 输出无效")
            outs = [_alloc_f16((rows, n)) for _ in plan["gemms"]]
            for ti, gm in enumerate(plan["gemms"]):
                npu_a = npu_outs[ti]
                if npu_a.shape != (npu_rows, n) or npu_a.dtype != np.float16:
                    raise RuntimeError("NPU split QKV 输出无效")
                outs[ti][:npu_rows] = npu_a
                outs[ti][npu_rows:] = gpu_outs[ti]
            res = [outs[ti].reshape(tuple(gm["out_shape"]))
                   for ti, gm in enumerate(plan["gemms"])]
        except Exception as exc:  # noqa: BLE001
            self._gpu_offload_fail(exc)
            return None
        self._mark_bf16_done(res)
        return res

    def _exec_ln_gemm_split_f16(self, plan, vals, kind16):
        """Z43：c1280 中段 LN+GEMM 半行 NPU+GPU 并行拆分。"""
        if (not self._exec_bf16_round
                or os.environ.get("NPUX_NO_F16_CHAIN")):
            return None
        c = int(plan["c"]); n = int(plan["n"])
        rows = int(np.prod(plan["in_shape"][:-1]))
        if not (rows > 1024 and rows <= 2048):
            return None
        alt_kind = f"layernorm_gemm_m1024_k{c}_n{n}_f16"
        if alt_kind not in self._by_kind:
            return None
        npu_rows = 1024
        gpu_rows = rows - npu_rows
        if gpu_rows <= 0:
            return None
        xr = vals[plan["x"]]
        x_is_f16 = isinstance(xr, np.ndarray) and xr.dtype == np.float16
        xf = xr if x_is_f16 else _f32(xr)
        if not xf.flags["C_CONTIGUOUS"]:
            xf = np.ascontiguousarray(
                xf, dtype=np.float16 if x_is_f16 else np.float32)
        x2 = xf.reshape(rows, c)
        try:
            yg = self._gpu_ln_gemm_f16(
                plan, vals, row_slice=(npu_rows, rows), defer=True)
        except Exception as exc:  # noqa: BLE001
            self._gpu_offload_fail(exc)
            return None
        try:
            ps = dict(plan)
            ps["mt"] = 1024
            ps["in_shape"] = (npu_rows, c)
            ps["out_shape"] = (npu_rows, n)
            vs = dict(vals)
            vs[plan["x"]] = np.ascontiguousarray(x2[:npu_rows])
            npu_res = self._exec_ln_gemm_fused_f16(
                ps, vs, alt_kind, _split_guard=True)
            yhp = self._gpu_finish_f16_rows(yg, gpu_rows, n)
            if yhp is None or npu_res.dtype != np.float16:
                raise RuntimeError("GPU split LN+GEMM 输出无效")
            out = _alloc_f16((rows, n))
            out[:npu_rows] = npu_res.reshape(npu_rows, n)
            out[npu_rows:] = yhp
        except Exception as exc:  # noqa: BLE001
            self._gpu_offload_fail(exc)
            return None
        res = out.reshape(tuple(plan["out_shape"]))
        self._mark_bf16_done(res)
        return res

    def _gpu_conv2d_f32(self, x: np.ndarray, w: np.ndarray,
                        bias: np.ndarray | None,
                        residual: np.ndarray | None,
                        strides: tuple[int, int], pads: tuple[int, int, int, int],
                        out_mode: str) -> np.ndarray | None:
        """Z43：普通 Conv2D（下采样/上采样/shortcut/conv_in/out）iGPU f32 路径。

        与 NPU 侧对应实现保持同一输出语义：
        - ``tiled_plain``：NPU tiled f16 普通卷积先落到 f16 输出，再按当前
          BF16 RNE 口径写回 f32；GPU 先以 f32 精确卷积，再做 f16→bf16→f32
          两步舍入，避免直接 f16 XMX 卷积累加误差（单层 cos≈0.99999）。
        - ``fallback``：NPU 非 tiled 路径（如 stride=2 下采样）转 f32 后走
          普通线性/矩阵乘，输出保持 f32；GPU 直接 f32 卷积，单层 cos≈0.999997。
        仅用于 NPU+GPU split 模式；失败由调用方回退纯 NPU。
        """
        try:
            t = _torch_mod()
            dev = self._gpu_device
            sh, sw = int(strides[0]), int(strides[1])
            pt, pl, pb, pr = (int(v) for v in pads)
            w_info = [w]
            wtmp = None

            def _build_w(torch, raws, dev_):
                return (torch.from_numpy(
                    np.ascontiguousarray(raws[0], dtype=np.float32)).to(dev_),)

            if int(w.size) * 4 <= 32 * 1024 * 1024:
                wg, = self._gpu_weight("plainconv_f32", w_info, _build_w)
            else:
                wg = t.from_numpy(
                    np.ascontiguousarray(w, dtype=np.float32)).to(dev)
                wtmp = wg
            xc = x if x.flags["C_CONTIGUOUS"] else np.ascontiguousarray(x)
            xg = t.from_numpy(xc).to(dev)
            if xg.dtype != t.float32:
                xg = xg.float()
            if bias is None:
                bg = None
            else:
                bb = np.ascontiguousarray(
                    np.asarray(bias, dtype=np.float32).reshape(-1))
                bg = t.from_numpy(bb).to(dev)
            if pt == pb and pl == pr:
                y = t.nn.functional.conv2d(
                    xg, wg, bg, stride=(sh, sw),
                    padding=(pt, pl))
            else:
                xp = t.nn.functional.pad(xg, (pl, pr, pt, pb))
                y = t.nn.functional.conv2d(
                    xp, wg, bg, stride=(sh, sw), padding=0)
            if residual is not None:
                r = residual
                if not r.flags["C_CONTIGUOUS"]:
                    r = np.ascontiguousarray(r)
                rg = t.from_numpy(r).to(dev)
                if rg.dtype != t.float32:
                    rg = rg.float()
                y = y + rg
            if out_mode == "tiled_plain":
                y = y.to(t.float16)
                if self._exec_bf16_round:
                    y = y.to(t.bfloat16).float()
                else:
                    y = y.float()
            yh = y.cpu().numpy()
            if not _all_finite_fast(yh):
                return None
            return yh
        except Exception as exc:  # noqa: BLE001
            self._gpu_offload_fail(exc)
            return None

    def _gpu_flash_attention(self, plan, vals, q, k, v, h, m, d, sc,
                             *, f16_out=False, row_slice=None, defer=False,
                             semantic_emul=False, emul_chunk=1024):
        """XPU 注意力（f16 直喂 + SDPA）；形状不满足/非有限时返回 None。

        ``row_slice=(r0,r1)`` + ``defer=True`` 用于 mid 自注意力 query 行拆分：
        只把 q 的 [r0,r1) 行发到 XPU 并入队，返回待收取句柄；调用方先并发跑
        NPU 的其余行，再经 ``_gpu_flash_attention_finish`` 收取。split* 模式下
        不允许整段 GPU 注意力（避免高分辨率 Softmax 精度漂移）。
        """
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return None
        if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
            return None
        if v.shape[1] != h or v.shape[3] != d:
            return None
        n = int(v.shape[2])
        if n <= 0 or m <= 0:
            return None
        mode = getattr(self, "_gpu_offload_mode", "all") or "all"
        mode_parts = mode.split("_")
        if row_slice is None and (
                "split" in mode_parts or "splitall" in mode_parts
                or "splitattn" in mode_parts):
            # split* 模式只做显式 query 行拆分，禁止整段 GPU 注意力。
            return None
        if row_slice is None and (mode != "all" and "attn" not in mode_parts
                                  and "attnmid" in mode_parts and n > 2048):
            # 长自注意力（如 1080 档 n=8160）保留 NPU f16 Softmax 语义；
            # mid/cross 注意力才走 GPU SDPA，避免概率次正规数 flush 差异累积。
            return None
        q_use = q
        if row_slice is not None:
            try:
                r0s, r1s = int(row_slice[0]), int(row_slice[1])
            except Exception:  # noqa: BLE001
                return None
            if not (0 <= r0s < r1s <= m):
                return None
            q_use = q[:, :, r0s:r1s, :]
            rows_sub = r1s - r0s
        else:
            rows_sub = m
        if k.shape[1] == h and k.shape[2] == d and k.shape[3] == n:
            k_ori = 0
        elif k.shape[1] == h and k.shape[2] == n and k.shape[3] == d:
            k_ori = 1
        else:
            return None
        if (q_use.shape[1] != h or q_use.shape[2] != rows_sub
                or q_use.shape[3] != d):
            return None
        try:
            t = _torch_mod(); dev = self._gpu_device
            f16 = t.float16

            def _to_dev3(a, kind):
                # 优先识别 token-major 底层内存，免去 host 转置拷贝；
                # 返回 (xpu_tensor, layout)，layout: 'tok' 为 (T,h,d)，
                # 'head' 为原始 head-major（q/v: (h,T,d)，k: (h,d,n)/(h,n,d)）。
                if kind in ("q", "v"):
                    if not a.flags["C_CONTIGUOUS"]:
                        tv = a.transpose(1, 0, 2)
                        if tv.flags["C_CONTIGUOUS"]:
                            return t.from_numpy(tv).to(dev), "tok"
                    ac = a if a.flags["C_CONTIGUOUS"] else np.ascontiguousarray(a)
                    return t.from_numpy(ac).to(dev), "head"
                if k_ori == 0:
                    if not a.flags["C_CONTIGUOUS"]:
                        tv = a.transpose(2, 0, 1)
                        if tv.flags["C_CONTIGUOUS"]:
                            return t.from_numpy(tv).to(dev), "tok"
                    ac = a if a.flags["C_CONTIGUOUS"] else np.ascontiguousarray(a)
                    return t.from_numpy(ac).to(dev), "head"
                if not a.flags["C_CONTIGUOUS"]:
                    tv = a.transpose(1, 0, 2)
                    if tv.flags["C_CONTIGUOUS"]:
                        return t.from_numpy(tv).to(dev), "tok"
                ac = a if a.flags["C_CONTIGUOUS"] else np.ascontiguousarray(a)
                return t.from_numpy(ac).to(dev), "head"

            qg, ql = _to_dev3(q_use[0], "q")
            if ql == "tok":
                qg = qg.permute(1, 0, 2).unsqueeze(0)
            else:
                qg = qg.unsqueeze(0)
            if not qg.is_contiguous():
                qg = qg.contiguous()
            if qg.dtype != f16 or sc != 1.0:
                if sc != 1.0:
                    qg = (qg.to(t.float32) * float(np.float32(sc))).to(f16)
                else:
                    qg = qg.to(f16)

            kg, kl = _to_dev3(k[0], "k")
            if kl == "tok":
                kg = kg.permute(1, 0, 2).unsqueeze(0)
            else:
                kg = kg.unsqueeze(0)
                if k_ori == 0:
                    kg = kg.permute(0, 1, 3, 2)
            if kg.dtype != f16:
                kg = kg.to(f16)
            if not kg.is_contiguous():
                kg = kg.contiguous()

            vg, vl = _to_dev3(v[0], "v")
            if vl == "tok":
                vg = vg.permute(1, 0, 2).unsqueeze(0)
            else:
                vg = vg.unsqueeze(0)
            if vg.dtype != f16:
                vg = vg.to(f16)
            if not vg.is_contiguous():
                vg = vg.contiguous()

            if semantic_emul:
                # 复刻 NPU f16 Flash 注意力语义：f16 QK^T → f16 Softmax →
                # 概率次正规数（<2^-14）flush 为 0 → f16 P@V。用于高分辨率
                # 自注意力的 query 行拆分，与 NPU 前缀并发但误差远小于
                # 直接 f16 SDPA（1080 档单 tile cos 0.999963 vs 0.990）。
                chunk = max(1, min(int(emul_chunk), rows_sub))
                min_norm = t.tensor(2.0 ** -14, dtype=f16, device=dev)
                outs = []
                kt = kg.transpose(-1, -2)
                for ci in range(0, rows_sub, chunk):
                    ce = min(rows_sub, ci + chunk)
                    s16 = t.matmul(qg[:, :, ci:ce, :], kt)
                    p16 = t.softmax(s16, dim=-1, dtype=f16)
                    p16.masked_fill_(p16 < min_norm, 0.0)
                    outs.append(t.matmul(p16, vg).to(f16))
                y = outs[0] if len(outs) == 1 else t.cat(outs, dim=2)
            else:
                y = t.nn.functional.scaled_dot_product_attention(
                    qg, kg, vg, scale=1.0)
            if defer:
                return {"y": y, "rows": rows_sub, "h": h, "d": d,
                        "f16_out": bool(f16_out)}
            yt = y[0].permute(1, 0, 2).contiguous()
            yh = yt.cpu().numpy()
            if not _all_finite_fast(yh):
                return None
            if f16_out:
                yh = np.ascontiguousarray(yh, dtype=np.float16)
                if self._exec_bf16_round:
                    lib = _get_fastcast()
                    if lib is not None:
                        lib.fast_f16_bf16_round_inplace(
                            yh.ctypes.data, int(yh.size))
                res = np.expand_dims(yh.transpose(1, 0, 2), 0)
            else:
                yh16 = np.asarray(yh, dtype=np.float16)
                out_tm = _alloc_f32((1, m, h, d))
                self._emit_f16_to_f32(out_tm[0], yh16)
                res = np.swapaxes(out_tm, 1, 2)
            want = tuple(plan.get("out_shape", res.shape))
            if tuple(res.shape) != want:
                return None
            if self._exec_bf16_round:
                self._mark_bf16_done(res)
            return res
        except Exception as exc:  # noqa: BLE001
            self._gpu_offload_fail(exc)
            return None

    def _gpu_flash_attention_finish(self, pend):
        """收取 `_gpu_flash_attention(..., defer=True)` 的行块结果（f16）。"""
        try:
            y = pend["y"]
            h = int(pend["h"]); rows = int(pend["rows"]); d = int(pend["d"])
            yt = y[0].permute(1, 0, 2).contiguous()
            yh = yt.cpu().numpy()
            if not _all_finite_fast(yh):
                return None
            if not pend.get("f16_out", False):
                yh16 = np.asarray(yh, dtype=np.float16)
                out_tm = _alloc_f32((1, rows, h, d))
                self._emit_f16_to_f32(out_tm[0], yh16)
                res = np.swapaxes(out_tm, 1, 2)
            else:
                yh = np.ascontiguousarray(yh, dtype=np.float16)
                if self._exec_bf16_round:
                    lib = _get_fastcast()
                    if lib is not None:
                        lib.fast_f16_bf16_round_inplace(
                            yh.ctypes.data, int(yh.size))
                # 与整段 GPU 路径同形：head-major 逻辑视图，底层 token-major 连续。
                res = np.expand_dims(yh.transpose(1, 0, 2), 0)
            if self._exec_bf16_round:
                self._mark_bf16_done(res)
            return res
        except Exception as exc:  # noqa: BLE001
            self._gpu_offload_fail(exc)
            return None

    def _scratch_buf(self, key, shape) -> np.ndarray:
        """复用分块输入缓冲，避免每次内核调用分配/清零整块 EVEC 缓冲。"""
        sc = getattr(self, "_elem_scratch", None)
        if sc is None:
            self._elem_scratch = sc = {}
        # 不同宽向量档（65536/1M/4M）共用同一逻辑 key 时必须各留一份缓冲，
        # 否则大/小张量交替会反复重分配 16MiB 级临时缓冲。
        skey = (key, tuple(shape))
        buf = sc.get(skey)
        if buf is None:
            buf = np.zeros(shape, np.float32)
            sc[skey] = buf
        return buf

    def _scratch_buf16(self, key, shape) -> np.ndarray:
        """Z41-5：f16 临时缓冲池（与 f32 scratch 分开，避免 dtype 混用）。"""
        sc = getattr(self, "_elem_scratch16", None)
        if sc is None:
            self._elem_scratch16 = sc = {}
        skey = (key, tuple(shape))
        buf = sc.get(skey)
        if buf is None:
            buf = np.zeros(shape, np.float16)
            sc[skey] = buf
        return buf

    def _elem_kernel(self, kind: str, n: int):
        """按预估总耗时选择逐元素内核宽度档（64K / 1M / 4M）。

        实测（3720，单次调用中位耗时）mul：64K=0.74ms、1M=4.79ms、4M=14.16ms；
        affine_silu：64K=1.00ms、1M=5.62ms、4M=17.08ms。即大档位固定开销低但
        对小块有 4M 级无谓搬运，按 ceil(n/vec)*cost 选最小预计耗时。
        """
        cands = []
        if kind in self._by_kind:
            cands.append((kind, self.elem_vec, 0.80))
        if (self.elem_wide_vec > self.elem_vec
                and (kind + "_w1m") in self._by_kind):
            cands.append((kind + "_w1m", self.elem_wide_vec, 5.20))
        if (self.elem_4m_vec > self.elem_wide_vec
                and (kind + "_w4m") in self._by_kind):
            cands.append((kind + "_w4m", self.elem_4m_vec, 15.50))
        if not cands:
            return kind, self.elem_vec
        best = min(cands, key=lambda c: ((n + c[1] - 1) // c[1]) * c[2])
        return best[0], best[1]

    def _chunk_feed(self, key, flat: np.ndarray, start: int, m: int, vec: int):
        """给逐元素内核准备输入分块：整块时直接返回零拷贝视图，尾块走复用缓冲。"""
        if m == vec:
            return flat[start:start + m].reshape(1, vec)
        buf = self._scratch_buf(key, (1, vec))
        buf[0, :m] = flat[start:start + m]
        return buf

    def _bcast_chunk_feed(self, plan: tuple, start: int, m: int, vec: int, key: str):
        """广播参数分块馈送：direct 整块零拷贝，其余用复用缓冲填。"""
        if plan[0] == "direct" and m == vec:
            arr = plan[1]
            return arr[start:start + m].reshape(1, vec)
        buf = self._scratch_buf(key, (1, vec))
        _fill_bcast_chunk(buf[0, :m], plan, start, m)
        return buf

    def _unary(self, kind: str, x: np.ndarray) -> np.ndarray:
        x = _f32(x)
        shape = x.shape
        flat = x.reshape(-1)
        n = flat.size
        kind, vec = self._elem_kernel(kind, n)
        out = _alloc_f32(flat.shape)
        for i in range(0, n, vec):
            m = min(vec, n - i)
            feed = self._chunk_feed("unary", flat, i, m, vec)
            y = self._call(kind, x=feed)
            ys = y.reshape(-1)[:m]
            if m >= 65536:
                _fast_copy(out[i:i + m], ys)
            else:
                out[i:i + m] = ys
        return out.reshape(shape)

    def _sub_exp(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """融合 exp(a - b)：注意力 softmax 的两步逐元素合并为单内核。"""
        if "sub_exp" not in self._by_kind:
            return self._unary("exp", self._binary("sub", a, b))
        a0, b0 = _f32(a), _f32(b)
        shape = np.broadcast_shapes(a0.shape, b0.shape)
        n = int(np.prod(shape)) if shape else 1
        kind, vec = self._elem_kernel("sub_exp", n)
        pa = _bcast_chunk_plan(a0, shape)
        pb = _bcast_chunk_plan(b0, shape)
        out = _alloc_f32(n)
        for i in range(0, n, vec):
            m = min(vec, n - i)
            fa = self._bcast_chunk_feed(pa, i, m, vec, "subexp_a")
            fb = self._bcast_chunk_feed(pb, i, m, vec, "subexp_b")
            y = self._call(kind, a=fa, b=fb)
            ys = y.reshape(-1)[:m]
            if m >= 65536:
                _fast_copy(out[i:i + m], ys)
            else:
                out[i:i + m] = ys
        return out.reshape(shape)

    def _quick_gelu(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Z4-22：EVEC 宽融合 QuickGELU：x * sigmoid(scale * x)。"""
        x = _f32(x)
        shape = x.shape
        flat = x.reshape(-1)
        n = flat.size
        kind_q, vec = self._elem_kernel("quick_gelu", n)
        out = _alloc_f32(n)
        buf = self._scratch_buf("qgelu", (1, vec))
        sbuf = np.full((1, vec), float(scale), np.float32)
        for i in range(0, n, vec):
            m = min(vec, n - i)
            buf[0, :m] = flat[i:i + m]
            y = self._call(kind_q, x=buf, s=sbuf)
            out[i:i + m] = y.reshape(-1)[:m]
        return out.reshape(shape)

    def _geglu(self, kind_g: str, val: np.ndarray, gate: np.ndarray) -> np.ndarray:
        """宽融合 GEGLU：val * gelu(gate)。kind_g 为 geglu_tanh 或 geglu_exact。"""
        val, gate = np.broadcast_arrays(_f32(val), _f32(gate))
        shape = val.shape
        fv = np.ascontiguousarray(val).reshape(-1)
        fg = np.ascontiguousarray(gate).reshape(-1)
        n = fv.size
        kind_g, vec = self._elem_kernel(kind_g, n)
        out = _alloc_f32(n)
        bv = bg = None
        for i in range(0, n, vec):
            m = min(vec, n - i)
            if m == vec:
                # 满宽块直接切连续 fv/fg 视图喂 Graph.run，免去 scratch 二次拷贝。
                sv = fv[i:i + vec].reshape(1, vec)
                sg = fg[i:i + vec].reshape(1, vec)
            else:
                if bv is None:
                    bv = self._scratch_buf("geglu_val", (1, vec))
                    bg = self._scratch_buf("geglu_gate", (1, vec))
                bv[0, :m] = fv[i:i + m]
                bg[0, :m] = fg[i:i + m]
                if m < vec:
                    bv[0, m:] = 0.0
                    bg[0, m:] = 0.0
                sv, sg = bv, bg
            y = self._call(kind_g, val=sv, gate=sg)
            ys = y.reshape(-1)[:m]
            if m >= 65536:
                _fast_copy(out[i:i + m], ys)
            else:
                out[i:i + m] = ys
        return out.reshape(shape)

    def _geglu_tanh(self, val: np.ndarray, gate: np.ndarray) -> np.ndarray:
        """EVEC 宽融合 GEGLU tanh：val * gelu_tanh(gate)。"""
        return self._geglu("geglu_tanh", val, gate)

    def _geglu_exact(self, val: np.ndarray, gate: np.ndarray) -> np.ndarray:
        """Z10-2：EVEC 宽融合精确 GEGLU：val * gelu_exact(gate)。"""
        return self._geglu("geglu_exact", val, gate)

    def _mul_scalar_safe(self, x: np.ndarray, scalar: float) -> np.ndarray:
        """标量乘法动态范围兜底。

        预编译逐元素内核内部按近似 f16 执行：结果超出 f16 范围（如直接
        bfloat16 输入含 1e5 量级值）会溢出成 inf，极小值也会被 flush。这里
        只在标量乘法且动态范围触界时走 f32 host 精确乘，正常范围仍走 NPU
        逐元素内核，不改变常规热路径。
        """
        x0 = _f32(x)
        s = float(scalar)
        if x0.size and np.isfinite(s):
            try:
                mn = float(np.min(x0))
                mx = float(np.max(x0))
            except Exception:
                mn = mx = 0.0
            if np.isfinite(mn) and np.isfinite(mx):
                amax = max(abs(mn), abs(mx))
                out_max = amax * abs(s)
                if (out_max > 32768.0
                        or (out_max > 0.0 and out_max < 1e-4)
                        or (amax > 0.0 and not np.isfinite(out_max))):
                    return np.ascontiguousarray(x0 * np.float32(s), dtype=np.float32)
        return np.ascontiguousarray(self._binary_raw("mul", x0, np.asarray(s, dtype=np.float32)),
                                    dtype=np.float32)

    def _binary(self, kind: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # Z43-2：f16 激活链输出 + f32 残差 Add 的原生融合路径。直接读 f16
        # 与 f32、相加并在同一趟内完成 BF16 RNE，避免 _f32 整张量中转。
        if kind == "add":
            aa = np.asarray(a)
            bb = np.asarray(b)
            a_is16 = aa.dtype == np.float16
            b_is16 = bb.dtype == np.float16
            a_is32 = aa.dtype == np.float32
            b_is32 = bb.dtype == np.float32
            if (aa.ndim > 0 and aa.shape == bb.shape
                    and ((a_is16 and b_is32) or (a_is32 and b_is16)
                         or (a_is16 and b_is16))):
                if not aa.flags["C_CONTIGUOUS"]:
                    aa = _fast_ascontiguous(aa)
                if not bb.flags["C_CONTIGUOUS"]:
                    bb = _fast_ascontiguous(bb)
                lib = _get_fastcast()
                if lib is not None:
                    do_round = bool(getattr(self, "_exec_bf16_round", False))
                    f16_out_ok = bool(
                        do_round and not os.environ.get("NPUX_NO_F16_CHAIN"))
                    try:
                        if a_is16 and b_is16 and f16_out_ok:
                            out16 = _alloc_f16(aa.shape)
                            lib.fast_add_f16_f16_to_f16_bf16(
                                out16.ctypes.data, aa.ctypes.data,
                                bb.ctypes.data, int(out16.size), 1)
                            self._mark_bf16_done(out16)
                            return out16
                        if a_is16 != b_is16:
                            if a_is16:
                                a16, b32 = aa, bb
                            else:
                                a16, b32 = bb, aa
                            if f16_out_ok:
                                out16 = _alloc_f16(aa.shape)
                                lib.fast_add_f16_f32_to_f16_bf16(
                                    out16.ctypes.data, a16.ctypes.data,
                                    b32.ctypes.data, int(out16.size), 1)
                                self._mark_bf16_done(out16)
                                return out16
                            out = _alloc_f32(aa.shape)
                            lib.fast_add_f16_f32_bf16(
                                out.ctypes.data, a16.ctypes.data,
                                b32.ctypes.data, int(out.size),
                                1 if do_round else 0)
                            if do_round:
                                self._mark_bf16_done(out)
                            return out
                    except Exception:  # noqa: BLE001
                        pass
        a0, b0 = _f32(a), _f32(b)
        if kind == "mul":
            if a0.size == 1 and (b0.size != 1 or a0.shape == ()):
                try:
                    return self._mul_scalar_safe(b0, float(a0.reshape(-1)[0]))
                except Exception:
                    pass
            if b0.size == 1:
                try:
                    return self._mul_scalar_safe(a0, float(b0.reshape(-1)[0]))
                except Exception:
                    pass
        return self._binary_raw(kind, a0, b0)

    def _binary_raw(self, kind: str, a0: np.ndarray, b0: np.ndarray) -> np.ndarray:
        shape = np.broadcast_shapes(a0.shape, b0.shape)
        n = int(np.prod(shape)) if shape else 1
        # Z41-16：同形连续张量的纯 Add 是带宽受限残差加法。走 host torch 并行
        # add 避免「a/b 拷入 USM + 内核 + 读回」的整张量往返，数值为精确 f32
        # Add（逐算子 BF16 RNE 仍由外层统一执行）。小张量/广播/非连续保持内核路径。
        if kind == "add" and a0.ndim > 0 and n >= 65536:
            try:
                tm = _torch_mod()
                at, bt = _np_to_torch(a0), _np_to_torch(b0)
                if at is not None and bt is not None:
                    out = _alloc_f32(shape)
                    tm.add(at, bt, out=tm.from_numpy(out))
                    return out
            except Exception:  # noqa: BLE001
                pass
        kind_b, vec = self._elem_kernel(kind, n)
        pa = _bcast_chunk_plan(a0, shape)
        pb = _bcast_chunk_plan(b0, shape)
        out = _alloc_f32(n)
        for i in range(0, n, vec):
            m = min(vec, n - i)
            fa = self._bcast_chunk_feed(pa, i, m, vec, "binary_a")
            fb = self._bcast_chunk_feed(pb, i, m, vec, "binary_b")
            y = self._call(kind_b, a=fa, b=fb)
            ys = y.reshape(-1)[:m]
            if m >= 65536:
                _fast_copy(out[i:i + m], ys)
            else:
                out[i:i + m] = ys
        return out.reshape(shape)

    def _scalar_affine_silu(self, x: np.ndarray, scale: np.ndarray,
                            bias: np.ndarray) -> np.ndarray | None:
        """Z32：NCHW 逐通道标量 scale/bias 的 affine+SiLU 快速路径。

        当单通道空间尺寸 S 恰好接近某档标量内核宽度（≥85% 利用率）时，
        逐通道调用 y_c = silu(x_c * s_c + b_c)：只搬运 x/y 两份全张量，
        省掉广播 scale/bias 两份整块读写和 host 侧 _fill_bcast_chunk；
        不满足条件返回 None，走原满宽 broadcast 路径（保证任意形状通用）。
        """
        opts = getattr(self, "_scalar_affine_opts", None)
        if not opts or x.ndim < 3 or x.shape[0] != 1 or not x.flags["C_CONTIGUOUS"]:
            return None
        c = int(x.shape[1])
        s = int(x.size // c) if c else 0
        if c <= 0 or s <= 0:
            return None
        sarr, barr = _f32(scale), _f32(bias)
        if sarr.size == 1:
            sflat = np.full((c,), float(sarr.reshape(-1)[0]), np.float32)
        elif sarr.shape == (c,) or sarr.shape == (1, c, 1, 1):
            sflat = np.ascontiguousarray(sarr.reshape(c), np.float32)
        else:
            return None
        if barr.size == 1:
            bflat = np.full((c,), float(barr.reshape(-1)[0]), np.float32)
        elif barr.shape == (c,) or barr.shape == (1, c, 1, 1):
            bflat = np.ascontiguousarray(barr.reshape(c), np.float32)
        else:
            return None
        best = None
        for kind, vec, est_ms in opts:
            if s > vec or s < int(vec * 0.85):
                continue
            calls = (s + vec - 1) // vec
            est = c * calls * est_ms
            if best is None or est < best[0]:
                best = (est, kind, vec, calls)
        if best is None:
            return None
        est_scalar, kind_s, vec, calls = best
        # 与满宽 broadcast 路径的估计耗时比较：只有明显更快才切换。
        kind_f, vec_f = self._elem_kernel("affine_silu", c * s)
        full_chunks = (c * s + vec_f - 1) // vec_f
        if vec_f >= self.elem_4m_vec:
            full_cost = 15.5
        elif vec_f >= self.elem_wide_vec:
            full_cost = 5.2
        else:
            full_cost = 0.8
        if est_scalar >= 0.9 * full_chunks * full_cost:
            return None
        out = _alloc_f32(x.shape)
        xflat = x.reshape(-1)
        oflat = out.reshape(-1)
        # Z34：优先直写内核的 USM 输入端口（x / scale / bias），省掉小空间通道
        # 先拷进 host scratch 再整块拷到 USM 的双重搬运，以及逐通道的 feed/dispatch
        # 包装开销；端口不可用时保持旧路径。
        graph_rec = None
        x_usm = s_usm = b_usm = None
        out_port = None
        try:
            g0, rec0 = self._kernel_graph(kind_s)
            cand_x = g0.input_array("x")
            cand_s = g0.input_array("scale")
            cand_b = g0.input_array("bias")
            if (tuple(cand_x.shape) == (1, vec) and tuple(cand_s.shape) == (1,)
                    and tuple(cand_b.shape) == (1,)):
                graph_rec = (g0, rec0)
                x_usm, s_usm, b_usm = cand_x, cand_s, cand_b
                names = [a.name for a in g0.outputs]
                out_port = (rec0.get("port_out") or [None])[0]
                if out_port not in names:
                    out_port = names[0] if names else None
        except Exception:  # noqa: BLE001
            graph_rec = None
            x_usm = s_usm = b_usm = None
        if graph_rec is not None and out_port is not None:
            g0 = graph_rec[0]
            if s < vec:
                _fast_zero(x_usm[0, s:])
            for ch in range(c):
                start = ch * s
                if s >= 65536:
                    _fast_copy(x_usm[0, :s], xflat[start:start + s])
                else:
                    x_usm[0, :s] = xflat[start:start + s]
                s_usm[0] = sflat[ch]
                b_usm[0] = bflat[ch]
                res = g0.run({}, copy=False, prefilled=("x", "scale", "bias"))
                arr = res[out_port]
                ys = arr.reshape(-1)[:s]
                if s >= 65536:
                    _fast_copy(oflat[start:start + s], ys)
                else:
                    oflat[start:start + s] = ys
            self._stats["kernel_calls"] += c
            self._stats["per_kind"][kind_s] = self._stats["per_kind"].get(kind_s, 0) + c
            self._graph_lru[kind_s] = self._graph_lru.get(kind_s, 0.0) + c
            return out
        xbuf = None
        sfeed = np.zeros((1,), np.float32)
        bfeed = np.zeros((1,), np.float32)
        for ch in range(c):
            start = ch * s
            if s == vec:
                xf = xflat[start:start + vec].reshape(1, vec)
            else:
                if xbuf is None:
                    xbuf = self._scratch_buf("affine_scalar_x", (1, vec))
                xbuf[0, :s] = xflat[start:start + s]
                xf = xbuf
            sfeed[0] = sflat[ch]
            bfeed[0] = bflat[ch]
            y = self._call(kind_s, x=xf, scale=sfeed, bias=bfeed)
            ys = y.reshape(-1)[:s]
            if s >= 65536:
                _fast_copy(oflat[start:start + s], ys)
            else:
                oflat[start:start + s] = ys
        return out

    def _wide_affine(self, x: np.ndarray, scale: np.ndarray, bias: np.ndarray,
                     relu: bool = False, silu: bool = False) -> np.ndarray:
        """宽融合仿射 y = x * scale + bias（可顺带融合 ReLU/SiLU）。"""
        x = _f32(x)
        shape = x.shape
        s0, b0 = _f32(scale), _f32(bias)
        try:
            np.broadcast_shapes(s0.shape, b0.shape, shape)
        except ValueError as exc:
            raise UnsupportedOpError(
                f"affine 广播形状不匹配：scale={s0.shape}, bias={b0.shape}, x={shape}") from exc
        ps = _bcast_chunk_plan(s0, shape)
        pb = _bcast_chunk_plan(b0, shape)
        if silu and not relu:
            fast = self._scalar_affine_silu(x, s0, b0)
            if fast is not None:
                return fast
        fx = x.reshape(-1)
        n_aff = int(fx.size)
        # Z41-16：非激活的纯逐通道仿射（proj_in 等 GroupNorm 归约后的 affine）
        # 是带宽受限逐元素运算，host torch 广播乘加避免 USM 往返（实测 1080
        # latent 10M 元素 66ms -> 6.6ms）；精确 f32 乘加，外层 BF16 RNE 不变。
        if not silu and not relu and n_aff >= 65536:
            try:
                tm = _torch_mod()
                xt, st, bt = _np_to_torch(x), _np_to_torch(s0), _np_to_torch(b0)
                if xt is not None and st is not None and bt is not None:
                    out = _alloc_f32(shape)
                    ot = tm.from_numpy(out)
                    tm.mul(xt, st, out=ot)
                    ot.add_(bt)
                    return out
            except Exception:  # noqa: BLE001
                pass
        use_silu = bool(silu) and "affine_silu" in self._by_kind
        use_relu = (not use_silu) and bool(relu) and "affine_relu" in self._by_kind
        kind = ("affine_silu" if use_silu
                else ("affine_relu" if use_relu else "affine_wide"))
        n = fx.size
        kind_a, vec = self._elem_kernel(kind, n)
        out = _alloc_f32(n)
        # Z34：直写 USM 输入端口。x 块直接拷入 USM（与旧 feed 一次拷贝同量），
        # scale/bias 广播值直接填入 USM（原来先填 host scratch 再由 Graph.run
        # 整块拷到 USM，等于两份 16MiB 级搬运）。端口不可用时保持旧路径。
        graph_rec = None
        x_usm = s_usm = b_usm = None
        out_port = None
        try:
            g0, rec0 = self._kernel_graph(kind_a)
            cand_x = g0.input_array("x")
            cand_s = g0.input_array("scale")
            cand_b = g0.input_array("bias")
            if (tuple(cand_x.shape) == (1, vec) and tuple(cand_s.shape) == (1, vec)
                    and tuple(cand_b.shape) == (1, vec)):
                graph_rec = (g0, rec0)
                x_usm, s_usm, b_usm = cand_x, cand_s, cand_b
                names = [a.name for a in g0.outputs]
                out_port = (rec0.get("port_out") or [None])[0]
                if out_port not in names:
                    out_port = names[0] if names else None
        except Exception:  # noqa: BLE001
            graph_rec = None
            x_usm = s_usm = b_usm = None
        if graph_rec is not None and out_port is not None:
            g0 = graph_rec[0]
            for i in range(0, n, vec):
                m = min(vec, n - i)
                if m >= 65536:
                    _fast_copy(x_usm[0, :m], fx[i:i + m])
                else:
                    x_usm[0, :m] = fx[i:i + m]
                _fill_bcast_chunk(s_usm[0, :m], ps, i, m)
                _fill_bcast_chunk(b_usm[0, :m], pb, i, m)
                if m < vec:
                    x_usm[0, m:] = 0.0
                    s_usm[0, m:] = 0.0
                    b_usm[0, m:] = 0.0
                res = g0.run({}, copy=False, prefilled=("x", "scale", "bias"))
                arr = res[out_port]
                ys = arr.reshape(-1)[:m]
                if m >= 65536:
                    _fast_copy(out[i:i + m], ys)
                else:
                    out[i:i + m] = ys
            chunks = (n + vec - 1) // vec
            self._stats["kernel_calls"] += chunks
            self._stats["per_kind"][kind_a] = self._stats["per_kind"].get(kind_a, 0) + chunks
            self._graph_lru[kind_a] = self._graph_lru.get(kind_a, 0.0) + chunks
        else:
            for i in range(0, n, vec):
                m = min(vec, n - i)
                fx_feed = self._chunk_feed("aff_x", fx, i, m, vec)
                fs = self._bcast_chunk_feed(ps, i, m, vec, "aff_s")
                fb = self._bcast_chunk_feed(pb, i, m, vec, "aff_b")
                y = self._call(kind_a, x=fx_feed, scale=fs, bias=fb)
                ys = y.reshape(-1)[:m]
                if m >= 65536:
                    _fast_copy(out[i:i + m], ys)
                else:
                    out[i:i + m] = ys
        res = out.reshape(shape)
        if relu and not use_relu and not use_silu:
            res = self._unary("relu", res)
        if silu and not use_silu:
            res = self._unary("silu", res)
        return res

    def _gpu_linear_simple(self, x2, wa, bias, lead, k, n, m_rows):
        """通用简单 linear（无 acc/relu/out）的 XPU 路径，权重常驻缓存。"""
        t = _torch_mod(); dev = self._gpu_device
        f16 = t.float16
        x_is16 = isinstance(x2, np.ndarray) and x2.dtype == np.float16
        if x_is16:
            xc = x2 if x2.flags["C_CONTIGUOUS"] else np.ascontiguousarray(x2)
        else:
            xc = np.ascontiguousarray(x2, dtype=np.float32)
        b_raw = None
        if bias is not None:
            bb = _f32(bias)
            if bb.ndim == 0:
                b_raw = np.full((n,), float(bb), dtype=np.float32)
            elif bb.shape == (n,):
                b_raw = bb.reshape(n)
            elif bb.size == n:
                b_raw = bb.reshape(n)
            else:
                return None
        lay_key = id(np.asarray(wa))

        def build(torch, raws_, dev_):
            w0 = np.asarray(raws_[0])
            if w0.shape != (k, n):
                raise UnsupportedOpError(
                    f"linear GPU 权重形状不支持：{w0.shape} vs {(k, n)}")
            wt = torch.from_numpy(
                np.ascontiguousarray(w0.T, dtype=np.float16)).to(dev_)
            if len(raws_) > 1:
                b_buf = self._bias_vec16(
                    ("lin16_bvec_gpu", lay_key), raws_[1], n)
            else:
                b_buf = np.zeros(n, dtype=np.float16)
            bt = torch.from_numpy(
                np.ascontiguousarray(b_buf.reshape(-1), dtype=np.float16)).to(dev_)
            return wt, bt
        raw_list = [wa] + ([b_raw] if b_raw is not None else [])
        W, B = self._gpu_weight("lin", raw_list, build)
        xg = t.from_numpy(xc).to(dev)
        if xg.dtype != f16:
            xg = xg.to(f16)
        y = t.nn.functional.linear(xg, W, B)
        yh = np.ascontiguousarray(y.cpu().numpy(), dtype=np.float16)
        if not _all_finite_fast(yh):
            return None
        f16_lib = _get_fastcast()
        f16_out = bool(self._exec_bf16_round and f16_lib is not None
                       and not os.environ.get("NPUX_NO_F16_CHAIN"))
        if f16_out:
            f16_lib.fast_f16_bf16_round_inplace(yh.ctypes.data, int(yh.size))
            res = yh.reshape(lead + (n,))
        else:
            out = _alloc_f32((m_rows, n))
            if self._exec_bf16_round:
                self._write_f16_to_f32_bf16(out, yh)
            else:
                self._emit_f16_to_f32(out, yh)
            res = out.reshape(lead + (n,))
        if self._exec_bf16_round:
            self._mark_bf16_done(res)
        return res

    def _linear_f16(self, x: np.ndarray, w: np.ndarray, bias=None, acc=None,
                    relu: bool = False, out=None) -> np.ndarray:
        """Z41-5：f16 常驻权重线性路径（单 K tile，K<=kk 尾部补零；无匹配档回退 f32）。"""
        xin = np.asarray(x)
        x_is_f16 = (xin.dtype == np.float16)
        x = xin if x_is_f16 else np.asarray(xin, dtype=np.float32)
        wa = np.asarray(w)
        if wa.ndim != 2:
            raise UnsupportedOpError(f"linear 权重必须是 2D，得到 {wa.shape}")
        if wa.dtype != np.float16:
            return self._linear(x, wa, bias=bias, relu=relu, acc=acc, out=out)
        if x.ndim == 0:
            raise UnsupportedOpError("linear 输入不能是标量")
        if x.ndim == 1:
            lead = ()
            x2 = x.reshape(1, -1)
        else:
            lead = x.shape[:-1]
            x2 = x.reshape(-1, x.shape[-1])
        if x_is_f16 and not x2.flags["C_CONTIGUOUS"]:
            x2 = np.ascontiguousarray(x2)
        k, n = wa.shape
        if x2.shape[1] != k:
            raise UnsupportedOpError(f"linear K 不匹配：x {x.shape} vs w {wa.shape}")
        m_rows = x2.shape[0]
        if (m_rows >= 32 and out is None and not relu and acc is None
                and self._gpu_part_enabled("linear")):
            try:
                rg = self._gpu_linear_simple(x2, wa, bias, lead, k, n, m_rows)
                if rg is not None:
                    return rg
            except Exception as exc:  # noqa: BLE001
                self._gpu_offload_fail(exc)
        pick = None
        for (kind, km, kk, kn, cost) in getattr(self, "_linear_f16_opts", ()):
            if kk < k:
                continue
            tiles = ((m_rows + km - 1) // km) * ((n + kn - 1) // kn)
            est = tiles * cost * max(1.0, kk / max(k, 1))
            if pick is None or est < pick[0]:
                pick = (est, kind, km, kk, kn)
        if pick is None:
            return self._linear(x, wa, bias=bias, relu=relu, acc=acc, out=out)
        _est, kind, mt, kt, nt = pick
        if m_rows < 4 and mt > 256:
            return self._linear(x, wa, bias=bias, relu=relu, acc=acc, out=out)
        if bias is None:
            bias_rows = None
        else:
            bb = _f32(bias)
            if bb.ndim == 0:
                bias_rows = np.broadcast_to(bb.reshape(1, 1), (m_rows, n))
            elif bb.shape == (n,):
                bias_rows = np.broadcast_to(bb, (m_rows, n))
            elif bb.size == m_rows * n:
                bias_rows = bb.reshape(m_rows, n)
            else:
                raise UnsupportedOpError(
                    f"linear bias 形状不支持：bias {bb.shape}, x {x.shape}, out N={n}")
        acc_rows = None
        acc_is_f16 = False
        if acc is not None:
            ar_raw = np.asarray(acc)
            acc_is_f16 = ar_raw.dtype == np.float16
            ar = ar_raw if acc_is_f16 else _f32(acc)
            target = lead + (n,)
            if tuple(ar.shape) != target:
                try:
                    ar = np.broadcast_to(ar, target)
                except ValueError as exc:
                    raise UnsupportedOpError(
                        f"linear residual 形状不支持：{ar.shape} vs {target}") from exc
            acc_rows = np.ascontiguousarray(ar).reshape(m_rows, n)
        if out is not None:
            ob = np.asarray(out)
            target = lead + (n,)
            if ob.shape != target:
                raise UnsupportedOpError(
                    f"linear out 形状不支持：out {ob.shape} vs {target}")
            if ob.dtype != np.float32 or not ob.flags.writeable:
                raise UnsupportedOpError(
                    f"linear out 必须是可写 float32，得到 dtype={ob.dtype}")
            out = ob.reshape(m_rows, n)
        else:
            out = None
        # acc 残差可经原生 2D f16+f32→f16(BF16 RNE) 一次写回：语义等价于
        # f32 上 y_f16 + acc 后再做整算子 BF16 舍入（结果落回 f16 无损），
        # 省掉整块 f16→f32 写回、torch add_ 与下游再读一趟。
        f16_lib = _get_fastcast()
        acc_add_name = ("fast_add_f16_f16_to_f16_bf16_2d" if acc_is_f16
                        else "fast_add_f16_f32_to_f16_bf16_2d")
        acc_f16 = bool(acc_rows is not None and self._exec_bf16_round
                       and not relu and out is None and f16_lib is not None
                       and hasattr(f16_lib, acc_add_name)
                       and not os.environ.get("NPUX_NO_F16_CHAIN")
                       and not os.environ.get("NPUX_NO_ACC_F16"))
        round_out = bool(self._exec_bf16_round and acc_rows is None)
        f16_out = bool(out is None and not relu
                       and (round_out or acc_f16)
                       and f16_lib is not None
                       and not os.environ.get("NPUX_NO_F16_CHAIN"))
        if out is None:
            if f16_out:
                out = _alloc_f16((m_rows, n))
            else:
                out = _alloc_f32((m_rows, n))
        f16_all = True
        if not wa.flags["C_CONTIGUOUS"]:
            wa = np.ascontiguousarray(wa)
        # Z41-15：x 的 f32→f16 转换按行 tile 只做一次，跨 N tile 复用，
        # 避免 N>nt 的线性层（如 1280→1280）对同一块 x 重复转换。
        # Z41-23：单 N tile 且图端口形状匹配时，直接把 x 转成 f16 写入内核图
        # 的 USM 输入缓冲并 prefilled 执行，省掉「宿主 scratch 写入 + Graph.run
        # 再整块拷进 USM」这一趟重复搬运；多 N tile 保留原复用缓冲路径。
        mt_all = ((m_rows + mt - 1) // mt) * mt
        fgraph = frec = None
        xbuf = None
        if n <= nt:
            fg0, fr0 = self._kernel_graph(kind, 0)
            xb0 = fg0.input_array("x")
            if tuple(xb0.shape) == (mt, kt) and xb0.dtype == np.float16:
                fgraph, frec, xbuf = fg0, fr0, xb0
        if xbuf is None:
            xtall = self._scratch_buf16(("lin16_xall", kind, kt), (mt_all, kt))
            # 多 N tile 或图端口形状不匹配时仍需先把整块 x 转成 f16 到复用
            # scratch；Z41-23 收口时不可漏掉这一步（否则读到未初始化缓冲）。
            for r0 in range(0, m_rows, mt):
                rows0 = min(mt, m_rows - r0)
                if k == kt:
                    if x_is_f16:
                        _fast_copy(xtall[r0:r0 + rows0], x2[r0:r0 + rows0])
                    else:
                        self._write_f32_to_f16(xtall[r0:r0 + rows0],
                                               x2[r0:r0 + rows0])
                    if rows0 < mt:
                        xtall[r0 + rows0:r0 + mt].fill(0.0)
                else:
                    xtall[r0:r0 + mt].fill(0.0)
                    if x_is_f16:
                        xtall[r0:r0 + rows0, :k] = x2[r0:r0 + rows0]
                    else:
                        self._write_f32_to_f16(xtall[r0:r0 + rows0, :k],
                                               x2[r0:r0 + rows0])
        else:
            xtall = None
        zero_b = None
        if bias_rows is None:
            zkey = ("lin16_zero", mt, nt)
            zero_b = self._scratch_buf16(zkey, (1, nt))
            # 零 bias 缓冲只需首次清零：scratch 不会被写入，后续调用直接复用。
            zin = getattr(self, "_zero_b16_inited", None)
            if zin is None:
                self._zero_b16_inited = zin = set()
            if zkey not in zin:
                zero_b.fill(0.0)
                zin.add(zkey)
        for n0 in range(0, n, nt):
            nw = min(nt, n - n0)
            if k == kt and nw == nt:
                wv = wa[:, n0:n0 + nt]
                w_static = True
            else:
                w_static = False
                wv = self._scratch_buf16(("lin16_wt", kind, kt, nt), (kt, nt))
                if k == kt:
                    wv[:, :nw] = wa[:, n0:n0 + nw]
                    if nw < nt:
                        wv[:, nw:].fill(0.0)
                elif nw == nt:
                    wv[:k, :] = wa[:, n0:n0 + nw]
                    wv[k:, :].fill(0.0)
                else:
                    wv.fill(0.0)
                    wv[:k, :nw] = wa[:, n0:n0 + nw]
            for r0 in range(0, m_rows, mt):
                rows = min(mt, m_rows - r0)
                static_names = ["w"] if w_static else []
                if zero_b is not None:
                    b16 = zero_b
                    static_names.append("b")
                else:
                    # Z41-15：f16 内核统一走 (1, nt) 向量偏置端口；带残差
                    # acc 时先算 MatMul+bias，再在 f32 输出上追加残差。
                    b16 = self._bias_vec16(
                        ("lin16_bvec", kind, nt),
                        bias_rows[0:1, n0:n0 + nw], nt, nw)
                if xbuf is not None:
                    # Z41-23：直接写图端口 USM 缓冲（f32→f16 一趟完成）。
                    if k == kt:
                        if x_is_f16:
                            _fast_copy(xbuf[:rows], x2[r0:r0 + rows])
                        else:
                            self._write_f32_to_f16(xbuf[:rows], x2[r0:r0 + rows])
                        if rows < mt:
                            xbuf[rows:].fill(0.0)
                    else:
                        xbuf.fill(0.0)
                        if x_is_f16:
                            _fast_copy(xbuf[:rows, :k], x2[r0:r0 + rows])
                        else:
                            self._write_f32_to_f16(xbuf[:rows, :k], x2[r0:r0 + rows])
                    y = self._call(kind, _graph=(fgraph, frec),
                                   _static=(tuple(static_names) or None),
                                   _stable=bool(static_names),
                                   _prefilled=("x",), w=wv, b=b16)
                else:
                    xv = xtall[r0:r0 + mt]
                    y = self._call(kind, _static=(tuple(static_names) or None),
                                   _stable=bool(static_names),
                                   x=xv, w=wv, b=b16)
                if f16_out:
                    dst_blk = out[r0:r0 + rows, n0:n0 + nw]
                    src_blk = y[:rows, :nw]
                    did = False
                    if acc_f16:
                        acc_blk = acc_rows[r0:r0 + rows, n0:n0 + nw]
                        acc_esz = 2 if acc_is_f16 else 4
                        if (rows > 0 and nw > 0
                                and dst_blk.dtype == np.float16
                                and src_blk.dtype == np.float16
                                and acc_blk.dtype == (np.float16 if acc_is_f16
                                                      else np.float32)
                                and dst_blk.strides[1] == 2
                                and src_blk.strides[1] == 2
                                and acc_blk.strides[1] == acc_esz
                                and dst_blk.strides[0] % 2 == 0
                                and src_blk.strides[0] % 2 == 0
                                and acc_blk.strides[0] % acc_esz == 0):
                            try:
                                fn = getattr(f16_lib, acc_add_name)
                                fn(dst_blk.ctypes.data, int(dst_blk.strides[0] // 2),
                                   src_blk.ctypes.data, int(src_blk.strides[0] // 2),
                                   acc_blk.ctypes.data, int(acc_blk.strides[0] // acc_esz),
                                   int(rows), int(nw), 1)
                                did = True
                            except Exception:  # noqa: BLE001
                                did = False
                        if not did:
                            tmp = src_blk.astype(np.float32)
                            if acc_is_f16:
                                tmp += acc_blk.astype(np.float32)
                            else:
                                tmp += acc_blk
                            dst_blk[...] = _bf16_round_f32(tmp).astype(np.float16)
                        f16_all = True
                    else:
                        if (rows > 0 and nw > 0
                                and dst_blk.dtype == np.float16
                                and src_blk.dtype == np.float16
                                and dst_blk.strides[1] == 2
                                and src_blk.strides[1] == 2
                                and dst_blk.strides[0] % 2 == 0
                                and src_blk.strides[0] % 2 == 0):
                            try:
                                f16_lib.fast_copy_f16_bf16_round_2d(
                                    dst_blk.ctypes.data, src_blk.ctypes.data,
                                    int(rows), int(nw),
                                    int(dst_blk.strides[0] // 2),
                                    int(src_blk.strides[0] // 2))
                                did = True
                            except Exception:  # noqa: BLE001
                                did = False
                        if not did:
                            dst_blk[...] = src_blk
                            f16_all = False
                elif round_out:
                    self._write_f16_to_f32_bf16(
                        out[r0:r0 + rows, n0:n0 + nw], y[:rows, :nw])
                else:
                    self._write_f16_to_f32(
                        out[r0:r0 + rows, n0:n0 + nw], y[:rows, :nw])
        if acc_rows is not None and not f16_out:
            if acc_is_f16:
                out += acc_rows
            else:
                try:
                    t = _torch_mod()
                    t.from_numpy(out).add_(t.from_numpy(acc_rows))
                except Exception:  # noqa: BLE001
                    out += acc_rows
        res = out.reshape(lead + (n,))
        if f16_out:
            if not f16_all:
                try:
                    f16_lib.fast_f16_bf16_round_inplace(
                        out.ctypes.data, int(out.size))
                except Exception:  # noqa: BLE001
                    pass
            self._mark_bf16_done(res)
            return res
        if relu:
            res = self._unary("relu", res)
        if round_out:
            self._mark_bf16_done(res)
        return res

    def _linear(self, x: np.ndarray, w: np.ndarray, bias=None, relu: bool = False,
                acc=None, out=None) -> np.ndarray:
        # 权重/激活保持原布局（可含转置视图）：tile 切片本身无需连续，
        # Graph.run 喂数据时直接按步长拷入 NPU host 输入缓冲，避免每次整权重转连续。
        x = np.asarray(x, dtype=np.float32)
        w = np.asarray(w, dtype=np.float32)
        if w.ndim != 2:
            raise UnsupportedOpError(f"linear 权重必须是 2D，得到 {w.shape}")
        if not w.flags["C_CONTIGUOUS"]:
            # Z4-21：Graph.run 每次把权重 tile 拷入设备端口；F 连续转置视图
            # 的 strided 赋值明显慢于 C 连续。按原权重数组身份缓存 C 连续副本，
            # 换权重自动重建，仍然零编译。
            w = self._linear_weight_c(w)
        if x.ndim == 0:
            raise UnsupportedOpError("linear 输入不能是标量")
        if x.ndim == 1:
            lead = ()
            x2 = x.reshape(1, -1)
        else:
            lead = x.shape[:-1]
            x2 = x.reshape(-1, x.shape[-1])
        k, n = w.shape
        if x2.shape[1] != k:
            raise UnsupportedOpError(f"linear K 不匹配：x {x.shape} vs w {w.shape}")
        m_rows = x2.shape[0]
        if bias is None:
            bias_rows = None
        else:
            bb = _f32(bias)
            if bb.ndim == 0:
                # 标量 bias 用零拷贝广播视图，避免每 tile 分配并填充整块 m_rows×n。
                bias_rows = np.broadcast_to(bb.reshape(1, 1), (m_rows, n))
            elif bb.shape == (n,):
                bias_rows = np.broadcast_to(bb, (m_rows, n))
            elif bb.size == m_rows * n:
                bias_rows = bb.reshape(m_rows, n)
            else:
                raise UnsupportedOpError(
                    f"linear bias 形状不支持：bias {bb.shape}, x {x.shape}, out N={n}")
        acc_rows = None
        if acc is not None:
            ar = _f32(acc)
            target = lead + (n,)
            if tuple(ar.shape) != target:
                try:
                    ar = np.broadcast_to(ar, target)
                except ValueError as exc:
                    raise UnsupportedOpError(
                        f"linear residual 形状不支持：{ar.shape} vs {target}") from exc
            acc_rows = np.ascontiguousarray(ar).reshape(m_rows, n)
        # Z13-1：批量 MatMul 回退可传入目标输出切片，tile 结果直接写入最终
        # out，省掉每 batch 先分配临时数组再整块赋值的一遍拷贝。
        if out is not None:
            ob = np.asarray(out)
            target = lead + (n,)
            if ob.shape != target:
                raise UnsupportedOpError(
                    f"linear out 形状不支持：out {ob.shape} vs {target}")
            if ob.dtype != np.float32 or not ob.flags.writeable:
                raise UnsupportedOpError(
                    f"linear out 必须是可写 float32，得到 dtype={ob.dtype} "
                    f"writeable={ob.flags.writeable}")
            if not ob.flags["C_CONTIGUOUS"]:
                raise UnsupportedOpError("linear out 必须是 C 连续数组")
            out = ob.reshape(m_rows, n)
        else:
            out = _alloc_f32((m_rows, n))
        kt, nt = self.kt, self.nt
        # 选择预计总耗时（tile 调用数 × 单次耗时）最低的档位；
        # m_rows 很小时也允许走小 M 档位（如 m64 k1024 n256），避免 1024 行空算。
        best = None
        k_eff = max(k, 1)
        for (kind, km, kk, kn, cost, rk) in getattr(self, "_linear_opts", ()):
            # Z4-22/24 的 M=128 与 M=80 tile 只在 M 不超档且 K/N 精确吻合时启用，
            # 避免与 VAE/UNet 既有精确档位在分块成本接近时误选。
            if km in (80, 128) and (m_rows > km or k != kk or n != kn):
                continue
            tiles = ((m_rows + km - 1) // km) * ((k_eff + kk - 1) // kk) * ((n + kn - 1) // kn)
            est = tiles * cost
            if best is None or est < best[0]:
                best = (est, kind, km, kk, kn, rk)
        use_kernel = None
        relu_kernel = None
        if best is not None:
            _est, use_kernel, mt, kt, nt, relu_kernel = best
        mt_kernel = "linear_mtile" if "linear_mtile" in self._by_kind else None
        if use_kernel is not None and (m_rows >= 4 or mt <= 256):
            mt = max(1, mt)
            kt = max(1, kt)
            nt = max(1, nt)
            if k_eff <= kt:
                # Z14-2：K 只有一个 tile 时把 n0 提到外层、r0 放到内层：
                # 同一列块的权重视图只构造/拷贝一次，连续 r0 调用复用同一 w/b
                # 源（由 Graph.run 静态 feed 缓存跳过重复 host→USM 拷贝）。
                kk_cur = min(kt, k)
                for n0 in range(0, n, nt):
                    nw = min(nt, n - n0)
                    if kk_cur == kt and nw == nt:
                        wv = w[0:kt, n0:n0 + nt]
                        w_static = True
                    else:
                        w_static = False
                        wt = self._scratch_buf(("lin_wt", kt, nt), (kt, nt))
                        if kk_cur > 0 and nw > 0:
                            _fast_copy(wt[:kk_cur, :nw],
                                       w[0:kk_cur, n0:n0 + nw])
                        if kk_cur < kt:
                            if (kt - kk_cur) * nw >= 65536:
                                _fast_zero(wt[kk_cur:kt, :nw])
                            else:
                                wt[kk_cur:kt, :nw] = 0.0
                        wv = wt
                    cur_kernel = (relu_kernel if (relu and relu_kernel)
                                  else use_kernel)
                    for r0 in range(0, m_rows, mt):
                        rows = min(mt, m_rows - r0)
                        full_mn = rows == mt and nw == nt
                        b_static = False
                        if full_mn and bias_rows is not None and acc_rows is None:
                            acc = bias_rows[r0:r0 + mt, n0:n0 + nt]
                            b_static = True
                        elif bias_rows is None and acc_rows is None:
                            acc = self._scratch_buf(("lin_zero", mt, nt), (mt, nt))
                            b_static = True
                        else:
                            acc = self._scratch_buf(("lin_acc", mt, nt), (mt, nt))
                            act = acc[:rows, :nw]
                            if bias_rows is not None and acc_rows is not None:
                                _fast_add2(act, bias_rows[r0:r0 + rows, n0:n0 + nw],
                                           acc_rows[r0:r0 + rows, n0:n0 + nw])
                            elif bias_rows is not None:
                                _fast_copy(act, bias_rows[r0:r0 + rows, n0:n0 + nw])
                            else:
                                _fast_copy(act, acc_rows[r0:r0 + rows, n0:n0 + nw])
                        if rows == mt and kk_cur == kt:
                            xv = x2[r0:r0 + mt, 0:kt]
                        else:
                            xt = self._scratch_buf(("lin_xt", mt, kt), (mt, kt))
                            if kk_cur > 0:
                                _fast_copy(xt[:rows, :kk_cur],
                                           x2[r0:r0 + rows, 0:kk_cur])
                            if kk_cur < kt:
                                if rows * (kt - kk_cur) >= 65536:
                                    _fast_zero(xt[:rows, kk_cur:kt])
                                else:
                                    xt[:rows, kk_cur:kt] = 0.0
                            xv = xt
                        static_names = (("w",) if w_static else ()) + (
                            ("b",) if b_static else ())
                        acc = self._call(cur_kernel,
                                         _static=(static_names or None),
                                         x=xv, w=wv, b=acc)
                        if rows * nw >= 65536:
                            _fast_copy(out[r0:r0 + rows, n0:n0 + nw],
                                       acc[:rows, :nw])
                        else:
                            out[r0:r0 + rows, n0:n0 + nw] = acc[:rows, :nw]
                res = out.reshape(lead + (n,))
                if relu and relu_kernel is None:
                    res = self._unary("relu", res)
                return res
            xt = wt = None
            # Z14-2/7：多 K-tile 按 K tile 开图槽位（槽位数=K tile 数），按字节收益
            # 在两种遍历序间二选一：
            #  - 权重复用：n0 外层 r0 内层，整列块权重源地址不变，静态 feed 跳过重复拷贝；
            #  - 激活复用：r0 外层 n0 内层，整行块 x 源地址不变，跳过重复激活拷贝。
            # 只有整块直切视图才可静态；边缘/尾 K 走 scratch，永不标记静态。
            nr_tiles = (m_rows + mt - 1) // mt
            nn_tiles = (n + nt - 1) // nt
            nk_full = max(0, k // kt)
            nn_full = max(0, n // nt)
            full_r = max(0, m_rows // mt)
            w_gain = max(0, nr_tiles - 1) * nn_full * nk_full * nt
            x_gain = full_r * max(0, nn_tiles - 1) * nk_full * mt
            reuse_x = x_gain > w_gain and full_r > 0 and nn_tiles > 1
            if reuse_x:
                pairs = [(r0, n0) for r0 in range(0, m_rows, mt)
                         for n0 in range(0, n, nt)]
            else:
                pairs = [(r0, n0) for n0 in range(0, n, nt)
                         for r0 in range(0, m_rows, mt)]
            for r0, n0 in pairs:
                    nw = min(nt, n - n0)
                    rows = min(mt, m_rows - r0)
                    full_mn = rows == mt and nw == nt
                    # 整块 tile 直接切 x/w 视图喂给内核，省掉每块先拷进
                    # xt/wt 临时数组的二次拷贝与分配；只有边缘补齐才用零缓冲。
                    first_b_static = False
                    if full_mn and bias_rows is not None and acc_rows is None:
                        acc = bias_rows[r0:r0 + mt, n0:n0 + nt]
                        first_b_static = True
                    elif bias_rows is None and acc_rows is None:
                        # 无 bias/无残差：恒定零缓冲可直接复用，内核只读 b，无需每 tile 清零。
                        acc = self._scratch_buf(("lin_zero", mt, nt), (mt, nt))
                        first_b_static = True
                    else:
                        acc = self._scratch_buf(("lin_acc", mt, nt), (mt, nt))
                        act = acc[:rows, :nw]
                        if bias_rows is not None and acc_rows is not None:
                            _fast_add2(act, bias_rows[r0:r0 + rows, n0:n0 + nw],
                                       acc_rows[r0:r0 + rows, n0:n0 + nw])
                        elif bias_rows is not None:
                            _fast_copy(act, bias_rows[r0:r0 + rows, n0:n0 + nw])
                        else:
                            _fast_copy(act, acc_rows[r0:r0 + rows, n0:n0 + nw])
                    for ki, k0 in enumerate(range(0, k_eff, kt)):
                        kk_cur = min(kt, max(k - k0, 0))
                        x_direct = (rows == mt and kk_cur == kt)
                        if x_direct:
                            xv = x2[r0:r0 + mt, k0:k0 + kt]
                        else:
                            xt = self._scratch_buf(("lin_xt", mt, kt), (mt, kt))
                            if kk_cur > 0:
                                _fast_copy(xt[:rows, :kk_cur],
                                           x2[r0:r0 + rows, k0:k0 + kk_cur])
                            if kk_cur < kt:
                                if rows * (kt - kk_cur) >= 65536:
                                    _fast_zero(xt[:rows, kk_cur:kt])
                                else:
                                    xt[:rows, kk_cur:kt] = 0.0
                            xv = xt
                        if kk_cur == kt and nw == nt:
                            wv = w[k0:k0 + kt, n0:n0 + nt]
                            w_static = not reuse_x
                        else:
                            wt = self._scratch_buf(("lin_wt", kt, nt), (kt, nt))
                            if kk_cur > 0 and nw > 0:
                                _fast_copy(wt[:kk_cur, :nw],
                                           w[k0:k0 + kk_cur, n0:n0 + nw])
                            if kk_cur < kt:
                                if (kt - kk_cur) * nw >= 65536:
                                    _fast_zero(wt[kk_cur:kt, :nw])
                                else:
                                    wt[kk_cur:kt, :nw] = 0.0
                            wv = wt
                            w_static = False
                        x_static = reuse_x and x_direct
                        # ReLU 只在最后一个 K tile（完整部分和）上融合，避免跨 K 分块被提前截断。
                        cur_kernel = (relu_kernel if (relu and relu_kernel and k0 + kt >= k_eff)
                                      else use_kernel)
                        static_names = (("w",) if w_static else ()) + (
                            ("x",) if x_static else ()) + (
                            ("b",) if first_b_static else ())
                        # Z14-6：ki>0 的 b 已外部绑定到上一 K 槽位输出 USM，
                        # 直接读片上部分和，不再从 host feed 拷贝。
                        prev_key = (use_kernel if ki == 1
                                    else (use_kernel, ki - 1)) if ki > 0 else None
                        acc = self._call(
                            cur_kernel, _slot=ki,
                            _static=(static_names or None),
                            _no_b=ki > 0, _b_prev=prev_key,
                            x=xv, w=wv, b=acc)
                        first_b_static = False
                    if rows * nw >= 65536:
                        _fast_copy(out[r0:r0 + rows, n0:n0 + nw], acc[:rows, :nw])
                    else:
                        out[r0:r0 + rows, n0:n0 + nw] = acc[:rows, :nw]
            res = out.reshape(lead + (n,))
            if relu and relu_kernel is None:
                res = self._unary("relu", res)
            return res
        # 回退：旧 manifest 无多行档位，或 m_rows<4 且只有大 M 档位时走单行 linear
        if mt_kernel is not None and m_rows >= 4:
            mt = max(1, self.mt)
            for r0 in range(0, m_rows, mt):
                rows = min(mt, m_rows - r0)
                for n0 in range(0, n, nt):
                    nw = min(nt, n - n0)
                    acc = np.zeros((mt, nt), np.float32)
                    if bias_rows is not None:
                        acc[:rows, :nw] = bias_rows[r0:r0 + rows, n0:n0 + nw]
                    if acc_rows is not None:
                        acc[:rows, :nw] += acc_rows[r0:r0 + rows, n0:n0 + nw]
                    for k0 in range(0, k_eff, kt):
                        kk_cur = min(kt, max(k - k0, 0))
                        xt = np.zeros((mt, kt), np.float32)
                        wt = np.zeros((kt, nt), np.float32)
                        if kk_cur > 0:
                            xt[:rows, :kk_cur] = x2[r0:r0 + rows, k0:k0 + kk_cur]
                            wt[:kk_cur, :nw] = w[k0:k0 + kk_cur, n0:n0 + nw]
                        acc = self._call(mt_kernel, x=xt, w=wt, b=acc)
                    out[r0:r0 + rows, n0:n0 + nw] = acc[:rows, :nw]
            res = out.reshape(lead + (n,))
            if relu:
                res = self._unary("relu", res)
            return res
        for row in range(m_rows):
            b_row = None if bias_rows is None else bias_rows[row]
            for n0 in range(0, n, nt):
                nw = min(nt, n - n0)
                # 第一个 K tile 用真实 bias 起步；后续 K tile 把上次的部分和当 bias
                # 传回内核（acc = x_tile @ w_tile + acc），累加也在 NPU 上完成。
                acc = np.zeros((1, nt), np.float32)
                if b_row is not None:
                    acc[0, :nw] = b_row[n0:n0 + nw]
                if acc_rows is not None:
                    acc[0, :nw] += acc_rows[row, n0:n0 + nw]
                for k0 in range(0, max(k, 1), kt):
                    kk = min(kt, max(k - k0, 0))
                    xt = np.zeros((1, kt), np.float32)
                    wt = np.zeros((kt, nt), np.float32)
                    if kk > 0:
                        xt[0, :kk] = x2[row, k0:k0 + kk]
                        wt[:kk, :nw] = w[k0:k0 + kk, n0:n0 + nw]
                    acc = self._call("linear", x=xt, w=wt, b=acc)
                out[row, n0:n0 + nw] = acc[0, :nw]
        res = out.reshape(lead + (n,))
        if relu:
            res = self._unary("relu", res)
        return res

    def _contig_matmul_b(self, arr: np.ndarray) -> np.ndarray:
        """Z13-4：同一 execute 内复用的非连续 batched MatMul B 只转连续一次。

        典型为注意力 K^T/V 转置视图被各 query chunk 重复作为 B 使用；缓存按
        数据地址+形状+步长命中，并在每次 execute 开头清空（语义保持函数式
        不可变，块内复用不跨图；总预算 128 MiB 防任意大图堆积）。
        """
        if arr.flags["C_CONTIGUOUS"]:
            return arr
        cache = self.__dict__.get("_b_contig_cache")
        if cache is None:
            return _fast_ascontiguous(arr)
        key = (arr.__array_interface__["data"][0], tuple(arr.shape),
               tuple(arr.strides), arr.dtype.str)
        hit = cache.get(key)
        if hit is not None and (hit[0] is arr or np.shares_memory(hit[0], arr)):
            return hit[1]
        c = _fast_ascontiguous(arr)
        nb = int(c.nbytes)
        if nb <= 64 * 1024 * 1024:
            used = self.__dict__.get("_b_contig_bytes", 0)
            if used + nb > 128 * 1024 * 1024:
                cache.clear()
                used = 0
            # 保存源视图引用，保证缓存生命周期内源内存地址不被复用。
            cache[key] = (arr, c)
            self._b_contig_bytes = used + nb
        return c

    def _matmul_f16(self, a: np.ndarray, b: np.ndarray, bias=None, acc=None,
                    _pre_scale: float = 1.0) -> np.ndarray:
        """Z41-5：f16 2D 权重 MatMul/Gemm（激活可 f16 直喂或 f32 转 f16）。"""
        araw = np.asarray(a)
        if araw.dtype == np.float16 and _pre_scale == 1.0:
            a = araw
        else:
            a = np.asarray(araw, dtype=np.float32)
            if _pre_scale != 1.0 and np.isfinite(_pre_scale):
                a = a * np.float32(_pre_scale)
        if b.ndim != 2:
            return self._matmul(a, b, bias, acc=acc)
        if a.ndim == 1:
            if a.shape[0] != b.shape[0]:
                return self._matmul(a, b.astype(np.float32), bias, acc=acc)
            res = self._linear_f16(a.reshape(1, -1), b, bias=bias, acc=acc)
            return res.reshape(b.shape[1])
        if a.shape[-1] != b.shape[0]:
            return self._matmul(a, b.astype(np.float32), bias, acc=acc)
        if a.ndim == 2:
            return self._linear_f16(a, b, bias=bias, acc=acc)
        lead = a.shape[:-1]
        rows = int(np.prod(lead))
        k = int(a.shape[-1])
        n = int(b.shape[1])
        bias2 = bias
        if bias is not None:
            bias = _f32(bias)
            if bias.ndim == 0 or bias.size == 1:
                bias2 = bias.reshape(())
            elif bias.shape == (n,) or bias.size == rows * n:
                bias2 = bias
            else:
                try:
                    bias2 = np.broadcast_to(bias, lead + (n,))
                except ValueError as exc:
                    raise UnsupportedOpError(
                        f"matmul bias 形状不支持：bias={bias.shape}, "
                        f"out={lead + (n,)}") from exc
        acc2 = None
        if acc is not None:
            ar_raw = np.asarray(acc)
            ar = ar_raw if ar_raw.dtype == np.float16 else _f32(acc)
            target = lead + (n,)
            if tuple(ar.shape) != target:
                try:
                    ar = np.broadcast_to(ar, target)
                except ValueError as exc:
                    raise UnsupportedOpError(
                        f"matmul residual 形状不支持：{ar.shape} vs {target}") from exc
            acc2 = np.ascontiguousarray(ar).reshape(rows, n)
        res = self._linear_f16(a.reshape(rows, k), b, bias=bias2, acc=acc2)
        return res.reshape(lead + (n,))

    def _matmul(self, a: np.ndarray, b: np.ndarray, bias=None, acc=None,
                _auto_scale: bool = True, _pre_scale: float = 1.0) -> np.ndarray:
        """通用 MatMul/Gemm：2D 权重走线性 tiling，batched 激活×激活按 batch 广播拆行。"""
        # 只统一 dtype，不强求连续：2D 权重常是 swapaxes 后的转置视图，
        # 整块 ascontiguousarray 会在每轮重复拷贝数 MB 权重（UNet 单块约 0.23s）。
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        if a.ndim < 1 or b.ndim < 1:
            raise UnsupportedOpError(f"MatMul 输入不能是标量：{a.shape} x {b.shape}")
        a_was_1d, b_was_1d = a.ndim == 1, b.ndim == 1
        if a_was_1d:
            a = a.reshape(1, -1)
        if b_was_1d:
            b = b.reshape(-1, 1)
        if _pre_scale != 1.0 and np.isfinite(_pre_scale):
            # Z13-2：把注意力 1/sqrt(d)（2 的幂）预乘到较小的矩阵乘操作数上，
            # 省掉后续 host softmax 对整张 score 的 mul_ 读写趟；只读原输入，
            # 新数组保持原广播/批量语义。
            if a.nbytes <= b.nbytes:
                a = a * np.float32(_pre_scale)
            else:
                b = b * np.float32(_pre_scale)
        bias_arr = _f32(bias) if bias is not None else None
        acc_arr = _f32(acc) if acc is not None else None
        # Z4-36b：所有 MatMul 路径统一做小幅度激活 2 的幂自适应放大（典型为
        # softmax 概率或未归一化注意力权重），避免 NPU f16 把 <6e-5 尾部落入
        # 次正规区被 flush。放大 A（同步放大 bias/acc）并在输出端除回，完全等价。
        scale_s = 1.0
        if _auto_scale and a.size:
            # Z13-2：大激活 max/min 扫描走 torch 并行 reduce（20–334 MB 约 3–4×），
            # 小数组保留 numpy（固定开销更低）；数值口径与 np.max/np.min 一致。
            amax = _fast_reduce_scalar(a, "max")
            # max>=0.25 时 |amax| 已足够大，不必再扫一遍 amin（长 softmax 的 ex 恒为 1）。
            if amax < 0.25:
                amin = _fast_reduce_scalar(a, "min")
                amax = max(abs(amax), abs(amin))
                if np.isfinite(amax) and 0.0 < amax < 0.25:
                    _e = int(np.floor(np.log2(16.0 / amax)))
                    if _e > 0:
                        scale_s = float(min(1024.0, 2.0 ** _e))
                        a = a * np.float32(scale_s)
                        if bias_arr is not None:
                            bias_arr = bias_arr * np.float32(scale_s)
                        if acc_arr is not None:
                            acc_arr = acc_arr * np.float32(scale_s)
        pending_acc = acc_arr
        if a.ndim == 2 and b.ndim == 2:
            res = self._linear(a, b, bias_arr, acc=pending_acc)
            pending_acc = None
        elif b.ndim == 2 and a.ndim >= 3:
            # Z4-14：(..., M, K) @ 2D 权重 (K, N) 合并全部前导维一次 _linear。
            # 之前把倒数第二维当成 batch 逐个调用 _linear（如 (1,16,16,640) 被拆成
            # 16 次 M=16 的小线性，proj_in/proj_out 共 64 次内核调用），这里直接
            # 展平成 (prod(lead), K)，仍走同一套零编译 tiling 选型。
            rows = int(np.prod(a.shape[:-1]))
            k = int(a.shape[-1])
            n = int(b.shape[1])
            if b.shape[0] != k:
                raise UnsupportedOpError(
                    f"MatMul K 不匹配：{a.shape} x {b.shape}")
            bias2 = None
            if bias_arr is not None:
                if bias_arr.ndim == 0 or bias_arr.size == 1:
                    bias2 = bias_arr.reshape(())
                elif bias_arr.shape == (n,):
                    bias2 = bias_arr
                elif bias_arr.size == rows * n:
                    bias2 = bias_arr.reshape(rows, n)
                else:
                    raise UnsupportedOpError(
                        f"matmul bias 形状不支持：bias={bias_arr.shape}, "
                        f"out={a.shape[:-1] + (n,)}")
            acc2 = None
            if pending_acc is not None:
                target = a.shape[:-1] + (n,)
                ar = pending_acc
                if tuple(ar.shape) != target:
                    try:
                        ar = np.broadcast_to(ar, target)
                    except ValueError as exc:
                        raise UnsupportedOpError(
                            f"matmul residual 形状不支持：{ar.shape} vs {target}") from exc
                acc2 = np.ascontiguousarray(ar).reshape(rows, n)
                pending_acc = None
            res = self._linear(a.reshape(rows, k), b, bias2,
                               acc=acc2).reshape(a.shape[:-1] + (n,))
        else:
            batch_shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
            # Z12-1：形状已匹配时保留原可写视图；np.broadcast_to 即使 shape 不变
            # 也返回只读视图，会让后续 _fast_ascontiguous 失去 torch 快速路径。
            a_target = batch_shape + a.shape[-2:]
            b_target = batch_shape + b.shape[-2:]
            A = a if tuple(a.shape) == tuple(a_target) else np.broadcast_to(a, a_target)
            B = b if tuple(b.shape) == tuple(b_target) else np.broadcast_to(b, b_target)
            m, n = a.shape[-2], b.shape[-1]
            k = a.shape[-1]
            if b.shape[-2] != k:
                raise UnsupportedOpError(
                    f"MatMul K 不匹配：{a.shape} x {b.shape}")
            res = None
            # batched MatMul 加速：把 (batch..., M, K) @ (batch..., K, N) 摊平成
            # B 个独立二维 MatMul，用预编译 3D batched 内核一次算完，避免逐 batch
            # 拆成几十次单头 linear 命令；无 bias 且能装进某个固定 tile 时启用，
            # 其余形状/带 bias 情况保底走原逐 batch 路径。
            batch_elems = int(np.prod(batch_shape)) if batch_shape else 1
            # 前导 batch 维全为 1（如 (1,64,1280) @ 2D 权重的 F.linear）直接
            # 降成 2D _linear：避免走逐 batch 回退时把整份转置权重
            # ascontiguousarray 拷一遍（UNet 单块约 0.34s 纯重复拷贝）。
            if batch_elems == 1:
                if bias_arr is None:
                    bias2 = None
                elif bias_arr.ndim == 0 or bias_arr.size == 1:
                    bias2 = bias_arr.reshape(())
                elif bias_arr.size == n:
                    bias2 = bias_arr.reshape(n)
                elif bias_arr.size == m * n:
                    bias2 = bias_arr.reshape(m, n)
                else:
                    bias2 = bias_arr
                acc2 = None
                if pending_acc is not None:
                    target = batch_shape + (m, n)
                    ar = pending_acc
                    if tuple(ar.shape) != target:
                        try:
                            ar = np.broadcast_to(ar, target)
                        except ValueError as exc:
                            raise UnsupportedOpError(
                                f"matmul residual 形状不支持：{ar.shape} vs {target}") from exc
                    acc2 = np.ascontiguousarray(ar).reshape(m, n)
                    pending_acc = None
                res = self._linear(a.reshape(m, k), b.reshape(k, n), bias2,
                                   acc=acc2)
                res = res.reshape(batch_shape + (m, n))
            elif bias_arr is None and batch_elems >= 1 and getattr(self, "_bmm_opts", None):
                # Z9-2：既有 3D batched bmm 内核（固定 B/M/K/N tile）除了整块
                # 单次命中，也可按通用 M/N 分块填充复用：K 只需 <= k0（K 维不拆，
                # 避免跨块累加）；任意 M/N 用尾部补零切成 ceil(M/m0)×ceil(N/n0)
                # 次调用，按「填充后总算量最小、其次调用次数最少」选档。
                pick = None
                pick_key = None
                for (bk, b0, m0, k0, n0) in self._bmm_opts:
                    if batch_elems <= b0 and k <= k0:
                        mt = (m + m0 - 1) // m0
                        nt = (n + n0 - 1) // n0
                        padded_vol = b0 * (mt * m0) * k0 * (nt * n0)
                        key = (padded_vol, mt * nt)
                        if pick_key is None or key < pick_key:
                            pick = (bk, b0, m0, k0, n0)
                            pick_key = key
                if pick is not None:
                    bk, b0, m0, k0, n0 = pick
                    # Z13-5：A 非连续时不再先整块 contiguous 再拷进 bx（两次搬运）；
                    # 优先零拷贝视图拿到 (batch,M,K)，_fast_copy 直接把跨步源拷入
                    # 持久 bx 缓冲（torch copy_ 原生支持跨步源）。仅当无法视图时回退。
                    ax = None
                    bshape = tuple(A.shape[:-2])
                    if bshape == (batch_elems,):
                        ax = A
                    elif len(bshape) >= 1 and all(d == 1 for d in bshape[:-1]):
                        ax = A[(0,) * (len(bshape) - 1)]
                    if ax is None:
                        try:
                            ax = np.reshape(A, (batch_elems, m, k), copy=False)
                        except (ValueError, TypeError):
                            ax = _fast_ascontiguous(A).reshape(batch_elems, m, k)
                    bwc = self._contig_matmul_b(B).reshape(batch_elems, k, n)
                    bx = self._scratch_buf(("bmm_bx", b0, m0, k0), (b0, m0, k0))
                    bw = self._scratch_buf(("bmm_bw", b0, k0, n0), (b0, k0, n0))
                    # Z12-1：输出整块优先用 torch.empty（CPU 缓存分配器复用已触页
                    # 内存，334 MB 拼装冷页 42–46 ms → 复用后约 17 ms）；numpy 视图
                    # 零拷贝返回且由张量保活。torch 不可用/异常回退 np.empty。
                    out2_t = None
                    try:
                        tm = _torch_mod()
                        out2_t = tm.empty((batch_elems, m, n), dtype=tm.float32)
                        out2 = out2_t.numpy()
                    except Exception:  # noqa: BLE001
                        out2_t = None
                        out2 = np.empty((batch_elems, m, n), np.float32)
                    for mi in range(0, m, m0):
                        mm = min(m0, m - mi)
                        _fast_copy(bx[:batch_elems, :mm, :k], ax[:, mi:mi + mm, :])
                        if mm < m0:
                            bx[:batch_elems, mm:m0, :k] = 0.0
                        if k < k0:
                            bx[:batch_elems, :mm, k:k0] = 0.0
                        for ni in range(0, n, n0):
                            nn = min(n0, n - ni)
                            _fast_copy(bw[:batch_elems, :k, :nn],
                                       bwc[:, :, ni:ni + nn])
                            if nn < n0:
                                bw[:batch_elems, :k, nn:n0] = 0.0
                            if k < k0:
                                bw[:batch_elems, k:k0, :nn] = 0.0
                            y = self._call(bk, x=bx, w=bw).reshape(b0, m0, n0)
                            y_t = None
                            if out2_t is not None:
                                try:
                                    tm = _torch_mod()
                                    yr = y if y.flags.writeable else y.view()
                                    if not y.flags.writeable:
                                        yr.setflags(write=True)
                                    y_t = tm.from_numpy(yr)
                                except Exception:  # noqa: BLE001
                                    y_t = None
                            if y_t is not None:
                                out2_t[:batch_elems, mi:mi + mm, ni:ni + nn].copy_(
                                    y_t[:batch_elems, :mm, :nn])
                            else:
                                _fast_copy(out2[:, mi:mi + mm, ni:ni + nn],
                                           y[:batch_elems, :mm, :nn])
                    res = out2.reshape(batch_shape + (m, n))
            if res is None:
                out = _alloc_f32(batch_shape + (m, n))
                simple_bias = bias_arr is None
                if bias_arr is not None:
                    if bias_arr.ndim == 0 or bias_arr.shape == (n,):
                        simple_bias = True
                    elif bias_arr.shape not in (batch_shape + (n,), batch_shape + (m, n)):
                        raise UnsupportedOpError(
                            f"batched MatMul bias 形状不支持：bias={bias_arr.shape}, out={batch_shape + (m, n)}")
                if batch_elems > 1 and not B.flags["C_CONTIGUOUS"]:
                    # Z13-5：逐 batch 回退（典型为注意力逐 head AV）先把跨步 B
                    # 统一转连续一次并走 _contig_matmul_b 缓存，避免每个 head 在
                    # _linear 内重复走 _linear_weight_c 拷贝/缓存查找。
                    B = self._contig_matmul_b(B)
                for idx in np.ndindex(batch_shape):
                    bslice = bias_arr
                    if bias_arr is not None and not simple_bias:
                        bslice = bias_arr[idx]
                    # Z13-1：直接写最终输出切片，省掉每 batch 分配 + 整块赋值拷贝。
                    self._linear(
                        A[idx],
                        B[idx],
                        bslice,
                        out=out[idx],
                    )
                res = out
        if a_was_1d:
            res = np.squeeze(res, axis=-2)
        if b_was_1d:
            res = np.squeeze(res, axis=-1)
        if pending_acc is not None:
            # 仅批量 >1 的通用 batched 回退路径会保留 pending_acc；语义仍等价，
            # 只是没有并进 linear 累加器（主路径 2D / 前导维全 1 已零 extra add）。
            res = self._binary("add", res, pending_acc)
        if scale_s != 1.0:
            res = res / np.float32(scale_s)
        return np.asarray(res, dtype=np.float32)

    @staticmethod
    def _host_postdiv_softmax(rows: np.ndarray, scale: float = 1.0,
                              inplace: bool = False):
        """Z10-1：host f32 算后除 softmax（任意形状/宽度，torch CPU 多线程）。

        返回 (ex, den)，满足 ex=exp(x*scale - max)，den=sum(ex, last_dim)；
        保持 Z9 的「先指数、后除分母」数值口径，调用方再算 ex@V / den。
        torch 可用时零拷贝 from_numpy 走并行 mul/sub_/exp_/sum（1080p 长 key
        约比 numpy 快 5×）；torch 不可用或异常时回退 numpy 通用实现。
        `inplace=True` 时在调用方确认独占的可写连续数组上原地缩放/指数，省一份整张量复制。
        """
        arr = _f32(rows)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        sc = float(scale)
        can_inplace = bool(inplace and arr.flags["C_CONTIGUOUS"] and arr.flags.writeable)
        mutated = False
        try:
            import torch
            t = torch.from_numpy(arr)
            if can_inplace:
                # Z12-4：原地路径按行分块（约 2M 元素/8 MB，留在 CPU LLC 内），
                # 减少 5 趟整张量 DRAM 往返；块大小向下取 2 的幂（最多 1024 行，
                # 任意宽度/行数通用）。逐行 amax/sub/exp/sum 与整块路径逐位一致。
                mutated = True  # 进入原地路径后输入随时可能已被改写
                width = int(t.shape[-1]) if t.ndim >= 1 else 0
                if width > 0 and t.numel() > 4194304:
                    flat = t.view(-1, width)
                    rows_total = flat.shape[0]
                    rows_per = max(1, 2097152 // width)
                    rows_per = 1 << (rows_per.bit_length() - 1)
                    if rows_per > 1024:
                        rows_per = 1024
                    if rows_per >= 1 and rows_total > rows_per:
                        den_parts = []
                        for i in range(0, rows_total, rows_per):
                            c = flat[i:i + rows_per]
                            if sc != 1.0:
                                c.mul_(sc)
                            c.sub_(c.amax(dim=-1, keepdim=True))
                            torch.exp_(c)
                            den_parts.append(c.sum(dim=-1, keepdim=True))
                        den = torch.cat(den_parts, 0).reshape(t.shape[:-1] + (1,))
                        return t.numpy(), den.numpy()
                ex = t if sc == 1.0 else t.mul_(sc)
                ex.sub_(ex.amax(dim=-1, keepdim=True))
                torch.exp_(ex)
                den = ex.sum(dim=-1, keepdim=True)
                return ex.numpy(), den.numpy()
            ex = t.clone() if sc == 1.0 else t.mul(sc)
            ex.sub_(ex.amax(dim=-1, keepdim=True))
            torch.exp_(ex)
            den = ex.sum(dim=-1, keepdim=True)
            return ex.numpy(), den.numpy()
        except Exception:  # noqa: BLE001 - torch 缺省/异常时保持 numpy 口径
            if mutated:
                raise  # 原地路径已改写输入，不能再用同一 arr 回退重算
            if can_inplace:
                ex = arr
                if sc != 1.0:
                    ex *= np.float32(sc)
            elif sc != 1.0:
                ex = np.multiply(arr, np.float32(sc), dtype=np.float32)
            else:
                ex = arr.copy()
            ex -= ex.max(axis=-1, keepdims=True)
            np.exp(ex, out=ex)
            den = ex.sum(axis=-1, keepdims=True, dtype=np.float32)
            return ex, den

    @staticmethod
    def _host_norm_softmax_scaled(rows: np.ndarray, scale: float = 1.0,
                                  inplace: bool = False):
        """Z13-5：host 归一化 softmax × 2 的幂缩放（torch 行级融合内核）。

        返回 (p_scaled, S)，其中 p=softmax(rows*scale)，S 为不超过 4096 的
        2 的幂，p_scaled=p*S 用于喂给 NPU MatMul 保住小概率尾部的动态范围，
        调用方最后把 MatMul 输出除以 S 即与原「算后除」口径数学等价。
        torch.softmax(out=...) 单次行级融合读写，比逐趟 chunk 原地 amax/sub/
        exp/sum 少多次整张量 DRAM 往返。非可写/异常返回 None 走旧路径。
        """
        arr = _f32(rows)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = _fast_ascontiguous(arr)
        if arr.ndim < 1 or arr.shape[-1] <= 0:
            return None
        sc = float(scale)
        width = int(arr.shape[-1])
        # 取约等于宽度的 2 的幂并封顶 4096：p*S 的均值/典型值与未归一化
        # ex 同量级（宽 8160 时 S=4096），且 one-hot 最大 p*S<=4096 不溢出。
        s_attn = 1 << min(12, max(0, (width - 1).bit_length()))
        try:
            import torch
            t = torch.from_numpy(arr)
            if sc != 1.0:
                src_t = t.mul(sc)
            else:
                src_t = t
            if (src_t is t and inplace and arr.flags["C_CONTIGUOUS"]
                    and arr.flags.writeable):
                torch.softmax(t, dim=-1, out=t)
                p = t
            else:
                p = torch.softmax(src_t, dim=-1)
            p.mul_(float(s_attn))
            return p.numpy(), float(s_attn)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _host_softmax_rows(rows: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """Z9-1：host f32 原地 softmax（任意宽度/任意行数的通用快速路径）。

        只申请一份与输入同大的临时缓冲，按行原地完成 max/sub/scale/exp/sum/div；
        相对多趟 NPU 逐元素+分层归约链减少反复 host↔设备搬运，同时 f32 指数与
        归一化与 torch f32 参考一致（长序列尾部不会被 f16 下溢/除法 flush）。
        """
        arr = np.asarray(rows, dtype=np.float32)
        if arr.ndim != 2:
            arr = arr.reshape(1, -1)
        nrows, width = int(arr.shape[0]), int(arr.shape[1])
        if nrows == 0 or width == 0:
            return np.empty((nrows, width), np.float32)
        sc = float(scale)
        if sc > 0.0 and np.isfinite(sc):
            # 正缩放不改变 argmax：先用原始行最大值做减法，再乘 scale，省一趟乘后取 max。
            rmax = np.max(arr, axis=1, keepdims=True)
            work = np.subtract(arr, rmax, dtype=np.float32)
            if sc != 1.0:
                work *= np.float32(sc)
        else:
            work = np.array(arr, dtype=np.float32, order="C", copy=True)
            if sc != 1.0:
                work *= np.float32(sc)
            work -= np.max(work, axis=1, keepdims=True)
        np.exp(work, out=work)
        den = np.sum(work, axis=1, keepdims=True, dtype=np.float32)
        np.divide(work, den, out=work)
        return work

    def _softmax(self, x: np.ndarray, axis: int = -1, scale=None, mask=None) -> np.ndarray:
        x = _f32(x)
        if x.ndim < 1:
            raise UnsupportedOpError("softmax 输入至少需要 1 维")
        axis = _norm_axis(axis, x.ndim)
        work = x if axis == x.ndim - 1 else np.ascontiguousarray(np.moveaxis(x, axis, -1))
        shape = work.shape
        width = shape[-1]
        if width <= 0:
            raise UnsupportedOpError(f"softmax 归约宽度必须 >0，得到 {x.shape}")
        rows = work.reshape(-1, width)
        vec = self.vec
        done = False
        if scale is not None:
            sc_arr = np.asarray(scale, np.float32).reshape(1)
            sc_kind = f"softmax_scale_w{width}"
            if mask is not None and self._by_kind.get(f"softmax_scale_mask_w{width}") is not None:
                # Z4-23：x*scale + mask + Softmax 三合一（CLIP-L 因果注意力）。
                mask_kind = f"softmax_scale_mask_w{width}"
                # Z4-24：行数超过宽行内核一半时优先用 2560 行整批 mask Softmax
                # （CLIP-G 1540 行由 7 次/层降为 1 次；CLIP-L 924 行仍走 256 行档 4 次）。
                wide_mask_kind = f"{mask_kind}_r2560"
                wide_mask_rec = self._by_kind.get(wide_mask_kind)
                if wide_mask_rec is not None:
                    wshape = wide_mask_rec[1].get("inputs", {}).get("x") or []
                    wide_rows = int(wshape[0]) if len(wshape) == 2 else 0
                    if wide_rows > 0 and rows.shape[0] > wide_rows // 2:
                        mask_kind = wide_mask_kind
                rec = self._by_kind[mask_kind][1]
                shape_in = rec.get("inputs", {}).get("x") or []
                tile_rows = int(shape_in[0]) if len(shape_in) == 2 else 0
                pad_w = int(shape_in[1]) if len(shape_in) == 2 else 0
                if tile_rows > 0 and pad_w >= width:
                    m_arr = np.asarray(mask, np.float32)
                    if m_arr.shape != x.shape:
                        try:
                            m_arr = np.broadcast_to(m_arr, x.shape)
                        except ValueError as exc:
                            raise UnsupportedOpError(
                                f"softmax mask 形状不支持广播：{m_arr.shape} -> {x.shape}") from exc
                    if axis != x.ndim - 1:
                        m_arr = np.ascontiguousarray(np.moveaxis(m_arr, axis, -1))
                    mrows = m_arr.reshape(-1, width)
                    sf = float(sc_arr[0])
                    pad_val = -100.0 / sf if abs(sf) > 1e-12 else -100.0
                    out = _alloc_f32(rows.shape)
                    bx = self._scratch_buf(
                        f"softmax_sm_x_{width}_{tile_rows}", (tile_rows, pad_w))
                    bm = self._scratch_buf(
                        f"softmax_sm_m_{width}_{tile_rows}", (tile_rows, pad_w))
                    if pad_w > width:
                        bx[:, width:] = pad_val
                        bm[:, width:] = 0.0
                    for r0 in range(0, rows.shape[0], tile_rows):
                        rr = min(tile_rows, rows.shape[0] - r0)
                        bx[:rr, :width] = rows[r0:r0 + rr]
                        bm[:rr, :width] = mrows[r0:r0 + rr]
                        if rr < tile_rows:
                            bx[rr:, :width] = 0.0
                            bm[rr:, :width] = 0.0
                        y = np.asarray(self._call(mask_kind, x=bx, s=sc_arr, m=bm), np.float32)
                        out[r0:r0 + rr] = y[:rr, :width]
                    done = True
            if not done and self._by_kind.get(sc_kind) is not None:
                # Z4-16：行数 >= 宽行内核一半时优先用 2560 行整批内核（SDXL 10 头×256 行
                # 从 10 次调用降为 1 次；小批量仍走 256 行内核，未命中宽度仍回退通用链）。
                wide_kind = f"{sc_kind}_r2560"
                wide_rec = self._by_kind.get(wide_kind)
                if wide_rec is not None:
                    wshape = wide_rec[1].get("inputs", {}).get("x") or []
                    wide_rows = int(wshape[0]) if len(wshape) == 2 else 0
                    if wide_rows > 0 and rows.shape[0] > wide_rows // 2:
                        sc_kind = wide_kind
                # Z4-14：融合 x*s + Softmax 单内核（s 为运行期标量端口），
                # 注意力分数缩放（1/sqrt(d_head)）不再单独发 mul 命令。
                rec = self._by_kind[sc_kind][1]
                shape_in = rec.get("inputs", {}).get("x") or []
                tile_rows = int(shape_in[0]) if len(shape_in) == 2 else 0
                pad_w = int(shape_in[1]) if len(shape_in) == 2 else 0
                if tile_rows > 0 and pad_w >= width:
                    sf = float(sc_arr[0])
                    pad_val = -100.0 / sf if abs(sf) > 1e-12 else -100.0
                    out = _alloc_f32(rows.shape)
                    bx = self._scratch_buf(
                        f"softmax_scale_x_{width}_{tile_rows}", (tile_rows, pad_w))
                    if pad_w > width:
                        bx[:, width:] = pad_val
                    for r0 in range(0, rows.shape[0], tile_rows):
                        rr = min(tile_rows, rows.shape[0] - r0)
                        bx[:rr, :width] = rows[r0:r0 + rr]
                        if rr < tile_rows:
                            bx[rr:, :width] = 0.0
                        y = np.asarray(self._call(sc_kind, x=bx, s=sc_arr), np.float32)
                        out[r0:r0 + rr] = y[:rr, :width]
                    done = True
            if not done:
                if mask is None:
                    # Z9-1：未命中固定宽度融合内核的任意宽度，大张量直接走 host f32
                    # 原地 softmax（单份临时缓冲，省去多趟 NPU 逐元素/归约往返）。
                    out = self._host_softmax_rows(rows, float(sc_arr[0]))
                    done = True
                else:
                    # 保留带 mask 且无融合内核时的旧路径（先缩放再走通用 softmax）。
                    rows = self._binary("mul", rows, np.asarray(float(sc_arr[0]), np.float32))
        if not done:
            if width == vec and rows.shape[0] == 1:
                # 单行 64 宽常见场景直接走预编译融合 softmax 内核（1 次 kernel 调用）。
                out = self._call("softmax", x=rows).reshape(1, vec).copy()
            elif self._by_kind.get(f"softmax_w{width}") is not None:
                # Z4-13：命中固定列宽融合 softmax 内核（axis=1，每次最多 tile_rows 行）。
                # 列宽不等于内核列宽时（如 77→80）右侧 padding 置 -100，exp 下溢为 0，
                # 不改变真实列的概率归一化；切片只回填真实列。
                rec = self._by_kind[f"softmax_w{width}"][1]
                shape_in = rec.get("inputs", {}).get("x") or []
                tile_rows = int(shape_in[0]) if len(shape_in) == 2 else 0
                pad_w = int(shape_in[1]) if len(shape_in) == 2 else 0
                if tile_rows > 0 and pad_w >= width:
                    out = _alloc_f32(rows.shape)
                    bx = self._scratch_buf(f"softmax_x_{width}", (tile_rows, pad_w))
                    if pad_w > width:
                        bx[:, width:] = -100.0
                    for r0 in range(0, rows.shape[0], tile_rows):
                        rr = min(tile_rows, rows.shape[0] - r0)
                        bx[:rr, :width] = rows[r0:r0 + rr]
                        if rr < tile_rows:
                            bx[rr:, :width] = 0.0
                        y = np.asarray(self._call(f"softmax_w{width}", x=bx), np.float32)
                        out[r0:r0 + rr] = y[:rr, :width]
                else:
                    # Z9-1：任意宽度 host f32 原地 softmax，单份缓冲且与参考一致。
                    out = self._host_softmax_rows(rows, 1.0)
            else:
                # 任意宽度同样走 host f32 原地 softmax（对全部行一次处理，
                # 不再发多趟 NPU max/sub_exp/sum 往返命令）。
                out = self._host_softmax_rows(rows, 1.0)
        res = out.reshape(shape)
        if axis != x.ndim - 1:
            res = np.moveaxis(res, -1, axis)
        return np.ascontiguousarray(res)

    def _norm_params(self, scale, bias, x: np.ndarray, rows: int, width: int):
        def _one(p, name: str) -> np.ndarray:
            p = _f32(p)
            if p.ndim == 0 or p.size == 1:
                return np.full((rows, width), float(p.reshape(-1)[0]), np.float32)
            if p.size == width:
                return np.broadcast_to(p.reshape(1, width), (rows, width))
            if p.shape == x.shape:
                return p.reshape(rows, width)
            if p.shape == (rows, width):
                return p
            raise UnsupportedOpError(
                f"layernorm {name} 形状不支持：{p.shape}，x={x.shape}，归一化宽度={width}")
        return _one(scale, "scale"), _one(bias, "bias")

    def _layernorm(self, x: np.ndarray, scale: np.ndarray, bias: np.ndarray,
                   axis: int = -1, epsilon: float = 1e-5) -> np.ndarray:
        x = _f32(x)
        if x.ndim < 1:
            raise UnsupportedOpError("layernorm 输入至少需要 1 维")
        axis = _norm_axis(axis, x.ndim)
        # LayerNormalization 的 axis 是 normalized_shape 的起始维：axis..end 全部
        # 拉平为归约宽度，前面各维作为独立行。
        width = int(np.prod(x.shape[axis:]))
        if width <= 0:
            raise UnsupportedOpError(f"layernorm 归一化宽度必须 >0，得到 {x.shape}")
        rows = x.reshape(-1, width)
        vec = self.vec
        eps = float(epsilon)
        if width == vec and abs(eps - 1e-5) <= 1e-12 and rows.shape[0] == 1:
            # 单行 64 宽 + 默认 eps 走预编译融合 LayerNormalization 内核。
            scale_rows, bias_rows = self._norm_params(scale, bias, x, 1, width)
            out = self._call(
                "layernorm", x=rows,
                scale=scale_rows[0].reshape(vec),
                bias=bias_rows[0].reshape(vec),
            ).reshape(1, vec).copy()
            return out.reshape(x.shape)
        ln_kind = f"layernorm_w{width}"
        # Z4-16：行数为 256 整数倍时可走 256 行整批内核（如 SDXL 640 宽 256 行 LN 由 2 次降为 1 次）
        wide_ln = f"{ln_kind}_r256"
        if (wide_ln in self._by_kind and rows.shape[0] >= 256
                and rows.shape[0] % 256 == 0):
            ln_kind = wide_ln
        if abs(eps - 1e-5) <= 1e-12 and ln_kind in self._by_kind:
            # Z4-7：宽隐藏维常见桶走预编译融合 LayerNormalization（128/256 行档），
            # 仅行不变 scale/bias（标量或长度=width）适用；每行独立参数或其他宽度回退分解链。
            def _row_const(p):
                p = _f32(p)
                if p.size == 1:
                    return np.full((width,), float(p.reshape(-1)[0]), np.float32)
                if p.size == width and (p.shape != x.shape or rows.shape[0] == 1):
                    return np.ascontiguousarray(p.reshape(width))
                return None
            svec = _row_const(scale)
            bvec = _row_const(bias)
            rec = self._by_kind[ln_kind][1]
            shape_in = rec.get("inputs", {}).get("x") or []
            if (svec is not None and bvec is not None and len(shape_in) == 2
                    and int(shape_in[1]) == width):
                tile_rows = int(shape_in[0])
                out = _alloc_f32(rows.shape)
                bx = self._scratch_buf(f"layernorm_x_{width}_{tile_rows}", (tile_rows, width))
                for r0 in range(0, rows.shape[0], tile_rows):
                    rr = min(tile_rows, rows.shape[0] - r0)
                    # Z13-2：满 tile 直接把连续行切片喂给内核，省掉先拷进
                    # bx scratch 再经 Graph feed 拷入 USM 的输入双拷贝；尾 tile
                    # 仍用 zero 补齐缓冲，任意行数保持通用。
                    if rr == tile_rows:
                        xin = rows[r0:r0 + rr]
                    else:
                        _fast_copy(bx[:rr], rows[r0:r0 + rr])
                        _fast_zero(bx[rr:])
                        xin = bx
                    y = self._call(ln_kind, x=xin, scale=svec, bias=bvec)
                    _fast_copy(out[r0:r0 + rr], np.asarray(y, np.float32)[:rr])
                return out.reshape(x.shape)
        scale_rows, bias_rows = self._norm_params(scale, bias, x, rows.shape[0], width)
        # 任意宽度/任意 epsilon：整批行一起走分层多行归约 + 广播逐元素/仿射内核。
        # 相比逐行逐 64 宽 tile 组合，内核命令数从 O(rows*width/64) 降到个位数级。
        rsum = self._reduce_with_axes(rows, [1], 1, "sum")
        mean = self._div_scalar_safe(rsum, width)
        centered = self._binary("sub", rows, mean)
        sq = self._binary("mul", centered, centered)
        vsum = self._reduce_with_axes(sq, [1], 1, "sum")
        var = self._div_scalar_safe(vsum, width)
        normed = self._norm_div(centered, var, eps)
        out = self._binary("mul", normed, scale_rows)
        out = self._binary("add", out, bias_rows)
        return out.reshape(x.shape)

    # ------------------------------------------------------------ 归约/形状/索引原语
    def _elu_alpha(self, x: np.ndarray, alpha: float) -> np.ndarray:
        """任意 alpha 的 ELU 分解：max(x,0) + alpha*(exp(min(x,0))-1)。"""
        x0 = _f32(x)
        zero = np.float32(0.0)
        pos = self._binary("max", x0, zero)
        neg = self._binary("min", x0, zero)
        expm1 = self._binary("sub", self._unary("exp", neg), np.float32(1.0))
        return self._binary("add", pos, self._binary("mul", expm1, np.float32(alpha)))

    def _param_unary(self, t: str, x: np.ndarray, attrs: dict) -> np.ndarray:
        """参数化激活：标准参数走融合内核，任意参数用已有零编译算子通用分解。"""
        if t == "HardSigmoid":
            alpha = float(attrs.get("alpha", 1.0 / 6.0))
            beta = float(attrs.get("beta", 0.5))
            if abs(alpha - 1.0 / 6.0) <= 1e-6 and abs(beta - 0.5) <= 1e-6:
                return self._unary("hardsigmoid", x)
            y = self._binary("mul", _f32(x), np.float32(alpha))
            y = self._binary("add", y, np.float32(beta))
            return self._clip(y, {"min": 0.0, "max": 1.0})
        if t == "LeakyRelu":
            alpha = float(attrs.get("alpha", 0.01))
            if abs(alpha - 0.01) <= 1e-6:
                return self._unary("leakyrelu", x)
            x0 = _f32(x)
            zero = np.float32(0.0)
            pos = self._binary("max", x0, zero)
            neg = self._binary("min", x0, zero)
            return self._binary("add", pos, self._binary("mul", neg, np.float32(alpha)))
        if t == "Elu":
            alpha = float(attrs.get("alpha", 1.0))
            if abs(alpha - 1.0) <= 1e-6:
                return self._unary("elu", x)
            return self._elu_alpha(x, alpha)
        if t == "Selu":
            alpha = float(attrs.get("alpha", 1.6732632423543772))
            gamma = float(attrs.get("gamma", 1.0507009873554805))
            if (abs(alpha - 1.6732632423543772) <= 1e-5
                    and abs(gamma - 1.0507009873554805) <= 1e-5):
                return self._unary("selu", x)
            return self._binary("mul", self._elu_alpha(x, alpha), np.float32(gamma))
        return self._unary(_UNARY_KINDS[t], x)

    def _clip(self, x: np.ndarray, attrs: dict) -> np.ndarray:
        y = _f32(x)
        lo = attrs.get("min", None)
        hi = attrs.get("max", None)
        if lo is not None:
            y = self._binary("max", y, np.float32(lo))
        if hi is not None:
            y = self._binary("min", y, np.float32(hi))
        return y.copy() if lo is None and hi is None else y

    def _mrow_reduce_flat(self, data: np.ndarray, mode: str) -> np.ndarray:
        """把 (N, VEC) 的每行 64 宽归约为长度 N 的向量（多行归约档位自动选型）。"""
        N = int(data.shape[0])
        out = np.empty(N, np.float32)
        if N == 0:
            return out
        opts = getattr(self, "_mrow_opts", {}).get(mode) or []
        best = None
        for (km, kind, cost) in opts:
            est = ((N + km - 1) // km) * cost
            if best is None or est < best[0]:
                best = (est, km, kind)
        if best is None:
            raise UnsupportedOpError(f"缺少多行归约内核：mode={mode}")
        _est, M, mk = best
        fill = {"sum": 0.0, "prod": 1.0,
                "max": -np.inf, "min": np.inf}[mode]
        sc = getattr(self, "_mrow_scratch", None)
        if sc is None:
            self._mrow_scratch = sc = {}
        skey = (M, mode, int(self.vec), self.vec)
        bx = sc.get(skey)
        if bx is None:
            bx = np.full((M, self.vec), fill, np.float32)
            sc[skey] = bx
        for r0 in range(0, N, M):
            rr = min(M, N - r0)
            bx[:rr, :self.vec] = data[r0:r0 + rr, :self.vec]
            part = self._call(mk, x=bx)
            out[r0:r0 + rr] = np.asarray(part, np.float32).reshape(M)[:rr]
        return out

    def _reduce_with_axes(self, x: np.ndarray, axes: list[int], keepdims: int,
                          mode: str) -> np.ndarray:
        x = _f32(x)
        ndim = x.ndim
        axes = sorted(set(axes))
        if not axes:
            # 标量 / 无归约轴：恒等（ReduceMean count=1）
            return x.copy()
        axis_set = set(axes)
        out_shape = (tuple(1 if i in axis_set else x.shape[i] for i in range(ndim))
                     if keepdims else
                     tuple(x.shape[i] for i in range(ndim) if i not in axis_set))
        if x.size == 0:
            red_size = int(np.prod([x.shape[i] for i in axes]))
            if red_size == 0:
                if mode == "sum":
                    return np.zeros(out_shape, np.float32)
                if mode == "prod":
                    return np.ones(out_shape, np.float32)
                raise UnsupportedOpError(
                    f"{mode} 归约空轴暂不支持：shape={x.shape}, axes={axes}")
            return np.empty(out_shape, np.float32)
        kept = [i for i in range(ndim) if i not in set(axes)]
        perm = kept + list(axes)
        work = x if perm == list(range(ndim)) else np.transpose(x, perm)
        kept_shape = tuple(x.shape[i] for i in kept)
        width = int(np.prod([x.shape[i] for i in axes]))
        if width <= 0:
            raise UnsupportedOpError(
                f"归约宽度为 0 暂不支持：shape={x.shape}, axes={axes}")
        rows = np.ascontiguousarray(work).reshape(-1, width)
        R = rows.shape[0]
        # Z26：NPU 归约内核按近似 f16 执行，sum 的输入若极小会被 flush 成 0、
        # 极大则中间部分和溢出。先用 2 的幂把整块归一到 [0.5,1) 再做 NPU 归约，
        # 结果在 host 用 ldexp 精确还原（不改变数学结果，只避开 f16 动态范围）。
        # prod 不做逐元素 2 的幂缩放：乘性缩放会按宽度指数放大/缩小乘积本身。
        scale_k = 0
        if mode == "sum" and rows.size:
            amax = float(np.max(np.abs(rows)))
            if np.isfinite(amax) and amax > 0.0:
                _, e = np.frexp(amax)
                scale_k = int(e)
                if scale_k:
                    rows = np.ldexp(rows.astype(np.float64), -scale_k).astype(np.float32)

        def _restore_range(res):
            if not scale_k:
                return res
            ex = scale_k
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                return np.ldexp(res.astype(np.float64), ex).astype(np.float32)
        # 任意大宽度（>VEC）分层多行归约：每次把一行切成若干 64 宽块，
        # 把所有 (行, 块) 一起交给 mrow 内核降到 1 个部分和，再对
        # ceil(W/64) 个部分和重复，直到宽度 <=VEC。GroupNorm 在
        # 512×(8..64)^2 等宽度下可把上万次逐行 reduce 降到几次内核调用。
        if (width > self.vec and mode in ("sum", "max", "min", "prod")
                and (getattr(self, "_mrow_opts", {}).get(mode) or [])):
            fill = {"sum": 0.0, "prod": 1.0,
                    "max": -np.inf, "min": np.inf}[mode]
            cur = rows
            # Z4-38：所有归约做第一层 64 宽 NPU 部分归约，随后在 host 合并。
            # 旧的多层 NPU 递推会把上一层部分和再次做近似 f16 累加（宽 inner
            # 求和/求积会溢出或丢精度），且 max/min 需要多轮往返内核；host
            # 合并只涉及总元素/64 个小标量，不改变主激活的 NPU 执行。
            Rc, Wc = cur.shape
            nch = (Wc + self.vec - 1) // self.vec
            if Wc % self.vec == 0:
                data = np.ascontiguousarray(cur).reshape(Rc * nch, self.vec)
            else:
                padded = np.full((Rc, nch * self.vec), fill, np.float32)
                padded[:, :Wc] = cur
                data = padded.reshape(Rc * nch, self.vec)
            vals = self._mrow_reduce_flat(data, mode).reshape(Rc, nch)
            if mode == "sum":
                out = vals.astype(np.float64).sum(axis=1).astype(np.float32)
            elif mode == "max":
                out = vals.max(axis=1)
            elif mode == "min":
                out = vals.min(axis=1)
            else:
                out = vals.astype(np.float64).prod(axis=1).astype(np.float32)
            res = out.reshape(kept_shape)
            if keepdims:
                kshape = tuple(1 if i in set(axes) else x.shape[i] for i in range(ndim))
                res = res.reshape(kshape)
            return _restore_range(res)
        # 多行归约内核（M=1024/4096/16384）：一次处理 M 行 × VEC 宽（要求
        # width<=VEC），按“调用数 × 单次耗时”与宽向量折叠/逐行归约比较取最省。
        if 1 < width <= self.vec and mode in ("sum", "max", "min", "prod"):
            opts = getattr(self, "_mrow_opts", {}).get(mode) or []
            fold_calls_est = (width - 1) * ((R + self.elem_vec - 1) // self.elem_vec)
            reduce_calls_est = R * ((width + self.vec - 1) // self.vec)
            best_mrow = None
            for (km, mk, cost) in opts:
                calls = (R + km - 1) // km
                est = calls * cost
                if best_mrow is None or est < best_mrow[0]:
                    best_mrow = (est, km, mk, calls)
            if (best_mrow is not None
                    and best_mrow[0] < fold_calls_est * 0.59
                    and best_mrow[0] < reduce_calls_est * 0.50):
                _est, M, mk, _calls = best_mrow
                fill = {"sum": 0.0, "prod": 1.0,
                        "max": -np.inf, "min": np.inf}[mode]
                # 复用按 (M, mode, width) 对齐的填充缓冲：未使用的列永久为 fill，
                # 每次只覆盖有效列，省去反复 np.full(4MB) 的写入开销。
                sc = getattr(self, "_mrow_scratch", None)
                if sc is None:
                    self._mrow_scratch = sc = {}
                skey = (M, mode, int(width), self.vec)
                bx = sc.get(skey)
                if bx is None:
                    bx = np.full((M, self.vec), fill, np.float32)
                    sc[skey] = bx
                flat = np.empty(R, np.float32)
                for r0 in range(0, R, M):
                    rr = min(M, R - r0)
                    bx[:rr, :width] = rows[r0:r0 + rr, :width]
                    part = self._call(mk, x=bx)
                    flat[r0:r0 + rr] = np.asarray(part, np.float32).reshape(M)[:rr]
                res = flat.reshape(kept_shape)
                if keepdims:
                    kshape = tuple(1 if i in set(axes) else x.shape[i] for i in range(ndim))
                    res = res.reshape(kshape)
                return _restore_range(res)
        # 选择调用次数更少的归约策略：逐行 reduce kernel，或沿宽度用逐元素
        # add/max/min/mul 宽向量内核折叠（大 R 小 width 时快几十倍）。
        reduce_calls = R * ((width + self.vec - 1) // self.vec)
        fold_calls = ((width - 1) * ((R + self.elem_vec - 1) // self.elem_vec)
                      if width > 1 else 0)
        if fold_calls and fold_calls < reduce_calls:
            fold_kind = {"sum": "add", "max": "max", "min": "min", "prod": "mul"}[mode]
            acc_arr = np.ascontiguousarray(rows[:, 0]).astype(np.float32, copy=True)
            for j in range(1, width):
                acc_arr = self._binary(fold_kind, acc_arr,
                                       np.ascontiguousarray(rows[:, j]))
            out = acc_arr
            res = out.reshape(kept_shape)
            if keepdims:
                kshape = tuple(1 if i in set(axes) else x.shape[i] for i in range(ndim))
                res = res.reshape(kshape)
            return _restore_range(res)
        kind = {"sum": "reduce_sum", "max": "reduce_max",
                "min": "reduce_min", "prod": "reduce_prod"}[mode]
        out = np.empty(rows.shape[0], np.float32)
        vec = self.vec
        for r in range(rows.shape[0]):
            row = rows[r]
            if mode == "sum":
                acc, pad = 0.0, 0.0
            elif mode == "prod":
                acc, pad = 1.0, 1.0
            elif mode == "max":
                acc, pad = -np.inf, None
            else:
                acc, pad = np.inf, None
            for s in range(0, width, vec):
                chunk = row[s:s + vec]
                m = chunk.size
                fill = float(chunk[0]) if pad is None else pad
                b = np.full((1, vec), fill, np.float32)
                b[0, :m] = chunk
                v = float(self._call(kind, x=b).reshape(-1)[0])
                if mode == "sum":
                    acc += v
                elif mode == "prod":
                    acc *= v
                elif mode == "max":
                    if v > acc:
                        acc = v
                else:
                    if v < acc:
                        acc = v
            out[r] = np.float32(acc)
        res = out.reshape(kept_shape)
        if keepdims:
            kshape = tuple(1 if i in set(axes) else x.shape[i] for i in range(ndim))
            res = res.reshape(kshape)
        return _restore_range(res)

    def _reduce_op(self, t: str, x: np.ndarray, attrs: dict) -> np.ndarray:
        x = _f32(x)
        raw_axes = attrs.get("axes", attrs.get("axis", None))
        if (raw_axes is not None and not _as_int_list(raw_axes)
                and int(attrs.get("noop_with_empty_axes", 0) or 0)):
            return x.copy()
        axes = _resolve_axes(raw_axes, x.ndim)
        keep = int(attrs.get("keepdims", attrs.get("keepdim", 1)))
        if t == "ReduceSum":
            return self._reduce_with_axes(x, axes, keep, "sum")
        if t == "ReduceMax":
            return self._reduce_with_axes(x, axes, keep, "max")
        if t == "ReduceMin":
            return self._reduce_with_axes(x, axes, keep, "min")
        if t == "ReduceProd":
            return self._reduce_with_axes(x, axes, keep, "prod")
        if t == "ReduceMean":
            count = int(np.prod([x.shape[i] for i in axes])) if axes else 1
            if count == 0:
                y = self._reduce_with_axes(x, axes, keep, "sum")
                return np.full(y.shape, np.nan, np.float32)
            y = self._reduce_with_axes(x, axes, keep, "sum")
            if y.size == 0:
                return y
            return self._div_scalar_safe(y, float(count))
        if t == "ReduceL2":
            if x.size == 0:
                y = self._reduce_with_axes(x, axes, keep, "sum")
                return self._unary("sqrt", y) if y.size else y
            sq = self._binary("mul", x, x)
            y = self._reduce_with_axes(sq, axes, keep, "sum")
            return y if y.size == 0 else self._unary("sqrt", y)
        raise UnsupportedOpError(f"未知归约算子 {t}")

    def _reshape(self, x: np.ndarray, shape) -> np.ndarray:
        if shape is None:
            raise UnsupportedOpError("Reshape 缺少目标 shape")
        dims = _as_int_list(shape)
        out = []
        infer_idx = -1
        for i, d in enumerate(dims):
            d = int(d)
            if d == 0:
                if i >= x.ndim:
                    raise UnsupportedOpError(
                        f"Reshape 第 {i} 维为 0 但输入 rank={x.ndim}：{dims}")
                d = int(x.shape[i])
            if d == -1:
                if infer_idx >= 0:
                    raise UnsupportedOpError(f"Reshape 多个 -1：{dims}")
                infer_idx = len(out)
            out.append(d)
        total = int(x.size)
        if infer_idx >= 0:
            known = 1
            for d in out:
                if d != -1:
                    known *= d
            if known == 0 or total % known != 0:
                raise UnsupportedOpError(f"Reshape 无法推断 -1：x={x.shape}, shape={dims}")
            out[infer_idx] = total // known
        if int(np.prod(out)) != total:
            raise UnsupportedOpError(f"Reshape 元素数不匹配：x={x.shape}, shape={dims}")
        return x.reshape(tuple(out))

    def _transpose(self, x: np.ndarray, attrs: dict) -> np.ndarray:
        if x.ndim == 0:
            return x
        perm_raw = attrs.get("perm", None)
        perm = list(reversed(range(x.ndim))) if perm_raw is None else _as_int_list(perm_raw)
        norm = []
        for p in perm:
            p = int(p)
            if p < 0:
                p += x.ndim
            if p < 0 or p >= x.ndim:
                raise UnsupportedOpError(f"Transpose perm 越界：{perm}")
            norm.append(p)
        if sorted(norm) != list(range(x.ndim)):
            raise UnsupportedOpError(f"Transpose perm 非合法排列：{perm}")
        return np.transpose(x, tuple(norm))

    def _squeeze(self, x: np.ndarray, attrs: dict) -> np.ndarray:
        raw = attrs.get("axes", attrs.get("axis", None))
        if raw is None or len(_as_int_list(raw)) == 0:
            return np.squeeze(x)
        axes = _resolve_axes(raw, x.ndim)
        for a in axes:
            if x.shape[a] != 1:
                raise UnsupportedOpError(
                    f"Squeeze 轴 {a} 大小不是 1：x={x.shape}, axes={axes}")
        return np.squeeze(x, axis=tuple(axes))

    def _unsqueeze(self, x: np.ndarray, attrs: dict) -> np.ndarray:
        raw = attrs.get("axes", attrs.get("axis", None))
        if raw is None:
            raise UnsupportedOpError("Unsqueeze 缺少 axes")
        raw_axes = _as_int_list(raw)
        out_ndim = x.ndim + len(raw_axes)
        if out_ndim == 0:
            return x.reshape((1,) * len(raw_axes))
        norm = []
        for a in raw_axes:
            a = int(a)
            if a < 0:
                a += out_ndim
            if a < 0 or a >= out_ndim:
                raise UnsupportedOpError(
                    f"Unsqueeze 轴越界：axes={raw_axes}, out_ndim={out_ndim}")
            if a in norm:
                raise UnsupportedOpError(f"Unsqueeze 轴重复：{raw_axes}")
            norm.append(a)
        return np.expand_dims(x, axis=tuple(sorted(norm)))

    def _flatten(self, x: np.ndarray, attrs: dict) -> np.ndarray:
        axis = int(attrs.get("axis", 1))
        if axis < 0:
            axis += x.ndim
        if axis < 0 or axis > x.ndim:
            raise UnsupportedOpError(f"Flatten axis 越界：axis={axis}, ndim={x.ndim}")
        tail = int(np.prod(x.shape[axis:])) if axis < x.ndim else 1
        return x.reshape(tuple(x.shape[:axis]) + (tail,))

    def _concat(self, args: list, attrs: dict) -> np.ndarray:
        if not args:
            raise UnsupportedOpError("Concat 输入为空")
        if len(args) == 1:
            return np.array(args[0], copy=True)
        x0 = np.asarray(args[0])
        axis = int(attrs.get("axis", 0))
        if x0.ndim == 0:
            raise UnsupportedOpError("Concat 输入不能是标量")
        if axis < 0:
            axis += x0.ndim
        if axis < 0 or axis >= x0.ndim:
            raise UnsupportedOpError(f"Concat axis 越界：axis={axis}")
        try:
            arrs = [np.asarray(a) for a in args]
            if sum(int(a.size) for a in arrs) >= 262144:
                t = _torch_mod()
                ts = [_np_to_torch(a) for a in arrs]
                if all(x is not None for x in ts):
                    return t.cat(ts, dim=axis).numpy()
            return np.concatenate(arrs, axis=axis)
        except (ValueError, RuntimeError) as exc:
            raise UnsupportedOpError(f"Concat 输入形状不兼容：{[np.asarray(a).shape for a in args]}，axis={axis}") from exc

    def _slice(self, x: np.ndarray, args: list, attrs: dict) -> np.ndarray:
        def pick(key, idx):
            if key in attrs and attrs[key] is not None:
                return attrs[key]
            if len(args) > idx and args[idx] is not None:
                return args[idx]
            return None
        starts = pick("starts", 1)
        ends = pick("ends", 2)
        axes_raw = pick("axes", 3)
        steps_raw = pick("steps", 4)
        if starts is None or ends is None:
            raise UnsupportedOpError("Slice 缺少 starts/ends")
        starts_l = _as_int_list(starts)
        ends_l = _as_int_list(ends)
        axes_l = (_as_int_list(axes_raw) if axes_raw is not None
                  else list(range(len(starts_l))))
        steps_l = (_as_int_list(steps_raw) if steps_raw is not None
                   else [1] * len(starts_l))
        if not (len(starts_l) == len(ends_l) == len(axes_l) == len(steps_l)):
            raise UnsupportedOpError(
                f"Slice 参数长度不一致：{len(starts_l)}/{len(ends_l)}/"
                f"{len(axes_l)}/{len(steps_l)}")
        sl = [slice(None)] * x.ndim
        for start, end, axis, step in zip(starts_l, ends_l, axes_l, steps_l):
            axis = int(axis)
            if axis < 0:
                axis += x.ndim
            if axis < 0 or axis >= x.ndim:
                raise UnsupportedOpError(f"Slice axis 越界：{axis}, ndim={x.ndim}")
            step = int(step)
            dim = x.shape[axis]
            try:
                s0, s1, s2 = slice(int(start), int(end), step).indices(dim)
            except ValueError as exc:
                raise UnsupportedOpError(
                    f"Slice step 非法：{step}（axis={axis}, dim={dim}）") from exc
            if s2 < 0 and s1 == -1:
                s1 = None  # indices() 用 -1 表示逆序切片越过下界，直接放进 slice 会被当成末元素
            sl[axis] = slice(s0, s1, s2)
        return np.asarray(x)[tuple(sl)]

    def _expand(self, x: np.ndarray, shape) -> np.ndarray:
        if shape is None:
            raise UnsupportedOpError("Expand 缺少目标 shape")
        dims = _as_int_list(shape)
        nd = max(x.ndim, len(dims))
        xs = [1] * (nd - x.ndim) + list(x.shape)
        ds = [1] * (nd - len(dims)) + [int(d) for d in dims]
        out = []
        for a, b in zip(xs, ds):
            if b == -1:
                out.append(a)
            elif a == 1:
                out.append(b)
            elif b == 1 or a == b:
                out.append(a)
            else:
                raise UnsupportedOpError(f"Expand 形状不可广播：x={x.shape}, shape={dims}")
        try:
            return np.array(np.broadcast_to(x.reshape(tuple(xs)), tuple(out)))
        except ValueError as exc:
            raise UnsupportedOpError(f"Expand 形状不可广播：x={x.shape}, shape={dims}") from exc

    def _tile(self, x: np.ndarray, reps) -> np.ndarray:
        if reps is None:
            raise UnsupportedOpError("Tile 缺少 repeats")
        return np.tile(x, _as_int_list(reps))

    def _pad(self, x: np.ndarray, args: list, attrs: dict) -> np.ndarray:
        pads_raw = attrs.get("pads", args[1] if len(args) > 1 else None)
        if pads_raw is None:
            raise UnsupportedOpError("Pad 缺少 pads")
        pads = _as_int_list(pads_raw)
        mode = str(attrs.get("mode", "constant")).lower()
        pad_modes = {
            "constant": "constant", "reflect": "reflect",
            "replicate": "edge", "edge": "edge", "wrap": "wrap",
            "symmetric": "symmetric",
        }
        if mode not in pad_modes:
            raise UnsupportedOpError(f"Pad mode={mode!r} 暂不支持")
        if len(pads) != 2 * x.ndim:
            raise UnsupportedOpError(f"Pad pads 长度应为 {2 * x.ndim}，得到 {len(pads)}")
        val_raw = attrs.get("value", None)
        if val_raw is None and len(args) > 2:
            val_raw = args[2]
        val = float(np.asarray(val_raw).reshape(-1)[0]) if val_raw is not None else 0.0
        nd = x.ndim
        begins, ends = pads[:nd], pads[nd:]
        crop = []
        pos_beg, pos_end = [], []
        for i, (b, e) in enumerate(zip(begins, ends)):
            b, e = int(b), int(e)
            c0, c1 = max(-b, 0), max(-e, 0)
            dim = x.shape[i]
            if c0 or c1:
                if c0 + c1 > dim:
                    raise UnsupportedOpError(f"Pad 负 padding 过度裁剪：dim={dim}, pads=({b},{e})")
                crop.append(slice(c0, dim - c1 if c1 else dim))
            else:
                crop.append(slice(None))
            pos_beg.append(max(b, 0))
            pos_end.append(max(e, 0))
        y = np.asarray(x)[tuple(crop)]
        try:
            if mode == "constant":
                return np.pad(y, tuple(zip(pos_beg, pos_end)), mode="constant",
                              constant_values=val)
            return np.pad(y, tuple(zip(pos_beg, pos_end)), mode=pad_modes[mode])
        except ValueError as exc:
            raise UnsupportedOpError(
                f"Pad mode={mode!r} 参数非法：shape={y.shape}, pads={pads_raw}") from exc

    def _linear_weight_c(self, w: np.ndarray) -> np.ndarray:
        """非 C 连续 2D linear 权重的 C 连续副本热缓存。

        导出图每次执行可能生成新的转置视图对象（同一底层缓冲区），因此按
        data_ptr+形状+步长作 key，并弱引用底层 base 数组失效；换权重/释放
        自动重建，零编译。
        """
        cache = getattr(self, "_linear_weight_cache", None)
        if cache is None:
            self._linear_weight_cache = cache = {}
        if isinstance(w, np.ndarray) and w.ndim == 2:
            data_ptr = int(w.__array_interface__["data"][0])
            key = (data_ptr, w.shape, w.strides, w.dtype.str)
            ent = cache.get(key)
            if ent is not None and ent[0]() is not None:
                return ent[1]
            base = w
            while isinstance(getattr(base, "base", None), np.ndarray):
                base = base.base
            if w.flags["F_CONTIGUOUS"] and w.shape[1] > 128:
                # 2D F→C 转置：torch 分块转置比 numpy 列块循环快约 3–4×。
                try:
                    import torch
                    wc = torch.from_numpy(np.asarray(w)).contiguous().numpy()
                except Exception:  # noqa: BLE001
                    wc = np.empty(w.shape, dtype=w.dtype)
                    for n0 in range(0, w.shape[1], 128):
                        n1 = min(w.shape[1], n0 + 128)
                        wc[:, n0:n1] = w[:, n0:n1]
            else:
                wc = np.ascontiguousarray(w)
            holder = [None]
            def _evict(_ref, _key=key, _cache=cache, _holder=holder):
                if _cache.get(_key) is _holder[0]:
                    _cache.pop(_key, None)
            entry = (weakref.ref(base, _evict), wc)
            holder[0] = entry
            cache[key] = entry
            return wc
        return np.ascontiguousarray(w)

    def _conv_weight_ohwi(self, w: np.ndarray, nhwc: bool = True) -> np.ndarray:
        """普通 Conv 权重 OIHW → (K, O) 的零重排热缓存（按原数组弱引用失效）。

        Z4-21：返回 **C 连续 (K, O)**（而不是转置视图）。Graph.run 每块把
        权重切片拷入设备端口；F 连续转置视图的逐元素 strided 赋值很慢
        （实测 64×2304×512 单次 4.28ms → C 连续 2.79ms）。缓存只在换权重
        时重排一次，仍然完全免编译。
        - nhwc=True：K 维顺序 (kh,kw,C)，搭配 NHWC 顺序 im2col；
        - nhwc=False：K 维顺序 (C,kh,kw)，搭配旧 NCHW 顺序 im2col。
        """
        cache = getattr(self, "_conv_weight_cache", None)
        if cache is None:
            self._conv_weight_cache = cache = {}
        if isinstance(w, np.ndarray) and w.ndim == 4:
            data_ptr = int(w.__array_interface__["data"][0])
            key = (id(w), data_ptr, w.shape, w.strides, w.dtype.str,
                   "nhwc" if nhwc else "nchw")
            ent = cache.get(key)
            if ent is not None and ent[0]() is w:
                return ent[1]
            o, c, kh, kw = w.shape
            if nhwc:
                wk = np.ascontiguousarray(
                    w.transpose(2, 3, 1, 0)
                ).reshape(kh * kw * c, o)
            else:
                wk = np.ascontiguousarray(
                    w.transpose(1, 2, 3, 0)
                ).reshape(c * kh * kw, o)
            def _evict(_ref, _key=key, _cache=cache):
                _cache.pop(_key, None)
            cache[key] = (weakref.ref(w, _evict), wk)
            return wk
        o, c, kh, kw = w.shape
        if nhwc:
            return np.ascontiguousarray(w.transpose(2, 3, 1, 0)).reshape(
                kh * kw * c, o)
        return np.ascontiguousarray(w.transpose(1, 2, 3, 0)).reshape(
            c * kh * kw, o)

    def _conv2d(self, args: list, attrs: dict, relu: bool = False,
                pretransposed: np.ndarray | None = None,
                residual: np.ndarray | None = None) -> np.ndarray:
        """Conv2D（NCHW × OIHW）：host 侧 im2col，矩阵乘走预编译 linear kernel。"""
        if len(args) < 2:
            raise UnsupportedOpError("Conv 需要 x/weight 两个输入")
        # 权重保留原布局与 dtype：f16 常驻权重直接喂原生 f16 卷积；未命中
        # 原生 tile 时再在下方回退转换 f32，不提前做无谓的整权重拷贝。
        x_raw = np.asarray(args[0])
        w_arr = np.asarray(args[1])
        w_is_f16 = w_arr.dtype == np.float16
        x_is_f16 = x_raw.dtype == np.float16 and w_is_f16
        x = x_raw if x_is_f16 else _f32(x_raw)
        w = None
        bias = _f32(args[2]) if len(args) >= 3 and args[2] is not None else None
        if x.ndim != 4 or w_arr.ndim != 4:
            raise UnsupportedOpError(f"Conv 当前只支持 4D NCHW/OIHW：x={x.shape}, w={w_arr.shape}")
        auto_pad = str(attrs.get("auto_pad", "NOTSET") or "NOTSET")
        strides = _as_int_list(attrs.get("strides", [1, 1]))
        dilations = _as_int_list(attrs.get("dilations", [1, 1]))
        pads_raw = _as_int_list(attrs.get("pads", [0, 0, 0, 0]))
        if len(strides) == 1:
            strides *= 2
        if len(dilations) == 1:
            dilations *= 2
        if len(strides) != 2 or len(dilations) != 2:
            raise UnsupportedOpError(f"Conv strides/dilations 非 2 元：{strides}/{dilations}")
        if len(pads_raw) == 2:
            pads_raw = [pads_raw[0], pads_raw[1], pads_raw[0], pads_raw[1]]
        if len(pads_raw) != 4 and auto_pad not in ("SAME_UPPER", "SAME_LOWER"):
            raise UnsupportedOpError(f"Conv pads 应为 4 元，得到 {pads_raw}")
        group = int(attrs.get("group", 1) or 1)
        if group < 1:
            raise UnsupportedOpError(f"Conv group 非法：{group}")
        N, C, H, W = x.shape
        O, Cg, kH, kW = w_arr.shape
        if C % group != 0 or O % group != 0 or Cg != C // group:
            raise UnsupportedOpError(
                f"Conv 通道不匹配：x={x.shape}, w={w_arr.shape}, group={group}")
        sh, sw = strides
        dh, dw = dilations
        if sh <= 0 or sw <= 0 or dh <= 0 or dw <= 0:
            raise UnsupportedOpError(f"Conv strides/dilations 必须 >0：{strides}/{dilations}")
        eff_h = (kH - 1) * dh + 1
        eff_w = (kW - 1) * dw + 1
        if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            out_h_same = (H + sh - 1) // sh
            out_w_same = (W + sw - 1) // sw
            pad_h = max((out_h_same - 1) * sh + eff_h - H, 0)
            pad_w = max((out_w_same - 1) * sw + eff_w - W, 0)
            if auto_pad == "SAME_UPPER":
                pt, pb = pad_h // 2, pad_h - pad_h // 2
                pl, pr = pad_w // 2, pad_w - pad_w // 2
            else:
                pb, pt = pad_h // 2, pad_h - pad_h // 2
                pr, pl = pad_w // 2, pad_w - pad_w // 2
            pads_raw = [pt, pl, pb, pr]
        elif auto_pad in ("NOTSET", ""):
            pt, pl, pb, pr = (int(v) for v in pads_raw)
        else:
            raise UnsupportedOpError(f"Conv auto_pad={auto_pad} 暂不支持")
        if bias is not None:
            if bias.ndim == 0 or bias.size == 1:
                bias = np.full(O, float(bias.reshape(-1)[0]), np.float32)
            elif bias.shape != (O,):
                raise UnsupportedOpError(f"Conv bias 形状应为 [{O}]，得到 {bias.shape}")
        # Z43：普通 Conv2D 在 split/splitall/conv 模式下走 iGPU f32 路径
        # （下采样 stride=2 的 NPU im2col+线性回退尤其慢，GPU 可省约 0.2s/层）；
        # 按 NPU 原路径语义决定输出舍入：tiled f16→(bf16 RNE)，fallback f32 原样。
        if (w_is_f16 and group == 1 and N == 1 and dh == 1 and dw == 1
                and not (kH == 1 and kW == 1 and sh == 1 and sw == 1)
                and (sh > 1 or sw > 1 or (C <= 320 and O <= 320))
                and sh > 0 and sw > 0 and pretransposed is None and not relu
                and pt >= 0 and pl >= 0 and pb >= 0 and pr >= 0
                and H + pt + pb >= eff_h and W + pl + pr >= eff_w
                and (residual is None
                     or tuple(residual.shape) == (
                         N, O, (H + pt + pb - eff_h) // sh + 1,
                         (W + pl + pr - eff_w) // sw + 1))
                and self._gpu_part_enabled("conv")):
            oh_g = (H + pt + pb - eff_h) // sh + 1
            ow_g = (W + pl + pr - eff_w) // sw + 1
            tiled_hit = (
                sh == 1 and sw == 1 and pt == pl == pb == pr
                and oh_g == H and ow_g == W and residual is None
                and bool(self._conv_tile_opts16.get(
                    (C, O, kH, kW, pt, False))))
            out_mode = "tiled_plain" if tiled_hit else "fallback"
            yg = self._gpu_conv2d_f32(
                x, w_arr, bias, residual, (sh, sw), (pt, pl, pb, pr),
                out_mode)
            if yg is not None and tuple(yg.shape) == (N, O, oh_g, ow_g):
                return yg
        # Z4-26：优先命中开发期预编译的原生 Conv2D 桶（x/w/b[/r] 均运行期端口，
        # 任意权重零重编）。未命中时继续走下方零编译 im2col + linear 组合。
        native_res = residual is not None
        if (group == 1 and N == 1 and dh == 1 and dw == 1
                and pretransposed is None and not relu and not w_is_f16
                and pt >= 0 and pl >= 0 and pb >= 0 and pr >= 0
                and H + pt + pb >= eff_h and W + pl + pr >= eff_w):
            oh = (H + pt + pb - eff_h) // sh + 1
            ow = (W + pl + pr - eff_w) // sw + 1
            nk = self._conv_native.get(
                ((N, C, H, W), (O, Cg, kH, kW), (sh, sw),
                 (pt, pl, pb, pr), native_res, (N, O, oh, ow)))
            if nk is not None:
                w = _f32(w_arr)
                if residual is not None:
                    residual = _f32(residual)
                    if tuple(residual.shape) != (N, O, oh, ow):
                        raise UnsupportedOpError(
                            f"Conv residual 形状不匹配：{residual.shape} vs {(N, O, oh, ow)}")
                xf = _fast_ascontiguous(x)
                wf = _fast_ascontiguous(w)
                if bias is None:
                    b4 = np.zeros((1, O, 1, 1), np.float32)
                else:
                    b4 = np.ascontiguousarray(bias.reshape(1, O, 1, 1))
                feeds = {"x": xf, "w": wf, "b": b4}
                if residual is not None:
                    rf = _fast_ascontiguous(residual)
                    feeds["r"] = rf
                arr = self._call(nk, _static=("w", "b"), **feeds)
                dst = _alloc_f32(arr.shape)
                _fast_copy(dst, arr)
                return dst
        # Z4-34：任意 H/W 的空间 tiled 原生卷积。要求 stride=1/dilation=1、
        # 四边同 padding、输出尺寸与输入相同（VAE/UNet 的 same-padding 卷积）；
        # 其它形状继续走下面的 im2col + linear 通用路径。
        if (group == 1 and N == 1 and dh == 1 and dw == 1
                and sh == 1 and sw == 1 and pretransposed is None and not relu
                and pt == pl == pb == pr and pt >= 0
                and H + pt + pb >= eff_h and W + pl + pr >= eff_w):
            oh_t = H + pt + pb - eff_h + 1
            ow_t = W + pl + pr - eff_w + 1
            _tile_opts = (self._conv_tile_opts16 if w_is_f16
                          else self._conv_tile_opts)
            if oh_t == H and ow_t == W and _tile_opts:
                tiled = self._conv2d_tiled_native(
                    x, (w_arr if w_is_f16 else _f32(w_arr)), bias,
                    residual, O, C, kH, kW, pt)
                if tiled is not None:
                    return tiled
        if x_is_f16:
            x = _f32(x)
        w = _f32(w_arr)
        # 负 padding 先裁剪再补零（与 Pad 运算符一致）
        ht, hb = max(-pt, 0), max(-pb, 0)
        wl, wr = max(-pl, 0), max(-pr, 0)
        if ht + hb > H or wl + wr > W:
            raise UnsupportedOpError(f"Conv 负 padding 过度裁剪：x={x.shape}, pads={pads_raw}")
        xc = x[:, :, ht:H - hb if hb else H, wl:W - wr if wr else W]
        ptp, pbp, plp, prp = max(pt, 0), max(pb, 0), max(pl, 0), max(pr, 0)
        if ptp or pbp or plp or prp:
            xc = np.pad(xc, ((0, 0), (0, 0), (ptp, pbp), (plp, prp)),
                        mode="constant", constant_values=0.0)
        Hp, Wp = xc.shape[2], xc.shape[3]
        if Hp < eff_h or Wp < eff_w:
            raise UnsupportedOpError(
                f"Conv 输入补零后尺寸不足：Hp={Hp}, Wp={Wp}, kernel=({kH},{kW}), dilation=({dh},{dw})")
        out_h = (Hp - eff_h) // sh + 1
        out_w = (Wp - eff_w) // sw + 1
        cin_g, cout_g = C // group, O // group
        if residual is not None:
            residual = _f32(residual)
            if tuple(residual.shape) != (N, O, out_h, out_w):
                raise UnsupportedOpError(
                    f"Conv residual 形状不匹配：{residual.shape} vs {(N, O, out_h, out_w)}")
        out = _alloc_f32((N, O, out_h, out_w))
        # 普通 group=1 Conv 走 NHWC 顺序 im2col：先 NCHW→NHWC（连续拷贝），
        # 再按 kh,kw,C 展开 patches（读源为连续 C 块）；搭配缓存重排后的权重。
        # 相比旧 NCHW 直接滑动窗口 gather，真实 3×3 层 im2col 提速约 1.6–2×。
        # Z4-26：host 侧转置改走 torch 并行 copy（比 numpy 快约 8~10×），
        # 因此 1×1 Conv 也统一走 NHWC 无拷贝 reshape，不再走旧 NCHW im2col。
        use_nhwc = (group == 1 and pretransposed is None
                    and (kH * kW > 1
                         or (sh == 1 and sw == 1 and dh == 1 and dw == 1)))
        if use_nhwc:
            wg_nhwc = self._conv_weight_ohwi(w)
        for g in range(group):
            xg = xc[:, g * cin_g:(g + 1) * cin_g, :, :]
            if use_nhwc:
                xh = _fast_nchw_to_nhwc(xg)
                if (kH == 1 and kW == 1 and sh == 1 and sw == 1
                        and dh == 1 and dw == 1):
                    patches = xh.reshape(N * out_h * out_w, cin_g)
                else:
                    swv = np.lib.stride_tricks.sliding_window_view(
                        xh, (eff_h, eff_w), axis=(1, 2))
                    sel = swv[:, 0:out_h * sh:sh, 0:out_w * sw:sw, :, ::dh, ::dw]
                    # Z12-2：sliding_window 的转置视图只读且跨步，torch contiguous
                    # 比 numpy.ascontiguousarray 快约 6–10×（任意 shape/核大小通用）。
                    patches = _fast_ascontiguous(
                        sel.transpose(0, 1, 2, 4, 5, 3)
                    ).reshape(N * out_h * out_w, cin_g * kH * kW)
                wg = wg_nhwc
            else:
                # 旧路径：NCHW 直接 im2col（group>1 或 BN 折叠预转置权重）。
                swv = np.lib.stride_tricks.sliding_window_view(
                    xg, (eff_h, eff_w), axis=(2, 3))
                sel = swv[:, :, 0:out_h * sh:sh, 0:out_w * sw:sw, ::dh, ::dw]
                patches = _fast_ascontiguous(
                    sel.transpose(0, 2, 3, 1, 4, 5)
                ).reshape(N * out_h * out_w, cin_g * kH * kW)
                if group == 1 and pretransposed is not None:
                    wg = pretransposed
                elif group == 1:
                    # 普通单组卷积（含 1×1、或小空间不走 NHWC 的 3×3）同样用
                    # C 连续 (K,O) 重排热缓存，避免每块权重 F-order 慢拷贝。
                    wg = self._conv_weight_ohwi(w, nhwc=False)
                else:
                    wg = w[g * cout_g:(g + 1) * cout_g].reshape(
                        cout_g, cin_g * kH * kW).T
            bg = None if bias is None else bias[g * cout_g:(g + 1) * cout_g]
            acc_g = None
            if residual is not None:
                acc_g = _fast_ascontiguous(
                    residual[:, g * cout_g:(g + 1) * cout_g].transpose(0, 2, 3, 1)
                ).reshape(N * out_h * out_w, cout_g)
            res = self._linear(patches, wg, bg, relu=relu, acc=acc_g)
            out[:, g * cout_g:(g + 1) * cout_g] = _fast_nhwc_to_nchw(
                res, N, out_h, out_w, cout_g)
        return out

    def _conv2d_tiled_native(self, x: np.ndarray, w: np.ndarray,
                             bias: np.ndarray | None,
                             residual: np.ndarray | None,
                             O: int, C: int, kH: int, kW: int,
                             pad: int,
                             affine: tuple[np.ndarray, np.ndarray] | None = None
                             ) -> np.ndarray | None:
        """用固定 S×S 原生 Conv 桶拼出任意 H×W 的同形 same-padding 卷积。

        对 S×S 画布，原生核内部有效输出区为 [pad:S-pad)（S-2p 个像素），
        把原图按 (y - pad) 偏移放入画布后，有效区与整图卷积逐像素等价；
        超过画布的原图边界由零填充覆盖。全局只做一次输出分配，画布复用。
        """
        H, W = int(x.shape[2]), int(x.shape[3])
        w_is_f16 = isinstance(w, np.ndarray) and w.dtype == np.float16
        esz = 2.0 if w_is_f16 else 4.0
        res_flags = (True, False) if residual is not None else (False, True)
        if affine is not None:
            tile_opts_map = (self._affine_conv_tile_opts16 if w_is_f16
                             else self._affine_conv_tile_opts)
        else:
            tile_opts_map = (self._conv_tile_opts16 if w_is_f16
                             else self._conv_tile_opts)
        chosen = None
        for use_res in res_flags:
            opts = tile_opts_map.get(
                (C, O, kH, kW, pad, use_res))
            if not opts:
                continue
            best = None
            for S, kind, conv_ms in opts:
                T = S - 2 * pad
                if T <= 0 or S < max(kH, kW):
                    continue
                # 画布 bytes 上限约 160 MiB，避免单次 NPU/主机缓冲过大；
                # 选择预计总耗时最小的桶。
                if S * S * C * esz > 160 * 1024 * 1024:
                    continue
                ty = (H + T - 1) // T
                tx = (W + T - 1) // T
                ntiles = ty * tx
                # Z35：按实际 tile 循环的 host 开销重做代价模型：
                #   1) 输入画布只拷贝有效 patch（带 halo），逐轴累加 patch 尺寸；
                #   2) 输出写回恒为整图 O*H*W；融合残差路径再拷一遍残差，
                #      非融合残差路径多一次 host `_fast_add`（按 3 倍写回量估）；
                #   3) 非满 tile 需 `_fast_zero` 整块画布；
                #   4) NPU 图提交/同步/静态权重检查每 tile 约 1ms。
                # 实测带宽：torch copy_ 跨步切片约 8 GB/s，zero_ 约 30 GB/s；
                # 旧模型把 copy 按 1.5 GB/s 且按 S*S 全画布计费，会系统性
                # 高估大桶拷贝并偏向过小 tile（Z34 135 档误选 S32）。
                sum_h = 0
                full_h = 0
                for oy in range(0, H, T):
                    sy0 = max(0, oy - pad)
                    sy1 = min(H, oy + S - pad)
                    sum_h += sy1 - sy0
                    if sy0 == oy - pad and sy1 - sy0 == S:
                        full_h += 1
                sum_w = 0
                full_w = 0
                for ox in range(0, W, T):
                    sx0 = max(0, ox - pad)
                    sx1 = min(W, ox + S - pad)
                    sum_w += sx1 - sx0
                    if sx0 == ox - pad and sx1 - sx0 == S:
                        full_w += 1
                in_bytes = esz * C * sum_h * sum_w
                out_bytes = 4.0 * H * W * O
                if use_res:
                    copy_bytes = in_bytes + 2.0 * out_bytes
                elif residual is not None:
                    copy_bytes = in_bytes + 4.0 * out_bytes
                else:
                    copy_bytes = in_bytes + out_bytes
                boundary_tiles = ntiles - full_h * full_w
                zero_bytes = float(boundary_tiles) * esz * C * S * S
                copy_ms = copy_bytes / 8.0e6
                zero_ms = zero_bytes / 30.0e6
                if conv_ms is not None:
                    cost = (float(ntiles) * float(conv_ms) + copy_ms + zero_ms
                            + 1.0 * ntiles)
                else:
                    tile_bytes = esz * (
                        (C + O) * S * S + C * O * kH * kW)
                    # 大 S 超过 128 后实测吞吐回落（256² 缓存压力），
                    # 对 S>128 加一个与 S 平方相关的惩罚项，避免无脑选最大桶。
                    if S > 128:
                        tile_bytes *= 1.0 + ((S - 128) / 128.0) ** 2 * 0.6
                    cost = (float(ntiles) * tile_bytes / 1.5e6 + copy_ms
                            + zero_ms + 1.0 * ntiles)
                cand = (cost, ntiles, S, kind, T)
                if best is None or cand < best:
                    best = cand
            if best is not None:
                chosen = (use_res,) + best
                break
        if chosen is None:
            return None
        use_res, _cost, _ntiles, S, kind, T = chosen
        # use_res 时残差已在 f16 融合内核内加完；非融合 residual 会在 f16→f32
        # 之后在 host 追加，不能提前 BF16 舍入。affine 融合分支（GN+SiLU+Conv）
        # 原先在 execute 里不走逐算子 BF16 舍入，保持既有数值口径不在此改动。
        round_out = bool(self._exec_bf16_round and affine is None
                         and (residual is None or use_res))
        out = _alloc_f32((1, O, H, W))
        wdtype = np.float16 if w_is_f16 else np.float32
        wf = _fast_ascontiguous(w)
        if bias is None:
            b4 = np.zeros((1, O, 1, 1), wdtype)
        else:
            b4 = np.ascontiguousarray(
                np.asarray(bias, wdtype).reshape(1, O, 1, 1))
        scale4 = bias_a4 = None
        if affine is not None:
            aff_dtype = np.float16 if w_is_f16 else np.float32
            scale4 = np.ascontiguousarray(
                np.asarray(affine[0], aff_dtype).reshape(1, C, 1, 1))
            bias_a4 = np.ascontiguousarray(
                np.asarray(affine[1], aff_dtype).reshape(1, C, 1, 1))
        # Z34：优先把输入画布直接建在 NPU 图的 USM 输入端口上，省掉每 tile
        # 先填 host canvas 再由 Graph.run 整块拷贝到 USM 的冗余搬运；图不可用
        # 或端口形状不符时保持旧 host canvas 路径（任意形状零编译回退）。
        graph_rec = None
        x_usm = r_usm = s_usm = ba_usm = None
        try:
            g0, rec0 = self._kernel_graph(kind)
            cand_x = g0.input_array("x")
            cand_r = g0.input_array("r") if use_res else None
            if affine is not None:
                cand_s = g0.input_array("scale")
                cand_ba = g0.input_array("bias")
                ok_shapes = (
                    tuple(cand_x.shape) == (1, C, S, S)
                    and tuple(cand_s.shape) == (1, C, 1, 1)
                    and tuple(cand_ba.shape) == (1, C, 1, 1)
                    and (not use_res or tuple(cand_r.shape) == (1, O, S, S)))
                if ok_shapes:
                    graph_rec = (g0, rec0)
                    x_usm, r_usm = cand_x, cand_r
                    s_usm, ba_usm = cand_s, cand_ba
            elif (tuple(cand_x.shape) == (1, C, S, S)
                    and (not use_res or tuple(cand_r.shape) == (1, O, S, S))):
                graph_rec = (g0, rec0)
                x_usm, r_usm = cand_x, cand_r
        except Exception:  # noqa: BLE001
            graph_rec = None
            x_usm = r_usm = s_usm = ba_usm = None
        if x_usm is not None:
            canvas = x_usm
            rcanvas = r_usm
            if affine is not None:
                _fast_copy(s_usm, scale4)
                _fast_copy(ba_usm, bias_a4)
                prefilled = (("x", "scale", "bias", "r") if use_res
                             else ("x", "scale", "bias"))
            else:
                prefilled = ("x", "r") if use_res else ("x",)
            if use_res:
                # USM 缓冲复用时边缘可能残留旧数据，先清零一次；有效输出区
                # 每次整块覆盖，之后各 tile 无需再清 r 边缘。
                _fast_zero(rcanvas)
        else:
            canvas = np.zeros((1, C, S, S), wdtype)
            rcanvas = (np.zeros((1, O, S, S), np.float32)
                       if use_res else None)
            prefilled = None
        rf = None
        if residual is not None:
            rf = _fast_ascontiguous(residual)
            if not use_res and rf.dtype == np.float16:
                rf = _f32(rf)
        # Z38：融合 affine+SiLU 在 Conv 之前执行，画布边界缺失的 halo 若按零输入填充，
        # 激活后会变成 SiLU(bias)≈bias 而不再是卷积要求的零填充，导致边缘/瓦片接缝误差。
        # 改为把边界画布填成 x=-bias/scale，使激活后恰为 0，与 Conv 隐式零填充等价。
        pad_val = None

        def _fill_boundary_canvas(dy0, ph, dx0, pw):
            nonlocal pad_val
            if affine is None:
                _fast_zero(canvas)
                return
            if pad_val is None:
                pv = np.zeros((1, C, 1, 1), np.float32)
                s4 = scale4
                nz = np.abs(s4) > 1e-12
                pv[nz] = -(bias_a4[nz] / s4[nz])
                pad_val = pv
            else:
                pv = pad_val
            # 只填未覆盖的边界条带，不整块重写 S×S 画布。
            if dy0 > 0:
                _fast_fill_bcast(canvas[:, :, :dy0, :], pv)
            if dy0 + ph < S:
                _fast_fill_bcast(canvas[:, :, dy0 + ph:, :], pv)
            y0, y1 = dy0, dy0 + ph
            if dx0 > 0:
                _fast_fill_bcast(canvas[:, :, y0:y1, :dx0], pv)
            if dx0 + pw < S:
                _fast_fill_bcast(canvas[:, :, y0:y1, dx0 + pw:], pv)

        for oy in range(0, H, T):
            th = min(T, H - oy)
            sy0 = max(0, oy - pad)
            sy1 = min(H, oy + S - pad)
            dy0 = sy0 - (oy - pad)
            for ox in range(0, W, T):
                tw = min(T, W - ox)
                sx0 = max(0, ox - pad)
                sx1 = min(W, ox + S - pad)
                dx0 = sx0 - (ox - pad)
                full_patch = (sy1 - sy0 == S and sx1 - sx0 == S
                              and dy0 == 0 and dx0 == 0)
                if not full_patch:
                    _fill_boundary_canvas(dy0, sy1 - sy0, dx0, sx1 - sx0)
                # Z35：_fast_copy 内部按字节数决定 torch 并行 copy_ 或 numpy；
                # 逐元素/通道切片在 S<=192 时仍然有数 MB~数十 MB，按像素面积
                # 阈值会退回单线程 numpy 切片赋值（实测仅 ~6 GB/s，torch 并行
                # copy_ ~15 GB/s）。直接交给 _fast_copy 统一判定。
                dst_in = canvas[:, :, dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)]
                src_in = x[:, :, sy0:sy1, sx0:sx1]
                if w_is_f16:
                    if src_in.dtype == np.float16:
                        _fast_copy(dst_in, src_in)
                    else:
                        self._write_f32_to_f16(dst_in, src_in)
                else:
                    _fast_copy(dst_in, src_in)
                if use_res:
                    # rcanvas 边缘永久为零；有效输出区每次整块覆盖，无需清零。
                    if rf is not None:
                        _fast_copy(
                            rcanvas[:, :, pad:pad + th, pad:pad + tw],
                            rf[:, :, oy:oy + th, ox:ox + tw])
                    if prefilled is not None:
                        y = self._call(kind, w=wf, b=b4, _graph=graph_rec,
                                       _prefilled=prefilled, _static=("w", "b"))
                    elif affine is not None:
                        y = self._call(kind, x=canvas, scale=scale4,
                                       bias=bias_a4, w=wf, b=b4, r=rcanvas,
                                       _static=("w", "b"))
                    else:
                        y = self._call(kind, x=canvas, w=wf, b=b4, r=rcanvas,
                                       _static=("w", "b"))
                else:
                    if prefilled is not None:
                        y = self._call(kind, w=wf, b=b4, _graph=graph_rec,
                                       _prefilled=prefilled, _static=("w", "b"))
                    elif affine is not None:
                        y = self._call(kind, x=canvas, scale=scale4,
                                       bias=bias_a4, w=wf, b=b4,
                                       _static=("w", "b"))
                    else:
                        y = self._call(kind, x=canvas, w=wf, b=b4,
                                       _static=("w", "b"))
                if w_is_f16:
                    ya = np.asarray(y)
                    dst_out = out[:, :, oy:oy + th, ox:ox + tw]
                    src_out = ya[0, :, pad:pad + th, pad:pad + tw]
                    if round_out:
                        self._write_f16_to_f32_bf16(dst_out, src_out)
                    else:
                        self._write_f16_to_f32(dst_out, src_out)
                else:
                    ya = np.asarray(y, np.float32)
                    _fast_copy(out[:, :, oy:oy + th, ox:ox + tw],
                               ya[0, :, pad:pad + th, pad:pad + tw])
                if (not use_res) and rf is not None:
                    _fast_add(out[:, :, oy:oy + th, ox:ox + tw],
                              rf[:, :, oy:oy + th, ox:ox + tw])
        if round_out:
            self._mark_bf16_done(out)
        return out

    def _conv_bn_fold(self, conv_args: list, conv_attrs: dict,
                      bn_args: list, bn_attrs: dict, relu: bool = False) -> np.ndarray:
        """把推理态 BatchNormalization 折叠进 Conv 权重/偏置后一次卷积完成。

        折叠系数只在少量通道维度上于 host 用 float64 计算；主激活计算全部在 NPU。
        """
        if len(conv_args) < 2 or len(bn_args) < 4:
            raise UnsupportedOpError(
                f"Conv+BN 折叠参数不足：conv_args={len(conv_args)}, bn_args={len(bn_args)}")
        eps = float(bn_attrs.get("epsilon", bn_attrs.get("eps", 1e-5)))
        group = int(conv_attrs.get("group", 1) or 1)
        # 权重集按“原数组对象身份 + 数据指针 + shape/strides/dtype + eps/group”缓存
        # 折叠结果：热切换绑定新权重数组即缓存失效重算（仍零编译），同一权重多次推理
        # 不再重复做 BN 折叠与转置。弱引用保证旧权重释放后缓存条目随之失效。
        raw_src = [conv_args[1],
                   conv_args[2] if len(conv_args) >= 3 else None,
                   bn_args[0], bn_args[1], bn_args[2], bn_args[3]]
        cacheable = isinstance(conv_args[1], np.ndarray) and all(
            t is None or isinstance(t, np.ndarray) for t in raw_src)
        cache = getattr(self, "_fold_cache", None)
        if cache is None:
            self._fold_cache = cache = {}
        cache_key = None
        if cacheable:
            sig = []
            refs = []
            for t in raw_src:
                if t is None:
                    sig.append(None)
                    continue
                data_ptr = int(t.__array_interface__["data"][0]) if t.ndim else 0
                sig.append((id(t), data_ptr, t.shape, t.strides, t.dtype.str))
                refs.append(weakref.ref(t))
            cache_key = (tuple(sig), int(group), eps)
            ent = cache.get(cache_key)
            if ent is not None:
                if all(r() is not None for r in ent[0]):
                    w_arg_c, pre_c, b_c = ent[1], ent[2], ent[3]
                    w_arg_use = _f32(conv_args[1]) if w_arg_c is None else w_arg_c
                    return self._conv2d(
                        [conv_args[0], w_arg_use, b_c], conv_attrs, relu=relu,
                        pretransposed=pre_c)
                cache.pop(cache_key, None)
        w = _f32(conv_args[1])
        if w.ndim != 4:
            raise UnsupportedOpError(f"Conv+BN 折叠要求 4D 权重，得到 {w.shape}")
        out_ch = int(w.shape[0])
        scale = _channel_param(bn_args[0], out_ch, 4)
        bias_bn = _channel_param(bn_args[1], out_ch, 4)
        mean = _channel_param(bn_args[2], out_ch, 4)
        var = _channel_param(bn_args[3], out_ch, 4)
        s64 = scale.astype(np.float64)
        inv64 = s64 / np.sqrt(var.astype(np.float64) + eps)
        inv32 = inv64.reshape(-1).astype(np.float32)
        pretransposed = None
        w_arg_cached = None
        if group == 1:
            # 直接把 BN 缩放与 OIHW→(cin*kH*kW, out_ch) 转置融合成一次写入，
            # 免去 _linear 内部对非连续 wg 的 ascontiguousarray 拷贝。
            out_ch, cin_ch, kh, kw = w.shape
            w_kn = np.empty((cin_ch * kh * kw, out_ch), np.float32)
            np.multiply(w.reshape(out_ch, -1).T,
                        inv32.reshape(1, out_ch), out=w_kn)
            pretransposed = w_kn
            w_arg = w
        else:
            w_arg = np.ascontiguousarray(
                w * inv32.reshape(out_ch, 1, 1, 1), dtype=np.float32)
            w_arg_cached = w_arg
        shift = (bias_bn.astype(np.float64) - mean.astype(np.float64) * inv64).reshape(-1)
        shift32 = shift.astype(np.float32)
        conv_bias = conv_args[2] if len(conv_args) >= 3 and conv_args[2] is not None else None
        if conv_bias is None:
            b_folded = shift32
        else:
            cb = _f32(conv_bias)
            if cb.ndim == 0 or cb.size == 1:
                cb = np.full(out_ch, float(cb.reshape(-1)[0]), np.float32)
            elif cb.shape != (out_ch,):
                raise UnsupportedOpError(f"Conv bias 形状应为 [{out_ch}]，得到 {cb.shape}")
            b_folded = (cb.astype(np.float64) * inv64.reshape(-1) + shift).astype(np.float32)
        if cache_key is not None:
            if len(cache) >= 64:
                cache.pop(next(iter(cache)))
            cache[cache_key] = (tuple(refs), w_arg_cached, pretransposed, b_folded)
        return self._conv2d([conv_args[0], w_arg, b_folded], conv_attrs, relu=relu,
                            pretransposed=pretransposed)

    def clear_weight_cache(self) -> None:
        """清空按权重数组身份缓存的折叠/重排权重（权重被原地修改后调用）。"""
        for attr in ("_fold_cache", "_conv_weight_cache", "_linear_weight_cache",
                     "_weight_f32_cache"):
            cache = getattr(self, attr, None)
            if cache:
                cache.clear()

    def _pool2d(self, args: list, attrs: dict, mode: str) -> np.ndarray:
        """2D 池化（NCHW）：host 展开窗口，归约/除法走预编译 NPU kernel。"""
        if len(args) != 1:
            raise UnsupportedOpError(f"{mode} 需要 1 个输入，得到 {len(args)}")
        x = _f32(args[0])
        if x.ndim != 4:
            raise UnsupportedOpError(f"{mode} 当前只支持 4D NCHW，得到 {x.shape}")
        kernel = _as_int_list(attrs.get("kernel_shape", attrs.get("kernel_size", [])))
        if len(kernel) != 2 or min(kernel) <= 0:
            raise UnsupportedOpError(f"{mode} kernel_shape 非法：{kernel}")
        kh, kw = int(kernel[0]), int(kernel[1])
        strides_raw = attrs.get("strides", attrs.get("stride", None))
        strides = list(kernel) if strides_raw is None else _as_int_list(strides_raw)
        if len(strides) == 1:
            strides *= 2
        if len(strides) != 2 or min(strides) <= 0:
            raise UnsupportedOpError(f"{mode} strides 非法：{strides_raw}")
        sh, sw = int(strides[0]), int(strides[1])
        dil_raw = attrs.get("dilations", attrs.get("dilation", [1, 1]))
        dilations = _as_int_list(dil_raw)
        if len(dilations) == 1:
            dilations *= 2
        if len(dilations) == 0:
            dilations = [1, 1]
        if len(dilations) != 2 or min(dilations) <= 0:
            raise UnsupportedOpError(f"{mode} dilations 非法：{dil_raw}")
        dh, dw = int(dilations[0]), int(dilations[1])
        if mode == "AveragePool" and (dh != 1 or dw != 1):
            raise UnsupportedOpError(f"AveragePool dilation={dilations} 暂不支持")
        N, C, H, W = x.shape
        auto_pad = str(attrs.get("auto_pad", "NOTSET") or "NOTSET")
        if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            eff_h = (kh - 1) * dh + 1
            eff_w = (kw - 1) * dw + 1
            out_h_same = (H + sh - 1) // sh
            out_w_same = (W + sw - 1) // sw
            pad_h = max((out_h_same - 1) * sh + eff_h - H, 0)
            pad_w = max((out_w_same - 1) * sw + eff_w - W, 0)
            if auto_pad == "SAME_UPPER":
                pt, pb = pad_h // 2, pad_h - pad_h // 2
                pl, pr = pad_w // 2, pad_w - pad_w // 2
            else:
                pb, pt = pad_h // 2, pad_h - pad_h // 2
                pr, pl = pad_w // 2, pad_w - pad_w // 2
            pads_raw = [pt, pl, pb, pr]
        elif auto_pad in ("NOTSET", ""):
            pads_raw = _as_int_list(attrs.get("pads", attrs.get("padding", [0, 0, 0, 0])))
            if len(pads_raw) == 0:
                pads_raw = [0, 0, 0, 0]
            if len(pads_raw) == 2:
                pads_raw = [pads_raw[0], pads_raw[1], pads_raw[0], pads_raw[1]]
            if len(pads_raw) != 4:
                raise UnsupportedOpError(f"{mode} pads 应为 4 元，得到 {pads_raw}")
            if any(int(p) < 0 for p in pads_raw):
                raise UnsupportedOpError(f"{mode} 负 padding 暂不支持：{pads_raw}")
            pt, pl, pb, pr = (int(v) for v in pads_raw)
        else:
            raise UnsupportedOpError(f"{mode} auto_pad={auto_pad} 暂不支持")
        if pt + pb >= H + 1 or pl + pr >= W + 1:
            raise UnsupportedOpError(
                f"{mode} padding 过大：x={x.shape}, pads={pads_raw}")
        fill = -np.inf if mode == "MaxPool" else 0.0
        if pt or pl or pb or pr:
            xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)),
                        mode="constant", constant_values=fill)
        else:
            xp = x
        Hp, Wp = xp.shape[2], xp.shape[3]
        eff_h = (kh - 1) * dh + 1
        eff_w = (kw - 1) * dw + 1
        if Hp < eff_h or Wp < eff_w:
            raise UnsupportedOpError(
                f"{mode} 输入尺寸不足：Hp={Hp}, Wp={Wp}, kernel=({kh},{kw}), dilation=({dh},{dw})")
        ceil_mode = int(attrs.get("ceil_mode", 0) or 0)
        extra_b = extra_r = 0
        if ceil_mode:
            out_h = (Hp - eff_h + sh - 1) // sh + 1
            out_w = (Wp - eff_w + sw - 1) // sw + 1
            extra_b = max(0, (out_h - 1) * sh + eff_h - Hp)
            extra_r = max(0, (out_w - 1) * sw + eff_w - Wp)
            if extra_b or extra_r:
                xp = np.pad(xp, ((0, 0), (0, 0), (0, extra_b), (0, extra_r)),
                            mode="constant", constant_values=fill)
                Hp, Wp = xp.shape[2], xp.shape[3]
        else:
            out_h = (Hp - eff_h) // sh + 1
            out_w = (Wp - eff_w) // sw + 1
        # 窗口展开：cols[n,c,kh,kw,oh,ow] → rows=(N,C,oh,ow)，每行 kh*kw 个元素
        cols = np.empty((N, C, kh, kw, out_h, out_w), np.float32)
        for i in range(kh):
            hs = i * dh
            for j in range(kw):
                ws = j * dw
                cols[:, :, i, j, :, :] = xp[
                    :, :, hs:hs + out_h * sh:sh, ws:ws + out_w * sw:sw
                ]
        rows = np.ascontiguousarray(
            cols.transpose(0, 1, 4, 5, 2, 3)).reshape(N * C * out_h * out_w, kh * kw)
        if mode == "MaxPool":
            red = self._reduce_with_axes(rows, [1], 0, "max")
            return red.reshape(N, C, out_h, out_w)
        # AveragePool：求和后除以 count_include_pad 对应的分母
        summed = self._reduce_with_axes(rows, [1], 0, "sum")
        count_include_pad = int(attrs.get("count_include_pad", 0) or 0)
        if count_include_pad or not (pt or pl or pb or pr or extra_b or extra_r):
            denom = np.full(summed.shape, float(kh * kw), np.float32)
        else:
            mask = np.zeros((1, 1, Hp, Wp), np.float32)
            mask[:, :, pt:pt + H, pl:pl + W] = 1.0
            mcols = np.empty((1, 1, kh, kw, out_h, out_w), np.float32)
            for i in range(kh):
                hs = i * dh
                for j in range(kw):
                    ws = j * dw
                    mcols[:, :, i, j, :, :] = mask[
                        :, :, hs:hs + out_h * sh:sh, ws:ws + out_w * sw:sw
                    ]
            mrows = np.ascontiguousarray(
                mcols.transpose(0, 1, 4, 5, 2, 3)).reshape(out_h * out_w, kh * kw)
            denom = np.maximum(
                self._reduce_with_axes(mrows, [1], 0, "sum"), 1.0)
            denom = np.tile(denom, N * C)
        avg = self._binary("div", summed, denom)
        return avg.reshape(N, C, out_h, out_w)

    def _global_pool(self, args: list, attrs: dict, mode: str) -> np.ndarray:
        """GlobalAveragePool / GlobalMaxPool：空间轴归约走 NPU kernel。"""
        if len(args) != 1:
            raise UnsupportedOpError(f"{mode} 需要 1 个输入，得到 {len(args)}")
        x = _f32(args[0])
        if x.ndim < 3:
            raise UnsupportedOpError(f"{mode} 需要至少 3D 输入，得到 {x.shape}")
        axes = list(range(2, x.ndim))
        keep = int(attrs.get("keep_dims", attrs.get("keepdims", 1)))
        if mode == "GlobalMaxPool":
            return self._reduce_with_axes(x, axes, keep, "max")
        y = self._reduce_with_axes(x, axes, keep, "sum")
        count = int(np.prod([x.shape[a] for a in axes]))
        return self._binary("div", y, np.full(y.shape, float(count), np.float32))

    def _mod(self, args: list, attrs: dict) -> np.ndarray:
        """Mod：fmod=1（截断余数）直接用 mod kernel；fmod=0（向下取整余数）组合。"""
        if len(args) != 2:
            raise UnsupportedOpError(f"Mod 需要 2 个输入，得到 {len(args)}")
        a, b = _f32(args[0]), _f32(args[1])
        fmod = int(attrs.get("fmod", 0) or 0)
        if fmod:
            return self._binary("mod", a, b)
        q = self._binary("div", a, b)
        qf = self._unary("floor", q)
        return self._binary("sub", a, self._binary("mul", qf, b))

    def _logsoftmax(self, x: np.ndarray, axis: int = -1) -> np.ndarray:
        x = _f32(x)
        if x.ndim < 1:
            raise UnsupportedOpError("LogSoftmax 输入至少需要 1 维")
        axis = _norm_axis(axis, x.ndim)
        work = x if axis == x.ndim - 1 else np.ascontiguousarray(np.moveaxis(x, axis, -1))
        shape = work.shape
        width = shape[-1]
        if width <= 0:
            raise UnsupportedOpError(f"LogSoftmax 宽度必须 >0，得到 {x.shape}")
        rows = work.reshape(-1, width)
        m = self._reduce_with_axes(rows, [1], 1, "max")
        shifted = self._binary("sub", rows, m)
        ex = self._unary("exp", shifted)
        s = self._reduce_with_axes(ex, [1], 1, "sum")
        lse = self._unary("log", s)
        out = self._binary("sub", shifted, lse).reshape(shape)
        if axis != x.ndim - 1:
            out = np.ascontiguousarray(np.moveaxis(out, -1, axis))
        return out

    def _argmax(self, x: np.ndarray, attrs: dict) -> np.ndarray:
        x = _f32(x)
        if x.ndim < 1:
            raise UnsupportedOpError("ArgMax 输入至少需要 1 维")
        axis = _norm_axis(int(attrs.get("axis", attrs.get("dim", -1))), x.ndim)
        keep = int(attrs.get("keepdims", attrs.get("keepdim", 0)) or 0)
        if x.shape[axis] <= 0:
            raise UnsupportedOpError(f"ArgMax 轴长度为 0：{x.shape}, axis={axis}")
        idx = np.argmax(x, axis=axis)
        if keep:
            idx = np.expand_dims(idx, axis)
        return idx.astype(np.int32)

    def _topk(self, args: list, attrs: dict):
        if not args:
            raise UnsupportedOpError("TopK 缺少输入")
        x = _f32(args[0])
        if x.ndim < 1:
            raise UnsupportedOpError("TopK 输入至少需要 1 维")
        if len(args) >= 2:
            k = int(np.asarray(args[1]).reshape(-1)[0])
        else:
            k = int(attrs.get("k", 0))
        axis = _norm_axis(int(attrs.get("axis", attrs.get("dim", -1))), x.ndim)
        largest = int(attrs.get("largest", 1) or 0)
        if k < 0 or k > x.shape[axis]:
            raise UnsupportedOpError(f"TopK k={k} 越界：axis={axis}, size={x.shape[axis]}")
        work = x if axis == x.ndim - 1 else np.moveaxis(x, axis, -1)
        if largest:
            order = np.argsort(-work, axis=-1, kind="stable")[..., :k]
        else:
            order = np.argsort(work, axis=-1, kind="stable")[..., :k]
        vals = np.take_along_axis(work, order, axis=-1).astype(np.float32)
        inds = order.astype(np.int32)
        if axis != x.ndim - 1:
            vals = np.moveaxis(vals, -1, axis)
            inds = np.moveaxis(inds, -1, axis)
        return np.ascontiguousarray(vals), np.ascontiguousarray(inds)

    def _trilu(self, args: list, attrs: dict) -> np.ndarray:
        if not args:
            raise UnsupportedOpError("Trilu 缺少输入")
        x = _f32(args[0])
        if x.ndim < 2:
            raise UnsupportedOpError(f"Trilu 需要 >=2D 输入，得到 {x.shape}")
        k = int(np.asarray(args[1]).reshape(-1)[0]) if len(args) >= 2 else 0
        upper = int(attrs.get("upper", 1) or 0)
        rows, cols = x.shape[-2], x.shape[-1]
        r = np.arange(rows)[:, None]
        c = np.arange(cols)[None, :]
        mask = (c >= r + k) if upper else (c <= r + k)
        return np.where(mask, x, np.float32(0.0)).astype(np.float32)

    def _scatter_nd(self, args: list, attrs: dict) -> np.ndarray:
        if len(args) < 3:
            raise UnsupportedOpError(f"ScatterND 需要 x/indices/updates 三个输入，得到 {len(args)}")
        x = _f32(args[0])
        idx = np.asarray(args[1])
        upd = _f32(args[2])
        if idx.ndim < 1 or idx.shape[-1] < 1 or idx.shape[-1] > x.ndim:
            raise UnsupportedOpError(
                f"ScatterND indices 最后一维应为 1..rank={x.ndim}，得到 {idx.shape}")
        out = x.copy()
        k = int(idx.shape[-1])
        reduction = str(attrs.get("reduction", "none") or "none").lower()
        if reduction not in ("none", "add", "mul", "max", "min"):
            raise UnsupportedOpError(f"ScatterND reduction={reduction!r} 暂不支持")

        def _put(c, new):
            if reduction == "none":
                out[c] = new
            else:
                out[c] = self._binary(reduction, out[c], new)

        prefix = idx.shape[:-1]
        coords = idx.reshape(-1, k).astype(np.int64)
        tail = x.shape[k:]
        if tail:
            ub = np.full(prefix + tail, float(upd.reshape(-1)[0]), np.float32) \
                if upd.ndim == 0 else np.broadcast_to(upd, prefix + tail)
            uf = np.ascontiguousarray(ub).reshape(-1, *tail)
            for i in range(coords.shape[0]):
                c = tuple(int(v) if v >= 0 else int(v) + x.shape[d]
                          for d, v in enumerate(coords[i]))
                _put(c, uf[i])
        else:
            if upd.ndim == 0:
                vals = np.full(prefix, float(upd), np.float32).reshape(-1)
            else:
                vals = np.broadcast_to(upd, prefix).reshape(-1)
            for i in range(coords.shape[0]):
                c = tuple(int(v) if v >= 0 else int(v) + x.shape[d]
                          for d, v in enumerate(coords[i]))
                _put(c, vals[i])
        return out

    def _index_reduce(self, args: list, attrs: dict) -> np.ndarray:
        """``Tensor.index_reduce`` 的语义：仅被 index 命中的位置按下标规约，
        未命中的位置保留 self；include_self 决定 self 是否参与命中位置的规约。"""
        if len(args) < 3:
            raise UnsupportedOpError(f"IndexReduce 需要 self/index/source，得到 {len(args)}")
        x = _f32(args[0])
        idx = np.rint(_f32(args[1])).astype(np.int64).reshape(-1)
        src = _f32(args[2])
        if x.ndim < 1:
            raise UnsupportedOpError("IndexReduce 需要至少 1D self")
        dim = int(attrs.get("dim", 0)) % x.ndim
        mode = str(attrs.get("reduce", "amax") or "amax").lower()
        include_self = bool(int(attrs.get("include_self", 1) or 0))
        if mode not in ("prod", "mean", "amax", "amin"):
            raise UnsupportedOpError(f"IndexReduce reduce={mode!r} 暂不支持")
        if src.ndim != x.ndim or src.shape[dim] != idx.size:
            raise UnsupportedOpError(
                f"IndexReduce source 形状 {src.shape} 与 index({idx.size})/self{x.shape} 不匹配")
        for d in range(x.ndim):
            if d != dim and src.shape[d] != x.shape[d]:
                raise UnsupportedOpError(f"IndexReduce source 形状 {src.shape} 与 self{x.shape} 不匹配")
        size = x.shape[dim]
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= size):
            raise UnsupportedOpError("IndexReduce 索引越界")
        out = x.astype(np.float32, copy=True)
        xt = np.moveaxis(out, dim, -1)
        st = np.moveaxis(src.astype(np.float32, copy=False), dim, -1)
        for target in np.unique(idx):
            picked = st[..., idx == int(target)]
            if include_self:
                picked = np.concatenate([xt[..., int(target):int(target) + 1], picked], axis=-1)
            if mode == "prod":
                val = np.prod(picked, axis=-1, dtype=np.float32)
            elif mode == "mean":
                val = np.mean(picked, axis=-1, dtype=np.float32)
            elif mode == "amax":
                val = np.max(picked, axis=-1)
            else:
                val = np.min(picked, axis=-1)
            xt[..., int(target)] = val
        return np.ascontiguousarray(np.moveaxis(xt, -1, dim)).astype(np.float32)

    def _nan_to_num(self, args: list, attrs: dict) -> np.ndarray:
        if len(args) != 1:
            raise UnsupportedOpError(f"NanToNum 需要 1 个输入，得到 {len(args)}")
        x = _f32(args[0]).astype(np.float32, copy=True)
        nan = float(attrs.get("nan", 0.0))
        posinf = float(attrs.get("posinf", 3.4028234663852886e38))
        neginf = float(attrs.get("neginf", -3.4028234663852886e38))
        return np.nan_to_num(x, copy=False, nan=nan, posinf=posinf, neginf=neginf).astype(np.float32)

    @staticmethod
    def _grid_reflect(p: np.ndarray, size: int, align: bool) -> np.ndarray:
        """PyTorch ``reflect_coordinates``：align=True 边界 [0,size-1]，
        align=False 边界 [-0.5,size-0.5]，周期 2*span 三角波反射。"""
        if size <= 1:
            return np.zeros_like(p)
        low, high = (0.0, float(size - 1)) if align else (-0.5, float(size) - 0.5)
        span = high - low
        if span <= 0.0:
            return np.zeros_like(p)
        q = np.abs(p - low)
        q = np.mod(q, 2.0 * span)
        q = np.where(q > span, 2.0 * span - q, q)
        return q + low

    @staticmethod
    def _grid_cubic_w(x: np.ndarray) -> np.ndarray:
        a = -0.75
        x = np.abs(x)
        return np.where(
            x <= 1.0,
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0,
            np.where(x < 2.0, (((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a), 0.0),
        ).astype(np.float32)

    def _grid_sample(self, args: list, attrs: dict) -> np.ndarray:
        """``F.grid_sample`` 2D/3D 参考实现：bilinear/nearest/bicubic，
        zeros/border/reflection，align_corners 任意。"""
        if len(args) != 2:
            raise UnsupportedOpError(f"GridSample 需要 input/grid 两个输入，得到 {len(args)}")
        x = _f32(args[0]).astype(np.float32, copy=False)
        grid = _f32(args[1]).astype(np.float32, copy=False)
        mode = str(attrs.get("interpolation", "bilinear") or "bilinear").lower()
        padding = str(attrs.get("padding", "zeros") or "zeros").lower()
        align = bool(int(attrs.get("align_corners", 0) or 0))
        if x.ndim not in (4, 5):
            raise UnsupportedOpError(f"GridSample 需要 4D/5D input，得到 {x.shape}")
        nd = x.ndim - 2
        N, C = x.shape[:2]
        spatial = tuple(int(v) for v in x.shape[2:])
        if grid.ndim != nd + 2 or grid.shape[0] != N or grid.shape[-1] != nd:
            raise UnsupportedOpError(f"GridSample grid 形状 {grid.shape} 与 input {x.shape} 不匹配")
        if mode not in ("bilinear", "nearest", "bicubic"):
            raise UnsupportedOpError(f"GridSample interpolation={mode!r} 暂不支持")
        if padding not in ("zeros", "border", "reflection"):
            raise UnsupportedOpError(f"GridSample padding={padding!r} 暂不支持")
        if mode == "bicubic" and nd != 2:
            raise UnsupportedOpError("GridSample bicubic 仅支持 2D")
        out_spatial = tuple(int(v) for v in grid.shape[1:-1])
        P = int(np.prod(out_spatial)) if out_spatial else 1
        coords = grid.reshape(N, P, nd)
        sizes = list(spatial[::-1])  # grid 坐标顺序 (x,y[,z]) 对应 (W,H[,D])
        xf = x.reshape(N, C, -1)
        M = xf.shape[2]
        strides = []
        s = 1
        for d in reversed(range(nd)):
            strides.append(s)
            s *= spatial[d]
        strides = list(reversed(strides))
        axes = list(reversed(range(nd)))  # 每个 grid 坐标轴对应 tensor 的空间轴
        p_axes = []
        for a in range(nd):
            size = sizes[a]
            p = coords[..., a]
            p = ((p + 1.0) * (size - 1) * 0.5) if align else (((p + 1.0) * size - 1.0) * 0.5)
            if mode != "bicubic":
                if padding == "reflection":
                    p = np.clip(self._grid_reflect(p, size, align), 0.0, size - 1)
                elif padding == "border":
                    p = np.clip(p, 0.0, size - 1)
            p_axes.append(p.astype(np.float32))

        acc = np.zeros((N, C, P), np.float32)

        def gather(flat_idx, weight):
            idx = np.clip(flat_idx, 0, M - 1).astype(np.int64)
            vals = np.take_along_axis(xf, idx[:, None, :], axis=2)
            return vals * weight[:, None, :].astype(np.float32)

        if mode == "nearest":
            flat = np.zeros((N, P), np.int64)
            valid = np.ones((N, P), bool)
            for a, p in enumerate(p_axes):
                ax = axes[a]
                size = spatial[ax]
                q = np.rint(p).astype(np.int64)
                if padding == "zeros":
                    valid &= (q >= 0) & (q < size)
                    q = np.clip(q, 0, size - 1)
                flat += q * strides[ax]
            acc = gather(flat, valid.astype(np.float32))
        elif mode == "bilinear":
            base = [np.floor(p).astype(np.int64) for p in p_axes]
            frac = [p - b for p, b in zip(p_axes, base)]
            for corner in itertools.product((0, 1), repeat=nd):
                w = np.ones((N, P), np.float32)
                flat = np.zeros((N, P), np.int64)
                valid = np.ones((N, P), bool)
                for a in range(nd):
                    ax = axes[a]
                    size = spatial[ax]
                    qi = base[a] + corner[a]
                    w *= (frac[a] if corner[a] else (1.0 - frac[a]))
                    if padding == "zeros":
                        valid &= (qi >= 0) & (qi < size)
                        qi = np.clip(qi, 0, size - 1)
                    else:
                        qi = np.clip(qi, 0, size - 1)
                    flat += qi * strides[ax]
                acc += gather(flat, w * valid.astype(np.float32))
        else:  # bicubic 2D
            base = [np.floor(p).astype(np.int64) for p in p_axes]

            def fix_corner(q, size):
                if padding == "border":
                    return np.clip(q, 0, size - 1)
                if padding == "reflection":
                    r = np.rint(self._grid_reflect(q.astype(np.float32), size, align)).astype(np.int64)
                    return np.clip(r, 0, size - 1)
                return q

            for k0 in range(4):
                for k1 in range(4):
                    qx = base[0] + k0 - 1
                    qy = base[1] + k1 - 1
                    w = self._grid_cubic_w(p_axes[0] - qx) * self._grid_cubic_w(p_axes[1] - qy)
                    if padding == "zeros":
                        valid = (qx >= 0) & (qx < spatial[1]) & (qy >= 0) & (qy < spatial[0])
                        cx = np.clip(qx, 0, spatial[1] - 1)
                        cy = np.clip(qy, 0, spatial[0] - 1)
                    else:
                        valid = np.ones_like(w, bool)
                        cx = fix_corner(qx, spatial[1])
                        cy = fix_corner(qy, spatial[0])
                    flat = cy * spatial[1] + cx
                    acc += gather(flat, w * valid.astype(np.float32))
        return np.ascontiguousarray(acc.reshape(N, C, *out_spatial)).astype(np.float32)

    def _div_scalar_safe(self, x: np.ndarray, denom: float) -> np.ndarray:
        """按标量做除法，拆成不超过 1024 的因子链。

        预编译逐元素内核内部按近似 f16 执行，65536 这类除数会超过 f16 上限
        （65504）被当成 inf，结果整体变 0；拆成多步小除数后数学等价且不溢出。
        """
        d = float(denom)
        if not np.isfinite(d) or d <= 0:
            raise UnsupportedOpError(f"除法标量非法：{denom}")
        out = _f32(x)
        restore_exp = 0
        if out.size:
            amax = float(np.max(np.abs(out)))
            if np.isfinite(amax) and amax > 0.0:
                # NPU 逐元素/归约内核内部按近似 f16 执行：把最大数量级用 2 的幂
                # 归一到 [16384, 32768)（f16 安全上界内最大），保留最大相对动态
                # 范围、避免 >65504 溢出成 inf 或小值过早被 flush 成 0。
                _, e = np.frexp(amax)
                shift = int(e) - 15
                if shift:
                    out = np.ldexp(out.astype(np.float64), -shift).astype(np.float32)
                    restore_exp = shift
        while d > 1024.0:
            step = 1024.0
            out = self._binary("div", out, np.float32(step))
            d /= step
            if out.size:
                cur = float(np.max(np.abs(out)))
                if np.isfinite(cur) and 0.0 < cur < 0.0625:
                    # 多个大因子连乘后再次归一到安全上界，避免后续除/还原前下溢。
                    _, ec = np.frexp(cur)
                    s = 15 - int(ec)
                    out = np.ldexp(out.astype(np.float64), s).astype(np.float32)
                    restore_exp -= s
        if d != 1.0:
            out = self._binary("div", out, np.float32(d))
        if restore_exp:
            out = np.ldexp(out.astype(np.float64), restore_exp).astype(np.float32)
        return out

    def _norm_div(self, centered: np.ndarray, var: np.ndarray, eps: float) -> np.ndarray:
        """centered / sqrt(var + eps)，规避 NPU 内核近似 f16 的溢出/下溢。

        var/eps 可以是逐组广播的小数组（GroupNorm 每组动态缩放后 eps 不同）。
        Z4-36：sqrt 在 host float64 上求（只涉及统计小张量），避免旧实现把
        1/(var+eps) 之类的 2 的幂缩放因子直接喂给近似 f16 内核：var>16384
        时该因子 <2^-14 落入 f16 次正规区会被 flush 成 0，导致 root=0/NaN。
        主激活除法仍走 NPU 内核；必要时用 host 选的 2 的幂缩放把 num/root
        都拉回 f16 正常范围。
        """
        v = np.asarray(var, np.float32)
        e = np.broadcast_to(np.asarray(eps, np.float32), v.shape)
        den = np.maximum(v.astype(np.float64) + e.astype(np.float64), 1e-30)
        root64 = np.sqrt(den)
        if np.all(root64 >= 1e-3) and np.all(root64 <= 4096.0):
            return self._binary("div", _f32(centered), root64.astype(np.float32))
        _, ex = np.frexp(root64)
        sf64 = np.minimum(np.exp2(-ex), 1024.0)
        sf = sf64.astype(np.float32)
        root_s = (root64 * sf64).astype(np.float32)
        num = self._binary("mul", _f32(centered), sf)
        y = self._binary("div", num, root_s)
        bad = ~np.isfinite(root_s) | (root_s == 0)
        if np.any(bad):
            y = np.where(bad, 0.0, y)
        return y

    def _batchnorm(self, args: list, attrs: dict, relu: bool = False) -> np.ndarray:
        if len(args) < 5:
            raise UnsupportedOpError(
                f"BatchNormalization 需要 x/scale/bias/mean/var 五个输入，得到 {len(args)}")
        x = _f32(args[0])
        if x.ndim < 2:
            raise UnsupportedOpError(f"BatchNormalization 需要 >=2D 输入，得到 {x.shape}")
        c = x.shape[1]
        scale = _channel_param(args[1], c, x.ndim)
        bias = _channel_param(args[2], c, x.ndim)
        mean = _channel_param(args[3], c, x.ndim)
        var = _channel_param(args[4], c, x.ndim)
        eps = float(attrs.get("epsilon", attrs.get("eps", 1e-5)))
        if "affine_wide" in self._by_kind:
            # 推理态 BN 折叠为一次仿射：y = x * a + b，其中 a/b 由少量通道参数
            # 在 host 用 float64 预先合成，主激活上的数学运算只在 NPU 执行一遍，
            # 同时避免 NPU 近似 f16 对 sqrt(var+eps) 的下溢问题。
            s64 = scale.astype(np.float64)
            v64 = var.astype(np.float64)
            m64 = mean.astype(np.float64)
            b64 = bias.astype(np.float64)
            inv = s64 / np.sqrt(v64 + eps)
            a = inv.astype(np.float32)
            bb = (b64 - m64 * inv).astype(np.float32)
            return self._wide_affine(x, a, bb, relu=relu)
        centered = self._binary("sub", x, mean)
        y = self._norm_div(centered, var, eps)
        y = self._binary("mul", y, scale)
        y = self._binary("add", y, bias)
        return self._unary("relu", y) if relu else y

    def _gn_stats_torch_fast(self, work: np.ndarray, n: int, groups: int):
        """大张量 GroupNorm 统计的 host torch 快路径；返回 (mean, var) 或 None。

        数学等价于全组均值和有偏方差（inv_gn 的 2^k 缩放仅用于内核防溢出，
        数学上约掉）。返回非有限值时回退原内核路径，保留动态范围兜底语义。
        """
        inner = int(work.shape[2])
        rg = n * groups
        lib = _get_fastcast()
        if (lib is not None and work.dtype == np.float32
                and work.flags["C_CONTIGUOUS"]):
            try:
                mm = np.empty(rg, dtype=np.float64)
                vv = np.empty(rg, dtype=np.float64)
                lib.fast_gn_stats(work.ctypes.data, rg, inner,
                                  mm.ctypes.data, vv.ctypes.data)
                if np.isfinite(mm).all() and np.isfinite(vv).all():
                    return (mm.reshape(n, groups),
                            vv.reshape(n, groups))
            except Exception:  # noqa: BLE001
                pass
        try:
            _torch_mod()
            wt = _np_to_torch(work.reshape(rg, inner))
            if wt is None:
                return None
            mm = wt.mean(dim=1)
            d = wt.sub(mm[:, None])
            # 原地平方再取均值：与 d.mul(d).mean() 逐位一致，但省一块
            # 与激活同尺寸的临时张量分配及写入（大形状实测快 15–30%）。
            d.mul_(d)
            vv = d.mean(dim=1)
            mean_np = np.asarray(mm, np.float64).reshape(n, groups)
            var_np = np.asarray(vv, np.float64).reshape(n, groups)
            if np.isfinite(mean_np).all() and np.isfinite(var_np).all():
                return mean_np, var_np
        except Exception:  # noqa: BLE001
            pass
        return None

    def _gn_stats_mrow(self, work: np.ndarray, inv_gn: np.ndarray):
        """Z4-36：融合 GroupNorm 统计（按组 2^k 缩放后的 mean/var）。

        work: (n, groups, inner)，inv_gn: (n, groups, 1)。先用 gn_sum 求缩放后
        分组和，再用 gn_stats 单趟读 x 求 sum((x*scale - mean)^2)。返回
        (mean_raw, var_raw) 的 float64 (n, groups) 数组；未安装融合内核返回 None。
        """
        opts = getattr(self, "_gn_stat_opts", None) or []
        n, groups, inner = (int(v) for v in work.shape)
        rg = n * groups
        if not opts or inner <= 0 or rg <= 0:
            return None
        # Z41-16：大张量 GroupNorm 统计改走 host torch var_mean(无偏=False)。原
        # gn_sum+gn_stats 两趟内核需把整组激活两次拷入 USM 并在 host 侧分块归并，
        # 实测 1080 常见形状 9–43ms vs torch 0.8–17ms；数学等价于全组均值和
        # 有偏方差（inv_gn 的 2^k 缩放仅用于内核防溢出，数学上约掉）。返回非有限
        # 值时回退原内核路径，保留动态范围兜底语义。
        if int(work.size) >= 65536:
            got = self._gn_stats_torch_fast(work, n, groups)
            if got is not None:
                return got
        vec = self.vec
        nch = (inner + vec - 1) // vec
        total_rows = rg * nch
        best = None
        for (M, sk, tk, cost) in opts:
            calls = (total_rows + M - 1) // M
            est = calls * cost
            if best is None or est < best[0]:
                best = (est, M, sk, tk)
        if best is None:
            return None
        _est, M, sk, tk = best
        wc = np.ascontiguousarray(work).reshape(rg, inner)
        wflat = wc.reshape(-1)
        inv_flat = np.ascontiguousarray(inv_gn, np.float32).reshape(rg)
        partial = np.zeros(rg, np.float64)
        qsum = np.zeros(rg, np.float64)
        exact_rows = (inner % vec == 0)

        # Z34：优先直写两个统计内核的 USM 输入端口（x/scale[/mean]）。
        # 旧路径每块先填 host scratch 的 scale/mean（256KiB 级）再由 Graph.run
        # 整块拷到 USM，且逐块走 _call 包装；直写后每块只保留 x 的一次必要拷贝。
        sdirect = tdirect = None
        try:
            gs, recs = self._kernel_graph(sk)
            gt, rect = self._kernel_graph(tk)
            sx = gs.input_array("x"); ss = gs.input_array("scale")
            tx = gt.input_array("x"); ts = gt.input_array("scale")
            tm = gt.input_array("mean")
            if (tuple(sx.shape) == (M, vec) and tuple(ss.shape) == (M, 1)
                    and tuple(tx.shape) == (M, vec) and tuple(ts.shape) == (M, 1)
                    and tuple(tm.shape) == (M, 1)):
                def _port(g, rec):
                    names = [a.name for a in g.outputs]
                    p = (rec.get("port_out") or [None])[0]
                    return p if p in names else (names[0] if names else None)
                so, to = _port(gs, recs), _port(gt, rect)
                if so is not None and to is not None:
                    sdirect = (gs, sx, ss, so)
                    tdirect = (gt, tx, ts, tm, to)
        except Exception:  # noqa: BLE001
            sdirect = tdirect = None

        def fill_block_legacy(dst_flat, dst_s, dst_m, r0, rr, mean_flat=None):
            pos = 0
            row = r0
            while pos < rr:
                g = row // nch
                j = row - g * nch
                take = min(rr - pos, nch - j)
                e0 = j * vec
                ne = min(take * vec, inner - e0)
                dst = pos * vec
                src = g * inner + e0
                if ne >= 65536:
                    _fast_copy(dst_flat[dst:dst + ne], wflat[src:src + ne])
                else:
                    dst_flat[dst:dst + ne] = wflat[src:src + ne]
                tail = take * vec - ne
                if tail:
                    dst_flat[dst + ne:dst + take * vec] = 0.0
                dst_s[pos:pos + take, 0] = inv_flat[g]
                if mean_flat is not None:
                    dst_m[pos:pos + take, 0] = mean_flat[g]
                pos += take
                row += take

        def write_scale_rows(dst_s, r0, rr, mean_flat=None, dst_m=None):
            g0 = r0 // nch
            g1 = (r0 + rr - 1) // nch
            if g0 == g1:
                dst_s[:rr, 0] = inv_flat[g0]
                if mean_flat is not None:
                    dst_m[:rr, 0] = mean_flat[g0]
            else:
                rows = np.arange(r0, r0 + rr, dtype=np.int64) // nch
                dst_s[:rr, 0] = inv_flat[rows]
                if mean_flat is not None:
                    dst_m[:rr, 0] = mean_flat[rows]

        if sdirect is not None and tdirect is not None:
            gs, sx, ss, so = sdirect
            gt, tx, ts, tm, to = tdirect
            sx_flat = sx.reshape(-1)
            for r0 in range(0, total_rows, M):
                rr = min(M, total_rows - r0)
                if exact_rows:
                    n_el = rr * vec
                    src = wflat[r0 * vec:r0 * vec + n_el]
                    if n_el >= 65536:
                        _fast_copy(sx_flat[:n_el], src)
                    else:
                        sx_flat[:n_el] = src
                    write_scale_rows(ss, r0, rr)
                else:
                    fill_block_legacy(sx_flat, ss, None, r0, rr)
                res = gs.run({}, copy=False, prefilled=("x", "scale"))
                y = np.asarray(res[so], np.float32).reshape(M)
                pos = 0
                row = r0
                while pos < rr:
                    g = row // nch
                    j = row - g * nch
                    take = min(rr - pos, nch - j)
                    partial[g] += float(y[pos:pos + take].sum(dtype=np.float64))
                    pos += take
                    row += take
            mean_scaled = partial / float(inner)
            mean_flat = mean_scaled.astype(np.float32)
            tx_flat = tx.reshape(-1)
            for r0 in range(0, total_rows, M):
                rr = min(M, total_rows - r0)
                if exact_rows:
                    n_el = rr * vec
                    src = wflat[r0 * vec:r0 * vec + n_el]
                    if n_el >= 65536:
                        _fast_copy(tx_flat[:n_el], src)
                    else:
                        tx_flat[:n_el] = src
                    write_scale_rows(ts, r0, rr, mean_flat, tm)
                else:
                    fill_block_legacy(tx_flat, ts, tm, r0, rr, mean_flat)
                res = gt.run({}, copy=False, prefilled=("x", "scale", "mean"))
                y = np.asarray(res[to], np.float32).reshape(M)
                pos = 0
                row = r0
                while pos < rr:
                    g = row // nch
                    j = row - g * nch
                    take = min(rr - pos, nch - j)
                    qsum[g] += float(y[pos:pos + take].sum(dtype=np.float64))
                    pos += take
                    row += take
        else:
            bx = self._scratch_buf(("gn_x", M), (M, vec))
            bs = self._scratch_buf(("gn_s", M), (M, 1))
            bm = self._scratch_buf(("gn_m", M), (M, 1))
            bxflat = bx.reshape(-1)

            def block_feed(r0, rr, mean_flat=None):
                """准备整块 (M,vec) 输入与逐行 scale/mean。"""
                if not exact_rows:
                    fill_block_legacy(bxflat, bs, bm, r0, rr, mean_flat)
                    return bx
                if rr == M:
                    xfeed = wflat[r0 * vec:(r0 + rr) * vec].reshape(M, vec)
                else:
                    n_el = rr * vec
                    src = wflat[r0 * vec:r0 * vec + n_el]
                    if n_el >= 65536:
                        _fast_copy(bxflat[:n_el], src)
                    else:
                        bxflat[:n_el] = src
                    xfeed = bx
                write_scale_rows(bs, r0, rr, mean_flat, bm)
                return xfeed

            for r0 in range(0, total_rows, M):
                rr = min(M, total_rows - r0)
                xfeed = block_feed(r0, rr)
                y = np.asarray(self._call(sk, x=xfeed, scale=bs), np.float32).reshape(M)
                pos = 0
                row = r0
                while pos < rr:
                    g = row // nch
                    j = row - g * nch
                    take = min(rr - pos, nch - j)
                    partial[g] += float(y[pos:pos + take].sum(dtype=np.float64))
                    pos += take
                    row += take
            mean_scaled = partial / float(inner)
            mean_flat = mean_scaled.astype(np.float32)
            for r0 in range(0, total_rows, M):
                rr = min(M, total_rows - r0)
                xfeed = block_feed(r0, rr, mean_flat)
                y = np.asarray(
                    self._call(tk, x=xfeed, scale=bs, mean=bm), np.float32).reshape(M)
                pos = 0
                row = r0
                while pos < rr:
                    g = row // nch
                    j = row - g * nch
                    take = min(rr - pos, nch - j)
                    qsum[g] += float(y[pos:pos + take].sum(dtype=np.float64))
                    pos += take
                    row += take
        if sdirect is not None and tdirect is not None:
            nblocks = 2 * ((total_rows + M - 1) // M)
            self._stats["kernel_calls"] += nblocks
            self._stats["per_kind"][sk] = self._stats["per_kind"].get(sk, 0) + nblocks // 2
            self._stats["per_kind"][tk] = self._stats["per_kind"].get(tk, 0) + nblocks // 2
            self._graph_lru[sk] = self._graph_lru.get(sk, 0.0) + nblocks // 2
            self._graph_lru[tk] = self._graph_lru.get(tk, 0.0) + nblocks // 2
        var_scaled = qsum / float(inner)
        inv64 = inv_flat.astype(np.float64)
        mean_raw = (mean_scaled / inv64).reshape(n, groups)
        var_raw = (var_scaled / (inv64 * inv64)).reshape(n, groups)
        return mean_raw, var_raw

    def _group_norm_affine_params(self, args: list, attrs: dict):
        """Z38：只算 GroupNorm 统计并折叠成 (eff, bias_adj) 供融合 Conv 使用。

        数学与 _group_norm 的折叠路径一致（按组 2^k 缩放 + 融合统计 + float64
        归并），但不物化归一化/SiLU 后的整张激活，也无需 weight/bias 之外的
        中间结果。条件不满足（小张量、无统计内核、数值超界）返回 None，由调用方
        回退完整的 _group_norm(activate_silu=True)。
        """
        try:
            if len(args) < 3 or os.environ.get("NPUX_ZERO_NO_GN_FOLD"):
                return None
            x = _f32(args[0])
            if x.ndim != 4 or x.size < self.elem_vec:
                return None
            n, c, h, w = (int(v) for v in x.shape)
            groups = int(attrs.get("num_groups", attrs.get("groups", 1)) or 1)
            if groups < 1 or c % groups != 0:
                return None
            inner = (c // groups) * h * w
            if inner <= 0 or not (getattr(self, "_gn_stat_opts", None) or []):
                return None
            eps = float(attrs.get("epsilon", attrs.get("eps", 1e-5)))
            work = x.reshape(n, groups, inner)
            # Z41-23：大张量先走与 _gn_stats_mrow 完全相同的 torch 快路径；
            # 命中时无需再为内核缩放口径做整块 aminmax（快路径不使用 inv_gn）。
            got = (self._gn_stats_torch_fast(work, n, groups)
                   if int(work.size) >= 65536 else None)
            if got is None:
                if work.size >= 524288:
                    try:
                        tm = _torch_mod()
                        wt = tm.from_numpy(work)
                        wmin_t, wmax_t = tm.aminmax(wt, dim=2, keepdim=True)
                        wmax = wmax_t.numpy()
                        wmin = wmin_t.numpy()
                        gmax = np.maximum(wmax, -wmin).astype(np.float64)
                    except Exception:  # noqa: BLE001
                        wmax = work.max(axis=2, keepdims=True)
                        wmin = work.min(axis=2, keepdims=True)
                        gmax = np.maximum(wmax, -wmin).astype(np.float64)
                else:
                    wmax = work.max(axis=2, keepdims=True)
                    wmin = work.min(axis=2, keepdims=True)
                    gmax = np.maximum(wmax, -wmin).astype(np.float64)
                inv_gn = None
                if np.isfinite(gmax).all() and float(np.max(gmax)) > 1.5:
                    safe = np.where(gmax > 1e-30, gmax, 1.0)
                    exp = np.clip(np.floor(np.log2(safe)), -12, 20)
                    sc = np.exp2(exp).astype(np.float32)
                    sc = np.where(gmax > 0, sc, np.float32(1.0))
                    if np.any(sc != 1.0):
                        inv_gn = (1.0 / sc).astype(np.float32)
                if inv_gn is None:
                    inv_gn = np.ones((n, groups, 1), np.float32)
                got = self._gn_stats_mrow(work, inv_gn)
            if got is None:
                return None
            mean_raw, var_raw = got
            scale_p = _channel_param(args[1], c, 4)
            bias_p = _channel_param(args[2], c, 4)
            inv_root = 1.0 / np.sqrt(np.maximum(var_raw + float(eps), 1e-300))
            cg = c // groups
            inv_c = np.repeat(inv_root, cg, axis=1)
            inv_x = inv_c.reshape(n, c, 1, 1)
            eff = inv_x * scale_p.astype(np.float64)
            mean_c = np.repeat(mean_raw, cg, axis=1).reshape(n, c, 1, 1)
            bias_adj = bias_p.astype(np.float64) - mean_c * eff
            if (not np.all(np.isfinite(eff))
                    or not np.all(np.isfinite(bias_adj))
                    or float(np.max(np.abs(eff))) > 8192.0
                    or float(np.max(np.abs(bias_adj))) > 8192.0):
                return None
            return (x,
                    np.ascontiguousarray(eff.astype(np.float32).reshape(1, c, 1, 1)),
                    np.ascontiguousarray(
                        bias_adj.astype(np.float32).reshape(1, c, 1, 1)))
        except Exception:  # noqa: BLE001
            return None

    def _group_norm(self, args: list, attrs: dict, instance: bool = False,
                    activate_silu: bool = False) -> np.ndarray:
        if not args:
            raise UnsupportedOpError("GroupNormalization 缺少输入")
        x = _f32(args[0])
        if x.ndim < 2:
            raise UnsupportedOpError(f"GroupNormalization 需要 >=2D 输入，得到 {x.shape}")
        n, c = int(x.shape[0]), int(x.shape[1])
        groups = c if instance else int(attrs.get("num_groups", attrs.get("groups", 1)) or 1)
        if groups < 1 or c % groups != 0:
            raise UnsupportedOpError(f"GroupNormalization groups={groups} 不整除 C={c}")
        eps = float(attrs.get("epsilon", attrs.get("eps", 1e-5)))
        spatial = int(np.prod(x.shape[2:])) if x.ndim > 2 else 1
        inner = (c // groups) * spatial
        if inner <= 0:
            raise UnsupportedOpError(f"GroupNormalization 归一化维度为空：{x.shape}")
        if x.ndim == 4 and len(args) >= 3 and not instance:
            # Z4-8：常见 (N,C,H,W)/groups/eps 桶走预编译融合 GroupNormalization
            # 单内核；未命中桶的任意形状自动回退下方分解链，仍不触发编译。
            n4, c4, h4, w4 = (int(v) for v in x.shape)
            eps_tag = format(eps, ".0e").replace("-", "m")
            gn_kind = f"groupnorm_n{n4}_c{c4}_h{h4}_w{w4}_g{groups}_e{eps_tag}"
            if gn_kind in self._by_kind:
                s = _f32(args[1])
                b = _f32(args[2])
                if s.size == 1:
                    s = np.full((c4,), float(s.reshape(-1)[0]), np.float32)
                elif s.size == c4:
                    s = np.ascontiguousarray(s.reshape(c4))
                else:
                    s = None
                if b.size == 1:
                    b = np.full((c4,), float(b.reshape(-1)[0]), np.float32)
                elif b.size == c4:
                    b = np.ascontiguousarray(b.reshape(c4))
                else:
                    b = None
                if s is not None and b is not None:
                    use_kind = gn_kind
                    need_silu = False
                    if activate_silu:
                        silu_kind = gn_kind.replace("groupnorm_", "groupnorm_silu_", 1)
                        if silu_kind in self._by_kind:
                            use_kind = silu_kind
                        else:
                            need_silu = True
                    y = np.asarray(self._call(use_kind, x=np.ascontiguousarray(x),
                                              scale=s, bias=b), np.float32)
                    if need_silu:
                        y = self._unary("silu", y)
                        return y.reshape(x.shape)
                    return y.reshape(x.shape).copy()
        work = x.reshape(n, groups, inner)
        # NPU 内核按近似 f16 执行：不同 group 的动态范围可能相差几个数量级
        # （SDXL VAE 同一层里既有 max≈700 的 group，也有 std≈0.24 的 group）。
        # 全局统一缩放会让大 group 平方溢出、小 group 平方下溢，因此按组选
        # 2 的幂缩放 s_g 使每组 max|x/s_g|∈[1,2)，同时 eps_g = eps/s_g²；
        # 归一化正尺度不变，2^k 缩放不丢尾数，结果与未缩放数学等价。
        if work.size:
            # Z32：大张量用 torch.aminmax 单趟同时取每组 max/min（多线程归约），
            # 避免 numpy 的 max/min 两趟单线程扫描；小张量保持 numpy 快路径。
            if work.size >= 524288:
                try:
                    tm = _torch_mod()
                    wt = tm.from_numpy(work)
                    wmin_t, wmax_t = tm.aminmax(wt, dim=2, keepdim=True)
                    wmax = wmax_t.numpy()
                    wmin = wmin_t.numpy()
                    gmax = np.maximum(wmax, -wmin).astype(np.float64)
                except Exception:  # noqa: BLE001
                    wmax = work.max(axis=2, keepdims=True)
                    wmin = work.min(axis=2, keepdims=True)
                    gmax = np.maximum(wmax, -wmin).astype(np.float64)
            else:
                wmax = work.max(axis=2, keepdims=True)
                wmin = work.min(axis=2, keepdims=True)
                gmax = np.maximum(wmax, -wmin).astype(np.float64)
        else:
            gmax = np.zeros((n, groups, 1), np.float64)
        gn_scale = None
        inv_gn = None
        if work.size and np.isfinite(gmax).all() and float(np.max(gmax)) > 1.5:
            safe = np.where(gmax > 1e-30, gmax, 1.0)
            exp = np.clip(np.floor(np.log2(safe)), -12, 20)
            sc = np.exp2(exp).astype(np.float32)
            sc = np.where(gmax > 0, sc, np.float32(1.0))
            if np.any(sc != 1.0):
                gn_scale = sc
                inv_gn = (1.0 / sc).astype(np.float32)
        # Z4-36：大张量先走融合统计（gn_sum + gn_stats 只读 x 两趟，替代
        # scale mul / sub / sq mul / reduce 多趟全张量读写），再在原 x 上做
        # 一趟 affine(+SiLU)；mean 折进 bias，var 用 2^k 缩放反算回原尺度。
        if (len(args) >= 3 and work.size >= self.elem_vec
                and bool(getattr(self, "_gn_stat_opts", None))):
            if inv_gn is None:
                gn_scale = np.ones((n, groups, 1), np.float32)
                inv_gn = np.ones((n, groups, 1), np.float32)
            got = self._gn_stats_mrow(work, inv_gn)
            if got is not None:
                mean_raw, var_raw = got
                scale_p = _channel_param(args[1], c, x.ndim)
                bias_p = _channel_param(args[2], c, x.ndim)
                inv_root = 1.0 / np.sqrt(np.maximum(var_raw + float(eps), 1e-300))
                cg = c // groups
                inv_c = np.repeat(inv_root, cg, axis=1)  # (n, c)
                inv_x = inv_c.reshape((n, c) + (1,) * (x.ndim - 2))
                eff = inv_x * scale_p.astype(np.float64)
                mean_c = np.repeat(mean_raw, cg, axis=1).reshape(
                    (n, c) + (1,) * (x.ndim - 2))
                bias_adj = bias_p.astype(np.float64) - mean_c * eff
                if (not os.environ.get("NPUX_ZERO_NO_GN_FOLD")
                        and np.all(np.isfinite(eff)) and np.all(np.isfinite(bias_adj))
                        and float(np.max(np.abs(eff))) <= 8192.0
                        and float(np.max(np.abs(bias_adj))) <= 8192.0):
                    return self._wide_affine(
                        work.reshape(x.shape), eff.astype(np.float32),
                        bias_adj.astype(np.float32), silu=activate_silu)
                centered = self._binary(
                    "sub", work, mean_raw.reshape(n, groups, 1).astype(np.float32))
                # Z4-36：先减均值后，eff 乘到 centered 上不再有大均值抵消；
                # 与折叠路径共用同一份 host float64 统计，省掉 _norm_div 额外
                # 小张量 sqrt/缩放内核和独立 SiLU。
                if (np.all(np.isfinite(eff)) and np.all(np.isfinite(bias_p))
                        and float(np.max(np.abs(eff))) <= 8192.0
                        and float(np.max(np.abs(bias_p))) <= 8192.0):
                    return self._wide_affine(
                        centered.reshape(x.shape), eff.astype(np.float32),
                        bias_p, silu=activate_silu)
                y = self._norm_div(
                    centered, var_raw.reshape(n, groups, 1).astype(np.float32), eps)
                y = self._wide_affine(y.reshape(x.shape), scale_p, bias_p)
                if activate_silu:
                    y = self._unary("silu", y)
                return y
        if inv_gn is not None:
            # 旧通用路径：先把每组的 2^k 归一化系数乘进主激活并同步缩放 eps。
            work = self._binary("mul", work, inv_gn)
            eps = (eps / (gn_scale.astype(np.float64) ** 2)).astype(np.float32)
        # 统计量只有 (n, groups, 1) 个小张量：归约结果已在 host float64
        # 合并，直接 host 除 inner 得 mean/var，避免把可能 >65504 的
        # 平方和再喂给近似 f16 的逐元素除内核造成 inf（Z4-34）。
        wsum = self._reduce_with_axes(work, [2], 1, "sum")
        mean = (wsum.astype(np.float64) / float(inner)).astype(np.float32)
        centered = self._binary("sub", work, mean)
        sq = self._binary("mul", centered, centered)
        qsum = self._reduce_with_axes(sq, [2], 1, "sum")
        var = (qsum.astype(np.float64) / float(inner)).astype(np.float32)
        # Z4-35：带逐通道仿射的通用 GroupNorm 直接把 1/sqrt(var+eps) 在 host
        # 折算进通道 scale（再融合 SiLU），把原 div + affine + silu 三趟
        # 全张量内核合并为一趟 affine_silu；inv_root 过大（超出 NPU 近似 f16
        # 安全区）时退回 _norm_div 的 2 的幂缩放路径保证精度。
        if len(args) >= 3:
            scale = _channel_param(args[1], c, x.ndim)
            bias = _channel_param(args[2], c, x.ndim)
            eps64 = np.broadcast_to(np.asarray(eps, np.float64), var.shape)
            denom = var.astype(np.float64) + eps64
            inv_root = 1.0 / np.sqrt(np.maximum(denom, 1e-300))
            cg = c // groups
            inv_c = np.repeat(inv_root, cg, axis=1)  # (n, c, 1)
            inv_x = inv_c.reshape((n, c) + (1,) * (x.ndim - 2))
            eff = inv_x * scale.astype(np.float64)
            if (np.all(np.isfinite(eff)) and np.all(np.isfinite(bias))
                    and float(np.max(np.abs(eff))) <= 8192.0
                    and float(np.max(np.abs(bias))) <= 8192.0):
                y = self._wide_affine(
                    centered.reshape(x.shape), eff.astype(np.float32), bias,
                    silu=activate_silu)
                return y
            y = self._norm_div(centered, var, eps).reshape(x.shape)
            y = self._wide_affine(y, scale, bias)
            if activate_silu:
                y = self._unary("silu", y)
            return y
        y = self._norm_div(centered, var, eps).reshape(x.shape)
        if activate_silu:
            y = self._unary("silu", y)
        return y

    def _conv_transpose2d(self, args: list, attrs: dict) -> np.ndarray:
        """ConvTranspose2D：预编译 linear kernel 做逐像素投影，host 按 kernel tap 累加。"""
        if len(args) < 2:
            raise UnsupportedOpError("ConvTranspose 需要 x/weight 两个输入")
        x = _f32(args[0])
        w = _f32(args[1])
        if x.ndim != 4 or w.ndim != 4:
            raise UnsupportedOpError(
                f"ConvTranspose 当前只支持 4D NCHW/IOHW：x={x.shape}, w={w.shape}")
        strides = _as_int_list(attrs.get("strides", [1, 1]))
        dilations = _as_int_list(attrs.get("dilations", [1, 1]))
        pb = _as_int_list(attrs.get("pads_begin", attrs.get("pads", [0, 0])))
        pe = _as_int_list(attrs.get("pads_end", attrs.get("pads", [0, 0])))
        op = _as_int_list(attrs.get("output_padding", [0, 0]))
        for lst, name in ((strides, "strides"), (dilations, "dilations"),
                          (pb, "pads_begin"), (pe, "pads_end"), (op, "output_padding")):
            if len(lst) == 1:
                lst *= 2
            if len(lst) != 2:
                raise UnsupportedOpError(f"ConvTranspose {name} 非 2 元：{lst}")
        sh, sw = (int(v) for v in strides)
        dh, dw = (int(v) for v in dilations)
        pt, pl = int(pb[0]), int(pb[1])
        pbt, pr = int(pe[0]), int(pe[1])
        oph, opw = int(op[0]), int(op[1])
        if min(sh, sw, dh, dw) <= 0 or any(v < 0 for v in (pt, pl, pbt, pr, oph, opw)):
            raise UnsupportedOpError(
                f"ConvTranspose 参数非法：s={strides}, d={dilations}, pb={pb}, pe={pe}, op={op}")
        group = int(attrs.get("group", 1) or 1)
        n, cin, hin, win = x.shape
        cin_w, cout_g, kh, kw = w.shape
        if group < 1 or cin % group != 0 or cin_w != cin:
            raise UnsupportedOpError(
                f"ConvTranspose 权重/分组不匹配：x={x.shape}, w={w.shape}, group={group}")
        cin_g = cin // group
        cout = cout_g * group
        oh = (hin - 1) * sh - pt - pbt + dh * (kh - 1) + 1 + oph
        ow = (win - 1) * sw - pl - pr + dw * (kw - 1) + 1 + opw
        if oh <= 0 or ow <= 0:
            raise UnsupportedOpError(f"ConvTranspose 输出尺寸非法：oh={oh}, ow={ow}")
        out = np.empty((n, cout, oh, ow), np.float32)
        for g in range(group):
            xg = np.ascontiguousarray(x[:, g * cin_g:(g + 1) * cin_g])
            wg = np.ascontiguousarray(w[g * cin_g:(g + 1) * cin_g] if group > 1 else w)
            w2 = wg.reshape(cin_g, cout_g * kh * kw)
            rows = np.ascontiguousarray(xg.transpose(0, 2, 3, 1)).reshape(
                n * hin * win, cin_g)
            contrib = self._linear(rows, w2).reshape(n, hin, win, cout_g, kh, kw)
            contrib = contrib.transpose(0, 3, 4, 5, 1, 2)  # n,cout_g,kh,kw,hin,win
            acc = np.zeros((n, cout_g, oh, ow), np.float32)
            for ki in range(kh):
                base_h = ki * dh - pt
                ih0 = max(0, -(-((pt - ki * dh)) // sh))
                ih1 = min(hin, max(0, -((-(oh + pt - ki * dh)) // sh)))
                if ih1 <= ih0:
                    continue
                for kj in range(kw):
                    base_w = kj * dw - pl
                    iw0 = max(0, -(-((pl - kj * dw)) // sw))
                    iw1 = min(win, max(0, -((-(ow + pl - kj * dw)) // sw)))
                    if iw1 <= iw0:
                        continue
                    t_oh = base_h + ih0 * sh
                    t_ow = base_w + iw0 * sw
                    sl_h = slice(t_oh, t_oh + (ih1 - ih0) * sh, sh)
                    sl_w = slice(t_ow, t_ow + (iw1 - iw0) * sw, sw)
                    src = contrib[:, :, ki, kj, ih0:ih1, iw0:iw1]
                    tgt = acc[:, :, sl_h, sl_w]
                    acc[:, :, sl_h, sl_w] = self._binary("add", tgt, src)
            out[:, g * cout_g:(g + 1) * cout_g] = acc
        return out

    def _resize(self, args: list, attrs: dict) -> np.ndarray:
        """Resize：nearest / linear（逐轴线性插值），坐标计算在 host，线性组合走 kernel。"""
        if len(args) < 2:
            raise UnsupportedOpError("Resize 需要 x/scales 两个输入")
        x = _f32(args[0])
        scales = _f32(args[1]).reshape(-1)
        if scales.size != x.ndim:
            raise UnsupportedOpError(
                f"Resize scales 长度 {scales.size} 与输入 rank {x.ndim} 不一致")
        if np.any(scales <= 0):
            raise UnsupportedOpError(f"Resize scales 必须 >0：{scales}")
        mode = str(attrs.get("mode", "nearest") or "nearest")
        coord = str(attrs.get("coordinate_transformation_mode", "half_pixel") or "half_pixel")
        nearest_mode = str(attrs.get("nearest_mode", "floor") or "floor")
        if mode not in ("nearest", "linear"):
            raise UnsupportedOpError(f"Resize mode={mode} 暂不支持（仅 nearest/linear）")
        out_shape = tuple(max(1, int(round(float(x.shape[d]) * float(scales[d]))))
                          for d in range(x.ndim))
        # Z4-30：nearest + asymmetric/floor 的整数倍放大（VAE decoder 三次 2× 上采样）
        # 映射就是 i//k，可一次性用 broadcast view + 单次 C 拷贝 reshape 完成所有轴，
        # 替代逐轴 np.take 与重复 astype(copy=True) 拷贝（cProfile: _resize 0.119s/tile）。
        if mode == "nearest" and coord == "asymmetric" and nearest_mode == "floor":
            fast_axes = {}
            fast_ok = True
            for d in range(x.ndim):
                in_n, out_n = int(x.shape[d]), int(out_shape[d])
                if out_n == in_n:
                    continue
                k = out_n // in_n
                if k > 0 and out_n == in_n * k and float(scales[d]) == float(k):
                    fast_axes[d] = k
                else:
                    fast_ok = False
                    break
            if fast_ok and fast_axes:
                # Z34：4D NCHW 且只放大空间维时，torch 专用 nearest 内核比
                # repeat_interleave 两次整块拷贝快约 3–5×（1080P 三层上采样
                # 0.79→约 0.12s），整数倍时二者逐元素同映射（i//k）。
                if x.ndim == 4 and set(fast_axes) <= {2, 3}:
                    try:
                        tm = _torch_mod()
                        t = tm.from_numpy(x)
                        res = tm.nn.functional.interpolate(
                            t, size=(int(out_shape[2]), int(out_shape[3])),
                            mode="nearest")
                        return np.asarray(res.contiguous().numpy(), np.float32)
                    except Exception:  # noqa: BLE001
                        pass
                # Z32：大张量优先 torch repeat_interleave（C++ 连续写，实测
                # 1080P 三层上采样 0.35s vs 逐相位 strided 写入 0.78s）；
                # torch 不可用/失败时回退逐相位 strided 切片（已实测比
                # broadcast reshape 快约 12×、比 take+astype 快约 2.4×）。
                if x.size >= 65536:
                    try:
                        tm = _torch_mod()
                        t = tm.from_numpy(x)
                        for d in sorted(fast_axes):
                            t = t.repeat_interleave(int(fast_axes[d]), dim=int(d))
                        if t.dtype != tm.float32:
                            t = t.to(tm.float32)
                        return np.asarray(t.contiguous().numpy(), np.float32)
                    except Exception:  # noqa: BLE001
                        pass
                out = np.empty(out_shape, np.float32)
                fast_items = sorted(fast_axes.items())
                combos = [()]
                for _, k in fast_items:
                    combos = [c + (i,) for c in combos for i in range(k)]
                for offsets in combos:
                    sel = [slice(None)] * x.ndim
                    for off, (d, k) in zip(offsets, fast_items):
                        sel[d] = slice(int(off), None, int(k))
                    out[tuple(sel)] = x
                return out
        work = x
        for d in range(x.ndim):
            in_n, out_n = int(x.shape[d]), int(out_shape[d])
            if out_n == in_n:
                continue
            sc = float(scales[d])
            if mode == "nearest":
                src = _resize_coords(out_n, in_n, coord, nearest_mode, sc)
                idx = np.clip(src, 0, in_n - 1).astype(np.int64)
                work = np.take(work, idx, axis=d)
                if work.dtype != np.float32:
                    work = work.astype(np.float32)
            else:
                src = _resize_coords(out_n, in_n, coord, "round_prefer_floor", sc,
                                     linear=True)
                src = np.clip(src, 0.0, in_n - 1.0)
                lo = np.floor(src).astype(np.int64)
                hi = np.minimum(lo + 1, in_n - 1)
                w1 = (src - lo).astype(np.float32)
                w0 = (1.0 - w1).astype(np.float32)
                a = np.take(work, lo, axis=d).astype(np.float32)
                b = np.take(work, hi, axis=d).astype(np.float32)
                bshape = [1] * work.ndim
                bshape[d] = out_n
                w0b = w0.reshape(bshape)
                w1b = w1.reshape(bshape)
                work = self._binary("add", self._binary("mul", a, w0b),
                                    self._binary("mul", b, w1b))
        return np.ascontiguousarray(work, dtype=np.float32)

    def _gather(self, args: list, attrs: dict) -> np.ndarray:
        if len(args) < 2:
            raise UnsupportedOpError("Gather 需要 data/indices 两个输入")
        data = np.asarray(args[0])
        idx = _as_indices(args[1])
        if data.ndim == 0:
            raise UnsupportedOpError("Gather 数据不能是标量")
        batch_dims = int(attrs.get("batch_dims", 0) or 0)
        if batch_dims != 0:
            raise UnsupportedOpError(f"Gather batch_dims={batch_dims} 暂不支持")
        axis = int(attrs.get("axis", 0))
        if axis < 0:
            axis += data.ndim
        if axis < 0 or axis >= data.ndim:
            raise UnsupportedOpError(f"Gather axis 越界：{axis}, ndim={data.ndim}")
        dim = data.shape[axis]
        idx = np.where(idx < 0, idx + dim, idx)
        if idx.size and (idx.min() < 0 or idx.max() >= dim):
            raise UnsupportedOpError(
                f"Gather 索引越界：axis={axis}, dim={dim}, "
                f"范围=[{int(idx.min())}, {int(idx.max())}]")
        return np.take(data, idx, axis=axis)

    def _gather_elements(self, args: list, attrs: dict) -> np.ndarray:
        if len(args) < 2:
            raise UnsupportedOpError("GatherElements 需要 data/indices 两个输入")
        data = np.asarray(args[0])
        idx = _as_indices(args[1])
        if data.ndim == 0 or idx.ndim != data.ndim:
            raise UnsupportedOpError(
                f"GatherElements 需要同秩张量：data={data.shape}, idx={idx.shape}")
        axis = int(attrs.get("axis", 0))
        if axis < 0:
            axis += data.ndim
        if axis < 0 or axis >= data.ndim:
            raise UnsupportedOpError(f"GatherElements axis 越界：{axis}")
        dim = data.shape[axis]
        idx = np.where(idx < 0, idx + dim, idx)
        if idx.size and (idx.min() < 0 or idx.max() >= dim):
            raise UnsupportedOpError(
                f"GatherElements 索引越界：axis={axis}, dim={dim}")
        try:
            return np.take_along_axis(data, idx, axis=axis)
        except ValueError as exc:
            raise UnsupportedOpError(
                f"GatherElements 形状不兼容：data={data.shape}, idx={idx.shape}, axis={axis}") from exc

    def _cast(self, x: np.ndarray, attrs: dict) -> np.ndarray:
        to = int(attrs.get("to", 1))
        arr = np.asarray(x)
        if to in (1, 10, 11):  # float32 / float16 / float64（内部统一 f32）
            return _f32(arr)
        table = {2: np.uint8, 3: np.int8, 5: np.int16, 6: np.int32, 7: np.int64}
        if to in table:
            return arr.astype(table[to])
        if to == 9:
            return arr != 0
        raise UnsupportedOpError(f"Cast to={to} 暂不支持")

    # ------------------------------------------------------------ 图解释
    def _run_op(self, op, args, residual=None, _pre_scale: float = 1.0):
        t = op.type
        attrs = getattr(op, "attrs", None) or {}
        if t not in _F16_PASSTHROUGH_OPS:
            if any(isinstance(a, np.ndarray) and a.dtype == np.float16
                   for a in args):
                args = [_f32(a) if isinstance(a, np.ndarray)
                        and a.dtype == np.float16 else a for a in args]
            if isinstance(residual, np.ndarray) and residual.dtype == np.float16:
                residual = _f32(residual)
        if t == "Identity":
            if len(args) != 1:
                raise UnsupportedOpError(f"Identity 需要 1 个输入，得到 {len(args)}")
            return args[0]
        if t in ("MatMul", "Gemm"):
            if len(args) < 2:
                raise UnsupportedOpError(f"{t} 需要 2 个输入，得到 {len(args)}")
            if t == "Gemm":
                alpha = float(attrs.get("alpha", 1.0))
                beta = float(attrs.get("beta", 1.0))
            x, w = args[0], args[1]
            if int(attrs.get("transA", 0) or 0) and x.ndim >= 2:
                x = np.swapaxes(x, -2, -1)
            if int(attrs.get("transB", 0) or 0) and w.ndim >= 2:
                w = np.swapaxes(w, -2, -1)
            bias = args[2] if len(args) >= 3 else None
            if (isinstance(w, np.ndarray) and w.dtype == np.float16 and w.ndim == 2
                    and t == "Gemm" and float(attrs.get("alpha", 1.0)) == 1.0
                    and float(attrs.get("beta", 1.0)) == 1.0
                    and x is not None and np.ndim(x) >= 1):
                return self._matmul_f16(x, w, bias, acc=residual,
                                        _pre_scale=_pre_scale)
            if (isinstance(w, np.ndarray) and w.dtype == np.float16 and w.ndim == 2
                    and t == "MatMul" and np.ndim(x) >= 1):
                return self._matmul_f16(x, w, bias, acc=residual,
                                        _pre_scale=_pre_scale)
            if t == "Gemm" and (alpha != 1.0 or beta != 1.0):
                out = self._matmul(x, w, None, _pre_scale=_pre_scale)
                if alpha != 1.0:
                    out = self._binary("mul", out, np.float32(alpha))
                if bias is not None and beta != 0.0:
                    b = bias if beta == 1.0 else self._binary("mul", _f32(bias), np.float32(beta))
                    out = self._binary("add", out, b)
                if residual is not None:
                    out = self._binary("add", out, residual)
                return out
            return self._matmul(x, w, bias, acc=residual, _pre_scale=_pre_scale)
        if t == "Mod":
            return self._mod(args, attrs)
        if t in _BINARY_KINDS:
            if len(args) != 2:
                raise UnsupportedOpError(f"{t} 需要 2 个输入，得到 {len(args)}")
            return self._binary(_BINARY_KINDS[t], args[0], args[1])
        if t in _UNARY_KINDS:
            if len(args) != 1:
                raise UnsupportedOpError(f"{t} 需要 1 个输入，得到 {len(args)}")
            return self._param_unary(t, args[0], attrs)
        if t == "Clip":
            if len(args) != 1:
                raise UnsupportedOpError(f"Clip 需要 1 个输入，得到 {len(args)}")
            return self._clip(args[0], attrs)
        if t == "Conv":
            return self._conv2d(args, attrs)
        if t == "ConvTranspose":
            return self._conv_transpose2d(args, attrs)
        if t in ("AveragePool", "MaxPool"):
            return self._pool2d(args, attrs, t)
        if t in ("GlobalAveragePool", "GlobalMaxPool"):
            return self._global_pool(args, attrs, t)
        if t == "BatchNormalization":
            return self._batchnorm(args, attrs)
        if t == "GroupNormalization":
            return self._group_norm(args, attrs, instance=False)
        if t == "InstanceNormalization":
            return self._group_norm(args, attrs, instance=True)
        if t == "LogSoftmax":
            if len(args) != 1:
                raise UnsupportedOpError(
                    f"LogSoftmax 需要 1 个输入，得到 {len(args)}")
            return self._logsoftmax(args[0], int(attrs.get("axis", -1)))
        if t == "ArgMax":
            if len(args) != 1:
                raise UnsupportedOpError(f"ArgMax 需要 1 个输入，得到 {len(args)}")
            return self._argmax(args[0], attrs)
        if t == "TopK":
            vals, inds = self._topk(args, attrs)
            return vals if len(op.outputs) == 1 else (vals, inds)
        if t == "Trilu":
            return self._trilu(args, attrs)
        if t == "ScatterND":
            return self._scatter_nd(args, attrs)
        if t == "IndexReduce":
            return self._index_reduce(args, attrs)
        if t == "Resize":
            return self._resize(args, attrs)
        if t == "GridSample":
            return self._grid_sample(args, attrs)
        if t == "NanToNum":
            return self._nan_to_num(args, attrs)
        if t == "Softmax":
            if len(args) != 1:
                raise UnsupportedOpError(f"Softmax 需要 1 个输入，得到 {len(args)}")
            return self._softmax(args[0], int(attrs.get("axis", -1)))
        if t == "LayerNormalization":
            if len(args) < 1 or len(args) > 3:
                raise UnsupportedOpError(
                    f"LayerNormalization 需要 x[/scale[/bias]]，得到 {len(args)} 个输入")
            scale = args[1] if len(args) >= 2 else 1.0
            bias = args[2] if len(args) >= 3 else 0.0
            return self._layernorm(args[0], scale, bias,
                                   int(attrs.get("axis", -1)),
                                   float(attrs.get("epsilon", 1e-5)))
        if t in ("ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin",
                 "ReduceProd", "ReduceL2"):
            if len(args) != 1:
                raise UnsupportedOpError(f"{t} 需要 1 个输入，得到 {len(args)}")
            return self._reduce_op(t, args[0], attrs)
        if t == "Reshape":
            if not args:
                raise UnsupportedOpError("Reshape 缺少输入")
            shape = attrs.get("shape", args[1] if len(args) >= 2 else None)
            return self._reshape(np.asarray(args[0]), shape)
        if t == "Transpose":
            if len(args) != 1:
                raise UnsupportedOpError(f"Transpose 需要 1 个输入，得到 {len(args)}")
            return self._transpose(np.asarray(args[0]), attrs)
        if t == "Squeeze":
            if len(args) != 1:
                raise UnsupportedOpError(f"Squeeze 需要 1 个输入，得到 {len(args)}")
            return self._squeeze(np.asarray(args[0]), attrs)
        if t == "Unsqueeze":
            if len(args) != 1:
                raise UnsupportedOpError(f"Unsqueeze 需要 1 个输入，得到 {len(args)}")
            return self._unsqueeze(np.asarray(args[0]), attrs)
        if t == "Flatten":
            if len(args) != 1:
                raise UnsupportedOpError(f"Flatten 需要 1 个输入，得到 {len(args)}")
            return self._flatten(np.asarray(args[0]), attrs)
        if t == "Concat":
            return self._concat(args, attrs)
        if t == "Slice":
            if not args:
                raise UnsupportedOpError("Slice 缺少输入")
            return self._slice(np.asarray(args[0]), args, attrs)
        if t == "Expand":
            if not args:
                raise UnsupportedOpError("Expand 缺少输入")
            shape = attrs.get("shape", args[1] if len(args) >= 2 else None)
            return self._expand(np.asarray(args[0]), shape)
        if t == "Tile":
            if not args:
                raise UnsupportedOpError("Tile 缺少输入")
            reps = attrs.get("repeats", args[1] if len(args) >= 2 else None)
            return self._tile(np.asarray(args[0]), reps)
        if t == "Pad":
            if not args:
                raise UnsupportedOpError("Pad 缺少输入")
            return self._pad(np.asarray(args[0]), args, attrs)
        if t == "Gather":
            return self._gather(args, attrs)
        if t == "GatherElements":
            return self._gather_elements(args, attrs)
        if t == "Cast":
            if len(args) != 1:
                raise UnsupportedOpError(f"Cast 需要 1 个输入，得到 {len(args)}")
            return self._cast(args[0], attrs)
        raise UnsupportedOpError(
            f"算子 {t!r} 不在预编译内核库覆盖范围（zero-compile runtime 不调用编译器）")

    def _weight_f32_cached(self, w) -> np.ndarray:
        """图常量权重按数组身份缓存 f32 副本（插件 f16 权重免每次 run 重拷）。"""
        if not isinstance(w, np.ndarray):
            return _f32(w)
        if w.dtype == np.float32:
            # 已是 f32 时保留原布局/转置视图：流式预排版权重依赖非 C 视图
            # 在 Gemm transB 或 Conv 重排后零拷贝得到 C 连续布局。
            return w
        try:
            ptr = int(w.ctypes.data)
        except Exception:
            return _f32(w)
        key = (id(w), ptr, tuple(w.shape), tuple(w.strides), w.dtype.str)
        cache = getattr(self, "_weight_f32_cache", None)
        if cache is None:
            self._weight_f32_cache = cache = {}
        hit = cache.get(key)
        if hit is not None and hit[0]() is w:
            return hit[1]
        arr = _f32(w)
        # Z18：缓存项必须随原数组释放立即失效。图建好后 TorchExportRunner 会把
        # 占位 f32 权重替换成 _placeholder，若只靠 4096 条上限淘汰，旧 f32 副本
        # 会一直滞留（SDXL 80 块累计约 +13GB Private，插件进程内存压力显著）。
        def _evict(_ref, _key=key, _cache=cache):
            _cache.pop(_key, None)
        try:
            ref = weakref.ref(w, _evict)
        except TypeError:
            return arr
        if len(cache) >= 4096:
            for k in [k for k, v in cache.items() if v[0]() is None]:
                cache.pop(k, None)
            if len(cache) >= 4096:
                cache.pop(next(iter(cache)))
        cache[key] = (ref, arr)
        return arr

    def prewarm_graph(self, graph) -> dict:
        """Z5-1：在绑定阶段做一次性权重预排版（f32 副本 / Conv / Linear）。

        只处理图常量权重，不依赖输入 shape 的运行时值（Conv 用图静态 shape
        判断是否可能走 im2col；命中原生/x 方向 tiled 桶则跳过重排）。所有缓存
        仍按底层权重数组弱引用失效，权重热换或原地修改后自动重建，零编译不变。
        """
        t0 = time.perf_counter()
        stats = {"weight_f32": 0, "linear_c": 0, "conv_reorder": 0,
                 "linear_names": [], "conv_names": [],
                 "seconds": 0.0, "error": ""}
        weights = getattr(graph, "weights", None) or {}
        if not isinstance(weights, dict) or not weights:
            stats["seconds"] = round(time.perf_counter() - t0, 4)
            return stats
        vals = {}
        for name, w in weights.items():
            try:
                arr = self._weight_f32_cached(w)
            except Exception:
                continue
            vals[name] = arr
            stats["weight_f32"] += 1
        try:
            ops = list(graph.topo())
            next_by_out = {}
            for oi, op in enumerate(ops[:-1]):
                for on in list(getattr(op, "outputs", None) or [])[:1]:
                    next_by_out[on] = ops[oi + 1]
            for op in ops:
                t = getattr(op, "type", None)
                ins = list(getattr(op, "inputs", None) or [])
                if not ins:
                    continue
                if t in ("Gemm", "MatMul"):
                    if len(ins) < 2:
                        continue
                    arr = vals.get(ins[1])
                    if isinstance(arr, np.ndarray) and arr.ndim == 2:
                        attrs = getattr(op, "attrs", None) or {}
                        if t == "Gemm" and int(attrs.get("transB", 0) or 0):
                            arr = np.swapaxes(arr, -2, -1)
                        if not arr.flags["C_CONTIGUOUS"]:
                            self._linear_weight_c(arr)
                            stats["linear_c"] += 1
                            if isinstance(ins[1], str) and ins[1] not in stats["linear_names"]:
                                stats["linear_names"].append(ins[1])
                    continue
                if t != "Conv" or len(ins) < 2:
                    continue
                w = vals.get(ins[1])
                if not isinstance(w, np.ndarray) or w.ndim != 4:
                    continue
                attrs = getattr(op, "attrs", None) or {}
                if int(attrs.get("group", 1) or 1) != 1:
                    continue
                outs = list(getattr(op, "outputs", None) or [])
                nxt = next_by_out.get(outs[0]) if outs else None
                if (nxt is not None
                        and getattr(nxt, "type", None) == "BatchNormalization"
                        and list(getattr(nxt, "inputs", None) or [])[:1] == outs):
                    # Conv->BN 折叠路径使用 BN 合成后的预转置权重，不重排原权重。
                    continue
                # 静态 shape 判断原生桶 / 任意 H/W 空间 tiled 原生桶：命中时
                # Conv 直接用 C 连续权重，无需 OIHW→(K,O) 重排。
                try:
                    xs = tuple(int(v) for v in graph.shape_of(ins[0]))
                except Exception:
                    xs = None
                nhwc = True
                if xs is not None and len(xs) == 4:
                    N, C, H, W = xs
                    O, _Cg, kH, kW = (int(v) for v in w.shape)
                    st = _as_int_list(attrs.get("strides", [1, 1]))
                    st = st * 2 if len(st) == 1 else st
                    dil = _as_int_list(attrs.get("dilations", [1, 1]))
                    dil = dil * 2 if len(dil) == 1 else dil
                    pads = _as_int_list(attrs.get("pads", [0, 0, 0, 0]))
                    pads = [pads[0], pads[1], pads[0], pads[1]] if len(pads) == 2 else pads
                    skip_ohwi = False
                    if len(st) == 2 and len(dil) == 2 and len(pads) == 4:
                        sh, sw = int(st[0]), int(st[1])
                        dh, dw = int(dil[0]), int(dil[1])
                        pt, pl, pb, pr = (int(v) for v in pads)
                        eff_h = (kH - 1) * dh + 1
                        eff_w = (kW - 1) * dw + 1
                        if (N == 1 and dh == 1 and dw == 1
                                and pt >= 0 and pl >= 0 and pb >= 0 and pr >= 0
                                and H + pt + pb >= eff_h and W + pl + pr >= eff_w):
                            oh = (H + pt + pb - eff_h) // sh + 1
                            ow = (W + pl + pr - eff_w) // sw + 1
                            for use_res in (False, True):
                                key = ((N, C, H, W), (O, C, kH, kW), (sh, sw),
                                       (pt, pl, pb, pr), use_res, (N, O, oh, ow))
                                if (key in self._conv_native
                                        or key in self._conv_native16):
                                    skip_ohwi = True
                                    break
                            if (not skip_ohwi and sh == 1 and sw == 1
                                    and pt == pl == pb == pr
                                    and H + pt + pb - eff_h + 1 == H
                                    and W + pl + pr - eff_w + 1 == W):
                                for use_res in (False, True):
                                    _tkey = (C, O, kH, kW, pt, use_res)
                                    for S, _kind, *_rest in (
                                            list(self._conv_tile_opts.get(_tkey, ()))
                                            + list(self._conv_tile_opts16.get(_tkey, ()))):
                                        T = S - 2 * pt
                                        if (T <= 0 or S < max(kH, kW)
                                                or S * S * C * 4 > 160 * 1024 * 1024):
                                            continue
                                        skip_ohwi = True
                                        break
                                    if skip_ohwi:
                                        break
                        nhwc = (kH * kW > 1 or (sh == 1 and sw == 1
                                                and dh == 1 and dw == 1))
                    if skip_ohwi:
                        continue
                self._conv_weight_ohwi(w, nhwc=nhwc)
                stats["conv_reorder"] += 1
                if isinstance(ins[1], str):
                    stats["conv_names"].append(
                        [ins[1], "nhwc" if nhwc else "nchw"])
        except Exception as exc:
            stats["error"] = f"{type(exc).__name__}: {exc}"
        stats["seconds"] = round(time.perf_counter() - t0, 4)
        return stats

    def _plan_cache_key(self, graph, ops, vals):
        weights = getattr(graph, "weights", None) or {}
        try:
            scalar_sig = tuple(sorted(
                (str(k), round(float(np.asarray(v, np.float32).reshape(-1)[0]), 6))
                for k, v in vals.items()
                if isinstance(v, np.ndarray) and v.size == 1
            ))
        except Exception:
            scalar_sig = None
        # 注意不能用 execute 内 list(graph.topo()) 的 id：每次调用都是新 list，
        # 会让缓存永远 miss；用图自身的静态算子表身份 + 长度作为拓扑指纹。
        topo_id = id(getattr(graph, "ops", None))
        return (id(self), topo_id, len(ops), id(weights), len(weights), scalar_sig)

    def _plan_cache_get(self, graph, ops, vals):
        hit = getattr(graph, "_zero_plan_cache", None)
        if hit is None:
            return None
        try:
            key = self._plan_cache_key(graph, ops, vals)
        except Exception:
            return None
        if hit[0] != key:
            return None
        return hit[1]

    def _plan_cache_set(self, graph, ops, vals, plan):
        try:
            key = self._plan_cache_key(graph, ops, vals)
            graph._zero_plan_cache = (key, plan)
        except Exception:
            pass

    def _bf16_round_value(self, v, protect=None):
        """对算子输出递归应用 BF16 语义舍入（仅 f32 ndarray；其余原样）。"""
        if isinstance(v, np.ndarray) and v.dtype == np.float32 and v.size:
            done = self.__dict__.get("_bf16_done")
            if done is None:
                self._bf16_done = done = {}
            rec = done.get(id(v))
            if rec is not None and rec() is v:
                return v
            inplace = bool(protect is not None and protect.allows_inplace(v)
                           and not self._is_usm_span(v))
            out = _bf16_round_f32(v, inplace=inplace)
            done[id(out)] = weakref.ref(out)
            return out
        if isinstance(v, (tuple, list)):
            return type(v)(self._bf16_round_value(x, protect) for x in v)
        return v

    def _bf16_is_done(self, v) -> bool:
        if not isinstance(v, np.ndarray):
            return False
        done = self.__dict__.get("_bf16_done")
        if not done:
            return False
        rec = done.get(id(v))
        return rec is not None and rec() is v

    def _mark_bf16_done(self, v) -> None:
        if isinstance(v, np.ndarray):
            done = self.__dict__.get("_bf16_done")
            if done is None:
                self._bf16_done = done = {}
            done[id(v)] = weakref.ref(v)
        elif isinstance(v, (tuple, list)):
            for x in v:
                self._mark_bf16_done(x)

    def execute(self, graph, feeds: dict, copy: bool = True, *,
                bf16_round: bool | None = None) -> dict:
        """执行一个 npux.ir.Graph；所有权重/输入均按 f32 送入预编译内核。

        ``bf16_round=True`` 时在 host 侧把每个算子输出按 BF16 语义 RNE 舍入
        （仍以 f32 承载，不增加常驻显存），用于 FP16 存储 + BF16 算力语义模拟；
        默认关闭，性能基线路径零额外开销。
        """
        _bf16_round = bool(self.bf16_activation_rounding
                           if bf16_round is None else bf16_round)
        self._exec_bf16_round = _bf16_round
        vals = _ProtectedVals()
        keep_f16 = getattr(graph, "_zero_keep_f16_weights", None)
        for name, w in (getattr(graph, "weights", None) or {}).items():
            if (keep_f16 and name in keep_f16 and isinstance(w, np.ndarray)
                    and w.dtype == np.float16):
                vals[name] = w
            else:
                vals[name] = self._weight_f32_cached(w)
        for name, x in feeds.items():
            if (isinstance(x, np.ndarray) and x.dtype == np.float16
                    and not os.environ.get("NPUX_NO_F16_CHAIN")):
                vals[name] = x
            else:
                vals[name] = _f32(x)
        self._b_contig_cache = {}
        self._flash_tile_cache = {}
        self._bf16_done = {}
        self._b_contig_bytes = 0
        self._feed_session = object()
        ops = list(graph.topo())
        # 静态窥孔融合（单消费者、非图输出）：
        #   1) Conv -> BatchNormalization -> (Relu)：BN 折叠进 Conv 权重/偏置，
        #      后者若接 Relu 则同时融合进 linear_relu 内核；
        #   2) BatchNormalization -> Relu（独立 BN）：走 affine_relu 融合内核；
        #   3) Add -> Relu：走 add_relu 融合内核。
        # 少一次整张量逐元素命令往返；数值与逐算子执行等价。
        fuse_plan = {}
        conv_fold_plan = {}
        add_relu_plan = {}
        sub_exp_plan = {}
        conv_add_plan = {}
        matmul_add_plan = {}
        gn_silu_plan = {}
        gn_silu_conv_plan = {}
        affine_conv_plan = {}
        act_plan = {}
        softmax_scale_plan = {}
        softmax_scale_mask_plan = {}
        decomp_softmax_plan = {}
        # Z41-2：LayerNorm 子块超级内核计划（均按 LayerNorm 算子索引触发）
        ln_gemm_plan = {}
        ln_qkv_plan = {}
        ln_ffn_plan = {}
        # Z41-3：Flash-style 融合注意力计划（按 QK MatMul 索引触发）
        flash_attn_plan = {}
        skip_idx = set()
        plan_hit = self._plan_cache_get(graph, ops, vals) if len(ops) >= 2 else None
        if plan_hit is not None:
            (fuse_plan, conv_fold_plan, add_relu_plan, sub_exp_plan,
             conv_add_plan, matmul_add_plan, gn_silu_plan, gn_silu_conv_plan,
             affine_conv_plan, act_plan, softmax_scale_plan,
             softmax_scale_mask_plan, decomp_softmax_plan,
             ln_gemm_plan, ln_qkv_plan, ln_ffn_plan, flash_attn_plan,
             skip_idx) = plan_hit
        elif len(ops) >= 2:
            consumers = {}
            consumers_ops = {}
            for _i, op in enumerate(ops):
                for name in op.inputs:
                    consumers[name] = consumers.get(name, 0) + 1
                    consumers_ops.setdefault(name, []).append(_i)
            producer_idx = {}
            for _i, op in enumerate(ops):
                for _oname in op.outputs:
                    producer_idx[_oname] = _i
            out_names = {t.name for t in graph.outputs}
            # Z41-2：LayerNorm 子块超级内核（LN+Gemm / LN+QKV / LN+FFN）。
            # 命中档位由 manifest 决定，未命中自动走后续原有融合/普通算子链；
            # 计划只记录图内张量名，执行时按当前 vals 取权重/偏置，换权重零编译。
            if self._ln_gemm_opts or self._ln_qkv_opts or self._ln_ffn_opts:
                def _ln_scalar_val(nm):
                    if nm not in vals:
                        return None
                    try:
                        arr = np.asarray(vals[nm])
                        if arr.size == 1:
                            return float(arr.reshape(-1)[0])
                    except Exception:  # noqa: BLE001
                        return None
                    return None

                def _ln_shape(nm):
                    try:
                        return tuple(int(v) for v in graph.shape_of(nm))
                    except Exception:  # noqa: BLE001
                        return None

                def _ln_gemm_match(gi):
                    gop = ops[gi]
                    if (getattr(gop, "type", None) != "Gemm"
                            or len(gop.inputs) not in (2, 3)
                            or len(gop.outputs) != 1):
                        return None
                    attrs = getattr(gop, "attrs", None) or {}
                    if int(attrs.get("transA", 0) or 0) != 0:
                        return None
                    if int(attrs.get("transB", 0) or 0) != 1:
                        return None
                    if (abs(float(attrs.get("alpha", 1.0)) - 1.0) > 1e-9
                            or abs(float(attrs.get("beta", 1.0)) - 1.0) > 1e-9):
                        return None
                    hn = gop.inputs[0]
                    wn = gop.inputs[1]
                    bn = gop.inputs[2] if len(gop.inputs) == 3 else None
                    if wn not in vals:
                        return None
                    if producer_idx.get(wn, -1) >= 0:
                        return None
                    if bn is not None:
                        if bn not in vals or producer_idx.get(bn, -1) >= 0:
                            return None
                        bs = _ln_shape(bn)
                        if bs is None or len(bs) != 1:
                            return None
                    else:
                        bs = None
                    hs = _ln_shape(hn)
                    ws = _ln_shape(wn)
                    os_ = _ln_shape(gop.outputs[0])
                    if (hs is None or ws is None or os_ is None
                            or len(hs) < 2 or len(ws) != 2
                            or len(os_) != len(hs)
                            or list(hs[:-1]) != list(os_[:-1])):
                        return None
                    kk, nn = hs[-1], os_[-1]
                    if kk <= 0 or nn <= 0 or ws != (nn, kk):
                        return None
                    if bs is not None and bs[0] != nn:
                        return None
                    return {"idx": gi, "w": wn, "b": bn,
                            "out": gop.outputs[0], "out_shape": os_,
                            "n": nn, "k": kk}

                def _ln_info(li):
                    if li in skip_idx:
                        return None
                    lop = ops[li]
                    if (getattr(lop, "type", None) != "LayerNormalization"
                            or len(lop.inputs) < 3 or len(lop.outputs) != 1):
                        return None
                    attrs = getattr(lop, "attrs", None) or {}
                    if abs(float(attrs.get("epsilon", 1e-5)) - 1e-5) > 1e-12:
                        return None
                    h = lop.outputs[0]
                    if h in out_names:
                        return None
                    hs = _ln_shape(h)
                    if hs is None or len(hs) < 2:
                        return None
                    axis = int(attrs.get("axis", -1))
                    if axis < 0:
                        axis += len(hs)
                    if axis != len(hs) - 1:
                        return None
                    width = hs[-1]
                    rows = 1
                    for v in hs[:-1]:
                        rows *= v
                    if width <= 0 or rows <= 0:
                        return None
                    xn, sn, bn = lop.inputs[0], lop.inputs[1], lop.inputs[2]
                    if sn not in vals or bn not in vals:
                        return None
                    if producer_idx.get(sn, -1) >= 0 or producer_idx.get(bn, -1) >= 0:
                        return None
                    try:
                        sa = np.asarray(vals[sn])
                        ba = np.asarray(vals[bn])
                    except Exception:  # noqa: BLE001
                        return None
                    if tuple(sa.shape) != (width,) or tuple(ba.shape) != (width,):
                        return None
                    return {"h": h, "shape": hs, "width": width, "rows": rows,
                            "x": xn, "ln_s": sn, "ln_b": bn}

                def _pick_tile(opts, match_fn, rows, allow_pad=False):
                    best = None
                    for opt in opts:
                        if rows < opt[1]:
                            # Z41-19：允许超过半满的大 tile 做零填充补齐（如
                            # 2040 行用 m2048 档一次完成）；仅 FFN2 开启，其余
                            # 超核保持原口径不动。
                            if not (allow_pad and rows * 2 > opt[1]):
                                continue
                        if not match_fn(opt):
                            continue
                        mt = opt[1]
                        cost = opt[4]
                        tiles = (rows + mt - 1) // mt
                        est = tiles * cost
                        if best is None or est < best[0]:
                            best = (est, opt)
                    return None if best is None else best[1]

                def _slice_spec(sop):
                    attrs = getattr(sop, "attrs", None) or {}
                    def pick(key, idx):
                        v = attrs.get(key)
                        if v is not None:
                            return v
                        if len(sop.inputs) > idx:
                            nm = sop.inputs[idx]
                            if nm in vals:
                                return vals[nm]
                        return None
                    st = pick("starts", 1); en = pick("ends", 2)
                    ax = pick("axes", 3); sp = pick("steps", 4)
                    if st is None or en is None:
                        return None
                    try:
                        st_l = _as_int_list(st); en_l = _as_int_list(en)
                        ax_l = _as_int_list(ax) if ax is not None else [0]
                        sp_l = _as_int_list(sp) if sp is not None else [1]
                    except Exception:  # noqa: BLE001
                        return None
                    if not (len(st_l) == len(en_l) == len(ax_l) == len(sp_l) == 1):
                        return None
                    return int(st_l[0]), int(en_l[0]), int(ax_l[0]), int(sp_l[0])

                def _try_ln_ffn(li, info):
                    if not self._ln_ffn_opts:
                        return False
                    h = info["h"]; hs = info["shape"]
                    width = info["width"]; rows = info["rows"]
                    cs = consumers_ops.get(h, [])
                    if len(cs) != 1 or consumers.get(h, 0) != 1:
                        return False
                    pi = cs[0]
                    if pi <= li or pi in skip_idx or ops[pi].inputs[0] != h:
                        return False
                    pg = _ln_gemm_match(pi)
                    if pg is None:
                        return False
                    pshape = pg["out_shape"]
                    if (len(pshape) != len(hs) or pshape[-1] % 2 != 0
                            or list(pshape[:-1]) != list(hs[:-1])):
                        return False
                    hdim = pshape[-1] // 2
                    chosen = _pick_tile(
                        self._ln_ffn2_opts,
                        lambda opt: opt[2] == width and opt[3] == hdim,
                        rows, allow_pad=True)
                    ffn2 = chosen is not None
                    if chosen is None:
                        chosen = _pick_tile(
                            self._ln_ffn_opts,
                            lambda opt: opt[2] == width and opt[3] == hdim,
                            rows)
                    if chosen is None:
                        return False
                    p = pg["out"]
                    if p in out_names:
                        return False
                    slice_idx = consumers_ops.get(p, [])
                    if len(slice_idx) != 2 or consumers.get(p, 0) != 2:
                        return False
                    val_si = gate_si = None
                    for si in slice_idx:
                        if si <= pi or si in skip_idx:
                            return False
                        sop = ops[si]
                        if getattr(sop, "type", None) != "Slice" or len(sop.outputs) != 1:
                            return False
                        spec = _slice_spec(sop)
                        if spec is None:
                            return False
                        st, en, ax, stp = spec
                        if ax < 0:
                            ax += len(pshape)
                        if ax != len(pshape) - 1 or stp != 1:
                            return False
                        if en - st != hdim or st not in (0, hdim):
                            return False
                        osh = _ln_shape(sop.outputs[0])
                        if osh != pshape[:-1] + (hdim,) or sop.outputs[0] in out_names:
                            return False
                        if st == 0:
                            if val_si is not None:
                                return False
                            val_si = si
                        else:
                            if gate_si is not None:
                                return False
                            gate_si = si
                    if val_si is None or gate_si is None:
                        return False
                    val_nm = ops[val_si].outputs[0]
                    gate_nm = ops[gate_si].outputs[0]
                    gc = consumers_ops.get(gate_nm, [])
                    if len(gc) != 2 or consumers.get(gate_nm, 0) != 2:
                        return False
                    c0 = c3 = None
                    for gi in gc:
                        if gi <= pi or gi in skip_idx:
                            return False
                        gop = ops[gi]
                        if (getattr(gop, "type", None) != "Mul"
                                or len(gop.inputs) != 2 or len(gop.outputs) != 1):
                            return False
                        if gate_nm not in gop.inputs:
                            return False
                        other = (gop.inputs[0] if gop.inputs[1] == gate_nm
                                 else gop.inputs[1])
                        if other == gate_nm:
                            return False
                        sv = _ln_scalar_val(other)
                        if sv is not None and abs(sv - 0.7071067811865476) <= 1e-5:
                            if c0 is not None:
                                return False
                            c0 = gi
                        else:
                            if c3 is not None:
                                return False
                            c3 = gi
                    if c0 is None or c3 is None or c0 == c3:
                        return False
                    # c0: Mul(gate, inv_sqrt2) -> c1: Erf -> c2: Add(1) ->
                    # c3: Mul(gate, t3) -> c4: Mul(half) -> c5: Mul(val, t5)
                    t1 = ops[c0].outputs[0]
                    if t1 in out_names:
                        return False
                    nc = consumers_ops.get(t1, [])
                    if len(nc) != 1 or consumers.get(t1, 0) != 1:
                        return False
                    c1 = nc[0]
                    if c1 <= pi or c1 in skip_idx:
                        return False
                    op1 = ops[c1]
                    if (getattr(op1, "type", None) != "Erf"
                            or len(op1.inputs) != 1 or list(op1.inputs) != [t1]
                            or len(op1.outputs) != 1):
                        return False
                    t2 = op1.outputs[0]
                    if t2 in out_names:
                        return False
                    nc = consumers_ops.get(t2, [])
                    if len(nc) != 1 or consumers.get(t2, 0) != 1:
                        return False
                    c2 = nc[0]
                    if c2 <= pi or c2 in skip_idx:
                        return False
                    op2 = ops[c2]
                    if (getattr(op2, "type", None) != "Add"
                            or len(op2.inputs) != 2 or len(op2.outputs) != 1
                            or t2 not in op2.inputs):
                        return False
                    one_nm = op2.inputs[0] if op2.inputs[1] == t2 else op2.inputs[1]
                    if one_nm == t2:
                        return False
                    ov = _ln_scalar_val(one_nm)
                    if ov is None or abs(ov - 1.0) > 1e-6:
                        return False
                    t3 = op2.outputs[0]
                    if t3 in out_names:
                        return False
                    if (consumers_ops.get(t3, []) != [c3]
                            or consumers.get(t3, 0) != 1
                            or list(ops[c3].inputs) not in
                            ([gate_nm, t3], [t3, gate_nm])):
                        return False
                    t4 = ops[c3].outputs[0]
                    if t4 in out_names:
                        return False
                    nc = consumers_ops.get(t4, [])
                    if len(nc) != 1 or consumers.get(t4, 0) != 1:
                        return False
                    c4 = nc[0]
                    if c4 <= pi or c4 in skip_idx:
                        return False
                    op4 = ops[c4]
                    if (getattr(op4, "type", None) != "Mul"
                            or len(op4.inputs) != 2 or len(op4.outputs) != 1
                            or t4 not in op4.inputs):
                        return False
                    half_nm = op4.inputs[0] if op4.inputs[1] == t4 else op4.inputs[1]
                    if half_nm == t4:
                        return False
                    hv = _ln_scalar_val(half_nm)
                    if hv is None or abs(hv - 0.5) > 1e-6:
                        return False
                    t5 = op4.outputs[0]
                    if t5 in out_names:
                        return False
                    nc = consumers_ops.get(t5, [])
                    if len(nc) != 1 or consumers.get(t5, 0) != 1:
                        return False
                    c5 = nc[0]
                    if c5 <= pi or c5 in skip_idx or c5 == c3:
                        return False
                    op5 = ops[c5]
                    if (getattr(op5, "type", None) != "Mul"
                            or len(op5.inputs) != 2 or len(op5.outputs) != 1
                            or val_nm not in op5.inputs or t5 not in op5.inputs
                            or val_nm == t5):
                        return False
                    if (consumers_ops.get(val_nm, []) != [c5]
                            or consumers.get(val_nm, 0) != 1):
                        return False
                    act_nm = op5.outputs[0]
                    if act_nm in out_names:
                        return False
                    dc = consumers_ops.get(act_nm, [])
                    if len(dc) != 1 or consumers.get(act_nm, 0) != 1:
                        return False
                    di = dc[0]
                    if di <= pi or di in skip_idx or ops[di].inputs[0] != act_nm:
                        return False
                    dg = _ln_gemm_match(di)
                    if dg is None:
                        return False
                    dshape = dg["out_shape"]
                    if (len(dshape) != len(hs)
                            or list(dshape[:-1]) != list(hs[:-1])
                            or dshape[-1] != width or dg["n"] != width):
                        return False
                    kind, mt = chosen[0], chosen[1]
                    # Z41-16：FFN2 后的残差 Add 不折入超核——逐算子 BF16 RNE
                    # 语义要求 FFN2 输出先舍入再与残差相加；保留独立 Add 以保证
                    # 与逐算子参考路径一致（整网 1080 对拍 cos≥0.99999）。
                    involved = [li, pi, val_si, gate_si,
                                c0, c1, c2, c3, c4, c5, di]
                    if len(set(involved)) != len(involved):
                        return False
                    if any(ix in skip_idx for ix in involved):
                        return False
                    ln_ffn_plan[li] = {
                        "kind": kind, "mt": mt, "c": width, "h": hdim,
                        "ffn2": ffn2,
                        "x": info["x"], "ln_s": info["ln_s"], "ln_b": info["ln_b"],
                        "w_proj": pg["w"], "b_proj": pg["b"],
                        "w_down": dg["w"], "b_down": dg["b"],
                        "out_name": dg["out"],
                        "out_shape": dshape,
                        "in_shape": hs, "call_id": li,
                        "residual": None,
                    }
                    skip_idx.update(ix for ix in involved if ix != li)
                    return True

                for li in range(len(ops)):
                    info = _ln_info(li)
                    if info is None:
                        continue
                    if _try_ln_ffn(li, info):
                        continue
                    h = info["h"]; width = info["width"]; rows = info["rows"]
                    hs = info["shape"]
                    cons = consumers_ops.get(h, [])
                    if consumers.get(h, 0) == 1 and len(cons) == 1:
                        gi = cons[0]
                        if gi <= li or gi in skip_idx or ops[gi].inputs[0] != h:
                            continue
                        gm = _ln_gemm_match(gi)
                        if gm is None:
                            continue
                        chosen = _pick_tile(
                            self._ln_gemm_opts,
                            lambda opt: opt[2] == width and opt[3] == gm["n"],
                            rows, allow_pad=True)
                        if chosen is None:
                            continue
                        ln_gemm_plan[li] = {
                            "kind": chosen[0], "mt": chosen[1],
                            "c": width, "n": gm["n"],
                            "x": info["x"], "ln_s": info["ln_s"], "ln_b": info["ln_b"],
                            "w": gm["w"], "b": gm["b"],
                            "out_name": gm["out"], "out_shape": gm["out_shape"],
                            "in_shape": hs, "call_id": li,
                        }
                        skip_idx.add(gi)
                        continue
                    if consumers.get(h, 0) == 3 and len(cons) == 3:
                        if any(gi <= li or gi in skip_idx for gi in cons):
                            continue
                        gms = []
                        ok = True
                        for gi in cons:
                            if ops[gi].inputs[0] != h:
                                ok = False; break
                            gm = _ln_gemm_match(gi)
                            if gm is None:
                                ok = False; break
                            gms.append(gm)
                        if not ok or len(gms) != 3:
                            continue
                        n0 = gms[0]["n"]; osh0 = gms[0]["out_shape"]
                        if any(gm["n"] != n0 or gm["out_shape"] != osh0 for gm in gms):
                            continue
                        if tuple(osh0) != hs:
                            continue
                        chosen = _pick_tile(
                            self._ln_qkv_opts,
                            lambda opt: opt[2] == width and opt[3] == n0,
                            rows)
                        if chosen is None:
                            continue
                        ln_qkv_plan[li] = {
                            "kind": chosen[0], "mt": chosen[1],
                            "c": width, "n": n0,
                            "x": info["x"], "ln_s": info["ln_s"], "ln_b": info["ln_b"],
                            "gemms": [
                                {"w": gm["w"], "b": gm["b"],
                                 "out": gm["out"], "out_shape": gm["out_shape"]}
                                for gm in gms
                            ],
                            "in_shape": hs, "call_id": li,
                        }
                        skip_idx.update(cons)
                        continue
                # 1) Conv -> BN [-> Relu]
            for i in range(len(ops) - 2):
                conv, bn, nxt = ops[i], ops[i + 1], ops[i + 2]
                if (getattr(conv, "type", None) == "Conv"
                        and len(conv.outputs) == 1 and len(conv.inputs) >= 2
                        and conv.outputs[0] not in out_names
                        and consumers.get(conv.outputs[0], 0) == 1
                        and getattr(bn, "type", None) == "BatchNormalization"
                        and len(bn.inputs) >= 5 and len(bn.outputs) == 1
                        and list(bn.inputs)[0] == conv.outputs[0]):
                    bn_out = bn.outputs[0]
                    relu_op = None
                    if ("linear_mtile_k256_n128_relu" in self._by_kind
                            or "linear_mtile_k256_n64_relu" in self._by_kind):
                        if (getattr(nxt, "type", None) == "Relu"
                                and len(nxt.outputs) == 1 and list(nxt.inputs) == [bn_out]
                                and consumers.get(bn_out, 0) == 1
                                and bn_out not in out_names):
                            relu_op = nxt
                    conv_fold_plan[i] = (bn, relu_op)
                    skip_idx.add(i + 1)
                    if relu_op is not None:
                        skip_idx.add(i + 2)
            # 2) 独立 BN -> Relu（不属于 Conv 折叠的 BN）
            if "affine_relu" in self._by_kind:
                for i in range(len(ops) - 1):
                    if i in skip_idx:
                        continue
                    bn, nxt = ops[i], ops[i + 1]
                    if (getattr(bn, "type", None) == "BatchNormalization"
                            and len(bn.outputs) == 1
                            and getattr(nxt, "type", None) == "Relu"
                            and len(nxt.outputs) == 1
                            and list(nxt.inputs) == [bn.outputs[0]]
                            and consumers.get(bn.outputs[0], 0) == 1
                            and bn.outputs[0] not in out_names):
                        fuse_plan[i] = nxt.outputs[0]
                        skip_idx.add(i + 1)
            # 3) Add -> Relu
            if "add_relu" in self._by_kind:
                for i in range(len(ops) - 1):
                    if i in skip_idx or (i + 1) in skip_idx:
                        continue
                    add, nxt = ops[i], ops[i + 1]
                    if (getattr(add, "type", None) == "Add"
                            and len(add.outputs) == 1 and len(add.inputs) == 2
                            and add.outputs[0] not in out_names
                            and consumers.get(add.outputs[0], 0) == 1
                            and getattr(nxt, "type", None) == "Relu"
                            and len(nxt.outputs) == 1
                            and list(nxt.inputs) == [add.outputs[0]]):
                        add_relu_plan[i] = nxt.outputs[0]
                        skip_idx.add(i + 1)
            # 3a0) Z9-1b 长 key 算后除 softmax 模式融合：
            #      rewrite_softmax_matmul 把 Softmax->MatMul 展开为
            #      ReduceMax/Sub/Exp/ReduceSum/MatMul/Div（前面可能还有
            #      Mul(scalar) 缩放）。这里在运行期把整条模式识别回来，用
            #      host f32 softmax + 现有自适应缩放 MatMul 一次算完，跳过
            #      5~6 次整张量逐元素/归约命令。只匹配单消费者、非图输出且
            #      softmax 在最后一维的完整链，未命中则原样逐算子执行；
            #      不改 IR（rewrite 的结构/统计保持不变）。
            for i in range(len(ops)):
                rmax = ops[i]
                if (getattr(rmax, "type", None) != "ReduceMax"
                        or len(rmax.inputs) != 1 or len(rmax.outputs) != 1):
                    continue
                s_name, mx_name = rmax.inputs[0], rmax.outputs[0]
                if mx_name in out_names:
                    continue
                sub_list = consumers_ops.get(mx_name, [])
                if len(sub_list) != 1:
                    continue
                sub_idx = sub_list[0]
                sub = ops[sub_idx]
                if (getattr(sub, "type", None) != "Sub"
                        or len(sub.inputs) != 2 or len(sub.outputs) != 1
                        or list(sub.inputs) != [s_name, mx_name]):
                    continue
                df_name = sub.outputs[0]
                if df_name in out_names or consumers_ops.get(df_name) != [sub_idx + 1]:
                    continue
                exp_idx = sub_idx + 1
                exp = ops[exp_idx]
                if (getattr(exp, "type", None) != "Exp"
                        or len(exp.inputs) != 1 or len(exp.outputs) != 1
                        or list(exp.inputs) != [df_name]):
                    continue
                ex_name = exp.outputs[0]
                ex_cons = consumers_ops.get(ex_name, [])
                if ex_name in out_names or len(ex_cons) != 2:
                    continue
                sum_idx = mm_idx = None
                for cj in ex_cons:
                    if not (0 <= cj < len(ops)):
                        continue
                    if getattr(ops[cj], "type", None) == "ReduceSum":
                        sum_idx = cj
                    elif getattr(ops[cj], "type", None) == "MatMul":
                        mm_idx = cj
                if sum_idx is None or mm_idx is None:
                    continue
                smax_op, ssum_op = ops[sum_idx], ops[mm_idx]
                if (len(smax_op.inputs) != 1 or len(smax_op.outputs) != 1
                        or list(smax_op.inputs) != [ex_name]
                        or len(ssum_op.inputs) != 2 or len(ssum_op.outputs) != 1
                        or ssum_op.inputs[0] != ex_name):
                    continue
                try:
                    rmax_attrs = getattr(rmax, "attrs", None) or {}
                    sum_attrs = getattr(smax_op, "attrs", None) or {}
                    rmax_axes = tuple(int(a) for a in (rmax_attrs.get("axes") or ()))
                    sum_axes = tuple(int(a) for a in (sum_attrs.get("axes") or ()))
                    s_shape = tuple(graph.shape_of(s_name))
                except Exception:
                    continue
                if (len(s_shape) < 2 or len(rmax_axes) != 1
                        or rmax_axes != sum_axes
                        or not rmax_attrs.get("keepdims", 0)
                        or not sum_attrs.get("keepdims", 0)):
                    continue
                try:
                    axis = _norm_axis(rmax_axes[0], len(s_shape))
                except Exception:
                    continue
                if axis != len(s_shape) - 1:
                    continue
                den_name = smax_op.outputs[0]
                if den_name in out_names:
                    continue
                div_list = consumers_ops.get(den_name, [])
                if len(div_list) != 1:
                    continue
                div_idx = div_list[0]
                div = ops[div_idx]
                num_name, y_name = ssum_op.outputs[0], div.outputs[0]
                if (getattr(div, "type", None) != "Div"
                        or len(div.inputs) != 2 or len(div.outputs) != 1
                        or num_name in out_names
                        or consumers_ops.get(num_name) != [div_idx]
                        or list(div.inputs) != [num_name, den_name]):
                    continue
                v_name = ssum_op.inputs[1]
                fuse_idxs = {i, sub_idx, exp_idx, sum_idx, mm_idx, div_idx}
                # 前面若紧接 Mul(标量) 缩放，把该 Mul 一并纳入融合。
                anchor = i
                score_name, scale_name = s_name, None
                pi = producer_idx.get(s_name, -1)
                if (pi >= 0 and pi < i and pi not in skip_idx
                        and getattr(ops[pi], "type", None) == "Mul"
                        and len(ops[pi].inputs) == 2
                        and len(ops[pi].outputs) == 1
                        and s_name not in out_names
                        and set(consumers_ops.get(s_name, ())) <= fuse_idxs):
                    mul_op = ops[pi]
                    a, b = mul_op.inputs
                    a_scalar = a in vals and np.asarray(vals[a]).size == 1
                    b_scalar = b in vals and np.asarray(vals[b]).size == 1
                    if a_scalar and not b_scalar:
                        score_name, scale_name, anchor = b, a, pi
                    elif b_scalar and not a_scalar:
                        score_name, scale_name, anchor = a, b, pi
                if any(j in skip_idx for j in fuse_idxs):
                    continue
                v_pi = producer_idx.get(v_name, -1)
                if v_pi >= anchor:
                    # V 在 softmax 链之后才产出时不能提前在 anchor 处算 PV，保持原图执行。
                    continue
                if self._flash_attn_opts:
                    fa_plan = self._flash_attn_match(
                        graph, ops, producer_idx, consumers_ops, out_names, vals,
                        fuse_idxs, anchor, score_name, scale_name, v_name,
                        y_name, skip_idx)
                    if fa_plan is not None:
                        qk_pi = producer_idx[score_name]
                        flash_attn_plan[qk_pi] = fa_plan
                        skip_idx.add(qk_pi)
                        skip_idx.add(anchor)
                        skip_idx.update(fuse_idxs)
                        continue
                decomp_softmax_plan[anchor] = (score_name, scale_name, v_name, y_name)
                skip_idx.update(j for j in fuse_idxs if j != anchor)
            # 3a1) Z41-6：直接 Softmax 注意力链（cross attention 等短 key 未展开
            # 成算后除链）：MatMul(QK) [-> Mul(scalar)] -> Softmax -> MatMul(PV)。
            # 命中单 tile Softmax 融合内核时，一次内核完成 QK/缩放/Softmax/PV；
            # 未命中则原样走 softmax_scale + bmm 路径。
            if self._flash_attn_opts or getattr(self, "_flash_sm_opts", None):
                for sm_idx in range(len(ops)):
                    if sm_idx in skip_idx:
                        continue
                    sm_op = ops[sm_idx]
                    if (getattr(sm_op, "type", None) != "Softmax"
                            or len(sm_op.inputs) != 1 or len(sm_op.outputs) != 1):
                        continue
                    s_name = sm_op.inputs[0]
                    p_name = sm_op.outputs[0]
                    if p_name in out_names:
                        continue
                    p_cons = consumers_ops.get(p_name, [])
                    if len(p_cons) != 1:
                        continue
                    pv_idx = p_cons[0]
                    if (pv_idx <= sm_idx or pv_idx >= len(ops)
                            or pv_idx in skip_idx):
                        continue
                    pv_op = ops[pv_idx]
                    if (getattr(pv_op, "type", None) != "MatMul"
                            or len(pv_op.inputs) != 2 or len(pv_op.outputs) != 1
                            or list(pv_op.inputs)[0] != p_name):
                        continue
                    y_name, v_name = pv_op.outputs[0], pv_op.inputs[1]
                    try:
                        sm_shape = tuple(graph.shape_of(p_name))
                        sm_axis = _norm_axis(
                            int((getattr(sm_op, "attrs", None) or {}).get("axis", -1)),
                            len(sm_shape))
                    except Exception:
                        continue
                    if not sm_shape or sm_axis != len(sm_shape) - 1:
                        continue
                    prod_i = producer_idx.get(s_name, -1)
                    if prod_i < 0 or prod_i >= sm_idx or prod_i in skip_idx:
                        continue
                    pop = ops[prod_i]
                    mul_idx = None
                    score_name = s_name
                    scale_name = None
                    qk_pi = prod_i
                    if (getattr(pop, "type", None) == "Mul"
                            and len(pop.inputs) == 2 and len(pop.outputs) == 1
                            and pop.outputs[0] == s_name):
                        if consumers_ops.get(s_name) != [sm_idx]:
                            continue
                        cand_prod = cand_scale = None
                        for cand in pop.inputs:
                            pi = producer_idx.get(cand, -1)
                            if (pi >= 0 and pi < prod_i and pi not in skip_idx
                                    and getattr(ops[pi], "type", None) == "MatMul"):
                                if cand_prod is None:
                                    cand_prod = cand
                            elif cand in vals and np.asarray(vals[cand]).size == 1:
                                cand_scale = cand
                        if cand_prod is None or cand_scale is None:
                            continue
                        score_name, scale_name = cand_prod, cand_scale
                        qk_pi = producer_idx.get(score_name, -1)
                        mul_idx = prod_i
                    if qk_pi < 0 or qk_pi >= sm_idx or qk_pi in skip_idx:
                        continue
                    qk_op = ops[qk_pi]
                    if (getattr(qk_op, "type", None) != "MatMul"
                            or len(qk_op.inputs) != 2 or len(qk_op.outputs) != 1
                            or qk_op.outputs[0] != score_name
                            or score_name in out_names):
                        continue
                    v_pi = producer_idx.get(v_name, -1)
                    if v_pi < 0 or v_pi >= qk_pi:
                        continue
                    fuse_idxs = {sm_idx, pv_idx}
                    if mul_idx is not None:
                        fuse_idxs.add(mul_idx)
                    fa_plan = self._flash_attn_match(
                        graph, ops, producer_idx, consumers_ops, out_names, vals,
                        fuse_idxs, sm_idx, score_name, scale_name, v_name,
                        y_name, skip_idx)
                    if fa_plan is not None:
                        flash_attn_plan[qk_pi] = fa_plan
                        skip_idx.add(qk_pi)
                        skip_idx.update(fuse_idxs)
                        continue
            # 3a) Sub -> Exp（注意力 softmax 的 logits-max -> exp）：合并为
            #     sub_exp 单内核，少一趟全张量读写；未命中内核则保持原样执行。
            if "sub_exp" in self._by_kind:
                for i in range(len(ops) - 1):
                    if i in skip_idx or (i + 1) in skip_idx:
                        continue
                    sub, exp = ops[i], ops[i + 1]
                    if (getattr(sub, "type", None) != "Sub"
                            or len(sub.inputs) != 2 or len(sub.outputs) != 1
                            or getattr(exp, "type", None) != "Exp"
                            or len(exp.inputs) != 1 or len(exp.outputs) != 1):
                        continue
                    sout = sub.outputs[0]
                    if (sout in out_names or consumers_ops.get(sout) != [i + 1]
                            or list(exp.inputs) != [sout]):
                        continue
                    sub_exp_plan[i] = exp.outputs[0]
                    skip_idx.add(i + 1)
            # 3b0) Z4-28 GroupNorm -> SiLU -> Conv2D [-> residual Add]：命中融合桶时
            #     单内核执行（x/scale/bias/w/cb[/r] 全运行期端口），任意权重零重编。
            #     未命中或形状/属性不符则留给下面 3b 的两步路径，不影响任意架构回退。
            if self._gn_silu_conv_native:
                for i in range(len(ops) - 3):
                    if any(j in skip_idx for j in (i, i + 1, i + 2, i + 3)):
                        continue
                    gn_op, sig_op = ops[i], ops[i + 1]
                    mul_op, conv_op = ops[i + 2], ops[i + 3]
                    if (getattr(gn_op, "type", None) != "GroupNormalization"
                            or len(gn_op.inputs) < 3 or len(gn_op.outputs) != 1
                            or getattr(sig_op, "type", None) != "Sigmoid"
                            or len(sig_op.inputs) != 1 or len(sig_op.outputs) != 1
                            or getattr(mul_op, "type", None) != "Mul"
                            or len(mul_op.inputs) != 2 or len(mul_op.outputs) != 1
                            or getattr(conv_op, "type", None) != "Conv"
                            or len(conv_op.inputs) != 3 or len(conv_op.outputs) != 1):
                        continue
                    g = gn_op.outputs[0]
                    sig = sig_op.outputs[0]
                    mout = mul_op.outputs[0]
                    cout = conv_op.outputs[0]
                    if (g in out_names or sig in out_names or mout in out_names
                            or list(sig_op.inputs) != [g]
                            or consumers_ops.get(g) != [i + 1, i + 2]
                            or consumers_ops.get(sig) != [i + 2]
                            or set(mul_op.inputs) != {g, sig} or g == sig
                            or list(conv_op.inputs)[0] != mout
                            or consumers_ops.get(mout) != [i + 3]):
                        continue
                    ca = getattr(conv_op, "attrs", None) or {}
                    if str(ca.get("auto_pad", "NOTSET") or "NOTSET") not in ("NOTSET", ""):
                        continue
                    if int(ca.get("group", 1) or 1) != 1:
                        continue
                    st = _as_int_list(ca.get("strides", [1, 1]))
                    if len(st) == 1:
                        st = st * 2
                    dil = _as_int_list(ca.get("dilations", [1, 1]))
                    if len(dil) == 1:
                        dil = dil * 2
                    pads = _as_int_list(ca.get("pads", [0, 0, 0, 0]))
                    if len(pads) == 2:
                        pads = [pads[0], pads[1], pads[0], pads[1]]
                    if (len(st) != 2 or len(dil) != 2 or len(pads) != 4
                            or tuple(dil) != (1, 1)):
                        continue
                    sname, bname = gn_op.inputs[1], gn_op.inputs[2]
                    wname, cbname = conv_op.inputs[1], conv_op.inputs[2]
                    if any(nm not in vals for nm in (sname, bname, wname, cbname)):
                        continue
                    try:
                        xs = tuple(int(v) for v in graph.shape_of(gn_op.inputs[0]))
                        ys = tuple(int(v) for v in graph.shape_of(cout))
                    except Exception:
                        continue
                    if len(xs) != 4 or len(ys) != 4:
                        continue
                    w_arr = np.asarray(vals[wname])
                    if w_arr.ndim != 4 or w_arr.shape[0] <= 0:
                        continue
                    ws = tuple(int(v) for v in w_arr.shape)
                    if (np.asarray(vals[sname]).size != xs[1]
                            or np.asarray(vals[bname]).size != xs[1]):
                        continue
                    ga = getattr(gn_op, "attrs", None) or {}
                    groups = int(ga.get("num_groups", ga.get("groups", 1)) or 1)
                    eps = float(ga.get("epsilon", ga.get("eps", 1e-5)))
                    eps_tag = format(eps, ".0e").replace("-", "m")
                    key = (xs, ws, (st[0], st[1]), tuple(pads),
                           False, groups, eps_tag, ys)
                    kind = self._gn_silu_conv_native.get(key)
                    if kind is None:
                        continue
                    res_name = None
                    add_out = None
                    if (len(ops) > i + 4 and (i + 4) not in skip_idx
                            and (i + 4) not in add_relu_plan):
                        add_op = ops[i + 4]
                        if (getattr(add_op, "type", None) == "Add"
                                and len(add_op.inputs) == 2
                                and len(add_op.outputs) == 1
                                and cout in add_op.inputs
                                and cout not in out_names
                                and consumers.get(cout, 0) == 1
                                and consumers_ops.get(cout) == [i + 4]):
                            rn = (add_op.inputs[0] if add_op.inputs[1] == cout
                                  else add_op.inputs[1])
                            aout = add_op.outputs[0]
                            try:
                                rs = tuple(int(v) for v in graph.shape_of(rn))
                                as_ = tuple(int(v) for v in graph.shape_of(aout))
                            except Exception:
                                rs = as_ = None
                            if (rn != cout and rs == ys and as_ == ys
                                    and producer_idx.get(rn, -1) < i):
                                rkind = self._gn_silu_conv_native.get(
                                    (xs, ws, (st[0], st[1]), tuple(pads),
                                     True, groups, eps_tag, ys))
                                if rkind is not None:
                                    kind = rkind
                                    res_name = rn
                                    add_out = aout
                    gn_silu_conv_plan[i] = (conv_op, cout, add_out, res_name, kind)
                    skip_idx.update((i + 1, i + 2, i + 3))
                    if add_out is not None:
                        skip_idx.add(i + 4)
            # 3b0b) Z38 GroupNorm -> SiLU -> Conv2D [-> residual Add] 走
            #       tiled 融合 Conv：不物化激活张量，直接以 eff/bias_adj 进
            #       affine_silu_conv2d tile 内核；仅覆盖 manifest 热 tile 形状，
            #       其余形状/残差无融合桶时保持下面 3b/3c 的旧路径完全不变。
            if (getattr(self, "_affine_conv_tile_opts", None)
                    and not os.environ.get("NPUX_ZERO_NO_AFFINE_CONV")):
                for i in range(len(ops) - 3):
                    if any(j in skip_idx for j in (i, i + 1, i + 2, i + 3)):
                        continue
                    gn_op, sig_op = ops[i], ops[i + 1]
                    mul_op, conv_op = ops[i + 2], ops[i + 3]
                    if (getattr(gn_op, "type", None) != "GroupNormalization"
                            or len(gn_op.inputs) < 3 or len(gn_op.outputs) != 1
                            or getattr(sig_op, "type", None) != "Sigmoid"
                            or len(sig_op.inputs) != 1 or len(sig_op.outputs) != 1
                            or getattr(mul_op, "type", None) != "Mul"
                            or len(mul_op.inputs) != 2 or len(mul_op.outputs) != 1
                            or getattr(conv_op, "type", None) != "Conv"
                            or len(conv_op.inputs) != 3 or len(conv_op.outputs) != 1):
                        continue
                    g = gn_op.outputs[0]
                    sig = sig_op.outputs[0]
                    mout = mul_op.outputs[0]
                    cout = conv_op.outputs[0]
                    if (g in out_names or sig in out_names or mout in out_names
                            or list(sig_op.inputs) != [g]
                            or consumers_ops.get(g) != [i + 1, i + 2]
                            or consumers_ops.get(sig) != [i + 2]
                            or set(mul_op.inputs) != {g, sig} or g == sig
                            or list(conv_op.inputs)[0] != mout
                            or consumers_ops.get(mout) != [i + 3]):
                        continue
                    ca = getattr(conv_op, "attrs", None) or {}
                    if str(ca.get("auto_pad", "NOTSET") or "NOTSET") not in ("NOTSET", ""):
                        continue
                    if int(ca.get("group", 1) or 1) != 1:
                        continue
                    st = _as_int_list(ca.get("strides", [1, 1]))
                    if len(st) == 1:
                        st = st * 2
                    dil = _as_int_list(ca.get("dilations", [1, 1]))
                    if len(dil) == 1:
                        dil = dil * 2
                    pads = _as_int_list(ca.get("pads", [0, 0, 0, 0]))
                    if len(pads) == 2:
                        pads = [pads[0], pads[1], pads[0], pads[1]]
                    if (len(st) != 2 or len(dil) != 2 or len(pads) != 4
                            or tuple(st) != (1, 1) or tuple(dil) != (1, 1)
                            or len(set(pads)) != 1):
                        continue
                    pad = int(pads[0])
                    sname, bname = gn_op.inputs[1], gn_op.inputs[2]
                    wname, cbname = conv_op.inputs[1], conv_op.inputs[2]
                    if any(nm not in vals for nm in (sname, bname, wname, cbname)):
                        continue
                    try:
                        xs = tuple(int(v) for v in graph.shape_of(gn_op.inputs[0]))
                        ys = tuple(int(v) for v in graph.shape_of(cout))
                    except Exception:
                        continue
                    if (len(xs) != 4 or len(ys) != 4 or xs[0] != 1 or ys[0] != 1):
                        continue
                    w_arr = np.asarray(vals[wname])
                    if (w_arr.ndim != 4 or w_arr.shape[0] <= 0
                            or w_arr.shape[1] != xs[1]):
                        continue
                    ws = tuple(int(v) for v in w_arr.shape)
                    if (np.asarray(vals[sname]).size != xs[1]
                            or np.asarray(vals[bname]).size != xs[1]):
                        continue
                    C, keH, keW = int(xs[1]), int(ws[2]), int(ws[3])
                    O = int(ws[0])
                    if (C * int(xs[2]) * int(xs[3]) < self.elem_vec
                            or not (self._gn_stat_opts or [])):
                        continue
                    w_is_f16 = (isinstance(w_arr, np.ndarray)
                                and w_arr.dtype == np.float16)
                    aff_opts = (self._affine_conv_tile_opts16 if w_is_f16
                                else self._affine_conv_tile_opts)
                    if not aff_opts.get((C, O, keH, keW, pad, False)):
                        continue
                    res_name = None
                    add_out = None
                    if (len(ops) > i + 4 and (i + 4) not in skip_idx
                            and (i + 4) not in add_relu_plan):
                        add_op = ops[i + 4]
                        if (getattr(add_op, "type", None) == "Add"
                                and len(add_op.inputs) == 2
                                and len(add_op.outputs) == 1
                                and cout in add_op.inputs
                                and cout not in out_names
                                and consumers.get(cout, 0) == 1
                                and consumers_ops.get(cout) == [i + 4]):
                            rn = (add_op.inputs[0] if add_op.inputs[1] == cout
                                  else add_op.inputs[1])
                            aout = add_op.outputs[0]
                            try:
                                rs = tuple(int(v) for v in graph.shape_of(rn))
                                as_ = tuple(int(v) for v in graph.shape_of(aout))
                            except Exception:
                                rs = as_ = None
                            if (rn != cout and rs == ys and as_ == ys
                                    and producer_idx.get(rn, -1) < i
                                    and aff_opts.get(
                                        (C, O, keH, keW, pad, True))):
                                res_name = rn
                                add_out = aout
                    affine_conv_plan[i] = (
                        gn_op, conv_op, cout, add_out, res_name, xs, ws)
                    skip_idx.update((i + 1, i + 2, i + 3))
                    if add_out is not None:
                        skip_idx.add(i + 4)
            # 3b) Z4-9 GroupNorm -> SiLU：命中常见形状桶时走单内核
            #     groupnorm_silu_*；未命中桶仍按 GN 分解 + silu 组合执行。
            for i in range(len(ops) - 2):
                if i in skip_idx or (i + 1) in skip_idx or (i + 2) in skip_idx:
                    continue
                gn, sig_op, mul_op = ops[i], ops[i + 1], ops[i + 2]
                if (getattr(gn, "type", None) == "GroupNormalization"
                        and len(gn.outputs) == 1 and len(mul_op.outputs) == 1):
                    g = gn.outputs[0]
                    sig = sig_op.outputs[0] if len(sig_op.outputs) == 1 else None
                    if (g not in out_names
                            and getattr(sig_op, "type", None) == "Sigmoid"
                            and list(sig_op.inputs) == [g]
                            and sig is not None and sig not in out_names
                            and consumers_ops.get(sig) == [i + 2]
                            and getattr(mul_op, "type", None) == "Mul"
                            and len(mul_op.inputs) == 2
                            and set(mul_op.inputs) == {g, sig} and g != sig):
                        gn_silu_plan[i] = (mul_op, mul_op.outputs[0])
                        skip_idx.add(i + 1)
                        skip_idx.add(i + 2)
            # 3c) Z4-10 residual Add 融合：Conv/Gemm/MatMul 输出只被 Add 消费且
            #     Add 两输入与输出形状完全一致时，把 residual 作为线性层的初始
            #     累加器（A@W + bias + residual），省去一次 Add 命令；
            #     不新增内核，形状不等/广播/已被 Add->Relu 占用则不融合。
            for i in range(len(ops)):
                if (i in skip_idx or i in add_relu_plan
                        or getattr(ops[i], "type", None) != "Add"
                        or len(ops[i].outputs) != 1 or len(ops[i].inputs) != 2):
                    continue
                add_op = ops[i]
                a_nm, b_nm = add_op.inputs[0], add_op.inputs[1]
                cands = []
                for other_nm, conv_nm in ((b_nm, a_nm), (a_nm, b_nm)):
                    pi = producer_idx.get(conv_nm, -1)
                    if (pi >= 0 and pi < i
                            and getattr(ops[pi], "type", None) in ("Conv", "Gemm", "MatMul")
                            and pi not in skip_idx and pi not in conv_fold_plan
                            and pi not in conv_add_plan and pi not in matmul_add_plan
                            and producer_idx.get(other_nm, -1) < pi):
                        cands.append((pi, other_nm))
                if not cands:
                    continue
                pi, rn = max(cands)
                conv_out = ops[pi].outputs[0]
                add_out = add_op.outputs[0]
                if (consumers.get(conv_out, 0) != 1 or conv_out in out_names):
                    continue
                try:
                    s_conv = tuple(graph.shape_of(conv_out))
                    s_res = tuple(graph.shape_of(rn))
                    s_add = tuple(graph.shape_of(add_out))
                except Exception:
                    continue
                if s_conv != s_res or s_add != s_conv:
                    continue
                if ops[pi].type == "Conv":
                    conv_add_plan[pi] = (rn, add_out)
                else:
                    matmul_add_plan[pi] = (rn, add_out)
                skip_idx.add(i)
            # 4) 激活融合：SiLU(Sigmoid+Mul)、GELU tanh 8 算子链 -> gelu_tanh、
            #    GELU 输出再接 Mul -> geglu_tanh（均为单消费者静态窥孔，未命中则原样执行）。
            def _scalar_eq(name, target, tol=1e-4):
                if name not in vals:
                    return False
                arr = np.asarray(vals[name])
                return arr.size == 1 and abs(float(arr.reshape(-1)[0]) - target) <= tol

            def _is_mul_of(op, a, b):
                return (getattr(op, "type", None) == "Mul"
                        and len(op.inputs) == 2 and len(op.outputs) == 1
                        and ((op.inputs[0] == a and op.inputs[1] == b)
                             or (op.inputs[0] == b and op.inputs[1] == a)))

            def _match_activation(i):
                nops = len(ops)
                if i in skip_idx:
                    return None
                # Z10-2：精确 GEGLU 6 算子链：Mul(gate, inv_sqrt2) -> Erf ->
                # Add(1) -> Mul(gate) -> Mul(0.5) -> Mul(val)，单消费且非图输出时
                # 合并为单次 geglu_exact 宽向量内核（与 F.gelu 精确口径一致）。
                if i + 5 < nops and "geglu_exact" in self._by_kind:
                    c0, c1, c2, c3, c4, c5 = ops[i:i + 6]
                    if ([getattr(o, "type", None) for o in (c0, c1, c2, c3, c4, c5)]
                            == ["Mul", "Erf", "Add", "Mul", "Mul", "Mul"]
                            and all(len(o.inputs) >= 1 and len(o.outputs) == 1
                                    for o in (c0, c1, c2, c3, c4, c5))):
                        # c0: Mul(gate, inv_sqrt2)
                        gate = inv_sqrt2 = None
                        if len(c0.inputs) == 2:
                            ia, ib = c0.inputs
                            if _scalar_eq(ia, 0.7071067811865476, 1e-6):
                                gate, inv_sqrt2 = ib, ia
                            elif _scalar_eq(ib, 0.7071067811865476, 1e-6):
                                gate, inv_sqrt2 = ia, ib
                        m1 = c0.outputs[0]
                        if (gate is not None and producer_idx.get(gate, -1) < i
                                and len(c1.inputs) == 1 and c1.inputs[0] == m1
                                and c1.type == "Erf"):
                            t2 = c1.outputs[0]
                            one = None
                            if len(c2.inputs) == 2 and t2 in c2.inputs:
                                oc = c2.inputs[0] if c2.inputs[1] == t2 else c2.inputs[1]
                                if _scalar_eq(oc, 1.0, 1e-6):
                                    one = oc
                            t3 = c2.outputs[0]
                            if one is not None and _is_mul_of(c3, gate, t3):
                                t4 = c3.outputs[0]
                                half = None
                                if len(c4.inputs) == 2 and t4 in c4.inputs:
                                    hc = c4.inputs[0] if c4.inputs[1] == t4 else c4.inputs[1]
                                    if _scalar_eq(hc, 0.5, 1e-6):
                                        half = hc
                                t5 = c4.outputs[0]
                                if (half is not None and len(c5.inputs) == 2
                                        and t5 in c5.inputs):
                                    val = c5.inputs[0] if c5.inputs[1] == t5 else c5.inputs[1]
                                    if (val != t5 and producer_idx.get(val, -1) < i
                                            and all(nm not in out_names
                                                    and consumers_ops.get(nm) == [i + off]
                                                    for nm, off in (
                                                        (m1, 1), (t2, 2), (t3, 3),
                                                        (t4, 4), (t5, 5)))
                                            and not any(j in skip_idx
                                                        for j in range(i + 1, i + 6))):
                                        return (("geglu_exact", val, gate, c5.outputs[0]),
                                                {i + 1, i + 2, i + 3, i + 4, i + 5})
                if i + 2 < nops and "quick_gelu" in self._by_kind:
                    o0, o1, o2 = ops[i], ops[i + 1], ops[i + 2]
                    if (getattr(o0, "type", None) == "Mul" and len(o0.inputs) == 2
                            and len(o0.outputs) == 1 and getattr(o1, "type", None) == "Sigmoid"
                            and len(o1.inputs) == 1 and len(o1.outputs) == 1
                            and getattr(o2, "type", None) == "Mul" and len(o2.inputs) == 2
                            and len(o2.outputs) == 1):
                        a, b = o0.inputs
                        x = scale_name = None
                        if b in vals and np.asarray(vals[b]).size == 1 and a not in vals:
                            x, scale_name = a, b
                        elif a in vals and np.asarray(vals[a]).size == 1 and b not in vals:
                            x, scale_name = b, a
                        mout, sig = o0.outputs[0], o1.outputs[0]
                        if (x is not None and mout not in out_names and sig not in out_names
                                and consumers_ops.get(mout) == [i + 1]
                                and consumers_ops.get(sig) == [i + 2]
                                and list(o1.inputs) == [mout]
                                and set(o2.inputs) == {x, sig} and x != sig
                                and (i + 1) not in skip_idx and (i + 2) not in skip_idx):
                            return (("quick_gelu", x, scale_name, o2.outputs[0]), {i + 1, i + 2})
                if i + 1 < nops and "silu" in self._by_kind:
                    o0, o1 = ops[i], ops[i + 1]
                    if (getattr(o0, "type", None) == "Sigmoid" and len(o0.inputs) == 1
                            and len(o0.outputs) == 1):
                        x, sig = o0.inputs[0], o0.outputs[0]
                        if (sig not in out_names
                                and consumers_ops.get(sig) == [i + 1]
                                and _is_mul_of(o1, x, sig)
                                and x != sig
                                and (i + 1) not in skip_idx):
                            return ("silu", x, None, o1.outputs[0]), {i + 1}
                if i + 7 >= nops or "gelu_tanh" not in self._by_kind:
                    return None
                chain = ops[i:i + 8]
                if [getattr(o, "type", None) for o in chain] != [
                        "Pow", "Mul", "Add", "Mul", "Tanh", "Add", "Mul", "Mul"]:
                    return None
                if any(len(o.outputs) != 1 for o in chain):
                    return None
                o0, o1, o2, o3, o4, o5, o6, o7 = chain
                if len(o0.inputs) != 2:
                    return None
                x, exp_c = o0.inputs
                if not (_scalar_eq(exp_c, 3.0) or _scalar_eq(x, 3.0)):
                    return None
                if not _scalar_eq(exp_c, 3.0):
                    x, exp_c = exp_c, x
                p3 = o0.outputs[0]
                t1, t2, t3 = o1.outputs[0], o2.outputs[0], o3.outputs[0]
                t4, t5, t6, gout = o4.outputs[0], o5.outputs[0], o6.outputs[0], o7.outputs[0]
                if not (len(o1.inputs) == 2 and p3 in o1.inputs):
                    return None
                c3 = o1.inputs[0] if o1.inputs[1] == p3 else o1.inputs[1]
                if not _scalar_eq(c3, 0.044715, 1e-6):
                    return None
                if len(o2.inputs) != 2 or set(o2.inputs) != {x, t1}:
                    return None
                if len(o3.inputs) != 2 or t2 not in o3.inputs:
                    return None
                csqrt = o3.inputs[0] if o3.inputs[1] == t2 else o3.inputs[1]
                if not _scalar_eq(csqrt, 0.7978845608028654, 1e-6):
                    return None
                if o4.inputs != [t3]:
                    return None
                if len(o5.inputs) != 2 or t4 not in o5.inputs:
                    return None
                one = o5.inputs[0] if o5.inputs[1] == t4 else o5.inputs[1]
                if not _scalar_eq(one, 1.0, 1e-6):
                    return None
                if not _is_mul_of(o6, x, t5):
                    return None
                if len(o7.inputs) != 2 or t6 not in o7.inputs:
                    return None
                half = o7.inputs[0] if o7.inputs[1] == t6 else o7.inputs[1]
                if not _scalar_eq(half, 0.5, 1e-6):
                    return None
                inter = [(p3, i + 1), (t1, i + 2), (t2, i + 3), (t3, i + 4),
                         (t4, i + 5), (t5, i + 6), (t6, i + 7)]
                for nm, cidx in inter:
                    if nm in out_names or consumers_ops.get(nm) != [cidx]:
                        return None
                if any(j in skip_idx for j in range(i + 1, i + 8)):
                    return None
                if "geglu_tanh" in self._by_kind and gout not in out_names:
                    cs = consumers_ops.get(gout, [])
                    if len(cs) == 1:
                        cj = cs[0]
                        cop = ops[cj]
                        if (cj > i and cj not in skip_idx and not (i <= cj <= i + 7)
                                and getattr(cop, "type", None) == "Mul"
                                and len(cop.inputs) == 2 and len(cop.outputs) == 1
                                and gout in cop.inputs):
                            other = cop.inputs[0] if cop.inputs[1] == gout else cop.inputs[1]
                            if (other != gout and producer_idx.get(other, -1) < i):
                                return (("geglu_tanh", other, x, cop.outputs[0]),
                                        {i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7, cj})
                return ("gelu_tanh", x, None, gout), {i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7}

            for i in range(len(ops)):
                if i in skip_idx or i in act_plan:
                    continue
                matched = _match_activation(i)
                if matched is not None:
                    plan, skips = matched
                    act_plan[i] = plan
                    skip_idx.update(skips)
            # 5) Z4-14 注意力缩放融合：MatMul/Gemm -> Mul(标量) -> Softmax，
            #    命中 softmax_scale_w{width} 内核时合并为一次 (x*s)->Softmax 命令，
            #    省去单独 mul 广播；标量仍是运行期端口（任意头缩放不重编）。
            for i in range(len(ops) - 1):
                if (i in skip_idx or (i + 1) in skip_idx
                        or i in act_plan or (i + 1) in act_plan):
                    continue
                mul_op, sm_op = ops[i], ops[i + 1]
                if (getattr(mul_op, "type", None) != "Mul"
                        or len(mul_op.inputs) != 2 or len(mul_op.outputs) != 1):
                    continue
                mout = mul_op.outputs[0]
                if (mout in out_names or consumers_ops.get(mout) != [i + 1]
                        or getattr(sm_op, "type", None) != "Softmax"
                        or len(sm_op.inputs) != 1 or len(sm_op.outputs) != 1
                        or list(sm_op.inputs) != [mout]):
                    continue
                prod_name = scale_name = None
                for cand in mul_op.inputs:
                    pi = producer_idx.get(cand, -1)
                    if (pi >= 0 and pi < i and pi not in skip_idx
                            and getattr(ops[pi], "type", None) in ("MatMul", "Gemm")):
                        if prod_name is None:
                            prod_name = cand
                    elif cand in vals and np.asarray(vals[cand]).size == 1:
                        scale_name = cand
                if prod_name is None or scale_name is None:
                    continue
                try:
                    sm_shape = tuple(graph.shape_of(sm_op.outputs[0]))
                    sm_axis = _norm_axis(
                        int((getattr(sm_op, "attrs", None) or {}).get("axis", -1)),
                        len(sm_shape))
                except Exception:
                    continue
                width = int(sm_shape[-1]) if sm_shape else 0
                if width <= 0 or sm_axis != len(sm_shape) - 1:
                    continue
                if self._by_kind.get(f"softmax_scale_w{width}") is None:
                    continue
                softmax_scale_plan[i] = (prod_name, scale_name, sm_op.outputs[0])
                skip_idx.add(i + 1)
            # 5b) Z4-23 缩放+mask+Softmax 三合一：MatMul/Gemm -> Mul(scalar)
            #     -> Add(mask) -> Softmax，命中 softmax_scale_mask_w{width} 内核。
            for i in range(len(ops) - 2):
                if any(j in skip_idx or j in act_plan for j in (i, i + 1, i + 2)):
                    continue
                mul_op, add_op, sm_op = ops[i], ops[i + 1], ops[i + 2]
                if (getattr(mul_op, "type", None) != "Mul" or len(mul_op.inputs) != 2
                        or len(mul_op.outputs) != 1
                        or getattr(add_op, "type", None) != "Add"
                        or len(add_op.inputs) != 2 or len(add_op.outputs) != 1
                        or getattr(sm_op, "type", None) != "Softmax"
                        or len(sm_op.inputs) != 1 or len(sm_op.outputs) != 1):
                    continue
                mout = mul_op.outputs[0]
                aout = add_op.outputs[0]
                if (mout in out_names or consumers_ops.get(mout) != [i + 1]
                        or aout in out_names or consumers_ops.get(aout) != [i + 2]
                        or list(sm_op.inputs) != [aout]):
                    continue
                prod_name = scale_name = None
                for cand in mul_op.inputs:
                    pi = producer_idx.get(cand, -1)
                    if (pi >= 0 and pi < i and pi not in skip_idx
                            and getattr(ops[pi], "type", None) in ("MatMul", "Gemm")):
                        if prod_name is None:
                            prod_name = cand
                    elif cand in vals and np.asarray(vals[cand]).size == 1:
                        scale_name = cand
                if prod_name is None or scale_name is None:
                    continue
                mask_name = add_op.inputs[0] if add_op.inputs[1] == mout else add_op.inputs[1]
                if mask_name == mout or set(add_op.inputs) != {mout, mask_name}:
                    continue
                if mask_name not in vals:
                    continue
                try:
                    sm_shape = tuple(graph.shape_of(sm_op.outputs[0]))
                    sm_axis = _norm_axis(
                        int((getattr(sm_op, "attrs", None) or {}).get("axis", -1)),
                        len(sm_shape))
                except Exception:
                    continue
                width = int(sm_shape[-1]) if sm_shape else 0
                if width <= 0 or sm_axis != len(sm_shape) - 1:
                    continue
                if self._by_kind.get(f"softmax_scale_mask_w{width}") is None:
                    continue
                softmax_scale_mask_plan[i] = (prod_name, scale_name, mask_name, sm_op.outputs[0])
                skip_idx.update((i + 1, i + 2))
            self._plan_cache_set(
                graph, ops, vals,
                (fuse_plan, conv_fold_plan, add_relu_plan, sub_exp_plan,
                 conv_add_plan, matmul_add_plan, gn_silu_plan,
                 gn_silu_conv_plan, affine_conv_plan, act_plan,
                 softmax_scale_plan,
                 softmax_scale_mask_plan, decomp_softmax_plan,
                 ln_gemm_plan, ln_qkv_plan, ln_ffn_plan, flash_attn_plan,
                 skip_idx))
        # Z4-29：按最后使用位置释放中间激活，避免大 tile/长链路把整图所有
        # 中间张量一直留到 execute 结束（只保留 feed/权重/图输出）。
        _persistent = set(feeds) | set(getattr(graph, "weights", None) or {}) | {
            t.name for t in graph.outputs}
        _last_use = {}
        for _i, _op in enumerate(ops):
            for _nm in _op.inputs:
                _last_use[_nm] = _i
        for _i, _op in enumerate(ops):
            for _on in _op.outputs:
                if _on not in _last_use:
                    _last_use[_on] = _i
        _expire_by_idx = {}
        for _nm, _ui in _last_use.items():
            if _nm in _persistent:
                continue
            _expire_by_idx.setdefault(_ui, []).append(_nm)
        # Z4-32：融合 GN+SiLU+Conv 内核的输出默认拷一份留给后续算子；若同一内核
        # 下一次被调用时，上一次输出已过最后使用点（会被 release），则直接返回
        # graph 输出视图即可，省掉一次整张量 host copy（decoder 约 46 次/run）。
        _fused_next = {}
        _last_fused = {}
        for _i in sorted(gn_silu_conv_plan):
            _k = gn_silu_conv_plan[_i][4]
            _prev_fi = _last_fused.get(_k)
            if _prev_fi is not None:
                _fused_next[_prev_fi] = _i
            _last_fused[_k] = _i
        # Z13-2：注意力主机 softmax 若带 2 的幂标量缩放，把缩放提前到 score
        # 产出的 MatMul 上（只乘较小的操作数），host softmax 就能跳过整张 score
        # 的 mul_ 读写趟。仅当该 MatMul 无 bias/残差且 score 仅被 softmax 的
        # Mul 消费时启用；非 2 的幂/其他结构保持原路径。
        pre_scale_matmul = {}
        if decomp_softmax_plan:
            _pidx = {}
            _cons = {}
            for _i, _op in enumerate(ops):
                for _on in getattr(_op, "outputs", ()) or ():
                    _pidx[_on] = _i
                for _in in getattr(_op, "inputs", ()) or ():
                    _cons.setdefault(_in, []).append(_i)
            for _anchor, _dp in decomp_softmax_plan.items():
                _score_name, _scale_name, _v_name, _y_name = _dp
                if _scale_name is None:
                    continue
                _pi = _pidx.get(_score_name, -1)
                if (_pi < 0 or _pi >= _anchor or _pi in skip_idx
                        or _pi in pre_scale_matmul
                        or _pi in matmul_add_plan
                        or _score_name in _persistent):
                    continue
                _pop = ops[_pi]
                _ptype = getattr(_pop, "type", None)
                if (_ptype not in ("MatMul", "Gemm")
                        or len(_pop.inputs) != 2 or len(_pop.outputs) != 1
                        or _pop.outputs[0] != _score_name
                        or _cons.get(_score_name) != [_anchor]
                        or _scale_name not in vals):
                    continue
                try:
                    _sval = float(np.asarray(
                        vals[_scale_name], np.float32).reshape(-1)[0])
                except Exception:  # noqa: BLE001
                    continue
                if _sval != 1.0 and _is_pow2_scale(_sval):
                    pre_scale_matmul[_pi] = (_score_name, _sval)
        pre_scaled_applied = set()
        for idx, op in enumerate(ops):
            _exp = _expire_by_idx.get(idx - 1)
            if _exp:
                for _nm in _exp:
                    vals.pop(_nm, None)
            if idx in flash_attn_plan:
                plan = flash_attn_plan[idx]
                res = self._exec_flash_attention(plan, vals)
                if _bf16_round and not self._bf16_is_done(res):
                    base = res.base if (isinstance(res, np.ndarray)
                                        and res.dtype == np.float32
                                        and not res.flags["C_CONTIGUOUS"]) else None
                    if (isinstance(base, np.ndarray)
                            and base.dtype == np.float32
                            and base.flags["C_CONTIGUOUS"]
                            and base.flags["WRITEABLE"]):
                        # 保持 token-major 连续底层布局原地 RNE，避免拷贝成
                        # head-major；下游纯视图转置可继续零拷贝。
                        _bf16_round_f32(base, inplace=True)
                        self._mark_bf16_done(base)
                        self._mark_bf16_done(res)
                    else:
                        res = self._bf16_round_value(res, vals)
                vals[plan["out_name"]] = res
                continue
            if idx in skip_idx:
                continue
            if idx in ln_gemm_plan:
                plan = ln_gemm_plan[idx]
                res = self._exec_ln_gemm_fused(plan, vals)
                if _bf16_round:
                    res = self._bf16_round_value(res, vals)
                vals[plan["out_name"]] = res
                continue
            if idx in ln_qkv_plan:
                plan = ln_qkv_plan[idx]
                ys = self._exec_ln_qkv_fused(plan, vals)
                for gm, y in zip(plan["gemms"], ys):
                    if _bf16_round:
                        y = self._bf16_round_value(y, vals)
                    vals[gm["out"]] = y
                continue
            if idx in ln_ffn_plan:
                plan = ln_ffn_plan[idx]
                if plan.get("ffn2"):
                    res = self._exec_ln_ffn2_fused(plan, vals)
                else:
                    res = self._exec_ln_ffn_fused(plan, vals)
                if _bf16_round:
                    res = self._bf16_round_value(res, vals)
                vals[plan["out_name"]] = res
                continue
            if idx in decomp_softmax_plan:
                score_name, scale_name, v_name, y_name = decomp_softmax_plan[idx]
                if score_name not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {score_name}")
                if v_name not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少矩阵乘张量 {v_name}")
                sc = 1.0
                if scale_name is not None:
                    if scale_name not in vals:
                        raise ZeroRuntimeError(f"算子 {op.name} 缺少缩放张量 {scale_name}")
                    sc = float(np.asarray(vals[scale_name], np.float32).reshape(-1)[0])
                    if score_name in pre_scaled_applied:
                        # 2 的幂缩放已在 QK MatMul 操作数上施加，这里不再重复乘。
                        sc = 1.0
                # 保持「算后除」数值口径：先在 host f32 精确算 ex=exp(score*scale-max)
                # 与分母 den=sum(ex)，再用现有自适应缩放 MatMul 算 ex@V，最后除以 den。
                # 这样避免 f16 归一化概率下溢（Z8 精度口径），同时仍跳过原 NPU 链上的
                # ReduceMax/Sub+Exp/ReduceSum/scale Mul/Div 等 5~6 个整张量命令。
                score_arr = vals[score_name]
                sm_inplace = (score_name not in _persistent
                              and _last_use.get(score_name, idx) <= idx
                              and isinstance(score_arr, np.ndarray)
                              and score_arr.flags["C_CONTIGUOUS"]
                              and score_arr.flags.writeable)
                fast_sm = self._host_norm_softmax_scaled(
                    score_arr, sc, inplace=sm_inplace)
                if fast_sm is not None:
                    # Z13-5：归一化 softmax×2^k 直接进 MatMul，输出端除回 S。
                    ex, s_attn = fast_sm
                    num = self._matmul(ex, vals[v_name], _auto_scale=False)
                    if s_attn != 1.0:
                        if (isinstance(num, np.ndarray) and num.flags.writeable
                                and num.flags["C_CONTIGUOUS"]
                                and num.dtype == np.float32):
                            np.divide(num, np.float32(s_attn), out=num,
                                      casting="unsafe")
                        else:
                            num = (num / np.float32(s_attn)).astype(
                                np.float32, copy=False)
                    vals[y_name] = num
                    continue
                ex, den = self._host_postdiv_softmax(score_arr, sc, inplace=sm_inplace)
                num = self._matmul(ex, vals[v_name], _auto_scale=False)
                if (isinstance(num, np.ndarray) and num.flags.writeable
                        and num.flags["C_CONTIGUOUS"] and num.dtype == np.float32):
                    np.divide(num, den, out=num, casting="unsafe")
                    vals[y_name] = num
                else:
                    vals[y_name] = (num / den).astype(np.float32, copy=False)
                continue
            if idx in softmax_scale_mask_plan:
                prod_name, scale_name, mask_name, sm_out = softmax_scale_mask_plan[idx]
                if prod_name not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {prod_name}")
                if scale_name not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少缩放张量 {scale_name}")
                if mask_name not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少 mask 张量 {mask_name}")
                sc = float(np.asarray(vals[scale_name], np.float32).reshape(-1)[0])
                res = self._softmax(vals[prod_name], axis=-1, scale=sc, mask=vals[mask_name])
                vals[sm_out] = res
                continue
            if idx in softmax_scale_plan:
                prod_name, scale_name, sm_out = softmax_scale_plan[idx]
                if prod_name not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {prod_name}")
                if scale_name not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少缩放张量 {scale_name}")
                sc = float(np.asarray(vals[scale_name], np.float32).reshape(-1)[0])
                res = self._softmax(vals[prod_name], axis=-1, scale=sc)
                vals[sm_out] = res
                continue
            if idx in act_plan:
                kind, a_name, b_name, out_name = act_plan[idx]
                if a_name not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {a_name}")
                if kind == "geglu_tanh":
                    if b_name not in vals:
                        raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {b_name}")
                    res = self._geglu_tanh(vals[a_name], vals[b_name])
                elif kind == "geglu_exact":
                    if b_name not in vals:
                        raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {b_name}")
                    res = self._geglu_exact(vals[a_name], vals[b_name])
                elif kind == "quick_gelu":
                    if b_name not in vals:
                        raise ZeroRuntimeError(f"算子 {op.name} 缺少缩放张量 {b_name}")
                    sc = float(np.asarray(vals[b_name], np.float32).reshape(-1)[0])
                    res = self._quick_gelu(vals[a_name], sc)
                else:
                    res = self._unary(kind, vals[a_name])
                vals[out_name] = res
                continue
            if idx in affine_conv_plan:
                gn_op, conv_op, conv_out, add_out, res_name, xs, ws = (
                    affine_conv_plan[idx])
                xname = op.inputs[0]
                sname, bname = op.inputs[1], op.inputs[2]
                wname, cbname = conv_op.inputs[1], conv_op.inputs[2]
                need = [xname, sname, bname, wname, cbname]
                if res_name is not None:
                    need.append(res_name)
                for nm in need:
                    if nm not in vals:
                        raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {nm}")
                gn_args = [vals[xname], vals[sname], vals[bname]]
                w_raw = vals[wname]
                rf = _f32(vals[res_name]) if res_name is not None else None
                fused = None
                pads = _as_int_list((getattr(conv_op, "attrs", None) or {}).get(
                    "pads", [0, 0, 0, 0]))
                if len(pads) == 2:
                    pads = [pads[0], pads[1], pads[0], pads[1]]
                pad = int(pads[0])
                w_is_f16 = (isinstance(w_raw, np.ndarray)
                            and w_raw.dtype == np.float16)
                if w_is_f16:
                    # Z41-14：f16 权重走预编译 affine+SiLU+Conv 融合档；统计仍由
                    # `_group_norm_affine_params` 复用，整张 affine 全张量内核省掉。
                    w = w_raw
                    cb = np.asarray(vals[cbname], np.float16).reshape(1, w.shape[0], 1, 1)
                    params = self._group_norm_affine_params(
                        gn_args, getattr(op, "attrs", None) or {})
                    if params is not None:
                        xr, eff, badj = params
                        fused = self._conv2d_tiled_native(
                            xr, w, cb, rf, int(ws[0]), int(xs[1]),
                            int(ws[2]), int(ws[3]), pad, affine=(eff, badj))
                else:
                    w = _f32(w_raw)
                    cb = _f32(vals[cbname]).reshape(1, w.shape[0], 1, 1)
                    rf = _f32(vals[res_name]) if res_name is not None else None
                    params = self._group_norm_affine_params(
                        gn_args, getattr(op, "attrs", None) or {})
                    if params is not None:
                        xr, eff, badj = params
                        fused = self._conv2d_tiled_native(
                            xr, w, cb, rf, int(ws[0]), int(xs[1]),
                            int(ws[2]), int(ws[3]), pad, affine=(eff, badj))
                if fused is None:
                    # 数值超界/端口异常时回退完整 GN+SiLU 与通用 Conv，
                    # 保持任意形状与数值范围下的正确性。
                    act = self._group_norm(
                        gn_args, getattr(op, "attrs", None) or {},
                        activate_silu=True)
                    fused = self._run_op(
                        conv_op, [act, vals[wname], vals[cbname]])
                    if rf is not None:
                        out_fb = _alloc_f32(fused.shape)
                        _fast_copy(out_fb, fused)
                        _fast_add(out_fb, rf)
                        fused = out_fb
                vals[conv_out] = fused
                if add_out is not None:
                    vals[add_out] = fused
                continue
            if idx in gn_silu_conv_plan:
                conv_op, conv_out, add_out, res_name, kind = gn_silu_conv_plan[idx]
                xname = op.inputs[0]
                sname, bname = op.inputs[1], op.inputs[2]
                wname, cbname = conv_op.inputs[1], conv_op.inputs[2]
                for nm in (xname, sname, bname, wname, cbname):
                    if nm not in vals:
                        raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {nm}")
                x = _f32(vals[xname])
                scale = _f32(vals[sname]).reshape(-1)
                bias = _f32(vals[bname]).reshape(-1)
                w = _f32(vals[wname])
                cb = _f32(vals[cbname]).reshape(1, w.shape[0], 1, 1)
                feeds = {
                    "x": _fast_ascontiguous(x),
                    "scale": np.ascontiguousarray(scale),
                    "bias": np.ascontiguousarray(bias),
                    "w": _fast_ascontiguous(w),
                    "cb": np.ascontiguousarray(cb),
                }
                if res_name is not None:
                    if res_name not in vals:
                        raise ZeroRuntimeError(
                            f"算子 {op.name} 缺少残差张量 {res_name}")
                    r = _f32(vals[res_name])
                    feeds["r"] = _fast_ascontiguous(r)
                _end_use = _last_use.get(conv_out, idx)
                if add_out is not None:
                    _end_use = max(_end_use, _last_use.get(add_out, idx))
                # Z4-34：启用大内核图 LRU 驱逐后不能把 graph 输出视图留到后续
                # 算子（图可能在下次调用前被 close/free，导致 use-after-free）；
                # 统一拷贝一份，Z4-32 的免拷贝视图优化在缓存稳定后再另做引用钉住。
                _keep_view = False
                res = self._call(kind, **feeds)
                if not _keep_view:
                    # Z13-2：大块输出拷贝走 torch 并行 copy_（微基准约 2.2×），
                    # 小数组/异常由 _fast_copy 回退 numpy 赋值；Z13-4 输出缓冲走
                    # 缓存分配器避免缺页。
                    dst = _alloc_f32(res.shape)
                    _fast_copy(dst, res)
                    res = dst
                vals[conv_out] = res
                if add_out is not None:
                    vals[add_out] = res
                continue
            if idx in gn_silu_plan:
                _silu_op, silu_out = gn_silu_plan[idx]
                gn_args = []
                for name in op.inputs:
                    if name not in vals:
                        raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {name}")
                    gn_args.append(vals[name])
                res = self._group_norm(gn_args, getattr(op, "attrs", None) or {},
                                       activate_silu=True)
                if _bf16_round:
                    res = self._bf16_round_value(res, vals)
                vals[op.outputs[0]] = res
                vals[silu_out] = res
                continue
            if idx in matmul_add_plan:
                rn, add_out = matmul_add_plan[idx]
                args = []
                for name in op.inputs:
                    if name not in vals:
                        raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {name}")
                    args.append(vals[name])
                if rn not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少残差张量 {rn}")
                res = self._run_op(op, args, residual=vals[rn])
                if _bf16_round:
                    res = self._bf16_round_value(res, vals)
                vals[op.outputs[0]] = res
                vals[add_out] = res
                continue
            if idx in conv_add_plan:
                rn, add_out = conv_add_plan[idx]
                conv_args = []
                for name in op.inputs:
                    if name not in vals:
                        raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {name}")
                    conv_args.append(vals[name])
                if rn not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少残差张量 {rn}")
                res = self._conv2d(conv_args, getattr(op, "attrs", None) or {},
                                   residual=vals[rn])
                if _bf16_round:
                    res = self._bf16_round_value(res, vals)
                vals[op.outputs[0]] = res
                vals[add_out] = res
                continue
            if idx in conv_fold_plan:
                bn_op, relu_op = conv_fold_plan[idx]
                conv_args = []
                for name in op.inputs:
                    if name not in vals:
                        raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {name}")
                    conv_args.append(vals[name])
                bn_args = []
                for name in list(bn_op.inputs)[1:5]:
                    if name not in vals:
                        raise ZeroRuntimeError(f"算子 {bn_op.name} 缺少归一化参数 {name}")
                    bn_args.append(vals[name])
                res = self._conv_bn_fold(
                    conv_args, getattr(op, "attrs", None) or {},
                    bn_args, getattr(bn_op, "attrs", None) or {},
                    relu=relu_op is not None)
                if _bf16_round:
                    res = self._bf16_round_value(res, vals)
                vals[op.outputs[0]] = res
                vals[bn_op.outputs[0]] = res
                if relu_op is not None:
                    vals[relu_op.outputs[0]] = res
                continue
            args = []
            for name in op.inputs:
                if name not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {name}")
                args.append(vals[name])
            if idx in sub_exp_plan:
                res = self._sub_exp(args[0], args[1])
                if _bf16_round:
                    res = self._bf16_round_value(res, vals)
                vals[op.outputs[0]] = res
                vals[sub_exp_plan[idx]] = res
                continue
            if idx in fuse_plan:
                res = self._batchnorm(args, getattr(op, "attrs", None) or {}, relu=True)
            elif idx in add_relu_plan:
                res = self._binary("add_relu", args[0], args[1])
            elif idx in pre_scale_matmul:
                _pscore, _psval = pre_scale_matmul[idx]
                res = self._run_op(op, args, _pre_scale=_psval)
                pre_scaled_applied.add(_pscore)
            else:
                res = self._run_op(op, args)
            if _bf16_round:
                if (op.type in _BF16_VALUE_PRESERVING_OPS and args
                        and all(self._bf16_is_done(a) for a in args)):
                    # 纯搬运/视图算子不引入新数值：输入已是 BF16 可表示值时
                    # 输出天然也是 BF16 可表示值，跳过整块 RNE 舍入。
                    self._mark_bf16_done(res)
                else:
                    res = self._bf16_round_value(res, vals)
            if idx in fuse_plan:
                vals[op.outputs[0]] = res
                vals[fuse_plan[idx]] = res
                continue
            if idx in add_relu_plan:
                vals[op.outputs[0]] = res
                vals[add_relu_plan[idx]] = res
                continue
            if len(op.outputs) == 1:
                vals[op.outputs[0]] = res
            elif len(op.outputs) > 1:
                if not isinstance(res, (tuple, list)) or len(res) != len(op.outputs):
                    raise UnsupportedOpError(
                        f"算子 {op.name} 多输出数量不匹配：期望 {len(op.outputs)}，"
                        f"得到 {res!r}")
                for oname, oval in zip(op.outputs, res):
                    vals[oname] = oval
            else:
                raise UnsupportedOpError(f"算子 {op.name} 没有输出")
        out = {}
        _protect_ids = {id(x) for x in feeds.values() if isinstance(x, np.ndarray)}
        _gw = getattr(graph, "weights", None) or {}
        _protect_ids.update(id(x) for x in _gw.values() if isinstance(x, np.ndarray))
        _seen_out_ids = set()
        for t in graph.outputs:
            if t.name not in vals:
                raise ZeroRuntimeError(f"图输出 {t.name} 没有被任何算子生产")
            arr = vals[t.name]
            _arr_id = id(arr)
            _fresh = (isinstance(arr, np.ndarray)
                      and arr.flags.writeable and arr.flags["C_CONTIGUOUS"]
                      and arr.dtype in (np.float32, np.float16)
                      and (arr.flags.owndata
                           or type(arr.base).__name__ == "Tensor"))
            if not copy:
                out[t.name] = arr
            elif (_fresh and _arr_id not in _protect_ids
                  and _arr_id not in _seen_out_ids):
                # Z13-6：chunk 输出本身已是本次执行新分配的自有连续 f32 数组
                # （如 _linear/_geglu/_alloc_f32 的输出），直接返回即可，无需
                # 再整块 np.array 复制一份；kernel USM 输出视图/输入别名仍显式
                # 快速拷贝隔离。
                out[t.name] = arr
            else:
                an = np.asarray(arr)
                if (an.dtype == np.float32 and an.ndim > 0
                        and an.flags["C_CONTIGUOUS"]):
                    dst = _alloc_f32(an.shape)
                    _fast_copy(dst, an)
                    out[t.name] = dst
                elif (an.dtype == np.float16 and an.ndim > 0
                        and an.flags["C_CONTIGUOUS"]):
                    dst = _alloc_f16(an.shape)
                    _fast_copy(dst, an)
                    out[t.name] = dst
                else:
                    # 非 f32/非连续/scalar 输出保持原 dtype 与 copy 语义。
                    out[t.name] = np.array(arr, copy=True)
            _seen_out_ids.add(_arr_id)
        self._exec_bf16_round = False
        return out


class ZeroCompiledGraph:
    """对上层（TorchExportRunner / Engine / nf.load）暴露的零编译可执行对象。"""

    backend = "zero"

    def __init__(self, graph, runtime: "ZeroCompileRuntime", name: str | None = None):
        # Z4-36b：通用零编译图统一做长 key Softmax→MatMul 算后除改写，
        # 避免 NPU f16 把归一化概率的长尾质量提前 flush；短 key/其他消费保留原样。
        try:
            from .ir.softmax_div import rewrite_softmax_matmul
            g2, sd_stats = rewrite_softmax_matmul(graph, min_key_len=512)
            self.softmax_div = sd_stats
            if sd_stats.get("rewritten"):
                graph = g2
        except Exception as exc:
            self.softmax_div = {"rewritten": 0, "skipped": 0, "error": f"{type(exc).__name__}: {exc}"}
        self.graph = graph
        self.runtime = runtime
        self.name = name or getattr(graph, "name", "graph")
        self.diagnostics = diagnose_graph(graph)
        self.inputs = [t.name for t in graph.inputs]
        self.outputs = [t.name for t in graph.outputs]
        self.meta = {
            "backend": "zero",
            "runtime": "zero_compile",
            "name": self.name,
            "compile_calls": 0,
            "ops": self.diagnostics["total_ops"],
            "op_types": len(self.diagnostics["op_counts"]),
            "all_supported": self.diagnostics["all_supported"],
        }
        # Z5-1：绑定期一次性权重预排版（f32 副本 / Linear C 连续 / Conv OHWI）。
        # 仅把原本首跑时的一次性开销前移，权重热换仍由底层数组弱引用失效重建。
        try:
            self.prewarm = runtime.prewarm_graph(graph)
        except Exception as exc:  # noqa: BLE001
            self.prewarm = {"error": f"{type(exc).__name__}: {exc}", "seconds": 0.0}
        self.meta["prewarm"] = self.prewarm

    def run(self, feeds: dict, copy: bool = True, *,
            bf16_round: bool | None = None) -> dict:
        return self.runtime.execute(self.graph, feeds, copy=copy,
                                    bf16_round=bf16_round)

    def stats(self) -> dict:
        return self.runtime.stats()

    def close(self):
        # 内核句柄由 ZeroCompileRuntime 统一持有，这里不单独释放。
        pass


class ZeroCompileBackend:
    """零编译后端适配层：满足 Backend 协议（supports/compile），但运行期不触碰 VCL。"""

    name = "zero"
    priority = 5
    cache_tag = "zero-kernel-v1"

    def __init__(self, kernel_dir=None, runtime=None, verify_hashes: bool = True):
        self.kernel_dir = kernel_dir
        self.verify_hashes = bool(verify_hashes)
        self._zr = runtime if isinstance(runtime, ZeroCompileRuntime) else None
        self._raw_runtime = None if self._zr is not None else runtime
        self._owns_runtime = runtime is None
        self._err = ""
        self.runtime = self._zr

    def available(self) -> bool:
        kd = Path(self.kernel_dir) if self.kernel_dir is not None else default_kernel_dir()
        ok = (kd / "manifest.json").is_file()
        if not ok:
            self._err = f"找不到零编译内核库 manifest：{kd / 'manifest.json'}"
        return ok

    def get_runtime(self) -> ZeroCompileRuntime:
        if self._zr is None:
            self._zr = ZeroCompileRuntime(
                kernel_dir=self.kernel_dir,
                runtime=self._raw_runtime,
                verify_hashes=self.verify_hashes,
            )
            self.runtime = self._zr
        return self._zr

    def supports(self, op) -> bool:
        t = getattr(op, "type", None)
        if t is None and isinstance(op, str):
            t = op
        return t in _SUPPORTED_SET

    def can_execute(self) -> bool:
        return True

    def diagnose(self, graph) -> dict:
        return diagnose_graph(graph)

    def compile(self, graph, shapes=None) -> ZeroCompiledGraph:
        if not self.available():
            raise KernelLibraryError(self._err)
        return ZeroCompiledGraph(graph, self.get_runtime(),
                                 name=getattr(graph, "name", "graph"))

    def stats(self) -> dict:
        if self._zr is None:
            return {"compile_calls": 0, "graphs_loaded": 0, "kernel_calls": 0,
                    "per_kind": {}, "load_seconds": 0.0,
                    "kernel_dir": str(Path(self.kernel_dir) if self.kernel_dir is not None
                                      else default_kernel_dir())}
        return self._zr.stats()

    def close(self):
        if self._zr is not None:
            try:
                self._zr.close()
            except Exception:  # noqa: BLE001
                pass
            if self._owns_runtime or self._raw_runtime is None:
                self._zr = None
                self.runtime = None


def _channel_param(p, channels: int, ndim: int) -> np.ndarray:
    """把归一化的按通道参数整理成可广播到 (N, C, ...) 的形状。"""
    p = _f32(p)
    if p.ndim == 0 or p.size == 1:
        return np.full((1, channels) + (1,) * (ndim - 2),
                       float(p.reshape(-1)[0]) if p.size else 0.0, np.float32)
    if p.size != channels:
        raise UnsupportedOpError(
            f"归一化参数长度 {p.shape} 与通道数 C={channels} 不匹配")
    return p.reshape((1, channels) + (1,) * (ndim - 2))


def _resize_coords(out_n: int, in_n: int, coord: str, nearest_mode: str,
                   scale: float, linear: bool = False) -> np.ndarray:
    i = np.arange(out_n, dtype=np.float64)
    if coord == "align_corners":
        src = (i * (in_n - 1) / (out_n - 1)) if out_n > 1 else np.zeros_like(i)
    elif coord == "asymmetric":
        src = i / scale
    elif coord == "tf_half_pixel_for_nn":
        src = (i + 0.5) / scale
    elif coord in ("half_pixel", "pytorch_half_pixel"):
        src = (i + 0.5) / scale - 0.5
    else:
        raise UnsupportedOpError(
            f"Resize coordinate_transformation_mode={coord} 暂不支持")
    if linear:
        return src
    if nearest_mode == "floor":
        return np.floor(src).astype(np.int64)
    if nearest_mode == "ceil":
        return np.ceil(src).astype(np.int64)
    if nearest_mode == "round_prefer_floor":
        return np.ceil(src - 0.5).astype(np.int64)
    if nearest_mode == "round_prefer_ceil":
        return np.floor(src + 0.5).astype(np.int64)
    raise UnsupportedOpError(f"Resize nearest_mode={nearest_mode} 暂不支持")


# 实测单次调用耗时（ms，3720）用于 linear tile 档位选择；未列出的形状用经验公式。
_LINEAR_TILE_COST_MS = {
    (1024, 64, 64): 0.75,
    (1024, 256, 64): 0.88, (1024, 256, 128): 1.00,
    (1024, 512, 64): 1.03, (1024, 512, 128): 1.24, (1024, 512, 256): 1.90,
    (2048, 256, 64): 1.06, (2048, 256, 128): 1.66,
    (2048, 512, 64): 1.60, (2048, 512, 128): 2.22,
}
for _mt3 in (64, 256):
    for (_kt3, _nt3, _c3) in (
        (256, 64, 0.60 if _mt3 == 64 else 0.70),
        (256, 128, 0.64 if _mt3 == 64 else 0.72),
        (256, 256, 0.73 if _mt3 == 64 else 0.80),
        (512, 64, 0.68 if _mt3 == 64 else 0.70),
        (512, 128, 0.73 if _mt3 == 64 else 0.79),
        (512, 256, 0.85 if _mt3 == 64 else 0.93),
        (1024, 128, 0.87 if _mt3 == 64 else 0.97),
        (1024, 256, 1.01 if _mt3 == 64 else 1.26),
    ):
        _LINEAR_TILE_COST_MS[(_mt3, _kt3, _nt3)] = _c3

# Z4-5：M=64 的更大 K/N tile 实测单次调用耗时（ms，微基准）。
for (_kt5, _nt5, _c5) in (
    (1024, 512, 1.13),
    (1280, 256, 1.17), (1280, 512, 1.70),
    (2048, 512, 2.22),
):
    _LINEAR_TILE_COST_MS[(64, _kt5, _nt5)] = _c5

# Z4-15：M=256 精确 K=N=640 tile（转置权重视图实测单次约 1.91ms）
_LINEAR_TILE_COST_MS[(256, 640, 640)] = 1.91

# Z4-38：N=512 大 tile 微基准实测 2.23ms（两次 N=256 约 2.74ms）
_LINEAR_TILE_COST_MS[(1024, 512, 512)] = 2.23

# Z4-18：M=256 精确 K=960/N=320 与 K=256/N=320 tile（转置权重视图微基准实测中位 1.60 / 0.90ms）
_LINEAR_TILE_COST_MS[(256, 960, 320)] = 1.60
_LINEAR_TILE_COST_MS[(256, 256, 320)] = 0.90

# Z4-19：SDXL VAE Decoder 高频形状精确 linear tile（转置权重视图微基准实测中位 ms）
# Z4-19：VAE 长 K 权重转置视图下旧 `(64,1024/2048,512)` 实测约 2.2/3.8ms/次（原 1.13/2.22 偏低）；
# 上调旧档后 M=64、K=4608 由新 `(64,2304,512)`（2 次）取代旧 5/3 次拆块，同时保留 UNet M=64 K=2880 选 K=2048 档。
_LINEAR_TILE_COST_MS[(64, 1024, 512)] = 2.20
_LINEAR_TILE_COST_MS[(64, 1280, 512)] = 2.70
_LINEAR_TILE_COST_MS[(64, 2048, 512)] = 3.20
for (_m6, _k6, _n6, _c6) in (
    (256, 2304, 512, 5.55),
    (64, 2304, 512, 4.10), (64, 64, 512, 0.68),
    (2048, 1152, 128, 3.96), (2048, 1152, 256, 5.86), (2048, 1152, 64, 2.86),
    (1024, 2304, 256, 5.99), (1024, 2304, 512, 8.67),
):
    _LINEAR_TILE_COST_MS[(_m6, _k6, _n6)] = _c6

# Z4-21：真实 SDXL VAE Encoder/Decoder 精确通道×空间档（微基准中位耗时 ms）
for (_m7, _k7, _n7, _c7) in (
    (4096, 32, 128, 1.71),
    (4096, 1152, 128, 6.88), (4096, 1152, 16, 5.04),
    (1024, 1152, 256, 3.64), (1024, 1152, 128, 2.22),
    (256, 2304, 256, 3.02), (256, 256, 512, 1.09),
    (1024, 128, 256, 1.27),
    (64, 4608, 16, 0.92), (64, 512, 512, 1.21),
):
    _LINEAR_TILE_COST_MS[(_m7, _k7, _n7)] = _c7

# Z4-22：真实 SDXL CLIP-L Text Encoder 精确 M=128 档（微基准中位耗时 ms）
for (_m8, _k8, _n8, _c8) in (
    (128, 768, 768, 1.47), (128, 768, 3072, 3.96), (128, 3072, 768, 3.90),
):
    _LINEAR_TILE_COST_MS[(_m8, _k8, _n8)] = _c8


# Z4-24：真实 SDXL CLIP-G（OpenCLIP bigG/14，hidden=1280）精确 M=128 档（微基准中位 ms）
for (_m9, _k9, _n9, _c9) in (
    (128, 1280, 1280, 3.86), (128, 1280, 3840, 8.20),
    (128, 1280, 5120, 9.75), (128, 5120, 1280, 9.14),
    (80, 1280, 1280, 2.12), (80, 5120, 1280, 8.31),
):
    _LINEAR_TILE_COST_MS[(_m9, _k9, _n9)] = _c9

# Z10-3：通用大 K/N 与窄 N tile 实测单次耗时（ms，3720，微基准中位）。
# 640 维是 SDXL UNet/FF/注意力投影的公共倍数：M1024 K640 N640 一档同时覆盖
# 640/1280/2560/5120/10240 投影，较 M256 或 K/N=512 分块显著减少调用并提高吞吐。
_LINEAR_TILE_COST_MS.update({
    (1024, 640, 640): 2.263,
    (1024, 1024, 640): 3.253,
    (1024, 1024, 512): 2.988,
    (1024, 2048, 64): 2.187,
    (1024, 4096, 64): 4.085,
    (1024, 512, 64): 0.805,
    (1024, 512, 512): 1.721,
    (256, 640, 640): 1.068,
})


def _linear_kernel_cost_ms(m: int, k: int, n: int) -> float:
    c = _LINEAR_TILE_COST_MS.get((int(m), int(k), int(n)))
    if c is not None:
        return float(c)
    # 经验公式：命令固定开销 ~0.55ms + 与计算量平方根相关的计算耗时
    return 0.55 + 0.08 * ((int(m) * int(k) * int(n)) / 1e6) ** 0.5


def _mrow_kernel_cost_ms(m: int) -> float:
    # 实测单次调用耗时（ms，3720）
    return {1024: 0.60, 4096: 1.10, 16384: 1.10, 65536: 2.85}.get(
        int(m), 0.6 + 0.00006 * int(m))


_BF16_SCRATCH = threading.local()


def _bf16_cast_scratch(torch, n: int):
    """每线程复用的 bf16 转换暂存区，避免逐个算子输出走 torch CPU 分配器。

    Z18：插件进程内 torch 分配/释放大 CPU 张量可慢 3–5 倍（预分配 copy_ 同速），
    热路径上 ``.to(bfloat16).to(float32)`` 每次都会申请两块临时张量；这里改为
    复用一块 bf16 scratch，输出 f32 用 numpy 分配后由预分配 copy_ 写回。
    """
    buf = getattr(_BF16_SCRATCH, "buf", None)
    if buf is None or int(buf.numel()) < n:
        cap = max(n, 1 << 20)
        buf = torch.empty(cap, dtype=torch.bfloat16)
        _BF16_SCRATCH.buf = buf
    return buf[:n]


def _bf16_round_f32(arr: np.ndarray, inplace: bool = False) -> np.ndarray:
    """返回按 BF16 语义（RNE，保留 8 位指数）舍入后的 f32 数组。

    FP16 存储 + BF16 语义软件模拟：激活仍以 f32 承载，不增加常驻显存；
    大块走 torch 并行转换（实测约 8–11 GB/s），缺 torch/异常走 numpy 位运算，
    两者对有限值逐位一致（NaN payload 允许不同）。

    Z18：``inplace=True`` 且确认独占的 C 连续可写数组时，直接借每线程复用的
    bf16 暂存区做 f32→bf16→f32 原地往返，零张量分配（插件进程内新页首写缺页
    是热点）；其余布局保持拷贝路径。
    """
    a = np.asarray(arr, dtype=np.float32)
    if a.size == 0:
        return a
    lib = _get_fastcast()
    if lib is not None and a.flags["C_CONTIGUOUS"]:
        try:
            if inplace and a.flags["WRITEABLE"]:
                lib.fast_f32_bf16(a.ctypes.data, a.ctypes.data, int(a.size))
                return a
            if not inplace:
                out = np.empty(a.shape, dtype=np.float32)
                lib.fast_f32_bf16(out.ctypes.data, a.ctypes.data, int(a.size))
                return out
        except Exception:  # noqa: BLE001
            pass
    try:
        torch = _torch_mod()
        if (inplace and a.flags["C_CONTIGUOUS"] and a.flags["WRITEABLE"]):
            src_t = torch.from_numpy(a)
            n = int(a.size)
            bf = _bf16_cast_scratch(torch, n).view(a.shape)
            bf.copy_(src_t)
            src_t.copy_(bf)
            return a
        # 正步长跨步/只读视图可直接交给 copy_，不需要先 numpy.ascontiguousarray。
        src = a
        if not src.flags["WRITEABLE"]:
            try:
                src = src.view()
                src.setflags(write=True)
            except Exception:  # noqa: BLE001
                src = None
        if src is not None:
            src_t = torch.from_numpy(src)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                src_t = torch.from_numpy(a)
        n = int(a.size)
        bf = _bf16_cast_scratch(torch, n).view(a.shape)
        bf.copy_(src_t)
        out = np.empty(a.shape, dtype=np.float32)
        torch.from_numpy(out).copy_(bf)
        return out
    except Exception:  # noqa: BLE001
        pass
    # numpy 回退只支持 C 连续可写视图；负步长等 torch 不支持的布局在此归一。
    if not a.flags["C_CONTIGUOUS"]:
        a = np.ascontiguousarray(a)
    if not a.flags.writeable:
        a = a.copy()
    u = a.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    special = (u & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    out_u = np.where(special, u, rounded).astype(np.uint32, copy=False)
    return out_u.view(np.float32).reshape(a.shape)


def _all_finite_fast(a: np.ndarray) -> bool:
    """快速判断数组所有元素有限（NaN/Inf 均视为非有限）。

    Z41-25：注意力 maskless 输出护栏原先用 numpy.isfinite 扫整块 f16/f32
    输出 tile（单块 2.6M 元素约 4–5 ms），改为 torch 位运算按指数域判定，
    精确等价且快约 3–4×；torch 不可用或异常时退回 numpy。
    """
    arr = np.asarray(a)
    if arr.size == 0:
        return True
    lib = _get_fastcast()
    if lib is not None and arr.flags["C_CONTIGUOUS"]:
        try:
            if arr.dtype == np.float16:
                return bool(lib.fast_all_finite_f16(arr.ctypes.data,
                                                    int(arr.size)))
            if arr.dtype == np.float32:
                return bool(lib.fast_all_finite_f32(arr.ctypes.data,
                                                    int(arr.size)))
        except Exception:  # noqa: BLE001
            pass
    try:
        t = _torch_mod()
        if not (arr.flags["C_CONTIGUOUS"] and arr.flags["WRITEABLE"]):
            arr = np.ascontiguousarray(arr)
        if arr.dtype == np.float16:
            u = t.from_numpy(arr).view(t.int16)
            return bool(((u & 0x7C00) != 0x7C00).all().item())
        if arr.dtype == np.float32:
            u = t.from_numpy(arr).view(t.int32)
            return bool(((u & 0x7F800000) != 0x7F800000).all().item())
    except Exception:  # noqa: BLE001
        pass
    return bool(np.isfinite(arr).all())


_TORCH_MOD = None


def _torch_mod():
    """Z14：懒加载并缓存 torch 模块，避免 host 热路径反复 import 查找。"""
    global _TORCH_MOD
    if _TORCH_MOD is None:
        import torch
        _TORCH_MOD = torch
    return _TORCH_MOD


def _np_to_torch(a: np.ndarray):
    """零告警 numpy→torch 视图；只读数组优先在共享可写 base 时用浅视图解除只读。

    对 sliding_window_view / transpose 等底层只读视图（无法安全解除 WRITEABLE），
    回退到带告警抑制的 from_numpy：仅此类少量调用进入 warnings 上下文，避免像
    Z14 初版那样把整块 Conv im2col contiguous 降级回 numpy 慢路径。
    """
    t = _torch_mod()
    if not a.flags.writeable:
        try:
            av = a.view()
            av.setflags(write=True)
            a = av
        except Exception:  # noqa: BLE001
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return t.from_numpy(a)
    return t.from_numpy(a)


def _fast_ascontiguous(a: np.ndarray) -> np.ndarray:
    """大块非连续数组走 torch 并行 contiguous，小数组/异常回退 numpy。

    Z12-1：同时支持只读非连续视图（如 sliding_window_view 转置 / broadcast_to）：
    `.contiguous()` 只读源并返回新可写张量，不修改原数组；torch 对只读 from_numpy
    的告警在此静默。已 C 连续数组（含只读）直接原样返回。
    """
    if a.flags["C_CONTIGUOUS"]:
        return a
    if a.nbytes >= 1048576:
        try:
            at = _np_to_torch(a)
            if at is not None:
                return at.contiguous().numpy()
        except Exception:  # noqa: BLE001
            pass
    return np.ascontiguousarray(a)


def _fast_reduce_scalar(a: np.ndarray, kind: str) -> float:
    """大数组全局 max/min 走 torch 并行归约，小数组/异常回退 numpy。"""
    if a.nbytes >= 4194304:
        try:
            t = _np_to_torch(a)
            if t is not None:
                tm = _torch_mod()
                return float(tm.amax(t) if kind == "max" else tm.amin(t))
        except Exception:  # noqa: BLE001
            pass
    return float(np.max(a) if kind == "max" else np.min(a))


def _alloc_f32(shape) -> np.ndarray:
    """分配可写 C 连续 float32 输出缓冲。

    Z13-4：大张量走 torch CPU 缓存分配器，避免 np.empty 每次向系统重新要页
    后首次写入触发缺页（实测 10 MB 顺写 1.95 ms → 0.65 ms，210 MB 39 ms →
    8.9 ms）；小张量保留 numpy 以避免固定开销。torch 不可用/异常回退 numpy。
    """
    if isinstance(shape, int):
        shape = (shape,)
    else:
        shape = tuple(int(v) for v in shape)
    n = 1
    for v in shape:
        n *= max(v, 0)
    if n * 4 >= 1048576:
        try:
            import torch
            return torch.empty(shape, dtype=torch.float32).numpy()
        except Exception:  # noqa: BLE001
            pass
    return np.empty(shape, np.float32)


def _alloc_f16(shape) -> np.ndarray:
    """分配可写 C 连续 float16 输出缓冲。

    Z43-3：与 _alloc_f32 同理，大张量走 torch CPU 缓存分配器，避免 np.empty
    每次重新向系统要页并在首次写入时触发缺页；Z43 残差 f16 链的 QKV/FFN2/
    attention/linear 输出单次可达 5–16 MB，逐层缺页会吞掉残差链省下的时间。
    """
    if isinstance(shape, int):
        shape = (shape,)
    else:
        shape = tuple(int(v) for v in shape)
    n = 1
    for v in shape:
        n *= max(v, 0)
    if n * 2 >= 1048576:
        try:
            import torch
            return torch.empty(shape, dtype=torch.float16).numpy()
        except Exception:  # noqa: BLE001
            pass
    return np.empty(shape, np.float16)


def _fast_copy_scale(dst: np.ndarray, src: np.ndarray, scalar: float) -> None:
    """dst = src * scalar（可跨步视图）：大块走 torch.mul，小拷贝回退 numpy。"""
    if src.nbytes >= 1048576:
        try:
            t = _torch_mod()
            st = _np_to_torch(src)
            if st is not None:
                t.mul(st, float(np.float32(scalar)), out=t.from_numpy(dst))
                return
        except Exception:  # noqa: BLE001
            pass
    np.multiply(src, np.float32(scalar), out=dst)


def _fast_copy(dst: np.ndarray, src: np.ndarray) -> None:
    """大块/跨步切片复制走 torch 并行 copy，小拷贝回退 numpy（省固定开销）。

    Z13-5：支持只读广播视图源（如 linear bias 的 np.broadcast_to 切片）；
    Z14：缓存 torch 模块并避免每次进入 warnings 上下文；512KB 以上走 torch。
    """
    if src.nbytes >= 1048576:
        try:
            t = _torch_mod()
            st = _np_to_torch(src)
            if st is not None:
                t.from_numpy(dst).copy_(st)
                return
        except Exception:  # noqa: BLE001
            pass
    dst[...] = src


def _fast_add2(dst: np.ndarray, a: np.ndarray, b: np.ndarray) -> None:
    """dst = a + b（同 shape 视图，可含只读广播源）：大块走 torch 并行 add。"""
    if dst.nbytes >= 1048576:
        try:
            t = _torch_mod()
            at = _np_to_torch(a)
            bt = _np_to_torch(b)
            if at is not None and bt is not None:
                t.add(at, bt, out=t.from_numpy(dst))
                return
        except Exception:  # noqa: BLE001
            pass
    np.add(a, b, out=dst)


def _fast_fill_bcast(dst: np.ndarray, src: np.ndarray) -> None:
    """dst[...] = 广播源（如 per-channel 常量）的大块快路径。

    numpy 广播赋值是单线程逐元素，tiled Conv 的边界条带动辄数百 KB 时
    仅 ~0.3 GB/s；torch copy_ 支持源广播且走并行拷贝。小条带保留 numpy
    以避免固定开销。
    """
    if dst.size >= 16384:
        try:
            t = _torch_mod()
            st = _np_to_torch(src)
            if st is not None:
                t.from_numpy(dst).copy_(st)
                return
        except Exception:  # noqa: BLE001
            pass
    dst[...] = src


def _fast_zero(arr: np.ndarray) -> None:
    """大缓冲清零走 torch zero_，回退 numpy fill。"""
    if arr.size >= 65536:
        try:
            _torch_mod().from_numpy(arr).zero_()
            return
        except Exception:
            pass
    arr.fill(0.0)


def _fast_add(dst: np.ndarray, src: np.ndarray) -> None:
    """原地加法：大块/跨步切片走 torch add_，回退 numpy。"""
    try:
        t = _torch_mod()
        st = _np_to_torch(src)
        if st is None:
            raise TypeError("readonly")
        t.from_numpy(dst).add_(st)
    except Exception:
        dst += src


def _fast_nchw_to_nhwc(x: np.ndarray) -> np.ndarray:
    """Host 侧 NCHW→NHWC 连续化：优先借 torch 的并行 copy/transpose，回退 numpy。"""
    try:
        xt = _np_to_torch(x)
        if xt is not None:
            return xt.permute(0, 2, 3, 1).contiguous().numpy()
    except Exception:  # noqa: BLE001
        pass
    return np.ascontiguousarray(x.transpose(0, 2, 3, 1))


def _fast_nhwc_to_nchw(res: np.ndarray, n: int, out_h: int, out_w: int,
                       cout: int) -> np.ndarray:
    """Host 侧 GEMM 输出 (N*OH*OW, C) 转回 NCHW 连续块。"""
    try:
        rt = _np_to_torch(res)
        if rt is not None:
            return rt.reshape(n, out_h, out_w, cout).permute(
                0, 3, 1, 2).contiguous().numpy()
    except Exception:  # noqa: BLE001
        pass
    return np.ascontiguousarray(
        res.reshape(n, out_h, out_w, cout).transpose(0, 3, 1, 2))


def _bcast_chunk_plan(src: np.ndarray, shape: tuple) -> tuple:
    """为按扁平块取广播源构造零拷贝/低拷贝计划（Z4-36）。

    避免对通道参数 / 行标量等广播源先 ``ascontiguousarray`` 成整个大张量副本
    （1080P 的 (1,128,1080,1920) GroupNorm 仿射会因此额外分配两份 1GB 临时数组）。
    """
    shape = tuple(int(v) for v in shape)
    total = 1
    for d in shape:
        total *= d
    if src.ndim == 0 or src.size == 1:
        val = float(src.reshape(-1)[0]) if src.size else 0.0
        return ("scalar", np.float32(val))
    if tuple(src.shape) == shape:
        return ("direct", np.ascontiguousarray(src).reshape(-1))
    # 2D / 末尾维标量：src shape=(rows,1) 或 (rows,)，广播到 (rows,width)
    if len(shape) >= 2 and shape[-1] > 0:
        w = int(shape[-1])
        if tuple(src.shape) == shape[:-1] + (1,) or tuple(src.shape) == shape[:-1]:
            arr = np.ascontiguousarray(src).reshape(-1)
            return ("rows", arr, w, int(arr.size))
    # NCHW 逐通道参数：src=(1,C,1,1)/(C,1,1)/(C,)/(1,C) 广播到 (N,C,H,W)
    if len(shape) == 4:
        _n, c, h, w = shape
        if (src.size == c and src.shape in (
                (1, c, 1, 1), (c, 1, 1), (c,), (1, c))):
            return ("channel", np.ascontiguousarray(src).reshape(-1),
                    int(h) * int(w), int(c))
    # 其他广播形态回退：完整物化（罕见路径，保持通用语义）
    try:
        bc = np.broadcast_to(src, shape)
    except ValueError as exc:
        raise UnsupportedOpError(
            f"广播形状不支持：{src.shape} -> {shape}") from exc
    return ("direct", np.ascontiguousarray(bc).reshape(-1))


def _fill_bcast_chunk(dst: np.ndarray, plan: tuple, start: int, count: int):
    """把广播源在扁平区间 [start, start+count) 的值填入 dst[:count]。"""
    if count <= 0:
        return
    kind = plan[0]
    if kind == "scalar":
        val = plan[1]
        if count >= 65536:
            try:
                import torch
                torch.from_numpy(dst[:count]).fill_(float(val))
                return
            except Exception:
                pass
        dst[:count] = val
        return
    if kind == "direct":
        if count >= 65536:
            _fast_copy(dst[:count], plan[1][start:start + count])
        else:
            dst[:count] = plan[1][start:start + count]
        return
    if kind == "rows":
        arr, width, nrows = plan[1], plan[2], plan[3]
        if width >= 256:
            pos = 0
            idx = start
            end_all = start + count
            while pos < count:
                r = (idx // width) % nrows
                nxt = min(end_all, ((idx // width) + 1) * width)
                seg = nxt - idx
                if seg >= 65536:
                    try:
                        import torch
                        torch.from_numpy(dst[pos:pos + seg]).fill_(float(arr[r]))
                    except Exception:
                        dst[pos:pos + seg] = arr[r]
                else:
                    dst[pos:pos + seg] = arr[r]
                pos += seg
                idx = nxt
        else:
            idx = np.arange(start, start + count, dtype=np.int64)
            dst[:count] = arr[(idx // width) % nrows]
        return
    if kind == "channel":
        arr, spatial, channels = plan[1], plan[2], plan[3]
        if spatial >= 256:
            pos = 0
            idx = start
            end_all = start + count
            while pos < count:
                ch = (idx // spatial) % channels
                nxt = min(end_all, ((idx // spatial) + 1) * spatial)
                seg = nxt - idx
                if seg >= 65536:
                    try:
                        import torch
                        torch.from_numpy(dst[pos:pos + seg]).fill_(float(arr[ch]))
                    except Exception:
                        dst[pos:pos + seg] = arr[ch]
                else:
                    dst[pos:pos + seg] = arr[ch]
                pos += seg
                idx = nxt
        else:
            idx = np.arange(start, start + count, dtype=np.int64)
            dst[:count] = arr[(idx // spatial) % channels]
        return
    raise ZeroRuntimeError(f"未知广播计划：{kind}")


def _f32(x) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    # np.ascontiguousarray 会把 0-D 标量抬成 shape=(1,)，归约标量必须保留 0-D
    if arr.ndim == 0 or arr.flags["C_CONTIGUOUS"]:
        return arr
    return _fast_ascontiguous(arr)


def _norm_axis(axis, ndim: int) -> int:
    try:
        a = int(axis)
    except (TypeError, ValueError) as exc:
        raise UnsupportedOpError(f"axis 不是单个整数：{axis!r}") from exc
    if a < -ndim or a >= ndim:
        raise UnsupportedOpError(f"axis={a} 超出输入维度 ndim={ndim}")
    return a % ndim


def _is_pow2_scale(s: float) -> bool:
    """判断标量缩放是否为普通范围内的 2 的幂（乘法仅改指数、逐位无舍入）。"""
    s = float(s)
    if not math.isfinite(s) or s == 0.0:
        return False
    m, e = math.frexp(abs(s))
    return abs(m - 0.5) <= 1e-12 and -20 <= e <= 20


def _as_int_list(v) -> list[int]:
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    arr = np.asarray(v)
    if arr.ndim == 0:
        return [int(arr)]
    return [int(x) for x in arr.reshape(-1).tolist()]


def _as_indices(v) -> np.ndarray:
    arr = np.asarray(v)
    if arr.dtype.kind in "iub":
        return arr.astype(np.int64)
    return np.rint(arr.astype(np.float64)).astype(np.int64)


def _resolve_axes(raw, ndim: int) -> list[int]:
    if raw is None:
        return list(range(ndim))
    vals = _as_int_list(raw)
    if not vals:
        return list(range(ndim))
    out = []
    for v in vals:
        a = int(v)
        if a < 0:
            a += ndim
        if a < 0 or a >= ndim:
            raise UnsupportedOpError(f"axes={vals} 超出输入维度 ndim={ndim}")
        if a not in out:
            out.append(a)
    return sorted(out)
"""Level Zero 运行时：直接加载 blob 在 NPU 上执行。

只依赖 ze_loader.dll 和 UMD 的 ZE_extension_graph DDI 表。
不经过 openvino.dll / ov::Core / NPU plugin。

用法：
    rt = Runtime()
    g = rt.load(blob)
    print(g.inputs, g.outputs)
    out = g.run({"x": np.zeros((1,64,512), np.float16)})
"""

from __future__ import annotations

import ctypes
import os
import time
from ctypes import (POINTER, c_char, c_char_p, c_float, c_size_t, c_uint8,
                    c_uint16, c_uint32, c_uint64, c_void_p, byref)
from dataclasses import dataclass

import numpy as np

from .targets import (NpuTarget, _DeviceProperties, parse_target,
                      resolve_target, target_by_device_id)

ZE_RESULT = {
    0: "SUCCESS", 0x1: "NOT_READY", 0x2: "ERROR_DEVICE_LOST",
    0x78000001: "ERROR_UNINITIALIZED", 0x78000002: "ERROR_UNSUPPORTED_VERSION",
    0x78000003: "ERROR_UNSUPPORTED_FEATURE", 0x78000004: "ERROR_INVALID_ARGUMENT",
    0x78000005: "ERROR_INVALID_NULL_HANDLE", 0x78000007: "ERROR_INVALID_SIZE",
    0x7FFFFFFE: "ERROR_UNKNOWN",
}


def result_name(code: int) -> str:
    return ZE_RESULT.get(code & 0xFFFFFFFF, hex(code & 0xFFFFFFFF))


def _feed_copy(dst: np.ndarray, src: np.ndarray) -> None:
    """Graph feed 拷贝：大块同 dtype 走 torch 并行 copy_ 写入 USM，小/异常回退 numpy。"""
    if (src.nbytes >= 1048576 and src.dtype == dst.dtype
            and src.flags.writeable and dst.flags.writeable):
        try:
            import torch
            torch.from_numpy(dst).copy_(torch.from_numpy(src))
            return
        except Exception:  # noqa: BLE001 - torch 缺省/不可转视图时回退 numpy
            pass
    dst[...] = src


class ZeroError(RuntimeError):
    def __init__(self, where: str, code: int):
        super().__init__(f"{where} failed: {result_name(code)}")
        self.code = code


class ZeroAbiError(RuntimeError):
    """Level Zero graph 扩展 ABI 与本运行时所需槽位不兼容。"""

    def __init__(self, message: str, report: dict | None = None):
        super().__init__(message)
        self.report = report or {}


# ---------------------------------------------------------------- 结构


class _ContextDesc(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("flags", c_uint32)]


class _CommandQueueDesc(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("ordinal", c_uint32),
                ("index", c_uint32), ("flags", c_uint32), ("mode", c_uint32),
                ("priority", c_uint32)]


class _CommandListDesc(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p),
                ("commandQueueGroupOrdinal", c_uint32), ("flags", c_uint32)]


class _GraphDesc(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("format", c_uint32),
                ("inputSize", c_size_t), ("pInput", c_void_p),
                ("pBuildFlags", c_char_p)]


class _GraphProps(ctypes.Structure):
    """ze_graph_properties_t（graph ext 1.0–1.7，stype=0x3）。"""
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p),
                ("numGraphArgs", c_uint32)]


class _GraphProps2(ctypes.Structure):
    """ze_graph_properties_2_t（graph ext 1.8+，stype=0x10）。"""
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p),
                ("numGraphArgs", c_uint32), ("initStageRequired", c_uint32)]


class _DeviceGraphProps(ctypes.Structure):
    """ze_device_graph_properties_t（graph ext 1.0+，stype=0x1）。"""
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p),
                ("graphExtensionVersion", c_uint32),
                ("compilerVersionMajor", c_uint16), ("compilerVersionMinor", c_uint16),
                ("graphFormatsSupported", c_uint32),
                ("maxOVOpsetVersionSupported", c_uint32)]


class _GraphArgProps(ctypes.Structure):
    """ze_graph_argument_properties_t（ext 1.0，stype=0x4）。"""
    _fields_ = [
        ("stype", c_uint32), ("pNext", c_void_p),
        ("name", c_char * 256), ("type", c_uint32),
        ("dims", c_uint32 * 5),
        ("networkPrecision", c_uint32), ("networkLayout", c_uint32),
        ("devicePrecision", c_uint32), ("deviceLayout", c_uint32),
    ]


class _GraphArgProps2(ctypes.Structure):
    """ze_graph_argument_properties_2_t（ext 1.1，stype=0xC）。"""
    _fields_ = [
        ("stype", c_uint32), ("pNext", c_void_p),
        ("name", c_char * 256), ("type", c_uint32),
        ("dims", c_uint32 * 5),
        ("networkPrecision", c_uint32), ("networkLayout", c_uint32),
        ("devicePrecision", c_uint32), ("deviceLayout", c_uint32),
        ("quantReverseScale", c_float), ("quantZeroPoint", c_uint8),
    ]


class _GraphArgProps3(ctypes.Structure):
    """ze_graph_argument_properties_3_t（ext 1.2+，stype=0xD）。"""
    _fields_ = [
        ("stype", c_uint32), ("pNext", c_void_p),
        ("name", c_char * 256), ("type", c_uint32),
        ("dims", c_uint32 * 5),
        ("networkPrecision", c_uint32), ("networkLayout", c_uint32),
        ("devicePrecision", c_uint32), ("deviceLayout", c_uint32),
        ("quantReverseScale", c_float), ("quantZeroPoint", c_uint8),
        ("dims_count", c_uint32),
        ("debug_friendly_name", c_char * 256),
        ("associated_tensor_names", (c_char * 256) * 32),
        ("associated_tensor_names_count", c_uint32),
    ]


class _DriverExtProps(ctypes.Structure):
    _fields_ = [("name", c_char * 256), ("version", c_uint32)]


class _HostMemAllocDesc(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("flags", c_uint32)]


# ---------------------------------------------------------------- 枚举

PRECISION = {0x00: "UNKNOWN", 0x0F: "FP64", 0x01: "FP32", 0x02: "FP16",
             0x13: "FP8_E4M3", 0x14: "FP8_E5M2", 0x09: "BF16",
             0x10: "U64", 0x0A: "U32", 0x03: "U16", 0x04: "U8", 0x0B: "U4",
             0x11: "I64", 0x05: "I32", 0x06: "I16", 0x07: "I8", 0x0C: "I4",
             0x08: "BIN", 0x0D: "DYNAMIC", 0x0E: "BOOL", 0x12: "NF4"}

NPU_DTYPE = {0x02: np.float16, 0x01: np.float32, 0x09: np.float16,
             0x04: np.uint8, 0x07: np.int8, 0x03: np.uint16, 0x06: np.int16,
             0x0A: np.uint32, 0x05: np.int32}

LAYOUT_NAME = {0x00: "ANY", 0x01: "NCHW", 0x02: "NHWC", 0x03: "NCDHW",
               0x04: "NDHWC", 0x40: "OIHW", 0x60: "C", 0x80: "CHW",
               0xC0: "HW", 0xC1: "NC", 0xC2: "CN", 0xC8: "BLOCKED"}

STYPE_GRAPH_DESC = 0x2
STYPE_GRAPH_PROPS_2 = 0x10
STYPE_ARG_PROPS_3 = 0xD
STYPE_CONTEXT_DESC = 0xD
STYPE_CMD_QUEUE_DESC = 0xE
STYPE_CMD_LIST_DESC = 0xF
STYPE_HOST_MEM_ALLOC = 0x16
FORMAT_NATIVE = 0x1

# ze_graph_dditable_ext_t 字段序号（append-only；跨代只需保证用到的槽位非空）
DDI_SLOT_NAMES = {
    0: "GraphCreate",
    1: "GraphDestroy",
    2: "GraphGetProperties",
    4: "GraphSetArgumentValue",
    6: "CommandListAppendGraphExecute",
    11: "GraphGetArgumentProperties3",
    21: "GraphGetProperties2",
    22: "GraphInitialize",
}
# 实际链路必需槽位；GraphInitialize 仅在 initStageRequired==2 时必需
DDI_REQUIRED_SLOTS = (0, 1, 4, 6, 11, 21)
DDI_OPTIONAL_SLOTS = (22,)

IDX_CREATE = 0
IDX_DESTROY = 1
IDX_GET_PROPERTIES = 2
IDX_SET_ARG = 4
IDX_APPEND_EXEC = 6
IDX_GET_ARG_PROPS3 = 11
IDX_GET_PROPERTIES2 = 21
IDX_GRAPH_INITIALIZE = 22

ARG_TYPE_INPUT = 0
ARG_TYPE_OUTPUT = 1


@dataclass
class ArgInfo:
    index: int
    name: str
    is_input: bool
    shape: tuple[int, ...]
    precision: str
    dtype: np.dtype
    layout: str
    nbytes: int


class Tensor:
    """Level Zero host 内存 + numpy 视图。"""

    def __init__(self, runtime: "Runtime", shape, dtype):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape)) * self.dtype.itemsize or self.dtype.itemsize
        desc = _HostMemAllocDesc(stype=STYPE_HOST_MEM_ALLOC, pNext=None, flags=0)
        p = c_void_p()
        st = runtime.zeMemAllocHost(runtime.context, byref(desc), self.nbytes, 64, byref(p))
        if st != 0:
            raise ZeroError("zeMemAllocHost", st)
        self.ptr = p
        self._raw = (c_uint8 * self.nbytes).from_address(p.value)
        self.array = np.frombuffer(self._raw, dtype=self.dtype).reshape(self.shape)
        # Z12-3：Graph.run feed 热路径惰性缓存的 torch 目标视图（释放前清空）。
        self._pt_view = None

    def free(self, runtime: "Runtime"):
        self._pt_view = None
        if self.ptr:
            runtime.zeMemFree(runtime.context, self.ptr)
            self.ptr = None


class Graph:
    def __init__(self, runtime: "Runtime", blob: bytes, init=True, _preallocated=False,
                 bindings: dict[str, int] | None = None):
        self.rt = runtime
        # 只保留 _blob_buf 一份拷贝；原 blob bytes 在 caller del 后释放（模板 24 段约省 5GB 驻留）
        self._blob_bytes = None
        if _preallocated:
            self._blob_buf = blob
        else:
            self._blob_buf = (c_uint8 * len(blob)).from_buffer_copy(blob)
        self.handle = c_void_p()
        self.args: list[ArgInfo] = []
        self._tensors: dict[int, Tensor] = {}
        self._bindings = dict(bindings) if bindings else {}
        self._cmdlist = None
        self._queue = None
        self._exec_cl = None
        self._no_reuse_cl = None
        self._prof = {} if os.environ.get("NPUX_PROFILE") else None

        # 用 addressof 而不是 ctypes.cast(..., c_void_p)：cast 会在 _blob_buf 上挂
        # _objects={ptr:self} 自引用环，导致几百 MB 的 blob 缓冲必须等循环 GC 才释放。
        desc = _GraphDesc(stype=STYPE_GRAPH_DESC, pNext=None, format=FORMAT_NATIVE,
                          inputSize=len(blob), pInput=ctypes.addressof(self._blob_buf),
                          pBuildFlags=None)
        t = time.perf_counter()
        st = runtime._create(runtime.context, runtime.device, byref(desc), byref(self.handle))
        self.load_ms = (time.perf_counter() - t) * 1000
        if st != 0:
            raise ZeroError("zeGraphCreate", st)
        # 暂保留 blob buffer：此前在 zeGraphCreate 后立即释放会导致完整 24 段常驻跑出
        # DEVICE_LOST(0x70000001)，单段微测未复现，先恢复常驻保证稳定。

        self._discover()
        if init:
            self.initialize()

    def _discover(self):
        num_args, init_stage = self.rt._query_graph_props(self.handle)
        self.init_stage = init_stage

        for i in range(num_args):
            ap = self.rt._query_arg_props(self.handle, i)
            self.args.append(ArgInfo(
                index=i,
                name=ap["name"],
                is_input=ap["is_input"],
                shape=ap["shape"],
                precision=PRECISION.get(ap["precision_code"], hex(ap["precision_code"])),
                dtype=np.dtype(NPU_DTYPE.get(ap["precision_code"], np.float16)),
                layout=LAYOUT_NAME.get(ap["layout_code"], hex(ap["layout_code"])),
                nbytes=int(np.prod(ap["shape"])) * np.dtype(
                    NPU_DTYPE.get(ap["precision_code"], np.float16)).itemsize,
            ))

        # 预分配所有 IO 槽位
        for a in self.args:
            if a.is_input and a.name in self._bindings:
                # 外部指针绑定（如共享原始权重 DRAM 池）：不复制、不分配，图直接读写该地址
                st = self.rt._setarg(self.handle, a.index,
                                     c_void_p(int(self._bindings[a.name])))
                if st != 0:
                    raise ZeroError(f"zeGraphSetArgumentValue(arg {a.index} bound)", st)
                continue
            t = Tensor(self.rt, a.shape, a.dtype)
            st = self.rt._setarg(self.handle, a.index, t.ptr)
            if st != 0:
                raise ZeroError(f"zeGraphSetArgumentValue(arg {a.index})", st)
            self._tensors[a.index] = t
        self._input_args = [a for a in self.args if a.is_input]
        self._output_args = [a for a in self.args if not a.is_input]
        self._input_by_name = {a.name: a for a in self._input_args}
        # Z12-3：按输入名缓存 (arg, Tensor, array) 元组，feed 循环免去每次
        # _tensors.get/dict 查找；外部绑定指针的输入 Tensor=None。
        self._input_fast = {
            a.name: (a, self._tensors.get(a.index),
                     None if self._tensors.get(a.index) is None
                     else self._tensors[a.index].array)
            for a in self._input_args}
        # Z14-1：执行期内声明为静态的输入源（权重/偏置/零缓冲）在目标端口
        # 已是同一源视图时跳过一次重复 host→USM 拷贝；按会话身份隔离，
        # 非静态输入与跨 execute 会话永远照常重拷，语义不变。
        self._static_feed_cache = {}
        self._static_feed_hits = 0
        self._static_feed_bytes = 0

    @property
    def inputs(self) -> list[ArgInfo]:
        return list(self._input_args)

    @property
    def outputs(self) -> list[ArgInfo]:
        return list(self._output_args)

    def input_array(self, name: str) -> np.ndarray:
        """返回输入端口的 USM numpy 视图（供调用方直接填入数据后以 prefilled 执行）。

        外部指针绑定的输入没有 host 侧 Tensor，访问时抛 ValueError。
        """
        entry = self._input_fast.get(name)
        if entry is None:
            raise KeyError(f"graph 没有输入端口 {name!r}")
        _a, tt, arr = entry
        if tt is None or arr is None:
            raise ValueError(f"input '{name}' 绑定外部指针，不能直接写 host 缓冲")
        return arr

    def output_pointer(self, name: str | None = None) -> int:
        """返回输出张量 USM 基址（供同队列后续图作为外部绑定输入，零拷贝接力）。"""
        if name is None:
            a = self._output_args[0] if self._output_args else None
        else:
            a = next((x for x in self._output_args if x.name == name), None)
        if a is None:
            raise KeyError(f"graph 没有输出端口 {name!r}")
        t = self._tensors.get(a.index)
        if t is None or not t.ptr:
            return 0
        return int(t.ptr.value)

    def initialize(self):
        if self.init_stage == 2:
            if not self.rt._init:
                raise ZeroAbiError(
                    "该设备 graph initStageRequired=2，但 ZE_extension_graph DDI 表缺少 "
                    f"GraphInitialize(slot {IDX_GRAPH_INITIALIZE})；"
                    f"graph 扩展 {self.rt.graph_ext_version_text} / token {self.rt.ddi_token}")
            st = self.rt._init(self.handle)
            if st != 0:
                raise ZeroError("zeGraphInitialize", st)

    def _ensure_pipeline(self):
        if self._queue:
            return
        # Z4-34：所有零编译内核图共享 Runtime 的单条命令队列。此前每加载一个
        # 内核图就 zeCommandQueueCreate 一条队列，1024px 原生解码所需内核种
        # 类超过驱动队列上限时在第 N 个内核上 0x70000002 失败；执行都是同步
        # 提交/等待，共享单队列语义不变，也减少驱动队列资源占用。
        self._queue = self.rt.get_command_queue()
        self._owns_queue = False

        ldesc = _CommandListDesc(stype=STYPE_CMD_LIST_DESC, pNext=None,
                                 commandQueueGroupOrdinal=0, flags=0)
        cl = c_void_p()
        st = self.rt.zeCommandListCreate(self.rt.context, self.rt.device, byref(ldesc), byref(cl))
        if st != 0:
            raise ZeroError("zeCommandListCreate", st)
        self._cmdlist = cl

    def _lap(self, key: str, t: float) -> float:
        if self._prof is not None:
            self._prof[key] = self._prof.get(key, 0.0) + (time.perf_counter() - t) * 1e3
        return time.perf_counter()

    def profile(self, reset: bool = True) -> dict:
        """返回各阶段累计毫秒（需 NPUX_PROFILE=1 打开采集）。"""
        d = dict(self._prof or {})
        if reset and self._prof is not None:
            self._prof.clear()
        return d

    def _exec_list(self):
        """录一次 zeCommandListAppendGraphExecute，之后重复提交同一已关闭列表。

        Level Zero 允许重复提交 closed list；驱动侧省掉每次 run 的
        create/append/close 开销。若遇到驱动异常，NPUX_NO_REUSE_CL=1 回退。
        """
        # Z13-2：环境开关首次解析后缓存在实例上，避免每次 Graph.run 重复查
        # os.environ（31k 次/前向）；新建 Graph 仍可独立切换开关。
        if self._no_reuse_cl is None:
            self._no_reuse_cl = bool(os.environ.get("NPUX_NO_REUSE_CL"))
        if self._no_reuse_cl:
            return None
        if self._exec_cl is not None:
            return self._exec_cl
        ldesc = _CommandListDesc(stype=STYPE_CMD_LIST_DESC, pNext=None,
                                 commandQueueGroupOrdinal=0, flags=0)
        cl = c_void_p()
        st = self.rt.zeCommandListCreate(self.rt.context, self.rt.device, byref(ldesc), byref(cl))
        if st != 0:
            raise ZeroError("zeCommandListCreate", st)
        st = self.rt._append_exec(cl, self.handle, None, None, 0, None)
        if st != 0:
            self.rt.zeCommandListDestroy(cl)
            raise ZeroError("zeCommandListAppendGraphExecute", st)
        self.rt.zeCommandListClose(cl)
        self._exec_cl = cl
        return cl

    def run(self, feeds: dict[str, np.ndarray], timeout_ns: int = 10_000_000_000,
            copy: bool = True, *, static_feeds=None,
            feed_session=None,
            prefilled=None) -> dict[str, np.ndarray]:
        """执行图并等待完成。

        prefilled：调用方已直接写入这些输入端口的 USM 缓冲（通过 input_array
        获取），本次跳过 host→USM 拷贝；仍会校验端口存在并作废旧静态缓存。
        """
        self._ensure_pipeline()
        prof = self._prof is not None
        t = time.perf_counter() if prof else 0.0

        ifast = self._input_fast
        if prefilled:
            for name in prefilled:
                entry = ifast.get(name)
                if entry is None:
                    raise KeyError(f"unknown input '{name}', expected one of {list(self._input_by_name)}")
                if entry[1] is None:
                    raise ValueError(f"input '{name}' is bound to an external pointer and cannot be prefilled")
                if name in feeds:
                    raise ValueError(f"input '{name}' 同时出现在 feeds 与 prefilled 中")
                self._static_feed_cache.pop(name, None)
        for name, data in feeds.items():
            entry = ifast.get(name)
            if entry is None:
                raise KeyError(f"unknown input '{name}', expected one of {list(self._input_by_name)}")
            _a, tt, dst = entry
            if prof:
                t = self._lap("feed", t)
            if tt is None:
                raise ValueError(f"input '{name}' is bound to an external pointer and cannot be fed")
            src = data if isinstance(data, np.ndarray) else np.asarray(data)
            if src.shape != tt.shape:
                src = np.reshape(src, tt.shape)
            skey = None
            if (static_feeds is not None and feed_session is not None
                    and name in static_feeds):
                skey = (int(src.__array_interface__["data"][0]),
                        tuple(src.shape), tuple(src.strides),
                        src.dtype.str, int(src.nbytes))
                rec = self._static_feed_cache.get(name)
                if (rec is not None and rec[0] is feed_session
                        and rec[1] == skey):
                    self._static_feed_hits += 1
                    self._static_feed_bytes += src.nbytes
                    continue
            else:
                # Z14-1 修正：本端口即将被非静态源覆盖，必须作废旧缓存的
                # “端口仍等于旧源”假设，避免后续静态调用误跳过拷贝读到脏数据。
                self._static_feed_cache.pop(name, None)
            # Z12-3 / Z13-1：大块同 dtype 源直接复用缓存的 USM 目标 torch 视图；
            # 线性层 bias/残差常是 np.broadcast_to 生成的只读视图，临时解除该
            # 视图的只读标志（不写源数据，仅让 torch.from_numpy 接受）后同样走
            # torch 并行 copy_；真正无法解除的只读源/小数组/跨 dtype 回退 numpy。
            if (src.nbytes >= 1048576 and src.dtype == dst.dtype
                    and dst.flags.writeable):
                try:
                    import torch
                    src_use = src
                    if not src.flags.writeable:
                        try:
                            # 在浅视图上解除只读（不改调用方数组标志）；广播视图
                            # 共享可写 base 时允许，真只读源异常后走 numpy 回退。
                            src_use = src.view()
                            src_use.setflags(write=True)
                        except Exception:  # noqa: BLE001
                            src_use = None
                    if src_use is not None:
                        pt_dst = tt._pt_view
                        if pt_dst is None:
                            pt_dst = torch.from_numpy(dst)
                            tt._pt_view = pt_dst
                        pt_dst.copy_(torch.from_numpy(src_use))
                        if skey is not None:
                            # 保留源数组引用，防止临时视图释放后数据地址被复用造成误命中。
                            self._static_feed_cache[name] = (feed_session, skey, src)
                        continue
                except Exception:  # noqa: BLE001
                    pass
            dst[...] = src
            if skey is not None:
                self._static_feed_cache[name] = (feed_session, skey, src)
        if prof:
            t = self._lap("feed", t)

        cl = self._exec_list()
        if prof:
            t = self._lap("list", t)
        if cl is None:
            ldesc = _CommandListDesc(stype=STYPE_CMD_LIST_DESC, pNext=None,
                                     commandQueueGroupOrdinal=0, flags=0)
            cl = c_void_p()
            st = self.rt.zeCommandListCreate(self.rt.context, self.rt.device, byref(ldesc), byref(cl))
            if st != 0:
                raise ZeroError("zeCommandListCreate", st)
            try:
                st = self.rt._append_exec(cl, self.handle, None, None, 0, None)
                if st != 0:
                    raise ZeroError("zeCommandListAppendGraphExecute", st)
                self.rt.zeCommandListClose(cl)
                if prof:
                    t = self._lap("list", t)
                st = self.rt.zeCommandQueueExecuteCommandLists(self._queue, 1, byref(cl), None)
                if st != 0:
                    raise ZeroError("zeCommandQueueExecuteCommandLists", st)
                if prof:
                    t = self._lap("submit", t)
                st = self.rt.zeCommandQueueSynchronize(self._queue, timeout_ns)
                if st != 0:
                    raise ZeroError("zeCommandQueueSynchronize", st)
            finally:
                self.rt.zeCommandListDestroy(cl)
        else:
            st = self.rt.zeCommandQueueExecuteCommandLists(self._queue, 1, byref(cl), None)
            if st != 0:
                raise ZeroError("zeCommandQueueExecuteCommandLists", st)
            if prof:
                t = self._lap("submit", t)
            st = self.rt.zeCommandQueueSynchronize(self._queue, timeout_ns)
            if st != 0:
                raise ZeroError("zeCommandQueueSynchronize", st)
        if prof:
            t = self._lap("sync", t)

        out = {a.name: (self._tensors[a.index].array.copy() if copy
                        else self._tensors[a.index].array) for a in self._output_args}
        if prof:
            self._lap("output", t)
        return out

    def close(self):
        for t in self._tensors.values():
            t.free(self.rt)
        self._tensors.clear()
        self._input_fast = {}
        if self._exec_cl:
            self.rt.zeCommandListDestroy(self._exec_cl)
            self._exec_cl = None
        if self._cmdlist:
            self.rt.zeCommandListDestroy(self._cmdlist)
            self._cmdlist = None
        if self._queue and getattr(self, "_owns_queue", True):
            self.rt.zeCommandQueueDestroy(self._queue)
        self._queue = None
        if self.handle and self.handle.value:
            self.rt._destroy(self.handle)
            self.handle = c_void_p()
        # 图销毁后显式放掉 blob 拷贝，避免 ctypes 数组残留拖住内存（懒加载每步复用）
        self._blob_buf = None
        self._blob_bytes = None


def _max_slot_for_graph_version(version: tuple[int, int] | None) -> int:
    """按 graph 扩展版本号给出 append-only DDI 表的最大已知槽位（见 ze_graph_ext.h）。"""
    if version is None:
        return 22
    if version >= (1, 8):
        return 22
    if version >= (1, 7):
        return 20
    if version >= (1, 6):
        return 19
    if version >= (1, 5):
        return 18
    if version >= (1, 4):
        return 15
    if version >= (1, 3):
        return 14
    if version >= (1, 2):
        return 11
    if version >= (1, 1):
        return 10
    return 8


class Runtime:
    """Level Zero NPU 运行时。

    ``target`` 可传平台号 / NpuTarget / PCI device id；缺省按
    ``NPUX_NPU_TARGET`` → 本机枚举到的已知 NPU device id → 首个 NPU 设备 选择。
    运行时会按驱动实际 graph 扩展版本自动选择 ABI 档位：
      * graph 1.8+：``GraphGetProperties2`` + ``GraphInitialize``（3720 等新驱动）
      * graph 1.2–1.7：旧 ``GraphGetProperties`` + ``GraphGetArgumentProperties3``（旧驱动回退）
      * graph 1.1 / 1.0：再退到 ``GraphGetArgumentProperties2`` / ``GraphGetArgumentProperties``
    """

    def __init__(self, target=None):
        self._shared_queue = None
        ze = ctypes.CDLL("ze_loader.dll")
        self._ze = ze

        def b(name, args):
            f = getattr(ze, name)
            f.argtypes = args
            f.restype = c_uint32
            return f

        self._zeDriverGet = b("zeDriverGet", [POINTER(c_uint32), POINTER(c_void_p)])
        self._zeDriverExtProps = b("zeDriverGetExtensionProperties",
                                   [c_void_p, POINTER(c_uint32), POINTER(_DriverExtProps)])
        self._zeDeviceGet = b("zeDeviceGet", [c_void_p, POINTER(c_uint32), POINTER(c_void_p)])
        self._zeDeviceGetProperties = b("zeDeviceGetProperties",
                                        [c_void_p, POINTER(_DeviceProperties)])
        self._zeContextCreate = b("zeContextCreate",
                                  [c_void_p, POINTER(_ContextDesc), POINTER(c_void_p)])
        self._zeDriverExtFunc = b("zeDriverGetExtensionFunctionAddress",
                                  [c_void_p, c_char_p, POINTER(c_void_p)])
        self.zeMemAllocHost = b("zeMemAllocHost",
                                [c_void_p, POINTER(_HostMemAllocDesc), c_size_t, c_size_t,
                                 POINTER(c_void_p)])
        self.zeMemFree = b("zeMemFree", [c_void_p, c_void_p])
        self.zeCommandQueueCreate = b("zeCommandQueueCreate",
                                      [c_void_p, c_void_p, POINTER(_CommandQueueDesc),
                                       POINTER(c_void_p)])
        self.zeCommandQueueDestroy = b("zeCommandQueueDestroy", [c_void_p])
        self.zeCommandQueueExecuteCommandLists = b("zeCommandQueueExecuteCommandLists",
                                                   [c_void_p, c_uint32, POINTER(c_void_p), c_void_p])
        self.zeCommandQueueSynchronize = b("zeCommandQueueSynchronize", [c_void_p, c_uint64])
        self.zeCommandListCreate = b("zeCommandListCreate",
                                     [c_void_p, c_void_p, POINTER(_CommandListDesc),
                                      POINTER(c_void_p)])
        self.zeCommandListClose = b("zeCommandListClose", [c_void_p])
        self.zeCommandListDestroy = b("zeCommandListDestroy", [c_void_p])

        st = b("zeInit", [c_uint32])(0)
        if st != 0:
            raise ZeroError("zeInit", st)

        (self.driver, self.extensions,
         self.driver_ext_versions) = self._find_npu_driver()
        if not self.driver:
            raise RuntimeError("没有找到带 ZE_extension_graph 的 NPU 驱动")

        n = c_uint32(0)
        self._zeDeviceGet(self.driver, byref(n), None)
        devs = (c_void_p * n.value)()
        self._zeDeviceGet(self.driver, byref(n), devs)
        if not n.value:
            raise RuntimeError("NPU 驱动下没有设备")

        infos = []
        for dev in devs:
            props = _DeviceProperties()
            props.stype = 0x3  # ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES
            st = self._zeDeviceGetProperties(dev, byref(props))
            if st == 0:
                infos.append({
                    "handle": dev,
                    "device_id": int(props.deviceId),
                    "name": bytes(props.name).split(b"\0")[0].decode(errors="replace"),
                })
            else:
                infos.append({"handle": dev, "device_id": None, "name": ""})

        requested = parse_target(target) if target is not None else None
        if requested is None:
            env = os.environ.get("NPUX_NPU_TARGET", "").strip()
            if env:
                requested = parse_target(env)

        if requested is not None:
            matches = [i for i in infos if i["device_id"] in requested.device_ids]
            if not matches:
                seen = ", ".join(
                    f"0x{i['device_id']:04x}" if i["device_id"] is not None else "unknown"
                    for i in infos)
                raise RuntimeError(
                    f"目标 NPU {requested.platform}（{requested.name}，device id "
                    f"{', '.join(hex(d) for d in requested.device_ids)}）不在本机 NPU 设备列表中："
                    f"[{seen}]。请检查设备或 NPUX_NPU_TARGET。")
            chosen = matches[0]
            self.target = requested
        else:
            detected = None
            chosen = None
            for i in infos:
                t = target_by_device_id(i["device_id"]) if i["device_id"] is not None else None
                if t is not None:
                    detected, chosen = t, i
                    break
            if chosen is None:
                chosen = infos[0]
                detected = (target_by_device_id(chosen["device_id"])
                            if chosen["device_id"] is not None else None)
            self.target = detected

        self.devices = infos
        self.device_index = infos.index(chosen)
        self.device = chosen["handle"]
        self.device_id = chosen["device_id"]
        self.device_name = chosen["name"]

        ctx = c_void_p()
        cdesc = _ContextDesc(stype=STYPE_CONTEXT_DESC, pNext=None, flags=0)
        st = self._zeContextCreate(self.driver, byref(cdesc), byref(ctx))
        if st != 0:
            raise ZeroError("zeContextCreate", st)
        self.context = ctx

        self._load_graph_ddi()

    def get_command_queue(self):
        """返回 Runtime 级共享命令队列（懒创建，所有内核图复用）。"""
        q = getattr(self, "_shared_queue", None)
        if q is not None:
            return q
        qdesc = _CommandQueueDesc(stype=STYPE_CMD_QUEUE_DESC, pNext=None, ordinal=0,
                                  index=0, flags=0, mode=0, priority=0)
        q = c_void_p()
        st = self.zeCommandQueueCreate(self.context, self.device, byref(qdesc), byref(q))
        if st != 0:
            raise ZeroError("zeCommandQueueCreate", st)
        self._shared_queue = q
        return q

    # ------------------------------------------------------------ 驱动/设备
    def _find_npu_driver(self):
        n = c_uint32(0)
        self._zeDriverGet(byref(n), None)
        drivers = (c_void_p * n.value)()
        self._zeDriverGet(byref(n), drivers)
        for d in drivers:
            cn = c_uint32(0)
            if self._zeDriverExtProps(d, byref(cn), None) != 0 or not cn.value:
                continue
            arr = (_DriverExtProps * cn.value)()
            if self._zeDriverExtProps(d, byref(cn), arr) != 0:
                continue
            names = set()
            versions = {}
            for e in arr:
                name = bytes(e.name).split(b"\0")[0].decode(errors="replace")
                names.add(name)
                raw = int(e.version)
                versions[name] = (raw >> 16, raw & 0xFFFF)
            if any(nm == "ZE_extension_graph" or nm.startswith("ZE_extension_graph_")
                   for nm in names):
                return d, names, versions
        return None, set(), {}

    def _graph_version_from_extensions(self):
        vers = []
        for name, v in self.driver_ext_versions.items():
            if name == "ZE_extension_graph":
                vers.append(v if v != (0, 0) else (1, 0))
            elif name.startswith("ZE_extension_graph_"):
                tail = name[len("ZE_extension_graph_"):]
                parts = tail.split("_")
                if len(parts) == 2 and all(p.isdigit() for p in parts):
                    vers.append((int(parts[0]), int(parts[1])))
                elif v != (0, 0):
                    vers.append(v)
        return max(vers) if vers else None

    def _load_graph_ddi(self):
        table = c_void_p()
        env_tok = os.environ.get("NPUX_GRAPH_DDI_TOKEN", "").strip()
        tokens = []
        if env_tok:
            tokens.append(env_tok.encode())
        tokens += [b"ZE_extension_graph", b"ZE_extension_graph::"]
        # 某些 UMD 只按带版本号的名字暴露函数地址；从高版本往低版本试
        tokens += [f"ZE_extension_graph_1_{m}".encode() for m in range(22, -1, -1)]
        self.ddi_token = None
        for token in tokens:
            st = self._zeDriverExtFunc(self.driver, token, byref(table))
            if st == 0 and table.value:
                self.ddi_token = token.decode(errors="replace")
                break
        if not table.value:
            raise RuntimeError("拿不到 ZE_extension_graph 的 DDI 表")
        self._graph_ddi_table = table          # 供能力探测/诊断读取

        # 表 layout 是 append-only：先按槽位 8（v1.0 就有）读驱动真实版本
        entries = ctypes.cast(table.value, POINTER(c_void_p))
        P_DEVGP = ctypes.CFUNCTYPE(c_uint32, c_void_p, POINTER(_DeviceGraphProps))
        dev_props = {}
        version = self._graph_version_from_extensions()
        p_slot8 = entries[8]
        if p_slot8:
            dgp = _DeviceGraphProps(stype=0x1, pNext=None)
            st = P_DEVGP(p_slot8)(self.device, byref(dgp))
            if st == 0:
                raw = int(dgp.graphExtensionVersion)
                dev_props = {
                    "graph_extension_version": [raw >> 16, raw & 0xFFFF],
                    "compiler_version": [int(dgp.compilerVersionMajor),
                                         int(dgp.compilerVersionMinor)],
                    "max_opset": int(dgp.maxOVOpsetVersionSupported),
                }
                if raw:
                    dv = (raw >> 16, raw & 0xFFFF)
                    version = dv if version is None else max(version, dv)
        self.graph_ext_version = version
        self.device_graph_props = dev_props
        max_slot = _max_slot_for_graph_version(version)
        self.ddi_max_slot = max_slot

        def fn(idx, proto):
            if idx > max_slot:
                return None
            p = entries[idx]
            if not p:
                return None
            return proto(p)

        P_CREATE = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_void_p, POINTER(_GraphDesc), POINTER(c_void_p))
        P_DESTROY = ctypes.CFUNCTYPE(c_uint32, c_void_p)
        P_PROPS = ctypes.CFUNCTYPE(c_uint32, c_void_p, POINTER(_GraphProps))
        P_PROPS2 = ctypes.CFUNCTYPE(c_uint32, c_void_p, POINTER(_GraphProps2))
        P_ARG = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_uint32, POINTER(_GraphArgProps))
        P_ARG2 = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_uint32, POINTER(_GraphArgProps2))
        P_ARG3 = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_uint32, POINTER(_GraphArgProps3))
        P_SETARG = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_uint32, c_void_p)
        P_INIT = ctypes.CFUNCTYPE(c_uint32, c_void_p)
        P_EXEC = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_void_p, c_void_p, c_void_p,
                                  c_uint32, POINTER(c_void_p))

        self._create = fn(IDX_CREATE, P_CREATE)
        self._destroy = fn(IDX_DESTROY, P_DESTROY)
        self._getprops = fn(IDX_GET_PROPERTIES, P_PROPS)
        self._argprops = fn(3, P_ARG)
        self._argprops2 = fn(10, P_ARG2)
        self._argprops3 = fn(IDX_GET_ARG_PROPS3, P_ARG3)
        self._setarg = fn(IDX_SET_ARG, P_SETARG)
        self._getprops2 = fn(IDX_GET_PROPERTIES2, P_PROPS2)
        self._init = fn(IDX_GRAPH_INITIALIZE, P_INIT)
        self._append_exec = fn(IDX_APPEND_EXEC, P_EXEC)

        self.ddi_slots_present = {idx: bool(entries[idx]) for idx in range(max_slot + 1)}
        missing = []
        if not self._create:
            missing.append("GraphCreate(0)")
        if not self._destroy:
            missing.append("GraphDestroy(1)")
        if not self._setarg:
            missing.append("GraphSetArgumentValue(4)")
        if not self._append_exec:
            missing.append("CommandListAppendGraphExecute(6)")
        if not (self._getprops2 or self._getprops):
            missing.append("GraphGetProperties(2)/GraphGetProperties2(21)")
        if not (self._argprops3 or self._argprops2 or self._argprops):
            missing.append("GraphGetArgumentProperties(3/10/11)")
        self.ddi_missing_required = missing
        if missing:
            dev_txt = f"0x{self.device_id:04x}" if self.device_id is not None else "unknown"
            raise ZeroAbiError(
                "ZE_extension_graph DDI 不满足最小 ABI 要求，缺少:" + ", ".join(missing)
                + f"；graph 扩展版本={self.graph_ext_version_text}，token={self.ddi_token}，"
                + f"目标={self.target.platform if self.target else 'unknown'}，设备={dev_txt}",
                report=self.abi_report(),
            )

        if self._getprops2 and self._argprops3:
            self.abi_profile = "graph-1.8+"
        elif self._argprops3:
            self.abi_profile = "graph-1.2+"
        elif self._argprops2:
            self.abi_profile = "graph-1.1"
        else:
            self.abi_profile = "graph-1.0"

    @property
    def graph_ext_version_text(self) -> str:
        if self.graph_ext_version is None:
            return "unknown"
        return f"{self.graph_ext_version[0]}.{self.graph_ext_version[1]}"

    def abi_report(self) -> dict:
        return {
            "target": self.target.platform if self.target else None,
            "target_name": self.target.name if self.target else None,
            "device_id": f"0x{self.device_id:04x}" if self.device_id is not None else None,
            "device_name": self.device_name,
            "driver_graph_extensions": sorted(
                n for n in self.driver_ext_versions if n == "ZE_extension_graph"
                or n.startswith("ZE_extension_graph_")
            ),
            "graph_ext_version": list(self.graph_ext_version) if self.graph_ext_version else None,
            "graph_ext_version_text": self.graph_ext_version_text,
            "device_graph_props": getattr(self, "device_graph_props", {}),
            "ddi_token": getattr(self, "ddi_token", None),
            "abi_profile": getattr(self, "abi_profile", None),
            "ddi_slots_present": {DDI_SLOT_NAMES.get(k, f"slot_{k}"): v
                                  for k, v in getattr(self, "ddi_slots_present", {}).items()},
            "missing_required": list(getattr(self, "ddi_missing_required", [])),
        }

    # ------------------------------------------------------------ 图属性/参数属性（跨 ABI）
    def _query_graph_props(self, hgraph):
        if self._getprops2:
            p = _GraphProps2(stype=STYPE_GRAPH_PROPS_2, pNext=None,
                             numGraphArgs=0, initStageRequired=0)
            st = self._getprops2(hgraph, byref(p))
            if st == 0:
                return int(p.numGraphArgs), int(p.initStageRequired)
            if not self._getprops:
                raise ZeroError("zeGraphGetProperties2", st)
        if self._getprops:
            p = _GraphProps(stype=0x3, pNext=None, numGraphArgs=0)
            st = self._getprops(hgraph, byref(p))
            if st != 0:
                raise ZeroError("zeGraphGetProperties", st)
            return int(p.numGraphArgs), 0
        raise ZeroAbiError("无可用的 GraphGetProperties ABI")

    def _query_arg_props(self, hgraph, index: int):
        if self._argprops3:
            ap = _GraphArgProps3()
            ap.stype = STYPE_ARG_PROPS_3
            st = self._argprops3(hgraph, index, byref(ap))
            if st != 0:
                raise ZeroError(f"zeGraphGetArgumentProperties3(arg {index})", st)
            cnt = int(ap.dims_count)
            shape = tuple(int(ap.dims[k]) for k in range(min(cnt, 5))) if cnt else ()
            return {
                "name": bytes(ap.name).split(b"\0")[0].decode(errors="replace"),
                "is_input": ap.type == ARG_TYPE_INPUT,
                "shape": shape,
                "precision_code": int(ap.networkPrecision),
                "layout_code": int(ap.networkLayout),
            }
        if self._argprops2:
            ap = _GraphArgProps2()
            ap.stype = 0xC
            st = self._argprops2(hgraph, index, byref(ap))
            if st != 0:
                raise ZeroError(f"zeGraphGetArgumentProperties2(arg {index})", st)
            dims = [int(ap.dims[k]) for k in range(5)]
            while len(dims) > 1 and dims[-1] == 1:
                dims.pop()
            return {
                "name": bytes(ap.name).split(b"\0")[0].decode(errors="replace"),
                "is_input": ap.type == ARG_TYPE_INPUT,
                "shape": tuple(dims),
                "precision_code": int(ap.networkPrecision),
                "layout_code": int(ap.networkLayout),
            }
        if self._argprops:
            ap = _GraphArgProps()
            ap.stype = 0x4
            st = self._argprops(hgraph, index, byref(ap))
            if st != 0:
                raise ZeroError(f"zeGraphGetArgumentProperties(arg {index})", st)
            dims = [int(ap.dims[k]) for k in range(5)]
            while len(dims) > 1 and dims[-1] == 1:
                dims.pop()
            return {
                "name": bytes(ap.name).split(b"\0")[0].decode(errors="replace"),
                "is_input": ap.type == ARG_TYPE_INPUT,
                "shape": tuple(dims),
                "precision_code": int(ap.networkPrecision),
                "layout_code": int(ap.networkLayout),
            }
        raise ZeroAbiError("无可用的 GraphGetArgumentProperties ABI")

    def load(self, blob: bytes, bindings: dict[str, int] | None = None) -> Graph:
        return Graph(self, blob, bindings=bindings)

    def load_buffer(self, buf: bytearray,
                    bindings: dict[str, int] | None = None) -> Graph:
        """零拷贝包装可写 bytearray 建图（调用方保留 buf 生命周期直到图释放）。"""
        arr = (c_uint8 * len(buf)).from_buffer(buf)
        g = Graph(self, arr, _preallocated=True, bindings=bindings)
        g._blob_bytes = buf
        return g

    def load_file(self, path: str, bindings: dict[str, int] | None = None) -> Graph:
        """直接从文件读入 ctypes 缓冲再建图，避免 bytes + buffer 两份 blob 峰值。"""
        n = os.path.getsize(path)
        buf = (c_uint8 * n)()
        mv = memoryview(buf).cast("B")
        with open(path, "rb") as f:
            got = 0
            while got < n:
                r = f.readinto(mv[got:])
                if not r:
                    raise IOError(f"short read {got}/{n}: {path}")
                got += r
        mv.release()
        return Graph(self, buf, _preallocated=True, bindings=bindings)

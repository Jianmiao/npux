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
                    c_uint32, c_uint64, c_void_p, byref)
from dataclasses import dataclass

import numpy as np

ZE_RESULT = {
    0: "SUCCESS", 0x1: "NOT_READY", 0x2: "ERROR_DEVICE_LOST",
    0x78000001: "ERROR_UNINITIALIZED", 0x78000002: "ERROR_UNSUPPORTED_VERSION",
    0x78000003: "ERROR_UNSUPPORTED_FEATURE", 0x78000004: "ERROR_INVALID_ARGUMENT",
    0x78000005: "ERROR_INVALID_NULL_HANDLE", 0x78000007: "ERROR_INVALID_SIZE",
    0x7FFFFFFE: "ERROR_UNKNOWN",
}


def result_name(code: int) -> str:
    return ZE_RESULT.get(code & 0xFFFFFFFF, hex(code & 0xFFFFFFFF))


class ZeroError(RuntimeError):
    def __init__(self, where: str, code: int):
        super().__init__(f"{where} failed: {result_name(code)}")
        self.code = code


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


class _GraphProps2(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p),
                ("numGraphArgs", c_uint32), ("initStageRequired", c_uint32)]


class _GraphArgProps3(ctypes.Structure):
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

# ze_graph_dditable_ext_t 字段序号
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

    def free(self, runtime: "Runtime"):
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
        props = _GraphProps2(stype=STYPE_GRAPH_PROPS_2, pNext=None,
                             numGraphArgs=0, initStageRequired=0)
        st = self.rt._getprops2(self.handle, byref(props))
        if st != 0:
            raise ZeroError("zeGraphGetProperties2", st)
        self.init_stage = props.initStageRequired

        for i in range(props.numGraphArgs):
            ap = _GraphArgProps3()
            ap.stype = STYPE_ARG_PROPS_3
            st = self.rt._argprops3(self.handle, i, byref(ap))
            if st != 0:
                raise ZeroError(f"zeGraphGetArgumentProperties3(arg {i})", st)
            # dims_count==0 表示**0 维标量**（Size 的输出就是），不能当成"未知→5 维"。
            # 旧写法 `ap.dims_count or 5` 会造出 (0,0,0,0,0)，reshape 直接崩。
            cnt = int(ap.dims_count)
            shape = tuple(int(ap.dims[k]) for k in range(cnt)) if cnt else ()
            prec_code = int(ap.networkPrecision)
            dt = NPU_DTYPE.get(prec_code, np.float16)
            self.args.append(ArgInfo(
                index=i,
                name=bytes(ap.name).split(b"\0")[0].decode(errors="replace"),
                is_input=(ap.type == ARG_TYPE_INPUT),
                shape=shape,
                precision=PRECISION.get(prec_code, hex(prec_code)),
                dtype=np.dtype(dt),
                layout=LAYOUT_NAME.get(int(ap.networkLayout), hex(int(ap.networkLayout))),
                nbytes=int(np.prod(shape)) * np.dtype(dt).itemsize,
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

    @property
    def inputs(self) -> list[ArgInfo]:
        return [a for a in self.args if a.is_input]

    @property
    def outputs(self) -> list[ArgInfo]:
        return [a for a in self.args if not a.is_input]

    def initialize(self):
        if self.init_stage == 2 and self.rt._init:
            st = self.rt._init(self.handle)
            if st != 0:
                raise ZeroError("zeGraphInitialize", st)

    def _ensure_pipeline(self):
        if self._queue:
            return
        qdesc = _CommandQueueDesc(stype=STYPE_CMD_QUEUE_DESC, pNext=None, ordinal=0,
                                  index=0, flags=0, mode=0, priority=0)
        q = c_void_p()
        st = self.rt.zeCommandQueueCreate(self.rt.context, self.rt.device, byref(qdesc), byref(q))
        if st != 0:
            raise ZeroError("zeCommandQueueCreate", st)
        self._queue = q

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
        if os.environ.get("NPUX_NO_REUSE_CL"):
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
            copy: bool = True) -> dict[str, np.ndarray]:
        self._ensure_pipeline()
        t = time.perf_counter()

        by_name = {a.name: a for a in self.inputs}
        for name, data in feeds.items():
            a = by_name.get(name)
            if a is None:
                raise KeyError(f"unknown input '{name}', expected one of {list(by_name)}")
            t = self._lap("feed", t)
            tt = self._tensors.get(a.index)
            if tt is None:
                raise ValueError(f"input '{name}' is bound to an external pointer and cannot be fed")
            src = data if isinstance(data, np.ndarray) else np.asarray(data)
            if src.shape != tt.shape:
                src = np.reshape(src, tt.shape)
            # 直接赋值：numpy 在拷贝过程中完成 dtype 转换，省掉一次
            # f32 临时数组（小模型上这一趟能占到单轮 2-3%）
            tt.array[...] = src
        t = self._lap("feed", t)

        cl = self._exec_list()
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
                t = self._lap("list", t)
                st = self.rt.zeCommandQueueExecuteCommandLists(self._queue, 1, byref(cl), None)
                if st != 0:
                    raise ZeroError("zeCommandQueueExecuteCommandLists", st)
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
            t = self._lap("submit", t)
            st = self.rt.zeCommandQueueSynchronize(self._queue, timeout_ns)
            if st != 0:
                raise ZeroError("zeCommandQueueSynchronize", st)
        t = self._lap("sync", t)

        out = {a.name: (self._tensors[a.index].array.copy() if copy
                        else self._tensors[a.index].array) for a in self.outputs}
        self._lap("output", t)
        return out

    def close(self):
        for t in self._tensors.values():
            t.free(self.rt)
        self._tensors.clear()
        if self._exec_cl:
            self.rt.zeCommandListDestroy(self._exec_cl)
            self._exec_cl = None
        if self._cmdlist:
            self.rt.zeCommandListDestroy(self._cmdlist)
            self._cmdlist = None
        if self._queue:
            self.rt.zeCommandQueueDestroy(self._queue)
            self._queue = None
        if self.handle and self.handle.value:
            self.rt._destroy(self.handle)
            self.handle = c_void_p()
        # 图销毁后显式放掉 blob 拷贝，避免 ctypes 数组残留拖住内存（懒加载每步复用）
        self._blob_buf = None
        self._blob_bytes = None


class Runtime:
    def __init__(self):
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

        self.driver, self.extensions = self._find_npu_driver()
        if not self.driver:
            raise RuntimeError("没有找到带 ZE_extension_graph 的 NPU 驱动")

        n = c_uint32(0)
        self._zeDeviceGet(self.driver, byref(n), None)
        devs = (c_void_p * n.value)()
        self._zeDeviceGet(self.driver, byref(n), devs)
        if not n.value:
            raise RuntimeError("NPU 驱动下没有设备")
        self.device = devs[0]

        ctx = c_void_p()
        cdesc = _ContextDesc(stype=STYPE_CONTEXT_DESC, pNext=None, flags=0)
        st = self._zeContextCreate(self.driver, byref(cdesc), byref(ctx))
        if st != 0:
            raise ZeroError("zeContextCreate", st)
        self.context = ctx

        self._load_graph_ddi()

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
            names = {bytes(e.name).split(b"\0")[0].decode() for e in arr}
            if "ZE_extension_graph" in names:
                return d, names
        return None, set()

    def _load_graph_ddi(self):
        table = c_void_p()
        for token in (b"ZE_extension_graph", b"ZE_extension_graph::"):
            st = self._zeDriverExtFunc(self.driver, token, byref(table))
            if st == 0 and table.value:
                break
        if not table.value:
            raise RuntimeError("拿不到 ZE_extension_graph 的 DDI 表")

        self._graph_ddi_table = table          # 供能力探测/诊断读取
        entries = ctypes.cast(table.value, POINTER(c_void_p))

        def fn(idx, proto):
            p = entries[idx]
            if not p:
                return None
            return proto(p)

        P_CREATE = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_void_p, POINTER(_GraphDesc), POINTER(c_void_p))
        P_DESTROY = ctypes.CFUNCTYPE(c_uint32, c_void_p)
        P_PROPS2 = ctypes.CFUNCTYPE(c_uint32, c_void_p, POINTER(_GraphProps2))
        P_ARG3 = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_uint32, POINTER(_GraphArgProps3))
        P_SETARG = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_uint32, c_void_p)
        P_INIT = ctypes.CFUNCTYPE(c_uint32, c_void_p)
        P_EXEC = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_void_p, c_void_p, c_void_p,
                                  c_uint32, POINTER(c_void_p))

        self._create = fn(IDX_CREATE, P_CREATE)
        self._destroy = fn(IDX_DESTROY, P_DESTROY)
        self._getprops2 = fn(IDX_GET_PROPERTIES2, P_PROPS2)
        self._argprops3 = fn(IDX_GET_ARG_PROPS3, P_ARG3)
        self._setarg = fn(IDX_SET_ARG, P_SETARG)
        self._init = fn(IDX_GRAPH_INITIALIZE, P_INIT)
        self._append_exec = fn(IDX_APPEND_EXEC, P_EXEC)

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

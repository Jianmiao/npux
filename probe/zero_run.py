"""PoC 02 — 用 Level Zero + ZE_extension_graph 直接执行自产 blob。

不加载 openvino.dll，不创建 ov::Core，不经过 NPU plugin。
只依赖 ze_loader.dll 与 UMD 提供的 graph 扩展 DDI 表。
"""

import ctypes
import os
import sys
import time
from ctypes import (POINTER, c_char, c_char_p, c_float, c_size_t, c_uint8,
                    c_uint32, c_uint64, c_void_p, byref)

import numpy as np

BLOB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poc_vcl.blob")

ZE_RESULT = {
    0: "SUCCESS",
    0x1: "NOT_READY",
    0x2: "ERROR_DEVICE_LOST",
    0x78000001: "ERROR_UNINITIALIZED",
    0x78000002: "ERROR_UNSUPPORTED_VERSION",
    0x78000003: "ERROR_UNSUPPORTED_FEATURE",
    0x78000004: "ERROR_INVALID_ARGUMENT",
    0x78000005: "ERROR_INVALID_NULL_HANDLE",
    0x78000007: "ERROR_INVALID_SIZE",
    0x7FFFFFFE: "ERROR_UNKNOWN",
}


def r(x):
    return ZE_RESULT.get(x & 0xFFFFFFFF, hex(x & 0xFFFFFFFF))


class ZeContextDesc(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("flags", c_uint32)]


class ZeCommandQueueDesc(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("ordinal", c_uint32),
                ("index", c_uint32), ("flags", c_uint32), ("mode", c_uint32),
                ("priority", c_uint32)]


class ZeCommandListDesc(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p),
                ("commandQueueGroupOrdinal", c_uint32), ("flags", c_uint32)]


class ZeGraphDesc(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("format", c_uint32),
                ("inputSize", c_size_t), ("pInput", c_void_p),
                ("pBuildFlags", c_char_p)]


class ZeGraphProps2(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p),
                ("numGraphArgs", c_uint32), ("initStageRequired", c_uint32)]


class ZeGraphArgProps3(ctypes.Structure):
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


class ZeDriverExtProps(ctypes.Structure):
    _fields_ = [("name", c_char * 256), ("version", c_uint32)]


class ZeHostMemAllocDesc(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("flags", c_uint32)]


PRECISION = {0x00: "UNKNOWN", 0x0F: "FP64", 0x01: "FP32", 0x02: "FP16",
             0x13: "FP8_E4M3", 0x14: "FP8_E5M2", 0x09: "BF16",
             0x10: "U64", 0x0A: "U32", 0x03: "U16", 0x04: "U8", 0x0B: "U4",
             0x11: "I64", 0x05: "I32", 0x06: "I16", 0x07: "I8", 0x0C: "I4",
             0x08: "BIN", 0x0D: "DYNAMIC", 0x0E: "BOOL", 0x12: "NF4"}

NPUTYPE = {0x02: np.float16, 0x01: np.float32, 0x09: np.float16,
           0x04: np.uint8, 0x07: np.int8, 0x03: np.uint16, 0x06: np.int16,
           0x0A: np.uint32, 0x05: np.int32}

STYPE_GRAPH_DESC = 0x2
FORMAT_NATIVE = 0x1
STYPE_GRAPH_PROPS_2 = 0x10
STYPE_ARG_PROPS_3 = 0xD

# DDI 表索引（见 ze_graph_ext.h / ze_graph_dditable_ext_t）
IDX = {"Create": 0, "Destroy": 1, "GetProperties": 2, "GetArgumentProperties": 3,
       "SetArgumentValue": 4, "AppendGraphInitialize": 5, "AppendGraphExecute": 6,
       "GetNativeBinary": 7, "DeviceGetGraphProperties": 8,
       "GetArgumentMetadata": 9, "GetArgumentProperties2": 10,
       "GetArgumentProperties3": 11, "QueryNetworkCreate": 12,
       "QueryNetworkDestroy": 13, "QueryNetworkGetSupportedLayers": 14,
       "BuildLogGetString": 15, "Create2": 16, "QueryNetworkCreate2": 17,
       "QueryContextMemory": 18, "DeviceGetGraphProperties2": 19,
       "GetNativeBinary2": 20, "GetProperties2": 21, "GraphInitialize": 22}


def bind(ze, name, args):
    f = getattr(ze, name)
    f.argtypes = args
    f.restype = c_uint32
    return f


def pick_npu_driver(ze):
    """遍历 driver，用扩展名 'ZE_extension_graph' 认出 NPU。"""
    zeDriverGet = bind(ze, "zeDriverGet", [POINTER(c_uint32), POINTER(c_void_p)])
    zeDriverGetExtProps = bind(ze, "zeDriverGetExtensionProperties",
                               [c_void_p, POINTER(c_uint32), POINTER(ZeDriverExtProps)])

    n = c_uint32(0)
    zeDriverGet(byref(n), None)
    drivers = (c_void_p * n.value)()
    zeDriverGet(byref(n), drivers)

    for d in drivers:
        cn = c_uint32(0)
        if zeDriverGetExtProps(d, byref(cn), None) != 0 or cn.value == 0:
            continue
        arr = (ZeDriverExtProps * cn.value)()
        if zeDriverGetExtProps(d, byref(cn), arr) != 0:
            continue
        names = {bytes(e.name).split(b"\0")[0].decode() for e in arr}
        if "ZE_extension_graph" in names:
            return d, names
    return None, set()


def main():
    blob = open(BLOB, "rb").read()
    print(f"blob {len(blob)} B  magic={blob[:4]}")

    ze = ctypes.CDLL("ze_loader.dll")
    zeInit = bind(ze, "zeInit", [c_uint32])
    zeDeviceGet = bind(ze, "zeDeviceGet", [c_void_p, POINTER(c_uint32), POINTER(c_void_p)])
    zeContextCreate = bind(ze, "zeContextCreate", [c_void_p, POINTER(ZeContextDesc), POINTER(c_void_p)])
    zeContextDestroy = bind(ze, "zeContextDestroy", [c_void_p])
    zeCommandQueueCreate = bind(ze, "zeCommandQueueCreate",
                                [c_void_p, c_void_p, POINTER(ZeCommandQueueDesc), POINTER(c_void_p)])
    zeCommandQueueDestroy = bind(ze, "zeCommandQueueDestroy", [c_void_p])
    zeCommandListCreate = bind(ze, "zeCommandListCreate",
                               [c_void_p, c_void_p, POINTER(ZeCommandListDesc), POINTER(c_void_p)])
    zeCommandListClose = bind(ze, "zeCommandListClose", [c_void_p])
    zeCommandListDestroy = bind(ze, "zeCommandListDestroy", [c_void_p])
    zeCommandQueueExecuteCommandLists = bind(ze, "zeCommandQueueExecuteCommandLists",
                                             [c_void_p, c_uint32, POINTER(c_void_p), c_void_p])
    zeCommandQueueSynchronize = bind(ze, "zeCommandQueueSynchronize", [c_void_p, c_uint64])
    zeDriverGetExtFuncAddr = bind(ze, "zeDriverGetExtensionFunctionAddress",
                                  [c_void_p, c_char_p, POINTER(c_void_p)])
    zeMemAllocHost = bind(ze, "zeMemAllocHost",
                          [c_void_p, POINTER(ZeHostMemAllocDesc), c_size_t, c_size_t,
                           POINTER(c_void_p)])
    zeMemFree = bind(ze, "zeMemFree", [c_void_p, c_void_p])

    st = zeInit(0)
    print(f"zeInit -> {r(st)}")

    drv, ext_names = pick_npu_driver(ze)
    if not drv:
        print("NPU driver not found")
        return 1
    print(f"NPU driver = {hex(drv)}  graph exts = "
          f"{sorted(n for n in ext_names if 'graph' in n)}")

    dn = c_uint32(0)
    zeDeviceGet(drv, byref(dn), None)
    devs = (c_void_p * dn.value)()
    zeDeviceGet(drv, byref(dn), devs)
    dev = devs[0]
    print(f"devices={dn.value} dev={hex(dev)}")

    cdesc = ZeContextDesc(stype=0xD, pNext=None, flags=0)
    ctx = c_void_p()
    st = zeContextCreate(drv, byref(cdesc), byref(ctx))
    print(f"zeContextCreate -> {r(st)}")
    if st != 0:
        return 2

    # ---- 取 graph DDI 表 ----
    table = c_void_p()
    st = zeDriverGetExtFuncAddr(drv, b"ZE_extension_graph", byref(table))
    if st != 0 or not table.value:
        st = zeDriverGetExtFuncAddr(drv, b"ZE_extension_graph::", byref(table))
        if st != 0 or not table.value:
            print(f"cannot get graph ddi table: {r(st)}")
            return 3
    entries = ctypes.cast(table.value, POINTER(c_void_p))
    fn = {k: entries[v] for k, v in IDX.items()}
    print(f"ddi table @ {hex(table.value)}  Create={bool(fn['Create'])} "
          f"GraphInitialize={bool(fn['GraphInitialize'])}")

    PFN_CREATE = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_void_p, POINTER(ZeGraphDesc), POINTER(c_void_p))
    PFN_DESTROY = ctypes.CFUNCTYPE(c_uint32, c_void_p)
    PFN_GETPROPS2 = ctypes.CFUNCTYPE(c_uint32, c_void_p, POINTER(ZeGraphProps2))
    PFN_ARGPROPS3 = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_uint32, POINTER(ZeGraphArgProps3))
    PFN_SETARG = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_uint32, c_void_p)
    PFN_INIT = ctypes.CFUNCTYPE(c_uint32, c_void_p)
    PFN_APPENDEXEC = ctypes.CFUNCTYPE(c_uint32, c_void_p, c_void_p, c_void_p, c_void_p,
                                      c_uint32, POINTER(c_void_p))

    create = PFN_CREATE(fn["Create"])
    destroy = PFN_DESTROY(fn["Destroy"])
    getprops2 = PFN_GETPROPS2(fn["GetProperties2"]) if fn["GetProperties2"] else None
    argprops3 = PFN_ARGPROPS3(fn["GetArgumentProperties3"])
    setarg = PFN_SETARG(fn["SetArgumentValue"])
    init = PFN_INIT(fn["GraphInitialize"]) if fn["GraphInitialize"] else None
    append_exec = PFN_APPENDEXEC(fn["AppendGraphExecute"])

    # ---- 建图 ----
    blob_buf = (c_uint8 * len(blob)).from_buffer_copy(blob)
    gdesc = ZeGraphDesc(stype=STYPE_GRAPH_DESC, pNext=None, format=FORMAT_NATIVE,
                        inputSize=len(blob), pInput=ctypes.cast(blob_buf, c_void_p),
                        pBuildFlags=None)
    graph = c_void_p()
    t = time.time()
    st = create(ctx, dev, byref(gdesc), byref(graph))
    print(f"zeGraphCreate -> {r(st)}  {(time.time()-t)*1000:.1f} ms  graph={hex(graph.value or 0)}")
    if st != 0:
        return 4

    props = ZeGraphProps2(stype=STYPE_GRAPH_PROPS_2, pNext=None,
                          numGraphArgs=0, initStageRequired=0)
    st = getprops2(graph, byref(props)) if getprops2 else 1
    print(f"GetProperties2 -> {r(st)}  args={props.numGraphArgs} "
          f"initStage={props.initStageRequired}")
    if st != 0:
        props = ZeGraphProps2(stype=0x3, pNext=None, numGraphArgs=0, initStageRequired=0)
        st = create and 0
        # 退回 v1.0 GetProperties
        PFN_GETPROPS = ctypes.CFUNCTYPE(c_uint32, c_void_p, POINTER(ZeGraphProps2))
        getprops = PFN_GETPROPS(fn["GetProperties"])
        st = getprops(graph, byref(props))
        print(f"GetProperties(v1) -> {r(st)} args={props.numGraphArgs}")

    # ---- 逐参数 ----
    args = []
    for i in range(props.numGraphArgs):
        ap = ZeGraphArgProps3()
        ap.stype = STYPE_ARG_PROPS_3
        st = argprops3(graph, i, byref(ap))
        if st != 0:
            print(f"  arg[{i}] query -> {r(st)}")
            continue
        cnt = ap.dims_count or 5
        dims = [int(ap.dims[k]) for k in range(cnt)]
        name = bytes(ap.name).split(b"\0")[0].decode(errors="replace")
        print(f"  arg[{i}] {name!r} type={ap.type} dims={dims} "
              f"prec={PRECISION.get(ap.networkPrecision)} "
              f"layout={ap.networkLayout} devprec={PRECISION.get(ap.devicePrecision)}")
        args.append((i, name, ap.type, dims, ap.networkPrecision))

    if not args:
        print("no args, abort")
        destroy(graph)
        return 5

    # ---- 绑 IO：必须用 zeMemAllocHost 分配，普通 numpy 内存 UMD 不认 ----
    bufs = {}
    ptrs = {}
    for (i, name, typ, dims, prec) in args:
        shape = tuple(d for d in dims if d != 0) or (1,)
        count = int(np.prod(shape))
        dt = NPUTYPE.get(prec, np.float16)
        nbytes = count * np.dtype(dt).itemsize
        mdesc = ZeHostMemAllocDesc(stype=0x16, pNext=None, flags=0)
        p = c_void_p()
        st = zeMemAllocHost(ctx, byref(mdesc), nbytes, 64, byref(p))
        if st != 0:
            print(f"  alloc arg[{i}] {nbytes}B -> {r(st)}")
            continue
        raw = (c_uint8 * nbytes).from_address(p.value)
        arr = np.frombuffer(raw, dtype=dt).reshape(shape)
        if typ == 0:
            arr[:] = np.random.randn(count).astype(dt).reshape(shape)
        else:
            arr[:] = 0
        bufs[i] = arr
        ptrs[i] = p
        st = setarg(graph, i, p)
        print(f"  set arg[{i}] {name} shape={shape} {np.dtype(dt)} {nbytes}B -> {r(st)}")

    # ---- 初始化 ----
    if props.initStageRequired == 2 and init:
        st = init(graph)
        print(f"GraphInitialize -> {r(st)}")

    # ---- 执行 ----
    qdesc = ZeCommandQueueDesc(stype=0xE, pNext=None, ordinal=0, index=0,
                               flags=0, mode=0, priority=0)
    queue = c_void_p()
    st = zeCommandQueueCreate(ctx, dev, byref(qdesc), byref(queue))
    print(f"zeCommandQueueCreate -> {r(st)}")
    if st != 0:
        return 6

    ldesc = ZeCommandListDesc(stype=0xF, pNext=None, commandQueueGroupOrdinal=0, flags=0)
    cmdlist = c_void_p()
    st = zeCommandListCreate(ctx, dev, byref(ldesc), byref(cmdlist))
    print(f"zeCommandListCreate -> {r(st)}")

    st = append_exec(cmdlist, graph, None, None, 0, None)
    print(f"AppendGraphExecute -> {r(st)}")
    zeCommandListClose(cmdlist)

    t = time.time()
    st = zeCommandQueueExecuteCommandLists(queue, 1, byref(cmdlist), None)
    print(f"execute -> {r(st)}")
    st = zeCommandQueueSynchronize(queue, 10_000_000_000)
    dt = (time.time() - t) * 1000
    print(f"synchronize -> {r(st)}  wall={dt:.2f} ms")

    for (i, name, typ, dims, prec) in args:
        if typ == 1:
            b = bufs[i]
            print(f"  OUT[{name}] shape={b.shape} first5={b[:5]} "
                  f"sum={float(np.sum(b)):.4f} finite={np.isfinite(b).all()}")

    zeCommandListDestroy(cmdlist)
    zeCommandQueueDestroy(queue)
    destroy(graph)
    zeContextDestroy(ctx)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

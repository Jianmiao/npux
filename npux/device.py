"""通用 Level Zero 设备封装。

与 zero.py 的区别：zero.py 专门服务 NPU 的 ZE_extension_graph 执行路径；
本模块只做「找设备 / 分配 host 内存 / 拷数据」这类通用动作，NPU 与 iGPU 共用。

S0-2 结论决定了它的用途：统一内存池必须由 NPU 的 context 分配，
GPU 再借用同一批指针，所以两个设备要在同一个进程里各持有一个 L0Device。
"""

import ctypes
import time
from ctypes import POINTER, c_char, c_size_t, c_uint8, c_uint32, c_uint64, c_void_p, byref

import numpy as np

from .targets import list_targets
from .zero import (_CommandListDesc, _CommandQueueDesc, _ContextDesc,
                   _HostMemAllocDesc, STYPE_CMD_LIST_DESC, STYPE_CMD_QUEUE_DESC,
                   STYPE_CONTEXT_DESC, STYPE_HOST_MEM_ALLOC, result_name)

# 所有已登记 NPU 平台的 PCI device id；NPU_DEVICE_ID 保留为 3720 兼容别名。
NPU_DEVICE_IDS = tuple(did for t in list_targets() for did in t.device_ids)
NPU_DEVICE_ID = 0x7D1D
GPU_DEVICE_ID = 0x7D55


class L0Device:
    """一个 Level Zero 设备 + 它自己的 context。"""

    def __init__(self, ze, want_device_id: int, label: str):
        self.ze = ze
        self.label = label
        self._bind()

        n = c_uint32(0)
        self._zeDriverGet(byref(n), None)
        drivers = (c_void_p * n.value)()
        self._zeDriverGet(byref(n), drivers)

        self.driver = None
        self.device = None
        self.device_id = -1
        for d in drivers:
            dn = c_uint32(0)
            self._zeDeviceGet(d, byref(dn), None)
            devs = (c_void_p * dn.value)()
            self._zeDeviceGet(d, byref(dn), devs)
            for dev in devs:
                did = self._device_id(dev)
                if did == want_device_id:
                    self.driver, self.device, self.device_id = d, dev, did
                    break
            if self.driver:
                break
        if not self.driver:
            raise RuntimeError(f"{label}: 找不到 device id {hex(want_device_id)}")

        ctx = c_void_p()
        cdesc = _ContextDesc(stype=STYPE_CONTEXT_DESC, pNext=None, flags=0)
        st = self._zeContextCreate(self.driver, byref(cdesc), byref(ctx))
        if st != 0:
            raise RuntimeError(f"{label}: zeContextCreate -> {result_name(st)}")
        self.context = ctx
        self._queue = None
        self._cmdlist = None

    # ---------- 绑定 ----------
    def _bind(self):
        def b(name, args):
            f = getattr(self.ze, name)
            f.argtypes = args
            f.restype = c_uint32
            return f

        self._zeDriverGet = b("zeDriverGet", [POINTER(c_uint32), POINTER(c_void_p)])
        self._zeDeviceGet = b("zeDeviceGet", [c_void_p, POINTER(c_uint32), POINTER(c_void_p)])
        self._zeDeviceGetProperties = b("zeDeviceGetProperties", [c_void_p, c_void_p])
        self._zeContextCreate = b("zeContextCreate",
                                  [c_void_p, POINTER(_ContextDesc), POINTER(c_void_p)])
        self.zeMemAllocHost = b("zeMemAllocHost",
                                [c_void_p, POINTER(_HostMemAllocDesc), c_size_t, c_size_t,
                                 POINTER(c_void_p)])
        self.zeMemFree = b("zeMemFree", [c_void_p, c_void_p])
        self.zeCommandQueueCreate = b("zeCommandQueueCreate",
                                      [c_void_p, c_void_p, POINTER(_CommandQueueDesc),
                                       POINTER(c_void_p)])
        self.zeCommandQueueDestroy = b("zeCommandQueueDestroy", [c_void_p])
        self.zeCommandListCreate = b("zeCommandListCreate",
                                     [c_void_p, c_void_p, POINTER(_CommandListDesc),
                                      POINTER(c_void_p)])
        self.zeCommandListDestroy = b("zeCommandListDestroy", [c_void_p])
        self.zeCommandListClose = b("zeCommandListClose", [c_void_p])
        self.zeCommandListReset = b("zeCommandListReset", [c_void_p])
        self.zeCommandListAppendMemoryCopy = b(
            "zeCommandListAppendMemoryCopy",
            [c_void_p, c_void_p, c_void_p, c_size_t, c_void_p, c_uint32, POINTER(c_void_p)])
        self.zeCommandQueueExecuteCommandLists = b(
            "zeCommandQueueExecuteCommandLists",
            [c_void_p, c_uint32, POINTER(c_void_p), c_void_p])
        self.zeCommandQueueSynchronize = b("zeCommandQueueSynchronize", [c_void_p, c_uint64])

    def _device_id(self, device) -> int:
        class Props(ctypes.Structure):
            _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("type", c_uint32),
                        ("vendorId", c_uint32), ("deviceId", c_uint32), ("flags", c_uint32),
                        ("subdeviceId", c_uint32), ("coreClockRate", c_uint32),
                        ("maxMemAllocSize", c_uint64), ("maxHardwareContexts", c_uint32),
                        ("maxCommandQueuePriority", c_uint32), ("numThreadsPerEU", c_uint32),
                        ("physicalEUSimdWidth", c_uint32), ("numEUsPerSubslice", c_uint32),
                        ("numSubslicesPerSlice", c_uint32), ("numSlices", c_uint32),
                        ("timerResolution", c_uint64), ("timestampValidBits", c_uint32),
                        ("kernelTimestampValidBits", c_uint32), ("uuid", c_char * 16),
                        ("name", c_char * 256)]
        p = Props()
        p.stype = 0x3
        return int(p.deviceId) if self._zeDeviceGetProperties(device, byref(p)) == 0 else -1

    # ---------- 内存 ----------
    def alloc(self, nbytes: int, alignment: int = 64) -> c_void_p:
        desc = _HostMemAllocDesc(stype=STYPE_HOST_MEM_ALLOC, pNext=None, flags=0)
        p = c_void_p()
        st = self.zeMemAllocHost(self.context, byref(desc), nbytes, alignment, byref(p))
        if st != 0:
            raise RuntimeError(f"{self.label}: zeMemAllocHost({nbytes}) -> {result_name(st)}")
        return p

    def free(self, ptr: c_void_p):
        if ptr:
            self.zeMemFree(self.context, ptr)

    def view(self, ptr: c_void_p, nbytes: int, dtype) -> np.ndarray:
        """把 L0 host 指针包成 numpy 视图（零拷贝）。"""
        raw = (c_uint8 * nbytes).from_address(ptr.value)
        return np.frombuffer(raw, dtype=dtype)

    # ---------- 拷贝 ----------
    def _ensure_copy_path(self):
        if self._queue:
            return
        qdesc = _CommandQueueDesc(stype=STYPE_CMD_QUEUE_DESC, pNext=None, ordinal=0,
                                  index=0, flags=0, mode=0, priority=0)
        q = c_void_p()
        st = self.zeCommandQueueCreate(self.context, self.device, byref(qdesc), byref(q))
        if st != 0:
            raise RuntimeError(f"{self.label}: zeCommandQueueCreate -> {result_name(st)}")
        ldesc = _CommandListDesc(stype=STYPE_CMD_LIST_DESC, pNext=None,
                                 commandQueueGroupOrdinal=0, flags=0)
        cl = c_void_p()
        st = self.zeCommandListCreate(self.context, self.device, byref(ldesc), byref(cl))
        if st != 0:
            raise RuntimeError(f"{self.label}: zeCommandListCreate -> {result_name(st)}")
        self._queue, self._cmdlist = q, cl

    def memcpy(self, dst, src, nbytes: int) -> float:
        """在本设备上发一次 memcpy，返回耗时毫秒。"""
        self._ensure_copy_path()
        self.zeCommandListReset(self._cmdlist)
        st = self.zeCommandListAppendMemoryCopy(self._cmdlist, dst, src, nbytes, None, 0, None)
        if st != 0:
            raise RuntimeError(f"{self.label}: AppendMemoryCopy -> {result_name(st)}")
        self.zeCommandListClose(self._cmdlist)
        t = time.perf_counter()
        st = self.zeCommandQueueExecuteCommandLists(self._queue, 1, byref(self._cmdlist), None)
        if st != 0:
            raise RuntimeError(f"{self.label}: ExecuteCommandLists -> {result_name(st)}")
        st = self.zeCommandQueueSynchronize(self._queue, 5_000_000_000)
        if st != 0:
            raise RuntimeError(f"{self.label}: Synchronize -> {result_name(st)}")
        return (time.perf_counter() - t) * 1000


def open_devices(ids=None):
    """初始化 ze 并打开指定 device id 的设备，返回 {device_id: L0Device}。

    ids 为 None 时打开所有已登记 NPU 平台的 device id 与 iGPU。
    """
    if ids is None:
        ids = NPU_DEVICE_IDS + (GPU_DEVICE_ID,)
    ze = ctypes.CDLL("ze_loader.dll")
    init = ze.zeInit
    init.argtypes = [c_uint32]
    init.restype = c_uint32
    st = init(0)
    if st != 0:
        raise RuntimeError(f"zeInit -> {result_name(st)}")
    out = {}
    for did in ids:
        try:
            out[did] = L0Device(ze, did, "NPU" if did in NPU_DEVICE_IDS else "GPU")
        except RuntimeError:
            pass
    return out

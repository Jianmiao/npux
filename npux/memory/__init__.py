"""跨设备内存管理。

S0-2 实测（bench/s0_shared_memory.json）给出的硬约束：
  - GPU 能读写 NPU 用 zeMemAllocHost 分配的内存（4MB 拷贝逐字节一致）
  - NPU 拒绝 GPU 分配的指针（pfnSetArgumentValue -> ERROR_INVALID_ARGUMENT）
所以混合执行时，池的分配方必须是 NPU；GPU/CPU 只做借用方。
"""

import ctypes
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Buffer:
    """一块跨设备可见的 host 内存。"""

    ptr: ctypes.c_void_p
    nbytes: int
    owner: str
    dtype: str = "float16"
    shape: tuple = ()

    def array(self, shape=None, dtype=None) -> np.ndarray:
        """零拷贝 numpy 视图。"""
        dt = np.dtype(dtype or self.dtype)
        raw = (ctypes.c_uint8 * self.nbytes).from_address(self.ptr.value)
        arr = np.frombuffer(raw, dtype=dt)
        shp = shape if shape is not None else self.shape
        return arr.reshape(shp) if shp else arr


class UnifiedPool:
    """由单一设备分配的跨设备内存池。

    owner="npu" 时由 NPU context 分配，GPU 可直接读写；
    owner="gpu"/"cpu" 时退化为本地池，跨设备需要显式 staging。
    """

    def __init__(self, device, owner: str):
        self.device = device
        self.owner = owner
        self._live = {}

    def alloc(self, nbytes: int, dtype: str = "float16", shape: tuple = (),
              alignment: int = 64) -> Buffer:
        ptr = self.device.alloc(nbytes, alignment)
        buf = Buffer(ptr=ptr, nbytes=nbytes, owner=self.owner, dtype=dtype, shape=tuple(shape))
        self._live[int(ptr.value)] = buf
        return buf

    def free(self, buf: Buffer):
        if buf is None:
            return
        key = int(buf.ptr.value)
        if self._live.pop(key, None) is not None:
            self.device.free(buf.ptr)

    def from_numpy(self, arr: np.ndarray) -> Buffer:
        buf = self.alloc(arr.nbytes, dtype=arr.dtype.name, shape=arr.shape)
        buf.array().reshape(arr.shape)[:] = arr
        return buf

    @property
    def live_count(self) -> int:
        return len(self._live)

    @property
    def live_bytes(self) -> int:
        return sum(b.nbytes for b in self._live.values())


class StagingPool:
    """当池的 owner 不是 NPU 时，跨设备传输用的中转缓冲。"""

    def __init__(self, device, size: int):
        self.device = device
        self.buf = device.alloc(size)

    def push(self, arr: np.ndarray):
        view = self.device.view(self.buf, arr.nbytes, arr.dtype)
        view[:] = arr.reshape(-1)

    def pull(self, shape, dtype) -> np.ndarray:
        n = int(np.prod(shape))
        view = self.device.view(self.buf, n * np.dtype(dtype).itemsize, dtype)
        return view.copy().reshape(shape)


def build_pool(devices: dict, prefer: str = "npu") -> Optional[UnifiedPool]:
    """按 S0-2 结论挑选分配方：优先 NPU，其次 GPU，最后 CPU。"""
    from .device import GPU_DEVICE_ID, NPU_DEVICE_IDS

    npu_ids = list(NPU_DEVICE_IDS)
    if prefer == "gpu":
        order = [GPU_DEVICE_ID] + npu_ids
    else:
        order = npu_ids + [GPU_DEVICE_ID]
    for did in order:
        dev = devices.get(did)
        if dev is not None:
            owner = "npu" if did in NPU_DEVICE_IDS else "gpu"
            return UnifiedPool(dev, owner)
    return None

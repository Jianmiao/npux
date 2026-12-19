"""Intel NPU 目标平台表（多代适配）。

NPUX 的前端 lowering / IR 导出与目标平台无关；代际差异集中在三处：
  * Level Zero 设备发现使用的 PCI device id
  * VCL 编译器 ``DeviceDesc(deviceID, tileCount)``
  * blob 兼容串里的 ``npu=<platform>``

本模块把这三项收敛到 :class:`NpuTarget`，供 ``vcl`` / ``compat`` / ``device``
与跨代诊断脚本共用。默认选择顺序：
  1. 显式传入的 target / device id
  2. 环境变量 ``NPUX_NPU_TARGET``（平台号或 PCI device id）
  3. 本机 Level Zero 枚举到的已知 NPU device id
  4. 历史默认值 ``3720``（Meteor Lake，保证离线/无设备单测不变）

注：平台表来自本机驱动 INF（NPU2_7 / NPU4 / NPU5）与编译器 DLL 内置平台名；
无实机机型仍建议先用 ``python bench/npu_target_probe.py`` 确认 device id。
"""

from __future__ import annotations

import ctypes
import os
from ctypes import POINTER, c_char, c_uint32, c_uint64, c_void_p, byref
from dataclasses import dataclass


@dataclass(frozen=True)
class NpuTarget:
    platform: str          # 编译器/blob 平台号：3720 / 4000 / 5010 / 5020
    name: str              # 人类可读代际说明
    tiles: int             # 传给 vclCompilerCreate 的默认 tile 数
    device_ids: tuple[int, ...]  # PCI device id（首个为主 id）

    @property
    def device_id(self) -> int:
        return self.device_ids[0]


# 依据：本机 npu.inf 的 NPU2_7 / NPU4 / NPU5 分档，以及 VCL 编译器 DLL
# 内置平台名 NPU3720 / NPU4000 / NPU5010 / NPU5020（2026.5.0 编译器实测）。
_TARGETS: tuple[NpuTarget, ...] = (
    NpuTarget("3720", "Meteor Lake / Arrow Lake (NPU 3720)", 2, (0x7D1D, 0xAD1D)),
    NpuTarget("4000", "Lunar Lake (NPU 4000)", 6, (0x643E,)),
    NpuTarget("5010", "Panther Lake (NPU 5010)", 3, (0xB03E,)),
    NpuTarget("5020", "Wildcat Lake (NPU 5020)", 1, (0xFD3E,)),
)

DEFAULT_TARGET = "3720"

_BY_PLATFORM = {t.platform: t for t in _TARGETS}
_BY_DEVICE = {did: t for t in _TARGETS for did in t.device_ids}


def list_targets() -> tuple[NpuTarget, ...]:
    return _TARGETS


def target_by_platform(platform: str | int) -> NpuTarget:
    """按平台号查目标，接受 ``4000`` / ``NPU4000`` / ``npu_4000``。"""
    key = str(platform).strip().lower().replace("_", "").replace("-", "")
    if key.startswith("npu"):
        key = key[3:]
    if key in _BY_PLATFORM:
        return _BY_PLATFORM[key]
    raise KeyError(
        f"未知 NPU 平台 {platform!r}；可选: " + ", ".join(_BY_PLATFORM)
    )


def target_by_device_id(device_id: int) -> NpuTarget | None:
    return _BY_DEVICE.get(int(device_id))


def parse_target(spec) -> NpuTarget:
    """解析 target 参数：NpuTarget / 平台号 / 十进制或十六进制 device id。"""
    if isinstance(spec, NpuTarget):
        return spec
    if isinstance(spec, int):
        t = target_by_device_id(spec)
        if t is None:
            raise KeyError(f"未知 NPU device id {hex(spec)}")
        return t
    s = str(spec).strip()
    if not s:
        raise ValueError("空的 NPU target")
    # 先按平台号解析：平台号本身是纯数字（如 "3720"），不能直接当十进制 device id。
    norm = s.lower().replace("_", "").replace("-", "")
    if norm.startswith("npu"):
        norm = norm[3:]
    if norm in _BY_PLATFORM:
        return _BY_PLATFORM[norm]
    try:
        did = int(s, 0)
    except ValueError:
        return target_by_platform(s)
    t = target_by_device_id(did)
    if t is None:
        raise KeyError(f"未知 NPU device id {hex(did)}")
    return t


# ---------------------------------------------------------------- 本机探测

class _DeviceProperties(ctypes.Structure):
    _fields_ = [
        ("stype", c_uint32), ("pNext", c_void_p), ("type", c_uint32),
        ("vendorId", c_uint32), ("deviceId", c_uint32), ("flags", c_uint32),
        ("subdeviceId", c_uint32), ("coreClockRate", c_uint32),
        ("maxMemAllocSize", c_uint64), ("maxHardwareContexts", c_uint32),
        ("maxCommandQueuePriority", c_uint32), ("numThreadsPerEU", c_uint32),
        ("physicalEUSimdWidth", c_uint32), ("numEUsPerSubslice", c_uint32),
        ("numSubslicesPerSlice", c_uint32), ("numSlices", c_uint32),
        ("timerResolution", c_uint64), ("timestampValidBits", c_uint32),
        ("kernelTimestampValidBits", c_uint32), ("uuid", c_char * 16),
        ("name", c_char * 256),
    ]


def _load_ze():
    for name in ("ze_loader.dll", "libze_loader.so.1", "libze_loader.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("找不到 ze_loader")


def probe_device_ids() -> list[int]:
    """返回本机 Level Zero 能枚举到的全部 device id；失败返回 ``[]``。"""
    try:
        ze = _load_ze()
        ze.zeInit.argtypes = [c_uint32]
        ze.zeInit.restype = c_uint32
        ze.zeDriverGet.argtypes = [POINTER(c_uint32), POINTER(c_void_p)]
        ze.zeDriverGet.restype = c_uint32
        ze.zeDeviceGet.argtypes = [c_void_p, POINTER(c_uint32), POINTER(c_void_p)]
        ze.zeDeviceGet.restype = c_uint32
        ze.zeDeviceGetProperties.argtypes = [c_void_p, c_void_p]
        ze.zeDeviceGetProperties.restype = c_uint32
        if ze.zeInit(0) != 0:
            return []
        n = c_uint32(0)
        ze.zeDriverGet(byref(n), None)
        drivers = (c_void_p * n.value)()
        ze.zeDriverGet(byref(n), drivers)
        out: list[int] = []
        for d in drivers:
            dn = c_uint32(0)
            ze.zeDeviceGet(d, byref(dn), None)
            devs = (c_void_p * dn.value)()
            ze.zeDeviceGet(d, byref(dn), devs)
            for dev in devs:
                props = _DeviceProperties()
                props.stype = 0x3  # ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES
                if ze.zeDeviceGetProperties(dev, byref(props)) == 0:
                    out.append(int(props.deviceId))
        return out
    except Exception:  # noqa: BLE001
        return []


def detect_target() -> NpuTarget | None:
    """按本机 Level Zero 枚举到的 device id 匹配已知目标。"""
    for did in probe_device_ids():
        t = target_by_device_id(did)
        if t is not None:
            return t
    return None


def resolve_target(spec=None) -> NpuTarget:
    """解析当前生效的编译/运行目标；不修改环境变量。"""
    if spec is not None:
        return parse_target(spec)
    env = os.environ.get("NPUX_NPU_TARGET", "").strip()
    if env:
        return parse_target(env)
    return detect_target() or _BY_PLATFORM[DEFAULT_TARGET]
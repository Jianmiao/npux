"""探测：枚举所有 Level Zero driver / device / 扩展，找出 NPU 的 graph 扩展入口。"""
import ctypes
from ctypes import POINTER, c_char, c_char_p, c_uint32, c_uint64, c_void_p, byref


class ZeDriverExtProps(ctypes.Structure):
    _fields_ = [("name", c_char * 256), ("version", c_uint32)]


class ZeDeviceProps(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p),
                ("type", c_uint32), ("vendorId", c_uint32), ("deviceId", c_uint32),
                ("flags", c_uint32), ("subdeviceId", c_uint32),
                ("coreClockRate", c_uint32), ("maxMemAllocSize", c_uint64),
                ("maxHardwareContexts", c_uint32), ("maxCommandQueuePriority", c_uint32),
                ("numThreadsPerEU", c_uint32), ("physicalEUSimdWidth", c_uint32),
                ("numEUsPerSubslice", c_uint32), ("numSubslicesPerSlice", c_uint32),
                ("numSlices", c_uint32), ("timerResolution", c_uint64),
                ("timestampValidBits", c_uint32), ("kernelTimestampValidBits", c_uint32),
                ("uuid", c_uint8_16 := c_char * 16),
                ("name", c_char * 256)]


ze = ctypes.CDLL("ze_loader.dll")


def bind(name, args):
    f = getattr(ze, name)
    f.argtypes = args
    f.restype = c_uint32
    return f


zeInit = bind("zeInit", [c_uint32])
zeDriverGet = bind("zeDriverGet", [POINTER(c_uint32), POINTER(c_void_p)])
zeDeviceGet = bind("zeDeviceGet", [c_void_p, POINTER(c_uint32), POINTER(c_void_p)])
zeDriverGetExtensionProperties = bind("zeDriverGetExtensionProperties",
                                      [c_void_p, POINTER(c_uint32), POINTER(ZeDriverExtProps)])
zeDriverGetExtensionFunctionAddress = bind("zeDriverGetExtensionFunctionAddress",
                                           [c_void_p, c_char_p, POINTER(c_void_p)])
zeDeviceGetProperties = bind("zeDeviceGetProperties", [c_void_p, POINTER(ZeDeviceProps)])

print("zeInit", zeInit(0))

n = c_uint32(0)
zeDriverGet(byref(n), None)
drivers = (c_void_p * n.value)()
zeDriverGet(byref(n), drivers)
print("drivers:", n.value)

CANDIDATES = [
    "zeGraphCreate", "zeGraphDestroy", "zeGraphGetProperties",
    "zeGraphGetArgumentProperties", "zeGraphGetArgumentProperties2",
    "zeGraphGetArgumentProperties3", "zeGraphSetArgumentValue",
    "zeGraphInitialize", "zeGraphGetNativeBinary",
    "zeCommandListAppendGraphInitialize", "zeCommandListAppendGraphExecute",
    "zeGraphQueryNetworkCreate", "zeGraphQueryNetworkGetSupportedLayers",
]
NS = ["ZE_extension_graph", "ZE_extension_graph_1", "ze_graph", "graph"]

for di, drv in enumerate(drivers):
    print(f"\n=== driver[{di}] {hex(drv or 0)} ===")
    cn = c_uint32(0)
    rc = zeDriverGetExtensionProperties(drv, byref(cn), None)
    print("  ext count query rc=", rc, "count=", cn.value)
    if cn.value:
        arr = (ZeDriverExtProps * cn.value)()
        zeDriverGetExtensionProperties(drv, byref(cn), arr)
        for e in arr:
            print("   ext:", bytes(e.name).split(b"\0")[0].decode(errors="replace"), "v", e.version)

    dn = c_uint32(0)
    zeDeviceGet(drv, byref(dn), None)
    devs = (c_void_p * dn.value)()
    zeDeviceGet(drv, byref(dn), devs)
    for dj, d in enumerate(devs):
        p = ZeDeviceProps()
        p.stype = 0x3
        zeDeviceGetProperties(d, byref(p))
        nm = bytes(p.name).split(b"\0")[0].decode(errors="replace")
        print(f"  dev[{dj}] vendor={hex(p.vendorId)} device={hex(p.deviceId)} name={nm!r}")

    hits = []
    for name in CANDIDATES + [ns + "::" for ns in NS]:
        ptr = c_void_p()
        rc = zeDriverGetExtensionFunctionAddress(drv, name.encode(), byref(ptr))
        if rc == 0 and ptr.value:
            print(f"  FUNC {name} -> {hex(ptr.value)}")
            hits.append(name)
    print("  hits:", hits)

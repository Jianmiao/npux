"""NPU 多代诊断探针：打印 Level Zero 设备 / 扩展 / 当前目标 / 可选 NPUX 探活。

设计为可单独拷到云 AI PC 上运行（只依赖标准库；若同目录有仓库则顺带探测 npux）。
用法：
    python npu_target_probe.py            # 人类可读摘要
    python npu_target_probe.py --json     # 直接输出 JSON，便于回贴
    python npu_target_probe.py --out=probe.json
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from ctypes import POINTER, c_char, c_uint32, c_uint64, c_void_p, byref

KNOWN_DEVICES = {
    0x7D1D: "3720", 0xAD1D: "3720",
    0x643E: "4000",
    0xB03E: "5010",
    0xFD3E: "5020",
}
GRAPH_EXTS = (b"ZE_extension_graph", b"ZE_extension_graph::")


class _DriverExtProps(ctypes.Structure):
    _fields_ = [("name", c_char * 256), ("version", c_uint32)]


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


def probe_level_zero() -> dict:
    rep = {"ze_loaded": False, "ze_init": None, "drivers": [],
           "devices": [], "graph_extension": False, "error": None}
    try:
        ze = _load_ze()
        rep["ze_loaded"] = True
        ze.zeInit.argtypes = [c_uint32]
        ze.zeInit.restype = c_uint32
        ze.zeDriverGet.argtypes = [POINTER(c_uint32), POINTER(c_void_p)]
        ze.zeDriverGet.restype = c_uint32
        ze.zeDriverGetExtensionProperties.argtypes = [
            c_void_p, POINTER(c_uint32), POINTER(_DriverExtProps)]
        ze.zeDriverGetExtensionProperties.restype = c_uint32
        ze.zeDriverGetExtensionFunctionAddress.argtypes = [
            c_void_p, ctypes.c_char_p, POINTER(c_void_p)]
        ze.zeDriverGetExtensionFunctionAddress.restype = c_uint32
        ze.zeDeviceGet.argtypes = [c_void_p, POINTER(c_uint32), POINTER(c_void_p)]
        ze.zeDeviceGet.restype = c_uint32
        ze.zeDeviceGetProperties.argtypes = [c_void_p, c_void_p]
        ze.zeDeviceGetProperties.restype = c_uint32
        st = ze.zeInit(0)
        rep["ze_init"] = hex(st)
        if st != 0:
            rep["error"] = f"zeInit -> {hex(st)}"
            return rep
        n = c_uint32(0)
        ze.zeDriverGet(byref(n), None)
        drivers = (c_void_p * n.value)()
        ze.zeDriverGet(byref(n), drivers)
        for di, d in enumerate(drivers):
            cn = c_uint32(0)
            exts = []
            if ze.zeDriverGetExtensionProperties(d, byref(cn), None) == 0 and cn.value:
                arr = (_DriverExtProps * cn.value)()
                if ze.zeDriverGetExtensionProperties(d, byref(cn), arr) == 0:
                    exts = sorted({bytes(e.name).split(b"\0")[0].decode(errors="replace")
                                   for e in arr})
            graph_ptr = None
            for token in GRAPH_EXTS:
                p = c_void_p()
                if ze.zeDriverGetExtensionFunctionAddress(d, token, byref(p)) == 0 and p.value:
                    graph_ptr = hex(p.value)
                    break
            rep["drivers"].append({
                "index": di,
                "extensions": exts,
                "has_graph_extension": graph_ptr is not None,
                "graph_extension_ptr": graph_ptr,
            })
            if graph_ptr:
                rep["graph_extension"] = True
            dn = c_uint32(0)
            ze.zeDeviceGet(d, byref(dn), None)
            devs = (c_void_p * dn.value)()
            ze.zeDeviceGet(d, byref(dn), devs)
            for dev in devs:
                props = _DeviceProperties()
                props.stype = 0x3
                if ze.zeDeviceGetProperties(dev, byref(props)) != 0:
                    continue
                did = int(props.deviceId)
                name = bytes(props.name).split(b"\0")[0].decode(errors="replace")
                rep["devices"].append({
                    "driver_index": di,
                    "vendor_id": hex(int(props.vendorId)),
                    "device_id": hex(did),
                    "name": name,
                    "known_target": KNOWN_DEVICES.get(did),
                })
    except Exception as exc:  # noqa: BLE001
        rep["error"] = f"{type(exc).__name__}: {exc}"
    return rep


def _npux_smoke() -> dict:
    """可选：同目录仓库存在时探测 npux Runtime / Compiler / 最小图编译。"""
    out = {"available": False}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        import numpy as np
        from npux import vcl
        from npux.frontend.ir_export import export_ir
        from npux.ir import GraphBuilder
        from npux.targets import resolve_target
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"import: {type(exc).__name__}: {exc}"
        return out
    out["available"] = True
    try:
        t = resolve_target()
        out["resolved_target"] = {
            "platform": t.platform, "name": t.name,
            "device_id": hex(t.device_id), "tiles": t.tiles,
        }
    except Exception as exc:  # noqa: BLE001
        out["resolve_error"] = f"{type(exc).__name__}: {exc}"
        return out
    try:
        gb = GraphBuilder("probe")
        gb.add_input("x", (1, 4, 4), "float16")
        gb.set_shape("y", (1, 4, 4), "float16")
        gb.add_op("Relu", ["x"], ["y"], name="relu")
        gb.add_output("y", (1, 4, 4), "float16")
        xml, weights = export_ir(gb.build(), weight_dtype="float16")
        c = vcl.Compiler()
        try:
            blob = c.compile(
                xml, weights,
                [vcl.TensorSpec(0, "f16", 3)], [vcl.TensorSpec(0, "f16", 3)],
            )
            import re
            m = re.search(rb"compiler=[0-9.]+;npu=[0-9]+[^\x00]*", blob)
            out["compiler"] = {
                "ok": True,
                "target": c.info.target,
                "device_id": hex(c.info.device_id),
                "tiles": c.info.tiles,
                "version": f"{c.info.version[0]}.{c.info.version[1]}",
                "blob_bytes": len(blob),
                "compat": m.group(0).decode(errors="replace") if m else None,
            }
        finally:
            c.close()
    except Exception as exc:  # noqa: BLE001
        out["compiler"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        from npux.zero import Runtime
        rt = Runtime()
        out["runtime"] = {"ok": True}
    except Exception as exc:  # noqa: BLE001
        out["runtime"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return out


def main():
    rep = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "level_zero": probe_level_zero(),
        "npux": _npux_smoke(),
    }
    json_only = "--json" in sys.argv
    out_path = None
    for arg in sys.argv[1:]:
        if arg.startswith("--out="):
            out_path = arg.split("=", 1)[1]
    text = json.dumps(rep, ensure_ascii=False, indent=2)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as fp:
            fp.write(text)
    if json_only:
        print(text)
        return
    lz = rep["level_zero"]
    print(f"Level Zero: loaded={lz['ze_loaded']} init={lz['ze_init']} "
          f"graph_ext={lz['graph_extension']} error={lz['error']}")
    for d in lz["devices"]:
        print(f"  device {d['device_id']} vendor={d['vendor_id']} "
              f"name={d['name']!r} known_target={d['known_target']}")
    for dr in lz["drivers"]:
        print(f"  driver[{dr['index']}]: exts={len(dr['extensions'])} "
              f"graph={dr['has_graph_extension']} "
              f"sample={dr['extensions'][:8]}")
    nx = rep["npux"]
    print(f"npux: {json.dumps(nx, ensure_ascii=False)}")
    if out_path:
        print("saved ->", out_path)


if __name__ == "__main__":
    main()
"""PoC 01 — 完全绕开 OpenVINO runtime，直接用 VCL C API 把 IR 编译成 blob。

流程：
  1. 用 ov.save_model 生成一份标准 OpenVINO IR（xml + bin），仅当作"输入素材"
  2. 按 vcl.h 规定的字节布局拼出 modelIRData
  3. ctypes 调 vclCompilerCreate / vclExecutableCreate / vclExecutableGetSerializableBlob
  4. 不加载 openvino.dll，不创建 ov::Core

如果这里能拿到 blob，说明后端的第一块基石成立：编译器是可被我方代码驱动的独立组件。
"""

import ctypes
import io
import os
import struct
import sys
import time
from ctypes import (POINTER, c_char_p, c_int, c_uint8, c_uint16, c_uint32,
                    c_uint64, c_void_p)

import numpy as np

LIBS = os.path.join(os.path.dirname(sys.executable), "..", "Lib", "site-packages", "openvino", "libs")
LIBS = os.path.abspath(LIBS)
LOADER = os.path.join(LIBS, "openvino_intel_npu_compiler_loader.dll")

VCL_RESULT = {
    0: "SUCCESS",
    0x70000002: "OUT_OF_MEMORY",
    0x78000003: "UNSUPPORTED_FEATURE",
    0x78000004: "INVALID_ARGUMENT",
    0x78000005: "INVALID_NULL_HANDLE",
    0x78000006: "IO",
    0x78000007: "INVALID_IR",
    0x7FFFFFFE: "UNKNOWN",
}


def r(x):
    return VCL_RESULT.get(x & 0xFFFFFFFF, hex(x & 0xFFFFFFFF))


class VclVersion(ctypes.Structure):
    _fields_ = [("major", c_uint16), ("minor", c_uint16)]


class VclCompilerProperties(ctypes.Structure):
    _fields_ = [("id", c_char_p), ("version", VclVersion), ("supportedOpsets", c_uint32)]


class VclCompilerDesc(ctypes.Structure):
    _fields_ = [("version", VclVersion), ("debugLevel", c_int)]


class VclDeviceDesc(ctypes.Structure):
    _fields_ = [("size", c_uint64), ("deviceID", c_uint32),
                ("revision", c_uint16), ("tileCount", c_uint32)]


class VclExecutableDesc(ctypes.Structure):
    _fields_ = [("modelIRData", POINTER(c_uint8)), ("modelIRSize", c_uint64),
                ("options", c_char_p), ("optionsSize", c_uint64)]


def pack_ir(xml_bytes: bytes, weights_bytes: bytes, ver: VclVersion) -> bytes:
    """vcl.h 规定的 in-memory IR 布局：
       [version 4B][numOfElements u32][xmlSize u64][xml][weightsSize u64][weights]"""
    head = struct.pack("<HHI", ver.major, ver.minor, 2)
    body = struct.pack("<Q", len(xml_bytes)) + xml_bytes
    body += struct.pack("<Q", len(weights_bytes)) + weights_bytes
    return head + body


def build_ir(tmpdir: str):
    """造一个真实的小模型并保存为 IR。这里用 OpenVINO 仅作为 IR 生成器。"""
    import openvino as ov
    from openvino import opset13 as ops

    x = ops.parameter([1, 64, 512], np.float16, name="x")
    w = ops.constant(np.random.randn(512, 512).astype(np.float16))
    y = ops.relu(ops.matmul(x, w, False, False), name="y")
    model = ov.Model([y], [x], "poc_mlp")
    xml_path = os.path.join(tmpdir, "m.xml")
    ov.save_model(model, xml_path, compress_to_fp16=False)
    with open(xml_path, "rb") as f:
        xml = f.read()
    with open(os.path.join(tmpdir, "m.bin"), "rb") as f:
        wbin = f.read()
    return xml, wbin


def main():
    if not os.path.exists(LOADER):
        raise SystemExit(f"loader not found: {LOADER}")

    os.add_dll_directory(LIBS)
    lib = ctypes.CDLL(LOADER)
    print(f"loaded {os.path.basename(LOADER)}")

    # --- version ---
    cv, pv = VclVersion(), VclVersion()
    lib.vclGetVersion.argtypes = [POINTER(VclVersion), POINTER(VclVersion)]
    st = lib.vclGetVersion(ctypes.byref(cv), ctypes.byref(pv))
    print(f"vclGetVersion -> {r(st)}   compiler={cv.major}.{cv.minor}  profiling={pv.major}.{pv.minor}")

    # --- compiler ---
    cdesc = VclCompilerDesc()
    cdesc.version = cv
    cdesc.debugLevel = 1  # VCL_LOG_ERROR

    ddesc = VclDeviceDesc()
    ddesc.size = ctypes.sizeof(VclDeviceDesc)
    ddesc.deviceID = 0x7D1D   # Meteor Lake NPU3720
    ddesc.revision = 0xFFFF   # unknown
    ddesc.tileCount = 2
    print(f"VclDeviceDesc size={ddesc.size} (expect 24)")

    compiler = c_void_p()
    log = c_void_p()
    lib.vclCompilerCreate.argtypes = [POINTER(VclCompilerDesc), POINTER(VclDeviceDesc),
                                      POINTER(c_void_p), POINTER(c_void_p)]
    st = lib.vclCompilerCreate(ctypes.byref(cdesc), ctypes.byref(ddesc),
                               ctypes.byref(compiler), ctypes.byref(log))
    print(f"vclCompilerCreate -> {r(st)}  handle={compiler.value}")
    if st != 0:
        if log:
            lib.vclLogHandleGetString.argtypes = [c_void_p, POINTER(ctypes.c_size_t), c_char_p]
            n = ctypes.c_size_t(0)
            lib.vclLogHandleGetString(log, ctypes.byref(n), None)
            buf = ctypes.create_string_buffer(n.value + 1)
            lib.vclLogHandleGetString(log, ctypes.byref(n), buf)
            print("log:", buf.value.decode(errors="replace")[:2000])
        raise SystemExit(1)

    # --- 打印支持的编译选项，了解可调开关 ---
    try:
        lib.vclGetCompilerSupportedOptions.argtypes = [c_void_p, c_char_p, POINTER(c_uint64)]
        sz = c_uint64(0)
        lib.vclGetCompilerSupportedOptions(compiler, None, ctypes.byref(sz))
        obuf = ctypes.create_string_buffer(sz.value + 1)
        lib.vclGetCompilerSupportedOptions(compiler, obuf, ctypes.byref(sz))
        opts = obuf.value.decode(errors="replace")
        print(f"compiler options ({len(opts)} chars): {opts[:600]}")
    except Exception as e:
        print("options query failed:", e)

    # --- 编译器属性：拼 IR 用的版本号来自这里，不是 vclGetVersion ---
    props = VclCompilerProperties()
    lib.vclCompilerGetProperties.argtypes = [c_void_p, POINTER(VclCompilerProperties)]
    st = lib.vclCompilerGetProperties(compiler, ctypes.byref(props))
    print(f"vclCompilerGetProperties -> {r(st)}  id={props.id}  "
          f"version={props.version.major}.{props.version.minor}  opsets={props.supportedOpsets}")
    cv = props.version

    # --- 编译 ---
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        xml, wbin = build_ir(td)
    print(f"IR: xml={len(xml)}B  weights={len(wbin)}B")

    payload = pack_ir(xml, wbin, cv)
    print(f"modelIRData = {len(payload)}B  head={payload[:16].hex()}")

    arr = (c_uint8 * len(payload)).from_buffer_copy(payload)
    # options 必须带 IO 描述：--inputs_precisions/--inputs_layouts/--outputs_*
    # 格式来自 model_serializer.cpp: 0 是 Parameter/Result 序号
    opts = (b'--inputs_precisions="0:FP16" --inputs_layouts="0:CHW" '
            b'--outputs_precisions="0:FP16" --outputs_layouts="0:CHW"')
    print(f"options: {opts.decode()}")

    edesc = VclExecutableDesc()
    edesc.modelIRData = ctypes.cast(arr, POINTER(c_uint8))
    edesc.modelIRSize = len(payload)
    edesc.options = opts
    edesc.optionsSize = len(opts)

    exe = c_void_p()
    lib.vclExecutableCreate.argtypes = [c_void_p, VclExecutableDesc, POINTER(c_void_p)]
    t = time.time()
    st = lib.vclExecutableCreate(compiler, edesc, ctypes.byref(exe))
    dt = time.time() - t
    print(f"vclExecutableCreate -> {r(st)}  {dt*1000:.0f} ms  exe={exe.value}")
    if st != 0:
        lib.vclExecutableDestroy.argtypes = [c_void_p]
        lib.vclCompilerDestroy.argtypes = [c_void_p]
        lib.vclCompilerDestroy(compiler)
        raise SystemExit(1)

    # --- 取 blob ---
    lib.vclExecutableGetSerializableBlob.argtypes = [c_void_p, POINTER(c_uint8), POINTER(c_uint64)]
    bsz = c_uint64(0)
    st = lib.vclExecutableGetSerializableBlob(exe, None, ctypes.byref(bsz))
    print(f"blob size query -> {r(st)}  size={bsz.value}")

    bbuf = (c_uint8 * bsz.value)()
    st = lib.vclExecutableGetSerializableBlob(exe, bbuf, ctypes.byref(bsz))
    blob = bytes(bytearray(bbuf[:bsz.value]))
    print(f"blob fetch -> {r(st)}  got={len(blob)}B  magic={blob[:8].hex()}")

    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "probe", "poc_vcl.blob")
    with open(out, "wb") as f:
        f.write(blob)
    print(f"written -> {out}")

    # --- 兼容性描述，用于后续缓存 key ---
    try:
        lib.vclExecutableGetCompatibilityString.argtypes = [c_void_p, c_char_p, POINTER(c_uint64)]
        csz = c_uint64(0)
        lib.vclExecutableGetCompatibilityString(exe, None, ctypes.byref(csz))
        cbuf = ctypes.create_string_buffer(csz.value + 1)
        lib.vclExecutableGetCompatibilityString(exe, cbuf, ctypes.byref(csz))
        print("compat:", cbuf.value.decode(errors="replace")[:300])
    except Exception as e:
        print("compat query failed:", e)

    lib.vclExecutableDestroy.argtypes = [c_void_p]
    lib.vclCompilerDestroy.argtypes = [c_void_p]
    lib.vclExecutableDestroy(exe)
    lib.vclCompilerDestroy(compiler)
    print("done.")


if __name__ == "__main__":
    main()

"""VCL（VPUX Compiler Library）绑定。

把 Intel NPU 的 VCL 编译器当成独立 C 库来用：
  IR(xml+weights) → vclExecutableCreate → blob(ELF64)

不依赖 openvino.dll / ov::Core / npu plugin。

关键约定（踩过的坑）：
  * IR 包头里的版本号必须是 vclCompilerGetProperties 返回的 compiler version，
    不是 vclGetVersion 返回的 API 版本，否则一律 INVALID_IR。
  * options 必须带 IO 描述，格式见 model_serializer.cpp:
    --inputs_precisions="0:FP16" --inputs_layouts="0:CHW" ...
"""

from __future__ import annotations

import ctypes
import os
import struct
from ctypes import POINTER, c_char_p, c_int, c_uint8, c_uint16, c_uint32, c_uint64, c_void_p
from dataclasses import dataclass, field

from .targets import NpuTarget, parse_target, resolve_target, target_by_device_id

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


def result_name(code: int) -> str:
    return VCL_RESULT.get(code & 0xFFFFFFFF, hex(code & 0xFFFFFFFF))


class VclError(RuntimeError):
    def __init__(self, where: str, code: int, log: str = ""):
        self.where = where
        self.code = code
        msg = f"{where} failed: {result_name(code)}"
        if log:
            msg += f"\n{log}"
        super().__init__(msg)


# ---------------------------------------------------------------- 结构体


class _Version(ctypes.Structure):
    _fields_ = [("major", c_uint16), ("minor", c_uint16)]


class _CompilerDesc(ctypes.Structure):
    _fields_ = [("version", _Version), ("debugLevel", c_int)]


class _DeviceDesc(ctypes.Structure):
    _fields_ = [("size", c_uint64), ("deviceID", c_uint32),
                ("revision", c_uint16), ("tileCount", c_uint32)]


class _ExecutableDesc(ctypes.Structure):
    _fields_ = [("modelIRData", POINTER(c_uint8)), ("modelIRSize", c_uint64),
                ("options", c_char_p), ("optionsSize", c_uint64)]


class _CompilerProperties(ctypes.Structure):
    _fields_ = [("id", c_char_p), ("version", _Version), ("supportedOpsets", c_uint32)]


# ---------------------------------------------------------------- 常量

LOG_ERROR = 1

PRECISION_STR = {
    "f16": "FP16", "float16": "FP16",
    "f32": "FP32", "float32": "FP32",
    "f64": "FP64", "bf16": "BF16",
    "u8": "U8", "uint8": "U8",
    "i8": "I8", "int8": "I8",
    "u4": "U4", "i4": "I4",
    "nf4": "NF4",
}

LAYOUT_BY_RANK = {0: "**SCALAR**", 1: "C", 2: "NC", 3: "CHW", 4: "NCHW", 5: "NCDHW"}


@dataclass
class TensorSpec:
    """编译期给编译器描述一个输入/输出。index 是在 Parameter/Result 列表里的序号。"""
    index: int
    precision: str          # "f16" / "f32" / "u8" ...
    rank: int

    def layout(self) -> str:
        return LAYOUT_BY_RANK.get(self.rank, "BLOCKED")

    def precision_str(self) -> str:
        return PRECISION_STR.get(self.precision.lower(), self.precision.upper())


@dataclass
class CompilerInfo:
    id: str
    version: tuple[int, int]
    supported_opsets: int
    vcl_api: tuple[int, int]
    options: list[str] = field(default_factory=list)
    target: str | None = None
    device_id: int | None = None
    tiles: int | None = None


def default_library_dir() -> str:
    """默认用 pip 包里的编译器（和 openvino.dll 同目录，自带 tbb 依赖）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(here, "..", ".venv", "Lib", "site-packages", "openvino", "libs"),
        os.path.join(os.environ.get("OV_NPU_LIBS", ""), ""),
    ):
        p = os.path.abspath(cand)
        if os.path.exists(os.path.join(p, "openvino_intel_npu_compiler_loader.dll")):
            return p
    raise FileNotFoundError(
        "找不到 openvino_intel_npu_compiler_loader.dll，请设置 OV_NPU_LIBS 指向含该 DLL 的目录"
    )


class Compiler:
    """一个 VCL 编译器实例。构造一次，可重复编译多个模型。"""

    def __init__(self, device_id: int | None = None, tiles: int | None = None,
                 revision: int = 0xFFFF, lib_dir: str | None = None,
                 debug_level: int = LOG_ERROR, target: str | NpuTarget | None = None):
        """创建编译器实例。

        target 可为 :class:`NpuTarget` / 平台号（``"4000"``）/ PCI device id，
        未指定时按 ``NPUX_NPU_TARGET`` → 本机 Level Zero 设备 → 3720 解析。
        显式传入的 device_id / tiles 优先于 target 默认值（兼容旧调用）。
        """
        if target is not None:
            t = parse_target(target)
            if device_id is None:
                device_id = t.device_id
            if tiles is None:
                tiles = t.tiles
            # 显式 device_id 与 target 不一致时，以 device_id 反查结果为准，
            # 避免元数据把实际编译目标写错。
            actual = target_by_device_id(device_id)
            if actual is not None:
                t = actual
        elif device_id is not None:
            t = target_by_device_id(device_id)
            if tiles is None:
                tiles = t.tiles if t is not None else 2
        else:
            t = resolve_target()
            device_id = t.device_id
            if tiles is None:
                tiles = t.tiles
        self.target: NpuTarget | None = t
        self.device_id = int(device_id)
        self.lib_dir = lib_dir or default_library_dir()
        tiles = int(os.environ.get("NPUX_TILES", tiles))
        self._dll_dir_handle = os.add_dll_directory(self.lib_dir)
        self._lib = ctypes.CDLL(os.path.join(
            self.lib_dir, "openvino_intel_npu_compiler_loader.dll"))
        self._bind()
        self._compiler: c_void_p | None = None
        self._log: c_void_p | None = None

        api_c, api_p = _Version(), _Version()
        self._lib.vclGetVersion(ctypes.byref(api_c), ctypes.byref(api_p))
        self.vcl_api = (api_c.major, api_c.minor)

        cdesc = _CompilerDesc()
        cdesc.version = api_c
        cdesc.debugLevel = debug_level
        ddesc = _DeviceDesc()
        ddesc.size = ctypes.sizeof(_DeviceDesc)
        ddesc.deviceID = device_id
        ddesc.revision = revision
        ddesc.tileCount = tiles

        compiler, log = c_void_p(), c_void_p()
        st = self._lib.vclCompilerCreate(ctypes.byref(cdesc), ctypes.byref(ddesc),
                                         ctypes.byref(compiler), ctypes.byref(log))
        if st != 0:
            raise VclError("vclCompilerCreate", st, self._read_log(log))
        self._compiler, self._log = compiler, log

        props = _CompilerProperties()
        st = self._lib.vclCompilerGetProperties(self._compiler, ctypes.byref(props))
        if st != 0:
            raise VclError("vclCompilerGetProperties", st, self._read_log())
        self.info = CompilerInfo(
            id=(props.id or b"").decode(errors="replace"),
            version=(props.version.major, props.version.minor),
            supported_opsets=props.supportedOpsets,
            vcl_api=self.vcl_api,
            options=self._query_options(),
            target=t.platform if t is not None else None,
            device_id=self.device_id,
            tiles=tiles,
        )

    # ---------------------------------------------------------- 内部

    def _bind(self):
        L = self._lib
        L.vclGetVersion.argtypes = [POINTER(_Version), POINTER(_Version)]
        L.vclGetVersion.restype = c_uint32
        L.vclCompilerCreate.argtypes = [POINTER(_CompilerDesc), POINTER(_DeviceDesc),
                                        POINTER(c_void_p), POINTER(c_void_p)]
        L.vclCompilerCreate.restype = c_uint32
        L.vclCompilerDestroy.argtypes = [c_void_p]
        L.vclCompilerGetProperties.argtypes = [c_void_p, POINTER(_CompilerProperties)]
        L.vclExecutableCreate.argtypes = [c_void_p, _ExecutableDesc, POINTER(c_void_p)]
        L.vclExecutableCreate.restype = c_uint32
        L.vclExecutableDestroy.argtypes = [c_void_p]
        L.vclExecutableGetSerializableBlob.argtypes = [c_void_p, POINTER(c_uint8), POINTER(c_uint64)]
        L.vclExecutableGetSerializableBlob.restype = c_uint32
        L.vclLogHandleGetString.argtypes = [c_void_p, POINTER(ctypes.c_size_t), c_char_p]
        L.vclGetCompilerSupportedOptions.argtypes = [c_void_p, c_char_p, POINTER(c_uint64)]
        # QueryNetwork：查「哪些层能落在 NPU 上」。签名是 3 参数，
        # IR 已经在 desc.modelIRData 里，不要再单独传 modelIR（那样会 bad allocation）。
        L.vclQueryNetworkCreate.argtypes = [c_void_p, c_void_p, POINTER(c_void_p)]
        L.vclQueryNetworkCreate.restype = c_uint32
        L.vclQueryNetwork.argtypes = [c_void_p, c_char_p, POINTER(c_uint64)]
        L.vclQueryNetwork.restype = c_uint32
        L.vclQueryNetworkDestroy.argtypes = [c_void_p]

    def _read_log(self, log: c_void_p | None = None) -> str:
        log = log or self._log
        if not log:
            return ""
        n = ctypes.c_size_t(0)
        self._lib.vclLogHandleGetString(log, ctypes.byref(n), None)
        if not n.value:
            return ""
        buf = ctypes.create_string_buffer(n.value + 1)
        self._lib.vclLogHandleGetString(log, ctypes.byref(n), buf)
        return buf.value.decode(errors="replace")

    def _query_options(self) -> list[str]:
        try:
            n = c_uint64(0)
            self._lib.vclGetCompilerSupportedOptions(self._compiler, None, ctypes.byref(n))
            if not n.value:
                return []
            buf = ctypes.create_string_buffer(n.value + 1)
            self._lib.vclGetCompilerSupportedOptions(self._compiler, buf, ctypes.byref(n))
            return [x for x in buf.value.decode(errors="replace").split() if x]
        except Exception:
            return []

    # ---------------------------------------------------------- 公开

    @staticmethod
    def pack_ir(xml: bytes, weights: bytes, version: tuple[int, int]) -> bytes:
        """vcl.h 规定的 in-memory IR 布局。"""
        head = struct.pack("<HHI", version[0], version[1], 2)
        body = struct.pack("<Q", len(xml)) + xml
        body += struct.pack("<Q", len(weights)) + weights
        return head + body

    @staticmethod
    def build_options(inputs: list[TensorSpec], outputs: list[TensorSpec],
                      extra: list[str] | None = None) -> bytes:
        def fmt(tag: str, specs: list[TensorSpec], attr: str) -> str:
            parts = []
            for s in specs:
                v = s.precision_str() if attr == "precision" else s.layout()
                parts.append(f"{s.index}:{v}")
            return f'--{tag}="{ " ".join(parts) }"'

        pieces = [
            fmt("inputs_precisions", inputs, "precision"),
            fmt("inputs_layouts", inputs, "layout"),
            fmt("outputs_precisions", outputs, "precision"),
            fmt("outputs_layouts", outputs, "layout"),
        ]
        if extra:
            pieces.extend(extra)
        return " ".join(pieces).encode()

    def query_network(self, xml: bytes, weights: bytes,
                      inputs: list[TensorSpec], outputs: list[TensorSpec],
                      extra_options: list[str] | None = None) -> list:
        """查这张图里哪些层能落在 NPU 上，返回层名列表。

        这就是官方 API 里的 QueryNetwork：不编译、不出 blob，只回答「支不支持」。
        返回的字符串形如 `<a></b></b/c>`，层名对应 IR 里的 layer name。
        空列表表示整图都不受支持。
        """
        payload = self.pack_ir(xml, weights, self.info.version)
        opts = self.build_options(inputs, outputs, extra_options)

        arr = (c_uint8 * len(payload)).from_buffer_copy(payload)
        desc = _ExecutableDesc()
        desc.modelIRData = ctypes.cast(arr, POINTER(c_uint8))
        desc.modelIRSize = len(payload)
        desc.options = opts
        desc.optionsSize = len(opts)

        handle = c_void_p()
        st = self._lib.vclQueryNetworkCreate(
            self._compiler, ctypes.c_void_p(ctypes.addressof(desc)), ctypes.byref(handle))
        if st != 0:
            raise VclError("vclQueryNetworkCreate", st, self._read_log())
        try:
            n = c_uint64(0)
            st = self._lib.vclQueryNetwork(handle, None, ctypes.byref(n))
            if st != 0:
                raise VclError("vclQueryNetwork(size)", st, self._read_log())
            if not n.value:
                return []
            buf = ctypes.create_string_buffer(n.value + 1)
            st = self._lib.vclQueryNetwork(handle, buf, ctypes.byref(n))
            if st != 0:
                raise VclError("vclQueryNetwork(data)", st, self._read_log())
            txt = buf.value.decode(errors="replace")
        finally:
            self._lib.vclQueryNetworkDestroy(handle)

        import re
        names = []
        for m in re.findall(r"<([^<>]+)>", txt):
            m = m.strip().lstrip("/")
            if m:
                names.append(m)
        return names

    def compile(self, xml: bytes, weights: bytes,
                inputs: list[TensorSpec], outputs: list[TensorSpec],
                extra_options: list[str] | None = None) -> bytes:
        """把 IR 编译成 blob。"""
        payload = self.pack_ir(xml, weights, self.info.version)
        opts = self.build_options(inputs, outputs, extra_options)

        arr = (c_uint8 * len(payload)).from_buffer_copy(payload)
        desc = _ExecutableDesc()
        desc.modelIRData = ctypes.cast(arr, POINTER(c_uint8))
        desc.modelIRSize = len(payload)
        desc.options = opts
        desc.optionsSize = len(opts)

        exe = c_void_p()
        st = self._lib.vclExecutableCreate(self._compiler, desc, ctypes.byref(exe))
        if st != 0:
            raise VclError("vclExecutableCreate", st, self._read_log())

        try:
            size = c_uint64(0)
            st = self._lib.vclExecutableGetSerializableBlob(exe, None, ctypes.byref(size))
            if st != 0:
                raise VclError("vclExecutableGetSerializableBlob(size)", st, self._read_log())
            buf = (c_uint8 * size.value)()
            st = self._lib.vclExecutableGetSerializableBlob(exe, buf, ctypes.byref(size))
            if st != 0:
                raise VclError("vclExecutableGetSerializableBlob(data)", st, self._read_log())
            return bytes(bytearray(buf[: size.value]))
        finally:
            self._lib.vclExecutableDestroy(exe)

    def close(self):
        if self._compiler:
            self._lib.vclCompilerDestroy(self._compiler)
            self._compiler = None
        if self._dll_dir_handle:
            self._dll_dir_handle.close()
            self._dll_dir_handle = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

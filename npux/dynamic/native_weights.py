"""G4：原生权重文件直接挂载（ONNX / safetensors / pth / gguf）。

设计目标
--------
* **不重打包**：原生权重文件本身就可以作为权重来源，不再强制先把权重写进
  ``weights.bin``。挂载型 manifest 只记录权重布局（offset/nbytes/shape）和
  原生来源，磁盘上不生成第二份权重副本。
* **零复制读取**：safetensors / gguf 用只读 ``mmap`` 直接切片，ONNX initializer
  用 protobuf 里的 raw_data 缓冲视图，pth 用 CPU tensor 的 numpy 视图；
  只有需要 dtype 转换（f32→f16、bf16、量化块反量化）或布局变换（SDXL 3×3
  空间转置）时才按张量逐个转换，峰值额外内存只有一个张量。
* **一份 DRAM 池**：运行时把原生张量一次性灌入 ``zeMemAllocHost`` 共享池
  （同 dtype 走 memcpy 直拷；转换型按张量转换后写入），NPU 图零拷贝绑定池内
  偏移，CPU/XPU staging 侧通过 ``weight_view()`` 读同一块池内存，不再有第二份全量副本。
"""
from __future__ import annotations

import json
import mmap
import os
import struct
from typing import Iterable

import numpy as np

_ST_DTYPES = {
    "F64": ("float64", np.float64),
    "F32": ("float32", np.float32),
    "F16": ("float16", np.float16),
    "BF16": ("bfloat16", None),
    "I64": ("int64", np.int64),
    "I32": ("int32", np.int32),
    "I16": ("int16", np.int16),
    "I8": ("int8", np.int8),
    "U8": ("uint8", np.uint8),
    "BOOL": ("bool", np.bool_),
}

_ONNX_DTYPES = {
    1: ("float32", np.float32),      # FLOAT
    2: ("uint8", np.uint8),          # UINT8
    3: ("int8", np.int8),            # INT8
    4: ("uint16", np.uint16),        # UINT16
    5: ("int16", np.int16),          # INT16
    6: ("int32", np.int32),          # INT32
    7: ("int64", np.int64),          # INT64
    9: ("bool", np.bool_),           # BOOL
    10: ("float16", np.float16),     # FLOAT16
    11: ("float64", np.float64),     # DOUBLE
    12: ("uint32", np.uint32),       # UINT32
    13: ("uint64", np.uint64),       # UINT64
    16: ("bfloat16", None),          # BFLOAT16
}

_GGUF_DTYPE = {0: "float32", 1: "float16", 30: "bfloat16"}
_GGUF_NP = {
    "float32": np.float32,
    "float16": np.float16,
}


def _prod(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _unwrap_state_dict(obj):
    if not isinstance(obj, dict):
        return obj
    for key in ("state_dict", "model_state_dict", "model", "module", "net"):
        inner = obj.get(key)
        if isinstance(inner, dict) and inner and all(hasattr(v, "shape") for v in inner.values()):
            return inner
    return obj


class NativeWeightError(ValueError):
    """原生权重挂载错误。"""


class NativeWeightSource:
    """原生权重文件的只读张量索引 + 视图/灌池接口。

    支持 ``.onnx``、``.safetensors``、``.gguf``、``.pth/.pt/.ckpt``。
    构造后只解析索引/header，不整份复制权重；``view()`` 返回零拷贝视图
    （量化/bf16 等需要转换的张量在调用时才解码）。
    """

    def __init__(self, path: str, fmt: str | None = None):
        self.path = os.path.abspath(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"原生权重文件不存在：{self.path}")
        self.fmt = (fmt or self._detect_format(self.path)).lower()
        self.file_size = os.path.getsize(self.path)
        self._mm: mmap.mmap | None = None
        self._file = None
        self._tensors: dict[str, dict] = {}
        self._cache: dict[str, np.ndarray] = {}
        if self.fmt in ("safetensors", "sft"):
            self._load_safetensors()
            self.fmt = "safetensors"
        elif self.fmt == "onnx":
            self._load_onnx()
        elif self.fmt == "gguf":
            self._load_gguf()
        elif self.fmt in ("pth", "pt", "ckpt", "torch"):
            self._load_torch()
            self.fmt = "pth"
        else:
            raise NativeWeightError(f"不支持的原生权重格式：{self.fmt!r}（支持 onnx/safetensors/pth/gguf）")

    @staticmethod
    def _detect_format(path: str) -> str:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".onnx":
            return "onnx"
        if ext in (".safetensors", ".sft"):
            return "safetensors"
        if ext == ".gguf":
            return "gguf"
        if ext in (".pth", ".pt", ".ckpt", ".bin"):
            return "pth"
        # 按 magic 兜底识别
        with open(path, "rb") as f:
            head = f.read(8)
        if head[:4] == b"GGUF":
            return "gguf"
        if ext == ".json":
            raise NativeWeightError(f"{path}: 不是权重文件")
        raise NativeWeightError(f"无法识别 {path} 的权重格式（支持 onnx/safetensors/pth/gguf）")

    # ------------------------------------------------------------------ 索引
    def _load_safetensors(self):
        with open(self.path, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                raise NativeWeightError(f"{self.path} 不是 safetensors：文件不足 8 字节")
            n = struct.unpack("<Q", raw)[0]
            if n <= 0 or n > 100 * 1024 * 1024 or 8 + n > self.file_size:
                raise NativeWeightError(f"{self.path} 的 safetensors header 长度 {n} 不合理")
            header = json.loads(f.read(n).decode("utf-8"))
        f = open(self.path, "rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self._file, self._mm = f, mm
        data_start = 8 + n
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            st = str(meta.get("dtype"))
            if st not in _ST_DTYPES:
                raise NativeWeightError(f"safetensors 张量 {name} 的 dtype {st} 不支持")
            dt_name, dt_np = _ST_DTYPES[st]
            shape = tuple(int(x) for x in meta["shape"])
            begin, end = (int(x) for x in meta["data_offsets"])
            nbytes = end - begin
            elem = 2 if dt_name == "bfloat16" else np.dtype(dt_np).itemsize
            expect = _prod(shape) * elem
            if nbytes != expect:
                raise NativeWeightError(
                    f"safetensors 张量 {name} 字节数不符：header={nbytes}，期望={expect}"
                )
            self._tensors[name] = {
                "name": name, "shape": shape, "dtype": dt_name,
                "source_dtype": dt_name, "nbytes": nbytes, "raw_nbytes": nbytes,
                "offset": data_start + begin, "quantized": False,
            }

    def _load_onnx(self):
        import onnx
        from onnx import numpy_helper

        model = onnx.load(self.path, load_external_data=True)
        graph = model.graph
        for init in graph.initializer:
            name = init.name
            elem_type = int(init.data_type)
            if elem_type not in _ONNX_DTYPES:
                raise NativeWeightError(f"ONNX initializer {name} 的 data_type {elem_type} 不支持")
            dt_name, _ = _ONNX_DTYPES[elem_type]
            shape = tuple(int(x) for x in init.dims)
            try:
                arr = numpy_helper.to_array(init)
            except Exception:
                # bf16 initializer 可能走 uint16 raw_data
                if elem_type == 16 and init.raw_data:
                    u16 = np.frombuffer(init.raw_data, dtype=np.uint16)
                    arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
                    dt_name = "float32"
                else:
                    raise
            arr = np.asarray(arr)
            self._cache[name] = arr
            self._tensors[name] = {
                "name": name, "shape": shape, "dtype": dt_name,
                "source_dtype": dt_name,
                "nbytes": int(arr.nbytes), "raw_nbytes": int(arr.nbytes),
                "offset": None, "quantized": False,
            }
        if not self._tensors:
            raise NativeWeightError(f"ONNX 文件 {self.path} 里没有 initializer 权重")
        self._onnx_model = model  # 保持 raw_data 视图生命周期

    def _load_gguf(self):
        from ..formats.gguf_fmt import GGUFFile, TENSOR_TYPES

        gf = GGUFFile(self.path)
        self._gguf = gf
        self._mm = gf._mm
        self._file = gf._f
        data_start = int(gf.data_start)
        for name, info in gf.tensors.items():
            ttype = int(info["type"])
            if ttype not in TENSOR_TYPES:
                raise NativeWeightError(
                    f"gguf 张量 {name} 的类型 {ttype} 不在支持清单内"
                )
            tname, nbytes_blk, bsize = TENSOR_TYPES[ttype]
            shape = tuple(int(x) for x in info["shape"])
            n = _prod(shape)
            nb = (n + bsize - 1) // bsize
            raw_nbytes = int(nb * nbytes_blk)
            quantized = bsize != 1
            if not quantized:
                dt_name = _GGUF_DTYPE.get(ttype, "float32")
            else:
                dt_name = "float32"  # 反量化后的语义 dtype（写入时再按目标精度转换）
            self._tensors[name] = {
                "name": name, "shape": shape, "dtype": dt_name,
                "source_dtype": tname.lower(), "nbytes": n * (2 if dt_name in ("float16", "bfloat16") else 4),
                "raw_nbytes": raw_nbytes, "offset": data_start + int(info["offset"]),
                "quantized": bool(quantized), "gguf_type": ttype,
            }

    def _load_torch(self):
        import torch

        obj = torch.load(self.path, map_location="cpu", weights_only=False)
        if isinstance(obj, (torch.jit.ScriptModule, torch.jit.RecursiveScriptModule)):
            raise NativeWeightError(f"{self.path} 是 TorchScript 图而不是 state_dict，不能作为权重挂载")
        sd = _unwrap_state_dict(obj)
        if not isinstance(sd, dict) or not sd:
            raise NativeWeightError(f"{self.path} 里没有可用的 state_dict")
        self._torch_obj = obj
        for name, t in sd.items():
            if not hasattr(t, "detach"):
                continue
            td = t.detach().cpu()
            if td.is_complex():
                raise NativeWeightError(f"张量 {name} 是复数，不支持")
            td = td.contiguous()
            shape = tuple(int(x) for x in td.shape)
            if td.dtype == torch.bfloat16:
                # 保存原始 bf16 视图（uint16），需要时再转 f32
                u16 = td.view(torch.uint16).numpy()
                dt_name = "bfloat16"
                nbytes = int(shape and _prod(shape) * 2 or 2)
                self._cache[name] = u16
                self._tensors[name] = {
                    "name": name, "shape": shape, "dtype": dt_name,
                    "source_dtype": dt_name, "nbytes": nbytes, "raw_nbytes": nbytes,
                    "offset": None, "quantized": False, "bf16_u16": True,
                }
            else:
                arr = td.numpy()
                dt_name = str(arr.dtype).replace("torch.", "")
                self._cache[name] = arr
                self._tensors[name] = {
                    "name": name, "shape": shape, "dtype": dt_name,
                    "source_dtype": dt_name, "nbytes": int(arr.nbytes),
                    "raw_nbytes": int(arr.nbytes), "offset": None, "quantized": False,
                }
        if not self._tensors:
            raise NativeWeightError(f"{self.path} 的 state_dict 里没有张量")

    # ------------------------------------------------------------------ 查询
    @property
    def names(self) -> list[str]:
        return list(self._tensors)

    @property
    def tensors(self) -> dict[str, dict]:
        return dict(self._tensors)

    def __contains__(self, name: str) -> bool:
        return name in self._tensors

    def info(self, name: str) -> dict:
        if name not in self._tensors:
            raise KeyError(f"原生权重 {self.path} 里没有张量 {name!r}")
        return dict(self._tensors[name])

    def descriptor(self) -> dict:
        """轻量 JSON 描述（不含张量数据）。"""
        return {
            "format": self.fmt,
            "path": self.path,
            "file_size": self.file_size,
            "tensor_count": len(self._tensors),
        }

    # ------------------------------------------------------------------ 视图
    def _resolve(self, name: str) -> dict:
        if name in self._tensors:
            return self._tensors[name]
        raise KeyError(f"原生权重 {self.path} 里没有张量 {name!r}")

    def raw_view(self, name: str) -> np.ndarray | None:
        """返回原始字节的零拷贝视图；仅限无需解码的原始浮点/整型张量。"""
        info = self._resolve(name)
        if info.get("quantized"):
            return None
        if name in self._cache:
            arr = self._cache[name]
            if info.get("bf16_u16"):
                return arr
            return arr
        if info["offset"] is None or self._mm is None:
            return None
        dt_name = info["dtype"]
        if dt_name == "bfloat16":
            u16 = np.frombuffer(self._mm, dtype=np.uint16, count=_prod(info["shape"]),
                                 offset=int(info["offset"])).reshape(info["shape"])
            return u16
        dt_np = None
        for _st, (dn, np_dt) in _ST_DTYPES.items():
            if dn == dt_name:
                dt_np = np_dt
                break
        if dt_np is None:
            return None
        return np.frombuffer(self._mm, dtype=dt_np, count=_prod(info["shape"]),
                             offset=int(info["offset"])).reshape(info["shape"])

    def view(self, name: str, dtype: str | None = None) -> np.ndarray:
        """返回张量语义视图（零拷贝优先；bf16/量化/指定转换时按张量转换）。"""
        info = self._resolve(name)
        if info["quantized"]:
            from ..formats.gguf_fmt import dequant

            raw = self._mm[int(info["offset"]):int(info["offset"]) + int(info["raw_nbytes"])]
            n = _prod(info["shape"])
            arr = dequant(raw, int(info["gguf_type"]), n)[:n].reshape(info["shape"])
        else:
            raw = self.raw_view(name)
            if raw is None:
                raise NativeWeightError(f"无法读取原生张量 {name}")
            if info["dtype"] == "bfloat16":
                arr = (np.asarray(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                arr = raw
        if dtype is not None:
            np_dt = np.dtype(dtype)
            if arr.dtype != np_dt:
                arr = arr.astype(np_dt)
        return arr

    @staticmethod
    def transformed_shape(shape, transform) -> tuple:
        """应用挂载布局变换后的目标 shape（仅 transpose 会改变 shape）。"""
        shape = tuple(int(x) for x in shape)
        if isinstance(transform, dict) and transform.get("type") == "transpose":
            axes = tuple(int(a) for a in transform["axes"])
            if sorted(axes) != list(range(len(shape))):
                raise NativeWeightError(
                    f"权重挂载 transpose 轴 {axes!r} 与 shape {shape!r} 不匹配"
                )
            return tuple(shape[a] for a in axes)
        return shape

    def _apply_transform(self, arr: np.ndarray, transform) -> np.ndarray:
        if not transform:
            return arr
        if transform in ("spatial_transpose_3x3", "transpose_3x3") or (
            isinstance(transform, dict) and transform.get("type") == "spatial_transpose_3x3"
        ):
            if arr.ndim == 4 and tuple(arr.shape[2:]) == (3, 3):
                return np.ascontiguousarray(arr.transpose(0, 1, 3, 2))
            return arr
        if isinstance(transform, dict) and transform.get("type") == "transpose":
            axes = tuple(int(a) for a in transform["axes"])
            return np.ascontiguousarray(arr.transpose(axes))
        raise NativeWeightError(f"未知的权重挂载变换：{transform!r}")

    def write_into(self, name: str, dst: np.ndarray, transform=None) -> dict:
        """把原生张量写入目标视图 ``dst``（池内偏移的 numpy 视图）。

        同 dtype 且无布局变换时直接 memcpy 原始字节（一次拷贝，无中间副本）；
        否则按张量转换/转置后写入。返回统计 ``{"direct": bool, "bytes": int}``。
        """
        info = self._resolve(name)
        dst = np.asarray(dst)
        target_dtype = dst.dtype
        shape = tuple(int(x) for x in dst.shape)
        # spatial_transpose_3x3 只作用于 3x3 卷积核（与旧 SDXL 填池口径一致），
        # 其余权重保持无变换，走同 dtype 直拷路径。
        if transform in ("spatial_transpose_3x3", "transpose_3x3") or (
            isinstance(transform, dict) and transform.get("type") == "spatial_transpose_3x3"
        ):
            if not (len(info["shape"]) == 4 and tuple(info["shape"][2:]) == (3, 3)):
                transform = None
        expected_shape = self.transformed_shape(info["shape"], transform)
        if shape and shape != expected_shape:
            # 布局变换后的目标 shape 必须与 manifest 声明一致，避免悄悄错位
            raise NativeWeightError(
                f"原生张量 {name} 形状 {info['shape']}（变换后 {expected_shape}）"
                f"与目标布局 {shape} 不一致"
            )
        if not transform and not info.get("quantized") and info["dtype"] != "bfloat16":
            src_dt = None
            if info["dtype"] in ("float16", "float32", "float64", "int8", "uint8", "int16", "int32", "int64"):
                src_dt = np.dtype(info["dtype"])
            if src_dt is not None and np.dtype(target_dtype) == src_dt:
                raw = self.raw_view(name)
                if raw is not None and np.ascontiguousarray(raw).nbytes == dst.nbytes:
                    # 同 dtype 直拷：源视图 -> 池内存，一步完成
                    dst_u8 = dst.view(np.uint8).reshape(-1)
                    src_u8 = np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
                    dst_u8[:] = src_u8
                    return {"direct": True, "bytes": int(dst.nbytes), "source": "raw"}
        arr = self.view(name, dtype=str(np.dtype(target_dtype)))
        arr = self._apply_transform(arr, transform)
        if tuple(arr.shape) != shape:
            raise NativeWeightError(
                f"原生张量 {name} 变换后形状 {tuple(arr.shape)} != 目标 {shape}"
            )
        dst[...] = np.asarray(arr, dtype=target_dtype).reshape(shape)
        return {"direct": False, "bytes": int(dst.nbytes), "source": "converted"}

    def close(self):
        self._cache.clear()
        self._onnx_model = None
        self._torch_obj = None
        gf = getattr(self, "_gguf", None)
        self._gguf = None
        if gf is not None:
            try:
                gf.close()
            except Exception:
                pass
        mm, self._mm = getattr(self, "_mm", None), None
        fh, self._file = getattr(self, "_file", None), None
        if mm is not None:
            try:
                mm.close()
            except (BufferError, ValueError):
                pass
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def resolve_native_path(path: str, base_dir: str | None = None) -> str:
    p = str(path)
    if os.path.isabs(p):
        return p
    return os.path.abspath(os.path.join(base_dir or os.getcwd(), p))


def source_name_for_weight(w: dict) -> str:
    """权重条目对应的原生张量名：native_name > ckpt > name。"""
    return str(w.get("native_name") or w.get("ckpt") or w.get("name"))


def mount_stats_init() -> dict:
    return {
        "pool_source": None,
        "native_path": None,
        "native_format": None,
        "native_fill_s": 0.0,
        "native_weights": 0,
        "native_direct_weights": 0,
        "native_converted_weights": 0,
        "native_direct_bytes": 0,
        "native_converted_bytes": 0,
        "native_peak_temp_bytes": 0,
    }
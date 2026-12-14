"""safetensors 原生读写（零依赖）。

格式（小端）：
    u64 header_len
    header_len 字节 JSON: {"tensor_name": {"dtype":"F16","shape":[..],"data_offsets":[b,e]}, ...}
    数据区，按 data_offsets 切片

state_dict 本身不含连接关系，只有权重张量；建图必须靠 config.json + 架构构造器。
"""

import json
import struct

import numpy as np

DTYPE_MAP = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "BF16": "bfloat16",   # numpy 没有原生 bf16，单独处理
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}
NP_TO_ST = {np.dtype(v).name: k for k, v in DTYPE_MAP.items() if not isinstance(v, str)}
NP_TO_ST["bfloat16"] = "BF16"


def _bf16_to_f32(raw: bytes) -> np.ndarray:
    """bf16 高 16 位就是 f32 的高 16 位，左移 16 位后按 f32 解释。"""
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    # 四舍五入到最近偶数：加上 0x7FFF + 尾数最低位
    rounded = u32 + 0x7FFF + ((u32 >> 16) & 1)
    return (rounded >> 16).astype(np.uint16).tobytes()


def read_header(path: str) -> tuple:
    """返回 (header_dict, data_start_offset)。不读数据区，便于先看结构。"""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError(f"{path} 不是 safetensors：文件不足 8 字节")
        n = struct.unpack("<Q", raw)[0]
        if n <= 0 or n > 100 * 1024 * 1024:
            raise ValueError(f"{path} 不是 safetensors：header 长度 {n} 不合理")
        blob = f.read(n)
        if len(blob) < n:
            raise ValueError(f"{path} 截断：header 声明 {n} 字节，实际只有 {len(blob)}")
        header = json.loads(blob.decode("utf-8"))
    return header, 8 + n


def load(path: str, dtype: str = "float32") -> dict:
    """读成 {name: np.ndarray}。dtype='float32' 时 bf16/f16 都升到 f32。"""
    header, base = read_header(path)
    out = {}
    with open(path, "rb") as f:
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            st_dtype = meta["dtype"]
            begin, end = meta["data_offsets"]
            f.seek(base + begin)
            raw = f.read(end - begin)
            shape = tuple(meta["shape"])
            if st_dtype == "BF16":
                arr = _bf16_to_f32(raw).reshape(shape)
            else:
                np_dtype = DTYPE_MAP.get(st_dtype)
                if np_dtype is None:
                    raise ValueError(f"不支持的 safetensors dtype {st_dtype}（张量 {name}）")
                arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
            if dtype == "float32" and arr.dtype in (np.float16, np.float64):
                arr = arr.astype(np.float32)
            out[name] = arr
    return out


def save(path: str, tensors: dict, metadata: dict = None) -> int:
    """写出 safetensors，返回字节数。bf16 数组按 BF16 落盘。"""
    header = {}
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    chunks = []
    offset = 0
    for name, arr in tensors.items():
        # 注意：np.ascontiguousarray 会把 0 维张量升成 1 维，shape 必须先从原数组取
        src = np.asarray(arr)
        st = NP_TO_ST.get(src.dtype.name)
        if st is None:
            raise ValueError(f"无法写出 dtype {src.dtype}（张量 {name}）")
        flat = np.ascontiguousarray(src).reshape(-1)
        if st == "BF16":
            raw = _f32_to_bf16(flat)
        else:
            raw = flat.tobytes()
        header[name] = {"dtype": st, "shape": list(src.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # 对齐到 8 字节，纯属习惯，读取端不依赖
    pad = (-len(blob)) % 8
    blob += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for c in chunks:
            f.write(c)
    return 8 + len(blob) + offset


def summarize(path: str) -> dict:
    header, base = read_header(path)
    items = {k: v for k, v in header.items() if k != "__metadata__"}
    total = sum(v["data_offsets"][1] - v["data_offsets"][0] for v in items.values())
    return {"path": path, "tensors": len(items), "bytes": total,
            "data_start": base, "names": list(items)[:8],
            "metadata": header.get("__metadata__", {})}

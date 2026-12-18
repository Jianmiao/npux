"""WeightPack 存储精度编解码：bfloat16 / int8（+ per-channel scale）。

numpy 没有原生 bfloat16，所以 bf16 以 uint16 位模式存进 weights.bin；int8 权重的
per-output-channel scale 以 f32 数组追加在同一个池里，pool 条目通过
``scale_offset / scale_nbytes / scale_shape`` 引用。WeightPack.read_weight() 和
IRSegmentExecutor 用它把存储态还原成可执行的浮点数组（f32）。
"""

from __future__ import annotations

import numpy as np

from ..quant import quantize_per_channel, dequantize


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """float32/float64 → bf16 位模式 uint16（round-to-nearest-even）。"""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounded = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return (rounded >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """bf16 位模式 uint16 → float32（左移 16 位后按 f32 解释）。"""
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def encode_bf16(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(f32_to_bf16_u16(arr)).tobytes()


def decode_bf16(raw: bytes, shape) -> np.ndarray:
    n = int(np.prod(shape)) if len(shape) else 1
    u16 = np.frombuffer(raw, dtype=np.uint16, count=n)
    return bf16_u16_to_f32(u16).reshape(tuple(int(x) for x in shape)).copy()


def encode_int8(arr: np.ndarray, bits: int = 8, min_numel: int = 1):
    """2D 权重做 per-channel 对称量化，返回 ``(q_bytes, scale_bytes, rows)``。

    不满足条件（非 2D / 元素数不足 / 非浮点）返回 None，由调用方保留原精度。
    """
    a = np.asarray(arr)
    if a.ndim != 2 or a.size < int(min_numel) or not np.issubdtype(a.dtype, np.floating):
        return None
    q, s = quantize_per_channel(a.astype(np.float32, copy=False), bits=8)
    s = np.ascontiguousarray(s.astype(np.float32))
    return np.ascontiguousarray(q).tobytes(), s.tobytes(), int(q.shape[0])


def decode_int8(raw: bytes, shape, scale_raw: bytes, scale_shape=None) -> np.ndarray:
    shape = tuple(int(x) for x in shape)
    q = np.frombuffer(raw, dtype=np.int8, count=int(np.prod(shape)) if shape else 1).reshape(shape)
    s = np.frombuffer(scale_raw, dtype=np.float32)
    if scale_shape is not None:
        s = s.reshape(tuple(int(x) for x in scale_shape))
    return dequantize(q.copy(), s).astype(np.float32) if q.ndim == 2 else (q.astype(np.float32) * s)
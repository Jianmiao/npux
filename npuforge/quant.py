"""Weight-only 量化（S6）。

只量化权重，激活保持 f32/f16。NPU 原生只有 FP16/FP32/BF16/U8/I8，没有 int4，所以
int4 必须先反量化成 f16 才能喂给它 —— 省的是磁盘和带宽，不是显存（这一点和 S3 的
gguf k-quant 结论一致）。

当前实现是**离线反量化**：存 int8 + per-channel scale，加载时还原成 f32 再建图。
真正的在线省内存要把 Dequantize 写进图里（int8 权重 * scale），那要求 NPU 在卷积/矩阵乘
前接一个 Cast+Mul，S6 先不做，理由记在 roadmap。
"""

import numpy as np


def quantize_per_channel(w: np.ndarray, bits: int = 8):
    """w: (out, in) 或 (out,)。按输出通道对称量化。返回 (int8 数组, scale)。"""
    w = np.asarray(w, np.float32)
    if w.ndim == 1:
        w2 = w.reshape(-1, 1)
        qmax = (1 << (bits - 1)) - 1
        scale = np.maximum(np.abs(w2).max(axis=1, keepdims=True) / qmax, 1e-12)
        q = np.clip(np.round(w2 / scale), -qmax - 1, qmax).astype(np.int8)
        return q.reshape(w.shape), scale.reshape(-1)
    qmax = (1 << (bits - 1)) - 1
    amax = np.abs(w).max(axis=1, keepdims=True)
    scale = np.maximum(amax / qmax, 1e-12).astype(np.float32)
    q = np.clip(np.round(w / scale), -qmax - 1, qmax).astype(np.int8)
    return q, scale


def dequantize(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    q = np.asarray(q, np.int8) if q.dtype != np.int8 else q
    s = np.asarray(scale, np.float32)
    if q.ndim == 2:
        return q.astype(np.float32) * s.reshape(-1, 1)
    return q.astype(np.float32) * s


def pack_int4(q: np.ndarray) -> np.ndarray:
    """把 int8 里的 [-8,7] 两两压进一个字节（低 4 位在前）。要求最后一维为偶数。"""
    q = np.asarray(q, np.int8)
    if q.shape[-1] % 2:
        raise ValueError("int4 打包要求最后一维为偶数")
    u = (q.astype(np.int16) & 0x0F).astype(np.uint8)
    return (u[..., 0::2] | (u[..., 1::2] << 4)).astype(np.uint8)


def unpack_int4(p: np.ndarray, shape) -> np.ndarray:
    p = np.asarray(p, np.uint8)
    lo = (p & 0x0F).astype(np.int8)
    hi = ((p >> 4) & 0x0F).astype(np.int8)
    lo = np.where(lo > 7, lo - 16, lo).astype(np.int8)
    hi = np.where(hi > 7, hi - 16, hi).astype(np.int8)
    out = np.empty(shape, np.int8)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def quantize_state_dict(sd: dict, bits: int = 8, min_numel: int = 256):
    """只量化二维权重（矩阵乘的 W），1 维的 norm/bias 原样保留。

    小张量量化收益有限但误差占比高，所以给一个元素数下限。
    返回的 sd 里权重已经是**反量化后**的 f32（离线方案），`meta` 里的字节数是按真实
    存储形态算的：int4 会做 nibble 打包，所以是 0.125 字节/元素而不是 1。
    """
    out, meta = {}, {"quantized": 0, "kept": 0, "bytes_f32": 0, "bytes_q": 0, "worst_rel": 0.0}
    for k, v in sd.items():
        a = np.asarray(v)
        out[k] = a
        if a.ndim == 2 and a.size >= min_numel and a.dtype == np.float32:
            q, s = quantize_per_channel(a, bits)
            deq = dequantize(q, s)
            rel = float(np.abs(deq - a).max() / (np.abs(a).max() + 1e-12))
            out[k] = deq
            meta["quantized"] += 1
            meta["bytes_f32"] += a.nbytes
            if bits < 8 and a.shape[1] % 2 == 0:
                meta["bytes_q"] += pack_int4(q).nbytes + s.nbytes
            else:
                meta["bytes_q"] += q.nbytes + s.nbytes
            meta["worst_rel"] = max(meta["worst_rel"], rel)
        else:
            meta["kept"] += 1
    meta["worst_rel"] = round(meta["worst_rel"], 8)
    meta["ratio"] = round(meta["bytes_q"] / meta["bytes_f32"], 4) if meta["bytes_f32"] else 1.0
    return out, meta

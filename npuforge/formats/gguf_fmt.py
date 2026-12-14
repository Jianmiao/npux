"""gguf v3 解析 + 量化块反量化（自研，不依赖 gguf 包）。

职责边界（与项目约定一致）：
  只做 F16 / BF16 / F32 直读，以及 Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K 的反量化。
  IQ 系列（码本量化）和未知张量类型一律抛错，不静默降级。
  k-quant 在 NPU 上没有原生精度（硬件只有 FP16/FP32/BF16/U8/I8），
  所以解码后统一是 f16/f32，解码后不省内存、只省磁盘。

块布局（按 ggml 规范，逐字节对齐）：
  Q4_0 : d(f16,2) | qs(16)                     每块 32 值
  Q8_0 : d(f16,2) | qs(32 x i8)                每块 32 值
  Q4_K : d(f16,2) | dmin(f16,2) | scales(12) | qs(128)
  Q5_K : d(f16,2) | dmin(f16,2) | scales(12) | qh(32) | qs(128)
  Q6_K : ql(128) | qh(64) | scales(16 x i8) | d(f16,2)     ← d 在块尾
"""

import os
import struct

import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF"

# ggml tensor type -> (名字, 每块字节, 每块值数)
TENSOR_TYPES = {
    0: ("F32", 4, 1),
    1: ("F16", 2, 1),
    2: ("Q4_0", 18, 32),
    8: ("Q8_0", 34, 32),
    12: ("Q4_K", 144, 256),
    13: ("Q5_K", 176, 256),
    14: ("Q6_K", 210, 256),
    30: ("BF16", 2, 1),
}
SUPPORTED = set(TENSOR_TYPES)

# 明确不做的类型，报错时给人话
UNSUPPORTED_HINT = {
    3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
    27: "I64", 28: "F64", 29: "IQ1_M", 31: "TQ1_0", 32: "TQ2_0", 33: "MXFP4",
}

GGUF_VT = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32",
           6: "f32", 7: "bool", 8: "str", 9: "array", 10: "u64", 11: "i64", 12: "f64"}
_FMT = {"u8": "<B", "i8": "<b", "u16": "<H", "i16": "<h", "u32": "<I", "i32": "<i",
        "f32": "<f", "u64": "<Q", "i64": "<q", "f64": "<d", "bool": "<?", }


def _read_str(buf: bytearray, pos: int) -> tuple:
    n = struct.unpack_from("<Q", buf, pos)[0]
    pos += 8
    s = buf[pos:pos + n].decode("utf-8", "replace")
    return s, pos + n


def _read_value(buf: bytearray, pos: int, vt: int):
    if vt == 8:
        return _read_str(buf, pos)
    if vt == 9:
        sub = struct.unpack_from("<I", buf, pos)[0]
        cnt = struct.unpack_from("<Q", buf, pos + 4)[0]
        pos += 12
        arr = []
        for _ in range(cnt):
            v, pos = _read_value(buf, pos, sub)
            arr.append(v)
        return arr, pos
    name = GGUF_VT.get(vt)
    if name is None:
        raise ValueError(f"gguf 元数据值类型 {vt} 未知")
    fmt = _FMT[name]
    v = struct.unpack_from(fmt, buf, pos)[0]
    return v, pos + struct.calcsize(fmt)


def _get_scale_min(scales: np.ndarray, n_blocks: int) -> tuple:
    """Q4_K/Q5_K 的 12 字节里拆出 8 个 6bit scale 和 8 个 6bit min。

    位打包（每 4 字节一组的后 4 字节承担高位）：
      0 EEAAAAAA   1 FFBBBBBB   2 GGCCCCCC   3 HHDDDDDD
      4 eeaaaaaa   5 ffbbbbbb   6 ggcccccc   7 hhdddddd
      8 eeeeEEEE   9 ffffFFFF  10 ggggGGGG  11 hhhhHHHH
    """
    s = scales.reshape((n_blocks, 3, 4)).astype(np.uint8)
    d = s[:, 0, :]
    m = s[:, 1, :]
    m_d = s[:, 2, :]
    sc = np.concatenate([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], axis=-1)
    mn = np.concatenate([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], axis=-1)
    return sc.reshape((n_blocks, 8)), mn.reshape((n_blocks, 8))


def dequant(raw: bytes, ttype: int, n_elements: int) -> np.ndarray:
    """把一个张量的原始字节反量化成 float32 一维数组。"""
    if ttype not in SUPPORTED:
        hint = UNSUPPORTED_HINT.get(ttype, "未知类型")
        raise ValueError(
            f"gguf 张量类型 {ttype}({hint}) 不在支持清单内。"
            "本前端只做 F32/F16/BF16/Q8_0/Q4_0/Q4_K/Q5_K/Q6_K，"
            "IQ 系列码本量化不实现，请先用 llama.cpp 转成受支持的量化再喂进来。")
    name, nbytes, bsize = TENSOR_TYPES[ttype]

    if name == "F32":
        return np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if name == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if name == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32)

    nb = n_elements // bsize
    if nb * bsize != n_elements:
        raise ValueError(f"{name} 的张量元素数 {n_elements} 不是块大小 {bsize} 的整数倍")
    a = np.frombuffer(raw, dtype=np.uint8)[: nb * nbytes].reshape((nb, nbytes))

    if name == "Q4_0":
        d = a[:, :2].copy().view("<f2").astype(np.float32)
        qs = a[:, 2:]
        q = qs.reshape((nb, 1, 16)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 2, 1))
        q = (q & 0x0F).reshape((nb, 32)).astype(np.float32) - 8.0
        return (d * q).reshape(-1)

    if name == "Q8_0":
        d = a[:, :2].copy().view("<f2").astype(np.float32)
        q = a[:, 2:].copy().view(np.int8).astype(np.float32)
        return (d * q).reshape(-1)

    if name == "Q4_K":
        d = a[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = a[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _get_scale_min(a[:, 4:16], nb)
        qs = a[:, 16:144]
        dq = (d * sc.astype(np.float32)).reshape((nb, 8, 1))
        dm = (dmin * mn.astype(np.float32)).reshape((nb, 8, 1))
        q = qs.reshape((nb, 4, 1, 32)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
        q = (q & 0x0F).reshape((nb, 8, 32)).astype(np.float32)
        return (dq * q - dm).reshape(-1)

    if name == "Q5_K":
        d = a[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = a[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _get_scale_min(a[:, 4:16], nb)
        qh = a[:, 16:48]
        qs = a[:, 48:176]
        dq = (d * sc.astype(np.float32)).reshape((nb, 8, 1))
        dm = (dmin * mn.astype(np.float32)).reshape((nb, 8, 1))
        ql = qs.reshape((nb, 4, 1, 32)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
        ql = (ql & 0x0F).reshape((nb, 8, 32))
        # qh：每块 32 字节覆盖 256 个第 5 位，8 组各用一个移位，靠广播展开
        hb = qh.reshape((nb, 1, 1, 32)) >> np.arange(8, dtype=np.uint8).reshape((1, 1, 8, 1))
        hb = (hb & 0x01).reshape((nb, 8, 32))
        q = (ql | (hb << 4)).astype(np.float32)
        return (dq * q - dm).reshape(-1)

    if name == "Q6_K":
        ql = a[:, 0:128]
        qh = a[:, 128:192]
        sc = a[:, 192:208].copy().view(np.int8).astype(np.float32)
        d = a[:, 208:210].copy().view("<f2").astype(np.float32)
        dsc = (d * sc).reshape((nb, 16, 1))
        lo = ql.reshape((nb, 2, 1, 64)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
        lo = (lo & 0x0F).reshape((nb, 8, 32))
        hi = qh.reshape((nb, 2, 1, 32)) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape((1, 1, 4, 1))
        hi = (hi & 0x03).reshape((nb, 8, 32))
        q = (lo | (hi << 4)).astype(np.int16) - 32
        # 16 个 scale 各管 16 个值，所以 256 个值要重排成 (16, 16) 才能对上
        q = q.reshape((nb, 16, 16)).astype(np.float32)
        return (dsc * q).reshape(-1)

    raise ValueError(f"内部错误：{name} 已声明支持但无实现")


def trim_working_set() -> bool:
    """把本进程的物理页交还给系统（Windows 专用）。

    close() 只是解除映射，页仍在 working set 里，RSS 不会立刻下降；
    调一次 EmptyWorkingSet 才能真正看到内存归零。非 Windows 直接返回 False。
    """
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
        psapi.EmptyWorkingSet.restype = wintypes.BOOL
        return bool(psapi.EmptyWorkingSet(k32.GetCurrentProcess()))
    except OSError:
        return False


class GGUFFile:
    """只解析需要的部分：版本、对齐、张量表、少量关键元数据。"""

    def __init__(self, path: str):
        self.path = path
        # 用 mmap 而不是 f.read()：2.55 GB 的 Q4_K_M 整块读进来会一直占着私有内存，
        # 而且解析完就再也放不掉了。mmap 只占页缓存，随时可被系统回收，close() 即释放。
        self._f = open(path, "rb")
        import mmap as _mmap
        self._mm = _mmap.mmap(self._f.fileno(), 0, access=_mmap.ACCESS_READ)
        buf = self._mm
        magic = struct.unpack_from("<I", buf, 0)[0]
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path} 不是 gguf（magic=0x{magic:08X}）")
        self.version = struct.unpack_from("<I", buf, 4)[0]
        if self.version not in (2, 3):
            raise ValueError(f"gguf 版本 {self.version} 不支持（只认 v2/v3）")
        n_tensors = struct.unpack_from("<Q", buf, 8)[0]
        n_kv = struct.unpack_from("<Q", buf, 16)[0]
        pos = 24

        self.meta = {}
        for _ in range(n_kv):
            key, pos = _read_str(buf, pos)
            vt = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            val, pos = _read_value(buf, pos, vt)
            self.meta[key] = val

        self.tensors = {}
        for _ in range(n_tensors):
            name, pos = _read_str(buf, pos)
            n_dims = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            dims = list(struct.unpack_from("<" + "Q" * n_dims, buf, pos))
            pos += 8 * n_dims
            ttype = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            off = struct.unpack_from("<Q", buf, pos)[0]
            pos += 8
            self.tensors[name] = {"shape": tuple(reversed(dims)), "type": ttype, "offset": off}

        align = int(self.meta.get("general.alignment", 32))
        self.data_start = (pos + align - 1) // align * align
        self._buf = buf

    # ------------------------------------------------------------------
    def close(self):
        """卸掉映射并关文件：权重已经进 blob 之后，GGUF 就不必再占内存了。"""
        mm, f = getattr(self, "_mm", None), getattr(self, "_f", None)
        self._mm, self._f, self._buf = None, None, b""
        if mm is not None:
            try:
                mm.close()
            except (BufferError, ValueError):
                pass
        if f is not None:
            try:
                f.close()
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

    def tensor_names(self):
        return list(self.tensors)

    def tensor(self, name: str, dtype: str = "float32") -> np.ndarray:
        info = self.tensors.get(name)
        if info is None:
            raise KeyError(f"gguf 里没有张量 {name}")
        ttype = info["type"]
        shape = info["shape"]
        n = int(np.prod(shape)) if shape else 1
        if ttype in SUPPORTED:
            _, nbytes, bsize = TENSOR_TYPES[ttype]
            nb = (n + bsize - 1) // bsize
            raw = self._buf[self.data_start + info["offset"]:
                            self.data_start + info["offset"] + nb * nbytes]
        else:
            raise ValueError(
                f"张量 {name} 用的类型 {ttype}({UNSUPPORTED_HINT.get(ttype, '未知')}) 不在支持清单内")
        flat = dequant(raw, ttype, n)[:n]
        arr = flat.reshape(shape)
        if dtype == "float16":
            arr = arr.astype(np.float16)
        return arr

    def load_all(self, dtype: str = "float32") -> dict:
        """整模型读成 {name: ndarray}。遇到不支持的类型会直接抛错，不做部分返回。"""
        return {n: self.tensor(n, dtype) for n in self.tensors}

    def arch(self) -> str:
        return str(self.meta.get("general.architecture", ""))

    def hyper(self) -> dict:
        """把 <arch>.* 的超参抽成不带前缀的 dict。"""
        a = self.arch()
        if not a:
            raise ValueError("gguf 里没有 general.architecture，无法确定架构")
        prefix = a + "."
        return {k[len(prefix):]: v for k, v in self.meta.items() if k.startswith(prefix)}

    def summary(self) -> dict:
        types = {}
        for v in self.tensors.values():
            nm = TENSOR_TYPES.get(v["type"], (f"type{v['type']}", 0, 0))[0]
            types[nm] = types.get(nm, 0) + 1
        return {"path": self.path, "version": self.version, "arch": self.arch(),
                "tensors": len(self.tensors), "types": types,
                "data_start": self.data_start}

"""ConstIO 常量区：读结构、按算子重打包、把新权重塞回已有 blob。

这条路的目的：**同拓扑只编译一次**。blob 里 shape 是烧死的，但权重区
(`.data.ConstIO`) 与 shape 无关（实测 conv_in 在 8~64 十一个分辨率上逐字节相同），
所以换 LoRA、换 ckpt 不该再付一次编译时间——把那一段按布局重打就行。

已确认的布局（conv_in，4->320 3x3，out=320）：

    ConstIO = 头部 5120 B + 320 行 x 96 B
    头部：320 条 x 16 B 定长记录
        u32  offset     = 96 * i          （该 out 通道在数据区的行偏移）
        u32  0x00FFFFFF                    （占位/掩码，恒为此值）
        f32  1.0                           （scale，f16 路径下恒 1.0）
        f32  bias[i]                       （注意：值是 bias 先过 f16 再存 f32）
    数据区：每行 96 B = 72 B 权重 + 24 B 零
        72 B = 36 个 f16，顺序是 OHWI（[out][kh][kw][in]）展平，
               out=320 / kh=kw=3 / in=4 -> 3*3*4 = 36，正好 36 个 f16。
        24 B 零 = 12 个 f16 的对齐填充（96 = 72 + 24）。

这个 packer 与 vcl 编出的 ConstIO **逐字节一致**（35840 B 全等，已验）。

还没解的（先把形状扫清楚再往 LAYOUTS 里加，不要猜）：
    * GN 的 gamma/beta 放在哪（会不会是头记录里的 scale/bias 字段复用）；
    * Linear / MatMul（qkv、proj、FFN）的记录格式与转置方式；
    * Embedding / 常量表；
    * tiles=1 与 tiles=2 布局是否一致。

已解的大卷积（O=320 / I=320 / 3x3，见 `ConvLayout`）：
    布局是**按 out 通道 80 周期**的确定性置换，每通道 2880 个 f16；通道 0/80/160/240
    相对布局相同。用「80 个残基映射 + 各通道锚点」重打 ConstIO 与新编blob
    **逐字节一致（0 字节差异，已验）**。映射资产：`artifacts/layout/in1_res.json`
    的 `anchors` + `exact_maps`。
"""

from __future__ import annotations

import json
import struct

import numpy as np

MAGIC_PAD = 0x00FFFFFF


# ---------------------------------------------------------------- ELF 读写

def sections(blob: bytes) -> dict[str, tuple[int, int, int]]:
    """{名字: (头偏移, 段文件偏移, 段长度)}，头偏移用来回写。"""
    e_shoff, = struct.unpack_from("<Q", blob, 0x28)
    es, en, si = struct.unpack_from("<HHH", blob, 0x3A)
    b = e_shoff + si * es
    o, s = struct.unpack_from("<QQ", blob, b + 0x18)
    names = blob[o:o + s]
    out = {}
    for i in range(en):
        p = e_shoff + i * es
        no, _typ, _fl, _ad, off, size = struct.unpack_from("<IIQQQQ", blob, p)
        nm = names[no:names.index(b"\x00", no)].decode()
        out[nm] = (p, off, size)
    return out


def get_section(blob: bytes, name: str) -> bytes:
    p, off, size = sections(blob)[name]
    return blob[off:off + size]


def patch_section(blob: bytes, name: str, data: bytes) -> bytes:
    """原位替换一个段（长度必须完全一致，不做搬迁）。"""
    p, off, size = sections(blob)[name]
    if len(data) != size:
        raise ValueError(f"{name} 长度不符：原 {size}，新 {len(data)}")
    out = bytearray(blob)
    out[off:off + size] = data
    return bytes(out)


# ---------------------------------------------------------------- 布局描述

def conv_in_record(out_index: int, bias: float) -> bytes:
    """一条 16 B 头记录。bias 必须先过 f16——vcl 存的是 f16 舍入后的值拓宽成 f32。"""
    b16 = float(np.float16(bias))
    return struct.pack("<IIff", 96 * out_index, MAGIC_PAD, 1.0, b16)


def pack_conv_out_row(weight_ohwi_row: np.ndarray, row_bytes: int = 96) -> bytes:
    """一行权重：OHWI 展平的 f16 + 零填充到 row_bytes。"""
    body = np.ascontiguousarray(weight_ohwi_row, dtype=np.float16).tobytes()
    if len(body) > row_bytes:
        raise ValueError(f"一行 {len(body)} B 超过行宽 {row_bytes} B")
    return body + b"\x00" * (row_bytes - len(body))


def pack_conv_small(weight: np.ndarray, bias: np.ndarray,
                    row_bytes: int = 96) -> bytes:
    """小卷积（权重一行放得进 row_bytes）的完整 ConstIO。

    weight: [out, in, kh, kw]（torch 顺序）
    """
    out = weight.shape[0]
    w_ohwi = np.transpose(weight, (0, 2, 3, 1))  # [out, kh, kw, in]
    head = b"".join(conv_in_record(i, float(bias[i])) for i in range(out))
    rows = b"".join(pack_conv_out_row(w_ohwi[i].reshape(-1), row_bytes) for i in range(out))
    return head + rows


# ---------------------------------------------------------------- 段内索引表

class Table:
    """一段连续的 16 B 头记录。`entries[i] = (记录字节位置, data_offset, bias)`。"""

    __slots__ = ("start", "entries")

    def __init__(self, entries):
        self.entries = entries
        self.start = entries[0][0]

    def __len__(self):
        return len(self.entries)

    def offsets(self) -> list[int]:
        return [e[1] for e in self.entries]

    def biases(self) -> list[float]:
        return [e[2] for e in self.entries]

    def steps(self) -> list[int]:
        o = self.offsets()
        return [o[i + 1] - o[i] for i in range(len(o) - 1)]

    def __repr__(self):
        o = self.offsets()
        return f"<Table @{self.start} n={len(self)} off {o[0]}..{o[-1]}>"


def scan_tables(data: bytes, min_entries: int = 8) -> list[Table]:
    """扫出段内所有 16 B 头记录表。

    记录格式（conv_in 与 320→320 卷积同构）：
        {u32 data_offset, u32 0x00FFFFFF, f32 1.0, f32 bias}

    表不是一整块，会散布在段内；按"记录位置恰好相邻 16 B"切块。
    """
    ents = []
    for i in range(0, len(data) - 15, 4):
        a, b, c, d = struct.unpack_from("<IIfI", data, i)
        if b == MAGIC_PAD and c == 1.0:
            ents.append((i, a, d))
    tables, cur = [], []
    for e in ents:
        if cur and e[0] == cur[-1][0] + 16:
            cur.append(e)
        else:
            if len(cur) >= min_entries:
                tables.append(Table(cur))
            cur = [e]
    if len(cur) >= min_entries:
        tables.append(Table(cur))
    return tables


def pad_in(n: int, align: int = 8) -> int:
    """输入维补齐：实测 320→328（补到 8 的倍数）。"""
    return (n + align - 1) // align * align


def pack_conv_row(weight_oihw_row: np.ndarray, in_pad: int | None = None) -> bytes:
    """把一个 out 通道的 3x3 卷积行打成 [kh][kw][in_pad] 的 f16 字节串。

    weight_oihw_row: [in, kh, kw]（torch 单通道切片）
    行内每个 tap 是 in 维连续；in 维补齐到 in_pad（默认补到 8 的倍数），补零。
    """
    w = np.asarray(weight_oihw_row, dtype=np.float16)
    cin, kh, kw = w.shape
    ip = pad_in(cin) if in_pad is None else in_pad
    out = np.zeros((kh, kw, ip), dtype=np.float16)
    out[:, :, :cin] = w.transpose(1, 2, 0)
    return out.tobytes()


# ---------------------------------------------------------------- 大卷积（O=320, I=320, 3x3）

class ConvLayout:
    """O=320 / I=320 / 3x3 卷积在 ConstIO 里的布局（实测，逐字节可复现）。

    结构规律（in1_res.conv1 实测）：
      * 每个 out 通道 o 的基址 = anchors[o]；
      * 布局**只依赖 o % 80**：通道 0/80/160/240 相对布局完全相同（各 2880/2880 命中）；
      * 相对布局 rel[(p, k)] 中 p = kh*3+kw、k = in 通道序号；每平面 320 个 in 值
        被切成 2~4 段，段内步长 2 B，段间“回跳”，条带起点均为 64 的整数倍
        （64 宽 in 条带的编译器打包痕迹），所以不能假设连续。
    """

    def __init__(self, anchors, rel: dict[int, dict[str, int]], period: int = 80, planes: int = 9):
        self.anchors = list(anchors)
        self.rel = {int(k): v for k, v in rel.items()}
        self.period = period
        self.planes = planes

    @classmethod
    def from_json(cls, path, key_anchors="anchors", key_maps="exact_maps"):
        with open(path, encoding="utf8") as f:
            d = json.load(f)
        planes = 9 if len(d.get("shape", [0, 0, 0, 0])) == 4 else 1
        return cls(d[key_anchors], d[key_maps], planes=planes)

    def prune(self, ci: bytes, weight) -> int:
        """按 base blob 的真实内容剪枝：只保留「该地址确实存着这个权重值」的落点。

        编译器会在权重区里留下不属于任何权重的残留字节（实测出现过 1792.0、5120.0
        这类探针值），探针会误把这些地址当成某个元素的副本。剪掉它们再重打，
        才不会把垃圾位覆盖掉。
        """
        arr = np.frombuffer(ci, dtype="<f2")
        w = np.asarray(weight, dtype=np.float16)
        removed = 0
        for o in range(w.shape[0]):
            m = self.rel[o % self.period]
            for p in range(self.planes):
                kh, kw = divmod(p, 3)
                for k in range(w.shape[1]):
                    key = "%d,%d" % (p, k)
                    v = m[key]
                    lst = v if isinstance(v, list) else [v]
                    tgt = w[o, k] if w.ndim == 2 else w[o, k, kh, kw]
                    keep = [x for x in lst
                            if 0 <= self.anchors[o] + x < len(ci) - 1
                            and arr[(self.anchors[o] + x) // 2] == tgt]
                    removed += len(lst) - len(keep)
                    m[key] = keep if len(keep) > 1 else (keep[0] if keep else lst[0])
        return removed

    def offsets(self, o: int, p: int, k: int) -> list[int]:
        """该元素在 ConstIO 中的全部落点（编译器可能把个别尾部元素存两份）。"""
        v = self.rel[o % self.period]["%d,%d" % (p, k)]
        base = self.anchors[o]
        return [base + x for x in v] if isinstance(v, list) else [base + v]

    def offset(self, o: int, p: int, k: int) -> int:
        return self.offsets(o, p, k)[0]

    def pack_into(self, ci: bytearray, weight_oihw: np.ndarray) -> int:
        """把权重写进 ConstIO 字节串，返回写入字节数。

        weight 支持 4 维卷积 [out][in][kh][kw] 与 2 维线性 [out][in]。
        """
        w = np.asarray(weight_oihw, dtype=np.float16)
        n = 0
        if w.ndim == 2:
            for o in range(w.shape[0]):
                for k in range(w.shape[1]):
                    b = w[o, k].tobytes()
                    for off in self.offsets(o, 0, k):
                        ci[off:off + 2] = b
                        n += 2
            return n
        for o in range(w.shape[0]):
            for p in range(9):
                kh, kw = divmod(p, 3)
                for k in range(w.shape[1]):
                    b = w[o, k, kh, kw].tobytes()
                    for off in self.offsets(o, p, k):
                        ci[off:off + 2] = b
                        n += 2
        return n


class PerChanLayout:
    """按 out 通道独立记录的布局（真尺寸下布局不再只依赖 o % period 时用）。

    数据来自历史通道布局探针（记录见 docs/roadmap.md）：
        {"anchors": [O], "chans": {"o": {"p,k": 相对锚点偏移或偏移列表}}}
    与 ConvLayout 接口一致（offsets / pack_into / prune），可直接喂 patch_conv320。
    """

    def __init__(self, anchors, chans, planes: int = 9):
        self.anchors = list(anchors)
        self.chans = {int(k): v for k, v in chans.items()}
        self.planes = planes

    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf8") as f:
            d = json.load(f)
        planes = 9 if len(d.get("shape", [0, 0, 0, 0])) == 4 else 1
        return cls(d["anchors"], d["chans"], planes=planes)

    def offsets(self, o: int, p: int, k: int) -> list[int]:
        v = self.chans[o]["%d,%d" % (p, k)]
        base = self.anchors[o]
        return [base + x for x in v] if isinstance(v, list) else [base + v]

    def offset(self, o: int, p: int, k: int) -> int:
        return self.offsets(o, p, k)[0]

    def prune(self, ci: bytes, weight) -> int:
        arr = np.frombuffer(ci, dtype="<f2")
        w = np.asarray(weight, dtype=np.float16)
        removed = 0
        for o in range(w.shape[0]):
            m = self.chans[o]
            for p in range(self.planes):
                kh, kw = divmod(p, 3)
                for k in range(w.shape[1]):
                    key = "%d,%d" % (p, k)
                    v = m[key]
                    lst = v if isinstance(v, list) else [v]
                    tgt = w[o, k] if w.ndim == 2 else w[o, k, kh, kw]
                    keep = [x for x in lst
                            if 0 <= self.anchors[o] + x < len(ci) - 1
                            and arr[(self.anchors[o] + x) // 2] == tgt]
                    removed += len(lst) - len(keep)
                    m[key] = keep if len(keep) > 1 else (keep[0] if keep else lst[0])
        return removed

    def pack_into(self, ci: bytearray, weight_oihw: np.ndarray) -> int:
        w = np.asarray(weight_oihw, dtype=np.float16)
        n = 0
        if w.ndim == 2:
            for o in range(w.shape[0]):
                for k in range(w.shape[1]):
                    b = w[o, k].tobytes()
                    for off in self.offsets(o, 0, k):
                        ci[off:off + 2] = b
                        n += 2
            return n
        for o in range(w.shape[0]):
            for p in range(9):
                kh, kw = divmod(p, 3)
                for k in range(w.shape[1]):
                    b = w[o, k, kh, kw].tobytes()
                    for off in self.offsets(o, p, k):
                        ci[off:off + 2] = b
                        n += 2
        return n


class PhaseLayout:
    """生成式布局（真尺寸实测 100% 命中，不需要任何探针映射表）。

    规律（in1_res.conv1 @135x240，921,600 值全对）：
      1. 值流顺序 = 通道整体旋转 rho（本例 160 → 160..319, 0..159）；
      2. 值流切成若干 chunk_values（本例 460,800 = 160 通道）长的段，
         每段内相位计数器从 0 重新起算；
      3. 段内每 block 个值（本例 256 = 512 B）为一块，块 b 的旋转量
         r = step * (b % period)（本例 8 * (b % 32) → 0,8,...,248 循环）；
         值在块内第 p 位，落到块内 (p + r) % block。

    于是「每个 out 通道基址为何忽前忽后」不再是逐通道现象，而是相位漂移的
    必然结果：通道 = 2880 值 = 11.25 块，天然跨块。
    """

    def __init__(self, out: int, cin: int, planes: int = 9, rho: int = 0,
                 chunk_values: int | None = None, block: int = 256,
                 step: int = 8, period: int = 32, base: int = 0,
                 bases: list[int] | None = None):
        self.out, self.cin, self.planes = out, cin, planes
        self.rho, self.block, self.step, self.period = rho, block, step, period
        self.base = base
        self.bases = list(bases) if bases else [base]
        per = planes * cin
        total = out * per
        self.chunk_values = total if chunk_values is None else chunk_values
        if total % self.chunk_values:
            raise ValueError("chunk_values 必须整除总值数")

    # -- 布局计算
    def slots(self) -> np.ndarray:
        """返回 [out, planes*cin] 的槽位号（单位：值）。"""
        per = self.planes * self.cin
        out, blk = self.out, self.block
        j = ((np.arange(out) - self.rho) % out)[:, None] * per + np.arange(per)[None, :]
        grp, jj = np.divmod(j, self.chunk_values)
        b, pi = np.divmod(jj, blk)
        r = (self.step * (b % self.period)) % blk
        return grp * self.chunk_values + b * blk + (pi + r) % blk

    def offsets(self, o: int, p: int, k: int) -> list[int]:
        return [int(self.slots()[o, p * self.cin + k]) * 2 + self.base]

    def offset(self, o: int, p: int, k: int) -> int:
        return self.offsets(o, p, k)[0]

    def prune(self, ci: bytes, weight) -> int:
        return 0

    def pack_into(self, ci: bytearray, weight_oihw: np.ndarray) -> int:
        w = np.asarray(weight_oihw, dtype=np.float16)
        arr = np.frombuffer(ci, dtype="<f2")
        if w.ndim == 2:                      # Linear：[out][in]
            idx = self.slots()[:, :self.cin].reshape(-1)
            vals = w.reshape(-1)
        else:                                 # Conv：[out][in][kh][kw]
            idx = self.slots().reshape(-1)
            vals = w.transpose(0, 2, 3, 1).reshape(-1)
        for b in self.bases:
            arr[idx + b // 2] = vals
        return vals.size * 2 * len(self.bases)


def patch_conv320(blob: bytes, weight_oihw: np.ndarray, layout) -> bytes:
    """按布局把权重打进 blob 的 .data.ConstIO，返回新 blob（不需重新编译）。"""
    if not isinstance(layout, (ConvLayout, PerChanLayout, PhaseLayout)):
        layout = ConvLayout.from_json(layout)
    ci = bytearray(get_section(blob, ".data.ConstIO"))
    layout.pack_into(ci, weight_oihw)
    return patch_section(blob, ".data.ConstIO", bytes(ci))


# ---------------------------------------------------------------- 自检

def verify_conv_small(blob: bytes, weight: np.ndarray, bias: np.ndarray,
                      row_bytes: int = 96) -> tuple[bool, int]:
    """用给定权重重打 ConstIO，和 blob 里的比对。返回 (是否全等, 不一致字节数)。"""
    ref = get_section(blob, ".data.ConstIO")
    mine = pack_conv_small(weight, bias, row_bytes)
    if len(mine) != len(ref):
        return False, max(len(mine), len(ref))
    bad = sum(1 for a, b in zip(mine, ref) if a != b)
    return bad == 0, bad
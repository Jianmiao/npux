"""ConstIO 布局描述（机器可读）与打包器。

一个段（segment）的 ConstIO 由若干「条目」组成，条目类型：

  phase   —— 卷积权重，通道整体旋转 + 每 256 值块按 8*(b%32) 相位漂移（in1_res.c1）
  grouped —— 卷积权重，按通道分组，各组独立基址，组内每通道自然序，可多副本（in1_res.c2）
  linear  —— 线性层权重，行主序连续
  bias    —— 16 B 头记录表，第 i 条记录的 +12 处是该通道的 bias（f32，值为 f16 拓宽）

描述文件示例见 artifacts/layout/*_segmap_*.json。
"""

from __future__ import annotations

import json
import os
import pickle
import struct

import numpy as np

MAGIC_PAD = 0x00FFFFFF


class PhaseConv:
    """通道旋转 + 相位漂移。参数：out, cin, planes, rho, chunk, block, step, period, base。"""

    kind = "phase"

    def __init__(self, out, cin, planes, rho, chunk, base,
                 block=256, step=8, period=32):
        self.out, self.cin, self.planes = out, cin, planes
        self.rho, self.chunk, self.base = rho, chunk, base
        self.block, self.step, self.period = block, step, period

    @classmethod
    def from_dict(cls, d):
        return cls(d["out"], d["cin"], d["planes"], d["rho"], d["chunk"], d["base"],
                   d.get("block", 256), d.get("step", 8), d.get("period", 32))

    def to_dict(self):
        return dict(kind=self.kind, out=self.out, cin=self.cin, planes=self.planes,
                    rho=self.rho, chunk=self.chunk, base=self.base,
                    block=self.block, step=self.step, period=self.period)

    def slots(self):
        per = self.planes * self.cin
        j = ((np.arange(self.out) - self.rho) % self.out)[:, None] * per + np.arange(per)[None, :]
        g, jj = np.divmod(j, self.chunk)
        b, pi = np.divmod(jj, self.block)
        r = (self.step * (b % self.period)) % self.block
        return g * self.chunk + b * self.block + (pi + r) % self.block

    def pack(self, arr, weight):
        w = np.asarray(weight, dtype=np.float16)
        if w.ndim == 4:
            wv = w.transpose(0, 2, 3, 1).reshape(self.out, -1)
        else:                       # 2D（线性层按通道平面=1 参与相位）
            wv = w.reshape(self.out, -1)
        idx = (self.slots() + self.base).reshape(-1)
        arr[idx] = wv.reshape(-1)
        return idx.size * 2


class GroupedConv:
    """按通道分组 + 每通道自然序 + 可选多副本。

    groups: [{"ch0": 起始通道, "n": 通道数, "base": 基址(元素)}]
    copies: 副本相对主基址的偏移列表（元素）
    """

    kind = "grouped"

    def __init__(self, out, cin, planes, groups, copies):
        self.out, self.cin, self.planes = out, cin, planes
        self.groups = groups
        self.copies = copies

    @classmethod
    def from_dict(cls, d):
        return cls(d["out"], d["cin"], d["planes"], d["groups"], d.get("copies", []))

    def to_dict(self):
        return dict(kind=self.kind, out=self.out, cin=self.cin, planes=self.planes,
                    groups=self.groups, copies=self.copies)

    def positions(self):
        per = self.planes * self.cin
        out = []
        for g in self.groups:
            for i in range(g["n"]):
                p0 = g["base"] + i * per
                out.append([p0 + c for c in [0] + list(self.copies)])
        return out

    def pack(self, arr, weight):
        w = np.asarray(weight, dtype=np.float16)
        per = self.planes * self.cin
        wv = w.transpose(0, 2, 3, 1).reshape(self.out, per)
        n = 0
        for o, ps in enumerate(self.positions()):
            for p in ps:
                arr[p:p + per] = wv[o]
                n += per
        return n * 2


class BiasTable:
    """16 B 记录表：{u32 off, 0xFFFFFF, f32 scale, f32 bias}。

    recs 给定时按显式记录字节位置写（用于"旋转/置换 + 多表"的情形），
    否则按 start + i*16 连续写。
    """

    kind = "bias"

    def __init__(self, start, n, scale_index=None, bias_index=None, recs=None):
        self.start, self.n = start, n
        self.scale_index = scale_index
        self.bias_index = bias_index
        self.recs = [int(r) for r in recs] if recs else None

    @classmethod
    def from_dict(cls, d):
        return cls(d["start"], d["n"], d.get("scale_index"), d.get("bias_index"),
                   d.get("recs"))

    def to_dict(self):
        d = dict(kind=self.kind, start=self.start, n=self.n,
                 scale_index=self.scale_index, bias_index=self.bias_index)
        if self.recs:
            d["recs"] = self.recs
        return d

    def pack(self, ci, bias):
        b16 = np.asarray(bias, dtype=np.float16).astype(np.float32)
        idx = self.bias_index or list(range(self.n))
        recs = self.recs or [self.start + i * 16 for i in range(self.n)]
        for i, rec in enumerate(recs):
            v = float(b16[idx[i]]) if i < len(idx) else 0.0
            struct.pack_into("<f", ci, rec + 12, v)
        return len(recs) * 4


class LinearNatural:
    """线性层：整块按行主序连续。"""

    kind = "linear"

    def __init__(self, out, cin, base, copies=None):
        self.out, self.cin, self.base = out, cin, base
        self.copies = copies or []

    @classmethod
    def from_dict(cls, d):
        return cls(d["out"], d["cin"], d["base"], d.get("copies"))

    def to_dict(self):
        return dict(kind=self.kind, out=self.out, cin=self.cin, base=self.base,
                    copies=self.copies)

    def pack(self, arr, weight):
        w = np.asarray(weight, dtype=np.float16).reshape(-1)
        n = 0
        for c in [0] + list(self.copies):
            arr[self.base + c:self.base + c + w.size] = w
            n += w.size
        return n * 2


class PhaseVec:
    """相位槽偏置向量（如 blocks.*.ff.bias）：f16 值按相位公式排进 out 个 f32 槽。

    字节位置 = base + stride * slot，slot 由 PhaseConv(cin=1, planes=1) 同一公式给出；
    写入值为 f32(f16(w))。
    """

    kind = "phasevec"

    def __init__(self, out, rho, chunk, block, step, period, base, stride=16):
        self.out, self.rho, self.chunk = int(out), int(rho), int(chunk)
        self.block, self.step, self.period = int(block), int(step), int(period)
        self.base, self.stride = int(base), int(stride)

    @classmethod
    def from_dict(cls, d):
        return cls(d["out"], d["rho"], d["chunk"], d["block"], d["step"],
                   d["period"], d["base"], d.get("stride", 16))

    def to_dict(self):
        return dict(kind=self.kind, out=self.out, rho=self.rho, chunk=self.chunk,
                    block=self.block, step=self.step, period=self.period,
                    base=self.base, stride=self.stride)

    def slots(self):
        j = (np.arange(self.out) - self.rho) % self.out
        g, jj = np.divmod(j, self.chunk)
        b, pi = np.divmod(jj, self.block)
        r = (self.step * (b % self.period)) % self.block
        return g * self.chunk + b * self.block + (pi + r) % self.block

    def pack(self, ci, values):
        v = np.asarray(values, dtype=np.float16).astype(np.float32).reshape(-1)
        sl = self.slots()
        for o in range(self.out):
            struct.pack_into("<f", ci, self.base + self.stride * int(sl[o]), float(v[o]))
        return self.out * 4


class SlotVec:
    """逐元素落点表：每个元素写到指定的字节位置（f16）。

    这是"分配器行为"类布局（如 GroupNorm 的 γ 阵列）的通用描述：
    16 B 槽位、每 16 元素 33 槽、尾部溢出，公式不划算，直接存表。
    """

    kind = "slotvec"

    def __init__(self, positions, dtype="f16"):
        self.positions = [int(p) for p in positions]
        self.dtype = dtype

    @classmethod
    def from_dict(cls, d):
        return cls(d["positions"], d.get("dtype", "f16"))

    def to_dict(self):
        return dict(kind=self.kind, dtype=self.dtype, positions=self.positions)

    def pack(self, ci, values):
        v = np.asarray(values, dtype=np.float16)
        fmt = "<e"
        for p, x in zip(self.positions, v):
            struct.pack_into(fmt, ci, p, float(x))
        return len(self.positions) * 2


class Runs:
    """字节段表布局：把参数按某个顺序展开后，整段整段拷到落点。

    布局只与 shape 有关、与数值无关，所以段表由一次模板对齐求出后，
    对同 shape 的任何权重都成立 —— 这是 B 路线免编译换权的底层机制。
    """

    kind = "runs"

    def __init__(self, order, segs, size=None):
        self.order = order
        # 大段 segs 可达 300 万条；直接存 int64 数组，避免每次 pack 都把
        # list-of-lists 重新转成 numpy（单段多花 ~0.5s）。
        self.segs = np.asarray(segs, dtype=np.int64).reshape(-1, 3) if len(segs) else np.empty((0, 3), dtype=np.int64)
        self.size = int(size) if size is not None else None

    @classmethod
    def from_dict(cls, d):
        return cls(d["order"], d["segs"], d.get("size"))

    def to_dict(self):
        return dict(kind=self.kind, order=self.order, size=self.size,
                    segs=self.segs.tolist() if isinstance(self.segs, np.ndarray) else self.segs)

    def coverage(self):
        return int(self.segs[:, 2].sum()) if isinstance(self.segs, np.ndarray) else sum(s[2] for s in self.segs)

    def pack(self, ci, weight):
        from npux.diffusion.align import apply_runs
        dst = ci if isinstance(ci, np.ndarray) else np.frombuffer(ci, "<f2")
        n = apply_runs(dst, weight, self.order, self.segs)
        return n * 2


class RowRotLinear:
    """行主序连续，但输出通道整体旋转 rho（emb.weight：rho=160，行距 1280）。"""

    kind = "rowrot"

    def __init__(self, out, cin, base, rho=0):
        self.out, self.cin, self.base, self.rho = out, cin, base, rho

    @classmethod
    def from_dict(cls, d):
        return cls(d["out"], d["cin"], d["base"], d.get("rho", 0))

    def to_dict(self):
        return dict(kind=self.kind, out=self.out, cin=self.cin,
                    base=self.base, rho=self.rho)

    def pack(self, arr, weight):
        w = np.asarray(weight, dtype=np.float16).reshape(self.out, self.cin)
        n = 0
        for r in range(self.out):
            p = self.base + ((r + self.rho) % self.out) * self.cin
            arr[p:p + self.cin] = w[r]
            n += self.cin
        return n * 2


_KINDS = {"phase": PhaseConv, "grouped": GroupedConv, "bias": BiasTable,
          "linear": LinearNatural, "slotvec": SlotVec, "rowrot": RowRotLinear,
          "runs": Runs, "phasevec": PhaseVec}


class SegMap:
    """一个段的布局描述：{参数名: 条目}。"""

    def __init__(self, seg, h, w, items):
        self.seg, self.h, self.w = seg, h, w
        self.items = items

    @staticmethod
    def _pkl_path(path):
        return path + ".pkl"

    @classmethod
    def from_json(cls, path):
        pkl = cls._pkl_path(path)
        try:
            if os.path.exists(pkl) and os.path.getmtime(pkl) >= os.path.getmtime(path):
                with open(pkl, "rb") as f:
                    sm = pickle.load(f)
                if isinstance(sm, cls) and sm.seg and sm.seg in os.path.basename(path):
                    return sm
        except Exception:
            pass
        d = json.load(open(path, encoding="utf8"))
        items = {}
        for name, e in d["params"].items():
            items[name] = _KINDS[e["kind"]].from_dict(e)
        sm = cls(d["seg"], d["h"], d["w"], items)
        try:   # 紧凑缓存：174MB JSON 解析 2.9s → 74MB pickle 0.04s
            tmp = pkl + ".tmp%d" % os.getpid()
            with open(tmp, "wb") as f:
                pickle.dump(sm, f, protocol=5)
            os.replace(tmp, pkl)
        except Exception:
            pass
        return sm

    def to_json(self, path):
        d = {"seg": self.seg, "h": self.h, "w": self.w,
             "params": {n: e.to_dict() for n, e in self.items.items()}}
        json.dump(d, open(path, "w", encoding="utf8"), ensure_ascii=False, indent=1)
        try:
            with open(self._pkl_path(path), "wb") as f:
                pickle.dump(self, f, protocol=5)
        except Exception:
            pass

    def pack(self, ci, params: dict) -> dict:
        """params: {名字: numpy 权重}。返回 {名字: 写入字节数}。"""
        arr = np.frombuffer(ci, dtype="<f2")
        out = {}
        for name, e in self.items.items():
            if name not in params:
                continue
            out[name] = e.pack(ci if e.kind in ("bias", "phasevec") else arr, params[name])
        return out
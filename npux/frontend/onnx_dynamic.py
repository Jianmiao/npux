"""G3：ONNX 图的通用动态维分桶（batch / seq / 任意符号维）。

Meteor Lake NPU 永久不支持动态 shape，所以动态维只能在图外化成“有限个静态桶”：
按输入实际大小选最小覆盖桶 → 用 ``OnnxFrontend(input_shapes/symbols)`` 把符号维固化成
静态图并编译 → 输入沿动态轴补零到桶大小 → 输出沿动态轴裁回实际大小。

只做最通用的静态桶，不改图语义；对带 padding mask 的模型（如 LLM）仍建议走
``npux.llm`` 的专用桶会话，因为那里会处理 attention mask。
"""
from __future__ import annotations

import os

import numpy as np
import onnx

from ..backends.cpu import CpuCompiled
from .onnx_frontend import OnnxFrontend


class OnnxBucketRuntime:
    """按需编译静态桶的通用 ONNX 执行器（默认 CPU 自研 IR 执行器，不依赖 OpenVINO）。"""

    def __init__(self, path: str, buckets=None, fold: bool = True, device: str = "cpu"):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        self.path = os.path.abspath(path)
        self.fold = bool(fold)
        self.device = device
        if device != "cpu":
            raise ValueError("OnnxBucketRuntime 当前只支持 device='cpu'（自研 IR CPU 执行器）")
        self.model = onnx.load(self.path)
        init_names = {i.name for i in self.model.graph.initializer}
        self.input_meta = {}
        self.input_axes = {}
        self.output_meta = {}
        symbol_uses = {}
        for vi in self.model.graph.input:
            if vi.name in init_names:
                continue
            if not vi.type.HasField("tensor_type") or not vi.type.tensor_type.HasField("shape"):
                raise ValueError(f"输入 {vi.name} 没有静态 rank/shape 信息，无法分桶")
            dims, axmap = [], {}
            for ax, d in enumerate(vi.type.tensor_type.shape.dim):
                if d.HasField("dim_value") and d.dim_value > 0:
                    dims.append(("static", int(d.dim_value)))
                else:
                    sym = d.dim_param if d.HasField("dim_param") and d.dim_param else f"__{vi.name}_d{ax}"
                    dims.append(("dyn", sym))
                    axmap[ax] = sym
                    symbol_uses.setdefault(sym, []).append((vi.name, ax))
            self.input_meta[vi.name] = dims
            if axmap:
                self.input_axes[vi.name] = axmap
        self.symbols = list(symbol_uses)

        for o in self.model.graph.output:
            syms = []
            tt = o.type.tensor_type
            if tt.HasField("shape"):
                for d in tt.shape.dim:
                    syms.append(d.dim_param if d.HasField("dim_param") and d.dim_param else None)
            self.output_meta[o.name] = syms

        # buckets：None=按需 2 的幂；dict=逐符号指定；list=单动态符号时作用于该符号
        if buckets is None:
            self.buckets = {}
        elif isinstance(buckets, dict):
            self.buckets = {str(k): sorted(int(x) for x in v) for k, v in buckets.items()}
        else:
            vals = sorted(int(x) for x in buckets)
            if len(self.symbols) != 1:
                raise ValueError(
                    f"模型有 {len(self.symbols)} 个动态符号 {self.symbols}，buckets 必须传 dict 按符号指定")
            if not vals:
                raise ValueError("buckets 不能为空")
            self.buckets = {self.symbols[0]: vals}

        self._compiled = {}
        self.stats = {"compiles": 0, "runs": 0, "bucket_hits": {}, "last_buckets": None,
                      "overflow": 0}
        self.last_record = None

    def pick_bucket(self, symbol: str, size: int) -> int:
        if size <= 0:
            raise ValueError(f"动态维 {symbol} 的大小必须 >0，收到 {size}")
        if symbol in self.buckets:
            for b in self.buckets[symbol]:
                if b >= size:
                    return b
            self.stats["overflow"] += 1
            raise ValueError(
                f"动态维 {symbol}={size} 超过最大桶 {self.buckets[symbol][-1]}；"
                f"请用更大的 buckets（当前 {self.buckets[symbol]}）")
        b = 1
        while b < size:
            b *= 2
        return b

    def _compile(self, bucket_map: dict):
        key = tuple(sorted(bucket_map.items()))
        if key in self._compiled:
            return self._compiled[key]
        input_shapes = {}
        for name, dims in self.input_meta.items():
            shape = []
            for kind, val in dims:
                shape.append(int(val) if kind == "static" else int(bucket_map[val]))
            input_shapes[name] = tuple(shape)
        graph = OnnxFrontend().load(
            self.path, fold=self.fold, input_shapes=input_shapes, symbols=bucket_map)
        compiled = CpuCompiled(graph, graph.shapes)
        self._compiled[key] = (compiled, graph, bucket_map)
        self.stats["compiles"] += 1
        return self._compiled[key]

    def run(self, feeds: dict) -> dict:
        missing = [n for n in self.input_meta if n not in feeds]
        if missing:
            raise ValueError(f"缺少输入：{missing}")
        need: dict[str, int] = {}
        for name, dims in self.input_meta.items():
            arr = np.asarray(feeds[name])
            if arr.ndim != len(dims):
                raise ValueError(f"输入 {name} rank={arr.ndim}，模型期望 {len(dims)}")
            for ax, (kind, val) in enumerate(dims):
                if kind == "static":
                    if int(arr.shape[ax]) != int(val):
                        raise ValueError(
                            f"输入 {name} 轴 {ax} 大小 {arr.shape[ax]} 与静态维 {val} 不一致")
                else:
                    sz = int(arr.shape[ax])
                    if val in need and need[val] != sz:
                        raise ValueError(
                            f"同符号动态维 {val} 在不同输入/轴上大小不一致：{need[val]} vs {sz}")
                    need[val] = sz
        bucket_map = {sym: self.pick_bucket(sym, sz) for sym, sz in need.items()}
        compiled, graph, _ = self._compile(bucket_map)

        padded = {}
        for name, arr in feeds.items():
            if name not in self.input_meta:
                continue
            arr = np.asarray(arr)
            pads = [(0, 0)] * arr.ndim
            changed = False
            for ax, sym in self.input_axes.get(name, {}).items():
                pad = bucket_map[sym] - int(need[sym])
                if pad > 0:
                    pads[ax] = (0, pad)
                    changed = True
            if changed:
                if arr.dtype == np.bool_:
                    arr = np.pad(arr, pads, constant_values=False)
                elif arr.dtype.kind in "iu":
                    arr = np.pad(arr, pads, constant_values=0)
                else:
                    arr = np.pad(arr, pads, constant_values=0)
            padded[name] = arr

        raw = compiled.run(padded)
        out = {}
        for name, arr in raw.items():
            arr = np.asarray(arr)
            syms = self.output_meta.get(name, [])
            sl = [slice(None)] * arr.ndim
            trimmed = False
            for ax, sym in enumerate(syms):
                if ax >= arr.ndim:
                    break
                if sym is not None and sym in need and need[sym] < arr.shape[ax]:
                    sl[ax] = slice(0, need[sym])
                    trimmed = True
                elif sym is None:
                    # 输出没标 dim_param 时，若恰有一个动态符号的桶变大了，可按维长认领
                    spare = [s for s in need if need[s] < bucket_map[s]]
                    if len(spare) == 1 and arr.shape[ax] == bucket_map[spare[0]]:
                        sl[ax] = slice(0, need[spare[0]])
                        trimmed = True
            if trimmed:
                arr = arr[tuple(sl)]
            out[name] = arr

        self.stats["runs"] += 1
        bkey = str(bucket_map)
        self.stats["bucket_hits"][bkey] = self.stats["bucket_hits"].get(bkey, 0) + 1
        self.stats["last_buckets"] = dict(bucket_map)
        self.last_record = {
            "need": dict(need),
            "buckets": dict(bucket_map),
            "padded": any(bucket_map[s] > need[s] for s in need),
            "compiled_buckets": list(self._compiled),
        }
        return out

    def close(self):
        self._compiled.clear()
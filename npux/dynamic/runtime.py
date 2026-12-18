"""通用动态权重运行时：DRAM 池 + 零拷贝绑定 + 多段调用。"""

from __future__ import annotations

import os
import time
from typing import Iterable

import numpy as np

from .. import zero


def _to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "cpu") and hasattr(x, "numpy"):
        return x.cpu().numpy()
    return np.asarray(x)


class DynamicModelRuntime:
    """加载通用动态 manifest，并把权重常驻到一块 host DRAM 池。

    典型用法（单段 ONNX 模型）::

        rt = DynamicModelRuntime("out/manifest.json")
        y = rt.run(x)
        rt.close()

    多段模型::

        h = rt.call("seg0", x=x)["h"]
        y = rt.call("seg1", h=h)["y"]
    """

    def __init__(
        self,
        manifest_path: str,
        log=print,
        load_graphs: bool = True,
        lazy_segments: Iterable[str] | None = None,
        keep_segs: Iterable[str] | None = None,
        prequeue: bool | None = None,
        weight_values: dict | None = None,
        pool_file: str | None = None,
        allow_missing_weights: bool = False,
        native_weights: str | None = None,
    ):
        from .manifest import load_manifest

        raw_manifest_path = os.path.abspath(manifest_path)
        if os.path.isdir(raw_manifest_path):
            raw_manifest_path = os.path.join(raw_manifest_path, "pack.json")
        self.manifest_path = raw_manifest_path
        self.base_dir = os.path.dirname(self.manifest_path)
        self.pack = None
        if os.path.basename(self.manifest_path).lower() == "pack.json":
            from .weightpack import WeightPack

            self.pack = WeightPack.load(self.manifest_path)
            self.manifest = self.pack.to_manifest()
        else:
            self.manifest = load_manifest(self.manifest_path)
        self.name = self.manifest.get("name", os.path.basename(self.base_dir))
        self.architecture = self.manifest.get("architecture", self.manifest.get("kind", "generic"))
        self.weight_dtype = self.manifest.get("weight_dtype", "float16")
        self._np_weight_dtype = np.float16 if self.weight_dtype == "float16" else np.float32
        self._log = log
        self._closed = False
        self.pool_bytes = int(self.manifest.get("pool_bytes", 0))
        self.segments: dict[str, dict] = {s["name"]: s for s in self.manifest["segments"]}
        self._seg_order = [s["name"] for s in self.manifest["segments"]]

        # 每个权重名可能被多个 segment 共用；记录所有引用位置。
        self._weight_refs: dict[str, list[tuple[str, dict]]] = {}
        for s in self.manifest["segments"]:
            for w in s.get("weights", []):
                self._weight_refs.setdefault(w["name"], []).append((s["name"], w))

        self._lazy = {n: bool(s.get("lazy", False)) for n, s in self.segments.items()}
        if lazy_segments is not None:
            ls = set(lazy_segments)
            for n in self._lazy:
                self._lazy[n] = n in ls
        self._keep = set(keep_segs or [])
        env_keep = os.environ.get("NPUX_DYN_KEEP", "")
        if env_keep.strip():
            self._keep.update(x.strip() for x in env_keep.split(",") if x.strip())
        for n in self._keep:
            self._lazy[n] = False
        if prequeue is None:
            prequeue = os.environ.get("NPUX_DYN_PREQUEUE", "1") == "1"
        self._prequeue = bool(prequeue)

        t0 = time.perf_counter()
        self.rt = zero.Runtime()
        self.pool = zero.Tensor(self.rt, (self.pool_bytes,), np.uint8)
        from .native_weights import mount_stats_init, resolve_native_path

        self.native_stats = mount_stats_init()
        # G4 原生权重挂载：显式 native_weights 参数 > pack.native_source / manifest.native_source。
        native_desc = None
        if self.pack is not None and self.pack.native_mounted:
            native_desc = self.pack.native_source
        if native_weights:
            native_desc = {"path": os.path.abspath(native_weights), "format": None, "override": True}
        elif native_desc is None and self.manifest.get("native_source"):
            ns = self.manifest["native_source"]
            if isinstance(ns, str):
                ns = {"path": ns}
            native_desc = dict(ns)

        # 权重池来源：原生权重挂载 > manifest/显式池快照 > weight_values。
        pool_path = pool_file
        if pool_path is None and self.manifest.get("pool"):
            pool_path = os.path.join(self.base_dir, self.manifest["pool"])
        filled = False
        use_native = bool(native_desc) and self.pool_bytes > 0 and (
            native_weights is not None
            or (self.pack is not None and self.pack.native_mounted)
            or not (pool_path and os.path.exists(pool_path))
        )
        if use_native:
            npath = resolve_native_path(native_desc["path"], self.base_dir)
            self._fill_pool_from_native(npath, native_desc)
            filled = True
        elif pool_path and os.path.exists(pool_path) and self.pool_bytes > 0:
            expected = os.path.getsize(pool_path)
            if expected != self.pool_bytes:
                raise ValueError(
                    f"权重池大小不匹配：manifest={self.pool_bytes}，文件={expected}（{pool_path}）"
                )
            mv = memoryview(self.pool.array).cast("B")
            with open(pool_path, "rb") as f:
                got = 0
                while got < self.pool_bytes:
                    r = f.readinto(mv[got:])
                    if not r:
                        raise IOError(f"权重池读取不足 {got}/{self.pool_bytes}")
                    got += r
            mv.release()
            self.native_stats["pool_source"] = "file"
            self.native_stats["native_path"] = os.path.abspath(pool_path)
            filled = True
        if weight_values:
            self._apply_weight_values(weight_values)
            if not filled:
                # 没有池快照时必须把每个权重名都填到，否则缺的权重就是零值。
                missing = sorted(n for n in self._weight_refs if n not in weight_values)
                if missing and not allow_missing_weights:
                    raise ValueError(
                        f"没有权重池文件，且 weight_values 缺少 {len(missing)} 个权重，例如 {missing[:3]}"
                    )
            if self.native_stats["pool_source"] is None:
                self.native_stats["pool_source"] = "weight_values"
            filled = True
        if self.pool_bytes > 0 and not filled:
            if not allow_missing_weights:
                raise FileNotFoundError(
                    f"缺少权重池文件 {pool_path}，也没有提供 weight_values 或可挂载的原生权重"
                )
        self.pool_load_s = time.perf_counter() - t0

        self._graphs: dict[str, zero.Graph] = {}
        self._in_map: dict[str, dict[str, str]] = {}
        self._out_map: dict[str, dict[str, str]] = {}
        self.graph_load_s: dict[str, float] = {}
        self.call_count: dict[str, int] = {n: 0 for n in self._seg_order}
        self._load_time_total = 0.0
        self.pool_address = int(self.pool.ptr.value or 0) if self.pool.ptr else 0
        if load_graphs:
            for n in self._seg_order:
                if not self._lazy[n]:
                    self._open_segment(n)

    # ------------------------------------------------------------------ 权重池
    @property
    def weight_names(self) -> list[str]:
        return list(self._weight_refs)

    def _fill_pool_from_native(self, native_path: str, native_desc: dict | None = None) -> dict:
        """G4：从原生权重文件直接灌入共享 DRAM 池（不落 weights.bin / 不整份复制）。

        同 dtype 权重走 memcpy 直拷（源只读 mmap/raw_data 视图 -> 池）；需要
        f32→f16、bf16 解码、GGUF 量化反量化或 3×3 空间转置的权重按张量逐个
        处理，峰值额外内存只有一个张量。
        """
        from .native_weights import NativeWeightSource, mount_stats_init, source_name_for_weight

        st = mount_stats_init()
        t0 = time.perf_counter()
        src = NativeWeightSource(native_path)
        st["pool_source"] = "native"
        st["native_path"] = src.path
        st["native_format"] = src.fmt
        desc = native_desc or {}
        ns = self.manifest.get("native_source") if isinstance(self.manifest.get("native_source"), dict) else {}
        src_meta = self.manifest.get("source") or {}
        default_transform = desc.get("transform") or ns.get("transform")
        if default_transform is None and (desc.get("spatial_transpose_3x3") or ns.get("spatial_transpose_3x3")
                                          or src_meta.get("spatial_transpose_3x3")):
            default_transform = "spatial_transpose_3x3"
        seen: set[tuple] = set()
        try:
            for seg in self.manifest["segments"]:
                for w in seg.get("weights", []):
                    key = (w.get("name"), int(w.get("offset", 0)), int(w.get("nbytes", 0)))
                    if key in seen:
                        continue
                    seen.add(key)
                    sname = source_name_for_weight(w)
                    if sname not in src:
                        raise KeyError(
                            f"挂载权重 {w.get('name')!r} 在原生文件 {src.path} 中找不到张量 {sname!r}"
                        )
                    off, nb = int(w.get("offset", 0)), int(w.get("nbytes", 0))
                    shape = tuple(int(x) for x in (w.get("shape") or []))
                    dtype_name = str(w.get("dtype") or self.weight_dtype)
                    transform = w.get("native_transform") or default_transform
                    if dtype_name == "bfloat16":
                        from .weight_codec import f32_to_bf16_u16

                        tmp = np.empty(shape, dtype=np.float32)
                        stat = src.write_into(sname, tmp, transform=transform)
                        dst = self.pool.array[off:off + nb].view(np.uint16).reshape(shape)
                        dst[...] = f32_to_bf16_u16(tmp)
                        stat["direct"] = False
                    elif dtype_name == "int8" and "scale_offset" not in w:
                        dst = self.pool.array[off:off + nb].view(np.int8).reshape(shape)
                        stat = src.write_into(sname, dst, transform=transform)
                    elif dtype_name in ("float16", "float32"):
                        np_dt = np.float16 if dtype_name == "float16" else np.float32
                        n_elem = int(np.prod(shape)) if shape else 1
                        if nb != n_elem * np.dtype(np_dt).itemsize:
                            raise ValueError(
                                f"挂载权重 {w.get('name')!r} 池条目字节数 {nb} 与 {dtype_name} 布局不符"
                            )
                        dst = self.pool.array[off:off + nb].view(np_dt).reshape(shape)
                        stat = src.write_into(sname, dst, transform=transform)
                    else:
                        raise ValueError(
                            f"挂载权重 {w.get('name')!r} 的 dtype {dtype_name!r} 暂不支持直接灌池"
                        )
                    st["native_weights"] += 1
                    if stat.get("direct"):
                        st["native_direct_weights"] += 1
                        st["native_direct_bytes"] += int(stat["bytes"])
                    else:
                        st["native_converted_weights"] += 1
                        st["native_converted_bytes"] += int(stat["bytes"])
                        st["native_peak_temp_bytes"] = max(st["native_peak_temp_bytes"], nb)
        finally:
            src.close()
        st["native_fill_s"] = time.perf_counter() - t0
        self.native_stats.update(st)
        return st

    def _apply_weight_values(self, values: dict) -> int:
        written = 0
        for name, arr in values.items():
            refs = self._weight_refs.get(name)
            if not refs:
                continue
            a = np.ascontiguousarray(_to_numpy(arr), dtype=self._np_weight_dtype)
            for seg_name, w in refs:
                shape = tuple(int(x) for x in w.get("shape", []))
                if shape and tuple(a.shape) != shape:
                    raise ValueError(
                        f"权重 {name}（段 {seg_name}）shape={shape}，收到 {tuple(a.shape)}"
                    )
                off = int(w["offset"])
                nbytes = int(w["nbytes"])
                raw = a.tobytes()
                if len(raw) != nbytes:
                    raise ValueError(f"权重 {name} 字节数不匹配：期望 {nbytes}，收到 {len(raw)}")
                self.pool.array[off:off + nbytes] = np.frombuffer(raw, dtype=np.uint8)
                written += 1
        return written

    def set_weight(self, name: str, arr) -> None:
        """把池里某个原始权重原位替换（支持热更新，不重编译/不重建图）。"""
        if name not in self._weight_refs:
            raise KeyError(f"manifest 里没有权重 {name!r}")
        written = self._apply_weight_values({name: arr})
        if written == 0:
            raise KeyError(f"没有写入权重 {name!r}")
        # 简单校验：调用方若把 shape 写错，_apply_weight_values 会先抛错。
        return None

    def weight_pool_snapshot(self) -> np.ndarray:
        """返回池的字节视图（只读用途，不要直接改除非知道自己在做什么）。"""
        return self.pool.array

    def weight_view(self, name: str, segment: str | None = None) -> np.ndarray:
        """返回池内某个原始权重的零拷贝 numpy 视图（f16/f32 原始语义形状）。

        这是给 GPU 侧分块 staging 的接口：拿到视图后可直接分块拷到 XPU scratch，
        不用再维护第二份全量原始权重。注意视图直接指向池内存，修改视图等价于
        修改池内权重（会直接影响后续 NPU 执行）；只读使用请自行 .copy()。
        """
        refs = self._weight_refs.get(name)
        if not refs:
            raise KeyError(f"manifest 里没有权重 {name!r}")
        if segment is not None:
            hit = [w for s, w in refs if s == segment]
            if not hit:
                raise KeyError(f"segment {segment!r} 里没有权重 {name!r}")
            w = hit[0]
        else:
            w = refs[0][1]
        off = int(w["offset"])
        nbytes = int(w["nbytes"])
        raw = self.pool.array[off:off + nbytes]
        shape = tuple(int(x) for x in w.get("shape", []))
        return raw.view(self._np_weight_dtype).reshape(shape)

    def weight_views(self, segment: str | None = None):
        """按 (name, view) 迭代池内权重视图；segment 给定时只列该段的权重。"""
        seen = set()
        for sname, seg in self.segments.items():
            if segment is not None and sname != segment:
                continue
            for w in seg.get("weights", []):
                nm = w["name"]
                if nm in seen:
                    continue
                seen.add(nm)
                yield nm, self.weight_view(nm, segment=sname)

    # ------------------------------------------------------------------ 图管理
    def _open_segment(self, name: str) -> zero.Graph:
        if name in self._graphs:
            return self._graphs[name]
        seg = self.segments[name]
        t0 = time.perf_counter()
        weights = seg.get("weights", [])
        # manifest 里的权重名用于全局索引；不同模型的 blob 端口名可能仍是原名（SDXL
        # legacy blob 每个段里都叫 weight/bias 等），用可选字段 input 映射到 blob 端口。
        weight_ports = {w.get("input", w["name"]) for w in weights}
        bindings = {
            w.get("input", w["name"]): self.pool_address + int(w["offset"])
            for w in weights
        }
        blob_path = seg["blob"]
        if not os.path.isabs(blob_path):
            blob_path = os.path.join(self.base_dir, blob_path)
        g = self.rt.load_file(blob_path, bindings=bindings)
        actual_inputs = {a.name: a for a in g.inputs}
        missing_w = sorted(n for n in weight_ports if n not in actual_inputs)
        if missing_w:
            try:
                g.close()
            finally:
                pass
            raise ValueError(
                f"segment {name!r} 的权重输入 {missing_w[:3]} 不在 blob 输入里（共 {len(missing_w)} 个）"
            )
        # 权重之外剩下的就是激活输入；按 manifest 顺序建立语义名→blob 端口名映射。
        act_args = [a for a in g.inputs if a.name not in weight_ports]
        meta_in = seg["inputs"]
        if len(act_args) != len(meta_in):
            raise ValueError(
                f"segment {name!r} 激活输入数不匹配：manifest {len(meta_in)}，blob {len(act_args)}"
            )
        self._in_map[name] = {m["name"]: a.name for m, a in zip(meta_in, act_args)}
        meta_out = seg["outputs"]
        if len(g.outputs) != len(meta_out):
            raise ValueError(
                f"segment {name!r} 输出数不匹配：manifest {len(meta_out)}，blob {len(g.outputs)}"
            )
        self._out_map[name] = {m["name"]: a.name for m, a in zip(meta_out, g.outputs)}
        if self._prequeue:
            try:
                g._ensure_pipeline()
            except Exception as e:  # noqa: BLE001
                self._log(f"[dyn] 警告：segment {name} 预建命令队列失败（将延迟到首次调用）：{e}")
        dt = time.perf_counter() - t0
        self.graph_load_s[name] = self.graph_load_s.get(name, 0.0) + dt
        self._load_time_total += dt
        self._graphs[name] = g
        return g

    def _feed_args(self, name: str, feeds: dict) -> dict[str, np.ndarray]:
        seg = self.segments[name]
        meta_in = seg["inputs"]
        in_map = self._in_map[name]
        out = {}
        for m in meta_in:
            nm = m["name"]
            if nm not in feeds:
                raise KeyError(
                    f"segment {name!r} 缺少输入 {nm!r}，需要 {[x['name'] for x in meta_in]}"
                )
            src = _to_numpy(feeds[nm])
            # 部分 legacy 适配 manifest 不记录激活 shape（由调用方保证），此时直接透传。
            if m.get("shape"):
                shape = tuple(int(x) for x in m["shape"])
                if tuple(src.shape) != shape:
                    same_size = src.size == (int(np.prod(shape)) if shape else 1)
                    if same_size:
                        src = np.reshape(src, shape)
                    else:
                        raise ValueError(
                            f"segment {name!r} 输入 {nm!r} shape 应为 {shape}，收到 {tuple(src.shape)}"
                        )
            out[in_map[nm]] = src
        return out

    def call(self, segment: str, **feeds) -> dict[str, np.ndarray]:
        """执行一个 segment；返回 {语义输出名: numpy 数组}。

        segment 标记为 lazy 时每次调用后关闭图（与 SDXL 重图策略一致）；
        常驻段则一直保留图。
        """
        if self._closed:
            raise RuntimeError("DynamicModelRuntime 已关闭")
        if segment not in self.segments:
            raise KeyError(f"没有 segment {segment!r}，可用：{self._seg_order}")
        g = self._graphs.get(segment)
        opened_here = False
        if g is None:
            g = self._open_segment(segment)
            opened_here = True
        try:
            feeds_pos = self._feed_args(segment, feeds)
            raw = g.run(feeds_pos)
        finally:
            if opened_here and self._lazy[segment] and segment not in self._keep:
                g.close()
                self._graphs.pop(segment, None)
        out = {}
        out_map = self._out_map[segment]
        for m in self.segments[segment]["outputs"]:
            sem = m["name"]
            val = raw[out_map[sem]]
            dt = m.get("dtype", "float32")
            if dt in ("float32", "float64"):
                val = val.astype(np.float32, copy=False)
            elif dt == "float16":
                val = val.astype(np.float16, copy=False)
            elif dt == "int64":
                val = val.astype(np.int64, copy=False)
            elif dt == "int32":
                val = val.astype(np.int32, copy=False)
            elif dt == "bool":
                val = val.astype(np.bool_, copy=False)
            out[sem] = val
        self.call_count[segment] += 1
        return out

    def run(self, *args, **feeds) -> np.ndarray | dict[str, np.ndarray]:
        """单段模型快捷入口：run(x) 或 run(x=...) / run(hidden_states=...)。

        - 位置参数按 manifest inputs 顺序对应；
        - 只有一个输出时直接返回 ndarray；多个输出时返回 dict。
        """
        if len(self._seg_order) != 1:
            raise RuntimeError(
                f"manifest 有 {len(self._seg_order)} 个 segment，请用 call(segment_name, **feeds)"
            )
        seg = self._seg_order[0]
        meta_in = self.segments[seg]["inputs"]
        named = dict(feeds)
        if args:
            if len(args) + len(named) != len(meta_in):
                raise ValueError(
                    f"需要 {len(meta_in)} 个输入，收到位置 {len(args)} + 命名 {len(named)}"
                )
            for m, a in zip(meta_in, args):
                named.setdefault(m["name"], a)
        res = self.call(seg, **named)
        meta_out = self.segments[seg]["outputs"]
        if len(meta_out) == 1:
            return res[meta_out[0]["name"]]
        return res

    @classmethod
    def from_pack(cls, pack_path: str, **kwargs) -> "DynamicModelRuntime":
        """从 WeightPack（pack.json 或其目录）构造运行时。"""
        return cls(pack_path, **kwargs)

    def stats(self) -> dict:
        return {
            "name": self.name,
            "architecture": self.architecture,
            "pool_bytes": self.pool_bytes,
            "pool_load_s": self.pool_load_s,
            "graph_load_s": dict(self.graph_load_s),
            "resident_segments": sorted(self._graphs),
            "lazy_segments": sorted(n for n, v in self._lazy.items() if v and n not in self._graphs),
            "call_count": dict(self.call_count),
        }

    def close(self) -> None:
        if self._closed:
            return
        if self.pack is not None and hasattr(self.pack, "close_native"):
            try:
                self.pack.close_native()
            except Exception:  # noqa: BLE001
                pass
        for g in list(self._graphs.values()):
            try:
                g.close()
            except Exception:  # noqa: BLE001
                pass
        self._graphs.clear()
        try:
            self.pool.free(self.rt)
        except Exception:  # noqa: BLE001
            pass
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
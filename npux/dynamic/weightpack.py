"""通用权重包（WeightPack）：把 manifest/blob/权重池固化成可移植的目录格式。

设计目标
--------
* 与模型架构解耦：SDXL UNet、ONNX/NFIR 单段模型、后续 LLM/视频模型都使用同一
  份 ``pack.json + weights.bin + blobs/*.blob`` 布局；架构差异只体现在 metadata、
  segment 划分和设备切分策略里。
* 与前端解耦：ComfyUI、独立 CLI、HTTP 服务都只通过 WeightPack/DynamicModelRuntime
  读取权重，不再各自解析 checkpoint/index。
* 与存储解耦：权重池保存打包后的原始字节（f16/f32/int8 等均可，size 由权重决定），
  ``pack.json`` 记录每个 tensor 的 offset/nbytes/shape/dtype 与布局变换记录。

``pack.json`` 同时保持与 ``manifest.py`` 的 manifest_version=1 兼容，因此
DynamicModelRuntime 既可以直接接收 ``manifest.json``，也可以直接接收 ``pack.json``。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil

import numpy as np

from .manifest import ALIGN, MANIFEST_VERSION, align_up, load_manifest, save_manifest

PACK_FORMAT = "npupack"
PACK_VERSION = 1


def _decode_entry_bytes(raw: bytes, w: dict, default_dtype: str, scale_raw: bytes | None = None):
    """把池里一个权重条目的原始字节还原成 numpy 数组。

    float16/float32 保持原生 dtype；bfloat16/int8 反量化/展开成 float32。
    """
    from .weight_codec import decode_bf16, decode_int8

    dtype = str(w.get("dtype") or default_dtype)
    shape = tuple(int(x) for x in (w.get("shape") or []))
    if dtype == "float16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).copy()
    if dtype == "float32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype in ("bfloat16", "bf16"):
        return decode_bf16(raw, shape)
    if dtype == "int8":
        if scale_raw is None:
            # 原始 int8 权重（如外部 ONNX QDQ 模型的量化权重）：按 int8 语义返回，
            # 由图中的 DequantizeLinear 节点完成反量化。
            return np.frombuffer(raw, dtype=np.int8).reshape(shape).copy()
        return decode_int8(raw, shape, scale_raw, w.get("scale_shape"))
    raise WeightPackError(f"权重 {w.get('name')!r} 的存储 dtype {dtype!r} 暂不支持读取")


class WeightPackError(ValueError):
    """WeightPack 结构/校验错误。"""


def _rel_or_copied(src_path: str, base_dir: str, out_dir: str,
                   preferred_name: str, log=None) -> str:
    """把 src 相对 out_dir 表示；若 src 不在 out_dir 内则复制进 out_dir。"""
    src_abs = os.path.abspath(
        src_path if os.path.isabs(src_path) else os.path.join(base_dir, src_path)
    )
    if not os.path.isfile(src_abs):
        raise FileNotFoundError(f"权重包所需文件不存在：{src_abs}")
    out_abs = os.path.abspath(out_dir)
    try:
        inside = os.path.commonpath([src_abs, out_abs]) == out_abs
    except ValueError:
        inside = False
    if inside:
        return os.path.relpath(src_abs, out_abs).replace(os.sep, "/")
    dst = os.path.join(out_abs, preferred_name)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    src_size = os.path.getsize(src_abs)
    if not os.path.exists(dst) or os.path.getsize(dst) != src_size:
        tmp = dst + ".tmp"
        shutil.copyfile(src_abs, tmp)
        os.replace(tmp, dst)
        if log:
            log(f"[pack] copied {os.path.basename(src_abs)} -> {os.path.relpath(dst, out_abs)}")
    return os.path.relpath(dst, out_abs).replace(os.sep, "/")


def _normalize_transforms(transforms) -> list[dict]:
    out = []
    for t in transforms or []:
        if isinstance(t, str):
            out.append({"type": t})
        elif isinstance(t, dict):
            out.append(dict(t))
        else:
            raise TypeError(f"transform 必须是 str 或 dict，收到 {type(t).__name__}")
    return out


def _fingerprint(manifest: dict) -> str:
    """基于结构/偏移/大小生成稳定指纹，不读取大权重池内容。"""
    h = hashlib.sha256()
    h.update(str(manifest.get("weight_dtype", "")).encode())
    h.update(str(manifest.get("pool_bytes", 0)).encode())
    ns = manifest.get("native_source")
    if isinstance(ns, dict):
        h.update(("native:" + str(ns.get("path", "")) + ":" + str(ns.get("format", ""))).encode())
    for seg in manifest.get("segments", []):
        h.update(str(seg.get("name", "")).encode())
        h.update(str(seg.get("blob_bytes", 0)).encode())
        for w in seg.get("weights", []):
            h.update("|".join(str(w.get(k, "")) for k in
                              ("name", "input", "offset", "nbytes", "shape", "dtype")).encode())
    return h.hexdigest()[:16]


def build_weightpack(
    manifest_path: str,
    out_dir: str | None = None,
    *,
    name: str | None = None,
    architecture: str | None = None,
    weight_dtype: str | None = None,
    transforms=None,
    metadata: dict | None = None,
    allow_missing_pool: bool = False,
    log=None,
) -> "WeightPack":
    """把动态 manifest 目录固化成 WeightPack。

    - ``out_dir`` 为空或与 manifest 同目录时，就地写 ``pack.json``（不复制 blob/pool）。
    - 输出到新目录时，把 blob 复制到 ``blobs/``、权重池复制为 ``weights.bin``，
      生成自包含权重包；pad/offset 布局保持不变，不重新打包权重。
    - SDXL 这类运行时灌池（manifest pool=null、pool_bytes>0）的包需要显式
      ``allow_missing_pool=True``，生成的 pack 会标记 ``runtime_filled=True``。
    """
    manifest_path = os.path.abspath(manifest_path)
    base_dir = os.path.dirname(manifest_path)
    out_dir = os.path.abspath(out_dir or base_dir)
    os.makedirs(out_dir, exist_ok=True)
    if log is None:
        log = lambda _m: None  # noqa: E731

    m = load_manifest(manifest_path)
    pack = json.loads(json.dumps(m, ensure_ascii=False))
    pack["format"] = PACK_FORMAT
    pack["pack_version"] = PACK_VERSION
    pack["manifest_version"] = int(m.get("manifest_version", MANIFEST_VERSION))
    pack["name"] = name or m.get("name") or os.path.basename(out_dir)
    pack["architecture"] = (
        architecture or m.get("architecture")
        or (m.get("source") or {}).get("format")
        or m.get("kind") or "generic"
    )
    if weight_dtype:
        pack["weight_dtype"] = weight_dtype
    pack["align"] = int(pack.get("align", ALIGN))

    # 权重池文件：同名就地保留，否则复制成 weights.bin；pool 缺失时按策略处理。
    pool_bytes = int(pack.get("pool_bytes", 0) or 0)
    pool_field = m.get("pool")
    pool_src_abs = None
    if pool_field:
        pool_src_abs = pool_field if os.path.isabs(pool_field) else os.path.join(base_dir, pool_field)
    if pool_src_abs and os.path.isfile(pool_src_abs):
        pack["pool"] = _rel_or_copied(pool_src_abs, base_dir, out_dir, "weights.bin", log=log)
        actual = os.path.getsize(os.path.join(out_dir, pack["pool"]))
        if actual != pool_bytes:
            raise WeightPackError(
                f"权重池大小不匹配：manifest pool_bytes={pool_bytes}，文件 {actual}（{pool_src_abs}）"
            )
        pack["runtime_filled"] = False
    elif pool_bytes > 0 and m.get("native_source"):
        # G4 挂载型：权重不重打包，pool 为 None，native_source 指向原始权重文件
        pack["pool"] = None
        pack["runtime_filled"] = False
        ns = dict(m["native_source"]) if isinstance(m["native_source"], dict) else {"path": str(m["native_source"])}
        if ns.get("path") and not os.path.isabs(str(ns["path"])):
            ns["path"] = os.path.abspath(os.path.join(base_dir, str(ns["path"])))
        pack["native_source"] = ns
    elif pool_bytes > 0:
        if not allow_missing_pool:
            raise FileNotFoundError(
                f"manifest 声明 pool_bytes={pool_bytes} 但没有权重池文件（pool={pool_field!r}）；"
                "运行时灌池模型请传 allow_missing_pool=True 或改用 native_source 挂载"
            )
        pack["pool"] = None
        pack["runtime_filled"] = True
    else:
        pack["pool"] = None
        pack["runtime_filled"] = False

    # blob 文件：就地保留相对路径，跨目录时复制成 blobs/<safe>.blob。
    used_names: set[str] = set()
    for i, seg in enumerate(pack.get("segments", [])):
        blob = seg.get("blob")
        if not blob:
            continue
        blob_src = blob if os.path.isabs(blob) else os.path.join(base_dir, blob)
        safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in seg["name"] or f"seg{i}")
        base_name = safe + ".blob"
        cand = base_name
        k = 1
        while cand in used_names:
            cand = f"{safe}_{k}.blob"
            k += 1
        used_names.add(cand)
        seg["blob"] = _rel_or_copied(blob_src, base_dir, out_dir, f"blobs/{cand}", log=log)
        blob_abs = os.path.join(out_dir, seg["blob"])
        if seg.get("blob_bytes") and os.path.getsize(blob_abs) != int(seg["blob_bytes"]):
            raise WeightPackError(
                f"segment {seg.get('name')!r} blob_bytes={seg.get('blob_bytes')} "
                f"与实际文件 {os.path.getsize(blob_abs)} 不一致"
            )

    # 自研 IR 图结构：保留进 ir/<safe>.json，供 CPU IRSegmentExecutor
    # 直接还原 Graph 执行；不需要 ONNX，也不重复保存权重（权重从 pool 还原）。
    used_ir: set[str] = set()
    for i, seg in enumerate(pack.get("segments", [])):
        ir_rel = seg.get("ir")
        if not ir_rel:
            continue
        safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in seg["name"] or f"seg{i}")
        cand = safe + ".json"
        k = 1
        while cand in used_ir:
            cand = f"{safe}_{k}.json"
            k += 1
        used_ir.add(cand)
        seg["ir"] = _rel_or_copied(ir_rel, base_dir, out_dir, f"ir/{cand}", log=log)
        ir_abs = os.path.join(out_dir, seg["ir"])
        seg["ir_bytes"] = os.path.getsize(ir_abs)

    # metadata / transforms
    meta_out = dict(m.get("metadata") or {})
    if metadata:
        meta_out.update(metadata)
    pack["metadata"] = meta_out
    tr = _normalize_transforms(m.get("transforms"))
    tr += _normalize_transforms(transforms)
    pack["transforms"] = tr
    if "source" not in pack:
        pack["source"] = {}
    if isinstance(pack["source"], dict):
        pack["source"].setdefault("source_manifest", os.path.basename(manifest_path))

    pack["total_weight_bytes"] = int(
        pack.get("total_weight_bytes")
        or sum(int(w.get("nbytes", 0)) for seg in pack.get("segments", []) for w in seg.get("weights", []))
    )
    pack["fingerprint"] = _fingerprint(pack)

    pack_path = os.path.join(out_dir, "pack.json")
    save_manifest(pack, pack_path)
    log(
        f"[pack] {pack['name']}: {len(pack.get('segments', []))} segments, "
        f"pool={pool_bytes/1e6:.2f}MB, weight_dtype={pack.get('weight_dtype')}, "
        f"architecture={pack.get('architecture')} -> {pack_path}"
    )
    return WeightPack(pack, out_dir, pack_path=pack_path)


class WeightPack:
    """已加载的权重包描述 + 校验 + 运行时/独立执行入口。"""

    def __init__(self, data: dict, base_dir: str, pack_path: str | None = None):
        if int(data.get("pack_version", 0)) != PACK_VERSION or data.get("format") != PACK_FORMAT:
            raise WeightPackError(
                f"不是 WeightPack（format={data.get('format')!r}, pack_version={data.get('pack_version')!r}）"
            )
        if int(data.get("manifest_version", 0)) != MANIFEST_VERSION:
            raise WeightPackError(
                f"不支持的 manifest_version={data.get('manifest_version')!r}（期望 {MANIFEST_VERSION}）"
            )
        if not data.get("segments"):
            raise WeightPackError("WeightPack 没有 segments")
        self.data = data
        self.base_dir = os.path.abspath(base_dir)
        self.pack_path = os.path.abspath(pack_path) if pack_path else None
        # 原生权重挂载覆盖（G4）：不必改 pack.json，即可指定 safetensors/onnx/gguf/pth 来源
        self._native_override: str | None = None
        self._native_cache: dict[str, object] = {}

    # ------------------------------------------------------------------ 读取
    @classmethod
    def load(cls, path: str) -> "WeightPack":
        p = os.path.abspath(path)
        if os.path.isdir(p):
            p = os.path.join(p, "pack.json")
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data, os.path.dirname(p), pack_path=p)

    @property
    def name(self) -> str:
        return str(self.data.get("name") or "")

    @property
    def architecture(self) -> str:
        return str(self.data.get("architecture") or "generic")

    @property
    def weight_dtype(self) -> str:
        return str(self.data.get("weight_dtype") or "float16")

    def precision_boundary(self) -> dict | None:
        """bf16→f16(2^k 缩放) 精度边界元数据（非 bf16 边界包返回 None）。"""
        meta = self.data.get("metadata") or {}
        return meta.get("bf16_boundary")

    @property
    def pool_bytes(self) -> int:
        return int(self.data.get("pool_bytes", 0) or 0)

    @property
    def pool_path(self) -> str | None:
        rel = self.data.get("pool")
        return os.path.join(self.base_dir, rel) if rel else None

    @property
    def runtime_filled(self) -> bool:
        return bool(self.data.get("runtime_filled", False))

    def mount_native(self, path: str) -> "WeightPack":
        """G4：把原生权重文件（onnx/safetensors/pth/gguf）挂到本 pack 上。

        不修改 pack.json，不重打包；运行时直接从该文件读取权重灌入共享 DRAM 池。
        """
        p = os.path.abspath(path)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"原生权重文件不存在：{p}")
        self._native_override = p
        return self

    @property
    def native_source(self) -> dict | None:
        """原生权重来源描述；未挂载返回 None。"""
        if self._native_override:
            fmt = os.path.splitext(self._native_override)[1].lower().lstrip(".")
            fmt = {"sft": "safetensors", "pt": "pth", "ckpt": "pth"}.get(fmt, fmt)
            return {
                "format": fmt,
                "path": self._native_override,
                "mounted_runtime_override": True,
            }
        ns = self.data.get("native_source")
        if not ns:
            return None
        if isinstance(ns, str):
            ns = {"format": os.path.splitext(ns)[1].lower().lstrip("."), "path": ns}
        return dict(ns)

    @property
    def native_mounted(self) -> bool:
        return self.native_source is not None

    def native_source_path(self) -> str | None:
        ns = self.native_source
        if not ns or not ns.get("path"):
            return None
        p = str(ns["path"])
        return p if os.path.isabs(p) else os.path.abspath(os.path.join(self.base_dir, p))

    def native_transform_for(self, w: dict):
        """单个权重条目是否需要挂载期布局变换（如 SDXL 3x3 空间转置）。"""
        if w.get("native_transform"):
            return w["native_transform"]
        ns = self.native_source or {}
        if ns.get("transform"):
            return ns["transform"]
        src = self.data.get("source") or {}
        if ns.get("spatial_transpose_3x3") or src.get("spatial_transpose_3x3"):
            return "spatial_transpose_3x3"
        return None

    @property
    def segments(self) -> list[dict]:
        return list(self.data.get("segments") or [])

    def tensors(self) -> list[dict]:
        """展开所有 segment 的权重条目（附带 segment 名）。"""
        out = []
        for seg in self.segments:
            for w in seg.get("weights", []):
                rec = dict(w)
                rec.setdefault("segment", seg.get("name"))
                out.append(rec)
        return out

    # ------------------------------------------------------------------ 校验/转换
    def validate(self, check_files: bool = True) -> dict:
        """校验 pack 结构、文件存在性、pool_bytes 与权重偏移越界。"""
        if int(self.data.get("manifest_version", 0)) != MANIFEST_VERSION:
            raise WeightPackError("manifest_version 不匹配")
        pool_bytes = self.pool_bytes
        pool_rel = self.data.get("pool")
        if pool_rel and check_files:
            pp = self.pool_path
            if not pp or not os.path.isfile(pp):
                raise WeightPackError(f"权重池文件缺失：{pp}")
            sz = os.path.getsize(pp)
            if sz != pool_bytes:
                raise WeightPackError(f"权重池大小不匹配：pack pool_bytes={pool_bytes}，文件={sz}")
        if pool_bytes > 0 and not pool_rel and not self.runtime_filled and not self.native_mounted:
            raise WeightPackError("pool_bytes>0 但没有 pool 文件，也未标记 runtime_filled 或 native_source")
        if self.native_mounted and check_files:
            nsp = self.native_source_path()
            if not nsp or not os.path.isfile(nsp):
                raise WeightPackError(f"native_source 权重文件缺失：{nsp}")

        n_tensors = 0
        seg_names = set()
        for seg in self.segments:
            nm = seg.get("name")
            if not nm:
                raise WeightPackError("segment 缺少 name")
            if nm in seg_names:
                raise WeightPackError(f"segment 名重复：{nm!r}")
            seg_names.add(nm)
            blob = seg.get("blob")
            if check_files:
                if not blob:
                    raise WeightPackError(f"segment {nm!r} 缺少 blob")
                bp = blob if os.path.isabs(blob) else os.path.join(self.base_dir, blob)
                if not os.path.isfile(bp):
                    raise WeightPackError(f"segment {nm!r} 的 blob 不存在：{bp}")
                if seg.get("blob_bytes") and os.path.getsize(bp) != int(seg["blob_bytes"]):
                    raise WeightPackError(
                        f"segment {nm!r} blob_bytes={seg['blob_bytes']} 与文件 "
                        f"{os.path.getsize(bp)} 不一致"
                    )
                ir_rel = seg.get("ir")
                if ir_rel:
                    ip = ir_rel if os.path.isabs(ir_rel) else os.path.join(self.base_dir, ir_rel)
                    if not os.path.isfile(ip):
                        raise WeightPackError(f"segment {nm!r} 的 IR 图不存在：{ip}")
                    if seg.get("ir_bytes") and os.path.getsize(ip) != int(seg["ir_bytes"]):
                        raise WeightPackError(
                            f"segment {nm!r} ir_bytes={seg['ir_bytes']} 与文件 "
                            f"{os.path.getsize(ip)} 不一致"
                        )
            for w in seg.get("weights", []):
                n_tensors += 1
                off = int(w.get("offset", 0))
                nb = int(w.get("nbytes", 0))
                if off < 0 or nb < 0:
                    raise WeightPackError(f"segment {nm!r} 权重 {w.get('name')!r} 负 offset/nbytes")
                if pool_bytes and off + nb > pool_bytes:
                    raise WeightPackError(
                        f"segment {nm!r} 权重 {w.get('name')!r} 越界：offset={off} nbytes={nb} > pool={pool_bytes}"
                    )
                if "scale_offset" in w:
                    so, sn = int(w.get("scale_offset", 0)), int(w.get("scale_nbytes", 0))
                    if so < 0 or sn <= 0 or (pool_bytes and so + sn > pool_bytes):
                        raise WeightPackError(
                            f"segment {nm!r} 权重 {w.get('name')!r} scale 越界："
                            f"offset={so} nbytes={sn} > pool={pool_bytes}"
                        )
        return {
            "name": self.name,
            "architecture": self.architecture,
            "weight_dtype": self.weight_dtype,
            "pool_bytes": pool_bytes,
            "segments": len(self.segments),
            "tensors": n_tensors,
            "runtime_filled": self.runtime_filled,
            "fingerprint": self.data.get("fingerprint"),
        }

    def to_manifest(self) -> dict:
        """转成 DynamicModelRuntime/load_manifest 可直接接受的 manifest dict。"""
        m = json.loads(json.dumps(self.data, ensure_ascii=False))
        m["manifest_version"] = int(m.get("manifest_version", MANIFEST_VERSION))
        return m

    def info(self) -> dict:
        d = self.data
        return {
            "pack_path": self.pack_path,
            "name": self.name,
            "architecture": self.architecture,
            "weight_dtype": self.weight_dtype,
            "pool": d.get("pool"),
            "pool_bytes": self.pool_bytes,
            "total_weight_bytes": int(d.get("total_weight_bytes", 0) or 0),
            "runtime_filled": self.runtime_filled,
            "native_mounted": self.native_mounted,
            "native_source": (self.native_source or {}).get("path") if self.native_mounted else None,
            "fingerprint": d.get("fingerprint"),
            "segments": [s.get("name") for s in self.segments],
            "num_segments": len(self.segments),
            "num_tensors": sum(len(s.get("weights", [])) for s in self.segments),
            "ir_segments": [s.get("name") for s in self.segments if s.get("ir")],
            "transforms": d.get("transforms") or [],
            "metadata": d.get("metadata") or {},
        }

    # ------------------------------------------------------------------ 权重读取 / 重打包
    def _entry(self, name: str, segment: str | None = None) -> dict:
        for seg in self.segments:
            if segment is not None and seg.get("name") != segment:
                continue
            for w in seg.get("weights", []):
                if w.get("name") == name or w.get("input") == name:
                    return w
        raise KeyError(f"WeightPack 里没有权重 {name!r}")

    def _native_source_obj(self):
        """缓存的 NativeWeightSource（保持 mmap/ONNX 缓冲生命周期以提供零拷贝视图）。"""
        from .native_weights import NativeWeightSource

        nsp = self.native_source_path()
        if not nsp:
            raise WeightPackError("该 WeightPack 未挂载原生权重来源")
        obj = self._native_cache.get(nsp)
        if obj is None:
            obj = NativeWeightSource(nsp)
            self._native_cache[nsp] = obj
        return obj

    def close_native(self) -> None:
        for obj in list(self._native_cache.values()):
            try:
                obj.close()
            except Exception:
                pass
        self._native_cache.clear()

    def view_weight_entry(self, w: dict) -> np.ndarray:
        """G4：从原生权重文件零拷贝读取单个条目（布局变换/dtype 转换时按张量转换）。"""
        from .native_weights import source_name_for_weight

        src = self._native_source_obj()
        name = source_name_for_weight(w)
        info = src.info(name)
        shape = tuple(int(x) for x in (w.get("shape") or info["shape"]))
        transform = self.native_transform_for(w)
        expected = src.transformed_shape(info["shape"], transform)
        if shape != expected:
            raise WeightPackError(
                f"挂载权重 {w.get('name')!r} 目标 shape {shape} 与原生 {name!r} "
                f"shape {info['shape']}（变换后 {expected}）不一致"
            )
        target = str(w.get("dtype") or self.weight_dtype)
        # int8 / bf16 语义与 _decode_entry_bytes 保持一致
        if target in ("bfloat16", "bf16"):
            arr = src.view(name, dtype="float32")
        elif target == "int8" and "scale_offset" not in w:
            arr = src.view(name, dtype="int8")
        elif target == "int8":
            arr = src.view(name, dtype="int8").astype(np.float32)
        else:
            arr = src.view(name, dtype=target)
        return src._apply_transform(arr, transform)

    def read_weight_entry(self, w: dict, fp=None) -> np.ndarray:
        """读取并解码单个权重条目（f16/f32 原生，bf16/int8 还原为 f32）。"""
        if self.native_mounted and (self._native_override or not self.pool_path):
            return self.view_weight_entry(w)
        if self.runtime_filled or not self.pool_path:
            raise WeightPackError("runtime_filled 权重包的权重池在运行时才填充，无法静态读取")
        own = fp is None
        if own:
            fp = open(self.pool_path, "rb")
        try:
            off, nb = int(w.get("offset", 0)), int(w.get("nbytes", 0))
            fp.seek(off)
            raw = fp.read(nb)
            if len(raw) != nb:
                raise WeightPackError(f"权重 {w.get('name')!r} 读取越界：offset={off} nbytes={nb}")
            scale_raw = None
            if "scale_offset" in w:
                so, sn = int(w["scale_offset"]), int(w.get("scale_nbytes", 0))
                fp.seek(so)
                scale_raw = fp.read(sn)
                if len(scale_raw) != sn:
                    raise WeightPackError(f"权重 {w.get('name')!r} scale 读取越界")
            return _decode_entry_bytes(raw, w, self.weight_dtype, scale_raw)
        finally:
            if own:
                fp.close()

    def read_weight(self, name: str, segment: str | None = None) -> np.ndarray:
        """按权重名读取权重；bfloat16 与 int8 自动反量化成 float32。"""
        return self.read_weight_entry(self._entry(name, segment))

    def repack(
        self,
        out_dir: str,
        weight_dtype: str = "bfloat16",
        *,
        bits: int = 8,
        min_numel: int = 256,
        log=None,
    ) -> "WeightPack":
        """按新的存储精度重新写一份自包含 WeightPack（blob/IR 原样复制）。

        * ``float16`` / ``float32``：全部权重统一转成该浮点格式；
        * ``bfloat16``：权重存 bf16 位模式（2 字节/元素），读取时还原为 f32；
        * ``int8``：2D 且元素数 >= ``min_numel`` 的权重做 per-output-channel 对称量化，
          int8 数据与 f32 scale 都放进 weights.bin（条目带 scale_offset/scale_nbytes）；
          其余权重保留 float16（源 f32 则 float32）。
        """
        if self.runtime_filled:
            raise WeightPackError("runtime_filled 权重包没有静态权重池，不能 repack")
        if weight_dtype not in ("float16", "float32", "bfloat16", "int8"):
            raise WeightPackError(f"repack 目标精度只支持 float16/float32/bfloat16/int8，收到 {weight_dtype!r}")
        if bits != 8 and weight_dtype == "int8":
            raise WeightPackError("当前 WeightPack repack 的 int8 只支持 8 bit（int4 仍是离线量化实验）")
        out_abs = os.path.abspath(out_dir)
        if out_abs == self.base_dir:
            raise WeightPackError("repack 输出目录不能与源 pack 相同")
        os.makedirs(out_abs, exist_ok=True)
        if log is None:
            log = lambda _m: None  # noqa: E731

        new_data = json.loads(json.dumps(self.data, ensure_ascii=False))
        pool = bytearray()
        stats = {"weights": 0, "bf16": 0, "int8": 0, "kept_float": 0, "src_bytes": 0, "dst_bytes": 0}

        def put(raw: bytes) -> int:
            off = align_up(len(pool), ALIGN)
            if off > len(pool):
                pool.extend(b"\x00" * (off - len(pool)))
            pool.extend(raw)
            return int(off)

        src_pool = open(self.pool_path, "rb")
        try:
            for seg in new_data.get("segments", []):
                for w in seg.get("weights", []):
                    arr = self.read_weight_entry(w, fp=src_pool)
                    stats["weights"] += 1
                    stats["src_bytes"] += arr.nbytes
                    w.pop("scale_offset", None)
                    w.pop("scale_nbytes", None)
                    w.pop("scale_dtype", None)
                    w.pop("scale_shape", None)
                    shape = [int(x) for x in w.get("shape", arr.shape)]
                    if weight_dtype == "bfloat16":
                        from .weight_codec import encode_bf16

                        raw = encode_bf16(arr)
                        w["dtype"] = "bfloat16"
                        stats["bf16"] += 1
                    elif weight_dtype == "int8":
                        from .weight_codec import encode_int8

                        q = encode_int8(arr, bits=8, min_numel=min_numel)
                        if q is not None:
                            qraw, sraw, rows = q
                            w["offset"] = put(qraw)
                            w["nbytes"] = len(qraw)
                            w["dtype"] = "int8"
                            w["scale_offset"] = put(sraw)
                            w["scale_nbytes"] = len(sraw)
                            w["scale_dtype"] = "float32"
                            w["scale_shape"] = [rows, 1]
                            stats["int8"] += 1
                            stats["dst_bytes"] += len(qraw) + len(sraw)
                            continue
                        keep = "float16" if arr.dtype == np.float16 else "float32"
                        raw = np.ascontiguousarray(arr, dtype=np.float16 if keep == "float16" else np.float32).tobytes()
                        w["dtype"] = keep
                        stats["kept_float"] += 1
                    elif weight_dtype == "float16":
                        raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
                        w["dtype"] = "float16"
                    else:
                        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
                        w["dtype"] = "float32"
                    w["offset"] = put(raw)
                    w["nbytes"] = len(raw)
                    stats["dst_bytes"] += len(raw)
        finally:
            src_pool.close()
        if len(pool) < ALIGN:
            pool.extend(b"\x00" * (ALIGN - len(pool)))

        # blob / IR 文件原样复制到新目录（保持相对路径）
        for seg in new_data.get("segments", []):
            for field in ("blob", "ir"):
                rel = seg.get(field)
                if not rel:
                    continue
                if os.path.isabs(rel):
                    rel = os.path.basename(rel)
                    seg[field] = rel
                src = os.path.join(self.base_dir, rel)
                dst = os.path.join(out_abs, rel)
                if not os.path.isfile(src):
                    raise WeightPackError(f"segment {seg.get('name')!r} 的 {field} 文件不存在：{src}")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.abspath(src) != os.path.abspath(dst):
                    shutil.copyfile(src, dst)

        with open(os.path.join(out_abs, "weights.bin"), "wb") as f:
            f.write(pool)
        new_data["pool"] = "weights.bin"
        new_data["pool_bytes"] = len(pool)
        new_data["weight_dtype"] = weight_dtype
        new_data["runtime_filled"] = False
        new_data["total_weight_bytes"] = int(stats["dst_bytes"])
        meta = dict(new_data.get("metadata") or {})
        meta["repack"] = {
            "from": self.weight_dtype, "to": weight_dtype, "bits": bits,
            "min_numel": min_numel, "source_pool_bytes": self.pool_bytes,
            "pool_bytes": len(pool), **{k: stats[k] for k in ("bf16", "int8", "kept_float")},
        }
        new_data["metadata"] = meta
        new_data["fingerprint"] = _fingerprint(new_data)
        pack_path = os.path.join(out_abs, "pack.json")
        save_manifest(new_data, pack_path)
        out = WeightPack(new_data, out_abs, pack_path=pack_path)
        out.validate()
        log(
            f"[pack] repack {self.name}: {self.weight_dtype}->{weight_dtype}，"
            f"pool {self.pool_bytes/1e6:.2f}MB -> {len(pool)/1e6:.2f}MB，"
            f"int8={stats['int8']} bf16={stats['bf16']} kept={stats['kept_float']} → {pack_path}"
        )
        return out

    def open_runtime(self, **kwargs):
        """按本 pack 构造 DynamicModelRuntime（NPU 零拷贝池）。"""
        from .runtime import DynamicModelRuntime

        return DynamicModelRuntime(self.pack_path or self.base_dir, **kwargs)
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

from .manifest import ALIGN, MANIFEST_VERSION, load_manifest, save_manifest

PACK_FORMAT = "npupack"
PACK_VERSION = 1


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
    include_onnx: bool = True,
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
    elif pool_bytes > 0:
        if not allow_missing_pool:
            raise FileNotFoundError(
                f"manifest 声明 pool_bytes={pool_bytes} 但没有权重池文件（pool={pool_field!r}）；"
                "运行时灌池模型请传 allow_missing_pool=True"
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

    # 源 ONNX：保留进 onnx/<safe>.onnx，供 CPU/GPU OnnxSegmentExecutor 做跨设备执行/回退。
    used_onnx: set[str] = set()
    for i, seg in enumerate(pack.get("segments", [])):
        onnx_rel = seg.get("onnx")
        if not onnx_rel:
            continue
        if not include_onnx:
            seg.pop("onnx", None)
            seg.pop("onnx_bytes", None)
            continue
        safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in seg["name"] or f"seg{i}")
        cand = safe + ".onnx"
        k = 1
        while cand in used_onnx:
            cand = f"{safe}_{k}.onnx"
            k += 1
        used_onnx.add(cand)
        seg["onnx"] = _rel_or_copied(onnx_rel, base_dir, out_dir, f"onnx/{cand}", log=log)
        onnx_abs = os.path.join(out_dir, seg["onnx"])
        seg["onnx_bytes"] = os.path.getsize(onnx_abs)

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
        if pool_bytes > 0 and not pool_rel and not self.runtime_filled:
            raise WeightPackError("pool_bytes>0 但没有 pool 文件，也未标记 runtime_filled")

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
                onnx_rel = seg.get("onnx")
                if onnx_rel:
                    op = onnx_rel if os.path.isabs(onnx_rel) else os.path.join(self.base_dir, onnx_rel)
                    if not os.path.isfile(op):
                        raise WeightPackError(f"segment {nm!r} 的源 ONNX 不存在：{op}")
                    if seg.get("onnx_bytes") and os.path.getsize(op) != int(seg["onnx_bytes"]):
                        raise WeightPackError(
                            f"segment {nm!r} onnx_bytes={seg['onnx_bytes']} 与文件 "
                            f"{os.path.getsize(op)} 不一致"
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
            "fingerprint": d.get("fingerprint"),
            "segments": [s.get("name") for s in self.segments],
            "num_segments": len(self.segments),
            "num_tensors": sum(len(s.get("weights", [])) for s in self.segments),
            "onnx_segments": [s.get("name") for s in self.segments if s.get("onnx")],
            "transforms": d.get("transforms") or [],
            "metadata": d.get("metadata") or {},
        }

    def open_runtime(self, **kwargs):
        """按本 pack 构造 DynamicModelRuntime（NPU 零拷贝池）。"""
        from .runtime import DynamicModelRuntime

        return DynamicModelRuntime(self.pack_path or self.base_dir, **kwargs)
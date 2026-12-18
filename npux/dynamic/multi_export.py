"""多段 ONNX → 单个 WeightPack 的批量导出。

一次把多个已切好的 ONNX segment 编成一份 ``pack.json + weights.bin + blobs/``
（可同时保留每段源 ``onnx/``），权重按 256B 对齐合并到同一块池；权重名自动加
``<segment>::`` 前缀避免跨段重名，blob 端口仍用原 initializer 名（由 ``input`` 记录）。

段间张量按名连线：前一段 ONNX 的 output 名要等于后一段 ONNX 的 input 名；
``SegmentGraph.from_manifest`` 会校验 DAG 是否连通/有环/输出是否唯一。
"""

from __future__ import annotations

import os
import shutil
import tempfile
from typing import Iterable, Mapping

from .exporter import build_dynamic_onnx
from .manifest import ALIGN, MANIFEST_VERSION, align_up, load_manifest, save_manifest
from .weightpack import WeightPack, build_weightpack


def _safe_name(name: str) -> str:
    s = "".join(c if (c.isalnum() or c in "._-") else "_" for c in name)
    return s or "segment"


def _unique_safe(name: str, used: set[str]) -> str:
    base = _safe_name(name)
    cand = base
    k = 1
    while cand in used:
        cand = f"{base}_{k}"
        k += 1
    used.add(cand)
    return cand


def _copy_file(src: str, dst: str) -> None:
    src_abs = os.path.abspath(src)
    dst_abs = os.path.abspath(dst)
    if src_abs == dst_abs:
        return
    os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
    tmp = dst_abs + ".tmp"
    shutil.copyfile(src_abs, tmp)
    os.replace(tmp, dst_abs)


def build_segment_pack(
    segments: Iterable[Mapping | str],
    out_dir: str,
    *,
    name: str | None = None,
    architecture: str = "generic-multi-segment",
    weight_dtype: str = "float16",
    metadata: dict | None = None,
    include_onnx: bool = True,
    transforms=None,
    log=None,
) -> WeightPack:
    """把多个 ONNX segment 批量导出为一个自包含 WeightPack。

    每个 segment 支持：
      - 字符串：ONNX 路径（段名取文件名 stem）；
      - dict：``{"onnx": path, "name": "seg_a", "min_weight_elems": 1,
        "keep_initializers": [...], "lazy": false}``。
    """
    specs = list(segments or [])
    if not specs:
        raise ValueError("build_segment_pack 需要至少一个 segment")
    out_abs = os.path.abspath(out_dir)
    os.makedirs(out_abs, exist_ok=True)
    if log is None:
        log = lambda _m: None  # noqa: E731

    norm: list[dict] = []
    seen_names: set[str] = set()
    for i, raw in enumerate(specs):
        if isinstance(raw, str):
            spec = {"onnx": raw}
        elif isinstance(raw, Mapping):
            spec = dict(raw)
        else:
            raise TypeError(f"segment 规格必须是路径或 dict，收到 {type(raw).__name__}")
        onnx_path = spec.get("onnx")
        if not onnx_path:
            raise ValueError(f"第 {i} 个 segment 缺少 onnx 路径")
        onnx_abs = os.path.abspath(onnx_path)
        if not os.path.isfile(onnx_abs):
            raise FileNotFoundError(f"segment ONNX 不存在：{onnx_abs}")
        seg_name = str(spec.get("name") or os.path.splitext(os.path.basename(onnx_abs))[0])
        if not seg_name or "::" in seg_name:
            raise ValueError(f"segment 名非法：{seg_name!r}（不能为空或包含 '::'）")
        if seg_name in seen_names:
            raise ValueError(f"segment 名重复：{seg_name!r}")
        seen_names.add(seg_name)
        spec["name"] = seg_name
        spec["_onnx_abs"] = onnx_abs
        norm.append(spec)

    work_root = tempfile.mkdtemp(prefix=".seg_build_", dir=out_abs)
    combined_pool = bytearray()
    combined_segments: list[dict] = []
    source_meta: list[dict] = []
    used_safe: set[str] = set()
    try:
        for i, spec in enumerate(norm):
            seg_name = spec["name"]
            safe = _unique_safe(seg_name, used_safe)
            bdir = os.path.join(work_root, f"{i:02d}_{safe}")
            src_onnx = spec["_onnx_abs"]
            log(f"[seg-pack] ({i+1}/{len(norm)}) 导出 {seg_name}: {src_onnx}")
            local_manifest = build_dynamic_onnx(
                src_onnx,
                bdir,
                name=seg_name,
                weight_dtype=weight_dtype,
                min_weight_elems=int(spec.get("min_weight_elems", 1)),
                keep_initializers=spec.get("keep_initializers", spec.get("keep", ())),
                save_dynamic_onnx=False,
                log=log,
            )
            local_seg = dict(local_manifest["segments"][0])
            local_pool_rel = local_manifest.get("pool")
            if local_pool_rel:
                local_pool = os.path.join(bdir, local_pool_rel)
                local_pool_bytes = int(local_manifest.get("pool_bytes", 0))
                actual = os.path.getsize(local_pool)
                if actual != local_pool_bytes:
                    raise ValueError(
                        f"segment {seg_name!r} 权重池大小异常：manifest={local_pool_bytes} 文件={actual}"
                    )
                base = align_up(len(combined_pool), ALIGN)
                if base > len(combined_pool):
                    combined_pool.extend(b"\x00" * (base - len(combined_pool)))
                with open(local_pool, "rb") as f:
                    combined_pool.extend(f.read())
                for w in local_seg.get("weights", []):
                    orig = w["name"]
                    w["input"] = w.get("input", orig)
                    w["name"] = f"{seg_name}::{orig}"
                    w["offset"] = int(w.get("offset", 0)) + base

            blob_src = os.path.join(bdir, local_seg["blob"])
            blob_rel = f"blobs/{safe}.blob"
            _copy_file(blob_src, os.path.join(out_abs, blob_rel))
            local_seg["blob"] = blob_rel
            local_seg["blob_bytes"] = os.path.getsize(os.path.join(out_abs, blob_rel))
            local_seg["name"] = seg_name
            local_seg["lazy"] = bool(spec.get("lazy", local_seg.get("lazy", False)))

            if include_onnx:
                onnx_rel = f"onnx/{safe}.onnx"
                _copy_file(src_onnx, os.path.join(out_abs, onnx_rel))
                local_seg["onnx"] = onnx_rel
                local_seg["onnx_bytes"] = os.path.getsize(os.path.join(out_abs, onnx_rel))
            else:
                local_seg.pop("onnx", None)
                local_seg.pop("onnx_bytes", None)

            combined_segments.append(local_seg)
            source_meta.append({
                "name": seg_name,
                "source_onnx": os.path.basename(src_onnx),
                "source_onnx_bytes": os.path.getsize(src_onnx),
                "num_nodes": int((local_manifest.get("metadata") or {}).get("num_nodes", 0)),
                "num_weights": len(local_seg.get("weights", [])),
            })
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    if len(combined_pool) < ALIGN:
        combined_pool.extend(b"\x00" * (ALIGN - len(combined_pool)))
    pool_path = os.path.join(out_abs, "weights.bin")
    tmp = pool_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(combined_pool)
    os.replace(tmp, pool_path)

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "name": name or os.path.basename(out_abs),
        "kind": "onnx-dynamic-multi",
        "align": ALIGN,
        "weight_dtype": weight_dtype,
        "pool": "weights.bin",
        "pool_bytes": len(combined_pool),
        "total_weight_bytes": int(
            sum(int(w.get("nbytes", 0)) for s in combined_segments for w in s.get("weights", []))
        ),
        "segments": combined_segments,
        "metadata": {
            "source_segments": source_meta,
            "num_segments": len(combined_segments),
            "num_weights": sum(len(s.get("weights", [])) for s in combined_segments),
        },
    }
    manifest_path = os.path.join(out_abs, "manifest.json")
    save_manifest(manifest, manifest_path)

    pack = build_weightpack(
        manifest_path,
        out_abs,
        name=name,
        architecture=architecture,
        weight_dtype=weight_dtype,
        metadata=metadata,
        transforms=transforms,
        include_onnx=include_onnx,
        log=log,
    )
    # 段间张量必须能组成合法 DAG；不连通/重名输出/有环在这里尽早拦住。
    from .segment_graph import SegmentGraph

    graph = SegmentGraph.from_manifest(pack.to_manifest())
    log(
        f"[seg-pack] {pack.name}: {len(combined_segments)} segments, "
        f"pool={len(combined_pool)/1e6:.2f}MB, topo={graph.topo_order} "
        f"inputs={graph.inputs} outputs={graph.outputs}"
    )
    return pack
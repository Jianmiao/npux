"""多段原生 IR → 单个 WeightPack 的批量导出。

支持三种 segment 规格：
  * ``{"graph": npux.ir.Graph, "name": "seg_a"}``：直接吃自研 IR；
  * ``{"graph_path": "seg_a.graph.json", "name": "seg_a"}``：读自研 IR JSON；
  * ``{"onnx": "seg_a.onnx", "name": "seg_a"}``：可选外部 ONNX 导入适配器。

每段导出 ``blob + 权重 + graph.json``；多段权重按 256B 对齐合并到同一块池，权重名
自动加 ``<segment>::`` 前缀避免跨段重名，blob 端口仍用原权重名（由 ``input`` 记录）。
每段图结构保存到 ``ir/<safe>.json``，CPU/GPU 回退从池还原权重后直接执行自研 IR。
"""

from __future__ import annotations

import os
import shutil
import tempfile
from typing import Iterable, Mapping

from ..ir import Graph
from ..ir.serialize import load_graph
from .exporter import build_dynamic_graph
from .manifest import ALIGN, MANIFEST_VERSION, align_up, save_manifest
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


def _resolve_segment_graph(spec: Mapping, i: int):
    """返回 (Graph, 源描述 dict, 建议段名)。"""
    g = spec.get("graph")
    if g is not None:
        if not isinstance(g, Graph):
            raise TypeError(f"第 {i} 个 segment 的 graph 必须是 npux.ir.Graph")
        return g, {"source_kind": "npux-ir", "source_name": g.name}, g.name
    graph_path = spec.get("graph_path") or spec.get("ir")
    if graph_path:
        p = os.path.abspath(str(graph_path))
        if not os.path.isfile(p):
            raise FileNotFoundError(f"segment IR 图不存在：{p}")
        if p.lower().endswith(".onnx"):
            from ..frontend.onnx_frontend import OnnxFrontend
            g = OnnxFrontend().load(p)
            return g, {"source_kind": "onnx-import", "source_name": os.path.basename(p)}, os.path.splitext(os.path.basename(p))[0]
        g = load_graph(p)
        return g, {"source_kind": "npux-ir", "source_name": os.path.basename(p)}, os.path.splitext(os.path.basename(p))[0]
    onnx_path = spec.get("onnx")
    if onnx_path:
        p = os.path.abspath(str(onnx_path))
        if not os.path.isfile(p):
            raise FileNotFoundError(f"segment ONNX 不存在：{p}")
        from ..frontend.onnx_frontend import OnnxFrontend
        g = OnnxFrontend().load(p)
        return g, {"source_kind": "onnx-import", "source_name": os.path.basename(p)}, os.path.splitext(os.path.basename(p))[0]
    raise ValueError(f"第 {i} 个 segment 缺少 graph / graph_path / onnx")


def build_segment_pack(
    segments: Iterable[Mapping | str],
    out_dir: str,
    *,
    name: str | None = None,
    architecture: str = "generic-multi-segment",
    weight_dtype: str = "float16",
    metadata: dict | None = None,
    include_ir: bool = True,
    transforms=None,
    validate_dag: bool = True,
    log=None,
) -> WeightPack:
    """把多个 segment 批量导出为一个自包含 WeightPack。

    ``validate_dag=False`` 用于「互斥备选段」包（如 LLM 各 prefill 序列长度桶 /
    decode cache 桶）：各段输入输出张量同名是正常的，它们按需单独调用，不组成 DAG。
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
            if raw.lower().endswith(".onnx"):
                spec = {"onnx": raw}
            else:
                spec = {"graph_path": raw}
        elif isinstance(raw, Mapping):
            spec = dict(raw)
        else:
            raise TypeError(f"segment 规格必须是路径或 dict，收到 {type(raw).__name__}")
        graph, src_desc, fallback_name = _resolve_segment_graph(spec, i)
        seg_name = str(spec.get("name") or fallback_name)
        if not seg_name or "::" in seg_name:
            raise ValueError(f"segment 名非法：{seg_name!r}（不能为空或包含 '::'）")
        if seg_name in seen_names:
            raise ValueError(f"segment 名重复：{seg_name!r}")
        seen_names.add(seg_name)
        spec["name"] = seg_name
        spec["_graph"] = graph
        spec["_source"] = src_desc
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
            graph = spec["_graph"]
            log(f"[seg-pack] ({i+1}/{len(norm)}) 导出 {seg_name}: {spec['_source'].get('source_name')}")
            local_manifest = build_dynamic_graph(
                graph,
                bdir,
                name=seg_name,
                weight_dtype=weight_dtype,
                min_weight_elems=int(spec.get("min_weight_elems", 1)),
                keep_initializers=spec.get("keep_initializers", spec.get("keep", ())),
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

            if include_ir:
                ir_src = local_seg.get("ir") or "graph.json"
                ir_src_abs = os.path.join(bdir, ir_src)
                ir_rel = f"ir/{safe}.json"
                _copy_file(ir_src_abs, os.path.join(out_abs, ir_rel))
                local_seg["ir"] = ir_rel
                local_seg["ir_bytes"] = os.path.getsize(os.path.join(out_abs, ir_rel))
            else:
                local_seg.pop("ir", None)
                local_seg.pop("ir_bytes", None)

            combined_segments.append(local_seg)
            src = spec["_source"]
            source_meta.append({
                "name": seg_name,
                "source_kind": src.get("source_kind"),
                "source_name": src.get("source_name"),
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
        "kind": "npux-dynamic-multi",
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

    pack_meta = dict(metadata or {})
    if not validate_dag:
        pack_meta.setdefault("pack_layout", "alternatives")
    pack = build_weightpack(
        manifest_path,
        out_abs,
        name=name,
        architecture=architecture,
        weight_dtype=weight_dtype,
        metadata=pack_meta or None,
        transforms=transforms,
        log=log,
    )
    if validate_dag:
        # 段间张量必须能组成合法 DAG；不连通/重名输出/有环在这里尽早拦住。
        from .segment_graph import SegmentGraph

        graph = SegmentGraph.from_manifest(pack.to_manifest())
        log(
            f"[seg-pack] {pack.name}: {len(combined_segments)} segments, "
            f"pool={len(combined_pool)/1e6:.2f}MB, topo={graph.topo_order} "
            f"inputs={graph.inputs} outputs={graph.outputs}"
        )
    else:
        log(
            f"[seg-pack] {pack.name}: {len(combined_segments)} alternative segments, "
            f"pool={len(combined_pool)/1e6:.2f}MB (no DAG validation)"
        )
    return pack
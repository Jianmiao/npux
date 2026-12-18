"""把旧版 SDXL 动态索引（artifacts/blobs/136x240_dyn/index.json）适配成通用 manifest/WeightPack。

旧索引是 SDXL 专用的：权重名是段内局部名（如 ``weight``/``bias``），多个段会重名；
分段 blob 的 graph input 端口也是这些局部名。通用 manifest 用全局权重名
``<segment>/<local>`` 做池内索引，并用 ``input`` 字段指回 blob 端口名。

这里同时把旧索引里隐含的 UNet 拓扑（``x`` 顺序链 + skip 连接 + ``mid``/up/out）
还原成通用 ``SegmentGraph`` 可执行的 DAG：
* 每个 segment 的输出张量使用唯一全局名（最终 ``out`` 段仍叫 ``out``）；
* 每个输入条目同时记录全局张量名 ``name`` 与 blob 局部端口名 ``port``；
* 跳连接按旧 ``DynamicUNetRuntime.run()`` 的 ``reversed(hs)`` 规则接线；
* 权重池快照 ``weights.bin`` 不存在（SDXL 池是运行时从 checkpoint + LoRA 填的），
  所以 manifest 的 ``pool`` 为 null，compile 成 WeightPack 时标记 ``runtime_filled=True``。
"""
from __future__ import annotations

import argparse
import json
import os

from .manifest import MANIFEST_VERSION, save_manifest

_HEAVY_NAMES = ("in4_tr", "in5_tr", "out3", "out45")
_PRE_KINDS = ("conv_in", "res", "tr", "down")
_UP_KINDS = ("up", "up3")


def _derived_emit(pre: list[dict], i: int) -> bool:
    """没有 checkpoint scan 时，从旧索引的 kind 序列推断该段是否产出 skip。"""
    seg = pre[i]
    kind = seg.get("kind")
    if kind == "res":
        nxt = pre[i + 1] if i + 1 < len(pre) else None
        # input_blocks.i 的 res 后紧跟 tr 时，旧 scan 标记不产出 skip（由 tr 产出）
        return not (nxt is not None and nxt.get("kind") == "tr")
    return kind in ("conv_in", "down", "tr")


def _skip_locals(seg: dict) -> list[str]:
    inames = list(seg.get("inames", []))
    skips = [n for n in inames if n == "skip" or (n.startswith("skip") and n[4:].isdigit())]
    if skips:
        return skips
    if seg.get("kind") == "up":
        return ["skip"]
    if seg.get("kind") == "up3":
        n = int(seg.get("skip_count", 0) or 0)
        return [f"skip{j}" for j in range(n)]
    return []


def build_legacy_dag(idx_segments: list[dict], scanned: dict[str, tuple] | None = None) -> dict:
    """把旧索引的 23 段映射成带全局张量名的 DAG 描述。

    返回 ``{"ordered", "wiring", "outputs", "inputs", "graph_outputs", "skip_order"}``。
    """
    scanned = scanned or {}
    pre = [s for s in idx_segments if s.get("kind") in _PRE_KINDS]
    mids = [s for s in idx_segments if s.get("kind") == "mid"]
    ups = [s for s in idx_segments if s.get("kind") in _UP_KINDS]
    outs = [s for s in idx_segments if s.get("kind") == "out"]
    ordered = pre + mids + ups + outs
    if len(ordered) != len(idx_segments):
        known = [s.get("kind") for s in idx_segments]
        raise ValueError(f"旧 SDXL 索引含未知段类型或重复归类：{known}")

    graph_inputs: list[str] = []

    def note_input(t: str):
        if t not in graph_inputs:
            graph_inputs.append(t)

    def out_name(seg: dict) -> str:
        # 最终 out 段保留语义名 out；其余用唯一名，满足 SegmentGraph 唯一生产者约束
        if seg.get("kind") == "out":
            return "out"
        return f"{seg['name']}_out"

    wiring: dict[str, list[tuple[str, str]]] = {}
    out_names: dict[str, str] = {}
    skip_order: list[str] = []
    remaining_skips: list[str] = []

    current = "x"
    note_input("x")

    def wire_plain(seg: dict, *, x_in: str):
        pairs = []
        for local in seg.get("inames", []):
            if local == "x":
                tensor = x_in
            else:
                tensor = local
                note_input(tensor)
            pairs.append((tensor, local))
        wiring[seg["name"]] = pairs
        out_names[seg["name"]] = out_name(seg)
        return out_names[seg["name"]]

    for i, seg in enumerate(pre):
        sg = scanned.get(seg["name"])
        if sg is not None and len(sg) > 7:
            emit = bool(sg[7])
        else:
            emit = _derived_emit(pre, i)
        current = wire_plain(seg, x_in=current)
        if emit:
            skip_order.append(current)
            remaining_skips.append(current)

    for seg in mids:
        current = wire_plain(seg, x_in=current)

    for seg in ups:
        pairs = []
        skip_used = 0
        for local in seg.get("inames", []):
            if local == "x":
                pairs.append((current, local))
            elif local == "skip" or (local.startswith("skip") and local[4:].isdigit()):
                if not remaining_skips:
                    raise ValueError(f"segment {seg['name']!r} 需要 skip={local}，但上游 skip 已耗尽")
                # 与 DynamicUNetRuntime.run 的 reversed(hs) + pop 语义一致：最新产出的 skip 先消费
                tensor = remaining_skips.pop()
                pairs.append((tensor, local))
                skip_used += 1
            else:
                note_input(local)
                pairs.append((local, local))
        need = len(_skip_locals(seg))
        if skip_used != need:
            raise ValueError(
                f"segment {seg['name']!r} 需要 {need} 个 skip，inames 只接了 {skip_used} 个"
            )
        wiring[seg["name"]] = pairs
        out_names[seg["name"]] = out_name(seg)
        current = out_names[seg["name"]]

    for seg in outs:
        current = wire_plain(seg, x_in=current)

    if not ordered:
        raise ValueError("旧 SDXL 索引没有 segments")

    return {
        "ordered": [s["name"] for s in ordered],
        "wiring": wiring,
        "outputs": out_names,
        "inputs": graph_inputs,
        "graph_outputs": [current],
        "skip_order": skip_order,
    }


def legacy_index_to_manifest(index_path: str, ckpt_path: str | None = None) -> dict:
    with open(index_path, "r", encoding="utf-8") as f:
        idx = json.load(f)
    base_dir = os.path.dirname(os.path.abspath(index_path))

    scanned: dict[str, tuple] = {}
    if ckpt_path:
        from safetensors import safe_open
        from ..diffusion import seg_compile as SC

        with safe_open(ckpt_path, framework="pt") as f:
            scanned = {s[0]: s for s in SC.scan(f)}

    dag = build_legacy_dag(idx["segments"], scanned=scanned)

    m = {
        "manifest_version": MANIFEST_VERSION,
        "name": "sdxl-dyn-%dx%d" % tuple(idx.get("latent", [136, 240])),
        "source": {
            "format": "sdxl_legacy_index",
            "index": os.path.basename(index_path),
            "ckpt": os.path.basename(ckpt_path) if ckpt_path else None,
            "latent": idx.get("latent"),
            "align": int(idx.get("align", 256)),
            # 池里的 3x3 卷积核已做空间转置（输入 H/W 互换的同口径）
            "spatial_transpose_3x3": True,
            "legacy_total_blob_bytes": int(idx.get("total_blob_bytes", 0)),
            "graph": {
                "inputs": list(dag["inputs"]),
                "outputs": list(dag["graph_outputs"]),
                "skip_order": list(dag["skip_order"]),
                "order": list(dag["ordered"]),
            },
        },
        "weight_dtype": idx.get("dtype", "float16"),
        "pool": None,
        "pool_bytes": int(idx["total_bytes"]),
        "total_weight_bytes": int(sum(int(w["nbytes"]) for s in idx["segments"] for w in s["weights"])),
        "inputs": [
            {"name": n, "dtype": "float32", "device_dtype": "float32"}
            for n in dag["inputs"]
        ],
        "outputs": [
            {"name": n, "dtype": "float32"}
            for n in dag["graph_outputs"]
        ],
        "segments": [],
    }
    if ckpt_path:
        from ..diffusion.dyn_runtime import _ckpt_param_key

    for seg in idx["segments"]:
        name = seg["name"]
        kind = seg["kind"]
        sg = scanned.get(name) if ckpt_path else None
        kind_pre = (sg[1], sg[2]) if sg is not None else (kind, "")
        weights = []
        for w in seg.get("weights", []):
            full = w.get("ckpt")
            if full is None and ckpt_path:
                full = _ckpt_param_key(kind_pre[0], kind_pre[1], w["name"])
            weights.append({
                "name": f"{name}/{w['name']}",
                "input": w["name"],
                "shape": list(w["shape"]),
                "offset": int(w["offset"]),
                "nbytes": int(w["nbytes"]),
                "dtype": "float16",
                "source_dtype": "float16",
                "ckpt": full,
            })
        inputs = [
            {
                "name": tensor_name,
                "port": port_name,
                "dtype": "float32",
                "device_dtype": "float32",
            }
            for tensor_name, port_name in dag["wiring"][name]
        ]
        blob = seg["blob"]
        if not os.path.isabs(blob) and os.path.exists(os.path.join(base_dir, blob)):
            blob = os.path.relpath(os.path.join(base_dir, blob), base_dir)
        m["segments"].append({
            "name": name,
            "kind": kind,
            "blob": blob,
            "blob_bytes": int(seg.get("blob_bytes", 0)),
            "inputs": inputs,
            "outputs": [{"name": dag["outputs"][name], "legacy_name": "out", "dtype": "float32"}],
            "weights": weights,
            "lazy": name in _HEAVY_NAMES,
        })
    return m


def write_legacy_sdxl_manifest(index_path: str, out_path: str, ckpt_path: str | None = None) -> dict:
    m = legacy_index_to_manifest(index_path, ckpt_path=ckpt_path)
    save_manifest(m, out_path)
    return m


def write_legacy_sdxl_pack(index_path: str, out_dir: str | None = None, *,
                           ckpt_path: str | None = None, log=None):
    """把旧 SDXL 索引固化成通用 WeightPack（runtime_filled=True，无 weights.bin）。

    ``out_dir`` 默认与 index 同目录（就地写 manifest.json/pack.json，不复制 blob）；
    指定其他目录时把 blob 复制到 ``<out_dir>/blobs/``，生成可搬运的权重包。
    """
    from .weightpack import build_weightpack

    index_abs = os.path.abspath(index_path)
    index_base = os.path.dirname(index_abs)
    out_dir = os.path.abspath(out_dir or index_base)
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")

    m = legacy_index_to_manifest(index_abs, ckpt_path=ckpt_path)
    # manifest 里 blob 是相对 index 目录的；写进别的目录时先给绝对路径，让
    # build_weightpack 复制到 blobs/，之后再回写成包内相对路径。
    for seg in m["segments"]:
        b = seg.get("blob")
        if b and not os.path.isabs(b):
            seg["blob"] = os.path.abspath(os.path.join(index_base, b))
    save_manifest(m, manifest_path)

    pack = build_weightpack(
        manifest_path,
        out_dir,
        name=m.get("name"),
        architecture="sdxl-dynamic",
        allow_missing_pool=True,
        metadata={
            "latent": list(m.get("source", {}).get("latent") or []),
            "spatial_transpose_3x3": True,
            "graph_inputs": [x["name"] for x in m.get("inputs", [])],
            "graph_outputs": [x["name"] for x in m.get("outputs", [])],
        },
        log=log,
    )
    # manifest.json 与 pack.json 的 blob 路径保持一致（相对 out_dir）
    for seg, pseg in zip(m["segments"], pack.segments):
        seg["blob"] = pseg.get("blob")
    save_manifest(m, manifest_path)
    return pack


def ckpt_weight_map(manifest: dict) -> dict[str, dict]:
    """返回 checkpoint 参数全名 → manifest 权重条目（含 segment / name / offset / shape）。"""
    out = {}
    for seg in manifest["segments"]:
        for w in seg.get("weights", []):
            if w.get("ckpt"):
                rec = dict(w)
                rec["segment"] = seg["name"]
                out[w["ckpt"]] = rec
    return out


def build_weight_values(manifest: dict, ckpt_path: str, loras=None, transpose: bool = True) -> dict:
    """按旧版 DynamicUNetRuntime 同口径（f16 + LoRA 合并 + 3x3 转置）生成 weight_values。"""
    import numpy as np
    import torch
    from safetensors import safe_open
    from ..diffusion.lora import LoraSet
    from ..diffusion import seg_compile as SC

    values = {}
    with safe_open(ckpt_path, framework="pt") as f:
        keys = set(f.keys())
        ls = None
        if loras:
            stems = [k[len(SC.PREFIX):-len(".weight")] for k in f.keys()
                     if k.startswith(SC.PREFIX) and k.endswith(".weight")]
            ls = LoraSet(loras, stems)
        for seg in manifest["segments"]:
            for w in seg.get("weights", []):
                full = w.get("ckpt")
                if not full or full not in keys:
                    raise KeyError(f"权重 {w['name']} 的 checkpoint 键 {full!r} 不存在")
                base = f.get_tensor(full)
                if tuple(base.shape) != tuple(w["shape"]):
                    raise ValueError(f"{w['name']} ({full}): shape {tuple(base.shape)} != {w['shape']}")
                if ls is not None and full.endswith(".weight"):
                    stem = full[len(SC.PREFIX):-len(".weight")]
                    if stem in ls.index:
                        arr = (base.float() + ls.delta(stem, tuple(base.shape))).to(torch.float16).numpy()
                    else:
                        arr = base.to(torch.float16).numpy()
                elif base.dtype == torch.float16:
                    arr = base.numpy()
                else:
                    arr = base.to(torch.float16).numpy()
                if arr.dtype != np.float16:
                    arr = arr.astype(np.float16)
                if transpose and arr.ndim == 4 and tuple(arr.shape[2:]) == (3, 3):
                    arr = np.ascontiguousarray(arr.transpose(0, 1, 3, 2))
                values[w["name"]] = arr
        if ls is not None:
            for lf, _s in ls.files:
                try:
                    lf.__exit__(None, None, None)
                except Exception:
                    pass
    return values


def main():
    ap = argparse.ArgumentParser(description="SDXL 旧动态索引 -> 通用 manifest / WeightPack 适配器")
    ap.add_argument("index", help="旧版 index.json 路径")
    ap.add_argument("--ckpt", default=None, help="SDXL checkpoint 路径（用于补全每个权重的 ckpt 键）")
    ap.add_argument("--out", default=None, help="输出 manifest.json（未给 --pack-dir 时必填）")
    ap.add_argument("--pack-dir", default=None,
                    help="输出 WeightPack 目录；缺省为 index 所在目录")
    args = ap.parse_args()
    if args.pack_dir is not None:
        pack = write_legacy_sdxl_pack(
            args.index, args.pack_dir, ckpt_path=args.ckpt,
            log=lambda m: print(m),
        )
        info = pack.validate()
        print(f"wrote pack {args.pack_dir}: {info}")
        if args.out:
            m = write_legacy_sdxl_manifest(args.index, args.out, ckpt_path=args.ckpt)
            print(f"wrote {args.out}: {len(m['segments'])} segments")
        return
    if not args.out:
        ap.error("需要 --out 或 --pack-dir")
    m = write_legacy_sdxl_manifest(args.index, args.out, ckpt_path=args.ckpt)
    print(f"wrote {args.out}: {len(m['segments'])} segments, "
          f"{sum(len(s['weights']) for s in m['segments'])} weights, pool={m['pool_bytes']}B")


if __name__ == "__main__":
    main()
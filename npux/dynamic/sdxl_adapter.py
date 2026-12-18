"""把旧版 SDXL 动态索引（artifacts/blobs/136x240_dyn/index.json）适配成通用 manifest。

旧索引是 SDXL 专用的：权重名是段内局部名（如 ``weight``/``bias``），多个段会重名；
分段 blob 的 graph input 端口也是这些局部名。通用 manifest 用全局权重名
``<segment>/<local>`` 做池内索引，并用 ``input`` 字段指回 blob 端口名。
池快照 ``weights.bin`` 不存在（SDXL 池是运行时从 checkpoint + LoRA 填的），
所以 manifest 的 ``pool`` 为 null，用 ``build_weight_values()`` 或
``DynamicUNetRuntime`` 灌池。

同时保留 ``ckpt``（checkpoint 里的完整参数名，如
``model.diffusion_model.input_blocks...``），供 ComfyUI 侧按模块参数名查找池内权重。
"""
from __future__ import annotations

import argparse
import json
import os

from .manifest import MANIFEST_VERSION, save_manifest

_HEAVY_NAMES = ("in4_tr", "in5_tr", "out3", "out45")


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
        },
        "weight_dtype": idx.get("dtype", "float16"),
        "pool": None,
        "pool_bytes": int(idx["total_bytes"]),
        "total_weight_bytes": int(sum(int(w["nbytes"]) for s in idx["segments"] for w in s["weights"])),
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
        inputs = [{"name": n, "dtype": "float32", "device_dtype": "float32"} for n in seg.get("inames", [])]
        blob = seg["blob"]
        if not os.path.isabs(blob) and os.path.exists(os.path.join(base_dir, blob)):
            blob = os.path.relpath(os.path.join(base_dir, blob), base_dir)
        m["segments"].append({
            "name": name,
            "kind": kind,
            "blob": blob,
            "blob_bytes": int(seg.get("blob_bytes", 0)),
            "inputs": inputs,
            "outputs": [{"name": "out", "dtype": "float32"}],
            "weights": weights,
            "lazy": name in _HEAVY_NAMES,
        })
    return m


def write_legacy_sdxl_manifest(index_path: str, out_path: str, ckpt_path: str | None = None) -> dict:
    m = legacy_index_to_manifest(index_path, ckpt_path=ckpt_path)
    save_manifest(m, out_path)
    return m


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
    ap = argparse.ArgumentParser(description="SDXL 旧动态索引 -> 通用 manifest 适配器")
    ap.add_argument("index", help="旧版 index.json 路径")
    ap.add_argument("--ckpt", default=None, help="SDXL checkpoint 路径（用于补全每个权重的 ckpt 键）")
    ap.add_argument("--out", required=True, help="输出 manifest.json")
    args = ap.parse_args()
    m = write_legacy_sdxl_manifest(args.index, args.out, ckpt_path=args.ckpt)
    print(f"wrote {args.out}: {len(m['segments'])} segments, "
          f"{sum(len(s['weights']) for s in m['segments'])} weights, pool={m['pool_bytes']}B")


if __name__ == "__main__":
    main()
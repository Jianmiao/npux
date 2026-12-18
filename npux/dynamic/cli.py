"""独立命令行入口：不依赖 ComfyUI 构建/查看/运行 WeightPack。

用法示例::

    # 自研 IR JSON / 可选 ONNX 导入 → 动态 blob/pool → WeightPack
    python -m npux.dynamic.cli export-onnx model.onnx --out-dir out/pack_my \
        --name my_model --architecture my-arch --weight-dtype float16

    # 多个 segment（自研 IR JSON，或可选 ONNX 导入）→ 单个 WeightPack
    python -m npux.dynamic.cli export-segments --out-dir out/pack_dag \
        --segment seg_a=a.graph.json --segment seg_b=b.graph.json --architecture my-dag

    # 已有 manifest.json → 固化进新目录
    python -m npux.dynamic.cli pack manifest.json --out-dir out/pack_my \
        --name my_model --architecture my-arch

    # 查看 / 校验
    python -m npux.dynamic.cli info out/pack_my/pack.json
    python -m npux.dynamic.cli validate out/pack_my/pack.json

    # 独立推理（输入输出均为 .npy）
    python -m npux.dynamic.cli run out/pack_my/pack.json \
        --input x=in/x.npy --out out/y.npy --repeat 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


def _parse_kv(items) -> dict:
    meta = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--metadata 需要 key=value，收到 {item!r}")
        k, v = item.split("=", 1)
        meta[k.strip()] = v
    return meta


def _parse_transforms(items) -> list[dict]:
    out = []
    for item in items or []:
        try:
            out.append(json.loads(item))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--transform 需要 JSON 对象，收到 {item!r}：{exc}") from exc
    return out


def _stderr_log(msg: str) -> None:
    print(msg, file=sys.stderr)


def cmd_export_onnx(args) -> int:
    from .exporter import build_dynamic_onnx
    from .weightpack import build_weightpack

    os.makedirs(args.out_dir, exist_ok=True)
    m = build_dynamic_onnx(
        args.onnx,
        args.out_dir,
        name=args.name,
        weight_dtype=args.weight_dtype,
        min_weight_elems=args.min_weight_elems,
        keep_initializers=args.keep,
        save_dynamic_onnx=args.save_dynamic_onnx,
        log=_stderr_log if args.verbose else (lambda _s: None),
    )
    transforms = _parse_transforms(args.transform)
    transforms.append({
        "type": "initializer_extract",
        "weight_dtype": args.weight_dtype,
        "align": m.get("align"),
        "excluded": len(args.keep),
    })
    pack = build_weightpack(
        os.path.join(args.out_dir, "manifest.json"),
        args.out_dir,
        name=args.name or m.get("name"),
        architecture=args.architecture,
        metadata=_parse_kv(args.metadata),
        transforms=transforms,
        log=_stderr_log if args.verbose else (lambda _s: None),
    )
    print(json.dumps(pack.info(), ensure_ascii=False, indent=2))
    return 0


def _parse_segments(specs: list[str]) -> list[dict]:
    out = []
    for item in specs or []:
        if "=" in item:
            name, path = item.split("=", 1)
            name = name.strip()
            path = path.strip()
            if not name or not path:
                raise SystemExit(f"--segment 需要 name=path.onnx，收到 {item!r}")
            out.append({"name": name, "onnx": path} if path.lower().endswith(".onnx")
                       else {"name": name, "graph_path": path})
        else:
            out.append({"onnx": item} if item.lower().endswith(".onnx")
                       else {"graph_path": item})
    return out


def cmd_export_segments(args) -> int:
    from .multi_export import build_segment_pack

    specs = _parse_segments(args.segment)
    log = _stderr_log if args.verbose else (lambda _s: None)
    transforms = _parse_transforms(args.transform)
    pack = build_segment_pack(
        specs,
        args.out_dir,
        name=args.name,
        architecture=args.architecture or "generic-multi-segment",
        weight_dtype=args.weight_dtype,
        metadata=_parse_kv(args.metadata),
        transforms=transforms,
        log=log,
    )
    print(json.dumps(pack.info(), ensure_ascii=False, indent=2))
    return 0


def cmd_pack(args) -> int:
    from .weightpack import build_weightpack

    pack = build_weightpack(
        args.manifest,
        args.out_dir,
        name=args.name,
        architecture=args.architecture,
        metadata=_parse_kv(args.metadata),
        transforms=_parse_transforms(args.transform),
        allow_missing_pool=args.allow_missing_pool,
        log=_stderr_log,
    )
    print(json.dumps(pack.info(), ensure_ascii=False, indent=2))
    return 0


def cmd_info(args) -> int:
    from .weightpack import WeightPack

    pack = WeightPack.load(args.pack)
    print(json.dumps(pack.info(), ensure_ascii=False, indent=2))
    return 0


def cmd_validate(args) -> int:
    from .weightpack import WeightPack

    pack = WeightPack.load(args.pack)
    print(json.dumps(pack.validate(check_files=not args.no_files), ensure_ascii=False, indent=2))
    return 0


def _load_feeds(specs: list[str]) -> dict[str, np.ndarray]:
    feeds = {}
    for item in specs or []:
        if "=" not in item:
            raise SystemExit(f"--input 需要 name=path.npy，收到 {item!r}")
        name, path = item.split("=", 1)
        arr = np.load(path, allow_pickle=False)
        feeds[name.strip()] = arr
    return feeds


def _load_plan(spec: str | None):
    if not spec:
        return None
    p = spec
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    try:
        return json.loads(spec)
    except json.JSONDecodeError:
        return spec  # 单设备名，如 npu


def cmd_run(args) -> int:
    from .auto_plan import resolve_route_plan
    from .segment_graph import SegmentGraph, open_pack_executors
    from .weightpack import WeightPack

    pack = WeightPack.load(args.pack)
    info = pack.validate()
    graph = SegmentGraph.from_manifest(pack.to_manifest())
    log_fn = _stderr_log if args.verbose else (lambda _s: None)
    feeds = _load_feeds(args.input)
    missing = [t for t in graph.inputs if t not in feeds]
    if missing:
        raise SystemExit(f"缺少图输入：{missing}（需要 {graph.inputs}）")
    extra = [t for t in feeds if t not in graph.inputs]
    if extra:
        print(f"[warn] 输入里有多余张量，将被忽略：{extra}", file=sys.stderr)

    plan_arg = _load_plan(args.plan)
    auto_prof = None
    from .auto_plan import ensure_auto_profile, is_auto_plan

    if is_auto_plan(plan_arg):
        if not getattr(args, "no_auto_profile", False):
            auto_prof = ensure_auto_profile(
                pack, feeds, plan=plan_arg, repeat=args.profile_repeat,
                warmup=args.profile_warmup, log=log_fn,
            )
    elif args.auto_profile:
        print("[warn] --auto-profile 仅对 --plan auto 生效，已忽略", file=sys.stderr)
    plan = resolve_route_plan(plan_arg, graph, pack, log=log_fn)
    plan.validate(graph.seg_by_name.keys())

    fallback = None if args.fallback == "none" else args.fallback
    rec: list[dict] = []
    outs = None
    _, graph, plan_obj, ex_map, fb_obj, close_fn, devices = open_pack_executors(
        pack, plan=plan, fallback=fallback, log=log_fn,
    )
    try:
        t0 = time.perf_counter()
        for _ in range(max(1, args.repeat)):
            rec.clear()
            outs = graph.run(ex_map, feeds, plan=plan_obj, record=rec, fallback=fb_obj)
        wall = (time.perf_counter() - t0) / max(1, args.repeat)
    finally:
        close_fn()
    assert outs is not None
    records = list(rec)
    if args.profile_out:
        from .auto_plan import load_profile, record_to_profile, save_profile

        p = args.profile_out
        try:
            prof = load_profile(p) if os.path.isfile(p) else {"version": 1, "segments": {}}
        except Exception:  # noqa: BLE001
            prof = {"version": 1, "segments": {}}
        prof["version"] = 1
        prof["pack"] = info.get("name")
        prof["fingerprint"] = info.get("fingerprint")
        prof.setdefault("segments", {})
        for seg, dm in record_to_profile(records).items():
            prof["segments"].setdefault(seg, {}).update(dm)
        save_profile(p, prof)

    if args.out:
        if args.out.lower().endswith(".npy"):
            if len(graph.outputs) != 1:
                raise SystemExit(
                    f"--out 以 .npy 结尾但模型有 {len(graph.outputs)} 个输出；"
                    "请传输出目录（各输出写成 <name>.npy）"
                )
            np.save(args.out, outs[graph.outputs[0]])
        else:
            os.makedirs(args.out, exist_ok=True)
            for name, arr in outs.items():
                np.save(os.path.join(args.out, f"{name}.npy"), arr)
    summary = {
        "pack": info,
        "topo_order": graph.topo_order,
        "outputs": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in outs.items()},
        "avg_wall_s": round(wall, 6),
        "repeat": max(1, args.repeat),
        "plan": plan_obj.to_dict(),
        "devices": devices,
        "fallback": fallback,
        "record": records,
        **({"profile_out": args.profile_out} if args.profile_out else {}),
        **({"auto_profile": {"segments": sorted(auto_prof.get("segments") or {}),
                             "devices": auto_prof.get("devices", []),
                             "errors": auto_prof.get("errors", {})}}
           if auto_prof is not None else {}),
    }
    if args.record_out:
        with open(args.record_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_profile(args) -> int:
    from .auto_plan import profile_pack, save_profile
    from .segment_graph import SegmentGraph
    from .weightpack import WeightPack

    pack = WeightPack.load(args.pack)
    pack.validate()
    graph = SegmentGraph.from_manifest(pack.to_manifest())
    feeds = _load_feeds(args.input)
    missing = [t for t in graph.inputs if t not in feeds]
    if missing:
        raise SystemExit(f"缺少图输入：{missing}（需要 {graph.inputs}）")
    devices = [x.strip().lower() for x in args.devices.split(",") if x.strip()]
    log_fn = _stderr_log if args.verbose else (lambda _s: None)
    prof = profile_pack(pack, feeds, devices=devices, repeat=args.repeat,
                        warmup=args.warmup, log=log_fn)
    out = args.out or os.path.join(pack.base_dir, "profile.json")
    prof["saved_to"] = out
    save_profile(out, prof)
    print(json.dumps(prof, ensure_ascii=False, indent=2))
    return 0


def cmd_serve(args) -> int:
    from .http_server import serve

    serve(
        args.pack,
        host=args.host,
        port=args.port,
        plan=_load_plan(args.plan),
        fallback=None if args.fallback == "none" else args.fallback,
        log=_stderr_log,
        verbose=args.verbose,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="npux-pack", description="NPUX 通用权重包与独立分段执行器")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("export-onnx", help="ONNX → 动态 blob/池 → WeightPack")
    p.add_argument("onnx")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--architecture", default=None)
    p.add_argument("--weight-dtype", default="float16", choices=["float16", "float32"])
    p.add_argument("--min-weight-elems", type=int, default=1)
    p.add_argument("--keep", action="append", default=[], help="不抽取的 initializer 名/glob")
    p.add_argument("--save-dynamic-onnx", action="store_true")
    p.add_argument("--metadata", action="append", default=[], help="key=value，可重复")
    p.add_argument("--transform", action="append", default=[], help="JSON 对象，可重复")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_export_onnx)

    p = sub.add_parser("export-segments", help="多个自研 IR/可选 ONNX segment → 单个 WeightPack（跨设备 DAG）")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--segment", action="append", required=True,
                   help="name=path.graph.json 或 name=path.onnx，可重复（顺序即拓扑提示）")
    p.add_argument("--name", default=None)
    p.add_argument("--architecture", default="generic-multi-segment")
    p.add_argument("--weight-dtype", default="float16", choices=["float16", "float32"])
    p.add_argument("--metadata", action="append", default=[])
    p.add_argument("--transform", action="append", default=[])
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_export_segments)

    p = sub.add_parser("pack", help="已有 manifest.json → WeightPack")
    p.add_argument("manifest")
    p.add_argument("--out-dir", default=None, help="默认就地写 pack.json")
    p.add_argument("--name", default=None)
    p.add_argument("--architecture", default=None)
    p.add_argument("--metadata", action="append", default=[])
    p.add_argument("--transform", action="append", default=[])
    p.add_argument("--allow-missing-pool", action="store_true",
                   help="允许 runtime_filled 模型（如 SDXL 运行时从 checkpoint 灌池）")
    p.set_defaults(func=cmd_pack)

    p = sub.add_parser("info", help="查看 pack 元信息")
    p.add_argument("pack")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("validate", help="校验 pack 文件与偏移")
    p.add_argument("pack")
    p.add_argument("--no-files", action="store_true")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("run", help="独立执行 pack（默认 NPU）")
    p.add_argument("pack")
    p.add_argument("--input", action="append", default=[], help="name=path.npy，可重复")
    p.add_argument("--out", default=None, help="单输出 .npy 文件或输出目录")
    p.add_argument("--plan", default=None, help="设备路由 JSON 文件/字符串/设备名（默认 npu）；传 auto 用代价模型自动选路")
    p.add_argument("--fallback", default="cpu", choices=["cpu", "gpu", "none"],
                   help="主设备失败时的回退（默认 cpu；none 关闭）")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--record-out", default=None)
    p.add_argument("--profile-out", default=None,
                   help="把本次 record 的段耗时合并写入 profile JSON（可配合 --plan auto 复用）")
    p.add_argument("--auto-profile", action="store_true",
                   help="（兼容保留；--plan auto 默认已自动采集）pack 缺有效 profile 时自动采集并写入 profile.json")
    p.add_argument("--no-auto-profile", action="store_true",
                   help="配合 --plan auto：关闭缺 profile 时的自动采集（只用已有 profile/代价模型）")
    p.add_argument("--profile-repeat", type=int, default=2)
    p.add_argument("--profile-warmup", type=int, default=1)
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("profile", help="分设备实测每段耗时并写入 profile.json（供 --plan auto 使用）")
    p.add_argument("pack")
    p.add_argument("--input", action="append", default=[], help="name=path.npy，可重复")
    p.add_argument("--devices", default="npu,cpu", help="逗号分隔候选设备（默认 npu,cpu）")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--out", default=None, help="输出路径（默认 pack 目录下 profile.json）")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("serve", help="启动独立 HTTP 服务（GET /health /info，POST /run）")
    p.add_argument("pack")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--plan", default=None)
    p.add_argument("--fallback", default="cpu", choices=["cpu", "gpu", "none"],
                   help="主设备失败时的回退（默认 cpu；none 关闭）")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_serve)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
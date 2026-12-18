"""算子覆盖率报告（NPUX IR 口径）。

回答三个问题，每条都可复现：
  1. 图里有多少层？
  2. 其中多少层能落在 NPU（问编译器，不是猜）
  3. 落不下的那些是什么类型

用法：
    python -m npux.coverage path/to/model.graph.json --format json
    python -m npux.coverage --types a.graph.json b.graph.json --probe bench/p1_corpus.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

from . import vcl
from .frontend.ir_export import export_ir
from .ir.serialize import load_graph

_TAG_RE = re.compile(r"<layer\b[^>]*>")
_ATTR_RE = re.compile(r'(\w+)="([^"]*)"')


def _parse_layers(xml: bytes) -> list[dict]:
    out = []
    for tag in _TAG_RE.findall(xml.decode("utf-8", "ignore")):
        attrs = dict(_ATTR_RE.findall(tag))
        if "name" in attrs and "type" in attrs:
            out.append(attrs)
    return out


def report(model: str, fold: bool = False, query: bool = True) -> dict:
    """产出一份 IR 图覆盖率报告。"""
    try:
        g = load_graph(model)
    except Exception as e:  # noqa: BLE001
        return {
            "model": model, "fold": bool(fold), "frontend_blocked": True,
            "blocked_op": None, "error": str(e).splitlines()[0][:200],
            "layers_total": None, "layers_on_npu": 0, "coverage": None,
            "note": "IR 加载失败，未进入 NPU 能力查询",
        }
    meta = dict(getattr(g, "meta", {}) or {})
    bad_io = [t.name for t in (list(g.inputs) + list(g.outputs))
              if str(getattr(t, "dtype", "")) in ("uint64", "int16")]
    if bad_io:
        return {"model": model, "fold": bool(fold), "npu_unsupported": True,
                "io_int64": True, "blocked_op": None,
                "error": f"int16/uint64 张量 IO 不支持：{bad_io[:3]}",
                "layers_total": len(g.ops), "layers_on_npu": 0, "coverage": 0.0,
                "note": "NPU IO 只走 f16/f32 等，边界需在外部转换"}
    try:
        xml, weights = export_ir(g)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        m = re.search(r"算子\s+(\S+?)\s*（", msg)
        return {
            "model": model, "fold": bool(fold), "frontend_blocked": True,
            "blocked_op": m.group(1) if m else None,
            "error": msg.splitlines()[0][:200],
            "layers_total": len(g.ops), "layers_on_npu": 0, "coverage": None,
            "note": "IR 导出器不支持该算子，未进入 NPU 能力查询",
        }
    layers = _parse_layers(xml)

    by_type: dict[str, int] = {}
    for lay in layers:
        by_type[lay["type"]] = by_type.get(lay["type"], 0) + 1

    supported: list[str] = []
    if query:
        prec = "f16"

        def _io_prec(t):
            dt = str(t.dtype).lower()
            if dt in ("int32", "int64"):
                return "i32"
            if dt in ("uint8", "int8", "bool", "float16"):
                return {"uint8": "u8", "int8": "i8", "bool": "boolean",
                        "float16": "f16"}[dt]
            return prec

        ins = [vcl.TensorSpec(i, _io_prec(t), len(t.shape)) for i, t in enumerate(g.inputs)]
        outs = [vcl.TensorSpec(i, _io_prec(t), len(t.shape)) for i, t in enumerate(g.outputs)]
        c = vcl.Compiler()
        try:
            supported = c.query_network(xml, weights, ins, outs)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            m = re.search(r"with type:\s*(\w+)", msg)
            blocked = m.group(1) if m else None
            return {
                "model": model, "fold": bool(fold), "npu_unsupported": True,
                "blocked_op": blocked,
                "error": msg.splitlines()[-4:][0][:200] if msg else "",
                "layers_total": len(layers), "layers_on_npu": 0,
                "coverage": 0.0, "note": "NPU 编译器不认该层类型",
            }
    sup = {n.strip("/") for n in supported}

    def _key(lay):
        return lay["name"].strip("/")

    hit = [lay for lay in layers if _key(lay) in sup]
    miss = [lay for lay in layers if _key(lay) not in sup]
    _skip_types = {"Const", "Parameter", "Result"}
    miss_by_type: dict[str, int] = {}
    for lay in miss:
        if lay["type"] in _skip_types:
            continue
        miss_by_type[lay["type"]] = miss_by_type.get(lay["type"], 0) + 1
    total = len(layers)
    comp = [l for l in layers if l["type"] not in _skip_types]
    comp_hit = [l for l in comp if _key(l) in sup]
    return {
        "model": model,
        "fold": bool(fold),
        "folded_ops": None,
        "ops_before_fold": meta.get("num_nodes", len(g.ops)),
        "layers_total": total,
        "layers_on_npu": len(hit),
        "layers_fallback": sum(1 for l in miss if l["type"] not in _skip_types),
        "coverage": round(len(hit) / total, 6) if total else None,
        "layers_compute": len(comp),
        "compute_on_npu": len(comp_hit),
        "coverage_compute": round(len(comp_hit) / len(comp), 6) if comp else None,
        "by_type": dict(sorted(by_type.items(), key=lambda kv: -kv[1])),
        "fallback_by_type": dict(sorted(miss_by_type.items(), key=lambda kv: -kv[1])),
        "fallback_layers": [{"name": l["name"], "type": l["type"]} for l in miss][:200],
        "dynamic_blocked": False,
        "suspicious_all_supported": bool(total) and len(miss) == 0,
        "note": "coverage = 落在 NPU 的层数 / 总层数；口径与 vclQueryNetwork 一致",
    }


def type_coverage(models: list[str], probe_json: str | None = None) -> dict:
    """算子「类型」口径覆盖率：统计 IR 图中的算子类型去重集合。"""
    seen = defaultdict(lambda: {"models": 0, "nodes": 0, "status": "unverified"})
    blocked_named = set()
    supported_named = set()

    for m in models:
        try:
            g = load_graph(m)
        except Exception:  # noqa: BLE001
            continue
        types = defaultdict(int)
        for op in g.ops:
            types[op.type] += 1
        for t, n in types.items():
            seen[t]["models"] += 1
            seen[t]["nodes"] += n
        r = report(m)
        if r.get("frontend_blocked"):
            if r.get("blocked_op"):
                blocked_named.add(r["blocked_op"])
        elif r.get("error"):
            pass
        else:
            supported_named.update(types)

    if probe_json:
        try:
            probe = json.load(open(probe_json, encoding="utf-8"))
            items = probe.get("results") or probe.get("cases") or {}
            iterable = items.items() if isinstance(items, dict) else [
                (i.get("op") or i.get("name"), i) for i in items]
            for op_name, rec in iterable:
                if not op_name or not isinstance(rec, dict):
                    continue
                seen[op_name]
                st = rec.get("status") or rec.get("class") or ""
                if st == "supported":
                    supported_named.add(op_name)
                    if seen[op_name]["status"] != "frontend_blocked":
                        seen[op_name]["status"] = "supported"
                elif "frontend_blocked" in st:
                    blocked_named.add(op_name)
        except Exception:  # noqa: BLE001
            pass

    for t, rec in seen.items():
        if t in supported_named:
            rec["status"] = "supported"
        elif t in blocked_named:
            rec["status"] = "frontend_blocked"
    extras = []
    if probe_json:
        try:
            base = set(seen)
            keys_probe = ({k for k in (probe.get("cases") or {}).keys()}
                          if isinstance(probe.get("cases"), dict) else None)
            if keys_probe:
                extras = sorted(base - keys_probe)
                seen = {k: v for k, v in seen.items() if k in keys_probe}
        except Exception:  # noqa: BLE001
            extras = []
    total = len(seen)
    sup = sum(1 for r in seen.values() if r["status"] == "supported")
    blocked = [t for t, r in seen.items() if r["status"] == "frontend_blocked"]
    unver = [t for t, r in seen.items() if r["status"] == "unverified"]
    return {
        "types_total": total, "types_supported": sup,
        "type_coverage": (sup / total) if total else None,
        "blocked": sorted(blocked), "unverified": sorted(unver),
        "by_type": {t: r for t, r in sorted(seen.items())},
        "extra_types": extras,
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("用法: python -m npux.coverage <model.graph.json> [--format json]\n"
              "      python -m npux.coverage --types a.graph.json b.graph.json [--probe bench/p1_corpus.json]")
        return 2
    if "--types" in argv:
        i = argv.index("--types")
        models, probe = [], None
        for j, a in enumerate(argv):
            if j == i or a == "--types":
                continue
            if a in ("--probe", "--format"):
                continue
            if j > 0 and argv[j - 1] == "--probe":
                probe = a
                continue
            if j > 1 and argv[j - 1] == "--types":
                models.append(a)
            elif a.endswith(".json") and a not in models:
                models.append(a)
        fmt = "text"
        if "--format" in argv:
            fmt = argv[argv.index("--format") + 1]
        r = type_coverage(models, probe)
        if fmt == "json":
            print(json.dumps(r, ensure_ascii=False, indent=2))
            return 0
        print(f"算子类型 {r['types_supported']}/{r['types_total']} = "
              f"{(r['type_coverage'] or 0):.2%}")
        if r["blocked"]:
            print("  前端未支持:", ", ".join(r["blocked"]))
        if r["unverified"]:
            print("  未验证:", ", ".join(r["unverified"]))
        return 0
    model = argv[0]
    fmt = "text"
    fold = "--no-fold" not in argv
    if "--format" in argv:
        fmt = argv[argv.index("--format") + 1]
    r = report(model, fold=fold)
    if fmt == "json":
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0
    if r.get("frontend_blocked"):
        print(f"{r['model']}  前端未支持算子 {r['blocked_op']}，未进入 NPU 查询")
        return 0
    print(f"{r['model']}")
    cov = r["coverage"] or 0.0
    print(f"  层数 {r['layers_total']}  落 NPU {r['layers_on_npu']}  "
          f"回退 {r['layers_fallback']}  覆盖率 {cov:.4%}")
    if r["fallback_by_type"]:
        print("  回退类型:", ", ".join(f"{k}×{v}" for k, v in r["fallback_by_type"].items()))
    print("  前 10 类:", ", ".join(f"{k}×{v}" for k, v in list(r["by_type"].items())[:10]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
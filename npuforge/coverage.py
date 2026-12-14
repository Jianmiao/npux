"""R1：算子覆盖率报告。

回答三个问题，每条都可复现：
  1. 折叠后整图有多少层？
  2. 其中多少层能落在 NPU（问编译器，不是猜）
  3. 落不下的那些是什么类型、会退到哪一端

用法：
    python -m npuforge.coverage models/bert-base.onnx --format json
"""
from __future__ import annotations

import json
import re
import sys

from . import vcl
from .frontend.ir_export import export_ir
from .frontend.onnx_frontend import OnnxFrontend

_TAG_RE = re.compile(r"<layer\b[^>]*>")
_ATTR_RE = re.compile(r'(\w+)="([^"]*)"')


def _parse_layers(xml: bytes) -> list[dict]:
    out = []
    for tag in _TAG_RE.findall(xml.decode("utf-8", "ignore")):
        attrs = dict(_ATTR_RE.findall(tag))
        if "name" in attrs and "type" in attrs:
            out.append(attrs)
    return out


def report(model: str, fold: bool = True, query: bool = True) -> dict:
    """产出一份覆盖率报告。"""
    fe = OnnxFrontend()
    from .frontend.rewrite import RewriteError
    try:
        g = fe.load(model, fold=fold)
    except RewriteError as e:
        # 图重写（Einsum 拆解等）在加载期就拆不动：同样记 frontend_blocked，
        # 不当作 NPU 不支持
        msg = str(e)
        m = re.match(r"(\w+)\s", msg)
        return {"model": model, "fold": bool(fold), "frontend_blocked": True,
                "blocked_op": m.group(1) if m else None,
                "error": msg.splitlines()[0][:200], "layers_total": None,
                "layers_on_npu": 0, "coverage": None,
                "note": "图重写阶段无法拆解，未进入 NPU 能力查询"}
    except ValueError as e:
        msg = str(e)
        if "动态 shape" in msg:
            # 策略性拒绝，不是能力缺失：Meteor Lake NPU 永久不支持动态维，
            # 前端先拦住并给出 bucketing 建议，比让编译器报错可读得多。
            return {"model": model, "fold": bool(fold), "dynamic_blocked": True,
                    "error": msg.splitlines()[0][:200], "layers_total": None,
                    "layers_on_npu": 0, "coverage": None,
                    "hint": "用 nf.load(..., buckets=[...]) 固化维度"}
        raise
    meta = dict(getattr(g, "meta", {}) or {})
    # int64 张量过不了 NPU IO：实测 Cast(float->int64) 的输出 buffer 是 f16 内容，
    # 读上来是一堆次正规浮点（cos=0.37 的假支持）。这里是硬判据，不靠猜。
    # int64 已在 onnx_frontend 里统一降成 i32（NPU IO 不吃 int64），
    # 边界由 loader 转回，所以这里不再拦；数值是否正确由语料库对拍验证。
    bad_io = [t.name for t in (list(g.inputs) + list(g.outputs))
              if str(getattr(t, "dtype", "")) in ("uint64", "int16")]
    if bad_io:
        return {"model": model, "fold": bool(fold), "npu_unsupported": True,
                "io_int64": True, "blocked_op": None,
                "error": f"int64 张量 IO 不支持：{bad_io[:3]}", "layers_total": len(g.ops),
                "layers_on_npu": 0, "coverage": 0.0,
                "note": "NPU IO 只走 f16/f32 等，int64 需在边界外转换"}
    # 第一道闸是前端，不是 NPU：导出器不认识的算子在这里就断了。
    # 必须把这类单独记为 frontend_blocked，否则会把「我们没实现」误算成「NPU 不支持」。
    try:
        xml, weights = export_ir(g)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        m = re.search(r"算子\s+(\S+?)\s*（", msg)
        return {
            "model": model, "fold": bool(fold), "frontend_blocked": True,
            "blocked_op": m.group(1) if m else None, "error": msg.splitlines()[0][:200],
            "layers_total": len(g.ops), "layers_on_npu": 0, "coverage": None,
            "note": "前端导出器不支持该算子，未进入 NPU 能力查询",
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
            # 编译器会直接点名： "Opset opset1 doesn't contain the operation with type: X"
            # 这是最权威的「层名字典」判定 —— 有这一层才算 NPU 原生支持
            msg = str(e)
            m = re.search(r"with type:\s*(\w+)", msg)
            blocked = m.group(1) if m else None
            return {
                "model": model, "fold": bool(fold), "npu_unsupported": True,
                "blocked_op": blocked, "error": msg.splitlines()[-4:][0][:200] if msg else "",
                "layers_total": len(layers), "layers_on_npu": 0,
                "coverage": 0.0, "note": "NPU 编译器不认该层类型（opset1 无此算子）",
            }
    # 层名在 XML 里带前导 "/"，查询结果是同样路径但不带前导斜杠；
    # 统一 strip("/") 后逐条比对（不能取末段，否则 "/a/b" 会误配到 b）。
    sup = {n.strip("/") for n in supported}
    def _key(lay):
        return lay["name"].strip("/")

    hit = [lay for lay in layers if _key(lay) in sup]
    miss = [lay for lay in layers if _key(lay) not in sup]

    # Const/Parameter/Result 不是计算层，vpux 的 query 本来就不会把它们报成"支持"。
    # 之前按全量层统计会把它们算进回退，导致 Pad/Resize/TopK 明明跑通却被判 unsupported。
    _skip_types = {"Const", "Parameter", "Result"}
    miss_by_type: dict[str, int] = {}
    for lay in miss:
        if lay["type"] in _skip_types:
            continue
        miss_by_type[lay["type"]] = miss_by_type.get(lay["type"], 0) + 1

    total = len(layers)
    # 常量/参数/结果不是真算子，单独给一版口径
    _skip = _skip_types
    comp = [l for l in layers if l["type"] not in _skip]
    comp_hit = [l for l in comp if _key(l) in sup]
    return {
        "model": model,
        "fold": bool(fold),
        "folded_ops": meta.get("folded_ops"),
        "ops_before_fold": meta.get("ops_after_fold"),
        "layers_total": total,
        "layers_on_npu": len(hit),
        # 回退数只算计算层：Const/Parameter/Result 不算"没落到 NPU"
        "layers_fallback": sum(1 for l in miss if l["type"] not in _skip_types),
        "coverage": round(len(hit) / total, 6) if total else None,
        "layers_compute": len(comp),
        "compute_on_npu": len(comp_hit),
        "coverage_compute": round(len(comp_hit) / len(comp), 6) if comp else None,
        "by_type": dict(sorted(by_type.items(), key=lambda kv: -kv[1])),
        "fallback_by_type": dict(sorted(miss_by_type.items(), key=lambda kv: -kv[1])),
        "fallback_layers": [{"name": l["name"], "type": l["type"]} for l in miss][:200],
        # 全 100% 时打个标记：可能是真全支持，也可能是查询没做区分。
        "dynamic_blocked": False,
        "suspicious_all_supported": bool(total) and len(miss) == 0,
        "note": "coverage = 落在 NPU 的层数 / 折叠后总层数；口径与 vclQueryNetwork 一致",
    }


def type_coverage(models: list[str], probe_json: str | None = None) -> dict:
    """算子「类型」口径覆盖率（与 report() 的「层数」口径互补）。

    分母 = 各模型里真实出现的 ONNX 算子类型（去掉 Constant）× 去重合并，
    再加探针里额外构造的类型。分子 = 已确认能导出 IR 且 NPU 支持的类型。

    判定方式只认事实：某个模型整体导出成功，则该模型内的所有类型算支持；
    某个模型在导出阶段失败，只把它报出的那个类型记为 frontend_blocked，
    其余类型保持 unverified（不猜）。
    """
    import onnx as _onnx
    from collections import defaultdict

    seen = defaultdict(lambda: {"models": 0, "nodes": 0, "status": "unverified"})
    blocked_named = set()
    supported_named = set()

    for m in models:
        g = _onnx.load(m)
        types = defaultdict(int)
        for node in g.graph.node:
            if node.op_type != "Constant":
                types[node.op_type] += 1
        for t, n in types.items():
            seen[t]["models"] += 1
            seen[t]["nodes"] += n
        r = report(m)
        if r.get("frontend_blocked"):
            if r.get("blocked_op"):
                blocked_named.add(r["blocked_op"])
        elif r.get("dynamic_blocked"):
            pass
        elif r.get("error"):
            pass
        else:
            supported_named.update(types)

    if probe_json:
        try:
            probe = json.load(open(probe_json, encoding="utf-8"))
            items = probe.get("results") or probe.get("cases") or {}
            if isinstance(items, dict):
                iterable = items.items()
            else:
                iterable = [(i.get("op") or i.get("name"), i) for i in items]
            for op_name, rec in iterable:
                if not op_name or not isinstance(rec, dict):
                    continue
                seen[op_name]
                # p1_corpus.json 用 class 字段：supported / npu_unsupported /
                # supported_unverified，跟 status 语义一致，兼容两种写法
                st = rec.get("status") or rec.get("class") or ""
                if st == "supported":
                    supported_named.add(op_name)
                    if seen[op_name]["status"] != "frontend_blocked":
                        seen[op_name]["status"] = "supported"
                elif "frontend_blocked" in st:
                    blocked_named.add(op_name)
        except Exception:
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
            keys_probe = {k for k in (probe.get("cases") or {}).keys()} if isinstance(probe.get("cases"), dict) else None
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
        print("用法: python -m npuforge.coverage <model.onnx> [--format json] [--no-fold]\n"
              "      python -m npuforge.coverage --types a.onnx b.onnx [--probe bench/p1_corpus.json]")
        return 2
    # 类型口径：分母是算子类型去重，不是层数。多模型一次算。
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
            elif a.endswith(".onnx") and a not in models:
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
    if r.get("dynamic_blocked"):
        print(f"{r['model']}  动态 shape 已前置拒绝（非能力缺失）")
        return 0
    if r.get("frontend_blocked"):
        print(f"{r['model']}  前端未支持算子 {r['blocked_op']}，未进入 NPU 查询")
        return 0
    print(f"{r['model']}  折叠={r['fold']}")
    print(f"  层数 {r['layers_total']}  落 NPU {r['layers_on_npu']}  "
          f"回退 {r['layers_fallback']}  覆盖率 {r['coverage']:.4%}")
    if r["fallback_by_type"]:
        print("  回退类型:", ", ".join(f"{k}×{v}" for k, v in r["fallback_by_type"].items()))
    print("  前 10 类:", ", ".join(f"{k}×{v}" for k, v in list(r["by_type"].items())[:10]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

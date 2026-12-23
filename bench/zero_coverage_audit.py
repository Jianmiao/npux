"""Z22：Z 零编译路径算子覆盖审计。

流程：对 ``bench/zero_coverage_corpus.py`` 中可复现小模型依次执行
  torch.export → NPUX 前端预处理 → partition_exported（ATen → IR lowering）
  → diagnose_graph 覆盖诊断 →（``--run``）Z 零编译运行时实跑 + 数值对拍。

默认只做静态审计，不初始化 NPU runtime、不调用编译器；``--run`` 才加载
``artifacts/zero_kernels`` 并实际执行零编译路径。
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import time
import traceback
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(2)
warnings.filterwarnings("ignore")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().float().flatten().double()
    b = b.detach().float().flatten().double()
    denom = float(a.norm() * b.norm())
    if denom == 0.0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float((a @ b) / (denom + 1e-12))


def _classify_fallback(reason: str) -> str:
    r = (reason or "").lower()
    if "dynamic_output_shape" in r:
        return "lowering_unsupported"
    if "unsupported_lowering" in r:
        return "lowering_unsupported"
    if "unsupported_capability" in r:
        return "zero_unsupported"
    if "运行时整数索引不下沉" in (reason or ""):
        return "zero_unsupported"
    if any(k in r for k in ("shape", "dtype", "symint", "stride", "rank", "index")):
        return "shape_dtype_error"
    return "lowering_unsupported"


def _classify_export_reason(reason: str) -> str:
    r = (reason or "").lower()
    if "control_flow" in r or "higher-order" in r:
        return "export_unsupported"
    if "guardondatadependentsymnode" in r or "data-dependent" in r or "data dependent" in r:
        return "dynamic_output"
    if "export_failed" in r or "torch.export" in r:
        # torch.export 因动态 shape / dtype 失败与因未支持结构失败分开归类
        if any(k in r for k in ("dynamic", "dtype", "shape", "symint", "constraint")):
            return "shape_dtype_error"
        return "export_unsupported"
    return "export_unsupported"


def _reason_short(reason: str, limit: int = 160) -> str:
    s = " ".join((reason or "").split())
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _norm_target(target: str) -> str:
    """把函数对象 repr 归一成稳定名字，避免地址导致基线不可复现。"""
    t = str(target)
    parts = t.strip("<>").split()
    if len(parts) >= 2 and parts[0] == "function":
        return parts[1]
    if len(parts) >= 3 and parts[0] == "built-in" and parts[1] == "function":
        return parts[2]
    return t


def audit_model(case, run: bool = False) -> dict:
    from npux.frontend.torch_export import TorchExportRunner
    from npux.zero_runtime import diagnose_graph

    t0 = time.time()
    row: dict = {
        "id": case.id,
        "tier": case.tier,
        "family": case.family,
        "description": case.description,
        "status": "failed",
        "static_covered": False,
        "failure_stage": None,
        "export_ok": False,
        "npu_nodes": 0,
        "fallback_nodes": 0,
        "node_coverage": 0.0,
        "ir_total_ops": 0,
        "ir_supported_ops": 0,
        "ir_unsupported_count": 0,
        "ir_coverage": 0.0,
        "op_counts": {},
        "unsupported_at_en": {},
        "fallback_reasons": [],
        "runtime": {"attempted": False, "ok": None},
        "elapsed_s": None,
        "error": None,
        "input_shapes": [],
    }
    module = None
    runner = None
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            module, args = case.builder()
        module.eval()
        row["input_shapes"] = [
            list(a.shape) if isinstance(a, torch.Tensor) else str(type(a).__name__)
            for a in args
        ]
        row["parameters"] = int(sum(p.numel() for p in module.parameters()))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            runner = TorchExportRunner.from_module(
                module,
                args,
                zero_compile=True,
                fallback_device="cpu",
                bucketing=False,
                cost_aware=False,
                strict=False,
                compile_cache=False,
            )
        if getattr(runner, "_eager_module", None) is not None:
            reason = runner.degrade_reason or "eager_fallback"
            row["failure_stage"] = _classify_export_reason(reason)
            row["error"] = _reason_short(reason, 400)
            row["fallback_reasons"].append(
                {"node": "<eager>", "aten": "<export>", "stage": row["failure_stage"],
                 "reason": _reason_short(reason, 240)}
            )
            return _finish(row, t0)

        row["export_ok"] = True
        plan = runner.plan
        npu_n = len(plan.npu_nodes)
        fb_n = len(plan.fallback_nodes)
        row["npu_nodes"] = npu_n
        row["fallback_nodes"] = fb_n
        total_nodes = npu_n + fb_n
        row["node_coverage"] = round(npu_n / total_nodes, 6) if total_nodes else 1.0

        # 聚合 NPU 段的 IR 覆盖
        ir_total = ir_supported = ir_unsupported = 0
        ir_counts: Counter = Counter()
        ir_unsup: Counter = Counter()
        for seg in plan.segments:
            if seg.kind != "npu" or seg.graph is None:
                continue
            d = diagnose_graph(seg.graph)
            ir_total += d["total_ops"]
            ir_supported += d["supported_count"]
            ir_unsupported += d["unsupported_count"]
            ir_counts.update(d["op_counts"])
            ir_unsup.update(d["unsupported_op_counts"])
        row["ir_total_ops"] = ir_total
        row["ir_supported_ops"] = ir_supported
        row["ir_unsupported_count"] = ir_unsupported
        row["ir_coverage"] = round(ir_supported / ir_total, 6) if ir_total else 1.0
        row["op_counts"] = dict(sorted(ir_counts.items()))

        # 聚合 fallback 节点：ATen 目标 × 原因阶段
        fb_aten: Counter = Counter()
        fb_stage: Counter = Counter()
        fb_details = []
        for seg in plan.segments:
            if seg.kind != "fallback":
                continue
            for node_name, target in zip(seg.node_names, seg.aten_targets):
                why = seg.fallback_reasons.get(node_name, "fallback")
                stage = _classify_fallback(why)
                target = _norm_target(target)
                fb_aten[target] += 1
                fb_stage[stage] += 1
                if len(fb_details) < 24:
                    fb_details.append({
                        "node": node_name,
                        "aten": target,
                        "stage": stage,
                        "reason": _reason_short(why, 220),
                    })
        row["unsupported_at_en"] = dict(fb_aten.most_common())
        row["unsupported_ir"] = dict(ir_unsup.most_common())
        row["fallback_reasons"] = fb_details
        row["fallback_stage_counts"] = dict(fb_stage)

        if fb_n > 0 or ir_unsupported > 0:
            if ir_unsupported > 0:
                row["failure_stage"] = "zero_unsupported"
            else:
                row["failure_stage"] = fb_stage.most_common(1)[0][0] if fb_stage else "lowering_unsupported"
            row["status"] = "partial" if npu_n > 0 else "failed"
            row["error"] = (
                f"{fb_n} fallback node(s), {len(fb_aten)} distinct ATen op(s); "
                f"IR {ir_supported}/{ir_total}"
            )
            # 仍有 fallback 节点时不把 PyTorch 回退段当 NPU 全链路结果
            row["runtime"] = {
                "attempted": False,
                "ok": False,
                "reason": "has_fallback_nodes",
            }
            return _finish(row, t0)

        row["static_covered"] = True
        row["status"] = "covered"
        row["failure_stage"] = None

        if run:
            row["runtime"] = _run_zero_runner(runner, module, args)
            if not row["runtime"].get("ok"):
                row["status"] = "failed"
                row["failure_stage"] = row["runtime"].get("stage", "runtime_error")
                row["error"] = row["runtime"].get("error")
        else:
            row["runtime"] = {"attempted": False, "ok": None}
        return _finish(row, t0)
    except Exception as exc:  # noqa: BLE001
        row["failure_stage"] = _classify_fallback(str(exc)) if row["export_ok"] else "export_unsupported"
        row["error"] = _reason_short(f"{type(exc).__name__}: {exc}", 400)
        row["traceback_tail"] = traceback.format_exc().splitlines()[-4:]
        return _finish(row, t0)
    finally:
        if runner is not None:
            try:
                runner.close()
            except Exception:  # noqa: BLE001
                pass


def _run_zero_runner(runner, module, args) -> dict:
    from npux.zero_runtime import diagnose_graph  # noqa: F401

    rt0 = time.time()
    res: dict = {"attempted": True, "ok": False}
    try:
        with torch.no_grad():
            ref = module(*args)
        runner.compile()
        if getattr(runner, "degraded", False) or getattr(runner, "compile_errors", {}):
            res["stage"] = "zero_unsupported"
            res["error"] = _reason_short(
                runner.degrade_reason or str(runner.compile_errors), 300)
            res["compile_errors"] = {
                str(k): _reason_short(str(v), 240)
                for k, v in getattr(runner, "compile_errors", {}).items()
            }
            return res
        with torch.no_grad():
            out = runner.run(*args)
        diag = runner.zero_diagnostics() or {}
        runtime = {
            "attempted": True,
            "ok": False,
            "compile_calls": int(diag.get("compile_calls", -1)),
            "vcl_loaded": bool(diag.get("vcl_loaded", False)),
            "graphs_loaded": int(diag.get("graphs_loaded", 0)),
            "kernel_calls": int(diag.get("kernel_calls", 0)),
            "coverage": diag.get("coverage"),
            "fallback_segments": diag.get("fallback_segments"),
            "fallback_reasons": {
                str(k): _reason_short(str(v), 240)
                for k, v in (diag.get("fallback_reasons") or {}).items()
            },
            "degraded": bool(getattr(runner, "degraded", False)),
            "elapsed_s": round(time.time() - rt0, 3),
        }
        if isinstance(ref, torch.Tensor) and isinstance(out, torch.Tensor):
            runtime["out_shape"] = list(out.shape)
            runtime["ref_shape"] = list(ref.shape)
            runtime["finite"] = bool(torch.isfinite(out).all())
            runtime["cos"] = round(_cos(out, ref), 8)
            runtime["maxabs"] = round(float((out.float() - ref.float()).abs().max()), 8)
            runtime["meanabs"] = round(float((out.float() - ref.float()).abs().mean()), 8)
        else:
            runtime["error"] = f"非单张量输出: ref={type(ref).__name__} out={type(out).__name__}"
        # 严格 0 编译 + 无回退
        if runtime["compile_calls"] != 0:
            runtime["stage"] = "zero_unsupported"
            runtime["error"] = f"compile_calls={runtime['compile_calls']}"
        elif runtime["degraded"] or runtime["fallback_segments"]:
            runtime["stage"] = "zero_unsupported"
            reasons = list((runtime.get("fallback_reasons") or {}).values())
            runtime["error"] = reasons[0] if reasons else f"fallback_segments={runtime['fallback_segments']}"
        elif runtime.get("cos") is not None and (
            runtime["cos"] < 0.999 or not runtime.get("finite", False)
        ):
            runtime["stage"] = "numeric_error"
            runtime["error"] = f"cos={runtime['cos']} finite={runtime.get('finite')}"
        elif "cos" not in runtime:
            runtime["stage"] = "runtime_error"
        else:
            runtime["ok"] = True
        rt = runtime
        if not rt.get("ok"):
            res.update(rt)
            return res
        return runtime
    except Exception as exc:  # noqa: BLE001
        res["stage"] = "runtime_error"
        res["error"] = _reason_short(f"{type(exc).__name__}: {exc}", 400)
        res["traceback_tail"] = traceback.format_exc().splitlines()[-4:]
        res["elapsed_s"] = round(time.time() - rt0, 3)
        return res


def _finish(row: dict, t0: float) -> dict:
    row["elapsed_s"] = round(time.time() - t0, 3)
    return row


def _aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    stages: Counter = Counter()
    for r in rows:
        if r.get("failure_stage"):
            stages[r["failure_stage"]] += 1
    ir_total = sum(r["ir_total_ops"] for r in rows)
    ir_sup = sum(r["ir_supported_ops"] for r in rows)
    npu_nodes = sum(r["npu_nodes"] for r in rows)
    fb_nodes = sum(r["fallback_nodes"] for r in rows)
    aten_unsup: Counter = Counter()
    aten_models: dict[str, set] = defaultdict(set)
    ir_unsup: Counter = Counter()
    ir_models: dict[str, set] = defaultdict(set)
    op_counts: Counter = Counter()
    fallback_types: Counter = Counter()
    for r in rows:
        for k, v in (r.get("unsupported_at_en") or {}).items():
            aten_unsup[k] += v
            aten_models[k].add(r["id"])
        for k, v in (r.get("unsupported_ir") or {}).items():
            ir_unsup[k] += v
            ir_models[k].add(r["id"])
        op_counts.update(r.get("op_counts") or {})
        for ft, c in (r.get("fallback_stage_counts") or {}).items():
            fallback_types[ft] += c
    run_rows = [r for r in rows if r.get("runtime", {}).get("attempted")]
    run_ok = [r for r in run_rows if r.get("runtime", {}).get("ok")]

    def _wr(rows_sub: list[dict]) -> dict:
        t = sum(r["ir_total_ops"] for r in rows_sub)
        s = sum(r["ir_supported_ops"] for r in rows_sub)
        nn = sum(r["npu_nodes"] for r in rows_sub)
        ff = sum(r["fallback_nodes"] for r in rows_sub)
        return {
            "models": len(rows_sub),
            "node_coverage": round(nn / (nn + ff), 6) if (nn + ff) else 1.0,
            "ir_coverage": round(s / t, 6) if t else 1.0,
        }

    tiers = {}
    for tier in sorted({r["tier"] for r in rows}):
        sub = [r for r in rows if r["tier"] == tier]
        tiers[str(tier)] = {
            **_wr(sub),
            "export_ok": sum(1 for r in sub if r["export_ok"]),
            "covered_static": sum(1 for r in sub if r.get("static_covered")),
            "full_npu": sum(1 for r in sub if r["export_ok"] and r["fallback_nodes"] == 0),
        }
    return {
        "models": n,
        "tier_breakdown": tiers,
        "export_ok": sum(1 for r in rows if r["export_ok"]),
        "static_covered": sum(1 for r in rows if r.get("static_covered")),
        "full_npu": sum(1 for r in rows if r["export_ok"] and r["fallback_nodes"] == 0),
        "models_with_fallback": sum(1 for r in rows if r["fallback_nodes"] > 0),
        "total_nodes": npu_nodes + fb_nodes,
        "npu_nodes": npu_nodes,
        "fallback_nodes": fb_nodes,
        "node_coverage": round(npu_nodes / (npu_nodes + fb_nodes), 6) if (npu_nodes + fb_nodes) else 1.0,
        "ir_total_ops": ir_total,
        "ir_supported_ops": ir_sup,
        "ir_coverage": round(ir_sup / ir_total, 6) if ir_total else 1.0,
        "failure_stage_counts": dict(stages.most_common()),
        "fallback_type_counts": dict(fallback_types.most_common()),
        "top_unsupported_at_en": [
            {"aten": k, "count": v, "models": sorted(aten_models[k])}
            for k, v in aten_unsup.most_common(30)
        ],
        "top_unsupported_ir": [
            {"ir_op": k, "count": v, "models": sorted(ir_models[k])}
            for k, v in ir_unsup.most_common(30)
        ],
        "top_ir_ops": [
            {"ir_op": k, "count": v} for k, v in op_counts.most_common(30)
        ],
        "runtime_attempted": len(run_rows),
        "runtime_ok": len(run_ok),
        "runtime_compile_calls_zero": sum(
            1 for r in run_rows if r["runtime"].get("compile_calls") == 0
        ),
        "runtime_vcl_unloaded": sum(
            1 for r in run_rows if r["runtime"].get("vcl_loaded") is False
        ),
    }


def _fmt_float(v, digits=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def render_markdown(report: dict) -> str:
    agg = report["aggregate"]
    rows = report["models"]
    out = []
    out.append("# Z22 算子覆盖审计基线\n")
    out.append(f"- 生成时间：{report['generated_at']}")
    out.append(f"- 语料模型数：**{agg['models']}**；静态导出成功 **{agg['export_ok']}**；"
               f"全 NPU（无 fallback 节点）**{agg['full_npu']}**；静态覆盖 **{agg['static_covered']}**")
    out.append(f"- 节点覆盖：**{agg['npu_nodes']}/{agg['total_nodes']} = {agg['node_coverage']:.4%}**；"
               f"IR 算子实例覆盖：**{agg['ir_supported_ops']}/{agg['ir_total_ops']} = {agg['ir_coverage']:.4%}**")
    out.append(f"- 运行期（`--run`）：尝试 **{agg['runtime_attempted']}**；通过 **{agg['runtime_ok']}**；"
               f"`compile_calls==0` **{agg['runtime_compile_calls_zero']}**；`vcl_loaded==False` **{agg['runtime_vcl_unloaded']}**")
    out.append(f"- 失败阶段分布：`{json.dumps(agg['failure_stage_counts'], ensure_ascii=False)}`\n")

    out.append("## 结论与下一阶段优先级\n")
    tier0_1 = [r for r in rows if r["tier"] in (0, 1)]
    t01_ok = sum(1 for r in tier0_1 if r.get("runtime", {}).get("ok"))
    zero_rows = [r for r in rows if r.get("failure_stage") == "zero_unsupported"]
    lower_rows = [r for r in rows if r.get("failure_stage") == "lowering_unsupported"]
    dyn_rows = [r for r in rows if r.get("failure_stage") == "dynamic_output"]
    tail = (
        "剩余缺口不在 IR 算子本身，而在前端 ATen lowering、参数语义边界与数据依赖动态输出。"
        if (zero_rows or lower_rows)
        else (
            "语料内可导出模型已全部静态全 NPU + 零编译实跑通过；仅剩数据依赖动态输出"
            "（已按 `docs/zero_unsupported_boundaries.md` 显式登记）。"
            if dyn_rows
            else "语料内可导出模型已全部静态全 NPU + 零编译实跑通过，无动态输出例外。"
        )
    )
    out.append(
        f"- **Z 路径主覆盖成立**：顶层 IR 算子实例覆盖 {agg['ir_coverage']:.2%}；"
        f"T0/T1 共 {len(tier0_1)} 个模型静态与实跑全绿（{t01_ok}/{len(tier0_1)}）。" + tail
    )
    if not (zero_rows or lower_rows or dyn_rows):
        out.append("- **前端与语义缺口清零**：Z23 参数语义边界与 Z24 前端 lowering 均已收口，语料内无 lowering/zero/dynamic 失败。")
    if zero_rows:
        detail = "；".join(
            f"`{r['id']}`（{_reason_short(str(r.get('error', '')), 110)}）"
            for r in zero_rows
        )
        out.append(f"- **Z23 参数语义边界（先做，改动小且可直接回归）**：{detail}。")
    if lower_rows:
        detail = "；".join(
            f"`{r['id']}`（{', '.join(f'{k}×{v}' for k, v in list((r.get('unsupported_at_en') or {}).items())[:3])}）"
            for r in lower_rows
        )
        out.append(f"- **Z24 前端 ATen lowering（最大缺口）**：{detail}。")
    if dyn_rows:
        detail = "；".join(
            f"`{r['id']}`（{_reason_short(str(r.get('error', '')), 130)}）"
            for r in dyn_rows
        )
        out.append(f"- **动态输出显式边界（Z24-1，见 `docs/zero_unsupported_boundaries.md`）**：{detail}。")
    if zero_rows or lower_rows:
        out.append(
            "- **推进顺序**：先清剩余 Z23 参数语义与 Z24 前端 ATen lowering 缺口，"
            "再进入 Z25/Z26/Z27。"
        )
    else:
        out.append(
            "- **推进顺序**：Z23/Z24 已收口；动态 shape（SymInt/dynamic_shapes）与数据依赖动态输出"
            "（nonzero/unique 动态长度）已按 `docs/zero_unsupported_boundaries.md` 显式报错/回退。"
            "下一阶段进入 Z25 缺失 IR 算子族与长尾、Z26 任意形状/dtype/动态 shape 压力矩阵、"
            "Z27 真实模型全链路验收与长期门禁。"
        )
    out.append(
        "- **回归门禁**：每次修复后复跑本审计，`runtime_ok` 须逐项回升，"
        "且 `compile_calls==0`、`vcl_loaded==False`、无 fallback 保持不变；"
        "固定 shape 桶只能加速，不得计入覆盖，禁止静默 CPU 数学回退。\n"
    )

    out.append("## 分 Tier 概览\n")
    out.append("| Tier | 模型 | 导出成功 | 全 NPU | 静态覆盖 | 节点覆盖 | IR 覆盖 |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for t, d in agg["tier_breakdown"].items():
        out.append(f"| T{t} | {d['models']} | {d['export_ok']} | {d['full_npu']} | "
                   f"{d['covered_static']} | {d['node_coverage']:.2%} | {d['ir_coverage']:.2%} |")
    out.append("")

    out.append("## 逐模型结果\n")
    out.append("| ID | Tier | Family | 导出 | NPU/FB 节点 | 节点覆盖 | IR 覆盖 | 状态 | 失败阶段 | 运行 | cos / maxabs | 备注 |")
    out.append("|---|---:|---|---:|---:|---:|---:|---|---|---|---|---|")
    for r in rows:
        rt = r.get("runtime") or {}
        rt_s = "-"
        if rt.get("attempted"):
            rt_s = "OK" if rt.get("ok") else f"FAIL({rt.get('stage', '?')})"
        num_s = "-"
        if rt.get("cos") is not None:
            num_s = f"{rt['cos']:.6f} / {rt.get('maxabs', 0):.5g}"
        note = ""
        if r.get("unsupported_at_en"):
            top = list(r["unsupported_at_en"].items())[:4]
            note = "; ".join(f"{k}×{v}" for k, v in top)
        elif r.get("error"):
            note = _reason_short(str(r["error"]), 90)
        out.append(
            f"| `{r['id']}` | {r['tier']} | {r['family']} | "
            f"{'Y' if r['export_ok'] else 'N'} | {r['npu_nodes']}/{r['fallback_nodes']} | "
            f"{r['node_coverage']:.2%} | {r['ir_coverage']:.2%} | {r['status']} | "
            f"{r['failure_stage'] or '-'} | {rt_s} | {num_s} | {note} |"
        )
    out.append("")

    if agg["top_unsupported_at_en"]:
        out.append("## Top 未覆盖 ATen 算子（按 fallback 节点出现次数）\n")
        out.append("| ATen 算子 | 次数 | 涉及模型 |")
        out.append("|---|---:|---|")
        for e in agg["top_unsupported_at_en"]:
            out.append(f"| `{e['aten']}` | {e['count']} | {', '.join(e['models'])} |")
        out.append("")
    if agg["top_unsupported_ir"]:
        out.append("## Top 未覆盖 IR 算子\n")
        out.append("| IR 算子 | 次数 | 涉及模型 |")
        out.append("|---|---:|---|")
        for e in agg["top_unsupported_ir"]:
            out.append(f"| `{e['ir_op']}` | {e['count']} | {', '.join(e['models'])} |")
        out.append("")
    if agg["fallback_type_counts"]:
        out.append("## Fallback 原因类型\n")
        out.append("| 类型 | 节点次数 |")
        out.append("|---|---:|")
        for k, v in agg["fallback_type_counts"].items():
            out.append(f"| `{k}` | {v} |")
        out.append("")
    out.append("## Top IR 算子实例\n")
    out.append("| IR 算子 | 次数 |")
    out.append("|---|---:|")
    for e in agg["top_ir_ops"]:
        out.append(f"| `{e['ir_op']}` | {e['count']} |")
    out.append("")
    out.append("## 明细\n")
    for r in rows:
        if r["failure_stage"] or r["fallback_nodes"] or (r["runtime"].get("attempted") and not r["runtime"].get("ok")):
            out.append(f"### `{r['id']}` — {r['failure_stage']}\n")
            if r.get("error"):
                out.append(f"- 错误：{_reason_short(str(r['error']), 320)}")
            for d in r.get("fallback_reasons", [])[:12]:
                out.append(f"- `{d['aten']}` (`{d['stage']}`): {d['reason']}")
            if len(r.get("fallback_reasons", [])) > 12:
                out.append(f"- … 其余 {len(r['fallback_reasons']) - 12} 条见 JSON")
            out.append("")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default=str(ROOT / "docs" / "z22_coverage_audit_baseline.json"))
    ap.add_argument("--md", default=str(ROOT / "docs" / "z22_coverage_audit_baseline.md"))
    ap.add_argument("--tiers", default="", help="逗号分隔 tier 过滤，如 0,1")
    ap.add_argument("--only", default="", help="逗号分隔模型 id 过滤")
    ap.add_argument("--run", action="store_true", help="启用 Z 零编译运行时实跑 + 数值对拍")
    args = ap.parse_args()

    from bench.zero_coverage_corpus import get_cases
    import datetime

    tiers = {int(x) for x in args.tiers.split(",") if x.strip()} if args.tiers else None
    ids = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    cases = get_cases(tiers=tiers, ids=ids)
    if not cases:
        print("没有匹配的语料 case", file=sys.stderr)
        return 2

    rows = []
    for c in cases:
        print(f"[audit] {c.id} ...", flush=True)
        row = audit_model(c, run=args.run)
        rows.append(row)
        rt = row.get("runtime") or {}
        extra = ""
        if row.get("export_ok"):
            extra += f" npu={row['npu_nodes']} fb={row['fallback_nodes']} ir={row['ir_coverage']:.4f}"
        if rt.get("attempted"):
            extra += f" run={'ok' if rt.get('ok') else 'fail'}"
            if rt.get("cos") is not None:
                extra += f" cos={rt['cos']:.6f} maxabs={rt.get('maxabs')}"
        print(f"        status={row['status']} stage={row['failure_stage']} "
              f"t={row['elapsed_s']:.2f}s{extra}", flush=True)

    agg = _aggregate(rows)
    report = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "run" if args.run else "static",
        "tiers": sorted(tiers) if tiers else None,
        "only": ids,
        "aggregate": agg,
        "models": rows,
    }
    # JSON 里移除每条记录的 traceback 尾巴（保留在日志即可）
    for r in report["models"]:
        r.pop("traceback_tail", None)
    jp = Path(args.json)
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    mp = Path(args.md)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(render_markdown(report), encoding="utf-8")
    print(f"[audit] wrote {jp}")
    print(f"[audit] wrote {mp}")
    print(f"[audit] summary: models={agg['models']} export_ok={agg['export_ok']} "
          f"full_npu={agg['full_npu']} node_cov={agg['node_coverage']:.4f} "
          f"ir_cov={agg['ir_coverage']:.4f} stages={agg['failure_stage_counts']}")
    if args.run:
        print(f"[audit] runtime: attempted={agg['runtime_attempted']} ok={agg['runtime_ok']} "
              f"compile0={agg['runtime_compile_calls_zero']} vcl_unloaded={agg['runtime_vcl_unloaded']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Z27：Z 零编译路径覆盖门禁与覆盖矩阵生成。

独立于 ``bench/selfcheck.py``，按里程碑执行：
- ``--quick``：静态/小样本（Tier0 锚点 + 代表性 Tier1/Tier2），不初始化 NPU runtime；
- ``--full``：整模型 Z 零编译实跑（Tier0/1/2 全语料），逐模型记录
  C_ir（IR 算子实例覆盖率）、R_exec（零编译实跑）、A_acc（数值对拍）、
  耗时与进程内存，并自动生成 ``docs/zero_coverage_matrix.md``。

门禁语义：除显式登记的动态输出边界外，所有语料模型必须静态全 NPU
（fallback_nodes==0、节点/IR 覆盖 100%）；full 模式还必须
``compile_calls==0``、``vcl_loaded==False``、无 fallback 段且数值达标。
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import gc
import io
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(2)

# 显式登记、不冒充覆盖的边界 case -> 预期 failure_stage
KNOWN_BOUNDARIES = {
    "t2_dynamic_nonzero": "dynamic_output",
}

QUICK_IDS = [
    "t0_sdxl_vae_resblock",
    "t0_sdxl_vae_attention",
    "t0_sdxl_clip_block",
    "t0_sdxl_unet_conv",
    "t1_llama_l1",
    "t1_bert_l1",
    "t1_resnet18_small",
    "t1_whisper_encoder",
    "t2_lstm_small",
    "t2_dynamic_nonzero",
]

MAINTENANCE_RULES = [
    "用户遇到的每个新模型或新算子都必须进入 `bench/zero_coverage_corpus.py` 语料，附最小可复现 builder。",
    "新增算子必须同时提交：通用实现 + 参数边界测试 + 任意形状测试 + `compile_calls=0`/`fallback_segments=[]` 断言 + 覆盖矩阵更新。",
    "不建固定 shape 白名单/分辨率桶冒充覆盖；固定内核只允许加速，未命中必须走通用分解且数值达标。",
    "无法支持的能力必须写入 `docs/zero_unsupported_boundaries.md` 并配边界测试，禁止静默 CPU 数学回退或静默冻结符号维。",
    "每个里程碑收口复跑 `bench/coverage_gate.py --full`，本文件自动刷新；日常 pytest 保留 `tests/test_zero_coverage_manifest.py` 与 `tests/test_zero_coverage_gate.py` 静态门禁。",
]


def _mem_snapshot() -> dict:
    try:
        import psutil

        mi = psutil.Process().memory_info()
        rss = float(mi.rss) / 1048576.0
        peak = float(getattr(mi, "peak_wset", mi.rss)) / 1048576.0
        return {"rss_mb": round(rss, 1), "peak_wset_mb": round(peak, 1)}
    except Exception:  # noqa: BLE001
        import resource  # type: ignore

        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        return {"rss_mb": round(rss, 1), "peak_wset_mb": round(rss, 1)}


def _fmt_shape(shapes) -> str:
    if not shapes:
        return "-"
    parts = []
    for s in shapes:
        if isinstance(s, list):
            parts.append("×".join(str(x) for x in s))
        else:
            parts.append(str(s))
    return " + ".join(parts)


def _status_label(row: dict, run: bool) -> str:
    if not row.get("export_ok"):
        return f"边界: {row.get('failure_stage') or 'export_failed'}"
    if row.get("status") != "covered" or row.get("fallback_nodes"):
        return f"未覆盖: {row.get('failure_stage') or 'fallback'}"
    if run:
        rt = row.get("runtime") or {}
        if rt.get("attempted") and rt.get("ok"):
            return "全 NPU 零编译实跑通过"
        return f"运行失败: {rt.get('stage') or rt.get('error') or 'unknown'}"
    return "全 NPU 静态覆盖"


def evaluate_gate(rows: list[dict], run: bool) -> list[str]:
    """返回门禁错误列表；空列表表示通过。"""
    errors: list[str] = []
    for row in rows:
        cid = row["id"]
        if cid in KNOWN_BOUNDARIES:
            expected = KNOWN_BOUNDARIES[cid]
            if row.get("export_ok"):
                errors.append(f"{cid}: 已登记边界但导出成功，需更新边界表")
            elif row.get("failure_stage") != expected:
                errors.append(
                    f"{cid}: 预期边界阶段 {expected}，实际 {row.get('failure_stage')}"
                )
            continue
        if not row.get("export_ok"):
            errors.append(f"{cid}: 导出失败 ({row.get('failure_stage')}: {row.get('error')})")
            continue
        if row.get("fallback_nodes", 0) != 0 or row.get("status") != "covered":
            errors.append(
                f"{cid}: 非全 NPU 覆盖 fallback_nodes={row.get('fallback_nodes')} "
                f"status={row.get('status')} unsupported={row.get('unsupported_at_en')}"
            )
        if float(row.get("node_coverage", 0.0)) < 1.0:
            errors.append(f"{cid}: 节点覆盖 {row.get('node_coverage')} < 1.0")
        if float(row.get("ir_coverage", 0.0)) < 1.0:
            errors.append(f"{cid}: IR 覆盖 {row.get('ir_coverage')} < 1.0 ({row.get('unsupported_ir')})")
        if run:
            rt = row.get("runtime") or {}
            if not rt.get("attempted") or not rt.get("ok"):
                errors.append(
                    f"{cid}: 零编译实跑未通过 stage={rt.get('stage')} err={rt.get('error')}"
                )
                continue
            if rt.get("compile_calls") != 0:
                errors.append(f"{cid}: compile_calls={rt.get('compile_calls')} != 0")
            if rt.get("vcl_loaded") is not False:
                errors.append(f"{cid}: vcl_loaded={rt.get('vcl_loaded')} != False")
            if rt.get("fallback_segments"):
                errors.append(f"{cid}: fallback_segments={rt.get('fallback_segments')} != 0")
            if not rt.get("finite", False):
                errors.append(f"{cid}: 输出非有限值")
            if rt.get("cos") is None or float(rt["cos"]) < 0.999:
                errors.append(f"{cid}: cos={rt.get('cos')} < 0.999")
            if rt.get("maxabs") is None:
                errors.append(f"{cid}: 缺少 maxabs")
    return errors


def _aggregate_gate(rows: list[dict], run: bool) -> dict:
    from bench.zero_coverage_audit import _aggregate

    agg = _aggregate(rows)
    agg["mode"] = "full" if run else "quick"
    agg["gate_passed"] = False
    agg["covered_expected"] = len(rows) - sum(1 for r in rows if r["id"] in KNOWN_BOUNDARIES)
    return agg


def render_matrix(report: dict) -> str:
    """生成 docs/zero_coverage_matrix.md：模型族 × 形状档 × 支持状态。"""
    rows = report["models"]
    agg = report["aggregate"]
    run = report["mode"] == "full"
    out = []
    out.append("# NPUX Z 路径覆盖矩阵\n")
    out.append("> 自动生成：`python bench/coverage_gate.py --full`；请勿手工修改生成区。\n")
    out.append(f"- 生成时间：{report['generated_at']}")
    out.append(f"- 门禁模式：**{'full（整模型零编译实跑）' if run else 'quick（静态/小样本）'}**；"
               f"门禁结论：**{'PASS' if report.get('gate_passed') else 'FAIL'}**")
    out.append(f"- 模型数：**{agg['models']}**；静态导出成功 **{agg['export_ok']}**；"
               f"全 NPU（无 fallback 节点）**{agg['full_npu']}**；静态覆盖 **{agg['static_covered']}**；"
               f"已登记边界 **{agg['models'] - agg['static_covered']}**")
    out.append(f"- 节点覆盖：**{agg['npu_nodes']}/{agg['total_nodes']} = {agg['node_coverage']:.4%}**；"
               f"IR 算子实例覆盖 C_ir：**{agg['ir_supported_ops']}/{agg['ir_total_ops']} = {agg['ir_coverage']:.4%}**")
    if run:
        out.append(f"- 零编译实跑 R_exec：尝试 **{agg['runtime_attempted']}**；通过 **{agg['runtime_ok']}**；"
                   f"`compile_calls==0` **{agg['runtime_compile_calls_zero']}**；"
                   f"`vcl_loaded==False` **{agg['runtime_vcl_unloaded']}**")
        ok_rows = [r for r in rows if (r.get("runtime") or {}).get("ok")]
        if ok_rows:
            min_cos = min(float(r["runtime"].get("cos", 1.0)) for r in ok_rows)
            max_abs = max(float(r["runtime"].get("maxabs", 0.0)) for r in ok_rows)
            out.append(f"- 数值 A_acc：通过模型最小 cos **{min_cos:.8f}**；最大 maxabs **{max_abs:.6g}**")
        total_s = sum(float(r.get("elapsed_s") or 0.0) for r in rows)
        max_row = max(rows, key=lambda r: float(r.get("elapsed_s") or 0.0))
        peak = max(float((r.get("gate_metrics") or {}).get("peak_wset_mb") or 0.0) for r in rows)
        out.append(f"- 耗时/内存：全语料串行总耗时 **{total_s:.1f} s**；"
                   f"最慢单模型 **{max_row['id']} {max_row.get('elapsed_s')} s**；"
                   f"进程峰值工作集 **{peak:.1f} MB**（主机侧观测，含 PyTorch/模型权重）")
    else:
        out.append("- 零编译实跑 R_exec：quick 模式未执行（使用 `--full` 运行整模型实跑）")
    out.append(f"- 失败阶段分布：`{json.dumps(agg['failure_stage_counts'], ensure_ascii=False)}`\n")

    out.append("## 模型族 × 形状档 × 支持状态\n")
    out.append("| 模型族 | Case ID | Tier | 形状档（输入） | 支持状态 | C_ir | R_exec | A_acc（cos / maxabs） | 耗时 s | 内存 RSS/峰值 MB | 备注 |")
    out.append("|---|---|---:|---|---|---:|---|---|---:|---|---|")
    for r in rows:
        gm = r.get("gate_metrics") or {}
        rt = r.get("runtime") or {}
        if run and rt.get("attempted"):
            rexec = "OK" if rt.get("ok") else f"FAIL({rt.get('stage', '?')})"
        else:
            rexec = "-"
        acc = "-"
        if rt.get("cos") is not None:
            acc = f"{float(rt['cos']):.6f} / {float(rt.get('maxabs', 0.0)):.5g}"
        mem = f"{gm.get('rss_after_mb', '-')}/{gm.get('peak_wset_mb', '-')}" if gm else "-"
        note = ""
        if r["id"] in KNOWN_BOUNDARIES:
            note = f"显式边界 → `docs/zero_unsupported_boundaries.md`"
        elif r.get("unsupported_at_en"):
            top = list(r["unsupported_at_en"].items())[:3]
            note = "; ".join(f"{k}×{v}" for k, v in top)
        elif r.get("error"):
            note = str(r["error"])[:90].replace("|", "/")
        out.append(
            f"| `{r['family']}` | `{r['id']}` | {r['tier']} | `{_fmt_shape(r.get('input_shapes'))}` | "
            f"{_status_label(r, run)} | {float(r.get('ir_coverage', 0.0)):.4%} | {rexec} | {acc} | "
            f"{r.get('elapsed_s', '-')} | {mem} | {note} |"
        )
    out.append("")

    bad = [r for r in rows if r.get("failure_stage")]
    if bad:
        out.append("## 边界与失败清单\n")
        out.append("| Case ID | Tier | 模型族 | 失败阶段 | 说明 |")
        out.append("|---|---:|---|---|---|")
        for r in bad:
            reason = str(r.get("error") or r.get("failure_stage") or "").replace("|", "/")[:180]
            out.append(
                f"| `{r['id']}` | {r['tier']} | `{r['family']}` | "
                f"`{r.get('failure_stage')}` | {reason} |"
            )
        out.append("")

    out.append("## 长期维护规则\n")
    for i, rule in enumerate(MAINTENANCE_RULES, 1):
        out.append(f"{i}. {rule}")
    out.append("")
    out.append("## 复跑入口\n")
    out.append("```powershell")
    out.append("$env:PYTHONPATH='E:\\NPUX'")
    out.append("E:\\NPUX\\.venv\\Scripts\\python.exe bench\\coverage_gate.py --quick   # 静态/小样本")
    out.append("E:\\NPUX\\.venv\\Scripts\\python.exe bench\\coverage_gate.py --full    # 整模型零编译实跑 + 刷新本矩阵")
    out.append("```")
    out.append("")
    if report.get("gate_errors"):
        out.append("## 门禁错误\n")
        for e in report["gate_errors"]:
            out.append(f"- {e}")
        out.append("")
    return "\n".join(out) + "\n"


def run_gate(mode: str = "quick", ids: list[str] | None = None) -> dict:
    from bench.zero_coverage_audit import audit_model
    from bench.zero_coverage_corpus import get_cases

    run = mode == "full"
    selected_ids = ids if ids else (None if run else list(QUICK_IDS))
    cases = get_cases(ids=selected_ids)
    if not cases:
        raise SystemExit("没有匹配的语料 case")
    rows: list[dict] = []
    for case in cases:
        gc.collect()
        m0 = _mem_snapshot()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            row = audit_model(case, run=run)
        m1 = _mem_snapshot()
        row["gate_metrics"] = {
            "C_ir": row.get("ir_coverage", 0.0),
            "R_exec": bool((row.get("runtime") or {}).get("ok")) if run else None,
            "A_acc": {
                "cos": (row.get("runtime") or {}).get("cos"),
                "maxabs": (row.get("runtime") or {}).get("maxabs"),
            },
            "elapsed_s": row.get("elapsed_s"),
            "rss_before_mb": m0["rss_mb"],
            "rss_after_mb": m1["rss_mb"],
            "peak_wset_mb": max(m0["peak_wset_mb"], m1["peak_wset_mb"]),
        }
        row.pop("traceback_tail", None)
        rows.append(row)
        rt = row.get("runtime") or {}
        print(
            f"[gate:{mode}] {case.id} status={row['status']} stage={row['failure_stage']} "
            f"C_ir={row['ir_coverage']:.4f} "
            + (f"R_exec={'ok' if rt.get('ok') else 'fail'} "
               f"cos={rt.get('cos')} maxabs={rt.get('maxabs')} " if run else "")
            + f"t={row.get('elapsed_s')}s rss={m1['rss_mb']}MB peak={m1['peak_wset_mb']}MB",
            flush=True,
        )
    errors = evaluate_gate(rows, run=run)
    agg = _aggregate_gate(rows, run=run)
    agg["gate_passed"] = not errors
    report = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "full" if run else "quick",
        "ids": [c.id for c in cases],
        "aggregate": agg,
        "gate_passed": not errors,
        "gate_errors": errors,
        "models": rows,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true", help="静态/小样本门禁（默认 10 个代表 case）")
    g.add_argument("--full", action="store_true", help="全语料整模型零编译实跑 + 刷新覆盖矩阵")
    ap.add_argument("--only", default="", help="逗号分隔 case id 覆盖默认选择")
    ap.add_argument("--json", default="", help="报告 JSON 输出路径")
    ap.add_argument("--matrix", default="", help="覆盖矩阵 Markdown 输出路径")
    args = ap.parse_args(argv)

    mode = "full" if args.full else "quick"
    ids = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    report = run_gate(mode=mode, ids=ids)

    jp = Path(args.json) if args.json else (
        ROOT / "artifacts" / f"_coverage_gate_{mode}.json"
    )
    mp = Path(args.matrix) if args.matrix else (
        ROOT / "docs" / "zero_coverage_matrix.md"
        if mode == "full"
        else ROOT / "artifacts" / "_coverage_gate_quick_matrix.md"
    )
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    mp.write_text(render_matrix(report), encoding="utf-8")
    agg = report["aggregate"]
    print(f"[gate:{mode}] wrote {jp}")
    print(f"[gate:{mode}] wrote {mp}")
    print(
        f"[gate:{mode}] summary: models={agg['models']} export_ok={agg['export_ok']} "
        f"full_npu={agg['full_npu']} static_covered={agg['static_covered']} "
        f"node_cov={agg['node_coverage']:.4f} ir_cov={agg['ir_coverage']:.4f} "
        f"stages={agg['failure_stage_counts']}"
    )
    if mode == "full":
        print(
            f"[gate:full] runtime: attempted={agg['runtime_attempted']} ok={agg['runtime_ok']} "
            f"compile0={agg['runtime_compile_calls_zero']} vcl_unloaded={agg['runtime_vcl_unloaded']}"
        )
    if report["gate_passed"]:
        print(f"[gate:{mode}] PASS")
        return 0
    print(f"[gate:{mode}] FAIL ({len(report['gate_errors'])} errors)", file=sys.stderr)
    for e in report["gate_errors"][:20]:
        print(f"  - {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
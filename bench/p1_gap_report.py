"""从 p1_corpus.json + p1_oracle.json 生成 docs/coverage_gap.md。

缺口清单必须机器生成，不能手抄——手抄会和数据漂移，最后没人知道哪份是真的。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "bench" / "p1_corpus.json"
ORACLE = ROOT / "bench" / "p1_oracle.json"
OUT = ROOT / "docs" / "coverage_gap.md"

# 按「怎么补」分组，人工维护的只有这个分类意图，数字全部来自 json
GROUPS = {
    "A. 直通即中（已支持）": [],
    "B. 层名词汇不对：改发 OV IR 层名即可": [
        "LeakyRelu", "Selu", "HardSigmoid", "HardSwish", "Softplus", "Softsign",
        "AveragePool", "ReduceProd", "LogSoftmax", "Ceil", "Round", "Reciprocal",
    ],
    "C. 需要分解配方（折成已有层）": [
        "BatchNormalization", "InstanceNormalization", "GroupNormalization", "LRN",
        "DepthToSpace", "SpaceToDepth", "ArgMax", "ArgMin", "Split", "Expand", "Pad",
        "GatherElements", "ScatterND", "NonZero", "CumSum", "Range", "ConstantOfShape",
        "Size", "Trilu", "Where", "Resize", "QuantizeLinear", "DequantizeLinear",
    ],
    "D. 需要专门导出器（多输出/非常规语义）": [
        "TopK", "NonMaxSuppression", "LSTM", "GRU", "RoiAlign", "ConvTranspose",
    ],
    "E. NPU 侧真不支持（神谕也不认）": ["GridSample"],
}


def main():
    corpus = json.load(open(CORPUS, encoding="utf-8"))
    oracle = json.load(open(ORACLE, encoding="utf-8"))
    cases, orows = corpus["cases"], oracle["cases"]

    sup = [k for k, v in cases.items() if v["class"] == "supported"]
    blocked = [k for k, v in cases.items() if v["class"] != "supported"]
    ov_ok = [k for k, v in orows.items() if v.get("ov_npu") == "ok"]
    hard = [k for k, v in orows.items() if v.get("ov_npu") == "blocked"]

    lines = [
        "# 算子覆盖缺口（自动生成，勿手改）",
        "",
        f"生成时间：{datetime.now():%Y-%m-%d %H:%M}　·　生成脚本：`bench/p1_gap_report.py`",
        "",
        "## 口径",
        "",
        "分母 = `bench/p1_corpus.py` 造的 62 个「在野算子」最小模型（CV/NLP/音频推理里",
        "真会遇到的算子，每个模型先用 `onnx.reference` 验证合法并取数值真值）。",
        "分子 = 前端能导出 **且** NPU 编译器认层名 **且** NPU 实跑 cos 达标。",
        "",
        "这不是「五个适配过的模型」那套 100% 自我安慰口径，而是用户第一次拿陌生模型",
        "跑 `nf coverage` 时会看到的数。",
        "",
        "## 当前数字",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 我们支持 | **{len(sup)} / {len(cases)} = {len(sup)/len(cases):.1%}** |",
        f"| OV NPU 神谕支持 | {len(ov_ok)} / {len(cases)} = {len(ov_ok)/len(cases):.1%} |",
        f"| 我们的债（神谕 ok 但我们不支持） | {len([k for k in blocked if k in ov_ok])} |",
        f"| NPU 侧硬限制 | {len(hard)}（{', '.join(sorted(hard))}） |",
        "",
        "## 结论",
        "",
        "- 缺口几乎全在**前端词汇**，不是 NPU 能力。vpux 认的是 OpenVINO IR 层名",
        "  （`Interpolate` / `VariadicSplit` / `Multiply` / `PRelu`…），把 ONNX 算子名",
        "  直接发出去会被编译器点名 `Opset opset1 doesn't contain the operation with type: X`。",
        "- 因此补法不是「写 43 个导出器」，而是照 OV 的转换配方发 IR 层 + 必要的分解。",
        "",
        "## 分组清单",
        "",
    ]

    for title, names in GROUPS.items():
        if title.startswith("A."):
            names = sup
        rows = [n for n in names if n in cases]
        if not rows:
            continue
        lines.append(f"### {title}（{len(rows)}）")
        lines.append("")
        lines.append("| 算子 | 我们 | 神谕 | cos | 备注 |")
        lines.append("|---|---|---|---|---|")
        for n in sorted(rows):
            v, o = cases.get(n, {}), orows.get(n, {})
            cos = v.get("cos")
            cos_s = f"{cos}" if isinstance(cos, (int, float)) else "—"
            note = v.get("detail") or ""
            if isinstance(note, dict):
                note = ",".join(f"{k}×{x}" for k, x in note.items())
            note = str(note)[:48]
            lines.append(f"| {n} | {v.get('class')} | {o.get('ov_npu')} | {cos_s} | {note} |")
        lines.append("")

    # 未归类的（防止分类表漏掉新算子）
    known = set(sup)
    for names in GROUPS.values():
        known |= set(names)
    rest = [n for n in cases if n not in known]
    if rest:
        lines.append(f"### 未归类（{len(rest)}）—— 分类表漏了，补进 GROUPS")
        lines.append("")
        lines.append("| 算子 | 我们 | 神谕 | cos |")
        lines.append("|---|---|---|---|")
        for n in sorted(rest):
            v, o = cases.get(n, {}), orows.get(n, {})
            lines.append(f"| {n} | {v.get('class')} | {o.get('ov_npu')} | {v.get('cos', '—')} |")
        lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"写出 {OUT}（{len(lines)} 行）")


if __name__ == "__main__":
    main()

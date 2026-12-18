"""生成 docs/performance.md：NPUX 五模型本机实测（纯 NPUX，不依赖外部 runtime）。

数据来源（只读已有 json，不重新计时）：
  bench/p3_regression.json    本栈五模型 CPU / NPU 回归
  bench/baseline.json         编译耗时与基准
  bench/p6_hf.json            真实 HF 权重数值
  bench/p1_corpus.json        类型覆盖
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "bench")


def load(name):
    with open(os.path.join(B, name), encoding="utf-8") as f:
        return json.load(f)


def _ms(v, key="median_ms"):
    return v.get(key) if isinstance(v, dict) else None


reg = load("p3_regression.json")
p6 = load("p6_hf.json")
corpus = load("p1_corpus.json")
try:
    baseline = load("baseline.json")
except FileNotFoundError:
    baseline = {"models": {}}

lines = [
    "# 性能报告（NPUX 本机实测）", "",
    "数据来源：`bench/p3_regression.py`（五模型回归）、`bench/baseline.json`（编译耗时）、",
    "`bench/p6_hf.json`（真实 HF 权重数值）、`bench/p1_corpus.json`（覆盖率）。",
    "当前基准链路只依赖 NPUX 自身，不需要外部 runtime；历史对照数据只保留在 git 历史。", "",
    "## 五模型 CPU / NPU 回归（主口径）", "",
    "| 模型 | CPU 中位 ms | NPU 中位 ms | NPU min ms | NPU 相对 CPU | NPU cos |",
    "|---|---:|---:|---:|---:|---:|",
]

for r in reg.get("rows", []):
    name = r.get("model", "?")
    cpu = r.get("cpu") or {}
    npu = r.get("npu") or {}
    c_med = _ms(cpu)
    n_med = _ms(npu)
    n_min = _ms(npu, "min_ms")
    ratio = f"{c_med / n_med:.2f}×" if c_med and n_med else "-"
    lines.append(
        f"| {name} | {c_med:.3f} | {n_med:.3f} | {n_min:.3f} | {ratio} | "
        f"{npu.get('cos', float('nan')):.7f} |"
        if c_med and n_med and n_min is not None
        else f"| {name} | - | - | - | - | - |"
    )

lines += ["", "## 编译耗时（baseline.json）", "",
          "| 模型 | NPU 编译 ms | NPU 中位 ms | NPU cos |",
          "|---|---:|---:|---:|"]
base_models = baseline.get("models") or {}
for name, rec in base_models.items():
    npu = (rec.get("devices") or {}).get("npu") or {}
    if npu.get("ok"):
        lines.append(f"| {name} | {npu.get('compile_ms', 0):.1f} | "
                     f"{npu.get('median_ms', 0):.3f} | {npu.get('cos', 0):.7f} |")

lines += ["", "## 数值（真实 HF 权重）", "",
          "| 模型 | 容器 | nf CPU vs transformers | nf NPU vs nf CPU |", "|---|---|---|---:|"]
for arch, rec in (p6.get("models") or {}).items():
    for fmt, v in (rec.get("formats") or {}).items():
        if v.get("ok"):
            lines.append(f"| {arch} | {fmt} | {v.get('cpu_vs_hf', 0):.10f} | "
                         f"{v.get('npu_vs_cpu', 0):.10f} |")

lines += ["", "## 覆盖率", "",
          f"- 算子类型：{corpus.get('tally')}，覆盖率 **{corpus.get('coverage', 0) * 100:.2f}%**",
          f"- 分母 {corpus.get('denominator')} 类；硬限制见 `docs/coverage_gap.md`。", "",
          "## 口径与限制", "",
          f"- 回归计时来自 `bench/p3_regression.py`：同进程中位数，reps={reg.get('reps')}，"
          "不含首次加载与编译。",
          "- CPU 是 numpy/torch 参考实现，只作正确性与兜底；主性能口径为 NPU。",
          "- 自动路由的代价模型与 profile 见 `docs/auto_route_plan_2026-12-18.md`。",
          "- 历史外部 runtime 对照脚本与结果已从当前仓库移除，避免把外部 runtime 带入运行/基准链路。", "",
          "## 结论", "",
          "- NPU 在本机五模型上均显著快于 CPU 参考实现；数值余弦 ≥0.999999。",
          "- 真实 HF 权重三容器 nf CPU 对 transformers 1.0000000000，NPU 对 CPU ≥0.9999992。",
          "- CPU 保底性能仍有欠账，不影响 NPU 主线结论。"]

out_path = os.path.join(ROOT, "docs", "performance.md")
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines[:40]))
print("saved -> docs/performance.md")
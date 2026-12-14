"""生成 docs/performance.md：五模型 NPU 同轮对战 + CPU/GPU 参考。

数据来源（只读已有 json，不重新计时）：
  bench/p7_duel.json          NPU 同轮 A/B（主口径：同进程、打乱顺序、50 轮、中位数）
  bench/p3_regression.json    本栈回归（CPU / 历史 NPU）
  bench/s0_baseline_ov.json   OpenVINO 跨日基线（只作历史对照）
  bench/p6_hf.json            真实 HF 权重数值
  bench/p1_corpus.json        类型覆盖
"""
import json
import os

ROOT = r"E:\Intel NPU推理后端自建"
B = os.path.join(ROOT, "bench")
MAP = {"resnet18": "resnet18", "mobilenetv2": "mobilenetv2", "bert-base": "bert-base",
       "whisper-tiny-encoder": "whisper-tiny", "qwen2.5-0.5b-prefill": "qwen2.5-0.5b"}


def load(name):
    return json.load(open(os.path.join(B, name), encoding="utf-8"))


duel = load("p7_duel.json")
reg = load("p3_regression.json")
ov = load("s0_baseline_ov.json")["models"]
p6 = load("p6_hf.json")
corpus = load("p1_corpus.json")

lines = ["# 性能报告（本机实测）", "",
         "主口径换成 **同轮对战**：`bench/p7_duel.json`，同一进程内 NPUForge 与 OpenVINO NPU",
         f"交错执行、每轮打乱顺序、{duel.get('reps')} 轮取中位数。跨日期的历史数字只作量级对照。",
         "", "## NPU 同轮对战（主口径）", "",
         "| 模型 | OV NPU 中位 ms | 本栈标准 API ms | 标准 API vs OV | 零拷贝 API ms | 零拷贝 vs OV |",
         "|---|---:|---:|---:|---:|---:|"]
tot_ov = tot_std = tot_noc = 0.0
for name, e in duel["models"].items():
    r = e["results"]
    ovm = r["ov_npu"]["median_ms"]
    std = r["ours_f32"]["median_ms"]
    noc = r["ours_f32_nocopy"]["median_ms"]
    tot_ov += ovm
    tot_std += std
    tot_noc += noc
    lines.append(f"| {name} | {ovm:.3f} | {std:.3f} | {ovm / std:.3f}× | {noc:.3f} | {ovm / noc:.3f}× |")
lines.append(f"| **合计** | **{tot_ov:.2f}** | **{tot_std:.2f}** | **{tot_ov / tot_std:.3f}×** | "
             f"**{tot_noc:.2f}** | **{tot_ov / tot_noc:.3f}×** |")

lines += ["", "标准 API = `Model.run(feeds)`，返回独立输出数组；零拷贝 API = `run(feeds, copy_output=False)`，",
          "返回 NPU IO 槽位视图（下一次 run 前有效），与 OpenVINO 返回 host tensor 的语义对齐。", "",
          "结论：**标准 API 五模型中 4 个超过 OV（1.006–1.074×），bert 0.999× 为持平；",
          "零拷贝 API 五个全部超过（1.007–1.075×）**。收益主要来自两处执行链改造：",
          "命令列表录一次重复提交（省每轮 create/append/close）与输入直接赋值（省 f32 临时数组）。",
          "大模型（bert/whisper/qwen）是纯算力受限，与 OV 用同一 vpux 编译器，差距在 ±1% 内。", "",
          "## 历史跨日对照（非严格 A/B，仅看量级）", "",
          "| 模型 | 本栈 NPU min ms | OV NPU min ms（跨日） | 比值 |",
          "|---|---:|---:|---:|"]
for r in reg["rows"]:
    name = r["model"]
    o = ov.get(MAP[name], {}).get("devices", {}).get("NPU", {})
    if "npu" in r and r["npu"].get("min_ms") and o.get("min_ms"):
        lines.append(f"| {name} | {r['npu']['min_ms']:.2f} | {o['min_ms']:.2f} | "
                     f"{o['min_ms'] / r['npu']['min_ms']:.2f}× |")

lines += ["", "## CPU（参考实现，不进性能红线）", "",
          "| 模型 | 本栈 min ms | OpenVINO CPU min ms | 达到 OV |", "|---|---:|---:|---:|"]
for r in reg["rows"]:
    name = r["model"]
    o = ov.get(MAP[name], {}).get("devices", {}).get("CPU", {})
    if "cpu" in r and "min_ms" in r["cpu"] and o.get("min_ms"):
        lines.append(f"| {name} | {r['cpu']['min_ms']:.2f} | {o['min_ms']:.2f} | "
                     f"{o['min_ms'] / r['cpu']['min_ms'] * 100:.1f}% |")

base = load("baseline.json")["models"]
lines += ["", "## GPU（OpenVINO GPU plugin 封装，实验支线）", "",
          "| 模型 | 本栈 min ms | OpenVINO GPU min ms | 达到 OV |", "|---|---:|---:|---:|"]
for m, rec in base.items():
    ovg = ov.get(MAP.get(m), {}).get("devices", {}).get("GPU")
    ours = rec.get("devices", {}).get("gpu", {}).get("min_ms")
    if ovg and ours:
        lines.append(f"| {m} | {ours:.2f} | {ovg['min_ms']:.2f} | {ovg['min_ms'] / ours * 100:.1f}% |")

lines += ["", "## 数值（真实 HF 权重）", "",
          "| 模型 | 容器 | nf CPU vs transformers | nf NPU vs nf CPU |", "|---|---|---|---:|"]
for arch, rec in p6["models"].items():
    for fmt, v in rec["formats"].items():
        if v.get("ok"):
            lines.append(f"| {arch} | {fmt} | {v['cpu_vs_hf']:.10f} | {v['npu_vs_cpu']:.10f} |")

lines += ["", "## 覆盖率", "",
          f"- 算子类型：{corpus['tally']}，覆盖率 **{corpus['coverage'] * 100:.2f}%**",
          f"- 分母 {corpus['denominator']} 类；硬限制见 `docs/coverage_gap.md`。", "",
          "## 口径与限制", "",
          "- NPU 主数字来自 `bench/p7_duel.py`：同进程、同轮打乱顺序、50 轮、中位数，",
          "  OV 与我们都喂 float32（OV API 原样），我们的标准 API 内部转 f16。",
          "- 零拷贝输出把「读输出」的代价留给调用方，适合紧接着消费结果的流水线；",
          "  需要跨轮保留输出时用标准 API。",
          "- CPU 是 numpy/torch 参考实现，只有 OV CPU 的 14–49%；生产保底需接 OV CPU plugin。",
          "- GPU 行为 OV plugin 封装，不是自研内核；`gpu_cl` 仍冻结为 opt-in。", "",
          "## 结论", "",
          "- **NPU 主线完成超越**：同轮五模型标准 API 4/5 快于 OV、bert 持平；零拷贝 API 5/5 快于 OV，",
          f"  套件合计 {tot_ov / tot_std:.2f}×（标准）/{tot_ov / tot_noc:.2f}×（零拷贝）。",
          "- 小模型（resnet/mobilenet）优势 6–7%，来自执行链开销压缩；大模型是同一编译器下的算力持平。",
          "- 数值：真实 HF 权重三容器 nf CPU 对 transformers 1.0000000000，NPU 对 CPU ≥0.9999992。",
          "- CPU 保底性能仍是欠账，不影响 NPU 主线结论。"]

open(os.path.join(ROOT, "docs", "performance.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines[:40]))
print("saved -> docs/performance.md")

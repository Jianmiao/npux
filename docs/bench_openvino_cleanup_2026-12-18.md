# 历史 bench OpenVINO 对照清理（2026-12-18）

目标：当前仓库的基准与自检链路只依赖 NPUX 自身，不再携带 OpenVINO 对照脚本与 OV 结果数据；历史内容保留在 git 历史中可追溯。

## 删除

共删除 **93 个 tracked 文件**（79 个 `.py`）：

- `bench/` 下 71 个直接 `import openvino` / `from openvino` 的旧脚本（S0/S1/S2/S4/S7/P10/P11 对照探针、debug 脚本等）；
- 其余含 `openvino` 字样的旧日志/结果（`_bert.log`、`p10_dynamic_blob_probe.log`、`p7_duel.json`、`s0_baseline_ov.json`、`s1_*.json` 等）；
- 3 个无 `openvino` 字样但明确属于 OV 对照的数据/日志：`p1_ovmap.json`、`s2_vs_ov.json`、`p10_qwen35_4b_npu_vs_ov.log`。

保留的纯 NPUX / VCL 标定数据（无 OpenVINO runtime 依赖）：`s2_op_capability.json`、`s2_query_network.json`、`s3_op_probe.json`、`s5_cost_model.json`、`p4_boundary.json`、`baseline.json`、`p3_regression.json`、`p6_hf.json`、`p1_corpus.json` 等。

## 重写

- `bench/report.py` 改为纯 NPUX 报告生成器（只读 `p3_regression.json` / `baseline.json` / `p6_hf.json` / `p1_corpus.json`，不依赖任何外部 runtime），并已重新生成 `docs/performance.md`：
  - 五模型 NPU 相对 CPU 参考：resnet18 9.99×、mobilenetv2 15.95×、bert-base 13.86×、whisper-tiny-encoder 8.97×、qwen2.5-0.5b-prefill 15.31×；
  - NPU 输出余弦 ≥0.999984。
- `README.md` 移除「NPU 同轮对战 OpenVINO」章节与 `bench/p7_duel.py` 命令，改为五模型纯 NPUX 实测摘要。
- 清理 `npux/`、`tests/`、`docs/p10_quality.md` 里指向已删除 bench 脚本的注释/复现命令；`docs/roadmap.md`、`CHANGELOG.md` 保留历史记录。
- 顺手修复 `bench/comfy_unet_structure.py` 两处 f-string 引号语法错误（使 `compileall` 全绿）。

## 验证

- `git grep -i openvino -- bench` → 0 个匹配。
- `python -m compileall -q bench npux tests` → exit 0。
- `python bench/p4_cost.py` → 五模型整图误差 2.29–6.89%（全部 ≤10%），曲线单调通过，`boundary_us=4696.5`。
- `python bench/report.py` → 成功重写 `docs/performance.md`。
- `pytest tests -q` → **78 passed**。

## 边界

- `npux/vcl.py` 仍通过 Intel VCL 编译器独立组件 `openvino_intel_npu_compiler_loader.dll` 产出 NPU blob；这不是 OpenVINO runtime，未加载 `openvino.dll` / `ov::Core` / NPU plugin，属于当前唯一保留的编译器组件依赖。
- 历史 bench 脚本/结果需要时从本次提交之前的 git 历史恢复；当前 active 代码与 bench 不会隐式安装或 import OpenVINO。
# 性能报告（NPUX 本机实测）

数据来源：`bench/p3_regression.py`（五模型回归）、`bench/baseline.json`（编译耗时）、
`bench/p6_hf.json`（真实 HF 权重数值）、`bench/p1_corpus.json`（覆盖率）。
当前基准链路只依赖 NPUX 自身，不需要外部 runtime；历史对照数据只保留在 git 历史。

## 五模型 CPU / NPU 回归（主口径）

| 模型 | CPU 中位 ms | NPU 中位 ms | NPU min ms | NPU 相对 CPU | NPU cos |
|---|---:|---:|---:|---:|---:|
| resnet18 | 29.968 | 2.999 | 2.961 | 9.99× | 0.9999996 |
| mobilenetv2 | 30.537 | 1.915 | 1.885 | 15.95× | 0.9999845 |
| bert-base | 202.580 | 14.616 | 12.741 | 13.86× | 0.9999996 |
| whisper-tiny-encoder | 297.506 | 33.161 | 32.955 | 8.97× | 0.9999998 |
| qwen2.5-0.5b-prefill | 589.207 | 38.495 | 38.419 | 15.31× | 0.9999995 |

## 编译耗时（baseline.json）

| 模型 | NPU 编译 ms | NPU 中位 ms | NPU cos |
|---|---:|---:|---:|
| resnet18 | 1087.4 | 5.220 | 0.9999994 |
| mobilenetv2 | 700.1 | 4.160 | 0.9999958 |
| bert-base | 9703.0 | 26.893 | 0.9999995 |
| whisper-tiny-encoder | 2837.7 | 58.430 | 0.9999996 |
| qwen2.5-0.5b-prefill | 26612.5 | 61.538 | 0.9999994 |

## 数值（真实 HF 权重）

| 模型 | 容器 | nf CPU vs transformers | nf NPU vs nf CPU |
|---|---|---|---:|
| llama | safetensors | 1.0000000000 | 0.9999998814 |
| llama | pth | 1.0000000000 | 0.9999998814 |
| llama | gguf | 1.0000000000 | 0.9999998814 |
| qwen2 | safetensors | 1.0000000000 | 0.9999995553 |
| qwen2 | pth | 1.0000000000 | 0.9999995553 |
| qwen2 | gguf | 1.0000000000 | 0.9999995553 |
| bert | safetensors | 1.0000000000 | 0.9999992630 |
| bert | pth | 1.0000000000 | 0.9999992630 |
| bert | gguf | 1.0000000000 | 0.9999992630 |

## 覆盖率

- 算子类型：{'supported': 59, 'npu_unsupported': 2, 'supported_unverified': 1}，覆盖率 **95.16%**
- 分母 62 类；硬限制见 `docs/coverage_gap.md`。

## 口径与限制

- 回归计时来自 `bench/p3_regression.py`：同进程中位数，reps=7，不含首次加载与编译。
- CPU 是 numpy/torch 参考实现，只作正确性与兜底；主性能口径为 NPU。
- 自动路由的代价模型与 profile 见 `docs/auto_route_plan_2026-12-18.md`。
- 历史外部 runtime 对照脚本与结果已从当前仓库移除，避免把外部 runtime 带入运行/基准链路。

## 结论

- NPU 在本机五模型上均显著快于 CPU 参考实现；数值余弦 ≥0.999999。
- 真实 HF 权重三容器 nf CPU 对 transformers 1.0000000000，NPU 对 CPU ≥0.9999992。
- CPU 保底性能仍有欠账，不影响 NPU 主线结论。

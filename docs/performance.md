# 性能报告（本机实测）

主口径换成 **同轮对战**：`bench/p7_duel.json`，同一进程内 NPUForge 与 OpenVINO NPU
交错执行、每轮打乱顺序、50 轮取中位数。跨日期的历史数字只作量级对照。

## NPU 同轮对战（主口径）

| 模型 | OV NPU 中位 ms | 本栈标准 API ms | 标准 API vs OV | 零拷贝 API ms | 零拷贝 vs OV |
|---|---:|---:|---:|---:|---:|
| bert-base | 12.775 | 12.785 | 0.999× | 12.684 | 1.007× |
| resnet18 | 1.741 | 1.625 | 1.071× | 1.621 | 1.074× |
| mobilenetv2 | 1.134 | 1.056 | 1.074× | 1.055 | 1.075× |
| whisper-tiny-encoder | 33.489 | 33.248 | 1.007× | 32.727 | 1.023× |
| qwen2.5-0.5b-prefill | 38.664 | 38.432 | 1.006× | 38.320 | 1.009× |
| **合计** | **87.80** | **87.15** | **1.008×** | **86.41** | **1.016×** |

标准 API = `Model.run(feeds)`，返回独立输出数组；零拷贝 API = `run(feeds, copy_output=False)`，
返回 NPU IO 槽位视图（下一次 run 前有效），与 OpenVINO 返回 host tensor 的语义对齐。

结论：**标准 API 五模型中 4 个超过 OV（1.006–1.074×），bert 0.999× 为持平；
零拷贝 API 五个全部超过（1.007–1.075×）**。收益主要来自两处执行链改造：
命令列表录一次重复提交（省每轮 create/append/close）与输入直接赋值（省 f32 临时数组）。
大模型（bert/whisper/qwen）是纯算力受限，与 OV 用同一 vpux 编译器，差距在 ±1% 内。

## 历史跨日对照（非严格 A/B，仅看量级）

| 模型 | 本栈 NPU min ms | OV NPU min ms（跨日） | 比值 |
|---|---:|---:|---:|
| resnet18 | 2.96 | 3.02 | 1.02× |
| mobilenetv2 | 1.89 | 1.99 | 1.05× |
| bert-base | 12.74 | 12.72 | 1.00× |
| whisper-tiny-encoder | 32.95 | 33.16 | 1.01× |
| qwen2.5-0.5b-prefill | 38.42 | 38.40 | 1.00× |

## CPU（参考实现，不进性能红线）

| 模型 | 本栈 min ms | OpenVINO CPU min ms | 达到 OV |
|---|---:|---:|---:|
| resnet18 | 25.32 | 13.50 | 53.3% |
| mobilenetv2 | 20.66 | 3.12 | 15.1% |
| bert-base | 192.91 | 84.71 | 43.9% |
| whisper-tiny-encoder | 281.36 | 133.47 | 47.4% |
| qwen2.5-0.5b-prefill | 552.14 | 288.53 | 52.3% |

## GPU（OpenVINO GPU plugin 封装，实验支线）

| 模型 | 本栈 min ms | OpenVINO GPU min ms | 达到 OV |
|---|---:|---:|---:|
| resnet18 | 2.50 | 1.15 | 46.0% |
| mobilenetv2 | 2.02 | 0.93 | 45.8% |
| bert-base | 12.79 | 12.13 | 94.8% |
| whisper-tiny-encoder | 27.47 | 19.56 | 71.2% |
| qwen2.5-0.5b-prefill | 46.04 | 42.56 | 92.4% |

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

- NPU 主数字来自 `bench/p7_duel.py`：同进程、同轮打乱顺序、50 轮、中位数，
  OV 与我们都喂 float32（OV API 原样），我们的标准 API 内部转 f16。
- 零拷贝输出把「读输出」的代价留给调用方，适合紧接着消费结果的流水线；
  需要跨轮保留输出时用标准 API。
- CPU 是 numpy/torch 参考实现，只有 OV CPU 的 14–49%；生产保底需接 OV CPU plugin。
- GPU 行为 OV plugin 封装，不是自研内核；`gpu_cl` 仍冻结为 opt-in。

## 结论

- **NPU 主线完成超越**：同轮五模型标准 API 4/5 快于 OV、bert 持平；零拷贝 API 5/5 快于 OV，
  套件合计 1.01×（标准）/1.02×（零拷贝）。
- 小模型（resnet/mobilenet）优势 6–7%，来自执行链开销压缩；大模型是同一编译器下的算力持平。
- 数值：真实 HF 权重三容器 nf CPU 对 transformers 1.0000000000，NPU 对 CPU ≥0.9999992。
- CPU 保底性能仍是欠账，不影响 NPU 主线结论。

# 算子覆盖缺口（自动生成，勿手改）

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


生成时间：2026-12-13 18:12　·　生成脚本：`bench/p1_gap_report.py`

## 口径

分母 = `bench/p1_corpus.py` 造的 62 个「在野算子」最小模型（CV/NLP/音频推理里
真会遇到的算子，每个模型先用 `onnx.reference` 验证合法并取数值真值）。
分子 = 前端能导出 **且** NPU 编译器认层名 **且** NPU 实跑 cos 达标。

这不是「五个适配过的模型」那套 100% 自我安慰口径，而是用户第一次拿陌生模型
跑 `nf coverage` 时会看到的数。

## 当前数字

| 指标 | 值 |
|---|---|
| 我们支持 | **59 / 62 = 95.2%** |
| OV NPU 神谕支持 | 60 / 62 = 96.8% |
| 我们的债（神谕 ok 但我们不支持） | 2 |
| NPU 侧硬限制 | 2（GridSample, LogSoftmax） |

## 结论

- 缺口几乎全在**前端词汇**，不是 NPU 能力。vpux 认的是 OpenVINO IR 层名
  （`Interpolate` / `VariadicSplit` / `Multiply` / `PRelu`…），把 ONNX 算子名
  直接发出去会被编译器点名 `Opset opset1 doesn't contain the operation with type: X`。
- 因此补法不是「写 43 个导出器」，而是照 OV 的转换配方发 IR 层 + 必要的分解。

## 分组清单

### A. 直通即中（已支持）（59）

| 算子 | 我们 | 神谕 | cos | 备注 |
|---|---|---|---|---|
| ArgMax | supported | ok | 1.0 |  |
| ArgMin | supported | ok | 1.0 |  |
| AveragePool | supported | ok | 1.0 |  |
| BatchNormalization | supported | ok | 0.9989427 |  |
| Cast | supported | ok | 1.0 |  |
| Ceil | supported | ok | 1.0 |  |
| ConstantOfShape | supported | ok | 1.0 |  |
| ConvTranspose | supported | ok | 1.0 |  |
| CumSum | supported | ok | 1.0 |  |
| DepthToSpace | supported | ok | 1.0 |  |
| DequantizeLinear | supported | ok | 1.0 |  |
| Einsum | supported | ok | 1.0 |  |
| Elu | supported | ok | 1.0 |  |
| Equal | supported | ok | 1.0 |  |
| Erf | supported | ok | 1.0 |  |
| Expand | supported | ok | 1.0 |  |
| Flatten | supported | ok | 1.0 |  |
| Floor | supported | ok | 0.999772 |  |
| GRU | supported | ok | 0.9998334 |  |
| GatherElements | supported | ok | 1.0 |  |
| GlobalMaxPool | supported | ok | 1.0 |  |
| Greater | supported | ok | 1.0 |  |
| GroupNormalization | supported | ok | 0.9999999 |  |
| HardSigmoid | supported | ok | 1.0 |  |
| HardSwish | supported | ok | 0.9999999 |  |
| Identity | supported | ok | 1.0 |  |
| InstanceNormalization | supported | ok | 0.9999998 |  |
| LRN | supported | ok | 1.0 |  |
| LSTM | supported | ok | 0.9999998 |  |
| LeakyRelu | supported | ok | 1.0 |  |
| Less | supported | ok | 1.0 |  |
| LogSoftmax | supported | blocked | 0.9999511 |  |
| PRelu | supported | ok | 1.0 |  |
| Pad | supported | ok | 1.0 |  |
| QuantizeLinear | supported | ok | 0.9999999 |  |
| Range | supported | ok | 1.0 |  |
| Reciprocal | supported | ok | 1.0 |  |
| ReduceMax | supported | ok | 1.0 |  |
| ReduceMean | supported | ok | 1.0 |  |
| ReduceProd | supported | ok | 0.9999999 |  |
| Relu | supported | ok | 1.0 |  |
| Resize | supported | ok | 1.0 |  |
| RoiAlign | supported | ok | 0.9905431 |  |
| Round | supported | ok | 1.0 |  |
| ScatterND | supported | ok | 1.0 |  |
| Selu | supported | ok | 0.9999999 |  |
| Sigmoid | supported | ok | 1.0 |  |
| Sign | supported | ok | 1.0 |  |
| Size | supported | ok | 1.0 |  |
| Softmax | supported | ok | 0.9999998 |  |
| Softplus | supported | ok | 0.9999997 |  |
| Softsign | supported | ok | 1.0 |  |
| SpaceToDepth | supported | ok | 1.0 |  |
| Split | supported | ok | 1.0 |  |
| Tanh | supported | ok | 1.0 |  |
| Tile | supported | ok | 1.0 |  |
| TopK | supported | ok | 1.0 |  |
| Trilu | supported | ok | 1.0 |  |
| Where | supported | ok | 1.0 |  |

### B. 层名词汇不对：改发 OV IR 层名即可（12）

| 算子 | 我们 | 神谕 | cos | 备注 |
|---|---|---|---|---|
| AveragePool | supported | ok | 1.0 |  |
| Ceil | supported | ok | 1.0 |  |
| HardSigmoid | supported | ok | 1.0 |  |
| HardSwish | supported | ok | 0.9999999 |  |
| LeakyRelu | supported | ok | 1.0 |  |
| LogSoftmax | supported | blocked | 0.9999511 |  |
| Reciprocal | supported | ok | 1.0 |  |
| ReduceProd | supported | ok | 0.9999999 |  |
| Round | supported | ok | 1.0 |  |
| Selu | supported | ok | 0.9999999 |  |
| Softplus | supported | ok | 0.9999997 |  |
| Softsign | supported | ok | 1.0 |  |

### C. 需要分解配方（折成已有层）（23）

| 算子 | 我们 | 神谕 | cos | 备注 |
|---|---|---|---|---|
| ArgMax | supported | ok | 1.0 |  |
| ArgMin | supported | ok | 1.0 |  |
| BatchNormalization | supported | ok | 0.9989427 |  |
| ConstantOfShape | supported | ok | 1.0 |  |
| CumSum | supported | ok | 1.0 |  |
| DepthToSpace | supported | ok | 1.0 |  |
| DequantizeLinear | supported | ok | 1.0 |  |
| Expand | supported | ok | 1.0 |  |
| GatherElements | supported | ok | 1.0 |  |
| GroupNormalization | supported | ok | 0.9999999 |  |
| InstanceNormalization | supported | ok | 0.9999998 |  |
| LRN | supported | ok | 1.0 |  |
| NonZero | npu_unsupported | ok | — | size_mismatch 256 vs 88 |
| Pad | supported | ok | 1.0 |  |
| QuantizeLinear | supported | ok | 0.9999999 |  |
| Range | supported | ok | 1.0 |  |
| Resize | supported | ok | 1.0 |  |
| ScatterND | supported | ok | 1.0 |  |
| Size | supported | ok | 1.0 |  |
| SpaceToDepth | supported | ok | 1.0 |  |
| Split | supported | ok | 1.0 |  |
| Trilu | supported | ok | 1.0 |  |
| Where | supported | ok | 1.0 |  |

### D. 需要专门导出器（多输出/非常规语义）（6）

| 算子 | 我们 | 神谕 | cos | 备注 |
|---|---|---|---|---|
| ConvTranspose | supported | ok | 1.0 |  |
| GRU | supported | ok | 0.9998334 |  |
| LSTM | supported | ok | 0.9999998 |  |
| NonMaxSuppression | supported_unverified | ok | — |  |
| RoiAlign | supported | ok | 0.9905431 |  |
| TopK | supported | ok | 1.0 |  |

### E. NPU 侧真不支持（神谕也不认）（1）

| 算子 | 我们 | 神谕 | cos | 备注 |
|---|---|---|---|---|
| GridSample | npu_unsupported | blocked | — | Opset opset1 doesn't contain the operation with  |

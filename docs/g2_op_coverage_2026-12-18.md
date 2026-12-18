# G2 算子覆盖清单与长尾算子补齐（2026-12-18）

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


## 结论

- CPU 后端算子注册数 **54 → 73**，新增 19 个长尾算子。
- 扫描 4 张模型（2 张真实 ONNX + 2 张合成长尾算子族）：IR 算子种类 39、CPU 支持 39（**缺失 0**），
  节点级 CPU 覆盖 **100%**，4/4 模型 `export_ir` 导出通过。
- 复跑命令：
  - 数值单测：`.venv\Scripts\python.exe -m pytest tests\test_g2_longtail_ops.py -q`（2 passed）
  - 覆盖审计：`.venv\Scripts\python.exe bench\g2_op_coverage.py`（结果落盘 `artifacts/g2/op_coverage.json`）
  - 全量回归：`.venv\Scripts\python.exe -m pytest tests -p no:warnings`（**107 passed**）

## 新增长尾算子（19 个）

- 归约：`ReduceMin`、`ReduceProd`、`ReduceL2`
- 激活/逐元素：`LeakyRelu`、`HardSigmoid`、`HardSwish`、`Softplus`、`Softsign`、`Round`、`Reciprocal`
- 归一化/概率：`LogSoftmax`、`InstanceNormalization`、`LRN`
- 索引/形状/上采样：`ConstantOfShape`、`Trilu`、`ArgMax`、`ArgMin`、`TopK`、`Resize`

## 修复点

- CPU `Resize` 输入识别：`OnnxFrontend` 会剔除 ONNX 空输入名（`roi` 为空），IR 中 Resize 只剩 `X` 与 `scales`/`sizes`，
  不能再按 ONNX 固定下标取。改为遍历 `inputs[1:]` 按向量长度与 dtype（整型→sizes、浮点→scales）识别，并保留旧下标兜底。
  修复前 `Resize(nearest, scales=[1,1,2,2])` 输出 `(1,4,4,4)`，修复后 `(1,4,8,8)` 与 numpy 手算一致。
- IR 导出器补齐 `ReduceMin`、`ReduceL2`（复用 `_emit_reduce_generic`，axes 取第二输入或属性、`keep_dims` 跟 `keepdims`），
  移除重复的 `ReduceProd` 分支。

## 覆盖矩阵

| 模型 | 节点数 | IR 算子种类 | CPU 支持 | CPU 节点覆盖 | NPU IR 导出 |
|---|---:|---:|---:|---:|---|
| mobilenetv2.onnx（真实） | 100 | 6 | 6 | 100.00% | OK |
| bert-base.onnx（真实） | 651 | 14 | 14 | 100.00% | OK |
| synth_cv_longtail（合成） | 10 | 10 | 10 | 100.00% | OK |
| synth_reduce_index（合成） | 12 | 12 | 12 | 100.00% | OK |

- 合成 `synth_cv_longtail` 覆盖：HardSwish / HardSigmoid / LeakyRelu / Softplus / Softsign / Round / Reciprocal /
  InstanceNormalization / LRN / Resize。
- 合成 `synth_reduce_index` 覆盖：ReduceMin / ReduceProd / ReduceL2 / LogSoftmax / ConstantOfShape / Trilu /
  ArgMax / ArgMin / TopK / Gather / Slice / Pad / Split。
- 数值对拍：`tests/test_g2_longtail_ops.py` 用 OnnxFrontend→CpuCompiled 执行 IR，与 numpy 手算结果逐项对比通过。

## 边界与后续

- 本地仓库仅有 `mobilenetv2`、`bert-base` 两张真实 ONNX；计划中列的 whisper / resnet18 / Swin-T 尚未落盘，
  其整图扫描并入 G3（Swin-T shape 链）与 G6（泛化回归矩阵）补齐。
- 24 个合成覆盖只验证「IR 可执行 + 数值正确 + 可导出 IR」，NPU 是否原生支持由 QueryNetwork 决定，
  不支持的算子按既有机制切段/回退 CPU。
- 验收口径「IR 整图可执行算子占比 ≥95%」在现有 4 张模型上为 100%，无缺失算子。
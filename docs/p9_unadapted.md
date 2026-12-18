# P9：未主动适配模型的 NPU 接入

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


**问题**：P7 收口的五个基准模型（resnet18 / mobilenetv2 / bert / whisper / qwen）
都是专门为 NPU 调过的。用户指出的真正痛点是：NPU 只能跑少数适配过的模型，
通用模型（ViT、ConvNeXt、EfficientNet、DeepLab、Swin…）没人替它们做转换就上不了 NPU。

**做法**：不针对任何模型改图、不写专门的 ONNX 变换。用 torchvision 默认导出
（`torch.onnx.export`，opset 17，固定 `1×3×224×224`），直接走
`nf.load(path, device="npu")`。`device="npu"` 是整图严格编译，失败就报错、
不会偷偷回退 CPU，所以能编译成功 = 100% 层在 NPU 上。

## 结果（`bench/p9_wild.py` → `bench/p9_wild.json`，9 个图像模型；`bench/p9_gpt2.py` → `bench/p9_gpt2.json`，1 个文本模型）

| 模型 | ONNX | 总算子 | 折掉 | 编译 | cos | max_abs | 整图 NPU |
|---|---:|---:|---:|---:|---:|---:|---|
| ViT-B/16 | 346.2 MB | 793 | 269 | 1.06 s | 0.9999983 | 0.0040 | ✓ |
| ConvNeXt-T | 114.2 MB | 400 | 108 | 0.32 s | 0.9999995 | 0.0018 | ✓ |
| EfficientNet-B0 | 21.1 MB | 239 | 0 | 0.12 s | 0.9999945 | 0.0040 | ✓ |
| DeepLabV3-ResNet50 | 158.4 MB | 198 | 60 | 0.50 s | 0.9999996 | 0.0060 | ✓ |
| RegNetY-400MF | 17.3 MB | 265 | 48 | 0.12 s | 0.9999999 | 2.8e-5 | ✓ |
| MnasNet-0.5 | 8.9 MB | 99 | 0 | 0.09 s | 0.9999889 | 0.0215 | ✓ |
| ShuffleNetV2-1.0 | 9.1 MB | 315 | 129 | 0.06 s | 1.0000000 | 8e-6 | ✓ |
| DenseNet-121 | 31.9 MB | 617 | 245 | 0.15 s | 0.9999998 | 0.0018 | ✓ |
| Swin-T | 115.3 MB | 3608 | 464 | — | — | — | ✗ |
| GPT-2 small 结构（4 层，seq=32） | 14.8 MB | 179 | 32 | 0.11 s | 0.9999991 | 0.0021 | ✓ |

- **9/10 个通用模型整图编译成功，NPU 层占比 100%，没有 CPU 回退段**；图像
  8/9，文本 1/1。唯一失败的仍是 Swin-T。
- cos 是与同一实例的 torch CPU 输出对比；ViT / ConvNeXt / DeepLab / RegNet /
  ShuffleNet / DenseNet 是随机权重（只验证结构与数值），ViT 额外扰动了全零初始化的
  class_token/head；EfficientNet-B0 / MnasNet-0.5 用官方预训练权重（随机权重 + eval BN
  会把激活压到 1e-13，无法对拍）。GPT-2 用随机初始化的 4 层小模型，输入
  `input_ids` + `attention_mask`，固定 `1×32`，无 past_key_values。
- 编译耗时指 `nf.load(..., device="npu")` 全流程（含 ONNX 解析、折叠、IR 导出、VCL 编译）。

## 为通用模型补的栈能力

1. **ONNX 语义的 Expand**：target 里的 `1` 表示「保留输入维」，输出维取
   `max(input_dim, target_dim)`；旧实现直接 `np.broadcast_to(target)` 会把
   ViT 的 `class_token[1,1,768]` 压成 `[1,1,1]`，VCL 直接拒绝。
2. **静态折叠扩容**：`Equal/Greater/Less/Not/ConstantOfShape/Expand` 进可折叠集合；
   ViT 的 `class_token.expand` 形状链 269 个节点全部折成常量。
3. **折叠深度 8 → 32 轮**：Swin 的形状链比 bert 深，8 轮折不完，Pad 的 pads 还是动态。
4. **不折非有限值**：形状算术里出现 `0` 除时保留运行时算子，避免 inf/NaN 被 Cast 成脏常量。
5. **Concat 容错**：torch legacy exporter 会把 1D/2D 的小 shape 向量混着拼
   （Swin 窗口 pad 链），按元素摊平后沿 0 轴拼，不再直接抛异常。
6. **shape 传播补 Pad/Resize/Slice**：DeepLab 的 ASPP `Interpolate` 输出没有被
   value_info 覆盖，旧流程拿 `[0,0,0,0]` 去推 Concat 直接炸；现在按 Resize 的
   sizes/scales 补算，并识别 torch legacy opset11 的「只有 X+sizes 两个输入」写法。
   Slice 的负步长 + 极负 end（Swin 的 `-9223372036854775807`）先归一化再夹紧，
   不再算出 `2^63` 的假维度。
7. **`Not` → `LogicalNot`**：Swin 注意力 mask 用到；先直通，等 VCL 决定是否支持。
8. **全范围 Slice 改 Reshape**：vpux 会把 `Slice(0:56)+Slice(0:56)` 推成 28，
   IR 里发等价 Reshape（同 shape），绕开 layout 推断 bug；vpux opset1 没有 Identity 层。
9. **int64 图输入在边界对象上下沉 i32**：只改 `dtypes` 表不够，IR 会照
   `Tensor.dtype` 写 i64 端口，VCL 再把 i64 输入降成 f16。GPT-2 的 `input_ids`
   因此被当成 f16，Gather 索引全错（cos 0.54）；现在边界 Tensor 也替换成 i32。
10. **IO 精度按端口分配**：不再把所有输入统一写成整图 f32/f16；i32 输入写 I32，
    输出 logits 仍是 F32。`NpuBackend.compile` 与 coverage 共用同一套规则。
11. **Trilu(bool) 走 Convert→Multiply→Convert**：ONNX 的 `Trilu` 作用在 bool
    全 1 矩阵上仍是 bool，vpux 没有 bool Multiply；先转 f32 乘三角掩码再转回 bool。
12. **常量被直接当输入引用时自动落 Const 层**：`_tref` 兜底 `_const_vals`，
    Trilu 的 input0 是 Constant 的情况不再误报“没有生产者”。

## Swin 为什么没进

已经越过 `2^63` 假维度和 68 GB preflight，现在卡在**stage0 attention 的 shape 链没折干净**：
`Reshape_4` 的目标来自 `Shape→Gather→Unsqueeze→Concat_5`，这条链没有全部变成常量，
输出被记成五个 `-1`；后续 patch merging 带着 `-1` 往下传，到 stage2 已经变成
`(-1,0,0,384)`。VCL 在 ShiftWindow 的 Slice/Concat 上按实际尺寸判 H 不一致，
所以报的是轴/尺寸错位，根因在 shape 链没有闭合，不是算子不支持，也不是数值错。
下一步先把 `Concat_5` 这类 shape 目标折成常量，再让 patch merging 的 `-1` 归一化，
最后补一条 Swin 单测；不要继续在 Concat 轴上打补丁。

## 结论

- “NPU 只能跑适配过的模型”这个痛点，在 ViT / ConvNeXt / EfficientNet / DeepLab /
  RegNet / MnasNet / ShuffleNet / DenseNet 八类图像架构，以及 GPT-2 结构文本解码器上
  已经破掉：同一份通用 ONNX，不改一行模型代码，整图上 NPU，9/10 成功率。
- 这轮最有价值的不是又多跑一个 CNN，而是把**文本模型的整型 IO 语义**打通：
  `input_ids` / `attention_mask` 是 i64，之前被统一套成 f16，索引直接坏掉；现在
  边界 i32、端口 I32，GPT-2 的 cos 回到 0.9999991。LLM/Transformer 类模型不再被
  “输入是整型”挡在门外。
- 剩下的不是算力问题，是**前端静态化能力**：动态 shape 链、legacy exporter 的
  脏 shape、缺失 value_info、NHWC layout 轴错位。P9 后续按模型族补这些规则，
  而不是逐个模型做特调。
- 验收口径建议：N 个通用模型里整图 NPU 成功率、cos ≥0.9999、编译 ≤3 s；
  Swin 这类失败必须归因到「前端哪条 shape 链」而不是笼统的“不支持”。

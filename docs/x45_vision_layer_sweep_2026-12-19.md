# X45：视觉骨干 / 多模态视觉塔第二轮整模型扫描（15/15 单段全 NPU）

日期：2026-12-19  
脚本：`bench/x45_vision_layer_sweep.py`  
数据：`docs/x45_vision_layer_sweep.json`  
测试：`tests/test_xpu_x45_vision_layer.py`

## 结论

X45 在 X44 视觉架构扫描基础上补齐 CNN 骨干、ViT 变体与 CLIP 系多模态视觉塔：
**15/15 单段全 NPU 0 回退，`compile_errors={}`**。本轮新增 1 个 ATen lowering 别名
`conv2d.padding`（`aten_lowering.py` 的 `_lower_conv2d` 扩展支持
`conv2d.padding(input, weight, bias, stride, padding="valid", dilation, groups)`
overload，注册表 378→**379** 键），解锁 SigLIP Vision 的 patch_embedding
（`conv2d` 以 `stride=patch_size` + `padding="valid"` 调用）；其余 14 个架构原生
直接通过。所有用例满足 cos ≥ 0.9999 且 maxabs ≤ 1e-2（或 rel ≤ 1e-2）。

## 覆盖架构（15）

| # | 名称 | 类别 | 配置要点 | NPU 节点 / IR ops | cos | maxabs | rel |
|---|---|---|---|---:|---:|---:|---:|
| 1 | convnext | 卷积骨干 | `image_size=32, patch_size=4, num_stages=2, hidden_sizes=[32,64], depths=[2,2]` | 44 / 60 | 0.9999999 | 1.78e-4 | 6.498e-4 |
| 2 | mobilenet_v1 | 轻量 CNN | `image_size=32, num_channels=3` | 108 / 108 | 1.0000000 | 9.53e-5 | 5.465e-4 |
| 3 | mobilenet_v2 | 轻量 CNN | `image_size=32, num_channels=3` | 201 / 201 | 1.0000000 | 9.72e-5 | 6.805e-4 |
| 4 | regnet | 卷积骨干 | `embedding_size=16, hidden_sizes=[32,64,64,64], depths=[1,1,1,1], group_width=8` | 75 / 75 | 1.0000000 | 5.85e-5 | 3.127e-4 |
| 5 | vit | 视觉 Transformer | `image_size=32, patch_size=4, hidden_size=64, layers=2, heads=4, ffn=128` | 52 / 68 | 0.9999998 | 4.01e-4 | 9.721e-4 |
| 6 | vit_msn | 视觉 Transformer | 同 ViT 小配置 | 52 / 68 | 0.9999999 | 3.68e-4 | 9.473e-4 |
| 7 | swiftformer | 轻量视觉 Transformer | `image_size=32, embed_dims=[16,24,32,48], depths=[1,1,1,1]` | 180 / 220 | 0.9999999 | 5.41e-5 | 5.826e-4 |
| 8 | siglip_vision | 多模态视觉塔 | ViT 小配置 + `hidden_act="gelu_pytorch_tanh"`（`conv2d.padding` 修复） | 47 / 70 | 0.9999999 | 2.99e-4 | 8.909e-4 |
| 9 | clip_vision | 多模态视觉塔 | ViT 小配置 + `hidden_act="quick_gelu"` | 53 / 62 | 0.9999998 | 3.81e-4 | 1.042e-3 |
| 10 | chinese_clip_vision | 多模态视觉塔 | 同 CLIP Vision 小配置 | 69 / 70 | 0.9999998 | 3.95e-4 | 1.032e-3 |
| 11 | altclip_vision | 多模态视觉塔 | 同 CLIP Vision 小配置 | 67 / 68 | 0.9999998 | 3.80e-4 | 8.838e-4 |
| 12 | metaclip2_vision | 多模态视觉塔 | 同 CLIP Vision 小配置 | 53 / 62 | 0.9999998 | 3.81e-4 | 1.042e-3 |
| 13 | clipseg_vision | 多模态视觉塔 | 同 CLIP Vision 小配置 | 66 / 67 | 0.9999998 | 3.81e-4 | 1.042e-3 |
| 14 | owlvit_vision | 开放词表检测视觉塔 | 同 CLIP Vision 小配置 | 53 / 62 | 0.9999998 | 3.95e-4 | 1.032e-3 |
| 15 | owlv2_vision | 开放词表检测视觉塔 | 同 CLIP Vision 小配置 | 53 / 62 | 0.9999998 | 3.95e-4 | 1.032e-3 |

全部：`fallback=0`、`segments=1`（单段全 NPU）、`compile_errors={}`；权重为 f16
导出前的 `normal_(0, 0.05)` 随机初始化，单用例随机种子 0。

## 本轮 lowering 修复

- **`conv2d.padding` overload**：`aten_lowering.py` `@register("conv2d.default",
  "conv2d", "conv2d.padding")`；按 target 名称识别 padding overload，正确解析
  schema `aten::conv2d.padding(Tensor input, Tensor weight, Tensor? bias=None,
  SymInt[2] stride=[1,1], str padding="valid", SymInt[2] dilation=[1,1],
  SymInt groups=1)`：stride 取第 3 参、padding 取第 4 参（`"valid"` → `(0,0)`，
  其余字符串显式 `LoweringUnsupported`）、dilation 取第 5 参、groups 取第 6 参。
  SigLIP 的 patch_embedding 以 `stride=[patch,patch] + padding="valid"` 走该 overload，
  修复前 fallback 1 节点且运行失败，修复后 0 回退单段全 NPU。

## 边界记录

- **ViT-MAE**：`mask_ratio=0.75` 导出 `rand.default` / `argsort.default` 两个 fallback 节点
  （随机掩码生成链未适配），不满足 0 回退与数值口径。
- **VitDet**：前端 0 回退单段，但 VPUX 编译报 `Reshape ... in_out_elements_equal`
  （`INVALID_ARGUMENT`），属编译器 reshape 校验限制。
- **EfficientNet**：非默认 `width_coefficient` 配置实例化即报
  `running_mean should contain 1280/320 elements not 2560`（transformers 小配置构造问题）。
- **MobileViTV2**：`image_size=64` 导出 6 个 fallback（`im2col` / `col2im`），未适配。
- **GroupViT Vision**：导出 0 回退但数值不达标（cos 0.99933、maxabs 2.19e-2；
  `num_hidden_layers=2` 与内部 `sum(depth)` 默认 12 冲突告警）。
- **SigLIP2 Vision**：forward 需额外 `pixel_attention_mask` 与 `spatial_shapes` 参数，未纳入。
- 旧边界保持：CPM-Ant bool 掩码链、LongT5 `segments=[]`、Funnel/Tapas、
  Longformer 数据相关 `item()`、T5 完整模型 VPUX `TileActShaveKernelTask`、Reformer LSH、
  MoE 动态 expert 循环、topk 双输出、qwen3_next seq32/64 VPUX 限制。

## 验收

- `bench/x45_vision_layer_sweep.py`：**15/15 单段全 NPU**（`docs/x45_vision_layer_sweep.json`）
- `pytest tests/test_xpu_x45_vision_layer.py`：**15 passed**
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**589 passed**（447.58s）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**（465.0s，单测 457.0s；见 `bench/selfcheck.json`）
- ATen lowering 注册表：378→**379** 键（新增 `conv2d.padding`）
# X44：transformers 5.5.4 视觉架构 + xLSTM 整模型扫描（14/14 单段全 NPU）

日期：2026-12-19  
脚本：`bench/x44_vision_arch_sweep.py`  
数据：`docs/x44_vision_arch_sweep.json`  
测试：`tests/test_xpu_x44_vision_arch.py`

## 结论

X44 对 transformers 5.5.4 的视觉架构与 xLSTM 做了统一小配置整模型扫描，
**14/14 单段全 NPU 0 回退，`compile_errors={}`，且零前端修改、零新增 lowering
（ATen lowering 注册表保持 378 键）**。所有用例满足 cos ≥ 0.9999 且
maxabs ≤ 1e-2（或 rel ≤ 1e-2），说明现有 lowering 与 NPU3720 编译器对
ViT/CNN 视觉栈及 xLSTM 所需的卷积、池化、插值、归一化、窗口注意力与
逐元素链已可直接承接。

## 覆盖架构（14）

| # | 名称 | 类别 | 配置要点 | NPU 节点 / IR ops | cos | maxabs | rel |
|---|---|---|---|---:|---:|---:|---:|
| 1 | xlstm | 文本 / 循环 | `hidden_size=64, embedding_dim=64, num_hidden_layers=2, num_blocks=2, num_heads=4, chunk_size=8, qk_dim_factor=1.0, v_dim_factor=1.0` | 347 / 394 | 0.9999950 | 1.43e-3 | 7.180e-3 |
| 2 | deit | 视觉 Transformer | `image_size=32, patch_size=4, hidden_size=64, layers=2, heads=4, ffn=128` | 53 / 69 | 0.9999998 | 4.03e-4 | 1.248e-3 |
| 3 | beit | 视觉 Transformer | 同 ViT 小配置 + `vocab_size=128, use_absolute_position_embeddings=False` | 55 / 71 | 0.9999998 | 1.67e-3 | 1.028e-3 |
| 4 | convnextv2 | 卷积 | `num_stages=2, hidden_sizes=[32,64], depths=[2,2], patch_size=4` | 72 / 96 | 0.9999993 | 3.65e-4 | 1.320e-3 |
| 5 | segformer | 层次视觉 Transformer | `num_encoder_blocks=2, depths=[2,2], sr_ratios=[1,1], hidden_sizes=[32,64], patch_sizes=[3,3], strides=[1,2], heads=[2,4]` | 152 / 168 | 0.9999999 | 5.34e-4 | 1.662e-3 |
| 6 | poolformer | 池化视觉骨干 | `num_encoder_blocks=2, depths=[2,2], hidden_sizes=[32,64], patch_sizes=[4,4], strides=[2,2], pool_size=3, mlp_ratio=2.0` | 62 / 78 | 0.9999997 | 1.52e-3 | 9.449e-4 |
| 7 | dinov2 | 视觉 Transformer | 同 ViT 小配置 + `mlp_ratio=2, layerscale_value=1.0, use_swiglu_ffn=False` | 55 / 71 | 0.9999999 | 4.55e-4 | 1.042e-3 |
| 8 | swinv2 | 窗口视觉 Transformer | `image_size=32, patch_size=4, embed_dim=32, depths=[2,2], num_heads=[2,4], window_size=8, mlp_ratio=2.0` | 267 / 291 | 0.9999998 | 3.69e-4 | 1.385e-3 |
| 9 | pvt | 金字塔视觉 Transformer | `image_size=32, num_encoder_blocks=2, depths=[2,2], sequence_reduction_ratios=[1,1], hidden_sizes=[32,64], patch_sizes=[4,2], strides=[4,2], heads=[2,4]` | 147 / 163 | 0.9999999 | 2.11e-4 | 7.382e-4 |
| 10 | glpn | 层次视觉 Transformer | `num_encoder_blocks=2, depths=[2,2], hidden_sizes=[32,64], heads=[2,4], patch_sizes=[7,3], strides=[4,2], sr_ratios=[1,1]` | 152 / 168 | 0.9999998 | 2.19e-4 | 1.197e-3 |
| 11 | focalnet | 焦点调制视觉骨干 | `image_size=32, patch_size=4, embed_dim=32, hidden_sizes=[32,64], depths=[2,2], mlp_ratio=2.0` | 176 / 240 | 0.9999999 | 2.52e-4 | 1.166e-3 |
| 12 | mobilevit | 轻量混合视觉 | `image_size=32, patch_size=2, hidden_sizes=[16,24,32], heads=2, mlp_ratio=2.0, expand_ratio=2.0` | 377 / 411 | 0.9999999 | 6.03e-5 | 7.622e-4 |
| 13 | levit | 轻量卷积视觉 Transformer | `image_size=32, hidden_sizes=[32,64], depths=[2,2], heads=[2,4], key_dim=[16,16], mlp_ratio=[2,2]` | 195 / 195 | 0.9999999 | 1.71e-4 | 5.626e-4 |
| 14 | pvt_v2 | 金字塔视觉 Transformer v2 | `image_size=[32,32], num_encoder_blocks=2, depths=[2,2], sr_ratios=[1,1], hidden_sizes=[32,64], patch_sizes=[7,3], strides=[4,2], heads=[2,4]` | 148 / 164 | 0.9999998 | 3.25e-4 | 1.504e-3 |

全部：`fallback=0`、`segments=1`（单段全 NPU）、`compile_errors={}`；权重为 f16
导出前的 `normal_(0, 0.05)` 随机初始化，单用例随机种子 0。

## 配置注意事项

- **xLSTM**：默认 `qk_dim_factor=0.5` 会在前向触发 chunk/seq 维度不匹配
  （`expanded size 8 vs existing size 16`）；设为 `qk_dim_factor=1.0, v_dim_factor=1.0`
  即可直接通过，无需改代码。
- **BEiT**：`use_absolute_position_embeddings=False`；若打开绝对位置嵌入或
  `use_relative_position_bias=True`，导出图会引入 `meshgrid.indexing`、`fill.Tensor`
  及对它们的 `getitem`（fallback 后运行报 `fill_ only supports 0-dimension value tensor`）。
- **LeViT / PVTv2**：`mlp_ratio` / `mlp_ratios` 需为 int 列表（`transformers` 严格
  dataclass 校验拒绝 float）。
- **Hiera**：试探配置（2 层阶段）在前向报 `81 vs 64` 形状不匹配，未纳入。
- **Dinat**：依赖 `natten` 未安装，无法实例化。

## 边界记录（本轮探查未通过）

- **SwitchTransformers**：小配置导出 `segments=[]`（无 NPU 段），未纳入。
- **DBRX**：`DbrxAttentionConfig` 缺 `rope_theta` 属性（配置字段兼容问题），未实例化。
- **LayoutLMv2**：环境缺 `detectron2`，无法实例化。
- **BEiT 默认绝对位置 / 相对位置偏置路径**：`meshgrid.indexing` + `fill.Tensor` 未适配。
- 旧边界保持：CPM-Ant bool 掩码链、LongT5 `segments=[]`、Funnel/Tapas 未绑定符号形状、
  Longformer 数据相关 `item()`、T5 完整模型 VPUX `TileActShaveKernelTask`、Reformer LSH、
  MoE 动态 expert 循环、topk 双输出、qwen3_next seq32/64 VPUX 限制。

## 验收

- `bench/x44_vision_arch_sweep.py`：**14/14 单段全 NPU**（`docs/x44_vision_arch_sweep.json`）
- `pytest tests/test_xpu_x44_vision_arch.py`：**14 passed**
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**574 passed**（418.53s）
5. `bench/selfcheck.py --full`：**ALL GREEN 3 项**（436.7s，单测 428.8s；见 `bench/selfcheck.json`）
- ATen lowering 注册表：保持 **378** 键（本轮零前端修改、零新增 lowering）
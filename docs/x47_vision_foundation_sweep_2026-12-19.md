# X47：视觉骨干 / 深度 / 超分 / 视频编码器整模型扫描（12/12 单段全 NPU）

日期：2026-12-19  
脚本：`bench/x47_vision_foundation_sweep.py`  
数据：`docs/x47_vision_foundation_sweep.json`  
测试：`tests/test_xpu_x47_vision_foundation.py`

## 结论

X47 在 X44/X45 视觉栈与 X46 音频栈之后，补齐第三批视觉整模型架构：
**12/12 单段全 NPU 0 回退，`compile_errors={}`**。所有用例满足 cos ≥ 0.9999
且 maxabs ≤ 1e-2（或 rel ≤ 1e-2）。本轮按架构补齐一组通用前端修复：
`ConvTranspose` bias 走 Expand+Add（避开 VCL 把第 3 输入当整型 output_shape）、
`max_pool2d` `ceil_mode=True` 尾部显式 Pad、`tile` 复用 Tile lowering、
`meshgrid` 多输出吸收 + getitem 重写成 Unsqueeze+Expand（DINOv3 ViT 2D RoPE）；
ATen lowering 注册表 387→**389** 键。

## 覆盖架构（12）

| # | 名称 | 类别 | 配置要点 | NPU 节点 / IR ops | cos | maxabs | rel |
|---|---|---|---|---:|---:|---:|---:|
| 1 | dpt | 深度估计 | 1x3x32x32，hidden=32、4 层、patch=8、project readout | 224 / 281 | 1.0000000 | 2.55e-4 | 2.562e-4 |
| 2 | depth_anything | 深度估计 | DINOv2 小骨干（4 层 token 输出，reshape_hidden_states=False）+ DPT neck/head，1x3x32x32 | 185 / 221 | 1.0000000 | 1.49e-5 | 6.552e-4 |
| 3 | swin | 分层视觉骨干 | 1x3x32x32，patch=2、embed_dim=16、4 stage、window=2 | 227 / 243 | 0.9999998 | 2.41e-4 | 1.296e-3 |
| 4 | swin2sr | 图像超分 | 1x3x16x16 → 2x 重建，embed_dim=16、2 stage、patch=1、window=4 | 165 / 179 | 0.9999999 | 5.25e-4 | 5.523e-4 |
| 5 | timesformer | 视频编码器 | 1x4x3x16x16，patch=8、hidden=32、2 层、divided space-time | 155 / 180 | 0.9999998 | 2.92e-4 | 1.065e-3 |
| 6 | cvt | 视觉 Transformer | 1x3x32x32，patch=8、3 stage、embed_dim=[32,64,128] | 618 / 761 | 0.9999997 | 1.00e-3 | 1.377e-3 |
| 7 | pplcnet | 轻量分类骨干 | 1x3x64x64，stem=16/stride2、depths=[1,2,2,2,2]、class_expand=32 | 99 / 99 | 1.0000000 | 2.00e-5 | 3.715e-4 |
| 8 | pplcnetv3 | 轻量骨干 | 同尺寸，PPLCNetV3Backbone、conv_symmetric_num=4 | 530 / 530 | 1.0000000 | 6.99e-6 | 4.865e-4 |
| 9 | hgnetv2 | 轻量检测骨干 | 1x3x64x64，embedding_size=16、4 stage、relu；stem 含 ceil_mode MaxPool | 225 / 225 | 1.0000000 | 8.23e-5 | 4.861e-4 |
| 10 | aimv2_vision | 多模态视觉塔 | 1x3x32x32，hidden=32、2 层、patch=8、silu | 93 / 116 | 0.9999997 | 2.53e-4 | 9.616e-4 |
| 11 | dinov3_vit | 自监督 ViT | 1x3x32x32，hidden=32、2 层、patch=8；动态 2D RoPE（meshgrid+tile） | 116 / 236 | 0.9999998 | 2.78e-4 | 1.098e-3 |
| 12 | dinov3_convnext | 自监督 ConvNeXt | 1x3x32x32，hidden_sizes=[16,32,64,128]、depths=[1,1,1,1] | 59 / 75 | 0.9999999 | 1.90e-4 | 8.515e-4 |

全部：`fallback=0`、`segments=1`（单段全 NPU）、`compile_errors={}`；权重为 f16
导出前的 `normal_(0, 0.05)` 随机初始化，单用例随机种子 0。DPT 的 depth head 两层
ReLU 在该初始分布下输出退化为全 0，测试把 head 末层 conv bias 固定为 1.0 使深度图
非平凡（仅初始化调整，不影响 lowering 口径）。

## 本轮 lowering 修复

- **`ConvTranspose` bias 拆 Add**：VCL 的 `ConvolutionBackpropData` 第 3 个输入端口是
  可选 `output_shape`（必须整型），直接塞 f16 bias 会报
  `output_shape element type should be integer`（此前 X7 单测实际依赖编译失败自动
  回退 CPU 才通过数值对拍）。`_lower_conv_transpose2d` 改为 `ConvTranspose` 只接
  `[x, w]`，带 bias 时追加 `Reshape(1,C,1,1) → Expand → Add`；X7 ConvTranspose 与
  DPT 均恢复真正 NPU 编译。
- **`max_pool2d` `ceil_mode=True`**：HGNetV2 stem 的 `kernel=2/stride=1/ceil_mode=True`
  最后一窗越出右侧/下侧；按导出目标 out_shape 反推 `tail_h/tail_w`，插入显式
  `Pad(常量 -30000 充当 -inf)` 后再走普通 MaxPool，不依赖 IR 的 ceil_mode 支持。
- **`tile`**：复用 `repeat` 的 Tile lowering 并注册 `tile.default`/`tile`（DINOv3
  RoPE 角度拼接 `angles.tile(2)`）。
- **`meshgrid` + getitem 吸收**：`torch_export._MULTI_OUT_ABSORB` 加入
  `aten.meshgrid.indexing`（任意下标 getitem 均可吸收）；`_lower_getitem_split`
  把 meshgrid 第 idx 个输出重写为 `Unsqueeze(input_idx, 除 idx 外所有维) →
  Expand 到 meshgrid 目标 shape`。DINOv3 ViT 的 2D RoPE 中心坐标不再产生回退。

## 边界记录

- **Hiera**：IR 已是单段全 NPU（108 节点、`fallback=0`、`compile_errors` 为空），
  但 VCL 内部编译报 `Failed to find BLOCKED for 0`（32x32 与 64x64 输入均复现），
  未纳入本轮 12 例，待后续定位是 Flatten/ReduceMax/Squeeze 组合还是 VCL 内部限制。
- **VideoMAE / ViViT**：embedding 层 `conv3d` 仍无 lowering（显式回退 CPU，其余段全
  NPU），未纳入本轮 12 例。
- **Swin2SR 小配置** `patch_size=1/window=4` 可跑通；Swin 原 `window=4` 在 32x32 小图
  最后 stage 网格不足 window 会触发维度不匹配，改用 `patch=2/window=2`。
- 旧边界保持：CLAP 音频分支、Whisper decoder cache、MobileViTV2 等见各阶段报告。

## 验收

- `bench/x47_vision_foundation_sweep.py`：**12/12 单段全 NPU**（`docs/x47_vision_foundation_sweep.json`）
- `pytest tests/test_xpu_x47_vision_foundation.py`：**12 passed**（另 X7 ConvTranspose 单测 1 passed）
- 全量 `pytest tests`：**613 passed**（520.11s）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**（539.9s，单测 531.5s；见 `bench/selfcheck.json`）
- ATen lowering 注册表：387→**389** 键（新增 `tile.default`/`tile`）
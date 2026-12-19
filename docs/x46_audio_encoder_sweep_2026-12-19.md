# X46：音频 / 语音编码器整模型扫描（12/12 单段全 NPU）

日期：2026-12-19  
脚本：`bench/x46_audio_encoder_sweep.py`  
数据：`docs/x46_audio_encoder_sweep.json`  
测试：`tests/test_xpu_x46_audio_encoder.py`

## 结论

X46 把整模型扫描从文本 / 视觉扩展到音频 / 语音编码器：
**12/12 单段全 NPU 0 回退，`compile_errors={}`**。所有用例满足 cos ≥ 0.9999
且 maxabs ≤ 1e-2（或 rel ≤ 1e-2）。本轮按架构补齐一组通用前端 lowering，
覆盖权重归一化卷积、Conformer 卷积模块与声学特征编码器：
`_weight_norm` 静态折叠、任意核大小均匀分组 conv1d、`avg_pool1d`、`glu`、
`view_as`、`linear` 动态 bias、`masked_fill` 标量 lifted value、`to.device`
同整数 dtype 保持 i32 与 unary 浮点端口传播；ATen lowering 注册表 379→**387** 键。

## 覆盖架构（12）

| # | 名称 | 类别 | 配置要点 | NPU 节点 / IR ops | cos | maxabs | rel |
|---|---|---|---|---:|---:|---:|---:|
| 1 | wav2vec2 | 波形编码器 | 1x4000 波形，hidden=64、2 层、conv_dim=(32,32) | 73 / 262 | 0.9999999 | 2.32e-4 | 1.159e-3 |
| 2 | hubert | 波形编码器 | 同 wav2vec2 小配置 | 73 / 262 | 0.9999999 | 3.81e-4 | 1.284e-3 |
| 3 | wavlm | 波形编码器 | 同 wav2vec2 小配置（打包 qkv bias） | 144 / 345 | 0.9999999 | 2.98e-4 | 9.261e-4 |
| 4 | sew | 波形编码器 | 同 wav2vec2 小配置 | 72 / 255 | 0.9999999 | 8.07e-5 | 1.032e-3 |
| 5 | sew_d | 波形编码器 | 同小配置 + `activation_function="gelu"` | 256 / 463 | 0.9999999 | 6.63e-5 | 9.089e-4 |
| 6 | unispeech | 语音编码器 | 同 wav2vec2 小配置 | 73 / 262 | 0.9999999 | 2.32e-4 | 1.159e-3 |
| 7 | unispeech_sat | 语音编码器 | 同 wav2vec2 小配置 | 73 / 262 | 0.9999999 | 2.32e-4 | 1.159e-3 |
| 8 | wav2vec2_conformer | Conformer 编码器 | 同波形小配置 | 145 / 467 | 0.9999999 | 3.31e-4 | 9.420e-4 |
| 9 | wav2vec2_bert | Conformer 特征编码器 | 1x32x80 特征，hidden=64、2 层、depthwise kernel=7 | 132 / 228 | 0.9999997 | 4.12e-4 | 2.511e-3 |
| 10 | ast | 音频 Transformer | 1x64x64 log-mel，hidden=64、2 层、patch=8 | 55 / 71 | 0.9999998 | 3.57e-4 | 7.807e-4 |
| 11 | whisper_encoder | 语音编码器 | 1x80x128 特征，d_model=64、2 层、max_source_positions=64 | 66 / 117 | 0.9999997 | 5.08e-4 | 1.339e-3 |
| 12 | speech_to_text_encoder | 声学特征编码器 | 1x64x80 特征，d_model=64、2 层、2 conv 层 | 96 / 149 | 0.9999998 | 3.65e-4 | 1.352e-3 |

全部：`fallback=0`、`segments=1`（单段全 NPU）、`compile_errors={}`；权重为 f16
导出前的 `normal_(0, 0.05)` 随机初始化，单用例随机种子 0。

## 本轮 lowering 修复

- **`_weight_norm` 静态折叠**：新增 `_weight_norm_array` / `_lifted_weight_array`
  与 `_weight_norm.default` lowering；把 Wav2Vec2/HuBERT 系 `weight_norm` 的
  `weight_g`/`weight_v` 在导出期按 torch 语义折成固定 float32 权重，供后续 conv1d
  直接引用（`_lower_weight_norm` 同时产出 Identity 节点保持图闭合）。
- **任意核大小均匀分组 conv1d**：`_lower_conv1d` 的 grouped 分支从仅支持
  `kernel=1` 扩展到任意 kernel：逐组 Slice/Concat 构造 im2col，再分组 MatMul 后
  Concat 输出通道；原 SqueezeBERT 的 1x1 专用分支保留。
- **`avg_pool1d`、`glu`、`view_as`**：`avg_pool1d` 经 Unsqueeze→AveragePool→Squeeze；
  `glu` 沿 dim 拆半后 `a * Sigmoid(b)`（Conformer 卷积模块）；`view_as` 加入 reshape
  别名。
- **`linear` 动态 bias**：WavLM 把 q/k/v bias 打包成参数后经 `cat→chunk→getitem`
  切片，bias 不是 lifted 权重节点；`_lower_linear` 改为 `Gemm(无 bias) + Expand + Add`，
  lifted bias 路径保持原样。
- **`masked_fill` 标量 lifted value**：SEW-D 的 fill value 是
  `detach_(lift_fresh_copy(标量常量))`，支持从 lifted 权重组取回标量数值。
- **`to.device` 整数保持 + `detach_` 常量内联**：`to.device` 在源/目标同为整数 dtype
  时保持 i32 端口（不再误 Cast 成浮点）；被吸收器吞掉的标量整数常量在 alias 节点
  内联成 i32 权重；unary 节点透传上游浮点位置/掩码链的 `npux_float_dtype`。

## 边界记录

- **CLAP 音频分支**：`ClapAudioConfig` 小配置下 `batch_norm` 通道数与输入/窗口相对
  位置偏置维度不匹配（Swin 窗口 attention 相对位置 bias 与 `spec_size`/`window_size`
  组合需要更细致配置），未纳入本轮 12 例。
- **data2vec_audio**：transformers 5.5.4 中不存在 `transformers.models.data2vec_audio`
  模块。
- 旧边界保持：Whisper 完整 encoder-decoder 仍走 decoder cache 路径，本轮只覆盖
  `WhisperEncoder`；其余既有视觉/文本/SSM/MoE 边界见各阶段报告。

## 验收

- `bench/x46_audio_encoder_sweep.py`：**12/12 单段全 NPU**（`docs/x46_audio_encoder_sweep.json`）
- `pytest tests/test_xpu_x46_audio_encoder.py`：**12 passed**
- 全量 `pytest tests`：**601 passed**
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**（509.8s，单测 501.7s；见 `bench/selfcheck.json`）
- ATen lowering 注册表：379→**387** 键（新增 `_weight_norm.default`/`_weight_norm`、
  `avg_pool1d.default`/`avg_pool1d`、`view_as.default`/`view_as`、`glu.default`/`glu`）
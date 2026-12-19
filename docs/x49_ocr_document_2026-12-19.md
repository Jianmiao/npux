# X49：OCR / 文档视觉架构整模型扫描（9/9 单段全 NPU）

日期：2026-12-19  
脚本：`bench/x49_ocr_document_sweep.py`  
数据：`docs/x49_ocr_document_sweep.json`  
测试：`tests/test_xpu_x49_ocr_document.py`

## 结论

X49 覆盖 **9 个 OCR / 文档视觉架构**：OCR 文本识别、文档矫正与文档 / OCR
视觉编码器。统一小输入、f16 编译、随机初始化（norm 权重 1、其余
`normal_(0, 0.05)`）、seed=0：**9/9 单段全 NPU、0 回退、`compile_errors={}`**，
全部满足 cos ≥ 0.9999 且 maxabs ≤ 1e-2 或 rel ≤ 1e-2（最差 cos 0.9999890、
最差 rel 7.962e-3）。本轮补齐 6 类前端 / lowering 缺口，ATen lowering 注册表
396→**405** 键。

## 覆盖架构（9）

表格单位：NPU 节点数 / IR ops，cos / maxabs / rel 为 NPU f16 对 CPU f32。

| # | 架构 | 类别 | NPU 节点 / IR ops | cos | maxabs | rel |
|---|---|---|---:|---:|---:|---:|
| 1 | donut_swin | 文档理解 Swin 视觉塔 | 108 / 116 | 0.9999997 | 1.24e-03 | 8.918e-04 |
| 2 | pix2struct_vision | 文档 / UI 理解视觉塔 | 141 / 173 | 0.9999997 | 2.51e-04 | 1.119e-03 |
| 3 | pp_ocrv5_mobile_rec | OCR 文本识别（轻量） | 578 / 591 | 0.9999999 | 6.14e-05 | 8.991e-04 |
| 4 | pp_ocrv5_server_rec | OCR 文本识别（服务端） | 115 / 128 | 1.0000000 | 4.22e-05 | 6.420e-04 |
| 5 | uvdoc | 文档矫正 | 98 / 102 | 1.0000000 | 7.39e-05 | 3.858e-04 |
| 6 | got_ocr2_vision | OCR 视觉编码器 | 148 / 206 | 0.9999890 | 2.16e-02 | 7.962e-03 |
| 7 | florence2_vision | 多任务视觉编码器 | 307 / 395 | 0.9999993 | 2.77e-03 | 1.171e-03 |
| 8 | glm_ocr_vision | OCR 视觉编码器 | 114 / 239 | 0.9999999 | 4.36e-05 | 3.595e-04 |
| 9 | lighton_ocr_vision | OCR 视觉编码器（Pixtral） | 143 / 172 | 0.9999997 | 2.15e-04 | 6.761e-04 |

全部用例 `fallback=0`、`segments=1`、`compile_errors={}`。GLM-OCR 的 IR ops
里包含 `Tile`（广播修复）与 `MatMul`（Conv3d 整 patch 等价 lowering），无
`Conv3D`；got_ocr2 的 4 个 `Resize` 来自 4 个 `upsample_linear1d`。

## 本轮通用修复

- **常量全形状 + Reduce 衍生小张量广播 Add/Sub（pix2struct）**：
  VPUX 的布局 / 常量折叠路径处理「常量全形状 (1,2,16,16) + 由
  ReduceSum/ReduceMean 衍生并 reshape 到 (1,1,1,16) 的动态 mask」时，
  `ConvertReduceSumToConv` / `ConvertGroupConvToConv` 报
  `groupInSize '1' not equal with input channel '0'`。在
  `npux/frontend/ir_export.py::_emit_binary` 中识别「一个输入是常量且形状等于
  输出形状、另一个动态输入形状不等于输出形状」的 Add/Subtract，用新增
  `_materialize_broadcast` 显式补前导 1 + `Tile` 到输出形状后再相加；同时恢复
  `_emit_binary` 原 rank ≥ 4 同形展平条件。修复后 pix2struct cos 0.9999997、
  rel 1.119e-3。
- **`prelu.default` / `prelu`**：UVDoc 的 PReLU 此前无 lowering。标量 weight
  （numel==1 的 lifted 参数）发 `LeakyRelu`（alpha=weight）；逐通道 weight
  用 `Expand + Relu + Sub + Mul + Add` 分解，避免依赖未标定的原生 PRelu。
- **`upsample_linear1d.vec` / `.default` / `upsample_linear1d`**：复用
  `_lower_upsample(..., "linear")`，支持任意秩、按 out_shape 生成 f32 scales
  并落 IR `Resize` / Interpolate（linear）。GOT-OCR2 Vision 4 个
  upsample_linear1d 全部下沉，cos 0.9999890、rel 7.962e-3（按 OR 口径通过；
  maxabs 2.16e-2 略高于 1e-2）。
- **`outer.default` / `outer`**：GLM-OCR 旋转位置编码的 `torch.outer(seq,
  inv_freq)` 改写成 Reshape `(m,1)` / `(1,n)` + `Expand` + `Mul`。
- **`conv3d.default` / `conv3d` 整块 patch 等价 lowering**：GLM-OCR
  patch_embed 使用 kernel == 输入空间尺寸、stride == kernel 的 Conv3d，输出
  空间维恒为 1×1×1；等价改写为 `Reshape(N, C·D·H·W) → MatMul(权重展平转置) →
  Add(bias) → Reshape(out_shape)`，只覆盖整块 patch 形态，其它 conv3d 仍显式
  报不支持。
- **`scaled_dot_product_attention` 的 `enable_gqa=True` no-op 放宽**：transformers
  的 sdpa wrapper 即使无真实 GQA 也会透传 `enable_gqa=True`；`_lower_sdpa`
  原来无条件拒绝，现在在 q/k/v head 数一致时按普通 MHA 继续展开，head 数确实
  不同（需要重复 kv 头）仍显式拒绝。
- **GLM-OCR 静态单图包装**：原模型 `forward` 用 `grid_thw` 张量做 Python
  循环与 `lengths.tolist()` + `torch.split`，`torch.export` 触发
  `GuardOnDataDependentSymNode` 而整图回退。bench 侧
  `_GlmOcrStaticWrap` 把单图 grid=(1,4,4) 写成 Python 常量，并把「按长度 split
  后逐块 attention」简化为整段单序列 attention（单图 split 只有 1 块，数学等价）。
  CPU 对拍 maxdiff=0.0，NPU cos 0.9999999、maxabs 4.36e-5。
- 注册表 396→**405** 键（新增 `prelu` 2 键、`upsample_linear1d` 3 键、
  `outer` 2 键、`conv3d` 2 键）。

## 边界记录

- GLM-OCR 当前以固定单图 grid `(1,4,4)` 的静态包装验证视觉塔；多图 / 变长
  `grid_thw` 的运行时数据依赖形状尚未下沉（原模型 `.tolist()` 仍会触发
  torch.export 数据依赖 guard）。
- `conv3d` lowering 仅支持 kernel==输入空间、stride==kernel、groups=1、
  padding=0、dilation=1 的整块 patch 卷积（覆盖 GLM-OCR / 类似 ViT patch
  embed）；通用 conv3d 仍未支持（VideoMAE / ViViT 旧边界保持）。
- `sdpa` 的 `enable_gqa=True` 只在 head 数一致时按 MHA 处理；真正的 GQA
  kv 头重复未实现。
- `got_ocr2_vision` 的线性插值 maxabs 2.16e-2、rel 7.962e-3，通过 OR 验收
  口径；如需进一步压 maxabs 需优化 Resize 的 half_pixel 对齐精度。
- 用例均为小配置 / 随机初始化（norm 权重 1、其余 `normal_(0,0.05)`），
  架构类名与代码路径一致，未验证标准输入尺寸下的端到端延迟。

## 验收

- `bench/x49_ocr_document_sweep.py`：**9/9 单段全 NPU**（`docs/x49_ocr_document_sweep.json`）
- `tests/test_xpu_x49_ocr_document.py`：**15 passed**（9 模型 + prelu /
  upsample_linear1d / outer / conv3d / sdpa enable_gqa / 常量广播 6 项回归）
- 全量 `pytest tests`：**668 passed**（selfcheck 单测步骤 729.4s，exit=0）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**（742.3s，单测 729.4s；见 `bench/selfcheck.json`）
- ATen lowering 注册表：396→**405** 键
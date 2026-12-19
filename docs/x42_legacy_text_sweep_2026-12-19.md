# X42：遗留文本架构第三轮整模型扫描（19/19 单段全 NPU）— 2026-12-19

## 背景与动机

X41 完成后继续清理 transformers 5.5.4 的遗留文本架构。本轮统一
hidden/d_model=64、4 头、f16、weights `normal_(0, 0.05)`；encoder-only 采用
seq=8、2 层，Seq2Seq 为 encoder seq=8 / decoder seq=6、1 层。共 19 个架构：

- 本轮前端/lowering 修复后跑通（4）：ConvBERT / CTRL / SqueezeBERT / Nystromformer；
- 原生直接通过（15）：BigBird / I-BERT / MobileBERT / ReMBERT / Splinter /
  BioGPT / OpenAI-GPT / GPT-NeoX-Japanese / Megatron-BERT / MarkupLM /
  LUKE / LayoutLM / FSMT / PLBart / BlenderbotSmall。

## 本轮前端 / lowering 修复

1. **ConvBERT — `im2col.default` lowering**（`aten_lowering.py`）：
   ConvBERT 的 `nn.Unfold(kernel=[k,1], padding=[(k-1)//2,0])` 导出为
   `aten.im2col.default`。新增 `_lower_im2col`，仅支持 4D 且宽度维为 1 的形态
   （`kW==1, W==1, pW==0, sW==1, dW==1`）：展平 `[N,C,H,1]→[N,C,H]`，可选
   Pad H，逐 kernel 偏移 Slice 后 reshape 为 `[N,C,1,H_out]` 沿 axis=2 Concat，
   最后 Reshape 为 `[N,C*kH,H_out]`；其他形态显式 `LoweringUnsupported`。
2. **CTRL — 标量 float64 常量链降级**（`torch_export.py`）：
   `np.sqrt(self.d_model_size)` 导出成
   `lift_fresh_copy → to(float64) → sqrt → mul_/div`，`_Builder` 拒绝 float64。
   新增 `_downgrade_scalar_f64_ops`：仅对 `numel()==1` 且输出 float64 的常量链
   节点把 `to.dtype`/`to.dtype_layout`/`_to_copy` 的 float64 参数改为 float32，
   并同步该节点及下游标量 `sqrt` 的 meta `val`；不触碰非标量 float64。
3. **SqueezeBERT — grouped 1×1 `conv1d`**（`aten_lowering.py`）：
   SqueezeBERT 的分组 1×1 卷积 `groups=4` 原被 `groups!=1` 守卫拦下。扩展
   `_lower_conv1d` 的 `grouped` 分支：要求均匀分组且 `k==1`，按组 Slice 输入、
   Transpose 至 `[0,2,1]`、组权重 `w_arr[g*o_per:(g+1)*o_per,:,0].T` MatMul、
   转置回 `[0,2,1]`，沿 channel 维 Concat 后加 bias；原 depthwise 与 groups=1
   路径保留。
4. **Nystromformer — `max.default` / `min.default` 全归约**（`aten_lowering.py`）：
   导出图中 `torch.max(torch.sum(key, dim=-2))` 是单输出 0-D
   `aten.max.default`。新增 `_lower_full_reduce_maxmin`，直接发
   `ReduceMax`/`ReduceMin` attrs `{"keepdims":0}`；既有 tuple 输出分支保留。

## 结果

`bench/x42_legacy_text_sweep.py --json docs/x42_legacy_text_sweep.json`：

| case | fallback | segments | nodes | graph_ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| big_bird | 0 | 1 (npu) | 88 | 91 | 0.9999999 | 2.97e-4 | 1.425e-3 | OK |
| convbert | 0 | 1 (npu) | 119 | 240 | 0.9999999 | 1.89e-4 | 7.794e-4 | OK |
| ibert | 0 | 1 (npu) | 121 | 137 | 0.9999999 | 2.35e-4 | 1.051e-3 | OK |
| mobilebert | 0 | 1 (npu) | 125 | 148 | 1.0000000 | 5.57e-5 | 4.385e-4 | OK |
| rembert | 0 | 1 (npu) | 74 | 85 | 0.9999998 | 3.31e-4 | 2.044e-3 | OK |
| squeezebert | 0 | 1 (npu) | 79 | 286 | 0.9999998 | 2.58e-4 | 1.260e-3 | OK |
| splinter | 0 | 1 (npu) | 75 | 86 | 0.9999998 | 2.17e-4 | 1.402e-3 | OK |
| nystromformer | 0 | 1 (npu) | 262 | 265 | 0.9999999 | 2.14e-4 | 1.532e-3 | OK |
| biogpt | 0 | 1 (npu) | 92 | 127 | 0.9999999 | 1.89e-4 | 7.340e-4 | OK |
| ctrl | 0 | 1 (npu) | 93 | 95 | 0.9999999 | 2.00e-4 | 4.147e-4 | OK |
| openai_gpt | 0 | 1 (npu) | 107 | 109 | 0.9999999 | 2.43e-4 | 1.064e-3 | OK |
| gpt_neox_japanese | 0 | 1 (npu) | 160 | 180 | 0.9999999 | 3.53e-4 | 9.995e-4 | OK |
| megatron_bert | 0 | 1 (npu) | 73 | 84 | 0.9999999 | 2.05e-4 | 8.265e-4 | OK |
| markuplm | 0 | 1 (npu) | 294 | 510 | 0.9999999 | 3.80e-4 | 9.570e-4 | OK |
| luke | 0 | 1 (npu) | 86 | 102 | 0.9999999 | 1.35e-4 | 7.111e-4 | OK |
| layoutlm | 0 | 1 (npu) | 97 | 122 | 0.9999999 | 1.64e-4 | 8.937e-4 | OK |
| fsmt | 0 | 1 (npu) | 128 | 142 | 0.9999999 | 2.74e-5 | 5.002e-4 | OK |
| plbart | 0 | 1 (npu) | 121 | 172 | 0.9999999 | 1.79e-4 | 7.808e-4 | OK |
| blenderbot_small | 0 | 1 (npu) | 114 | 165 | 0.9999999 | 1.86e-4 | 8.521e-4 | OK |

**19/19 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x42_legacy_text_sweep.json`。

## 边界记录

- **Pegasus-X**：位置编码内部 `arange(type_as) * float64 标量` 导出为非标量
  float64 常量链（`clone/log/divide/negative/mul_` 共 12 个 fallback 节点），
  当前仅降级标量 f64 链；且含 fallback 段时 VPUX 报
  `element::Type::merge` 失败，未纳入。
- **ProphetNet**：导出 266 节点 0 回退单段，但 VPUX 编译
  `compile_errors[0]`（`element::Type::merge` INVALID_ARGUMENT），沿用
  compiler 限制记录，未纳入。
- **LongT5**：小配置导出无 NPU 段（`segments=[]`），未纳入。
- **Funnel / Tapas** 未绑定符号形状、**Longformer** 数据相关 `item()` 控制流、
  **T5 完整模型** VPUX 编译器限制沿用 X41 记录；X41 边界中的 Nystromformer
  本轮已通过（config 需 `segment_means_seq_len=8, num_landmarks=4`）。
- 遗留 MoE/LSH 候选（LongcatFlash / NllbMoe / GraniteMoe*/JetMoe / Reformer LSH）
  仍留后续。

## 验收

- `bench/x42_legacy_text_sweep.py --json docs/x42_legacy_text_sweep.json`：**19/19 OK**
- `tests/test_xpu_x42_legacy_text.py`：**19 passed**（19 个整模型 NPU 对拍）
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**554 passed**（367.38s）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**（386.5s）
- ATen lowering 注册表：362 → **366** 键（新增 `im2col.default`、`im2col`、
  `max.default`、`min.default`）

## 遗留 / 下一阶段候选（X43）

- Funnel / Tapas 未绑定符号形状（unbacked symbols）静态化或导出期常量折叠；
- Pegasus-X 非标量 float64 位置编码链降级 + VPUX 混合段类型合并报错定位；
- LongcatFlash / NllbMoe MoE 动态 expert 循环静态化；
- GraniteMoe* / JetMoe 旧式 MoE 动态路由静态化；
- Reformer LSH 路径（`randn`/`argsort`/`scatter_`）；
- T5 decoder / VPUX `TileActShaveKernelTask` 限制；Longformer 全局注意力动态判断；
- 整数 `GatherElements` 大整数域精确 `Gather` 展平实现；
- topk 双输出合并 pass、qwen3_next seq32/64 VPUX 编译限制、掩码 sum 长上下文 f32 精度路径。
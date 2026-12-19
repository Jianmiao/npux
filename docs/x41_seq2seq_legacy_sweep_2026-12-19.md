# X41：编码器-解码器（Seq2Seq）与遗留编码器整模型扫描（12/12 单段全 NPU）— 2026-12-19

## 背景与动机

X40 完成 6 个编码器/遗留架构后，继续扩展 transformers 5.5.4 的整模型覆盖。
本轮首次把**完整 encoder+decoder（含交叉注意力）**作为独立类别纳入扫描，
并补测剩余遗留 encoder-only 架构。统一 hidden/d_model=64、4 头、f16、
weights `normal_(0, 0.05)`；Seq2Seq 配置 encoder seq=8、decoder seq=6、1 层，
遗留编码器 seq=8、2 层。

- Seq2Seq 6 例：BART / Marian / mBART / M2M100 / Blenderbot / Pegasus；
- 遗留编码器 6 例：DeBERTa-v1 / CamemBERT / FlauBERT / XLM-RoBERTa /
  XLM-RoBERTa-XL / BertGeneration。

本轮无需新增 ATen lowering 或图改写：现有算子集合已覆盖 decoder 自注意力、
cross-attention、decoder 输出投影与静态 shape 普通编码器路径。

## 结果

`bench/x41_seq2seq_legacy_sweep.py`（f16，weights `normal_(0, 0.05)`）：

### Seq2Seq（encoder+decoder，1 层）

| case | fallback | segments | nodes | IR ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| bart | 0 | 1 (npu) | 121 | 172 | 0.9999999 | 2.20e-4 | 9.908e-4 | OK |
| marian | 0 | 1 (npu) | 113 | 164 | 0.9999999 | 1.72e-4 | 1.070e-3 | OK |
| mbart | 0 | 1 (npu) | 123 | 174 | 0.9999999 | 1.98e-4 | 5.703e-4 | OK |
| m2m100 | 0 | 1 (npu) | 138 | 191 | 0.9999999 | 2.24e-4 | 8.993e-4 | OK |
| blenderbot | 0 | 1 (npu) | 115 | 166 | 0.9999999 | 1.71e-4 | 8.954e-4 | OK |
| pegasus | 0 | 1 (npu) | 115 | 166 | 0.9999999 | 1.71e-4 | 8.954e-4 | OK |

### 遗留编码器（encoder-only，2 层）

| case | fallback | segments | nodes | IR ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| deberta_v1 | 0 | 1 (npu) | 159 | 179 | 0.9999999 | 2.02e-4 | 8.944e-4 | OK |
| camembert | 0 | 1 (npu) | 69 | 108 | 0.9999999 | 1.71e-4 | 8.414e-4 | OK |
| flaubert | 0 | 1 (npu) | 107 | 135 | 0.9999999 | 3.02e-4 | 1.342e-3 | OK |
| xlm_roberta | 0 | 1 (npu) | 69 | 108 | 0.9999999 | 1.71e-4 | 8.414e-4 | OK |
| xlm_roberta_xl | 0 | 1 (npu) | 67 | 106 | 0.9999998 | 2.55e-4 | 9.638e-4 | OK |
| bert_generation | 0 | 1 (npu) | 57 | 87 | 0.9999999 | 1.91e-4 | 8.164e-4 | OK |

**12/12 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x41_seq2seq_legacy_sweep.json`；ATen lowering 注册表保持 **362** 键。

## 边界记录

- **Marian** 小配置必须显式 `pad_token_id` / `eos_token_id` 位于 vocab 内
  （默认 pad_token_id=58100 > vocab_size=64 会触发
  `AssertionError: Padding_idx must be within num_embeddings`）、并设
  `decoder_start_token_id=0` / `decoder_vocab_size=64`。
- **T5 完整模型**（1 层 encoder+decoder，d_model=64/d_kv=16/d_ff=128）可导出、
  0 前端回退，但 VPUX 编译仍返回 `compile_errors[0]`；沿用 X20 的 T5 编译器
  限制记录，未纳入。
- **Funnel**：`block_sizes` 构造可导出，但 strict export 报
  `PendingUnbackedSymbolNotFound`，strict=False 图中 `mul_` 等节点带未绑定
  符号形状（`Max(0, Min(8, CeilToInt(FloatTrueDiv(zuf0-zuf1))))`），当前静态
  shape 切分无法取其 shape；未纳入。
- **Tapas**：图中由 `scatter_reduce` + `item()` 产生未绑定动态符号 `u0`，
  `view` / `gather` 形状为 `[u0, 8//u0]`，切分阶段报
  `段 4 的输入 gather 没有 shape`；未纳入。
- **Longformer**：`is_global_attn = ...any().item()` 引入数据相关标量控制流，
  且包含大量窗口注意力 slice/copy_；未纳入。
- 未覆盖的 MoE/LSH 等遗留候选仍保持 X40 记录：LongcatFlash / NllbMoe 动态
  expert 循环、GraniteMoe* / JetMoe 旧式动态路由、Reformer LSH、Nystromformer。

## 验收

- `bench/x41_seq2seq_legacy_sweep.py --json docs/x41_seq2seq_legacy_sweep.json`：**12/12 OK**
- `tests/test_xpu_x41_seq2seq_legacy.py`：**12 passed**（12 个整模型 NPU 对拍）
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**535 passed**（380.19s）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**（354.0s）
- ATen lowering 注册表：**362** 键

## 遗留 / 下一阶段候选（X42）

- Funnel / Tapas 未绑定符号形状（unbacked symbols）静态化或导出期常量折叠；
- `LongcatFlash` / `NllbMoe` MoE 动态 expert 循环静态化；
- `GraniteMoe* / JetMoe` 旧式 MoE 动态路由静态化；
- Reformer LSH 路径（`randn`/`argsort`/`scatter_`）与 Nystromformer；
- T5 decoder / VPUX 编译限制；Longformer 全局注意力动态判断；
- 整数 `GatherElements` 大整数域的精确 `Gather` 展平实现；
- topk 双输出合并 pass、qwen3_next seq32/64 VPUX 编译限制、掩码 sum 长上下文 f32 精度路径。
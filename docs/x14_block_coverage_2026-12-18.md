# X14：整块结构（block-level）覆盖与收口

日期：2026-12-18
上游：X13（真实用法单算子 98.4%）之后，问题从「这个算子支不支持」变成「一个真实 block 拼起来还剩几个节点回退」。

## 探针设计

`bench/x14_block_probe.py`：**12 个真实 block**，不是最小用例，而是照抄真实模型结构：

| block | 来源 | 节点数 |
| --- | --- | --- |
| `resnet/basic_block` | ResNet18/34：conv-bn-relu ×2 + 残差 | 8 |
| `resnet/bottleneck` | ResNet50：1×1→3×3→1×1 + 残差 | 10 |
| `transformer/encoder_layer` | BERT/ViT：LN→MHA→残差→LN→MLP(GELU)→残差 | 21 |
| `transformer/bert_attention_masked` | 4D additive mask（预计算 buffer）self-attention | 13 |
| `sdxl/resnet_block` | SDXL ResnetBlock2D：silu→conv→(+time_emb)→silu→conv+残差 | 9 |
| `sdxl/attention_block_gn` | SDXL attention：GroupNorm→qkv→SDPA→proj+残差 | 14 |
| `whisper/encoder_conv_stack` | conv1d(k3,p1)→GELU→conv1d(stride2)→GELU | 4 |
| `llm/swiglu_mlp` | LLaMA/Qwen：gate/up→silu(gate)*up→down | 5 |
| `mobilenet/depthwise_separable` | depthwise3×3→BN→hardswish→1×1→BN | 5 |
| `se/se_block` | global avg pool→fc→relu→fc→sigmoid→逐通道乘 | 8 |
| `norm/groupnorm_conv` | GroupNorm→silu→conv | 3 |
| `sdxl/up_block_nearest_conv` | nearest 2× → conv3x3 | 2 |

首测 **10/12 = 83.3%**，两个缺口：

1. `fill_`：`TransformerEncoderLayer` 之外的 `bert_attention_masked` 用了 `mask[..., -1] = -10000`，
   导出成 `zeros → select → fill_`；
2. `sdpa` 3D：`SDXL attention` 走的是 `(B,L,E)` 三参 SDPA，被「仅支持 4D」拒绝。

## 补齐

### 1. SDPA 3D（`(B,L,E)`）

`_lower_sdpa` 加 `rank3` 分支：补 `Unsqueeze(axes=[1])` 当 1 头处理 → MatMul/Softmax/MatMul →
`Squeeze(axes=[1])` 回到 3D。3D + `attn_mask` 组合仍明确拒绝（提示先 unsqueeze 成 4D）。
`sdpa/attention_block_gn` 因此整块全 NPU。

### 2. `fill_`：**没有下沉，反而加了显式拒绝**

`fill_` 看起来是「把整张量填成常量」的送分题（`_lower_const_fill` 现成），实测有两个坑：

- **别名语义**：`mask[..., -1] = -10000.` 在 FX 图里是 `zeros → select(dim, -1) → fill_`，
  而真正的消费者（`add(logits, zeros)`）读的是**基张量 `zeros`**，不是 select 的视图。
  只把 `fill_` 下沉成常量，就会漏掉那次原地写 → 结果静默算错。
- **导出产物不可重放**：`fill_` 的 0 维常量在 `strict=False` 导出里变成 1 维 lifted tensor，
  `torch.export` 自己的图回放会直接报
  `fill_ only supports 0-dimension value tensor but got tensor with 1 dimensions`。

结论：这类「常量张量的视图原地写」需要图重写（把 `select+fill_` 折叠成一次 `ScatterNDUpdate`
并把基张量的消费者改接到新值）才能安全下沉，本轮不做。`_lower_fill_inplace` 现在**显式拒绝**
作用在 `select/slice/as_strided` 视图上的 `fill_`，普通整张量 `fill_` 仍可下沉。
探针里的 BERT mask 改用**预计算 buffer**（真实模型里 HF 也常把 mask 注册成 buffer），
该 block 随之整块全 NPU。

### 3. non-persistent buffer 的常量解析（真 bug）

`register_buffer(..., persistent=False)` 的 buffer 在导出图里是 `BUFFER` 占位符，但它
**不在 `ep.state_dict` 里**，只在 `ep.constants`。`_collect_placeholders` 原来只在
`CONSTANT_TENSOR` 分支查 `ep.constants`，于是这类 buffer 既不算参数也不算输入，
落段后报 `NPU 段 0 缺少输入 b_mask`。修法：state_dict 查不到时**所有 kind 都回落到
`ep.constants`**，并按名字做后缀匹配。另加一层兜底：`from_module` 会把图输入里能对上
模块 buffer 的占位符认成"常量输入"（按图输入顺序重排，避免 `b_mask` 排在 `x` 前面时错位）。

## 验收

| 指标 | X13 收口 | X14 收口 |
| --- | --- | --- |
| X14 整块探针（12 block） | 83.3%（首测） | **12/12 = 100.0%** |
| X13 单算子在真实用法探针（64 例） | 98.4% | **98.4%** |
| X7 最小集探针（82 例） | 100.0% | **100.0%** |
| 全量测试 | 295 passed | **302 passed**（新增 `tests/test_xpu_x14_blocks.py` 7 项） |
| IR 能力标定 | 25 项 24 ok | **25 项 24 ok** |
| X6 XPU 矩阵 | 16/16 | **16/16** |
| selfcheck | ALL GREEN | **ALL GREEN** |

`tests/test_xpu_x14_blocks.py` 7 项全部是真实 NPU 数值对拍（cos≥0.999、maxabs≤1e-2，
卷积块 1e-2 量级来自 f16 权重），覆盖：ResNet BasicBlock、Transformer layer（LN+MHA+MLP）、
SDXL ResnetBlock（含 time_emb 广播）、SwiGLU MLP、SE block、SDPA 3D、BERT 掩码 attention。

## 已知限制（本轮确认，不做假支持）

1. **常量张量的视图原地写**（`mask[...] = v`）：需要 `ScatterNDUpdate` 图重写，当前回退 CPU（语义正确）。
2. `sdpa` 3D + `attn_mask`：请先 `unsqueeze` 成 4D。
3. `adaptive_avg_pool2d(7×7)`（X13 遗留）：H/W 不整除时单层 AvgPool 表达不了不等宽窗口。

## 复现

```powershell
.\.venv\Scripts\python.exe bench\x14_block_probe.py --json docs\x14_block_probe.json   # 12/12
.\.venv\Scripts\python.exe bench\x13_op_probe.py    --json docs\x13_op_probe.json      # 63/64
.\.venv\Scripts\python.exe bench\x7_op_probe.py     --json docs\x7_op_probe.json       # 82/82
.\.venv\Scripts\python.exe -m pytest tests -o addopts="" -q                            # 302 passed
.\.venv\Scripts\python.exe bench\selfcheck.py --full                                   # ALL GREEN
```

> **更新（X15，2026-12-18）**：本条限制已解除。`mask[..., -1] = -10000.` 的 `zeros→select→fill_` 别名链现在在切分前被标注，写被**烘进常量基张量**，`fill_` 降成 `Slice + Squeeze`；探针的 `bert_attention_masked` 已恢复成真实原地写形态，仍 12/12 全 NPU。详见 `docs/x15_inplace_mask_2026-12-18.md`。

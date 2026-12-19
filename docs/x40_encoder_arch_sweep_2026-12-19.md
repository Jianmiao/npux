# X40：编码器 / 遗留架构扫描（Reformer / RoFormer / DeBERTa-v2 / MPNet / RoBERTa-PreLayerNorm / ELECTRA 单段全 NPU）— 2026-12-19

## 背景与动机

X39 完成 FNet / Chameleon / Gemma3n-Text 后，继续清理 transformers 5.5.4
中的编码器与遗留架构。本轮统一配置 hidden=64、seq=8、2 层、4 头、f16、
weights `normal_(0, 0.05)`，逐个探查并修复，共纳入 6 个架构：

- **Reformer**：`attn_layers=['local', 'local']` 导出期报
  `Tried to erase Node dropout_11 but it still had 1 users`，根因是
  `_inline_grad_enabled_hops` 内联 `wrap_with_set_grad_enabled` HOP 后，
  torch 2.14 的 `graph_signature.output_specs[].arg` 是 `TensorArgument(name=...)`
  包装对象而非 `fx.Node`，旧代码未同步输出规格名，DCE 误删仍被图输出使用的节点。
- **RoFormer**：导出图使用 `aten.reshape_as.default`，ATen 注册表缺失导致
  回退（`reshape_as` 被 cost model 剪掉 `stack` 的连带回退）。
- **MPNet**：注意力掩码链把 `f16[1,8]` 激活与 `i32[1]` 标量常量相加，
  vpux 编译 `Add_79` 报 `VCL INVALID_ARGUMENT`；根因是整数掩码链的浮点端口
  传播不足，标量常量被按 `b.int_mode` 落成 i32。
- **RoBERTa-PreLayerNorm**：编译成功但数值失真（cos 0.9868）。根因是
  non-persistent int64 buffer `token_type_ids`（全 0）经
  `Expand → GatherElements → Cast → Gather(embedding)` 路径时，vpux 的
  `GatherElements` 对整数 data 产错值（i32 输出变成 f16 位模式垃圾，Cast 后
  成 `inf`），导致 token_type 分量变成 0。
- **DeBERTa-v2 / ELECTRA**：小配置直接导出，单段全 NPU。

## 改动

### `npux/frontend/torch_export.py`

- `_inline_grad_enabled_hops` 末尾按节点名建立 `by_name` 映射，同步
  `graph_signature.output_specs[].arg`：
  - `arg` 是 `fx.Node` 时按 `mapping` 替换；
  - `arg` 是 `TensorArgument(name=...)` 包装时按名字从 `by_name` 找到内联后的
    新节点并更新其 `name`（或重建同名包装对象），避免 DCE 误删 dropout 节点。

### `npux/frontend/aten_lowering.py`

- `_lower_reshape` 注册表新增 `reshape_as.default` / `reshape_as` 别名
  （RoFormer 唯一回退点）；ATen lowering 注册表 360 → **362** 键。
- 整数掩码链浮点端口传播（MPNet）：
  - `_lower_binary` 生成 `_operand` 前先对两侧节点调用 `_adopt_float_input`，
    继承上游 `npux_float_dtype`，避免给标量常量落 i32 常量；
  - `_lower_cumsum` 调 `_adopt_float_input`；
  - `_same_shape_copy` 增加 `source` 参数并由 `_lower_type_as` /
    `_lower_alias_copy` 传入；
  - `_lower_to_layout` 的 `src=="bool"` 分支与 `_lower_type_as` 浮点分支写入
    `b.node.meta["npux_float_dtype"] = md`。
- **整数 `GatherElements` 浮点中转**（RoBERTa-PreLayerNorm）：
  `_lower_gather` 检测 data 端口为整型时，先 `Cast` 到当前图的浮点精度
  （f16/f32），执行 `GatherElements` 后再 `Cast` 回 i32；浮点 data 路径不变。
  实测 vpux 直接对 i32 data 做 `GatherElements` 会返回错误位模式（如 [1..8]
  变成 `[0x40000001, ...]` / Cast 后 inf），浮点中转后逐位正确。

## 结果

`bench/x40_encoder_arch_sweep.py`（hidden=64、seq=8、f16、2 层、4 头）：

| case | fallback | segments | nodes | IR ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| reformer (`attn_layers=['local','local']`) | 0 | 1 (npu) | 98 | 112 | 0.9999999 | 3.91e-4 | 1.380e-3 | OK |
| roformer | 0 | 1 (npu) | 118 | 145 | 0.9999999 | 2.04e-4 | 1.125e-3 | OK |
| deberta_v2 | 0 | 1 (npu) | 104 | 123 | 0.9999998 | 2.53e-4 | 1.360e-3 | OK |
| mpnet | 0 | 1 (npu) | 107 | 134 | 0.9999999 | 2.39e-4 | 1.031e-3 | OK |
| roberta_prelayernorm | 0 | 1 (npu) | 70 | 109 | 0.9999998 | 1.86e-4 | 8.384e-4 | OK |
| electra | 0 | 1 (npu) | 62 | 96 | 0.9999999 | 1.44e-4 | 9.320e-4 | OK |

**6/6 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x40_encoder_arch_sweep.json`。

## 边界记录

- Reformer 本轮覆盖 `attn_layers=['local','local']`；LSH 路径仍有
  `randn` / `argsort` / `empty` int64 / `scatter_` 4 个回退节点，未纳入。
- LongcatFlash：`num_key_value_heads` 必须等于 `num_attention_heads` 才能绕过
  `sdpa_attention_forward` 对已是 4 头的 K/V 再 `repeat_kv` 成 8 头的问题（MLA
  场景下 `num_key_value_heads=2, num_attention_heads=4` 会触发）；即使注意力通过，
  `LongcatFlashExperts.forward` 的 `for expert_idx_tensor in expert_hit` 动态循环
  仍让 `torch.export` 报 `GuardOnDataDependentSymNode`。
- NllbMoe 同样卡在 `for expert_idx in expert_hit` 动态循环（表层的
  `_apply(): Couldn't swap Linear.weight` 不是根因）。
- GraniteMoeHybrid / GraniteMoe / GraniteMoeShared / JetMoe 旧式 MoE 路由仍有
  约 90/90/176 回退节点，未纳入；GraniteMoeHybrid 配置需满足
  `mamba_n_heads*mamba_d_head == hidden*mamba_expand`。
- Nystromformer 小配置导出报 `shape '[-1,4,4,16,16]' invalid for input size 512`，
  未处理。
- 整数 `GatherElements` 走 f16 中转时，数值要求整数 data 的取值在 f16 精确
  表示范围（±2048）内；当前覆盖的 token_type / 掩码 / 位置 id 场景满足。更大
  整数域的 gather 后续可改为 `Gather` 展平路径。

## 验收

- `bench/x40_encoder_arch_sweep.py --json docs/x40_encoder_arch_sweep.json`：**6/6 OK**
- `tests/test_xpu_x40_encoder_arch.py`：**8 passed**（6 个整模型 +
  `reshape_as` 别名注册检查 + 整数 gather 浮点中转向量检查）
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**523 passed**（316.15s）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**（332.4s）
- ATen lowering 注册表：**362** 键

## 遗留 / 下一阶段候选（X41）

- `LongcatFlash` / `NllbMoe` 的 MoE 动态 expert 循环静态化；
- `GraniteMoe* / JetMoe` 旧式 MoE 动态路由静态化；
- Reformer LSH 路径（`randn`/`argsort`/`scatter_`）与 Nystromformer；
- 整数 `GatherElements` 大整数域的精确 `Gather` 展平实现；
- topk 双输出合并 pass、qwen3_next seq32/64 VPUX 编译限制；
- 掩码 sum 长上下文 f32 精度路径。
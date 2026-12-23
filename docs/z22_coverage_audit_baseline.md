# Z22 算子覆盖审计基线

- 生成时间：2026-12-23 08:35:18
- 语料模型数：**37**；静态导出成功 **36**；全 NPU（无 fallback 节点）**32**；静态覆盖 **32**
- 节点覆盖：**1965/1996 = 98.4469%**；IR 算子实例覆盖：**2809/2809 = 100.0000%**
- 运行期（`--run`）：尝试 **32**；通过 **30**；`compile_calls==0` **32**；`vcl_loaded==False` **32**
- 失败阶段分布：`{"lowering_unsupported": 4, "zero_unsupported": 2, "dynamic_output": 1}`

## 结论与下一阶段优先级

- **Z 路径主覆盖成立**：顶层 IR 算子实例覆盖 100.00%；T0/T1 共 21 个模型静态与实跑全绿（21/21）。剩余缺口不在 IR 算子本身，而在前端 ATen lowering、参数语义边界与数据依赖动态输出。
- **Z23 参数语义边界（先做，改动小且可直接回归）**：`t2_edge_leakyrelu_alpha`（segment 0 零编译执行失败: UnsupportedOpError: LeakyRelu alpha 当前只支持 0.01，得到 0.2）；`t2_edge_elu_alpha`（segment 0 零编译执行失败: UnsupportedOpError: Elu alpha 当前只支持 1.0，得到 0.5）。
- **Z24 前端 ATen lowering（最大缺口）**：`t2_lstm_small`（aten.lstm.input×1, getitem×1）；`t2_gru_small`（aten.gru.input×1, getitem×1）；`t2_mixtral_moe_l1`（transformers.grouped_mm_fallback.default×2, aten.empty_like.default×1）；`t2_mamba_l1`（_add_batch_dim×17, _remove_batch_dim×7）。
- **Z26 动态输出边界**：`t2_dynamic_nonzero`（export_failed: torch.export 失败: GuardOnDataDependentSymNode: Could not guard on data-dependent expression Ne(2*u0, 0) (unhinted...）。
- **推进顺序**：Z23 先放开 LeakyRelu/Elu 等同类参数化算子的任意 alpha 语义；Z24 补 LSTM/GRU、Mamba batch-dim 辅助算子与 Mixtral grouped_mm/empty_like；Z26 为数据依赖输出建立显式 guard/拒绝边界。
- **回归门禁**：每次修复后复跑本审计，`runtime_ok` 须逐项回升，且 `compile_calls==0`、`vcl_loaded==False`、无 fallback 保持不变；固定 shape 桶只能加速，不得计入覆盖，禁止静默 CPU 数学回退。

## 分 Tier 概览

| Tier | 模型 | 导出成功 | 全 NPU | 静态覆盖 | 节点覆盖 | IR 覆盖 |
|---|---:|---:|---:|---:|---:|---:|
| T0 | 4 | 4 | 4 | 4 | 100.00% | 100.00% |
| T1 | 17 | 17 | 17 | 17 | 100.00% | 100.00% |
| T2 | 16 | 15 | 11 | 11 | 89.90% | 100.00% |

## 逐模型结果

| ID | Tier | Family | 导出 | NPU/FB 节点 | 节点覆盖 | IR 覆盖 | 状态 | 失败阶段 | 运行 | cos / maxabs | 备注 |
|---|---:|---|---:|---:|---:|---:|---|---|---|---|---|
| `t0_sdxl_vae_resblock` | 0 | sdxl_vae | Y | 6/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.00096583 |  |
| `t0_sdxl_vae_attention` | 0 | sdxl_vae | Y | 19/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0018196 |  |
| `t0_sdxl_clip_block` | 0 | sdxl_clip | Y | 7/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0013171 |  |
| `t0_sdxl_unet_conv` | 0 | sdxl_unet | Y | 7/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.00068605 |  |
| `t1_llama_l1` | 1 | llama | Y | 117/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.00029722 |  |
| `t1_qwen2_l1` | 1 | qwen2 | Y | 117/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.00023094 |  |
| `t1_mistral_l1` | 1 | mistral | Y | 124/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.00013404 |  |
| `t1_gemma_l1` | 1 | gemma | Y | 125/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0033875 |  |
| `t1_phi_l1` | 1 | phi | Y | 104/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0024149 |  |
| `t1_bert_l1` | 1 | bert | Y | 40/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0033281 |  |
| `t1_clip_text_l1` | 1 | clip_text | Y | 40/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0028439 |  |
| `t1_bart_decoder_l1` | 1 | bart | Y | 85/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0042336 |  |
| `t1_vit_small` | 1 | vit | Y | 80/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.00028571 |  |
| `t1_swin_small` | 1 | swin | Y | 199/0 | 100.00% | 100.00% | covered | - | OK | 0.999998 / 0.0016336 |  |
| `t1_resnet18_small` | 1 | resnet | Y | 69/0 | 100.00% | 100.00% | covered | - | OK | 0.999999 / 0.010768 |  |
| `t1_mobilenet_v3_small` | 1 | mobilenet | Y | 157/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 5.324e-05 |  |
| `t1_convnext_tiny` | 1 | convnext | Y | 184/0 | 100.00% | 100.00% | covered | - | OK | 0.999999 / 0.0041182 |  |
| `t1_whisper_encoder` | 1 | whisper | Y | 38/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0056307 |  |
| `t1_ast_encoder` | 1 | ast | Y | 33/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0038235 |  |
| `t1_videomae_mini` | 1 | videomae | Y | 30/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0029817 |  |
| `t1_donut_swin` | 1 | donut | Y | 108/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0012153 |  |
| `t2_conv3d_small` | 2 | conv3d | Y | 5/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 6.05e-05 |  |
| `t2_lstm_small` | 2 | lstm | Y | 2/2 | 50.00% | 100.00% | partial | lowering_unsupported | - | - | aten.lstm.input×1; getitem×1 |
| `t2_gru_small` | 2 | gru | Y | 1/2 | 33.33% | 100.00% | partial | lowering_unsupported | - | - | aten.gru.input×1; getitem×1 |
| `t2_mixtral_moe_l1` | 2 | mixtral | Y | 150/3 | 98.04% | 100.00% | partial | lowering_unsupported | - | - | transformers.grouped_mm_fallback.default×2; aten.empty_like.default×1 |
| `t2_mamba_l1` | 2 | mamba | Y | 107/24 | 81.68% | 100.00% | partial | lowering_unsupported | - | - | _add_batch_dim×17; _remove_batch_dim×7 |
| `t2_dynamic_nonzero` | 2 | dynamic_output | N | 0/0 | 0.00% | 0.00% | failed | dynamic_output | - | - | export_failed: torch.export 失败: GuardOnDataDependentSymNode: Could not guard on data-de... |
| `t2_edge_leakyrelu_alpha` | 2 | semantics_edge | Y | 1/0 | 100.00% | 100.00% | failed | zero_unsupported | FAIL(zero_unsupported) | 1.000000 / 0 | segment 0 零编译执行失败: UnsupportedOpError: LeakyRelu alpha 当前只支持 0.01，得到 0.2 |
| `t2_edge_elu_alpha` | 2 | semantics_edge | Y | 1/0 | 100.00% | 100.00% | failed | zero_unsupported | FAIL(zero_unsupported) | 1.000000 / 0 | segment 0 零编译执行失败: UnsupportedOpError: Elu alpha 当前只支持 1.0，得到 0.5 |
| `t2_edge_conv_groups_dilation` | 2 | semantics_edge | Y | 1/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.00032383 |  |
| `t2_edge_conv_transpose` | 2 | semantics_edge | Y | 1/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.00047755 |  |
| `t2_edge_pool_ceil` | 2 | semantics_edge | Y | 1/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.00092006 |  |
| `t2_edge_pad_reflect` | 2 | semantics_edge | Y | 1/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0 |  |
| `t2_edge_upsample_bilinear` | 2 | semantics_edge | Y | 1/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0016623 |  |
| `t2_edge_reduce_tuple_keepdim` | 2 | semantics_edge | Y | 1/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0015159 |  |
| `t2_edge_layernorm_eps` | 2 | semantics_edge | Y | 1/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0.0016774 |  |
| `t2_edge_slice_step` | 2 | semantics_edge | Y | 2/0 | 100.00% | 100.00% | covered | - | OK | 1.000000 / 0 |  |

## Top 未覆盖 ATen 算子（按 fallback 节点出现次数）

| ATen 算子 | 次数 | 涉及模型 |
|---|---:|---|
| `_add_batch_dim` | 17 | t2_mamba_l1 |
| `_remove_batch_dim` | 7 | t2_mamba_l1 |
| `getitem` | 2 | t2_gru_small, t2_lstm_small |
| `transformers.grouped_mm_fallback.default` | 2 | t2_mixtral_moe_l1 |
| `aten.lstm.input` | 1 | t2_lstm_small |
| `aten.gru.input` | 1 | t2_gru_small |
| `aten.empty_like.default` | 1 | t2_mixtral_moe_l1 |

## Fallback 原因类型

| 类型 | 节点次数 |
|---|---:|
| `lowering_unsupported` | 31 |

## Top IR 算子实例

| IR 算子 | 次数 |
|---|---:|
| `Mul` | 385 |
| `Reshape` | 385 |
| `Add` | 261 |
| `Transpose` | 216 |
| `Slice` | 180 |
| `Gemm` | 170 |
| `Unsqueeze` | 157 |
| `Conv` | 111 |
| `Sub` | 94 |
| `Cast` | 77 |
| `LayerNormalization` | 69 |
| `Expand` | 63 |
| `Identity` | 61 |
| `MatMul` | 60 |
| `BatchNormalization` | 54 |
| `Gather` | 51 |
| `Clip` | 43 |
| `Concat` | 39 |
| `Erf` | 35 |
| `Relu` | 33 |
| `Abs` | 30 |
| `Softmax` | 23 |
| `Squeeze` | 22 |
| `Div` | 20 |
| `Pow` | 19 |
| `HardSwish` | 19 |
| `ReduceMean` | 18 |
| `Sqrt` | 17 |
| `Neg` | 14 |
| `Pad` | 14 |

## 明细

### `t2_lstm_small` — lowering_unsupported

- 错误：2 fallback node(s), 2 distinct ATen op(s); IR 2/2
- `aten.lstm.input` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 lstm.input
- `getitem` (`lowering_unsupported`): unsupported_lowering: getitem 的生产者不是 split/chunk/max: lstm.input

### `t2_gru_small` — lowering_unsupported

- 错误：2 fallback node(s), 2 distinct ATen op(s); IR 1/1
- `aten.gru.input` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 gru.input
- `getitem` (`lowering_unsupported`): unsupported_lowering: getitem 的生产者不是 split/chunk/max: gru.input

### `t2_mixtral_moe_l1` — lowering_unsupported

- 错误：3 fallback node(s), 2 distinct ATen op(s); IR 413/413
- `aten.empty_like.default` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 empty_like.default
- `transformers.grouped_mm_fallback.default` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 transformers.grouped_mm_fallback.default
- `transformers.grouped_mm_fallback.default` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 transformers.grouped_mm_fallback.default

### `t2_mamba_l1` — lowering_unsupported

- 错误：24 fallback node(s), 2 distinct ATen op(s); IR 139/139
- `_add_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _add_batch_dim at 0x00000281B1C1DEA0>
- `_add_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _add_batch_dim at 0x00000281B1C1DEA0>
- `_add_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _add_batch_dim at 0x00000281B1C1DEA0>
- `_add_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _add_batch_dim at 0x00000281B1C1DEA0>
- `_remove_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _remove_batch_dim at 0x00000281B1C1DF30>
- `_remove_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _remove_batch_dim at 0x00000281B1C1DF30>
- `_add_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _add_batch_dim at 0x00000281B1C1DEA0>
- `_add_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _add_batch_dim at 0x00000281B1C1DEA0>
- `_add_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _add_batch_dim at 0x00000281B1C1DEA0>
- `_add_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _add_batch_dim at 0x00000281B1C1DEA0>
- `_remove_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _remove_batch_dim at 0x00000281B1C1DF30>
- `_remove_batch_dim` (`lowering_unsupported`): unsupported_lowering: 未适配的 ATen 算子 <function _remove_batch_dim at 0x00000281B1C1DF30>
- … 其余 12 条见 JSON

### `t2_dynamic_nonzero` — dynamic_output

- 错误：export_failed: torch.export 失败: GuardOnDataDependentSymNode: Could not guard on data-dependent expression Ne(2*u0, 0) (unhinted: Ne(2*u0, 0)). (Size-like symbols: u0) consider using data-dependent friendly APIs such as guard_or_false, guard_or_true and statically_known_true. Caused by: (bench\zero_coverage_corpus.py...
- `<export>` (`dynamic_output`): export_failed: torch.export 失败: GuardOnDataDependentSymNode: Could not guard on data-dependent expression Ne(2*u0, 0) (unhinted: Ne(2*u0, 0)). (Size-like symbols: u0) consider using data-dependent friendly APIs such as guard_or_false, gu...

### `t2_edge_leakyrelu_alpha` — zero_unsupported

- 错误：segment 0 零编译执行失败: UnsupportedOpError: LeakyRelu alpha 当前只支持 0.01，得到 0.2

### `t2_edge_elu_alpha` — zero_unsupported

- 错误：segment 0 零编译执行失败: UnsupportedOpError: Elu alpha 当前只支持 1.0，得到 0.5


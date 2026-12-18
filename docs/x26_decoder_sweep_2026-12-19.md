# X26：decoder 类架构第五轮（MoE/MLA dense 层 + 2025/2026 新 dense decoder）（2026-12-19）

## 目标

X25 之后继续扩大 decoder 架构覆盖：

1. 验证大型 MoE/MLA 架构的 **dense 层路径** 能否直接单段全 NPU：
   - `deepseek_v3`（MLA attention + `first_k_dense_replace=1`）；
   - `qwen2_moe`（`decoder_sparse_step=2` 让第 0 层走 dense MLP）。
2. 扫 2025/2026 新 dense decoder 家族：`ministral` / `ministral3` / `gemma4_text` /
   `lfm2_attn`（Lfm2 full-attention 层）/ `xglm`。
3. 不新增 lowering（全部已有算子即可覆盖）；新增 `bench/x26_decoder_sweep.py` 与
   7 项真 NPU 回归测试。

## 结果（统一 1 层 4 头 hidden=64、intermediate=128、seq=8、随机权重 normal_(0,0.05)、f16）

| 用例 | 配置要点 | 回退 | 段 | 节点 | graph_ops | cos | maxabs | rel |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| deepseek_v3_dense | first_k_dense_replace=1，MLA（kv_lora_rank=q_lora_rank=16、qk_rope_head_dim=8、qk_nope=v_head_dim=16） | 0 | 1（全 NPU） | 143 | 184 | 0.9999999 | 1.54e-4 | 6.95e-4 |
| qwen2_moe_dense | decoder_sparse_step=2 → 第 0 层 dense MLP | 0 | 1（全 NPU） | 117 | 154 | 0.9999998 | 2.18e-4 | 9.32e-4 |
| ministral | head_dim=16，kv=2 | 0 | 1（全 NPU） | 124 | 165 | 0.9999998 | 1.79e-4 | 6.90e-4 |
| ministral3 | head_dim=16，kv=2 | 0 | 1（全 NPU） | 127 | 165 | 0.9999999 | 1.61e-4 | 6.24e-4 |
| gemma4_text | full_attention 单层，head_dim=16，global_head_dim=16 | 0 | 1（全 NPU） | 201 | 247 | 0.9999951 | 2.34e-3 | 6.82e-3 |
| lfm2_attn | full_attention 单层，kv=2 | 0 | 1（全 NPU） | 133 | 174 | 0.9999998 | 3.33e-4 | 1.25e-3 |
| xglm | d_model=64、ffn_dim=128、1 层 | 0 | 1（全 NPU） | 68 | 81 | 0.9999999 | 1.76e-4 | 6.96e-4 |

- **7/7 单段全 NPU、0 回退、compile_errors 空**，全部满足 cos ≥ 0.9999、maxabs ≤ 1e-2
  （gemma4_text 余量较小但达标）。
- 配置备注：
  - `DeepseekV3Config` 需显式给足 MLA 维度字段（`kv_lora_rank`/`q_lora_rank`/
    `qk_rope_head_dim`/`qk_nope_head_dim`/`v_head_dim`/`n_group`/`topk_group`）与
    `first_k_dense_replace=1`；`n_routed_experts` 等 MoE 字段为最小占位。
  - `Qwen2MoeConfig` 的 `decoder_sparse_step=0` 在 transformers 层构造时直接
    `ZeroDivisionError`；用 `decoder_sparse_step=2` + 1 层使 `(layer_idx+1)%2!=0` 走 dense。
  - `Lfm2Config` 需 `num_key_value_heads=2`（默认 8 不整除 4 头报错）且
    `layer_types=["full_attention"], full_attn_idxs=[0]`。
  - `Gemma4TextConfig` 传 `layer_types=["full_attention"]`、`global_head_dim=16`、
    `num_global_key_value_heads=2`、`num_kv_shared_layers=0`；`rope_parameters` 里
    保留的 full/sliding 键只触发 warning 不影响。
  - `xglm` 仍触发既有 `ir_export.py:259 f16 cast overflow RuntimeWarning`（已知留档），
    但 0 回退、整网数值达标。

## 验收

- `bench/x26_decoder_sweep.py --json docs/x26_decoder_sweep.json` → **7/7**。
- 新增 `tests/test_xpu_x26_decoder_sweep.py` 7 项。
- 全量 `pytest tests -o addopts="" -q --disable-warnings` → **403 passed**。
- `bench/selfcheck.py --full` → ALL GREEN（3 项 162.2s）。
- ATen lowering 注册表保持 **341** 键。

## 遗留（X27 候选）

- **MoE 路由链未下沉**（`qwen2_moe` sparse 层 / `flex_olmo` / DeepSeek-V3 MoE 层共用）：
  `topk` 静态 shape、`getitem` indices、`argsort`、`empty_like`、`index_put_`、
  `histc`、`transformers.grouped_mm_fallback` 共 ~10 节点回退；当前只能覆盖 MoE 架构的
  dense 层。
- `gemma3n` / `olmo_hybrid` / `zamba2` / `jamba` 等混合 attention+conv/SSM 架构未扫
  （`olmo_hybrid` 至少要求 1 层 linear_attention；Lfm2 混合层的 conv 路径未验证）。
- `gptj`/`bloom`/`falcon_alibi`/`xglm` 的 f16 cast overflow RuntimeWarning 待追源。
- `t5_encoder` vpux `TileActShaveKernelTask` 编译限制继续留档。
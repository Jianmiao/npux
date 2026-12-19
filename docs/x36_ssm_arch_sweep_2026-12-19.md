# X36：SSM / 混合架构第二轮（Mamba、FalconMamba、Bamba、FalconH1、NemotronH、OlmoHybrid）— 2026-12-19

## 背景与动机

X35 完成 Zamba2 混合架构后，继续扫 transformers 5.5.4 的 SSM / 混合架构。
探查发现：

- **Bamba / FalconH1 / NemotronH / OlmoHybrid** 前端本来就是 **0 回退**，
  缺的只是编译 + 单段全 NPU 数值验证；
- **纯 Mamba / FalconMamba** 默认 `use_associative_scan=True` 时，导出图里会留下
  `torch.associative_scan(..., combine_mode="generic")` 展开后的 functorch 管线
  `_add_batch_dim` / `_remove_batch_dim`（以及 `movedim.int`）。这不是普通 ATen
  前向算子——导出图脱离 vmap 上下文后连 PyTorch CPU fallback 都会报
  `Either your tensor may have escaped from inside a function being vmapped`；
  改用配置 `use_associative_scan=False` 后走静态展开的 sequential scan，
  前端 **0 回退**（与 X34 MiniMax 用 `experts_implementation="batched_mm"`
  绕开导出不友好分支同类处理）。

## 改动（`npux/frontend/aten_lowering.py`）

- 新增 `_lower_movedim`，注册 `movedim.int` / `movedim.intlist` 两个 overload：
  - 按 ATen 语义把 source 维抽出、按 destination 位置升序插回，负维按 rank 归一化；
  - 等价于一次 `Transpose`（identity 时退化为同形 `Reshape` copy）；
  - 注册表 **356 → 358** 键。
- 无新增 IR 算子（`Transpose` / `Reshape` 已有）。

## 结果

`bench/x36_ssm_arch_sweep.py`（hidden=64、seq=8、f16、weights
`normal_(0,0.05)`、`attention_dropout=0.0`）：

| case | fallback | segments | nodes | IR ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| bamba_attn_mamba | 0 | 1 (npu) | 274 | 354 | 0.9999988 | 4.45e-4 | 1.624e-3 | OK |
| bamba_mamba_attn | 0 | 1 (npu) | 274 | 354 | 0.9999969 | 5.21e-4 | 2.056e-3 | OK |
| bamba_mamba_only | 0 | 1 (npu) | 311 | 400 | 0.9999970 | 5.38e-4 | 2.432e-3 | OK |
| falcon_h1 | 0 | 1 (npu) | 432 | 554 | 0.9999997 | 2.96e-4 | 1.269e-3 | OK |
| nemotron_mamba_attn | 0 | 1 (npu) | 214 | 290 | 0.9999990 | 4.61e-4 | 2.053e-3 | OK |
| nemotron_mamba_only | 0 | 1 (npu) | 297 | 380 | 0.9999972 | 5.27e-4 | 2.291e-3 | OK |
| olmo_hybrid_linear_full | 0 | 1 (npu) | 376 | 504 | 0.9999877 | 1.90e-3 | 4.378e-3 | OK |
| mamba_seq8 | 0 | 1 (npu) | 132 | 198 | 0.9999999 | 1.60e-4 | 6.346e-4 | OK |
| falcon_mamba_seq8 | 0 | 1 (npu) | 155 | 227 | 0.9999998 | 2.08e-4 | 8.235e-4 | OK |

**9/9 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x36_ssm_arch_sweep.json`。

## 边界记录

- OlmoHybrid 的 HF `validate_architecture` 要求 linear 与 full attention 混合，
  全 linear / 全 full 配置在构造期就被拒绝，因此只测混合形态。
- Mamba / FalconMamba 的默认 `use_associative_scan=True` 导出会引入 functorch
  `_add_batch_dim` / `_remove_batch_dim`，当前按配置要求 `use_associative_scan=False`
  （sequential static scan）；未把这些 vmap 包装算子伪装成普通 ATen lowering。
- Mamba2Config / ZambaConfig 构造期仍触发 HF `StrictDataclassClassValidationError`
  （`validate_architecture` / `validate_layer_type`），本轮未解。

## 验收

- `bench/x36_ssm_arch_sweep.py --json docs/x36_ssm_arch_sweep.json`：**9/9 OK**
- `tests/test_xpu_x36_ssm_arch.py`：**13 passed**（9 个整模型 + movedim
  single/negative/intlist 3 项 + 注册键 1 项）
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**482 passed**
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**
- ATen lowering 注册表：**358** 键

## 遗留 / 下一阶段候选（X37）

- GraniteMoeHybrid mamba+attention：`sort`/`index_add`/`item` 与 mamba SSM 动态分段；
- GraniteMoe / GraniteMoeShared / JetMoe 旧式路由 `tolist`/`item`/`split_with_sizes`；
- Gemma3n / LongcatFlash / NllbMoe 混合架构；Zamba v1 / Mamba2 的 HF 配置校验；
- topk 双输出合并 pass；qwen3_next seq32/64 VPUX 编译限制。
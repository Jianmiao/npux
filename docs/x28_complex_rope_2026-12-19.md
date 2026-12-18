# X28：复数 RoPE 实数化改写 + DeepSeek-V2 MLA dense 层（2026-12-19）

## 目标

清掉 X27 留档的 `deepseek_v2_dense` 复数 RoPE 回退：MLA attention 的 RoPE 在
transformers 5.x 中用 `torch.polar` / `view_as_complex` / 复数 `mul` / `view_as_real`
表达，NPU IR / vpux 没有复数 dtype，原图产生 ~8+ 节点回退并切碎 MLA 段。

## 实现

新增 `npux/frontend/complex_rope.py::apply_complex_rope_rewrite(ep)`，在
`TorchExportRunner.from_module` 中 `_inline_grad_enabled_hops(ep)` 之后、分区之前调用。
遍历 FX 图，把每个 complex64 值映射为 `(real, imag)` 一对实数节点：

- `aten.polar(mag, angle)` → `mag*cos(angle), mag*sin(angle)`（cos/sin 节点名保留
  `cos_`/`sin_` 前缀，后续 X25 `trig_fold` 仍能把静态 RoPE 表折成常量权重）；
- `aten.view_as_complex(x[..., 0:2])` → 对末维两次 `select.int`；
- 复数 `mul` → `(ar*br - ai*bi, ar*bi + ai*br)`；复数 add/sub、×实数标量/张量；
- 复数 `to.dtype` / `to.dtype_layout`（complex→complex）恒等；
- `unsqueeze/reshape/view/expand/transpose/squeeze/slice/select/flatten/contiguous`
  逐分量套用；
- `aten.view_as_real` → `stack([real, imag], dim=-1)`；
- `_assert_tensor_metadata` 清理；无法识别的复数节点保留原样，不破坏其余实数子图。

## 结果

- `bench/x28_decoder_sweep.py` 的 `deepseek_v2_dense`（MLA + `first_k_dense_replace=1`，
  kv_lora_rank=q_lora_rank=16、qk_rope_head_dim=8、qk_nope/v_head_dim=16、kv=4）：
  **0 回退、单段全 NPU（147 节点，graph_ops 196）、compile_errors 空、cos 0.9999999、
  maxabs 1.54e-4、rel 6.95e-4**。
- 微图 `_ComplexRoPEMicro`（polar + view_as_complex + 复数 mul + view_as_real）：
  改写后图中复数 meta 节点清零；NPU 单段全 NPU 0 回退、cos ≥ 0.9999、maxabs ≤ 2e-3。

## 验收

- `bench/x28_decoder_sweep.py --json docs/x28_decoder_sweep.json` → **1/1**。
- 新增 `tests/test_xpu_x28_complex_rope.py` 3 项：复数节点清零、微图 NPU 数值、
  DeepSeek-V2 dense 整网。
- 全量 `pytest tests -o addopts="" -q --disable-warnings` → **409 passed**。
- `bench/selfcheck.py --full` → ALL GREEN（3 项 169.0s）。
- ATen lowering 注册表保持 **341** 键。

## 遗留（X29 候选）

- MoE 稀疏路由链（`topk` 静态 shape、`getitem` indices、`argsort`、`empty_like`、
  `index_put_`、`histc`、`transformers.grouped_mm_fallback`）仍未下沉；
  `qwen2_moe` sparse 层 / flex_olmo / DeepSeek-V3 MoE 层只能覆盖 dense 层。
- 混合 attention+conv/SSM 架构（gemma3n/olmo_hybrid/zamba2/jamba/Lfm2 混合层）未扫。
- `gptj`/`bloom`/`falcon_alibi`/`xglm` 的 f16 cast overflow RuntimeWarning 待追源。
- `t5_encoder` vpux `TileActShaveKernelTask` 编译限制继续留档。
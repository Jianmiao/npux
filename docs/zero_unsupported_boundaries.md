# NPUX 零编译路径不支持边界（Z24-1）

> 更新：2026-12-23 · 对应阶段：Z24 前端 ATen lowering 缺口补齐 / Z25 长尾 / Z26 任意形状、dtype 与动态 shape 压力矩阵 / Z27 覆盖门禁 / Z28 现代新架构语料扩展 / Z29 边界算子收敛
> 原则：**显式报错或显式 fallback，不静默冻结符号维、不静默用 CPU 数学冒充 NPU 覆盖、不以固定 shape 桶冒充通用支持。**

本文件登记当前 Z 零编译路径（`ZeroCompileRuntime` / `TorchExportRunner(zero_compile=True)`）明确不支持的输入或算子形态，以及在这些边界下的实际行为、回归用例与后续归属阶段。新增能力或边界变化时同步更新本文件与 `bench/zero_coverage_audit.py`。

## 1. 动态输入 shape / SymInt（`dynamic_shape_unsupported`）

- **触发**：给 `TorchExportRunner.from_module(..., dynamic_shapes=...)` 传入 `torch.export.Dim`/`Dim.AUTO` 等动态约束，或导出图的输入 placeholder 的 `meta["val"].shape` 含 `SymInt` / 非静态整数维。
- **原因**：NPU IR 的 `shape` 属性是具体静态整数列表；前端 lowering 及各通用内核的 tile 规划按静态 shape 构造，`dynamic_shapes` 符号维目前未做 SymInt 传播与动态 tile 规划。`TorchExportRunner` 的“动态 shape”能力仍由**按实际输入 signature 分桶重新 export**（`_run_bucket`）承担，而不是单个 Symbolic IR 图。
- **行为**：
  - `dynamic_shapes` 会原样传给 `torch.export.export`（不再静默忽略）；
  - 若导出图输入 placeholder 含符号维，`partition_exported` 显式抛 `TorchExportError("dynamic_shape_unsupported: ...")`；
  - `strict=False`：`from_module` 捕获后返回纯 PyTorch eager runner，`runner.degraded is True`，`runner.degrade_reason` 以 `dynamic_shape_unsupported:` 开头，并指向本文件；
  - `strict=True`：直接抛 `TorchExportError`，信息含 `dynamic_shape_unsupported:`；
  - `bench/zero_coverage_audit.py` 静态审计将这类导出失败归入 `export_unsupported`，不会计为静态/NPU 覆盖。
- **与数据依赖中间符号的区别**：`nonzero`/`unique`/动态长度 `repeat_interleave` 等导出成功时会在**中间节点**留下未绑定符号 `u0`（输入 shape 仍静态）；它们不按本条一刀切，而由 X57 逐节点 lowering 标成 `dynamic_output_shape` 显式 fallback（见第 2 节路径 A），避免误伤常量 repeats 的 `repeat_interleave` 全 NPU 特化。
- **不做**：不把 `SymInt` 静默 `int(d)` 冻结成 example shape（旧逻辑会误判为可编译静态图）；不为动态 shape 建枚举桶。
- **后续归属**：Z26 任意形状/dtype/动态 shape 压力矩阵（`torch.export dynamic_shapes` 多组 SymInt）；若后续实现动态 shape IR，需要取消此显式拒绝前必须先补符号 shape 传播与动态分块测试。

## 2. 数据依赖动态输出（`dynamic_output`）

- **触发**：输出张量形状由运行时数据值决定的算子/写法，典型：
  - `torch.nonzero(...)`（含 `as_tuple=True/False`，输出行数 `u0` 未定）；
  - `torch.unique(...)` / `unique_consecutive(...)`；
  - 动态长度的 `repeat_interleave`（`output_size` 未指定且由输入值决定）、`masked_select`/布尔索引等数据相关长度输出；
  - 依赖上述张量 `numel()`/shape 的 Python 分支（如 `if idx.numel() ...`）。
- **路径 A（导出成功，X57 诊断/fallback）**：`torch.export` 能保留中间 `u0` 时，lowering 把这些数据依赖输出节点及其 `getitem` 代理标为 `LoweringDynamicOutput` → `TorchExportPlan` 显式 fallback，`dynamic_output_fallbacks` 记录算子名/原因，`runner.summary()` 可见；常量 repeats 的 `repeat_interleave` 由 `_lower_repeat_interleave` 按常量 repeats 推出静态输出形状并 lower 为 Gather（全 NPU）。此路径 runner 正常可编译，不会伪装成全 NPU 覆盖。
- **路径 B（导出失败，`from_module` 显式边界）**：上述张量参与 Python 分支导致 `torch.export` 抛 `GuardOnDataDependentSymNode: Could not guard on data-dependent expression ...` 且错误含 `Size-like symbols: u0`（非 `none`）：
  - `strict=False`：`from_module` 识别后返回纯 PyTorch eager runner，`runner.degraded is True`，`runner.degrade_reason` 以 `dynamic_output:` 开头并包含 `docs/zero_unsupported_boundaries.md` 指引；`runner.run(...)` 与 eager 逐位一致；
  - `strict=True`：抛 `TorchExportError`，信息以 `dynamic_output:` 开头；
  - 普通数据依赖分支（`if h.sum() > 0`，无输出尺寸符号，`Size-like symbols: none`）仍归 `export_failed:`，不混入本条。
  - 审计工具：`bench/zero_coverage_audit.py` 归入 `dynamic_output`，不计入静态覆盖/全 NPU。
- **回归用例**：`bench/zero_coverage_corpus.py::t2_dynamic_nonzero`（路径 B）；`tests/test_xpu_x57_dynamic_output.py`（路径 A 的 nonzero/unique/masked_select/bincount/repeat_interleave 特化与 fallback 诊断）；`tests/test_zero_z24_boundaries.py::test_dynamic_output_nonzero_explicit_boundary`。
- **后续归属**：Z26 动态 shape 压力矩阵继续登记更多样例；若后续要支持，需在 IR/运行时引入显式动态输出长度与 guard，不得用固定最大长度桶静默截断。

## 3. functorch / vmap 高阶边界

- **支持**：导出图中非嵌套的 `_add_batch_dim` / `_remove_batch_dim` 区域（`torch.vmap` 包裹逐元素/可广播运算，如 Mamba 的 pointwise associative scan 组合），在 `npux/frontend/vmap_batch.py` 标注为显式前导批次维，并由 `aten_lowering.py` 的 `_add_batch_dim`/`_remove_batch_dim` lower 成 `Identity`/`Transpose`，中间节点按显式批次维广播。
- **不支持并显式回退**：
  - 嵌套 vmap（一个标记为 active 的隐藏批次张量再进入 `_add_batch_dim`）；
  - 同一节点混入不同 batch size/level 的 vmap 批次域；
  - `_remove_batch_dim` 参数与区域不一致、输出 meta 形状与插回批次维不一致；
  - 隐藏批次张量未经过 `_remove_batch_dim` 直接逃逸为图输出；
  - vmap 区域出现非静态输出形状。
- **行为**：`apply_vmap_batch_rewrite` 对上述情况整体撤销全部 `npux_vmap_*` 标注并返回 0；对应 `_add_batch_dim`/`_remove_batch_dim` lowering 抛 `LoweringUnsupported`，图中形成显式 fallback 段（审计可见 `lowering_unsupported`，不伪装成覆盖）。不会半改写导致形状错配。
- **回归用例**：`tests/test_zero_z24_frontend_lowering.py::test_vmap_batch_dim_explicit_zero_compile`（`in_dims`/`out_dims` 0/1/2/3 组合）；Mamba 语料 `t2_mamba_l1` 静态/实跑全通过。

## 4. `aten.lstm.input` / `aten.gru.input` 分解边界

- **支持**：推理态 `train=False`、静态序列长度/批量/隐藏维、任意 `input_size/hidden_size`、`num_layers>=1`、`bidirectional=True/False`、`bias=True/False`、`batch_first=True/False`，通过 `npux/frontend/rnn_decomp.py` 在导出期按时间步展开为现有 ATen 算子（`linear/select/slice/sigmoid/tanh/mul/add/sub/transpose/stack/cat`）再走通用 lowering。
- **不支持并回退**：
  - `train=True`（训练态及 dropout 训练语义）或含动态序列长度的 RNN：分解函数抛 `NotImplementedError`，`apply_rnn_decomposition` 捕获并返回原图，节点保留为 `aten.lstm.input` / `aten.gru.input` → 显式 `lowering_unsupported` fallback；
  - 极小/空序列 `seq_len=0` 未作为推理 RNN 支持目标（导出/分解失败则保持显式 fallback）。
- **回归用例**：`tests/test_zero_z24_frontend_lowering.py::test_lstm_general_decomposition_zero_compile`、`test_gru_general_decomposition_zero_compile`（bias×batch_first、双向×多层）；语料 `t2_lstm_small` / `t2_gru_small` 实跑通过，`compile_calls=0`、无 fallback 段。

## 5. `transformers.grouped_mm_fallback` 边界

- **支持**：静态 `S`（总 token 行数）、静态专家数 `E = weight.shape[0]`、静态 `Din/Dout`，`weight (E,Din,Dout)`、`input (S,Din)`、`offs (E,)`（运行时累计 token 数 int32/int64，允许空专家与尾部空组）。实现为每专家 `Masked MatMul + 累加`（`npux/frontend/aten_lowering.py::_lower_grouped_mm_fallback`），不依赖动态切片/数据相关形状。
- **不支持并回退**：`input` 非 2D、`weight` 非 3D、`offs` 非 1D、`E != offs.shape[0]`、`Din` 与 weight 输入维不一致、`S<=0` / `Dout<=0` → `LoweringUnsupported` 显式 fallback；`E` 极大时逐专家循环会线性放大 IR 节点数（当前仅按正确性验收，Z26/Z27 再评估性能/上限）。
- **回归用例**：`tests/test_zero_z24_frontend_lowering.py::test_grouped_mm_fallback_zero_compile`（含空专家/尾部空组）；Mixtral 语料 `t2_mixtral_moe_l1` 实跑通过，`compile_calls=0`、无 fallback 段。

## 6. 既有控制流与其它边界

- 导出图含 higher-order 控制流（`torch.cond`/`torch.while_loop`/`higher_order.*` 等）或 `torch.export` 无法导出的数据相关 Python 分支：沿用既有策略，`from_module` 返回 eager runner（`degrade_reason` 以 `control_flow:` 或 `export_failed:` 开头），`strict=True` 抛 `TorchExportError`；不属于 NPU 覆盖。
- 零编译固定内核 manifest 未命中的算子走 `ZeroCompileRuntime` 通用分解/通用 kernel 路径；无法覆盖时抛 `UnsupportedOpError` 或记录为显式 fallback 段，**不静默调用 PyTorch CPU 数学冒充 NPU 执行**。
- 固定 shape 桶/固定内核只做加速，不计入覆盖率；覆盖口径以 `bench/zero_coverage_audit.py` 的静态 node/IR 覆盖 + `--run` 零编译实跑对拍为准。

## 7. 当前审计快照（Z24 收口）

- 语料：37 个模型；静态导出成功 36（唯一失败为 `t2_dynamic_nonzero` → `dynamic_output`）；全 NPU 36/36；节点覆盖 **2260/2260=100%**；IR 实例覆盖 **3235/3235=100%**。
- 运行期 `--run`：尝试 36、通过 **36**；`compile_calls==0` **36/36**；`vcl_loaded==False` **36/36**；失败阶段仅 `{"dynamic_output": 1}`。
- 新增回归：`tests/test_zero_z24_frontend_lowering.py` 覆盖 RNN 多形态、vmap 批次维、grouped_mm、动态 shape/动态输出边界；Z 路径与全量 pytest 结果记录于 `docs/goal.md` / `docs/roadmap.md` / `docs/z22_operator_coverage_plan.md`。
- Z25 刷新（2026-12-23，`artifacts/_z25_full_audit.*`）：37 模型中静态导出 36、全 NPU 36/36、节点 2260/2260、IR 实例 3235/3235、`--run` 36/36、`compile_calls==0` 36/36、`vcl_loaded==False` 36/36，与 Z24 一致无回退；Z25 新增 lowering 的剩余边界见第 8 节。
- Z26 刷新（2026-12-23，`artifacts/_z26_full_audit.*`）：37 模型中静态导出 36、全 NPU 36/36、节点 2260/2260、IR 实例 3235/3235、`--run` 36/36、`compile_calls==0` 36/36、`vcl_loaded==False` 36/36，与 Z25 一致无回退；Z26 压力矩阵新增边界见第 9 节。
- Z27 覆盖矩阵刷新（2026-12-23，`bench/coverage_gate.py --full`）：37 模型导出 36、全 NPU 36/36、节点 2260/2260、IR 实例 3235/3235、R_exec 36/36、`compile_calls==0` 36/36、`vcl_loaded==False` 36/36；唯一显式边界 `t2_dynamic_nonzero`（`dynamic_output`）仍在矩阵边界清单中，完整逐模型 C_ir/R_exec/A_acc/耗时/内存见 `docs/zero_coverage_matrix.md`。
- Z28 覆盖矩阵刷新（2026-12-23，`bench/coverage_gate.py --full`，`artifacts/_z28_gate_full.json`）：新增 15 个现代 LLM/多模态/CNN/音频架构后共 **52 模型**，导出 **51**、全 NPU **51/51**、节点 **4598/4598=100%**、IR 实例 **10381/10381=100%**、R_exec **51/51**、`compile_calls==0` 51/51、`vcl_loaded==False` 51/51、最小 cos **0.99999805**、最大 maxabs **0.01159257**；唯一显式边界仍为 `t2_dynamic_nonzero`（`dynamic_output`），无新增静默回退或边界。

## 8. Z25 剩余 ATen 长尾算子（Z29 已收口）

Z29 已把以下原显式 fallback 的边界算子全部收敛为零编译通用路径（详见第 10 节）：

- **`aten.nan_to_num` / `nan_to_num_`**：新增 IR `NanToNum`，支持 f16/f32 默认上下界与编译期自定义 `nan/posinf/neginf`。
- **`aten.fft_rfft` / `aten.fft_irfft` / `aten.stft` + `real/imag/abs/conj/view_as_real`**：导出期 `npux/frontend/complex_fft.py` 改写成实数 DFT 矩阵乘（复用 MatMul/Arange/Cos/Sin 等既有 IR 算子），支持任意 dim、n 补齐/截断、Norm backward/forward/ortho、STFT 窗函数/normalized/onesided。
- **`aten.grid_sampler` / `grid_sampler_2d` / `grid_sampler_3d`**：新增 IR `GridSample`，支持 2D/3D、bilinear/nearest（2D 另含 bicubic）、zeros/border/reflection、align_corners 任意组合。
- **`aten.index_reduce` / `index_reduce_`**：新增 IR `IndexReduce`，支持 `prod/mean/amax/amin` 与 `include_self=True/False`。
- **外部 bool placeholder 作为 `masked_fill`/`where`/比较链输入**：导出期标记为数值 0/1 掩码输入（f16 承载），前端 `_mask_operand` 直接引用，不再整节点 fallback。

当前仍保留的显式边界：

- **FFT/STFT 复数结果直接作为图输出或参与未列出的复数逐元素运算**：`apply_complex_fft_rewrite` 在改写前整体校验，不满足 `real/imag/abs/conj/view_as_real` 消费链时返回 0 不改图，原复数节点保留走显式 fallback（不静默破坏语义）。
- **超大 FFT**：rfft/irfft 的 DFT 矩阵规模 `k * n > 1 << 22`（约 4M 元素）时不改写，保留显式 fallback，避免展开出超大常量/中间张量。
- **`grid_sample` 3D bicubic**：PyTorch 3D 仅支持 bilinear/nearest；3D 传 bicubic 在运行时抛 `UnsupportedOpError`，形成显式 fallback 段。
- 其余仍无通用 lowering 的未注册 ATen 继续由 `partition_exported` 切成显式 fallback 段（`lowering_unsupported`），不会静默走 CPU 数学冒充 NPU。

## 9. Z26 任意形状 / dtype / 动态 shape 压力矩阵边界

- **直接 `bfloat16` 输入 placeholder**（Z29 已支持）：导出期 `npux/frontend/bf16_boundary.py::apply_bf16_boundary_promotion` 把 bf16 节点 meta、dtype 字面量、state_dict 权重/常量统一提升为 f32，输入边界按数值转 f32、图输出按原 bf16 dtype 还原；`TorchExportRunner(zero_compile=True)` 走零编译 NPU 路径，不再因 bf16 直接输入整节点 fallback。大动态范围标量乘（如 `[1e5, -3e5, 1e-9] * 2.0`）由运行时 `_mul_scalar_safe` 在结果触 f16 范围时走 f32 host 精确保底，仍保持逐位一致。**BF16 严格语义仍走既有 FP16 存储 + 逐算子 BF16 RNE 模拟路径**（`ZeroCompileRuntime.execute(..., bf16_round=True)` / `ZeroSDXLUNet` 默认口径）。回归：`tests/test_zero_z29_boundary_ops.py::test_direct_bf16_input_boundary`、`tests/test_zero_z26_shape_dtype_matrix.py::test_bf16_direct_input_explicit_fallback_boundary`（已更新为全 NPU 断言）。
- **`dynamic_shapes` 多组 SymInt**：传入 3 个 `torch.export.Dim` 显式 `dynamic_shape_unsupported:` 拒绝；`strict=False` 返回 eager runner（`degraded=True`）并对多组新形状逐位一致，`strict=True` 抛 `TorchExportError`。回归：`test_dynamic_shapes_multi_symint_explicit_boundary`（模块使用显式 `forward(self, x)`，避免顶层参数名不匹配时退化成 `export_failed`）。
- **外部 `bool` placeholder 掩码**（Z29 已支持）：导出期 `_annotate_mask_nodes` 允许非图输出的外部 bool placeholder 在全部真实用户都是掩码消费者（`masked_fill`/`where`/比较链）时标记为 f16 数值 0/1 输入；`aten_lowering._mask_operand` 直接引用，不再整节点 fallback。未被标记的 bool placeholder 或作为图输出的 bool placeholder 仍显式报 unsupported/fallback。回归：`test_internal_bool_mask_zero_compile`、`test_external_bool_placeholder_explicit_boundary`（已更新为全 NPU 断言）、`tests/test_zero_z29_boundary_ops.py::test_external_bool_placeholder_mask`。
- **归约动态范围处理口径**：`_reduce_with_axes` 对 `sum`（含 `mean` 的求和阶段）使用 2 的幂范围归一 + host `ldexp` 还原，修复极小值（`1e-20` 求和）被近似 f16 flush 成 0 与超大和溢出；`ReduceProd` 不做逐元素 2 的幂缩放（乘性缩放会按归约宽度指数放大/缩小乘积本身），保留既有近似 f16 语义，只验证常规乘积与含零乘积不退化。
- **归一化大除数/大偏移**：`_div_scalar_safe` 先把分子数量级归一到 `[16384, 32768)`，分块除后若数量级跌到 `< 0.0625` 再回升并累计还原指数，最终 host `f64` `ldexp` 还原；修复 `LayerNorm(width=900, offset=1000, scale=10)` 方差求和 `≈90745` 除以 900 时被近似 f16 溢出成 `inf` → 输出全 0 的问题。压力矩阵实测 `cos=0.999885 / maxabs=0.0444`，`GroupNorm(4,8,31×47, offset=-200, scale=5)` `cos=0.999938 / maxabs=0.0261`，均为有限值、`compile_calls=0`。回归：`test_layernorm_groupnorm_large_divisor`、`test_reduce_underflow_and_large_sum_finite` 及既有 `test_norm_large_scalar_divisor_f16_safe_zero_compile`。
- **固定内核只加速**：width=64 LayerNorm / width=256 Softmax 命中预编译 blob；width=900 LayerNorm / width=257 Softmax 未命中自动走通用分解，均 `compile_calls=0`、数值达标。回归：`test_fixed_kernel_fast_path_and_generic_miss_zero_compile`。

## 10. Z29 边界算子收敛（2026-12-23）

- **新增 IR 算子（71 个）**：`NanToNum`、`IndexReduce`、`GridSample`；前端 lowering 注册表 **579 键**。
- **新增回归**：`tests/test_zero_z29_boundary_ops.py` 共 **60 项**：`nan_to_num` 默认/自定义/原地；`index_reduce` dim 0/1 × prod/mean/amax/amin × include_self；`grid_sample` 2D 18 组 + 3D 12 组（模式×padding×align）；外部 bool placeholder `masked_fill`/`where`；rfft/irfft 三 norm + n 补齐/截断/dim/3D/复数消费者、STFT window/normalized/onesided/center=False/win_length；直接 bf16 Linear/Mul 边界。全部 `compile_calls==0`、`fallback_segments==[]`、`coverage==1.0`。
- **覆盖门禁**：`bench/coverage_gate.py --quick` PASS；`--full --json artifacts/_z29_gate_full.json --matrix docs/zero_coverage_matrix.md` PASS：52 模型导出 51、全 NPU 51/51、节点 4598/4598=100%、IR 实例 10381/10381=100%、`--run` 51/51、`compile_calls==0` 51/51、`vcl_loaded==False` 51/51，唯一显式边界仍为 `t2_dynamic_nonzero`（`dynamic_output`）。
- **全量回归**：`pytest tests` **1169 项：1168 passed / 1 skipped / 0 failed，exit=0**（900.3 s，`artifacts/_z29_pytest_all2.log`、`artifacts/_z29_pytest.xml`）；同步将 X4 未知算子样例改为 `special_bessel_j0`、X8 外部 bool 掩码旧 fallback 断言更新为全 NPU 断言；`bench/selfcheck.py --full` **ALL GREEN 3 项 913.3 s**（单测 903.5 s / torch.export 桥接 PoC 6.8 s / IR→VCL→NPU 最小闭环 3.0 s，均 exit=0，`artifacts/_z29_selfcheck_full.log`、`bench/selfcheck.json`）。
- **仍保留的显式边界**：见第 8 节（FFT 复数直接输出/未列复数消费者、超大 FFT `k*n > 1<<22`、3D bicubic `grid_sample`）。
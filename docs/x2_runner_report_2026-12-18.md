# X2 执行报告：TorchExportRunner 2.0（2026-12-18）

对应计划：`docs/xpu_integration_plan.md` X2。状态：**完成**。

## 1. 完成项

| 工作项 | 实现 |
|---|---|
| 参数/缓冲预置 | 构造时一次性 `state_dict` → fallback 设备（含 buffer/constant tensor）；`run` 稳态直接引用 `_params_on_device`，`summary()["param_moves_per_run"] == 0`；`from_module` 拒绝 `module.training=True`（传 `allow_training=True` 可显式放行）；`run` 内部统一 `torch.no_grad()` |
| fallback 整段执行 | `_build_fallback_callable` 把连续 fallback 节点构造成 FX `GraphModule`（一段一次调用）；支持多输入、tuple/list/dict 嵌套输出（`ep.call_spec.out_spec` 还原 pytree）；GraphModule 构建/执行失败自动退回逐节点 |
| 边界传输 | `_BoundaryStager`：XPU fallback 使用 pinned host buffer（`torch.empty(..., pin_memory=True)`），CPU fallback 直接 numpy 视图；输出 `to(device, copy=True)` 不与复用 staging buffer 共存储；`last_trace` 记录 `compute_ms`/`stage_in_ms`/`stage_out_ms`/`boundary_ms`/`staging` |
| 成本感知切分 | `partition_exported(..., cost_aware=True)`：夹在 fallback 之间的 NPU 孤岛按 `节点数 × 0.5ms` vs `边界数 × 0.5ms` 估算，收益小于代价（默认即单节点孤岛）并回 fallback，原因 `cost_model_pruned`；可关 |
| 编译缓存与失败回退 | 进程内 `_COMPILE_CACHE`（最多 32 条 blob）key = 图结构+权重字节+shape/dtype+`NPUX_EXTRA_OPTIONS`/`NPUX_COMPILE_DTYPE`；命中走 `NpuBackend.load_blob` 重新加载独立 zeGraph；`compile` 失败（含 NPU 不可用）非 strict 时整体降级全 fallback 并记录 `compile_errors`/`degrade_reason`，`strict=True` 抛 `TorchExportError` |
| API 收口 | `TorchExportRunner.from_module(model, example_inputs, fallback_device="auto"|"xpu"|"cpu", strict=False, ...)`；`summary()` 返回切分、npu_ratio、编译耗时、缓存命中、blob 大小、边界耗时、参数预置、last_trace 等 |

## 2. 验证结果（仓库 venv CPU fallback 与 ComfyUI embedded XPU fallback）

### 2.1 四基准模型（`bench/bench_xpu_models.py --device cpu|xpu --iters 5`）

| 模型 | fallback=cpu NPU 节点 | fallback=xpu NPU 节点 | maxabs（两环境一致） | cos（两环境一致） | trace |
|---|---|---|---|---|---|
| TinyNet | 5/6 | 5/6 | 2.44e-4 | 0.99999983 | `npu→fallback(sin)→npu` |
| TinyConvBlock | 6/6 | 6/6 | 8.82e-4 | 0.99999978 | `npu` |
| TinyResBlock | 7/7 | 7/7 | 1.82e-3 | 0.99999993 | `npu` |
| TinyDecoderBlock | 24/24 | 24/24 | 1.44e-3 | 0.99999994 | `npu` |

hybrid 包装（模型前后各加 `sin`）在 cpu/xpu 下均通过：TinyNet `fallback→npu→fallback→npu→fallback`，其余三模型 `fallback→npu→fallback`，cos ≥ 0.9999997。

### 2.2 边界 staging 基线

- CPU fallback：每模型总边界 staging **0.041–0.087 ms**（直接 numpy 视图，不占 pinned）。
- XPU fallback：每次 NPU 段 `staging=True`（pinned host buffer 生效）；TinyNet 稳态 20 次总边界耗时 median **0.416 ms**（min 0.337 / max 1.067；包含 2 个 NPU 段各一次输入+输出 staging，单方向约 0.1 ms），benchmark 实测 0.20–0.45 ms。目标 ≤0.5 ms 达标（按每模型全部边界合计口径；单次边界更小）。
- 参数稳态搬运：`param_moves_per_run = 0`（CPU 环境直接共享 state_dict 张量；XPU 环境构造时各搬一次，`param_bytes_on_device` 在 `summary()` 记录）。

### 2.3 自动化测试（`tests/test_xpu_x2_runner.py` 新增 7 项）

- `test_training_mode_is_rejected`：训练态 `from_module` 抛 `TorchExportError`。
- `test_runner_summary_and_fallback_graphmodule`：fallback 段生成 GraphModule；`summary()` 字段完整；稳态 `param_moves_per_run=0`；trace 含边界/计算耗时；cos/maxabs 通过。
- `test_cost_aware_pruning_merges_single_node_island`：`sin→relu→cos` 中单节点 NPU 孤岛被剪为全 fallback；`cost_aware=False` 保留 `fallback→npu→fallback`；输出与 PyTorch 一致 ≤1e-6。
- `test_compile_failure_degrades_to_fallback_and_strict_raises`：注入 `compile_blob` 异常后非 strict 自动全 fallback、输出逐元素相等（≤1e-6）、trace 全 fallback；strict 抛 `TorchExportError`。
- `test_compile_cache_hits_on_second_runner`：相同结构+权重的第二个 runner `compile_blob_calls` 不增加、cache_hits>0、输出差 0.0。
- `test_multi_output_tuple_result` / `test_multi_input_nested_dict_output`：tuple 与 dict+tuple 嵌套输出、多输入均正确还原。

## 3. 验收核对

| 验收项 | 结果 |
|---|---|
| TinyNet/TinyConv/TinyDecoder/TinyResBlock 在 cpu 与 xpu fallback 下通过 | ✓（bench 双环境全 OK，数值逐位一致） |
| 稳态 `last_trace` 可见 `NPU → fallback → NPU`，重复运行无参数重复搬运 | ✓ TinyNet trace `npu→fallback→npu`，`param_moves_per_run=0` |
| 单次边界 host staging ≤ 0.5 ms（Tiny 实测记录基线） | ✓ CPU 0.04–0.09ms/模型；XPU 0.20–0.45ms/模型（median 0.416ms，单方向约 0.1ms） |
| 编译失败注入自动回退并得到与纯 PyTorch 相同输出 | ✓ maxabs=0 |
| 全量 `pytest tests` 全绿、`bench/selfcheck.py --full` 全绿 | ✓ **129 passed**（X1 122 + X2 新增 7）；selfcheck ALL GREEN 3 项（36.5s/5.8s/2.6s） |

## 4. 下一步

进入 X3：权重与内存守住初衷（磁盘零新增/无 weights.bin/QDQ 路径门禁、峰值 host 内存实测、精度 cast 规则与内存共享记录）。
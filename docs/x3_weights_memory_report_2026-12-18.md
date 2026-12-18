# X3 执行报告：权重与内存守住初衷（2026-12-18）

对应计划：`docs/xpu_integration_plan.md` X3。状态：**完成**。

## 1. 完成项

| 约束 | 实现 |
|---|---|
| 权重仅来自 `state_dict`，只保留一份 host 数组 | `_as_weight_array`：CPU 连续 f32/f16/int 等直接返回 `tensor.numpy()` 共享视图（`np.shares_memory` 为真），NPU IR 权重引用同一块 host 内存；不写任何权重文件 |
| 非连续/非 CPU 临时拷贝编译后释放 | 非连续或 XPU 权重生成连续 numpy 副本时记入 `weight_stats.copied_weight_names`；`TorchExportRunner.compile()` 成功（或降级）后 `_release_weight_copies()` 从 NPU IR 图弹出副本，`summary()` 记录 `weight_host_copy_bytes_peak/released/live` |
| 精度路径不静默截断 | `aten_lowering.lower_aten` 增加输入 dtype 守卫：仅允许 f32/f16/int64/int32/int8/uint8/bool；bf16/f64/complex 直接 `LoweringUnsupported` 回退 PyTorch；`_to_copy` 混合精度 cast 本身仍只支持同精度 alias，不同精度 cast 回退；非白名单权重 dtype 不进入 `weight_arrays`，在 `summary().unsupported_weight_dtypes` 记录 |
| 内存/磁盘可观测 | `summary()` 新增 `weight_total_bytes`、`weight_host_view_bytes`、`weight_host_copy_bytes_peak/released/live`、`unsupported_weight_dtypes`、`device_extra_weight_bytes`、`staging_bytes_peak`、`peak_extra_host_bytes`、`disk_weight_bytes_written=0`、`weight_files_written=0` |
| 无 ONNX/OpenVINO、无 weights.bin/QDQ 路径 | X 系列前端（`torch_export.py`/`aten_lowering.py`/`benchmarks.py`/`bench_xpu_models.py`）静态门禁测试确认无 `weights.bin`、`write_bytes/write_text/np.save/save_graph`、`weightpack/quant/qdq` 引用；运行时工作目录零新增文件、磁盘增量 0 |

## 2. 实测数据（`bench/bench_x3_memory.py`，四基准模型）

### 2.1 CPU fallback（仓库 venv，torch 2.14.1+cpu）

| 模型 | weight_total | host view | copy peak / live | staging peak | peak extra host | disk files / bytes | 稳态 RSS Δ（模型间） |
|---|---|---|---|---|---|---|---|
| TinyNet | 848 B | 848 B | 0 / 0 B | 0 B | 0 B | 0 / 0 | 首次 168.8 MB（含 NPU runtime 初始化） |
| TinyConvBlock | 9216 B | 9216 B | 0 / 0 B | 0 B | 0 B | 0 / 0 | 11.74 MB |
| TinyResBlock | 4800 B | 4800 B | 0 / 0 B | 0 B | 0 B | 0 / 0 | 10.89 MB |
| TinyDecoderBlock | 34176 B | 34176 B | 0 / 0 B | 0 B | 0 B | 0 / 0 | 12.07 MB |

### 2.2 XPU fallback（ComfyUI embedded python，torch 2.13.0+xpu）

| 模型 | host view | copy peak / live | staging peak（pinned） | peak extra host | device extra weight（一次拷贝） | disk files / bytes |
|---|---|---|---|---|---|---|
| TinyNet | 848 B | 0 / 0 B | 96 B | 96 B | 848 B | 0 / 0 |
| TinyConvBlock | 9216 B | 0 / 0 B | 128 B | 128 B | 9216 B | 0 / 0 |
| TinyResBlock | 4800 B | 0 / 0 B | 4096 B | 4096 B | 4800 B | 0 / 0 |
| TinyDecoderBlock | 34176 B | 0 / 0 B | 2048 B | 2048 B | 34176 B | 0 / 0 |

- 四模型权重全部是 host 共享视图：额外 host 权重复制 **0 B**；XPU 侧仅保留 fallback 运行所需的单份设备参数副本（`device_extra_weight_bytes`），不是 host 双份，也没有写入磁盘。
- 首次模型 RSS 增量包含 NPU/XPU runtime + Python 初始化；后续模型稳态 RSS 增量 11–13 MB，无随权重线性翻倍的隐藏拷贝。非连续权重临时 copy 释放路径单独实测见下。
- 所有模型运行后临时工作目录文件数 0、字节增量 0；`disk_weight_bytes_written=0`、`weight_files_written=0`。

## 3. 自动化测试（`tests/test_xpu_x3_weights.py` 新增 5 项）

- `test_benchmark_weights_share_host_memory_and_write_no_files`：TinyConvBlock 权重与 `state_dict` host 内存 `np.shares_memory=True`；`weight_view_bytes == weight_total_bytes`；copy peak/live=0；临时 cwd 零文件。
- `test_noncontiguous_weight_copy_is_released_after_compile`：非连续 `p_w` 产生 512 B 临时拷贝；编译后 `released == peak`、`live=0` 且从 IR 图弹出；NPU 输出 cos ≥ 0.9999。
- `test_bf16_model_falls_back_without_silent_truncation`：bf16 Linear 全部 fallback（原因含 bfloat16），`unsupported_weight_dtypes` 记录 bfloat16 权重；CPU fallback 输出 dtype=bf16 且与 eager 逐位相等。
- `test_mixed_precision_cast_falls_back_and_keeps_semantics`：f32→f16→f32 cast 节点均 fallback（原因含 `cast`），NPU 段无 Cast；输出 cos ≥ 0.9999。
- `test_x_series_frontend_has_no_weight_file_or_qdq_paths`：X 系列 4 个前端/基准文件静态扫描无权重落盘/QDQ/weightpack/quant 路径。

## 4. 验收核对

| 验收项 | 结果 |
|---|---|
| 接入并执行三个基准模型后工作目录新增权重文件数=0、磁盘增量=0 | ✓ 四模型 CPU/XPU 均 0 文件、0 字节（含临时 cwd 与 runner 计数双口径） |
| `weights.bin`/QDQ/int8 权重副本相关代码路径为零 | ✓ X 系列前端零引用（静态门禁测试）；历史 `npux/dynamic` G 系列打包模块不参与 X 链路 |
| 峰值额外 host 内存有实测数字并写入报告 | ✓ summary 口径：CPU 0 B/模型；XPU staging 96–4096 B/模型、权重复制 0 B；RSS 实测见 §2（稳态 11–13 MB，含 runtime/Python 开销） |
| 不再出现无上限的隐藏拷贝 | ✓ 非连续/跨设备权重拷贝有名字记录、编译后释放；staging pool 按 shape 复用并记录 peak |

## 5. 下一步

进入 X4：动态 shape、控制流与鲁棒性（动态 batch 桶化/缓存、shape guard、控制流与 export 断裂回退、别名/原地/随机算子等边界语义）。
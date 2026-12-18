# X12：gather → GatherElements、int64 索引常量、f32↔f16 Cast

日期：2026-12-18
目标：清掉 X7 探针最后两个 fallback（`gather`、`to_float16`），让 82 用例覆盖率到 100%。

## 结论

| 指标 | X11 | X12 |
|---|---|---|
| 探针 all_npu | 80/82（97.6%） | **82/82（100.0%）** |
| partial / fallback / export_fail | 0 / 2 / 0 | **0 / 0 / 0** |
| 全量单测 | 266 passed | **274 passed** |
| selfcheck | ALL GREEN 3 项 | ALL GREEN 3 项 |
| X6 XPU 矩阵 | 16/16 | **16/16** |
| 注册表 ATen 键 | 230 | 230（沿用，未新增键） |

## 1. gather：不是语义不一致，是选错算子

`torch.gather` 是**逐元素**语义：

```
out[i][j] = data[i][ idx[i][j] ]        # dim=1 时沿行取
```

对应 IR 的 `GatherElements`（attrs `{"axis": dim}`），而不是拼接语义的 `Gather`。之前登记的拒绝理由“与 IR Gather 语义不一致”是对的一半：确实不能落 `Gather`，但可以落 `GatherElements`。

改完后仍报错的第二个坑：字面量索引并不是常量折叠。

```
placeholder c_lifted_tensor_0   (值 [[0,3],[1,7]]，来自 torch.tensor)
  → call_function lift_fresh_copy
  → call_function detach_
  → call_function gather
```

`gather` 不在 `_INDEX_CONSUMERS` 里，这条常量索引链没有被吸收；`detach_` 自己走 lowering（`Reshape`），于是段里声明了输入 `lift_fresh_copy` 却没人产出 → 运行期 `NPU 段 0 缺少输入 lift_fresh_copy`。

修法两处：

1. `npux/frontend/torch_export.py`：`_INDEX_CONSUMERS` 加上 `aten.gather.default`，让整条 `lift_fresh_copy → detach_` 常量链被 `_absorbed_nodes` 吸收（和 `index_select`/`embedding` 同一套机制）。
2. `npux/frontend/aten_lowering.py::_lower_gather`：先用 `_const_index_array` 把索引值内联成 **int32 权重**；否则才当运行时张量索引，并要求 dtype 是 int32/int64。

## 2. int 输出统一按 i32 承载

NPU 上没有 i64 激活张量，但 `torch.zeros(..., dtype=torch.long)` 生成的索引源在导出图里就是 int64。

- `_Builder.int_mode`：`out_dtype ∈ {int64, int32, int8, uint8}` 时整段按 **int32** 承载。
- `_lower_const_fill`：int_mode 下产 `np.int32` 常量。

## 3. f32↔f16 跨精度 Cast

之前 `_lower_cast` 只允许同精度；现在 `f32↔f16` 发 IR `Cast`，attrs `to` 用 torch ScalarType（1=f32、10=f16）。

实测（4096 元素随机张量）：

- `x.to(float16)`：**位精确**，mismatch 0/4096。
- `x.to(float16).to(float32)`：输出**逐位等于输入**——vpux 把这对相邻 Convert 折成恒等，比 torch 的“量化再升回”少一次舍入（差 ≤1 f16 ulp，约 1e-3）。单测按此口径断言，不假装做过一次量化。
- `x.to(float16) * 3.0 → float32`：中间段真的按 f16 算，与 torch f16 参考逐位一致。
- `x.to(torch.int32)`：仍拒绝（无落地通道）。

另一个必须的例外：`npux/frontend/ir_export.py::_emit_cast` 里“浮点 Cast 一律并到权重精度”的规则会把真正的 f16→f32 上采样压回 f16，导致回程精度丢失。现在 `et=="f32"` 且输入图 dtype 是 `float16` 时保留 f32。

## 4. 导出器形状断言节点

`aten._assert_tensor_metadata.default`、`aten.sym_constrain_range_for_size.default` 运行期不产出张量，加入 `_ASSERT_OPS` 并在 `_absorbed_nodes` 里吸收，避免它们把段切开。

## 5. 能力标定

`bench/x7_op_calib.py` 新增 `GatherElements` 用例（输入 (1,8) f16、idx (1,2) int32、axis=1、输出 (1,2)），`_build()` 支持 case 返回 `(out_name, out_shape)` 元组形状：

- `--only GatherElements` → **query=True compile=True**
- 整跑 → **17 项 16 ok**（唯一失败是已知的 `ReduceL2` QUERY_FAIL）

`pux/capability.py` 补 `"GatherElements": (DMA, ...)` 文档条目；真实门禁仍是 `npux/backends/npu/__init__.py::query_table()`（读 `bench/s2_query_network.json`、`bench/s2_op_capability.json`、`bench/x7_op_calib.json`）。

> 注意：`x7_op_calib.py --only <op>` 会把 JSON 覆盖成只剩一项，跑完单项必须整跑一次。

## 6. 负向用例跟着事实改

三个历史负向断言在 X12 后变成“错误事实”，按新行为重写：

- `tests/test_xpu_x3_weights.py::test_mixed_precision_cast_lowers_and_keeps_semantics`：mixed cast 不再回退，改为断言“无 fallback + 段里有 Cast + cos≥0.9999 / maxabs≤5e-3”。
- `tests/test_xpu_x7_coverage.py::test_x7_float_cast_to_bf16_still_falls_back`：f32→f16 已支持，换成 bf16（仍无落地通道，回退原因 `输出 dtype bfloat16 暂不支持`）。
- `tests/test_xpu_x7_coverage.py::test_x7_gather_lowers_to_gather_elements` + `test_x7_gather_is_not_silently_onnx_gather`：gather 必须落 `GatherElements`，且不能落 `Gather`。

## 7. 新增测试

`tests/test_xpu_x12_gather_cast.py`（7 项，全过）：

| 用例 | 断言 |
|---|---|
| `test_gather_dim1_numeric` | (2,8) 沿 dim=1 取 [[0,3],[1,7]]，cos≥0.9999 / maxabs≤5e-3 |
| `test_gather_dim0_numeric` | (4,2) 沿 dim=0 取，形状 (3,2) |
| `test_gather_is_whole_npu_segment` | 单段全 NPU、无 fallback、IR 含 `GatherElements` |
| `test_cast_to_float16_is_bit_exact` | `x.to(float16)` 与 torch 逐位相等 |
| `test_cast_roundtrip_numeric` | 相邻互转折叠 → 输出逐位等于输入 |
| `test_cast_f16_compute_between` | f16 中间段真算 f16，与 torch 逐位一致 |
| `test_cast_to_int_rejected` | `.to(int32)` 仍拒绝（无 NPU 段） |

## 复跑命令

```powershell
.\.venv\Scripts\python.exe -m pytest tests -o addopts="" -q --disable-warnings   # 274 passed
.\.venv\Scripts\python.exe bench\selfcheck.py --full                             # ALL GREEN 3 项
.\.venv\Scripts\python.exe bench\x7_op_probe.py --json docs\x7_op_probe.json     # 82/82 = 100.0%
.\.venv\Scripts\python.exe bench\x7_op_calib.py                                  # 17 项 16 ok
& 'D:\ComfyUI_windows_portable_intel\python_embeded\python.exe' -u 'bench\torch_xpu_matrix.py' --fallbacks cpu,xpu --iters 5
```

## 遗留（不影响本次验收）

- `ReduceL2` 在 vpux 上 QueryNetwork 内部异常，仍绕行 `sqrt(sum(x²))`。
- bf16 没有落地通道，`to(bfloat16)` 继续回退。
- `torch.gather` 越界行为 Torch 语义未定义，由上层保证索引合法（lowering 不做 clamp）。
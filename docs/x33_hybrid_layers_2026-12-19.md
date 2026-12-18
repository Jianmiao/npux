# X33：混合层整模型全 NPU（linear+full / conv+full）— 2026-12-19

## 背景与动机

X32 已把 Qwen3-Next / Qwen3.5-MoE 的 `linear_attention`（GatedDeltaNet）单层整层
下沉到 NPU，并做了 seq16 的初步验收。把模型换成两层混合
（`linear_attention` + `full_attention`）后，`full_attention` 所在段仍有少量回退；
Lfm2 / Lfm2Moe 的 `conv` + `full_attention` 两层混合也尚未纳入统一基准。

X33 的目标是把**混合层整模型**（不是单层 Block）打到 0 回退、单段全 NPU 并通过数值口径。

## 改动

### `npux/frontend/aten_lowering.py`

1. **`_lower_cast` 放行整数 → 浮点**
   此前仅允许 `f32↔f16`；`full_attention` 的位置/掩码整数链会把 int64 的
   `unsqueeze_12`（形状 `[1,1,8]` / `[3,1,1,8]`）Cast 到 float32。现在放行
   `int64/int32 → float32/float16`，IR 落 `Cast`，f16 编译时由 `ir_export._emit_cast`
   按 weight dtype 统一为 f16。
2. **`_lower_slice_scatter` 支持任意 step**
   此前 `step != 1` 直接拒绝。现在用
   `slice(start, end, step).indices(dim_size)` 生成 Python/torch 一致的静态 indices：
   - 支持任意正/负 step；
   - `end` 超过 `dim_size` 时按 slice 语义钳位（Qwen3.5-MoE 中 `start=1,end=33,step=3`
     在 dim_size=2 上实际只选索引 1）；
   - 空选择退化为同形 copy；
   - 仍生成单条 `ScatterND`（IR `ScatterNDUpdate`），不展开成 Slice/Concat。

无新增 IR 算子类型、无新增 ATen 注册键（保持 354 键）。

## 基准结果

`bench/x33_hybrid_layers.py`（micro 配置 hidden=64、seq=8、f16、weights
`normal_(0,0.05)`；`qwen3_next_linear_seq16` 为单层 linear_attention、seq=16）：

| case | fallback | segments | nodes | IR ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| qwen3_next_hybrid2 | 0 | 1 (npu) | 494 | 618 | 0.9999993 | 4.63e-3 | 1.83e-3 | OK |
| qwen3_5_moe_hybrid2 | 0 | 1 (npu) | 505 | 737 | 0.9999992 | 4.53e-3 | 1.81e-3 | OK |
| lfm2_hybrid2 | 0 | 1 (npu) | 167 | 222 | 0.9999997 | 2.47e-4 | 9.48e-4 | OK |
| lfm2_moe_hybrid2 | 0 | 1 (npu) | 167 | 222 | 0.9999997 | 3.09e-4 | 1.05e-3 | OK |
| qwen3_next_linear_seq16 | 0 | 1 (npu) | 449 | 548 | 0.9999887 | 2.68e-2 | 8.57e-3 | OK（rel≤1e-2） |

**5/5 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘 `docs/x33_hybrid_layers.json`。

## 验收

- `bench/x33_hybrid_layers.py --json docs/x33_hybrid_layers.json`：5/5 OK
- `tests/test_xpu_x33_hybrid_layers.py`：**8 passed**（5 个整模型用例 +
  int64→float32 Cast、slice_scatter step=3 多位置、step 钳位/空选择单项对拍）
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**456 passed**（221.46s）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**（233.8s）
- ATen lowering 注册表：保持 **354** 键

## 遗留 / 下一阶段候选（X34）

- GraniteMoeHybrid mamba+attention 探查：`cumsum` 仅支持最后一维（收到 dim=3/2）、
  `sort`/`index_add`/`item` 旧式路由与 mamba SSM 动态分段（chunk 动态 shape）待支持；
- GraniteMoe / GraniteMoeShared / JetMoe 旧式路由 `tolist`/`item`/`split_with_sizes`；
- Gemma3n / Zamba2 / Jamba / MiniMax hybrid / LongcatFlash / NllbMoe；
- qwen3_next seq32/64 延长与 chunk 边界；
- topk 双输出合并 pass。
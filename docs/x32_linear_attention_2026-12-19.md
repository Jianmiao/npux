# X32（2026-12-19）Qwen3-Next / Qwen3.5-MoE linear_attention（GatedDeltaNet）整层全 NPU

**动机**：X31 已覆盖两者的 `full_attention` 层；本轮把 `linear_attention` 层（GatedDeltaNet +
routed/shared MoE MLP）整层下沉到 NPU，并补全 GatedDeltaNet 导出/编译链路中的阻塞点。

## 核心修复

1. **视图原地写功能化 + 单条 ScatterND**
   - `torch_export.py`：GatedDeltaNet 导出图里的 `attn[..., i, :i] = row`、
     `core_attn_out[:, :, i] = ...` 经 `torch.export` 是“对视图 `copy_` 的原地写”，
     没有 FX 数据流消费者，原 DCE 会误删并丢掉整个分支（读基张量别名）。
     在 GatedDeltaNet 图上检测到视图 `copy_` 后调用
     `ep.run_decompositions(decomp_table={})` 做功能化，改写成纯 SSA 的
     `slice_scatter` / `select_scatter` / `copy`；同时仅在这类图上让 DCE 保留
     原地写节点（`keep_effectful` 开关），其他架构保持原有 DCE 行为。
   - `aten_lowering.py`：新增 `copy.default` / `copy`、`slice_scatter.default` /
     `slice_scatter`、`select_scatter.default` / `select_scatter`、`eye.default` /
     `eye` / `eye.m` lowering。`slice_scatter` / `select_scatter` 用静态 int64 完整坐标
     直接落**单条 `ScatterND`**（IR 层重命名 `ScatterNDUpdate`，opset 11），不再展开成
     几十轮 `Slice/Reshape/Concat`。
   - `npux/backends/cpu/executor.py`：新增 `@op("ScatterND")` 通用 numpy 执行器
     （支持完整坐标更新与通用前 k 维坐标更新），并修 `_topk` 单输出节点不再访问
     `node.outputs[1]`。
   - `bench/x7_op_calib.py`：新增 `ScatterND` 标定 case（5D `x` `(1,2,1,8,8)`，
     idx 沿 dim3 写整行 `index=5`，f16 updates=0.25）；标定结果
     `query_ok=True compile_ok=True ok=True n_layers=5 blob_bytes=39120`，
     合并进 `bench/x7_op_calib.json` 后条目 25→26，`NpuBackend().supports(ScatterND)==True`。

2. **GatedDeltaNet chunk_size 自适应**
   - Qwen3-Next `torch_chunk_gated_delta_rule` 默认 `chunk_size=64`，seq_len=8 也会补零到 64
     并展开 63 轮 UT 逆循环（1712 IR ops），VPUX 整图触发 `TileActShaveKernelTask`
     编译失败（`VclError: vclExecutableCreate failed: INVALID_ARGUMENT`）。
   - `torch_export.py::_adaptive_gated_delta_chunk`：导出期临时包装 GatedDeltaNet 实例的
     `chunk_gated_delta_rule`，未显式指定 `chunk_size` 时按 `query.shape[1]` 取不超过 64
     的 2 的幂（`1 << min(6, max(0, (seq-1).bit_length()))`）；`finally` 还原原属性。
     数学等价（eager 对拍 maxabs ~4e-7），seq=8 时 IR ops 从 1712/1460 降到 396/379。

3. **VPUX 布局 workaround**
   - `ir_export.py::_emit_binary`：rank≥4、输入输出同形且各维 >0 的 `Add` 先
     `Reshape` 到 1D 做逐元素 `Add` 再 `Reshape` 回原形状，绕开 VPUX 在
     `shape=[1,2,1,2]` 等布局上 Add 算错元素（CPU-IR 与 FX 一致，NPU 输出错误）。
   - `ir_export.py::_emit_concat`：3D `axis=2` 的 `Concat` 转置成 `(N,last,C)` 沿
     `axis=1` 拼接再转回，绕开 VPUX 对 `Slice→Reshape→Concat(axis=2)` 写错布局。
   - `torch_export.py::_MASK_USERS` 补 `aten.triu.default` / `aten.tril.default`，让
     GatedDeltaNet 的 causal mask 链（`ones(bool) → triu → masked_fill`）数值化下沉。
   - `aten_lowering.py::_lower_conv1d` 支持 depthwise conv1d（`groups==C`、weight `[C,1,k]`），
     按 kernel 偏移拆成 k 次 Slice + Expand/Mul + Add。

4. **回归护栏（本轮踩坑并修复）**
   - `torch_export.py::_is_effectful_node`：最初把所有 `aten.*_` 都当原地写，误判
     `aten.__and__.Tensor` / `aten.__or__.Tensor` 这类双下划线魔术方法（名字恰以 `_` 结尾），
     导致 Gemma2 等图的 bool 死节点被保留、整图被切成多段并触发编译错误；现排除
     `parts[1].startswith("__")`。
   - 视图 `copy_` 功能化只对包含 GatedDeltaNet 子模块的图启用：Qwen3.5-MoE 的
     `full_attention` 层也含无消费者的 cache `copy_`，若一并功能化会改变图形态并触发
     VPUX 编译器 `int divide by zero` 崩溃；现在通过 `_has_gated_delta_module(module)`
     限定，同时 DCE 的 `keep_effectful` 也仅对 GatedDeltaNet 图开启，其他图维持原路径。

## 验收结果

口径：1 层、hidden=64、seq=8、f16、weights `normal_(0,0.05)`、`experts_implementation="batched_mm"`；
断言 0 回退、单段全 NPU、`compile_errors` 为空、cos ≥ 0.9999、maxabs ≤ 1e-2（或相对峰值 ≤ 1e-2）。

| case | 层类型 | 节点 | IR ops | 回退 | 段 | cos | maxabs | rel |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `qwen3_next_linear` | Qwen3Next `linear_attention`（GatedDeltaNet + MoE） | 321 | 396 | 0 | 1（npu） | 0.9999997 | 2.88e-3 | 9.21e-4 |
| `qwen3_5_moe_linear` | Qwen3.5-MoE `linear_attention`（GatedDeltaNet + MoE） | 304 | 379 | 0 | 1（npu） | 0.9999997 | 4.35e-3 | 1.41e-3 |

两例 IR 均含 `ScatterND` 15 个、`Trilu` 4 个、`TopK` 3 个；`compile_errors={}`、`degraded=False`。

## 测试与回归

- 新增 `bench/x32_linear_attention.py` → `docs/x32_linear_attention.json`：**2/2 全 NPU**。
- 新增 `tests/test_xpu_x32_linear_attention.py` 共 6 项：两例整层全 NPU 数值对拍、
  `chunk_size` 自适应与属性还原、`_is_effectful_node` 魔术方法排除、`slice_scatter/select_scatter`
  2 条 ScatterND 数值对拍、rank≥4 同形 Add 展平 IR/数值对拍。
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**448 passed**。
- `bench/selfcheck.py --full`：**ALL GREEN（3 项，217.1s）**。
- ATen lowering 注册表：**345 → 354 键**（新增 eye/copy/slice_scatter/select_scatter 族）。

## 后续（X33 候选）

1. Qwen3-Next / Qwen3.5-MoE 的 **hybrid 多层**配置（linear_attention + full_attention 混合层）
   与更长 seq（16/32/64）编译/数值验证。
2. X31 遗留的 GraniteMoe/JetMoe 旧式路由动态分段（`tolist`/`item`/`split_with_sizes`）。
3. Lfm2/Lfm2Moe 混合 conv+full_attention 2 层配置；Gemma3n / Zamba2 / Jamba / MiniMax hybrid /
   LongcatFlash / NllbMoe 等混合架构探查。
4. `topk` values/indices 双输出合并 IR pass；`t5_encoder` VPUX 编译器限制留档。
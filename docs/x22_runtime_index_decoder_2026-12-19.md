# X22：运行时整数索引下沉 + decoder 类架构第二轮（Gemma / GPT-NeoX / Phi / Cohere / StableLM / Falcon）

日期：2026-12-19

## 背景

X21 收口时把「运行时整数索引不下沉」做成显式诊断：索引常量求值失败就回退，原因写进 `plan.runtime_index_fallbacks` 与 `summary()`。X22 分两件事：① 用微图实证 i32 激活通道可行后，把 `index_select` / `index.Tensor` 的运行时索引真正下沉；② 把 decoder 家族里前向写法最远的六个架构（Gemma / GPT-NeoX / Phi / Cohere / StableLM / Falcon）扫到单段全 NPU。

## X22-1 运行时整数索引下沉

**微图实证**（`GraphBuilder → export_ir → NpuBackend.compile_blob/load_blob`，f16 档）：Gather 索引来自 i32 `Parameter`、int `Add` 中间张量、`ArgMax/TopK` 输出（i32）全部编译通过、数值正确——`ir_export._norm_dtype` 只统一 float/bool，整数端口原样保留；`_bind_out` 对 `graph.dtypes` 中的整数类型保留整数端口。此前「IR 侧 i32 中间张量会被整图精度统一成 f16」的判断已过时。

**改动**（`npux/frontend/aten_lowering.py`）：

- `_lower_index_select`：运行时索引改为校验 idx 为整型 → `_operand` → `Cast(to=6, dtype="int32")` → `Gather(axis=dim, batch_dims=0)`；
- `_lower_index_tensor` 单索引分支放宽到任意秩（`len(xshape) >= 1`，`x[i0, 2]` 拆成 `select` 后剩 1D 的 `index.Tensor` 也能接）；
- `_lower_index_tensor` 两索引分支：全常量走旧路径；含运行期索引时在设备上算 `lin = i0*n1 + i1`（常数一方直接广播成 i32 常量，运行期一方 `Cast(to=6)` → 可选 `Mul` → `Expand` → `Add`），x 先 Reshape 成 `(n0*n1,)` 再 `Gather(axis=0)`，输出形状与 `lin` 不一致时补 Reshape；
- `_operand` 增加 `int_mode` 分支：`b.int_mode` 为真时标量/单元素常量落成 int32 常量（此前整数 Add 的常量被压成 f16，vpux 报 `element type 不一致` / `VclError vclExecutableCreate failed: INVALID_ARGUMENT`）；
- 仍不支持的形态保留统一诊断：`index.Tensor` 两索引但输入非 2D、索引个数不是 1/2 且含运行期索引（`_runtime_index_unsupported`）。

**实测**（8 种写法全部 0 fallback、无 compile_errors、单段全 npu、maxabs ≤ 5.3e-4）：`index_select` dim0/dim1、`x[idx]`（1D/2D idx、3D 输入）、`x[i0,i1]`、`x[i0[:,None], i1[None,:]]`（3 段全 npu）、`x[i0, 2]`（2 段全 npu）、`x[i0,i0]`、`index_select(idx+1)`（2 段全 npu）。

**测试**：`tests/test_xpu_x22_runtime_index.py` 13 项（10 个 parametrize 下沉用例 + 剩余形态诊断 + summary 诊断 + summary clean）；`tests/test_xpu_x8_shape.py` 的旧 `test_index_select_dynamic_index_falls_back` 更新为 `..._lowers_to_gather`（断言 `Cast + Gather`、0 回退、无 `runtime_index_fallbacks`）；`tests/test_xpu_x21_decoder_sweep.py` 去掉两个旧回退断言测试。

## X22-2 decoder 架构第二轮

**用例**（`bench/x22_decoder_sweep.py` → `docs/x22_decoder_sweep.json`，全部 0 回退、单段全 NPU、compile_errors 为空）：

| 用例 | 节点数 | cos | maxabs |
|---|---:|---:|---:|
| gemma_l1（GeGLU + 缩放 embedding + GQA） | 126 | 0.9999998 | 3.42e-3 |
| gpt_neox_l1 | 96 | 0.9999999 | 2.28e-4 |
| phi_l1（partial_rotary_factor=0.5） | 105 | 0.9999999 | 2.29e-4 |
| cohere_l1（RoPE + GQA） | 123 | 0.9999998 | 2.95e-4 |
| stablelm_l1 | 105 | 0.9999999 | 2.53e-4 |
| falcon_l1 | 87 | 0.9999999 | 1.80e-4 |

**Falcon 修的三处**：

1. **导出期禁用 vmap 掩码**：transformers 5.5.4 的 `masking_utils.create_causal_mask` 在看到 `and_mask_function` / `or_mask_function` 时（Falcon 无条件传常量 True 的 `and_mask_function`）走 `torch.vmap` 分支，导出图留下 `_add_batch_dim` / `_remove_batch_dim` / `_vmap_increment_nesting` / `lazy_load_decompositions` 等 functorch 节点。`torch_export._force_no_vmap_masks()` 上下文只在 `torch.export.export` 这一次调用期间把 `transformers.masking_utils.ALL_MASK_ATTENTION_FUNCTIONS` 里的 callable 包一层强制 `use_vmap=False`，`finally` 原样还原（未装 transformers 时静默跳过）；实测非 vmap 分支 `ep.module()` 与 eager 输出逐位一致（maxabs 0.0）。
2. **`aten.numpy_T` lowering**：Falcon 权重按 `[in, out]` 存（`F.linear(x, w.T)`），导出成 `aten.numpy_T` 而不是 `aten.t`/`transpose`；新增 `_lower_numpy_t`：dim ≥ 2 时落 `Transpose(perm=reversed(range(nd)))`，1D/0D 恒等。
3. **数值掩码模式的 bool 常量 `lift_fresh_copy`**：非 vmap 掩码链里 `torch.tensor(True)` 导出成 `lift_fresh_copy(c_m_lifted_tensor_0) → detach_ → to → and`；`_MASK_USERS` 补 `aten.lift_fresh_copy.default` / `aten.detach_.default` / `aten.detach.default`，`_lower_lift_fresh_copy` 在 `mask_mode` 下把常量值化成 0/1 浮点常量内联（不再让 bool 权重直通 f16/f32 端口）。

**测试**：`tests/test_xpu_x22_decoder_sweep.py` 8 项（6 个 parametrize 架构用例 + `test_numpy_t_lowering_all_npu` + `test_force_no_vmap_masks_restores_table`）。

## 回归

- `pytest tests -o addopts="" -q --disable-warnings`：**357 passed**（111.31s）；
- `bench/selfcheck.py --full`：**ALL GREEN**（3 项，122.8s）；
- lowering 注册表：334 → **336** 键（`numpy_T.default` + `numpy_T` 两个别名）。

## 遗留（X23 候选）

- Falcon 的 MQA（`multi_query=True`）、`new_decoder_architecture=True`、`alibi=True` 三个变体暂未全 NPU：分别卡在少量 `index`/`lift_fresh_copy`（常量 tuple/dict 取值）、`broadcast_to`、alibi 的 `to`/`mul`/`reshape` 链，均未在本轮展开；
- `t5_encoder` 的 vpux `TileActShaveKernelTask` 限制继续留档；
- decoder 扫仍用 1 层微型随机权重，长上下文/多层形状桶化与性能对标未做。
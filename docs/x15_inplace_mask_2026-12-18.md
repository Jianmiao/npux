# X15：常量视图上的原地写（`mask[..., -1] = v`）下沉

日期：2026-12-18
阶段：X15（承接 X14 整块结构覆盖）
状态：**完成**，全部门禁实测通过

## 1. 问题：为什么 X14 当时只能「明确拒绝」

几乎每个 BERT / Transformer 实现都这么写掩码：

```python
mask = torch.zeros(1, 1, 1, L)
mask[:, :, :, -1] = -10000.0     # 禁止看最后一位
logits = q @ k.transpose(-1, -2) + mask
```

`torch.export`（`strict=False`）把它导成三条 FX 节点：

| 节点 | target | 语义 |
| --- | --- | --- |
| `zeros` | `aten.zeros.default` | 基张量（常量） |
| `select` | `aten.select.int(zeros, 3, -1)` | 指向最后一列的**视图** |
| `fill_` | `aten.fill_.Tensor(select, c_lifted_tensor_0)` | 往视图里原地写 |

关键点：真正的消费者 `add(logits, zeros)` 读的是 **`zeros` 这个基张量**，不是 `select` 的视图。
只要 fill_ 没被应用，`zeros` 的值就还是全 0，掩码**静默失效**——不报错，数值全错。

X14 时因此选择 `LoweringUnsupported("fill_ 作用在常量张量的视图上（原地写别名），需图重写后下沉")`，
并把探针里的 BERT 块改成预计算 buffer，绕过这个形态。

另外还有一个导出自带的坑：`strict=False` 把 fill_ 的 0 维常量提升成 1 维 lifted tensor，
导出产物用 torch 自己回放都会报 `fill_ only supports 0-dimension value tensor but got tensor with 1 dimensions`。

## 2. 方案：折叠写，而不是下沉写

不去重写图、也不去改消费者，而是**把这次写烘进常量本身**。

### 2.1 切分前标注（`npux/frontend/torch_export.py`）

新增 `_annotate_inplace_mask(ep)`，在 `partition_exported()` 里紧跟 `_collect_placeholders` 之前调用：

1. 遍历图，找 `aten.fill_.Tensor` / `aten.fill_.Scalar`；
2. 其 `self` 必须是 `aten.select.int`，且 `select.args[0]` 的 target ∈ `{aten.zeros.default, aten.ones.default, aten.full.default}`；
3. `dim` / `idx` 必须是整型字面量；
4. `value` 通过 `_resolve_lifted_const()` 从 `ep.constants` 里取真实张量（走 `lift_fresh_copy` 的输入名去匹配 `c_` 前缀 / 后缀），要求 `size == 1` 才是标量；
5. 成功后把 `(dim, idx, value)` 追加到 **base 节点** 的 `meta["npux_inplace_updates"]`，并给 fill_ 打 `meta["npux_inplace_folded"] = True`。

不满足任一条（非常量基张量、非字面量 dim/idx、非常量值、值不是标量）就完全不动，回落到原来的明确拒绝。

### 2.2 常量生成时应用写（`aten_lowering._lower_const_fill`）

`zeros` / `ones` / `full` 的 lowering 都是走 `_lower_const_fill`，生成 `np.full(out_shape, fill)` 之后：

```python
updates = node.meta.get("npux_inplace_updates")
if updates:
    arr = arr.copy()
    for dim, idx, val in updates:
        slicer = [slice(None)] * arr.ndim
        slicer[int(dim) % arr.ndim] = int(idx)      # 负索引按维归一
        arr[tuple(slicer)] = np.asarray(val, dtype=dt)
```

于是这个常量权重落盘时**已经是掩码后的值**。所有读基张量的消费者（`add`）自动正确，
不需要重定向任何边——这也是这个方案最省事的地方：别名语义在常量折叠里天然成立。

### 2.3 `fill_` 自身降成 Slice + Squeeze

`_lower_fill_inplace` 命中 `npux_inplace_folded` 时不再拒绝，而是产出「更新后的视图」：

- `Slice(axes=[dim], starts=[idx], ends=[idx+1])`（形状把该维换成 1）
- `Squeeze(axes=[dim])`

这样即便有下游读这个视图（实践中罕见），值也是对的。未折叠的视图写（非常量基张量、`slice`/`as_strided`）
仍抛 `LoweringUnsupported`——这类仍然需要真正的 ScatterND 图重写，本阶段不做。

## 3. 改动清单

| 文件 | 改动 |
| --- | --- |
| `npux/frontend/torch_export.py` | 新增 `_CONST_FILL_TARGETS`、`_resolve_lifted_const()`、`_annotate_inplace_mask()`；`partition_exported()` 入口调用标注 |
| `npux/frontend/aten_lowering.py` | `_lower_const_fill` 应用 `meta["npux_inplace_updates"]`；`_lower_fill_inplace` folded 分支降成 `Slice + Squeeze` |
| `bench/x14_block_probe.py` | BERT 块恢复成真实原地写形态（`mask[:, :, :, -1] = -10000.0`） |
| `tests/test_xpu_x14_blocks.py` | 新增 `_InplaceMaskAttention` + `test_inplace_mask_attention_all_npu` |

## 4. 实测结果（全部本机真 NPU）

- 全量单测：`.\.venv\Scripts\python.exe -m pytest tests -o addopts="" -q --disable-warnings` → **303 passed**
- X14 整块探针（BERT 已恢复原地写）：`blocks=12 all_npu=12 … block_coverage=100.0%`
- X13 真实用法探针：`cases=64 all_npu=63 … coverage=98.4%`（唯一剩余 `adaptive_avg_pool2d(7×7)`）
- X7 最小集探针：`cases=82 all_npu=82 coverage=100.0%`
- 标定：`ops=25 ok=24`（仅 `ReduceL2` QUERY_FAIL，历史已知）
- 自检：`ALL GREEN 3 项`
- X6 矩阵：`X6 MATRIX ALL OK cells=16/16`

新增用例 `test_inplace_mask_attention_all_npu`（2×6×32、4 头、带 qkv+proj 的完整 attention）：

- `plan.fallback_nodes == []`（整块全 NPU）
- cos = **1.000000**，maxabs = **5.7e-4**（f32 数值地板 1e-3 以内）

## 5. 现在的边界

- 支持：`zeros` / `ones` / `full` 基张量 + `select` 视图 + 标量常量值（覆盖 `mask[..., -1] = c` 这类主流写法，可多次写同一基张量：`updates` 是列表）。
- 仍拒绝：非常量张量视图上的 `fill_`；`slice` / `as_strided` 视图上的 `fill_`；非标量填充值。这几类需要真正的 ScatterND 图重写，留作后续。

## 6. 复现

```powershell
cd E:\Intel NPU推理后端自建
.\.venv\Scripts\python.exe -m pytest tests\test_xpu_x14_blocks.py -o addopts="" -q --disable-warnings
.\.venv\Scripts\python.exe bench\x14_block_probe.py --json docs\x14_block_probe.json
```
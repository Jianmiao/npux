# X8：bool 掩码链路与多输出算子收口（2026-12-18）

X7 把覆盖率从 43.8% 拉到 87.5%，剩下的回退集中在三类：**布尔掩码**（`where`/`masked_fill`/比较）、
**多输出算子**（`max(dim=)`/`adaptive_max_pool2d` 只取 values）、**常量索引**（`index_select` 的 int64 链）。
X8 把这三类按「不改语义」的原则做掉，覆盖率 **87.5% → 95.0%**。

## 一、前提：这台 NPU 没有布尔链

`ir_export._emit_round` 里早就记了一条实测结论：`Greater/Equal/Select` 这条链在本机 vpux 上
**建不出可执行**（所以 Round 是用数值 clamp 硬算的，不产生布尔中间张量）。

因此 `where(cond, a, b)` 不能老老实实导成 `Select`。X8-1 的做法是**全程数值掩码**：

| 语义 | 数值实现 |
|---|---|
| `gt` | `m = clamp((x - t) * 4096 + 0.5, 0, 1)` |
| `lt` | `m = clamp((t - x) * 4096 + 0.5, 0, 1)` |
| `eq` | `m = 1 - clamp(|x - t| * 4096, 0, 1)` |
| `ne` | `m = clamp(|x - t| * 4096, 0, 1)` |
| `where` | `b + (a - b) * m` |
| `masked_fill` | `x + (v - x) * m` |

4096 与 Round 同口径：f16 在 0.5 附近间隔约 4.9e-4，乘 4096 后约 2，不会把「接近阈值但不是」判反。
恰好等于阈值的样本按 round-to-nearest 处理，与 PyTorch 严格比较在边界上可能差一节——这是已知边界，
写进了 `aten_lowering` 的注释。

## 二、X8-1：掩码只在「不逃逸」时改写

数值掩码改写的合法性依赖一个条件：**这个布尔值不会被当成 bool 用**。所以分区器
（`torch_export._annotate_mask_nodes`）只在下面三条同时满足时给布尔节点打 `npux_mask_node` 标记：

1. 它不是图输出（图输出是 bool 就老老实实回退）；
2. 它至少有一个消费者；
3. 它的所有消费者都是 `where` / `masked_fill`。

`_Builder` 看到这个标记才允许 bool 输出节点走数值表示，并且 `dtype` 记成 0/1 的 float16/float32。

配套的**一致性闸门**：切完一轮后检查「掩码节点和它的消费者是不是都上了 NPU」，
只要有一方掉回 PyTorch，就撤销标记重新切一次。没有这道闸门，成本模型可能把掩码节点单独剪成
NPU 孤岛，然后拿 float16 掩码喂 PyTorch 的 bool 分支——形状对、值也「像」，但语义已经错了。

外部 bool 输入（`where(mask, x, 0)`，mask 是 placeholder）直接拒绝：边界上没有 i1 张量。

实测（真实 NPU，cos/maxabs）：

| 用例 | 段 | cos | maxabs |
|---|---|---|---|
| `where(x>0, x, 0)` | npu 3/3 | 1.0000000 | 6.25e-4 |
| `x.masked_fill(x<0, -1)` | npu 2/2 | 1.0000000 | 4.83e-4 |
| `where(x>y, x, y)` | npu 2/2 | 1.0000000 | 8.86e-4 |

## 三、X8-2：吸收三类「不需要自己产出」的节点

有些节点在 IR 里根本不该存在，之前却因为「必须有 lowering」而整段回退：

| 节点 | 为什么不该存在 | 处理 |
|---|---|---|
| `split` / `chunk` | 真正干活的是下游的 getitem（每段一次 Slice），split 本身没有值 | 吸收，getitem 直接对原输入 Slice |
| int64 索引常量链（`lift_fresh_copy` / `detach_` / `_to_copy`） | NPU 上没有 int64 激活张量，索引会内联成 Gather 的权重 | 吸收，`index_select` 往上追到常量数组 |
| 多输出算子（`max.dim` / `min.dim` / `adaptive_max_pool2d`） | 只取 values 时它就是一个 ReduceMax | 吸收，getitem(0) 直接发 ReduceMax |

判定很保守：
- `split`/`chunk` 只在其**所有**消费者都是 getitem 时吸收；
- 多输出算子只在「所有消费者都取第 0 项，或取第 1 项但那个 getitem 是死节点」时吸收；
- 完全没有消费者的 dead getitem 直接吸收（`max(dim=)` 的另一半常见就是死节点）。

顺带修了一个真 bug：`torch.export` 把字面量常量放进 `ep.constants`（key 不带 `c_` 前缀），
而 `_collect_placeholders` 只查 `state_dict`，导致 `torch.tensor([0,2])` 这种索引**根本不是权重**，
`index_select` 只能回退。现在常量按名字回填进权重源，索引才能被内联。

实测：

| 用例 | 修前 | 修后 |
|---|---|---|
| `torch.split(x,4,-1)[1]` | 2/3（split 节点回退） | 1/1，IR `Slice` |
| `torch.chunk(x,2,1)[0]` | 回退 | 1/1，IR `Slice` |
| `index_select(x,1,tensor([0,2]))` | 1/3（int64 链回退） | 1/1，IR `Gather` |
| `x.max(dim=-1).values` | 0/3 | 1/1，IR `ReduceMax` |
| `adaptive_max_pool2d(x,(1,1))` | 0/3 | 1/1，IR `ReduceMax` |

数值对拍全部 cos ≥ 0.9999、maxabs ≤ 5e-3；`max(dim=)` 同时要 indices 的那一半仍然回退
（`getitem_1` 在 fallback 段），这是能力边界，不是遗漏。

## 四、覆盖率

| 口径 | X7 后 | X8 后 |
|---|---|---|
| all_npu | 70 | **76** |
| partial | 4 | 2 |
| fallback | 6 | 2 |
| 覆盖率 | 87.5% | **95.0%** |

剩下 4 个都是有理由的：

| 用例 | 状态 | 原因 |
|---|---|---|
| `linear` | 1/2 | 探针用字面量权重；真实 `nn.Linear` 无此问题 |
| `normalize_l2` | 1/4 | `ReduceL2` 编译器 QueryNetwork 直接失败 |
| `gather` | 0/2 | 输出 int64 + IR Gather 语义不一致，故意拒绝 |
| `to_float16` | 0/2 | f32→f16 是显式精度边界，且 `_assert_tensor_metadata` 缺静态 shape |

## 五、验收

| 项 | 结果 |
|---|---|
| `tests/test_xpu_x8_mask.py` | **8 项**（4 数值 / 1 图级 / 3 负向：bool 输出、bool 输入、剪枝一致性） |
| `tests/test_xpu_x8_shape.py` | **9 项**（split/chunk/index_select/max/adaptive_max_pool 数值 + 图级 + 2 负向） |
| 全量 `pytest tests` | **247 passed**（X7 基线 230，+17） |
| `bench/selfcheck.py --full` | **ALL GREEN 3 项** |
| `bench/torch_xpu_matrix.py`（embedded XPU） | **16/16**，无退化 |
| 探针结果 | `docs/x7_op_probe.json`（76/80） |

## 六、下一步

覆盖率已经到 95%，继续抠探针数字的收益在变小。更值钱的是**拿真实模型验证**：
SDXL UNet 的 attention 里有 `masked_fill`/`where`，LLM 里有 `index_select`/`split`，
这两个真实图跑一遍比再补 5 个玩具用例更能说明问题。

- 短期：用 SDXL thin runtime 的 attention 段做一次「掩码链上 NPU」的端到端对拍。
- 中期：`ReduceL2` 若编译器仍不支持，改走 `Sqrt(ReduceSum(x²))`（要一次精度对拍确认）。
- 长期：`gather` 的语义差异要么在 lowering 里做 index 重排，要么就保持拒绝——不接受近似。

---

**2026-12-18 后续（X10）**：本报告的 95.0% 是 X8 收口时的数字。随后 X10 把 `linalg_vector_norm` 改成 `Sqrt(ReduceSum(x²))` 绕开 vpux 建不出的 `ReduceL2`，并补了 `expand_as`，探针到 **97.5%（78/80，partial 清零）**；`linear` 用例也改用真实 `nn.Linear`（原来用字面量权重导致失真）。细节见 `docs/roadmap.md` 的 X10 条目。

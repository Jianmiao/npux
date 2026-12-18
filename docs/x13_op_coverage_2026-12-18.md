# X13：第二梯队算子覆盖扩展（真实模型用法口径）

日期：2026-12-18
阶段：X13（承接 X7–X12 的 82 例最小集 → 真实模型常见用法）

## 为什么还要做 X13

X12 结束时 X7 探针 82/82 = 100%，但那 82 例是"最小可用集"：每个算子的最简形态。
真实模型里同一个算子会以别的参数形态出现（`var(dim=, keepdim=)`、`avg_pool2d(ceil_mode=True)`、
`F.pad(mode="reflect")`、`conv1d`、`unfold`、`cumsum`……），这些形态在 82 例里根本触发不到。

于是新建 `bench/x13_op_probe.py`：**64 个用例，全部取自真实模型的实际写法**——
SDXL UNet（padding/上采样/triu/分组卷积）、ResNet（ceil_mode 池化/分组卷积）、
BERT/LLM（var/std/argmax/cumsum/logsumexp）、whisper（conv1d/pad reflect）。

首跑**真实覆盖率 46.9%（30/64）**——也就是说 X12 的"100%"只覆盖了真实用法的不到一半。

## 两批补齐

### 批次 A：统计 / 取整 / 余数 / 三角函数 / TopK（46.9% → 59.4%）

| ATen | 落成 IR | 备注 |
| --- | --- | --- |
| `round.default` | `Round` | — |
| `silu_` | 复用 `_lower_silu` | 原地版 |
| `threshold` | 数值掩码 `x·m + v·(1−m)` | — |
| `div.Tensor_mode(floor)` | `Floor(Div)` | y 可以是标量字面量 |
| `fmod.Scalar/Tensor` | `Mod(fmod=1)` | — |
| `remainder.Scalar/Tensor` | `Div→Floor→Mul→Sub` | **不能用 `Mod(fmod=0)`**：vpux 实测仍按 C 的 fmod 算 |
| `clamp.Tensor` | `Min(Max(x,lo),hi)` + 显式 `Expand` | — |
| `logsumexp` | ReduceMax→Expand→Sub→Exp→ReduceSum→Log→Add | 中间量必须显式给 shape |
| `var.dim/correction`、`std.dim/correction` | E[x²]−E[x]² × n/(n−c)，std 再 Sqrt | **参数位不同**：`var.dim` 是 `(self,dim,unbiased,keepdim)`，`var.correction` 才是 `(self,dim,correction,keepdim)` |
| `prod.dim_int` | `ReduceProd` | — |
| `linalg_vector_norm(ord=1)` | `Abs + ReduceSum` | 原来只支持 ord=2 |
| `argmax.default` | `ArgMax` | 输出在 runner 边界按 export 记录的 dtype 抬回 int64 |
| `topk` | `TopK` | `_lower_getitem_split` 加 topk 分支，`_MULTI_OUT_ABSORB` 收 topk |
| `triu/tril` | `Trilu`（inputs `[x,k]`，attrs `upper`） | — |

IR 能力标定（`bench/x7_op_calib.py`）新增：`Round`、`Max`、`Min`、`ReduceProd`、`Trilu`、
`ArgMax`、`TopK`、`Tile`。注意 **IR op 名是 `Max`/`Min`**（层名才是 Maximum/Minimum）。
整跑 25 项 24 ok，仅 `ReduceL2` 仍 QUERY_FAIL（历史已知）。

> 踩过的坑：`_build` 里给 ArgMax/TopK 特判"用例自己挂输出"会让图无输出 → **VCL 编译器
> 直接崩溃 exit -1073741819**（不是抛异常，整个进程死掉）。改成所有用例统一由 `_build`
> 挂输出（TopK 只额外 `set_shape("indices")`）后恢复。

### 批次 B：形状族 / conv1d / 上采样变体 / 非零 pad（59.4% → 98.4%）

| ATen | 实现方式 |
| --- | --- |
| `flip` | 每个 dim 用倒序索引 `Gather`（vpux 无 Reverse 层） |
| `roll` | 切两段 `Concat` |
| `repeat` | `Tile` |
| `repeat_interleave` | 重复索引 `Gather`（repeats 是张量则拒绝） |
| `pixel_shuffle` | Reshape→Transpose(`[0,1,4,2,5,3]`)→Reshape |
| `unfold` | size 次带步长 `Slice` + `Unsqueeze(-1)` + `Concat` |
| `conv1d` | **im2col + MatMul**（Pad → k 次 Slice+Unsqueeze → Concat → Transpose → Reshape → MatMul → Add bias） |
| `upsample_bicubic2d` / `_nearest_exact2d` / `nearest1d` | 统一 `_lower_upsample(mode=...)`，不再限 4D |
| `pad(reflect/replicate/circular)` | 一律等价成"沿该维按索引表做一次 `Gather`" |
| `avg_pool2d(ceil_mode=True)` | `AvgPool(pads_end=need, exclude-pad=True)` |
| `sign` | `clamp(x·1e4,0,1) − clamp(−x·1e4,0,1)` |
| `cumsum` | `x @ triu(ones)` |
| `unbind` | `_SPLIT_TARGETS` 收 `unbind.int`，`_lower_getitem_split` 走 `Slice + Squeeze` |

关键实验结论（都已固化成测试）：

1. **conv1d 用 4D Conv 是死路**：把 `(N,C,L)` 补成 `(N,C,1,L)` 交给 `Conv`，IR 结构完全正确，
   但实测 **batch 0 对（8e-4）、batch 1 全错（maxabs 2.15）**——vpux 在 H=1 布局下只算对第一个 batch。
   改 im2col + MatMul 后 batch 维度正常。
2. **cumsum 要用上三角**：`x @ tril(ones)` 得到的是后缀和（第 j 项 = Σ_{i≥j} x_i），
   首版就栽在这，cos=0.21；换 `triu` 后 cos=1.0。
3. **torch 的 ceil_mode 分母只算真实落进输入的元素**：先补零再按 9 取平均会差 0.32；
   `AvgPool` 的 `pads_end` 只补右下 + `exclude-pad=True` 才与 torch 等价（显式 padding>0
   且 `count_include_pad=True` 时两套口径冲突，直接拒绝）。
4. `b.op(...)` 的中间张量默认继承 `self.out_shape`，凡是中间量形状 ≠ 节点输出的都必须显式传
   `shape=`（logsumexp/var/norm 的 `Abs` 都因此错过一次）。

## 结果

| 指标 | X12 收口 | X13 收口 |
| --- | --- | --- |
| X7 探针（最小集 82 例） | 82/82 = 100.0% | **82/82 = 100.0%** |
| X13 探针（真实用法 64 例） | 46.9%（首测） | **63/64 = 98.4%** |
| lowering 注册表键数 | 230 | **281** |
| 全量测试 | 274 passed | **295 passed** |
| IR 能力标定 | 17 项 16 ok | **25 项 24 ok**（仅 ReduceL2 已知失败） |
| X6 XPU 矩阵 | 16/16 | **16/16** |

唯一保留的 fallback：`adaptive_avg_pool2d(7×7)`——H/W 不能被 7 整除时窗口宽窄不一，
单层 `AveragePool` 表达不了，写 49 份切片不划算，按**已知限制**记录。

## X13 单测（`tests/test_xpu_x13_op_bank.py`，21 项）

全部走真实 NPU `TorchExportRunner` + cos/maxabs 断言。首跑 10 passed / 11 failed，
逐项定位后修掉 4 个真 bug、放宽 5 处过严容差（f16 量化地板）：

| 项 | 结论 |
| --- | --- |
| `fmod`/`remainder` | 真 bug：`Mod(fmod=0)` 在 vpux 上仍按 fmod 算 → 改数值公式 |
| `cumsum` | 真 bug：tril 应为 triu |
| `var(keepdim=True)` | 真 bug：`var.dim` 参数位读错（把 unbiased 当 dim） |
| `avg_pool2d(ceil_mode)` | 真 bug：补零+9 分母 ≠ torch 的裁剪分母 |
| `argmax` | 真 bug：输出 int32，需在 runner 边界抬回 int64 |
| `unbind` | 真 bug：Slice 后缺 `Squeeze` |
| `flip/roll/repeat/pad/nearest-exact` | 只是 f16 精度（3e-4~1e-3），容差从 0 放到 2e-3 |
| `var/std` | 相消放大，f16 地板 ~2.5e-3，阈值 3e-3 |
| `prod/norm_p1` | f16 地板，阈值 5e-3 |

## 复现

```powershell
.\.venv\Scripts\python.exe -m pytest tests -o addopts="" -q          # 295 passed
.\.venv\Scripts\python.exe bench\x13_op_probe.py --json docs\x13_op_probe.json   # 63/64
.\.venv\Scripts\python.exe bench\x7_op_probe.py  --json docs\x7_op_probe.json    # 82/82
.\.venv\Scripts\python.exe bench\x7_op_calib.py                                   # 25 项 24 ok
.\.venv\Scripts\python.exe bench\selfcheck.py --full                              # ALL GREEN
```
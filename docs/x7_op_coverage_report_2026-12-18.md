# X7：扩大可用算子覆盖（2026-12-18）

X1–X6 把「PyTorch 模型能不能上 NPU」这件事做通了，但**通不等于覆盖**：
真实模型里稍微换个激活函数、换个归约写法，就会整段掉回 PyTorch。
X7 的目标是把 ATen lowering 注册表扩到能覆盖主流算子，并用真实编译把每个新算子标定进 NPU 能力表。

前置约束不变：不引入 ONNX/OpenVINO runtime、不写 `weights.bin`、不生成 QDQ/量化权重副本。

## 一、扫描基线

新增 `bench/x7_op_probe.py`：80 个用例，覆盖 elementwise / matmul / norm / reduce / conv / shape 六组，
每个用例只做 `torch.export.export(strict=False)` + `partition_exported`（只切分、不编译），
统计 `all_npu / partial / fallback / export_fail`。

初跑结果：**all_npu 35 / partial 8 / fallback 35 / export_fail 2，覆盖率 43.8%**。

关键判断：缺口里绝大多数不是「IR 层不支持」，而是「IR 已经支持、ATen 层没注册 lowering」。
所以这一轮的主战场是 `npux/frontend/aten_lowering.py`，而不是加 IR 算子。

## 二、先修的三处既有 bug

扩覆盖时被新用例撞出来的，都是会算错值的真 bug：

1. `_lower_binary` 静默忽略 `Sub(alpha=)` 与 `Div(rounding_mode=)`——alpha≠1 或 floor/trunc 除法会给出错值。现在两者都校验，非默认值直接拒绝。
2. `_norm_param`（原 `_norm_scale_bias`）只接受 lifted parameter/buffer，导致 `F.batch_norm(x, zeros(C), ones(C))`、`F.group_norm` 传字面量时整段回退。现在字面量张量内联成权重。
3. `_operand` 只认 size==1 的张量常量，其它尺寸的常量张量被拒。现在任意尺寸都可内联。

## 三、新增 lowering（注册表 148 → 206 键）

| 组 | 新增 |
|---|---|
| 别名/无操作 | `clone` `contiguous` `detach` `detach_` `_assert_tensor_metadata`（同 shape Reshape）、`lift_fresh_copy`（常量内联） |
| 常量填充 | `zeros_like` `ones_like` `full_like` → 常量 (1,) + `Expand`（不按元素数内联权重） |
| 激活 | `hardswish` `hardsigmoid`(α=1/6,β=0.5) `leaky_relu` `elu` `selu`(α=1.6732632,γ=1.0507009) `softsign` `softplus` `mish` `log_sigmoid`(Sigmoid+Log) `gelu(tanh)`（Pow 三次项路线） |
| 逐元素 | `log` `log1p` `pow.Tensor_Scalar` `pow.Tensor_Tensor` `square` `reciprocal` `floor` `ceil` `clamp`/`clamp_min`/`clamp_max`→`Clip` `hardtanh` `rsub`(反序 Sub) `addcmul` `lerp` `dropout(train=False)` |
| 矩阵 | `einsum`（通用双操作数）、`scaled_dot_product_attention`（无 mask/无 dropout/非 causal）、`baddbmm` |
| 归约 | `sum.dim_IntList`/`sum.default` `amax` `amin` `linalg_vector_norm(ord=2)` `log_softmax` |
| 归一化 | `instance_norm` `rms_norm`（Mul→ReduceMean→Add ε→Sqrt→Div→Mul γ，全部走已标定层） |
| 卷积 | `conv_transpose2d`（pads_begin/end、output_padding 走 output_shape）、`adaptive_avg_pool2d(1×1)`→`GlobalAveragePool` |
| 形状 | `stack`(Unsqueeze×N+Concat) `index_select`→`Gather` `narrow`→`Slice` |

`einsum` 支持 batch/free/contracted 三类下标，单输入重复下标（对角）与省略号明确拒绝而不是猜。

## 四、三个必须记住的坑

**1. softplus 的稳定式只在正半轴成立**
初版写 `x + log(1 + exp(-|x|))`，实测 cos 0.684。正确形式是 `relu(x) + log(1 + exp(-|x|))`。
也不能直接 `log(1+exp(x))`——x>11 时 f16 的 exp 溢出成 inf。

**2. 同名 MatMul 会被 vpux 折成 xᵀx**
`x @ x`（同一张量喂两个端口）实测 cos≈0.31，输出还对称：编译器把两个操作数认成同一张量后折成了转置乘。
插同 shape `Reshape`、`x*1.0`、`x+0` 都拦不住（会被折回去）。`x @ x.T`、`x.T @ x`、sdpa 的 `q·kᵀ` 都正常。
结论：`_dedupe_matmul_rhs` 直接抛 `LoweringUnsupported`——宁可整段回退，也不出错值。`matmul`/`baddbmm` 都接了这道闸。

**3. `baddbmm` 的 beta/alpha 是 keyword-only**
`aten::baddbmm(self, batch1, batch2, *, beta=1, alpha=1)`。按 5 个位置参数取会拿到 Node 再 `float()` 崩掉。
现在按 keyword 取 beta/alpha，位置只取 3 个。

## 五、能力表标定

新增 `bench/x7_op_calib.py`：给每个 IR 算子构最小图 → `export_ir` → `Compiler().query_network()` + 真 `compile()`，
两关都过才记 `ok`，结果写 `bench/x7_op_calib.json`。16 个 IR 算子 **15 个通过**：

- 通过：HardSwish / HardSigmoid / LeakyRelu / Elu / Selu / Log / Floor / Ceil / ReduceSum / ReduceMax / ReduceMin / InstanceNormalization / ConvTranspose / Reciprocal / LogSoftmax
- 失败：**ReduceL2**——`vclQueryNetworkCreate failed: UNKNOWN`（编译器内部 `Exception from src\inf`），
  所以 `normalize_l2` 只能保持 partial。这是编译器限制，不是我们的 lowering 问题。

`npux/backends/npu/__init__.py` 的 `query_table()` 现在合并 `x7_op_calib.json`（`query_ok and compile_ok` 才 True，已有条目不覆盖）。

## 六、数值对拍

新增 `tests/test_xpu_x7_coverage.py`，**82 项全绿**：

- 46 项图级：新算子整段切到 NPU（`npu_nodes == nodes`）
- 30 项数值：真实 NPU 跑一遍 vs PyTorch，门限 cos ≥ 0.9999、maxabs ≤ 5e-3（MatMul 类 1e-2）
- 6 项负向：`sin` 能力表拒绝、f32→f16 cast 拒绝、`gather` 语义拒绝、`einsum` 对角拒绝、`sdpa` 带 mask 拒绝、同名 MatMul 拒绝

探针自身也修了两个写错的用例（`baddbmm` 的 batch2 形状、`group_norm` 通道数不能整除），`export_fail` 归零。

## 七、最终覆盖率

`bench/x7_op_probe.py`（80 用例）：

| 口径 | 初跑 | X7 后 |
|---|---|---|
| all_npu | 35 | **70** |
| partial | 8 | 4 |
| fallback | 35 | 6 |
| export_fail | 2 | 0 |
| 覆盖率 | 43.8% | **87.5%** |

剩余 10 个不是漏做，是明确的能力边界：

| 用例 | 状态 | 原因 |
|---|---|---|
| `linear` | 1/2 | 探针用字面量权重；真实 `nn.Linear` 无此问题 |
| `normalize_l2` | 1/4 | `ReduceL2` 编译器 QueryNetwork 直接失败 |
| `split` | 2/3 | `split.Tensor` 节点本体未注册（`getitem` 已切 Slice） |
| `index_select` | 1/3 | 内联 `torch.tensor([0,2])` 产生 int64 常量链回退；改 buffer 索引即可整段上 NPU |
| `where` | 0/3 | 需要 bool 张量 + 比较类算子 |
| `masked_fill` | 0/2 | 同上（`lt.Scalar` + `masked_fill.Scalar`） |
| `max_dim` | 0/3 | 多输出 tuple |
| `adaptive_max_pool2d` | 0/3 | 多输出 tuple |
| `gather` | 0/2 | 输出 int64 + IR `Gather` 语义不一致，故意拒绝 |
| `to_float16` | 0/2 | f32→f16 是显式精度边界，且 `_assert_tensor_metadata` 缺静态 shape |

## 八、回归

| 项 | 结果 |
|---|---|
| `pytest tests` | **230 passed**（X6 基线 148，+82） |
| `bench/selfcheck.py --full` | **ALL GREEN 3 项**（单测 50.9s / torch.export 桥接 5.8s / IR→VCL→NPU 2.6s） |
| `bench/torch_xpu_matrix.py`（embedded torch 2.13.0+xpu） | **16/16 全绿**，cos 0.999999634–0.999999949、maxabs ≤0.00199，无退化 |
| 探针结果落盘 | `docs/x7_op_probe.json` |

X6 矩阵复跑与 X6 时数值一致（同 cos/maxabs、同 npu 节点数、权重 host 共享/磁盘 0 B），
说明这一轮加的 lowering 没有把已有路径搞坏。

## 九、下一步

1. **bool 张量链路**（`where` / `masked_fill` / 比较类）：需要 IR 侧支持 i1 输出与 `Greater/Less/Equal` + `Select`，是覆盖率的下一块大头。
2. **多输出 tuple**（`max.dim` / `adaptive_max_pool2d`）：需要在 lowering 返回值上支持多结果打包，attention mask、池化索引都依赖它。
3. **int64 索引常量**：把 `torch.tensor([...])` 的常量链改成直接内联 `Gather` 索引，可顺手解决 `index_select`、部分 `gather` 场景。
4. **`ReduceL2`**：等编译器侧可用，或改用 `Sqrt(ReduceSum(x²))` 绕开（需要多一次对拍确认精度）。
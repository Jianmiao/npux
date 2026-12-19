# X57（2026-12-20）：非零 / 唯一 / 动态输出形态的静态化与回退诊断

## 目标

`torch.export` 图里，`nonzero`、`masked_select`、`unique`、`bincount` 以及运行时
`repeats` 的 `repeat_interleave` 会带未绑定符号 `u0`：输出元素个数由运行时数据
决定，静态 NPU IR 无法预分配输出。本轮区分两类情况处理：

1. **输出长度可静态推导的形态**：直接下沉为全 NPU 静态图（`histc`、编译期常量
   `repeats` 的 `repeat_interleave`）；
2. **真正数据依赖的动态输出**：保留 PyTorch 回退，但把「没写 lowering」升级为
   可查询的显式诊断（`LoweringDynamicOutput` / `dynamic_output_shape`）。

## 实现

### 1. `histc` 静态分箱下沉（`aten.histc.default` / `histc`）

- 输出恒为 `[bins]`，用「分箱号 + one-hot + 轴向 ReduceSum」实现：
  `diff = x - min` → `floor(diff * bins / (max - min))` → Clip 到 `[0, bins-1]`
  → 区间有效掩码（沿用比较 lowering 的 `BIG=4096` 夹取法）→ 与常量中心
  `arange(bins)` 求 `1 - |idx - center|` → Clip 得 one-hot → 乘有效掩码 →
  `ReduceSum(axis=0)`。
- 与 PyTorch 边界语义一致：区间外元素丢弃；左闭右开分箱；最大值钳进最后一箱；
  `bins=1` 可跑。
- 默认 `min==max==0` 的自动量程需要按运行时数据求 min/max，箱边界不是静态常量，
  保留回退并给出 `unsupported_lowering: histc min==max...`（输出长度不变，不误报为
  动态输出 shape）；`min > max`、非有限 min/max 同样显式拒绝。
- 覆盖 Aria MoE 的 token-per-expert 统计链路：
  `topk(indices) → flatten → to(float32) → histc(bins=E, min=0, max=E-1)` 单段全 NPU。

### 2. `repeat_interleave` 编译期常量 repeats 静态化

- `repeat_interleave.self_Tensor` / `self_int` 的重复次数若可经
  `_const_eval_torch` 求出（字面量 lifted 常量、`lift_fresh_copy → detach_`
  常量链、模块 buffer、常量表达式），在前端求出 repeats 数组并推导静态输出
  shape（`_Builder(..., out_shape=...)` 显式覆盖 torch.export 的未绑定符号 `u0`），
  再用 `np.repeat(arange(...), repeats)` 展开成常量 `Gather` 索引。
- 支持：指定 `dim`、`dim=None`（摊平重复为一维）、标量常量 / 单元素张量
  （0-D 或 `[r]`，按 PyTorch 广播为标量重复）、`output_size=` 静态声明（校验与
  repeats 求和一致）。
- `torch_export._INDEX_CONSUMERS` 纳入 `aten.repeat_interleave.self_Tensor`，把
  `lift_fresh_copy / detach_` 常量链吸收掉，避免段里残留无消费者的索引常量输入。
- `repeats` 是运行时张量时输出长度随 repeats 求和变化，抛
  `LoweringDynamicOutput`；给定 `output_size=` 时长度虽固定但索引仍依赖运行时
  repeats，给普通 `unsupported_lowering`（不冒充动态 shape）。
- `repeat_interleave.Tensor`（`torch.repeat_interleave(repeats)` 形态）：
  `output_size=None` 时给动态输出诊断；给定 `output_size` 时暂不展开运行期索引。

### 3. 动态输出回退诊断

- 新增 `LoweringDynamicOutput(LoweringUnsupported)`，`torch_export._decide` 捕获后
  写入 `fallback_reasons` 前缀 `dynamic_output_shape: ...`（区别于
  `unsupported_lowering` 与 `runtime_index_fallbacks`）。
- 注册显式诊断 stub（仅抛 `LoweringDynamicOutput`，不产出 IR）：
  `nonzero.default/nonzero`、`masked_select.default/masked_select`、
  `_unique2.default/_unique2`、`unique.default/unique`、`unique_dim.default`、
  `unique_dim_consecutive.default`、`unique_consecutive.default`、`bincount.default`。
- `getitem` 读取 `unique*` 多输出的 values 时把生产者的动态原因传播到
  `getitem_*` 节点，`plan.fallback_nodes` 与诊断原因保持一致。
- `TorchExportPlan.dynamic_output_fallbacks` 可直接捞出 `{node: reason}`；
  `plan.describe()` 与 `TorchExportRunner.summary()["dynamic_output_fallbacks"]`
  同步暴露。

## 注册表与测试

- 注册表 **448 → 467 键**（+19：`histc.default`/`histc` 2 键、
  `repeat_interleave.Tensor` 1 键、动态输出诊断 stub 16 键）。
- 新增 `tests/test_xpu_x57_dynamic_output.py` **22 passed**：
  - `histc` 显式区间 4 组（含 Aria 整数形态与边界值）全 NPU 精确对拍；
  - `topk → flatten → float32 → histc` MoE 统计链单段全 NPU；
  - `repeat_interleave` 常量 repeats 6 组（dim/标量张量/单元素张量/dim=None/
    output_size）+ buffer repeats 1 组全 NPU 精确对拍；
  - 运行时 repeats、nonzero、masked_select、unique（含 getitem 传播）、bincount、
    `repeat_interleave.Tensor` 的动态诊断断言；
  - `output_size` 静态声明与 `histc` 默认量程不误报动态输出 shape；
  - runner `summary()` 诊断字段与回退数值对拍。
- 回归：X55 / X56 / X22 / 导出 PoC / X1 lowering 共 **82 passed**；
  全量 pytest **812 项收集，exit 0（1 skipped，0 failed）**。

## 边界

- `nonzero` / `masked_select` / `unique` / `bincount` 及运行时 repeats 的
  `repeat_interleave` 输出长度本质上依赖运行时数据，仍回退 PyTorch；本轮提供的是
  可查询诊断而非伪造静态输出。
- `histc` 默认 `min==max==0` 自动量程、非有限输入未下沉；显式区间路径对 NaN 输入
  未单独做过滤处理。
- `histc` one-hot 张量为 `[N, bins]`，图规模随元素数与箱数乘积增长。
- `repeat_interleave` 仅内联编译期常量 repeats；运行时 repeats 即使给了
  `output_size` 也未做运行期索引展开。

报告：`docs/x57_dynamic_output_2026-12-20.md`。
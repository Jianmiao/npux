# X17：真实第三方模型整网全 NPU（ResNet18 / MobileNetV3 / BERT）

日期：2026-12-18
阶段：X17
状态：**3/3 模型 0 回退、单段全 NPU**

## 1. 为什么要做这一阶段

X13 度量「真实用法下的单个算子」，X14 度量「真实 block」，但两者都是我们自己构造的模块。
X17 换口径：直接拿**别人写好的、线上在跑的模型**——torchvision 的 ResNet18 / MobileNetV3-Small，
transformers 的 BERT。度量只有一条：整张图有几个节点掉回 PyTorch。

## 2. 首次接入踩到的四个真问题

### 2.1 原地变体没有 lowering（ResNet18 上 25 个节点回退）

ResNet 的 BasicBlock 写的是：

```python
out += identity          # aten.add_.Tensor
out = self.relu(out)     # relu(inplace=True) → aten.relu_.default
```

`add_.Tensor` / `relu_.default` 一个都没注册，ResNet18 上统计到 **17 个 `relu_` + 8 个 `add_.Tensor`** 回退，
残差块被切成碎片。

关键判断：FX 图是**有序 DAG**，原地节点自己就代表「写完之后的值」，更晚的读者引用的也是这个节点；
更早的读者排在原地节点之前，本来就该读到写前的值。所以把原地改写当成「产出新张量、基张量不再变」
在按序执行时**数值等价**。

于是加了一张别名表（`_INPLACE_ALIASES`），把原地变体直接指到对应 out-of-place lowering：

| 类别 | 覆盖 |
| --- | --- |
| 算术 | `add_` / `sub_` / `mul_` / `div_`（Tensor 与 Scalar）、`pow_`、`neg_`、`abs_` |
| 激活 | `relu_` / `sigmoid_` / `tanh_` / `hardswish_` / `hardsigmoid_` / `leaky_relu_` |
| 其它 | `clamp_`、`hardtanh_`、`sqrt_`、`rsqrt_`、`dropout_`、`feature_dropout_` |

注册表 283 → **305** 键（其中 22 个是原地别名）。

### 2.2 BERT 的 bool 掩码链被白名单挡住

transformers 的 sdpa 路径把 `attention_mask` 变成 4D bool：

```
ge(unsqueeze_8, 0) → expand([2,-1,16,16]) → scaled_dot_product_attention
```

`ge` 的输出是 bool，只有被判定为「数值掩码」才允许下沉；判定条件是「所有消费者都在 `_MASK_USERS` 里」。
而 `_MASK_USERS` 只有 where/masked_fill/logical_not/sdpa，**没有 `expand`**，于是 `ge` 不被标记、
报「输出 dtype bool 暂不支持」。

修法：把掩码链上的**纯形状算子**也当掩码消费者——`expand` / `unsqueeze` / `squeeze` / `view` / `reshape` /
`t` / `transpose` / `contiguous` / `clone`。它们不改变 0/1 语义，只是把掩码搬到广播形状上。

### 2.3 索引常量链吸收过宽（段里缺输入 `expand`）

索引常量的吸收规则原来是：int64 节点、所有消费者都是 `index_select`/`embedding`/`gather` → 吸收
（因为索引值会被 lowering 内联成 i32 权重）。

但 `embedding` 的 lowering 实际是**运行时 Gather**（`Gather(weight, idx)`），根本不内联索引；
BERT 的 `token_type_ids` 是 buffer，导出成 `b_..._token_type_ids → expand`，被吸收后 Gather 引用了一个不存在的名字，
编译器侧报「NPU 段 0 缺少输入 expand」。

修法两步：
1. `_INDEX_CONSUMERS` 去掉 `embedding`（只有 `index_select`/`gather` 真正内联）；
2. 新增 `_literal_int_root()`：只有能沿 `_to_copy`/`detach`/`clone`/`t` 链追到 **`lift_fresh_copy` 字面量**的
   才允许吸收；从 placeholder（buffer、图输入）扩出来的 int64 索引是运行时张量，一律保留成节点。

### 2.4 未训练 torchvision 模型的输出会塌到 1e-9

`weights=None` 时 BN 的 running stats 全 0、分类头初始化极小，整网输出量级 1e-9，cos 对拍变成 0/0 没意义。
探针与测试里统一重填一遍：BN `running_mean~N(0,0.1)`、`running_var=1`、权重 `N(1,0.05)`，其余权重 `N(0,0.05)`。

## 3. 实测

| 模型 | 节点数 | 回退 | 段数 | cos | maxabs | 分区耗时 | 编译+首跑 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| torchvision ResNet18（1×3×64×64） | 69 | **0** | 1 | 0.9999997 | 2.1e-3 | — | ~3 s |
| torchvision MobileNetV3-Small（1×3×64×64） | 157 | **0** | 1 | 0.9999998 | 1.9e-4 | — | ~2 s |
| transformers BERT-tiny（2×16 tokens，2 层） | 78 | **0** | 1 | 0.9999999 | 2.6e-4 | — | ~1.2 s |

> ResNet18 的 logits 在随机权重下量级到 1e2，绝对误差 2e-3 相对峰值约 2e-5；探针用「绝对 ≤1e-2 或 相对 ≤1e-2」双口径。

门禁：

- 全量单测 **311 passed**（新增 `tests/test_xpu_x17_real_models.py` 5 项：3 个模型 + 原地别名注册 + 索引吸收负向）
- X13 真实用法探针 64/64、X14 整块探针 12/12、X7 最小集探针 82/82
- 标定 25 项 24 ok、selfcheck ALL GREEN 3 项、X6 矩阵 16/16
- lowering 注册表 **305** 键

## 4. 已知缺口（下一阶段）

BERT **传显式 padding `attention_mask`** 时还有一段 bool 链没适配：

```
to.device → new_ones → ge → to.dtype_layout → __and__.Tensor → index.Tensor → to.dtype_layout → __and__.Tensor
```

对应 transformers 的 `_prepare_4d_attention_mask`（把 padding mask 与 causal mask 做与运算、按 index 展开）。
需要补：`to.device`/`to.dtype_layout`（bool 恒等）、`new_ones`（bool 常量）、`__and__/__or__/__xor__`（0/1 乘加）、
`index.Tensor`（整数索引 Gather 到 bool 张量）。这是 X18 的目标；当前不带 padding mask 的 BERT 已整网全 NPU。

## 5. 复现

```powershell
cd E:\Intel NPU推理后端自建
.\.venv\Scripts\python.exe bench\x17_real_models.py --json docs\x17_real_models.json
.\.venv\Scripts\python.exe -m pytest tests\test_xpu_x17_real_models.py -o addopts="" -q --disable-warnings
```
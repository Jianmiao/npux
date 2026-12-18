# X18：显式 padding `attention_mask` 的 bool 掩码链下沉（2026-12-18）

## 为什么要做

X17 的 BERT 用例只喂 `input_ids`，mask 是 transformers 内部造的全 1。真实推理几乎都会
传 `attention_mask`，而 transformers 拿到显式 mask 后会导出一条和 X17 完全不同的图：

```
to(am → bool) → new_ones() → ge(arange, 0) → to(bool)
→ and → index(to, [unsqueeze(arange(B)), unsqueeze(arange(S))])
→ to(bool) → and → expand([B,1,S,S]) → sdpa(attn_mask=...)
```

两件事之前没覆盖：

1. `x[i0, i1]`（`mask[:, None, None, :]` 的导出形态）没有 lowering；
2. 这条链是 **bool 掩码 + 整数索引** 混在一起，dtype 一旦落错，编译器立刻拒绝。

## 做法

### 1. `index.Tensor`：索引内联成常量，一次 Gather

索引全是 `arange/unsqueeze/add/expand` 拼出来的**静态值**，没必要在 NPU 上算：

- 新增 `_eval_int_const()`：lowering 期把 `arange / unsqueeze / squeeze / view / reshape /
  expand / t / slice / add / sub / mul / ge|gt|le|lt|eq|ne / and|or|xor / to / new_ones /
  ones / full / zeros / lift_fresh_copy / clone / detach` 这条链算成 numpy 常量；
- `_lower_index_tensor()`：`lin = i0 * n1 + i1` 直接算成 **i32 权重**，`Reshape → Gather(axis=0,
  batch_dims=0) → Reshape` 三步收口。运行时整数索引暂时不做（IR 侧会把 i32 中间张量统一成
  浮点，编译器报 “Indices element type must be of an integral number type”）。

### 2. `and` 链的恒真消去

`new_ones() & (arange >= 0) & mask` 里前两项是**恒真常量**。`_lower_bool_and` 现在会：

- 两侧都能求值 → 全 1 就直通另一侧、全 0 就落 0 常量；
- 只能求一侧 → `_peel_true_and()` 把 `(ones & x)` 剥出 `x` 再比。

这不只是省节点：vpux 会把**常量折叠成 f32**，和 f16 的运行时掩码做 `Mul` 时直接报
`Arguments do not have the same element type (f32 vs f16)`。把恒真项消掉，冲突面就没了。

### 3. 精度链路的四处框架修复

| 位置 | 问题 | 修法 |
| --- | --- | --- |
| `ir_export._norm_dtype` | `bool` 原样透传 → 端口写成 `BOOLEAN`，编译器报 `Failed to find BOOLEAN` | bool 与浮点一起归一到整图精度（数值掩码 = 0/1 浮点） |
| `ir_export._emit_cast` | 输出 dtype 是 bool 时把 `Convert` 写成 boolean | bool 目标按 weight_dtype 落 f16/f32 |
| `ir_export._bind_out` | `Expand/Reshape/Gather/Slice/Concat/...` 一律按 weight_dtype 绑输出，搬数据层把整数/掩码精度改掉 | 这些层输出精度**继承输入端口**（新增 `_DTYPE_PRESERVING`） |
| `ir_export.export` | 段边界张量常记成 f16，f32 档编译时 Parameter 仍写 f16，和段内 f32 常量混型 | Parameter 的浮点（含 bool）一律用 weight_dtype |
| `npu.compile_blob._io_prec` | `TensorSpec` 按图里原始 dtype 声明（f16/boolean），和 XML 端口对不上 | 浮点与 bool 一律用整图编译精度，只有整数保 i32/u8/i8 |
| `aten_lowering._lower_to_layout` | `to(bool)` 直接 Reshape，整数输入把 i32 一路带下去 | int → `Cast` 到整图浮点精度（目标由权重缓冲区的实际 dtype 决定） |

## 结果

`bench/x18_padding_mask.py`（3 个用例：BERT-tiny 右 padding、BERT-tiny 左 padding、单 block
masked attention）：

| 用例 | 回退 | 段 | cos | maxabs | 掩码效果 |
| --- | --- | --- | --- | --- | --- |
| bert_tiny_right_pad | 0 | 1（全 NPU） | 0.9999998 | 2.4e-4 | 7.5e-4 |
| bert_tiny_left_pad | 0 | 1（全 NPU） | 0.9999999 | 2.6e-4 | 2.6e-3 |
| masked_attention | 0 | 1（全 NPU） | 0.9999998 | 1.3e-3 | — |

`X18 PADDING MASK cases=3 all_npu=3 coverage=100.0%`

- 新增 `tests/test_xpu_x18_padding_mask.py` 5 项（左右 padding 整网、masked attention 单 block、
  注册表键检查、常量索引求值器），全量 **316 passed**；
- 复跑既有门禁无回退：X17 3/3、X14 12/12、X13 64/64、X7 82/82；
- 注册表 305 → **318** 键。

## 已知限制

- 运行时（非静态）整数索引仍不下沉：IR 侧整数中间张量会被整图精度统一成浮点，
  Gather 索引要求整数。要做的话得先让 `Reshape/Gather` 之外的算术层支持 i32 输出。
- padding-mask 这条链目前要在 **f16 档**（`dtype="float16"`）编译：f32 档下 VCL 会把图
  自动降到 f16，但**标量常量保持 f32**，sdpa 里的 `mask * -1` 就撞型。这是 vpux 侧行为，
  与本项目前端无关，已在 `docs/usage.md` 注明。
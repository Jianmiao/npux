# X43：遗留 / 多模态文本架构第四轮整模型扫描（6/6 单段全 NPU）— 2026-12-19

## 背景与动机

X42 完成后继续清理 transformers 5.5.4 的遗留/多模态文本架构，并收口 X42 记录中
Pegasus-X 与 ProphetNet 两个编译器边界。统一 hidden/d_model=64、4 头、f16、
weights `normal_(0, 0.05)`；encoder-only seq=8、2 层，Seq2Seq 为 encoder seq=8 /
decoder seq=6、1 层。共 6 个架构：

- 本轮前端 / lowering 修复后跑通（5）：ProphetNet / PegasusX / Bros / Canine / LayoutLMv3；
- 原生直接通过（1）：BigBirdPegasus（`attention_type="original_full"`）。

## 本轮前端 / lowering 修复

1. **ProphetNet — 整数输出 `where` 先转浮点再 Cast 回 i32**（`aten_lowering.py` `_lower_where`）：
   相对位置分桶 `where_1` 是 int32 输出（分支为 i32），原 lowering 直接把 i32 分支与
   f16 0/1 掩码相乘，IR 声明 int32 但底层 Add/Mul 输入混型，vpux 把输出推成 f16 后与
   下游 i32 常量撞型。现在 `out_is_int` 分支把整数分支 Cast 到 float32（临时端口显式
   声明 float32）、用 `a*m + c*(1-m)` 掩码线性组合，最后 `Cast(to=6)` 回 int32。
   `_float_port` 也会按节点 meta 判断上游 i32（修 LayoutLMv3 同类问题）。
2. **Pegasus-X — lifted 标量 f64 常量链降级 + 别名 + 0-D shape**（`torch_export.py` / `aten_lowering.py`）：
   `np.log(10000.0)` 被 `torch.export(strict=True)` 提升为 `CONSTANT_TENSOR` 占位符
   （`c_m_encoder_embed_positions_lifted_tensor_0` 等 4 个），目标值为 0-D float64；
   链为 `clone → log → divide.Tensor → negative.default → mul`。`_downgrade_scalar_f64_ops`
   扩展为：先按 input_specs 把 placeholder→target 映射，对标量 f64 `ep.constants[target]`
   替换为 float32 Tensor 并更新 placeholder meta；再按节点顺序把输入全为标量 f32 的
   纯标量 f64 节点（clone/log/divide/negative 等）meta 降为 float32。`aten_lowering.py`
   新增 `negative.default` / `negative` → `Neg`、`divide.Tensor` / `divide.default` /
   `true_divide.Tensor` / `true_divide.default` → `Div`。`_build_npu_segment` 对
   `low.shapes.get(out_name)` 与输出 shape 改为显式 `is None` 判断，避免 0-D 空 tuple `()`
   被 falsy 吞掉。
3. **Bros / Canine — 整数激活与浮点常量混合算术 Cast**（`aten_lowering.py` `_lower_binary`）：
   Bros 的 `aten.index(...) * 100.0` 与 Canine 的整数位置/哈希链出现 `Multiply(i32, f16)`
   导致 vpux `element::Type::merge` 失败。`_lower_binary` 现按操作数 meta / 常量 dtype 判定
   int/float 类型，一侧 i32 一侧浮点时先把整数侧 `Cast(to=1)` 到 float32 端口，并同步节点
   meta `npux_float_dtype`，输出按浮点走。
4. **Canine — `max_pool1d` lowering + 整数 `remainder` 浮点中转**（`aten_lowering.py`）：
   新增 `@register("max_pool1d.default", "max_pool1d")` `_lower_max_pool1d`：3D `[N,C,L]`
   输入先 Unsqueeze 成 `[N,C,1,L]`，复用 IR `MaxPool(kernel=[1,k], strides=[1,s],
   pads=[0,p,0,p])`，再 Squeeze 回 `[N,C,Lout]`（无 dilation、ceil_mode=False）。
   `_lower_mod_scalar` 对 `b.int_mode` 且整数标量除数的 remainder，先把 i32 输入 Cast 到
   float32 做 `x − floor(x/y)·y`，最后 Cast 回 i32（修正 `(id*k+pos) % buckets` 哈希链）。
5. **LayoutLMv3 — `clip` / `t` lowering + 浮点→int 截断链端口**（`aten_lowering.py`）：
   新增 `clip.default` / `clip.Tensor` 复用 `_lower_clamp_tensor`（`b.int_mode` 时 min/max
   落 int32 常量）；新增 `@register("t.default", "t")` `_lower_t`（仅 2D，Transpose perm=[1,0]）。
   `_lower_to_layout` 的 `float→int` 截断分支（`trunc(x)=x−fmod(x,1)`）显式设置
   `npux_float_dtype` 与 `b.out_dtype`，避免下游 `add_8` 把 +16 当 i32 常量；`_lower_where`
   `_float_port` 按节点 meta 判断上游 i32。
   注：LayoutLMv3 小配置需满足 `4*coordinate_size + 2*shape_size == hidden_size`，
   本轮取 `coordinate_size=12, shape_size=8`（hidden=64）。

## 结果

`bench/x43_more_text_sweep.py --json docs/x43_more_text_sweep.json`：

| case | fallback | segments | nodes | graph_ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| prophetnet | 0 | 1 (npu) | 266 | 335 | 0.9999999 | 1.47e-4 | 7.233e-4 | OK |
| pegasus_x | 0 | 1 (npu) | 194 | 444 | 0.9999998 | 2.67e-4 | 1.029e-3 | OK |
| bigbird_pegasus | 0 | 1 (npu) | 179 | 211 | 0.9999999 | 1.66e-4 | 6.046e-4 | OK |
| bros | 0 | 1 (npu) | 147 | 966 | 0.9999999 | 2.04e-4 | 8.836e-4 | OK |
| canine | 0 | 1 (npu) | 188 | 270 | 0.9999999 | 2.20e-4 | 1.220e-3 | OK |
| layoutlmv3 | 0 | 1 (npu) | 193 | 280 | 0.9999999 | 2.22e-4 | 1.062e-3 | OK |

**6/6 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x43_more_text_sweep.json`。

## 边界记录

- **xLSTM**：小配置（`chunk_size=8` 等）前向报 `The expanded size of the tensor (8) must
  match the existing size (16) at non-singleton dimension 2`，属模型内部 chunk/seq 形状约束，
  未纳入；
- **CPM-Ant**：导出 24 个 fallback，主要为 bool 掩码链（`ne/eq/logical_not/and/lt/to`）
  超出现有 `_MASK_USERS` 范围、`where.Scalar` 未适配、`scalar_tensor.default` 未适配、
  `masked_fill` 的 mask 不是边内布尔掩码节点，且含 fallback 段 VPUX 报
  `element::Type::merge`，留后续；
- **LongT5**：小配置仍导出 `segments=[]`（无 NPU 段）；
- **Funnel/Tapas** 未绑定符号形状、**Longformer** 数据相关 `item()` 控制流、**T5 完整模型**
  VPUX 限制、**Reformer LSH**、MoE 动态 expert 循环沿用前轮记录，留后续；
- `layoutlmv2` / `layoutxlm` 需图像输入与视觉 backbone 配置，`dbrx` / `switch_transformers` /
  `t5gemma` / `t5gemma2` 尚未探查。

## 验收

- `bench/x43_more_text_sweep.py --json docs/x43_more_text_sweep.json`：**6/6 OK**
- `tests/test_xpu_x43_more_text.py`：**6 passed**（6 个整模型 NPU 对拍）
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**560 passed**（387.14s）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**（401.3s）
- ATen lowering 注册表：366 → **378** 键（新增 `negative.default`、`negative`、
  `divide.Tensor`、`divide.default`、`true_divide.Tensor`、`true_divide.default`、
  `max_pool1d.default`、`max_pool1d`、`clip.default`、`clip.Tensor`、`t.default`、`t`）

## 遗留 / 下一阶段候选（X44）

- CPM-Ant：bool 掩码链扩展（`_MASK_USERS` / `scalar_tensor` / `where.Scalar` / `masked_fill`）；
- xLSTM：chunk/seq 形状约束定位与小配置跑通；
- LongcatFlash / NllbMoe / GraniteMoe* / JetMoe MoE 动态路由静态化；
- Reformer LSH 路径；LongT5 `segments=[]`；Longformer 全局注意力动态判断；
- layoutlmv2 / layoutxlm / dbrx / switch_transformers / t5gemma / t5gemma2 探查；
- 整数 `GatherElements` 大整数域精确 `Gather` 展平实现；
- topk 双输出合并 pass、qwen3_next seq32/64 VPUX 编译限制、掩码 sum 长上下文 f32 精度路径。
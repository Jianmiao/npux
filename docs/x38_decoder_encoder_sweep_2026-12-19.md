# X38：剩余 Decoder / Encoder 架构扫描（16 架构单段全 NPU）— 2026-12-19

## 背景与动机

X37 完成状态空间 / 线性循环第三轮后，继续探查 transformers 5.5.4 中尚未覆盖的
Decoder / Encoder 架构。本轮选出一批可构造、可导出、尺寸适合快速整网编译对拍的
16 个架构，统一配置 hidden=64、seq=8、2 层、4 头、f16、weights
`normal_(0, 0.05)`，逐个检查前端回退、vpux 编译与 NPU 数值对拍。

## 改动

### `npux/frontend/torch_export.py`

- `_MASK_USERS` 增加 `aten.slice.Tensor`、`aten.slice`、`aten.expand_as.default`、
  `aten.sum.dim_IntList`：GPT-Neo 的 bool `attention_bias` 会经 slice 进入 `where`；
  XLM 的位置链 `ne → sum → unsqueeze → eq → masked_fill` 也涉及这些算子，补齐后
  两例前端回退均从 2 / 6 降到 0。

### `npux/frontend/aten_lowering.py`

- `_lower_einsum`：修复 4D 及以上输出重排。原实现把两个操作数压成 3D `(bt,m,n)`
  后直接用完整输出 `order` 生成 Transpose；当完整输出秩与 3D 不同时，vpux 报
  `Transpose order rank 不匹配`（XLNet `INVALID_ARGUMENT`）。现在若 `order` 非恒等
  且 3D 形状与完整 `names_c` 不一致，先 Reshape 回完整形状，再 Transpose，最后
  Reshape 到输出。
- `_lower_slice`：bool lifted weight（GPT-Neo 的 causal/global `attention_bias`
  buffer）在 host 侧按 slice 区间切好并内联成 0/1 浮点常量（Identity 收口）。
  此前 vpux 把 Slice 常量折叠成 boolean 常量，随后和 f16 做 Mul 报
  `Multiply (f16 vs boolean)` element type 不一致。
- 掩码求和浮点链：新增 `_adopt_masked_sum`（`sum.dim_IntList` / `sum.default`
  输入是 `npux_mask_node` 时输出声明为 mask 浮点精度并写
  `meta["npux_float_dtype"]`）；`_Builder`、`_adopt_float_input`、`_lower_to_layout`、
  `_lower_unsqueeze`/`_lower_squeeze`/`_same_shape_copy` 沿 `npux_float_dtype`
  传播；`_lower_compare` 对两侧整数 FX 操作数都做 Cast，但已经由浮点 IR 承载的
  节点（带 `npux_float_dtype`）不重复 Cast。修复 XLM
  `ne→ReduceSum(i32)→to→unsqueeze` 与 f16 arange 相减撞型。
- `_lower_where`：改为 `a*m + c*(1-m)`。此前 `c + (a-c)*m` 在 GPT-Neo 的
  `c = torch.finfo(float32).min` 场景下，c 钳到 -30000 后 `a-c` 在 f16 里吞掉
  小注意力分数，m=1 的位置被算回 0，整网输出 NaN。新形式在 m=1 时 `c*0` 精确为
  0、a 原样保留，m=0 时 c 原样保留。

### `npux/frontend/ir_export.py`

- `_const`：f16 权重/常量落盘前，把超过 f16 最大有限值 65504 的有限值夹到
  ±30000（与前端 `_safe_f16_scalar` 口径一致），避免 `torch.finfo(dtype).min`
  （-3.4028e38）转成 -inf 后参与 where 产生 `inf - inf = NaN` 并消除
  `overflow encountered in cast` 警告。

无新增 ATen 注册键，注册表保持 **358** 键。

## 结果

`bench/x38_decoder_encoder_sweep.py`（hidden=64、seq=8、f16、2 层、4 头）：

| case | fallback | segments | nodes | IR ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| codegen | 0 | 1 (npu) | 188 | 217 | 0.9999999 | 1.84e-4 | 8.338e-4 | OK |
| xlnet | 0 | 1 (npu) | 82 | 258 | 0.9999998 | 2.50e-4 | 1.130e-3 | OK |
| modernbert | 0 | 1 (npu) | 158 | 197 | 0.9999998 | 1.50e-4 | 6.531e-4 | OK |
| modernbert_decoder | 0 | 1 (npu) | 180 | 221 | 0.9999997 | 2.28e-4 | 1.039e-3 | OK |
| bitnet | 0 | 1 (npu) | 204 | 244 | 0.9999984 | 4.39e-4 | 1.872e-3 | OK |
| helium | 0 | 1 (npu) | 187 | 233 | 0.9999998 | 3.61e-4 | 1.106e-3 | OK |
| nanochat | 0 | 1 (npu) | 198 | 240 | 0.9999998 | 2.72e-3 | 8.619e-4 | OK |
| eurobert | 0 | 1 (npu) | 152 | 183 | 0.9999998 | 3.10e-4 | 9.476e-4 | OK |
| glm | 0 | 1 (npu) | 198 | 244 | 0.9999996 | 3.33e-4 | 1.232e-3 | OK |
| diffllama | 0 | 1 (npu) | 214 | 258 | 0.9999994 | 2.85e-4 | 1.281e-3 | OK |
| nomic_bert | 0 | 1 (npu) | 115 | 138 | 0.9999999 | 3.74e-4 | 8.884e-4 | OK |
| ernie | 0 | 1 (npu) | 63 | 95 | 0.9999999 | 2.63e-4 | 1.259e-3 | OK |
| megatron_bert | 0 | 1 (npu) | 73 | 84 | 0.9999999 | 2.50e-4 | 8.517e-4 | OK |
| albert | 0 | 1 (npu) | 75 | 99 | 0.9999998 | 3.35e-4 | 1.548e-3 | OK |
| gpt_neo | 0 | 1 (npu) | 122 | 140 | 0.9999999 | 1.95e-4 | 8.720e-4 | OK |
| xlm | 0 | 1 (npu) | 106 | 134 | 0.9999998 | 3.36e-4 | 1.488e-3 | OK |

**16/16 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x38_decoder_encoder_sweep.json`。

## 边界记录

- 本轮探查但未纳入的架构：
  - `fnet`：`fft_fftn.default` / `real.default` 不支持（FFT 链）；
  - `reformer`：导出期 `RuntimeError: Tried to erase Node dropout_10 but it still
    had 1 users in the graph`；
  - `chameleon`：构造报 `AttributeError: 'NoneType' object has no attribute 'get'`
    （与 `vq_config` 有关）；
  - `GraniteMoeHybrid / GraniteMoe / GraniteMoeShared / JetMoe`：旧式 MoE 路由
    仍有 `item` / `sort` / `index_add` / 动态形状；
  - `Gemma3n / LongcatFlash / NllbMoe`：尚未探查成功。
- `_lower_where` 通用形式从 3 个 IR op 增加到 4 个（多 `Sub(1-m)`、多一次 Mul），
  部分用例 graph_ops 比上一轮记录多 1–2 个，属于预期变化。
- 掩码 sum 位置计数走 f16：seq 长度 ≤ 2048 时整数精确；更长上下文若需要精确
  位置计数，后续可单独用 f32 承载。

## 验收

- `bench/x38_decoder_encoder_sweep.py --json docs/x38_decoder_encoder_sweep.json`：
  **16/16 OK**
- `tests/test_xpu_x38_decoder_encoder_arch.py`：**18 passed**（16 个整模型 +
  `_MASK_USERS` X38 键 + where 大负常量回归探针）
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**510 passed**（297.86s）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项（309.8s）**
- ATen lowering 注册表：**358** 键

## 遗留 / 下一阶段候选（X39）

- `fnet` FFT / `reformer` 导出期 dropout 节点清理；
- `chameleon` / `Gemma3n` / `LongcatFlash` / `NllbMoe` 构造与混合架构探查；
- `GraniteMoe* / JetMoe` 旧式 MoE 动态路由；
- topk 双输出合并 pass、qwen3_next seq32/64 VPUX 编译限制；
- 掩码 sum 长上下文 f32 精度路径。
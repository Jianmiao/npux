# X21：decoder 类架构扫（llama / qwen2 / qwen3 / mistral / opt / bart_decoder + KV cache）与显式诊断

日期：2026-12-18
前置：X20（六架构族压力扫）、X18/X19（数值掩码链与「运行时整数索引不下沉」的遗留限制）
结论：**8 例整网单段全 NPU、0 回退、0 编译错误**（覆盖率 **100%**，cos ≥ 0.9999997、
maxabs ≤ 3.2e-4）。注册表 330 → **334** 键。顺带把「运行时整数索引不下沉」做成显式诊断。

## 为什么做

X19/X20 扫的都是 encoder / patch 类结构；真正到 LLM 推理，decoder 形态有四类 encoder 没有的东西：

- GQA + RoPE（`rotate_half` = `cat(-x2, x1)`，Q 4 头 / KV 2 头）与 `LlamaModel` 的 `@torch.no_grad()`；
- transformers 5.x `masking_utils` 的 packed-sequence 位置链（`diff → ne → cumsum → index → eq → sdpa`）；
- 真实 decode 步的 KV cache 输入（`DynamicCache(ddp_cache_data=[(k0, v0), ...])`，past 8 + 新 token 1）；
- cross-attention decoder（`BartDecoder` 吃 `encoder_hidden_states` + `encoder_attention_mask`）与
  学习式绝对位置嵌入的 `OPT`。

| 用例 | 结构特点 | 节点 | 结果（cos / maxabs / ms） |
| --- | --- | --- | --- |
| `llama_l1` | 1 层 Llama，GQA 4q/2kv，RoPE + RMSNorm + SwiGLU | 118 | 全 NPU（0.9999998 / 1.79e-4 / 5374） |
| `llama_l2` | 2 层同族 | 176 | 全 NPU（0.9999997 / 3.11e-4 / 1620） |
| `llama_kv_decode` | 2 层 + `DynamicCache` past 8、新 token 1（真实 decode 步） | 176 | 全 NPU（0.9999998 / 1.75e-4 / 1315） |
| `bart_decoder` | 2 层 decoder，self-attn + cross-attn + encoder mask | 127 | 全 NPU（0.9999999 / 1.91e-4 / 1530） |
| `qwen2_l1` | Qwen2 1 层（GQA + RoPE，QKV bias） | 118 | 全 NPU（0.9999997 / 2.00e-4 / 1255） |
| `qwen3_l1` | Qwen3 1 层（带 q/k RMSNorm，`head_dim=16`） | 134 | 全 NPU（0.9999997 / 3.15e-4 / 1160） |
| `mistral_l1` | Mistral 1 层（GQA，`sliding_window=None`） | 118 | 全 NPU（0.9999998 / 1.79e-4 / 1016） |
| `opt_l1` | OPT 1 层（学习式绝对位置嵌入，另一套 attention 前向） | 62 | 全 NPU（0.9999999 / 2.32e-4 / 1033） |

## 修掉的真 bug / 补的能力

### 1. Llama 的 `@torch.no_grad()` 在导出图里是 HOP

`LlamaModel.forward` 带 `@torch.no_grad()`，`torch.export` 把它变成
`wrap_with_set_grad_enabled` 的 higher-order op，前端看到控制流就把整模型判成
`degraded: control_flow` 全回退。新增 `_inline_grad_enabled_hops(ep)`（在
`from_module` 导出成功后、`_find_control_flow_target` 之前调用）：把 HOP 子图内联回主图，
`ep.module()` 与原 eager 数值一致（maxabs 0.0），Llama 不再 degraded。

### 2. packed-sequence 位置链：`diff` + `ne → cumsum` 数值掩码

`transformers 5.x` 的 `find_packed_sequence_indices` 导出后留下：

```
position_ids → diff(prepend=position_ids[:, :1] - 1) → ne(1) → cumsum(-1) → index/eq → sdpa mask
```

- 新增 `aten.diff.default` lowering：先按 `prepend`/`append` 沿 dim `Concat`，再逐阶
  `Slice(1..) − Slice(0..len−1)`（支持静态 shape、正向 dim、n 阶）。
- `ne` 的布尔结果要喂给 `cumsum`：把 `aten.cumsum.default` 加入 `_MASK_USERS`，`ne`
  走 X18 的 0/1 数值掩码通道（`_lower_cumsum` 本身就是一个 `MatMul x @ triu(ones)`），
  `diff`、`ne` 都消失，不再报「输出 dtype bool 暂不支持」。

### 3. vpux 能力表没有 Sin/Cos：象限归约 + 偶次多项式

`query_table()` 只有 57 个 IR 短名，`Sin/Cos` 不在表里，RoPE 的 `cos`/`sin` 直接
`unsupported_capability`。不再依赖只对 RoPE 的 `0~1` 角度成立的线性近似，改成通用近似
（`aten_lowering.py` 文末 X21 段，`_lower_trig`）：

- 象限归约：`k = Floor(x·2/π + 0.5)`，`r = x − k·π/2`（`|r| ≤ π/4`）；
- `q = k − 4·Floor(k·0.25)`，四个象限用 `Clip(1−|q−c|, 0, 1)` 做门控：
  `a = m0 − m2`（sin 符号），`b = m1 − m3`（cos 系数）；
- `S = r·(1 + r²(−1/6 + r²(1/120 + r²(−1/5040 + r²/362880))))`（奇次，最高 r⁹）；
- `C = 1 + r²(−1/2 + r²(1/24 + r²(−1/720 + r²(1/40320 − r²/3628800))))`（偶次，最高 r¹⁰）；
- `sin = a·S + b·C`，`cos = a·C − b·S`。

微图 `x = linspace(−8, 8, 33)`：`sin` maxabs **1.92e-3**（x=−6.5），`cos` maxabs **2.40e-3**（x=−7.5）；
整网 `sin(x)+cos(x)` maxabs 3.36e-3（≤ 5e-3 门限）。

### 4. Llama GQA 单段编译失败：vpux `UnrollPermuteDMA`

前端 0 回退、单段 265 IR ops 之后，compile 仍失败：

```
segment 0 编译失败: VclError: vclExecutableCreate failed: INVALID_ARGUMENT
[ERROR] [vpux-compiler] UnrollPermuteDMA Pass failed : The size of merged sub output shape [8, 16] is not equal to 3
```

定位方法（都可复跑）：

1. **按输出切断 + 反向剪死节点**：把全图每个候选张量当输出、反向剪掉不需要的 op，逐个
   `compile_blob` 试；`Q 分支 add_4`（(1,4,8,16)）OK、`K 分支 add_5`（(1,2,8,16)）FAIL，
   再缩到 `cut=cat_2`（20 op，`Concat(neg_1, slice_4)`，axis=3，K 的 rotate_half）就是
   最小失败子图（`neg_1` 18 op OK）。
2. **微图复现**：`Transpose[0,2,1,3] → Slice×2 → Mul(-1) → Concat`，H=2 时 FAIL、H=4/H=1 OK；
   把 `Mul(-1)` 去掉（只 slice+concat）OK——触发条件精确到「Transpose 后面接
   Slice→Multiply(-1 标量)→Concat，且头数=2」。
3. **排除过的绕法**（全部实测无效）：复制 Unsqueeze 给第二个 Expand、把 4 个/6 个 Expand 换成
   Concat、5D Expand 换 Concat(axis=2)、复制 Concat 的第二输入。根因是 vpux 把这个
   slice→neg→concat 子图并进 permute DMA 后 shape 算错，不是某个 IR 层写法问题。

**绕行**：`ir_export._emit_neg` 在输入直接来自 Slice 时改落 `Subtract(0, x)`（数值等价）：
`Subtract` 不参与这条融合，整段编译通过。其余情形仍是 `Multiply(-1)`（保持旧路径）。

### 5. 「运行时整数索引不下沉」做成显式诊断

X18/X19 遗留限制：运行时整数索引（`index_select` 的索引不是常量、二维
`index.Tensor` 的索引不是静态常量）只能回退，但以前回退原因是一句含糊的
「暂不展开」，且 `runner.summary()` 里根本看不到。现在：

- `aten_lowering._runtime_index_unsupported(op_desc)` 统一原因文本：
  `运行时整数索引不下沉：<op> 的索引是运行期张量（静态求值失败）；IR 侧 i32 中间张量会被整图精度统一成 f16，vpux Gather 索引端口只收整数，该节点回退 PyTorch`
- `TorchExportPlan.runtime_index_fallbacks`：`{节点名: 原因}`，直接捞出所有这类回退；
- `runner.summary()` 的每个 segment 增加 `fallback_reasons`，顶层增加 `runtime_index_fallbacks`。

## 回归

- 4 个老测试文件用 `torch.sin`/`torch.cos` 当「必须回退」的负向样本（X21 之后 sin/cos
  已下沉）：`test_torch_export_poc.py` / `test_xpu_x2_runner.py` 换成 `torch.atan`
  （未适配 lowering），`test_xpu_x2_runner.py` 的孤岛用例换成 `atan(relu(sinh(x)))`，
  `test_xpu_x1_lowering.py` 的 capability 拒绝测试改用空能力表桩后端直接验证分支，
  `test_xpu_x7_coverage.py` 的 `test_x7_sin_still_falls_back` 改名
  `test_x7_atan_still_falls_back`。
- `bench/selfcheck.py --full` 复跑见文末。

## 口径与复跑

```powershell
# decoder 八例扫（出 JSON）
.\.venv\Scripts\python.exe -u bench\x21_decoder_sweep.py --json docs\x21_decoder_sweep.json
# 单例
.\.venv\Scripts\python.exe -u bench\x21_decoder_sweep.py --only llama_l1
# X21 测试（12 项：8 个 decoder 用例 + Subtract 绕行 + diff/sin/cos + 诊断 ×2）
.\.venv\Scripts\python.exe -m pytest tests\test_xpu_x21_decoder_sweep.py -o addopts="" -q --disable-warnings
# 全量门禁
.\.venv\Scripts\python.exe -m pytest tests -o addopts="" -q --disable-warnings
```

验收口径与 X17–X20 一致：`cos ≥ 0.9999`，`maxabs ≤ 1e-2`（或相对 ref 峰值 ≤ 1e-2），
并且**必须** `fallback_nodes` 为空且 `compile_errors` 为空（段编译失败会静默回退 PyTorch）。

## 遗留（X22 候选）

1. `t5_encoder`（X20 遗留）：前端 0 回退、卡 vpux `TileActShaveKernelTask` / vertical-fusion，
   微图等价结构全通过，按编译器限制继续留档。
2. 运行时整数索引目前是「显式诊断 + 回退」；真要下沉需要 IR 支持 i32 激活通道
   （不让 `_norm_dtype` 把索引张量拍成 f16），是后端能力问题，不是 lowering 缺口。
3. decoder 扫用的是 2 层以内的微型随机权重；更长上下文/更多层的形状桶化与性能对标不在本轮。
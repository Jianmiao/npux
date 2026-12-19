# X58（2026-12-20）：注意力 / Transformer 长尾

## 1. 本阶段目标

X57 已完成非零 / 唯一 / 动态输出形态的静态化与回退诊断（注册表 467 键，全量 812 项）。
本阶段继续扫注意力 / Transformer 长尾，按 `docs/goal.md` 队列覆盖：

1. **SDPA 真 GQA**：`enable_gqa=True` 且 kv head 数整除 q head 数时，不再回退；
2. **SDPA 导出变体**：3D 输入带 `attn_mask`（含 bool 位置掩码）、矩形 causal、CPU flash attention 变体；
3. **RoPE / einsum 省略号形态**：`...qc,...kc->...qk`、`...hqk,...hkc->...qhc`、省略号广播、单边省略号；
4. **`embedding_bag`**：sum / mean / max、`padding_idx`、空袋、`include_last_offset`、`per_sample_weights`、常量 / 运行时 offsets。

## 2. 实现内容

### 2.1 SDPA：抽公共 `_build_sdpa`，补真 GQA

- 把原 `_lower_sdpa` 主体抽成 `_build_sdpa(b, node, q, k, v, mask, dropout, causal, scale, gqa)`，普通 SDPA 与 CPU flash attention 变体共用同一套 MatMul / Softmax / MatMul 下沉。
- **真 GQA**：校验 `ks[1] == vs[1]`、`qs[1] % ks[1] == 0`，按 `repeat_interleave` 语义生成 head 索引 `np.repeat(arange(kv_heads), ratio)`，用 `Gather(axis=1)` 把 k/v 重复到 q head 数（实测 PyTorch 是逐头连续重复，不是 tile）。
- **单 kv 头广播**：PyTorch SDPA 在 q 多头、kv 仅 1 头且未传 `enable_gqa` 时按广播语义执行（Falcon MQA / ALiBi），保留 MatMul 的 numpy 广播路径不做显式 Gather；全量回归首轮发现 Falcon 两例因此被误拒，修复后通过并加单测 `test_x58_sdpa_single_kv_head_broadcast_all_npu`。
- 额外校验 q/k/v batch 维一致；`enable_gqa=False` 且 k/v 为多 kv 头、head 数不一致或不能整除时给明确 `LoweringUnsupported`。
- 原 `enable_gqa=True` 但 head 数相同的 no-op 路径保留（GLM-OCR 等 sdpa wrapper 仍直接通过）。

### 2.2 SDPA 导出变体

- **3D `(B,L,E)` + `attn_mask`**：移除旧限制；`_sdpa_align_mask(..., scores_shape=...)` 识别 `(B,L,S)` 掩码并插到轴 1（`(B,1,L,S)`），`(L,S)` 掩码仍前置补 1；bool 位置比较掩码与 float 掩码都支持。
- **矩形 causal**：去掉 `L==S` 限制，仍用 `np.triu(..., k=1)` 左上对齐因果偏置（与 PyTorch 对 `L!=S` 的语义逐值一致），保留 4M 元素上限。
- **CPU flash attention 变体**：新增 `_scaled_dot_product_flash_attention_for_cpu.default`（及无重载别名）注册，支持 `q,k,v,dropout_p,is_causal,attn_mask,scale`，经 `getitem 0` 取主输出时走 `_build_sdpa`；`logsumexp`（`getitem 1`）未下沉，回退原因明确写 `flash_attention_for_cpu 输出下标 1 暂不支持（仅主输出 0）`。
- `torch_export` 多输出吸收：
  - `_MULTI_OUT_ABSORB` / `_MULTI_OUT_ABSORB_ANY` 纳入 `embedding_bag*` 与 `flash_attention_for_cpu*`；
  - 所有 getitem 消费都吸收 producer：取 0 走 lowering，取 1/2/3 由 getitem 明确回退；回退段缺 producer 时由 `_resolve_arg` 用原 ATen 算子物化完整 tuple，避免把 tuple 生产者错下沉成单张量。

### 2.3 einsum 省略号与广播

- `_parse_einsum(eq, shapes)` 支持 `...`：
  - 按 `rank - 显式下标数` 求每个操作数的省略号维数，右对齐到共同维数；
  - 从未使用的字母里分配内部标签，显式输出中的 `...` 替换为全部省略号标签；隐式输出时省略号维永远排在最前，再跟只出现一次的显式下标；
  - 显式输出故意不写 `...` 仍明确拒绝（不猜求和语义）。
- `_lower_einsum` 的 `dims` 聚合支持 1 维广播，`_prep` 在 Transpose / Reshape / MatMul 前先把省略号广播维度或 1 维显式 `Expand` 到统一 shape。
- 仍保持：仅双操作数、单输入重复下标（对角）拒绝、三操作数拒绝。

### 2.4 embedding_bag

- 新增 `embedding_bag.padding_idx` / `embedding_bag.default` / `embedding_bag` 注册键；`_lower_getitem_split` 处理 `getitem 0`，`_lower_embedding_bag_impl` 统一实现。
- 语义：
  - `Gather(weight, indices)` 得到 `[N,D]` 行；`indices` / `offsets` 是常量链时经 `_const_index_array` / `_const_eval_torch` 内联成 i32 常量，运行期则 Cast 到 i32（`_INDEX_CONSUMERS` 纳入三个 `embedding_bag*` 键以吸收 `lift_fresh_copy/detach_` 常量链）。
  - 按 offset 长度推出静态袋数 `B = M - (1 if include_last_offset else 0)`；每袋 Gather 起始 / 结束 offset，转 f32 后算 `[pos >= start] * [pos < end]` 掩码（差值先 Clip 到 [-1,1] 再乘 1024，避免大 N 时溢出）。
  - `padding_idx` 用 `|idx - pidx| * 1024` Clip 成“非 padding”掩码；`per_sample_weights` 只允许 `mode=sum`，乘进掩码后逐行加权。
  - `sum` → `ReduceSum(axis=0, keepdims=1)`；`mean` → 除以有效元素计数（计数 Clip 下限 1，空袋得 0）；`max` → 无效行加 f16 -65504 / f32 -1e30 哨兵后 `ReduceMax`，再按“袋内有有效元素”0/1 Clip 清零空袋与全 padding 袋。
  - 支持空袋、全 padding 袋、`include_last_offset`、`N=0`（直接零输出）、运行期 offsets（含 `arange` 生成）。
  - 辅助输出 `getitem 1/2/3`（offset2bag / bag_size / max_indices）未下沉，给明确 `embedding_bag 输出下标 ... 暂不支持（仅主输出 0）` 回退诊断。

### 2.5 注册表

- 新增 5 个键：`embedding_bag.padding_idx`、`embedding_bag.default`、`embedding_bag`、`_scaled_dot_product_flash_attention_for_cpu.default`、`_scaled_dot_product_flash_attention_for_cpu`。
- 注册表 **467 → 472 键**。

## 3. 真机数据

> 平台：Redmi Book Pro 14 2024（Core Ultra 5 125H / NPU3720 / 驱动 32.0.100.5600，VCL 8.4），runner dtype=f16，全部单段全 NPU、0 回退、0 编译错误。

| 场景 | 形状 / 形态 | maxabs | cos |
|---|---|---|---|
| SDPA GQA（2×） | q `(1,4,3,8)` / kv `(1,2,5,8)` | 9.06e-4 | 0.9999998754 |
| SDPA 矩形 causal | q `(2,2,3,8)` / kv `(2,2,5,8)` | 1.60e-3 | 0.9999998798 |
| flash attention CPU | qkv `(2,2,3,8)` / causal | 1.60e-3 | 0.9999998798 |
| einsum 省略号 | `...qc,...kc->...qk` `(2,4,8)×(2,5,8)` | 3.70e-3 | 0.9999999384 |
| embedding_bag mean+padding | 4 袋含空袋 / padding_idx=0 | 8.01e-4 | 0.9999999824 |
| embedding_bag max+padding | 4 袋含空袋 / padding_idx=0 | 8.01e-4 | 0.9999999904 |
| embedding_bag sum+per_sample_weights | 2 袋 / 加权求和 | 2.80e-3 | 0.9999999935 |

> 其余参数化用例（GQA 4×/3 kv 头、GQA+mask+scale、矩形 causal `(5,3)`、3D float/BLS/bool mask、flash + mask + scale、mini GQA block、einsum 广播/单边省略号、embedding_bag 三种 mode / include_last_offset / 常量 offsets / arange offsets）均在新增测试里真机全 NPU 对拍通过。

## 4. 测试与回归

- 新增 `tests/test_xpu_x58_attention_longtail.py`：**34 passed**（全部全 NPU 项单段 0 回退、0 编译错误；含 1 个 mini GQA 自注意力块端到端与 1 个单 kv 头广播回归）。
- 更新 `tests/test_xpu_x7_coverage.py::test_x7_sdpa_gqa_rejected` → `test_x7_sdpa_gqa_lowered_x58`（真 GQA 现在应成功下沉，IR 含 Gather + MatMul）。
- 相关回归：X57 / X56 / X7 coverage / X11 SDPA mask / X18 padding mask / X49 OCR **160 passed**。
- 全量 pytest 首轮：2 failed / 842 passed / 1 skipped（X23 `falcon_mqa`、`falcon_alibi`，单 kv 头广播误拒）；修复后复测两例与 X58 文件通过；全量 pytest 复跑：**846 项收集，845 passed / 1 skipped，exit 0**（786.65s）。

## 5. 已知边界

- **SDPA GQA**：只处理 `enable_gqa=True` 且 kv head 数整除 q head 数；不传 `enable_gqa` 时只额外允许单 kv 头自动广播，多 kv 头不一致不做隐式猜测；`dropout_p != 0` 仍不支持；矩形 causal 的常量掩码上限仍为 4M 元素。
- **flash attention CPU 变体**：仅主输出 `output` 下沉，`logsumexp` 辅助输出明确回退；GPU flash / efficient attention 等其它后端变体不在本阶段范围。
- **einsum**：仍限双操作数；单输入重复下标（对角）、三操作数、显式输出省略号缺失（PyTorch 允许省略号维求和）均明确拒绝；省略号广播只对 1 维/缺省前导维做显式 Expand，不支持的形状会给出 `einsum 省略号广播形状不兼容`。
- **embedding_bag**：只支持 2D 权重 + 1D indices + 1D offsets；`per_sample_weights` 仅 `mode=sum`；`scale_grad_by_freq` / `sparse` 推理态无效字段忽略；每袋生成一组掩码 IR，图规模随袋数线性增长；辅助输出 `offset2bag/bag_size/max_indices` 未下沉；`max` 哨兵使用 f16 下界 -65504 / f32 -1e30（权重绝对值更极端的输入会落入哨兵范围，常规嵌入权重不受影响）。

## 6. 下一步

按 `docs/goal.md` 推进队列进入 **X59：归一化 / 激活 / 数学与量化长尾**；B390 冒烟包（`dist/b390_smoke_kit.zip`）仍等朋友回传 `smoke_out.txt`，与 X59 独立。
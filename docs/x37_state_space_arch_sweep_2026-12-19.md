# X37：状态空间 / 线性循环架构第三轮（Mamba2、RWKV、Zamba v1、RecurrentGemma）— 2026-12-19

## 背景与动机

X36 完成 Bamba/FalconH1/NemotronH/OlmoHybrid/Mamba/FalconMamba 后，继续覆盖
transformers 5.5.4 的其余状态空间 / 线性循环架构。探查与定位到的真问题：

- **Mamba2 / Zamba v1**：`Mamba2Config` 与 `ZambaConfig` 用显式层配置
  （`num_hidden_layers`、`layers_block_type`、`use_mamba_kernels=False` 等）构造成功，
  前端本来就是 0 回退，缺的是编译 + 整模型数值验证；
- **RWKV**：`RwkvModel` 的 wkv CPU 回退用 Python 循环
  `output[:, t] = ...` 写视图，torch.export 产出 `aten.copy_` 视图原地写。
  之前只有 GatedDeltaNet 触发 `run_decompositions` 功能化；其它图的视图 copy_
  没有 FX 数据流消费者，被死代码清理整段删掉，**wkv 分支被静默丢弃**
  （前端看似 73 节点全 NPU，但数值 cos 0.9977、maxabs 2.3e-2）；
- **RWKV time_shift**：`nn.ZeroPad2d((0, 0, 1, -1))` 导出为负 padding
  （pad=[0,0,1,-1]），把负数直接交给 NPU `Pad` 会静默算错
  （单算子单独对拍 cos 仅 0.466）；
- **RWKV 首次 eval 前向**：`_rescale_layers()` 对特定权重做
  `weight.div_(2 ** (layer_id // rescale_every))`，前 6 层因子是 2^0=1，
  但导出图仍留下 `aten.div_.Tensor(weight, 1)`，让下游 linear 的权重不再是
  lifted parameter（4 个 linear 回退）；
- **RecurrentGemma**：LRU 的 attention 掩码是 `reset + (~reset) * multiplier`
  （`reset = position_ids == 0`），`~reset` bool 参与 `aten.mul.Tensor` 后再与
  reset 相加；`_MASK_USERS` 只有 `add.Tensor` 没有 `mul.Tensor`，导致 4 个
  `eq.Scalar` / `bitwise_not` 回退。另 HF 硬编码 `normalizer` buffer 为
  `torch.bfloat16`，`.type(hidden.dtype)` 导出 `to.dtype` 被混合精度守卫拒绝
  （标量 bf16→f32 回退）。

## 改动

### `npux/frontend/torch_export.py`

- `_MASK_USERS` 增加 `aten.mul.Tensor`：bool 与 float 相乘在 PyTorch 里提升为
  0/1 数值掩码，上游 `eq`/`bitwise_not` 可以正确标成数值掩码下沉。
- 新增 `_has_live_view_inplace_copy(ep)`：只对「基张量是 call_function 产物、
  且被图内其它节点或用户输出读取」的视图 `copy_` 触发
  `ep.run_decompositions(decomp_table={})` 功能化（RWKV wkv 转为
  `select_scatter` → 单条 `ScatterND`）；Qwen3.5 full_attention 一类 cache 死写
  （基张量是 placeholder 且之后无人读取）保持原路径，不改变既有图的形态。
  GatedDeltaNet 的无条件功能化路径保留。
- 新增 `_fold_identity_inplace_param_ops(ep)`：折叠
  `placeholder.div_(1)` / `placeholder.mul_(1)` 恒等原地写，消费者直接改回原
  parameter 并删节点，RWKV 未预热 fresh 模型导出时 linear 权重保持 lifted
  parameter。

### `npux/frontend/aten_lowering.py`

- `_lower_pad_common` 的 constant 分支支持负 padding（裁剪）：
  - 先按 `(max(0,-begin), n-max(0,-end))` 计算裁剪区间，多轴合并成一条 `Slice`；
  - 剩余的正 padding（`max(0,begin)` / `max(0,end)`）再发普通 `Pad`；
  - 全部为裁剪时只发 `Slice`；正则 padding 路径不变。
- 无新增 ATen 注册键，注册表保持 **358** 键。

## 结果

`bench/x37_state_space_arch_sweep.py`（hidden=64、seq=8、f16、weights
`normal_(0,0.05)`、`attention_dropout=0.0`）：

| case | fallback | segments | nodes | IR ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| mamba2_2layer | 0 | 1 (npu) | 287 | 370 | 0.9999962 | 6.15e-4 | 3.648e-3 | OK |
| rwkv_seq8 | 0 | 1 (npu) | 557 | 616 | 0.9999998 | 1.97e-4 | 6.295e-4 | OK |
| zamba_v1_3layer | 0 | 1 (npu) | 627 | 860 | 0.9999998 | 2.48e-4 | 1.066e-3 | OK |
| recurrent_gemma_recurrent | 0 | 1 (npu) | 255 | 394 | 0.9999998 | 2.78e-3 | 9.179e-4 | OK |
| recurrent_gemma_attn | 0 | 1 (npu) | 368 | 550 | 0.9999998 | 3.03e-3 | 9.534e-4 | OK |

**5/5 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x37_state_space_arch_sweep.json`。

## 边界记录

- RWKV `_fold_identity_inplace_param_ops` 只折叠因子为 1 的 `div_`/`mul_`
  （默认 `rescale_every=6`，前 6 层因子 2^0=1）。若层数超过 `rescale_every`，
  `_rescale_layers()` 首次 eval 前向会写 `div_(weight, 2^k)`（非恒等），当前未
  展开这种权重原地缩放；此类模型导出前先跑一次 eager 前向（让
  `layers_are_rescaled=True`）可绕开，或配置 `rescale_every=0`。
- RecurrentGemma 当前通过模型 `.float()` 把 HF 硬编码 bfloat16 的 `normalizer`
  buffer 无损转为 float32 后再导出；裸 bfloat16 `to.dtype` 标量 cast 仍按混合
  精度守卫回退，未静默截断。
- RWKV wkv 的视图 `copy_` 功能化后整图 557 节点 / 616 ops（seq=8 静态展开，
  seq 增大时循环轮数线性增长）。
- GraniteMoeHybrid 旧式 MoE 动态路由（`item`/`sort`/`index_add`、动态 shape
  `cat`）回退仍多，本轮未纳入。

## 验收

- `bench/x37_state_space_arch_sweep.py --json docs/x37_state_space_arch_sweep.json`：
  **5/5 OK**
- `tests/test_xpu_x37_state_space_arch.py`：**10 passed**（5 个整模型 + RWKV
  fresh 未预热导出 + `_MASK_USERS` mul 键 + 3 个负 padding 形态）
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**492 passed**
- `bench/selfcheck.py --full`：**ALL GREEN 3 项（283.0s）**
- ATen lowering 注册表：**358** 键

## 遗留 / 下一阶段候选（X38）

- GraniteMoeHybrid / GraniteMoe / GraniteMoeShared / JetMoe 旧式动态路由与
  `split_with_sizes` / 动态 shape 分段；
- Gemma3n / LongcatFlash / NllbMoe 混合架构；
- RWKV 层数 > `rescale_every` 的非恒等 `_rescale_layers` 权重缩放处理；
- RecurrentGemma bf16 标量 buffer 常量折叠到 f32 的无损路径；
- topk 双输出合并 pass；qwen3_next seq32/64 VPUX 编译限制。
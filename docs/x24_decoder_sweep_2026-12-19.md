# X24：decoder 类架构第四轮（现代 dense decoder 14 家族）

日期：2026-12-19

## 动机

X21~X23 已把 32 个 decoder 架构家族搬到单段全 NPU。X24 继续扫 2024~2025
主流 dense decoder 的小尺寸写法差异，目标是**新增架构全部 0 回退、单段全 NPU、
数值对拍达标**；顺带补齐 Apertus 激活/门控链用到的 `aten.expm1` lowering。

## 前端改动

- `npux/frontend/aten_lowering.py`：新增 `expm1.default` / `expm1` 注册，降为
  `Exp(x) → Sub(e, 1.0)`。Apertus 的 xIELU 激活/门控链使用 `torch.expm1`，此前
  是唯一 fallback 节点；补齐后 Apertus 整网 0 回退单段全 NPU。
- 注册表键数 **339 → 341**（`expm1.default`、`expm1` 两别名）。

## 基准结果

`bench/x24_decoder_sweep.py`，配置统一为：vocab/hidden=128/64、intermediate=128、
1 层、4 头、seq=8、随机权重 `normal_(0, 0.05)`、`dtype="float16"`、
`fallback_device="cpu"`。验收线：0 回退、单段全 NPU、compile_errors 为空、
cos ≥ 0.9999 且 maxabs ≤ 1e-2（或相对 ref 峰值 ≤ 1e-2）。

| 架构 | IR 节点 | 回退 | 段 | cos | maxabs | rel |
|---|---:|---:|---:|---:|---:|---:|
| `phi3` | 122 | 0 | 1 | 0.9999998 | 1.90e-4 | 6.38e-4 |
| `starcoder2` | 97 | 0 | 1 | 0.9999999 | 1.71e-4 | 6.03e-4 |
| `cohere2` | 123 | 0 | 1 | 0.9999998 | 4.05e-4 | 1.61e-3 |
| `granite` | 114 | 0 | 1 | 0.9999999 | 1.38e-4 | 4.77e-4 |
| `olmo3` | 136 | 0 | 1 | 0.9999966 | 9.90e-4 | 3.15e-3 |
| `gemma3_text` | 166 | 0 | 1 | 0.9999985 | 7.85e-3 | 2.55e-3 |
| `smollm3` | 111 | 0 | 1 | 0.9999999 | 1.38e-4 | 4.78e-4 |
| `seedoss` | 119 | 0 | 1 | 0.9999997 | 2.61e-4 | 1.28e-3 |
| `apertus` | 139 | 0 | 1 | 0.9999986 | 4.89e-4 | 1.55e-3 |
| `arcee` | 110 | 0 | 1 | 0.9999998 | 1.93e-4 | 9.52e-4 |
| `ernie45` | 127 | 0 | 1 | 0.9999998 | 2.49e-4 | 9.59e-4 |
| `jais2` | 89 | 0 | 1 | 0.9999999 | 1.53e-4 | 7.87e-4 |
| `hunyuan_dense` | 127 | 0 | 1 | 0.9999998 | 1.22e-4 | 3.75e-4 |
| `exaone4` | 134 | 0 | 1 | 0.9999963 | 6.34e-4 | 2.59e-3 |

**14/14 单段全 NPU、0 回退、compile_errors 空、数值全部达标。**

配置备注：
- `phi3` / `smollm3` / `hunyuan_dense` / `exaone4` 需把 `pad_token_id=0`、
  `eos_token_id=1`、`bos_token_id=2` 收进 128 小词表；
- `hunyuan_dense` 需显式 `head_dim=16`（transformers 5.5.4 的
  `HunYuanDenseV1Config.head_dim` 默认 `None`，模型构造时 `None ** -0.5` 报错）；
- `seedoss` 显式 `num_key_value_heads=2`；
- `gemma3_text` 显式 `head_dim=16`；
- `exaone4` 用 `num_key_value_heads=4`（无 GQA），原因见下。

## 已探明但未纳入的架构 / 编译器限制

- **`exaone4`（GQA，kv=2）**：导出 0 回退，但 vpux 编译报
  `UnrollPermuteDMA Pass failed : The size of merged sub output shape [8, 16] is not equal to 3`
  （`VclError INVALID_ARGUMENT`），最小失败输出 `cat_2`（K 分支 rotate_half
  `Concat`，shape `(1,2,8,16)`）；`neg_1` 已确认在 VCL 中落为 `Subtract(0, slice_6)`，
  X21 的 Neg→Subtract 绕行未能解除此形态。无 GQA（kv=4）可编译并通过数值验收。
- **`glm4`**：kv=2 同样触发 `UnrollPermuteDMA` 编译限制；kv=4 可编译、0 回退单段
  （141 节点），但 f16 数值 cos 0.9965 / maxabs 0.0214 不达验收线（GLM4 为
  interleaved RoPE：`cos/sin repeat_interleave(2)` + `stack/flatten`，精度待攻坚）。
- **`qwen2_moe`**：MoE 路由链仍有约 10 个 fallback：`topk`（缺静态 shape）、
  `getitem`（topk indices 输出）、`argsort`、`empty_like`、`index_put_`、`histc`、
  `grouped_mm_fallback`（动态分组），以及 `arange` 剪枝节点；短期攻坚成本高，
  留作后续 MoE 专项。
- **`deepseek_v3`**：未用正确微型 config 重试。

## 测试与验收

- 新增 `tests/test_xpu_x24_decoder_sweep.py`（14 个参数化整网用例）；
- 新增 `tests/test_xpu_x24_lowering.py`（1 项：`expm1` 0 回退单段 + `Exp`/`Sub`
  IR op + 数值达标）；
- `bench/x24_decoder_sweep.py --json docs/x24_decoder_sweep.json`：**14/14**。
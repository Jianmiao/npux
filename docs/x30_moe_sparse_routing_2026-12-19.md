# X30：分组路由 MoE / sparsemixer / MLA-MoE 稀疏层全 NPU（2026-12-19）

## 目标

X29 用 transformers `experts_implementation="batched_mm"` 打通 8 个 MoE 架构的稀疏层后，
还剩 7 个架构各卡 1–9 个回退节点：分组路由（GLM4-MoE / EXAONE-MoE / Solar-Open / Mistral4）
的 router 权重显式 `to(torch.float32)` 与 `zeros_like(...).scatter_(1, idx[:, None], 1.0)`
expert mask；Phimoe 的 sparsemixer（`max.dim` 的 values+indices 双输出、
`scatter(..., -inf)`、`torch.concat`）；DeepSeek-V2 / Mistral4 的 MLA + MoE 稀疏层；
Ernie4.5-MoE 的 router 权重 cast。本轮把这些剩余 MoE 稀疏路由链补齐。

## 实现

- `npux/frontend/aten_lowering.py`
  - 新增 `_lifted_weight_name(node, weights, depth=4)`：沿 `aten.to.dtype` /
    `aten._to_copy.default` / `detach` / `clone` / `alias` / `lift_fresh_copy` /
    `lift_fresh` 透传节点向下剥到真实的 lifted parameter/buffer 名，`_lower_linear`
    的 weight/bias 都改用它。解决 GLM4/EXAONE/Solar/Ernie4.5 router 的
    `aten.to.dtype(p_..._gate_weight, torch.float32)` 被误判「权重不是 lifted parameter」。
  - 新增 `scatter_.value` / `scatter.value` lowering（`_lower_scatter_value`）：
    支持 `self` 与 `index` 同秩、非 scatter 维同形、index 在 scatter 维长度为 1 的
    单索引切片形态。用数值 one-hot 比较公式实现：
    `eq = 1 - clip(|idx - arange(base_dim)| * 4096, 0, 1)`，
    `out = base + (value - base) * eq`。标量 `value` 经 `_safe_f16_scalar` 钳位，
    `-inf` 变 `-30000` 避免 `(-inf) * 0 = NaN`（Phimoe 的 `masked_scores`）。
  - `getitem(max.dim / min.dim, 1)` 支持 indices 输出：max 走 `ArgMax`；
    min 用 `Neg + ArgMax`（NPU 能力表只标定了 ArgMax，没有 ArgMin）；
    `max.dim` / `min.dim` 的 values+indices 双输出均可吸收（`_MULTI_OUT_ABSORB` 扩展）。
  - `cat.default` 注册补 `concat.default` / `concat` 别名（`torch.concat`）。
- `npux/frontend/ir_export.py`
  - `_emit_argmax` 的 keepdims=1 路径（TopK 输出形状已等于目标形状）改为
    `_alias_out(iname, op.outputs[0])`，不再发 vpux opset1 不存在的 `Identity` 层
    （此前只有 keepdims=0 的 Squeeze 路径跑过；Phimoe `max(dim, keepdim=True)` 首次触发）。
- `npux/frontend/torch_export.py`
  - `_MULTI_OUT_ABSORB` 吸收 getitem 时允许 `aten.max.dim` / `aten.min.dim` 的 indices(1)。

## 结果

`bench/x30_decoder_sweep.py`（统一 1 层 4 头 hidden=64、seq=8、随机权重 normal_(0,0.05)、f16、
`experts_implementation="batched_mm"`）**7/7 单段全 NPU 0 回退、compile_errors 空**：

| 用例 | 节点 | graph_ops | cos | maxabs | rel |
|---|---:|---:|---:|---:|---:|
| glm4_moe_sparse | 179 | 241 | 0.9999998 | 1.74e-4 | 6.08e-4 |
| exaone_moe_sparse | 195 | 265 | 0.9999998 | 1.80e-4 | 6.56e-4 |
| solar_open_sparse | 172 | 234 | 0.9999998 | 1.73e-4 | 6.05e-4 |
| deepseek_v2_sparse | 186 | 245 | 0.9999998 | 1.76e-4 | 7.58e-4 |
| mistral4_sparse | 205 | 272 | 0.9999998 | 1.91e-4 | 7.30e-4 |
| ernie45_moe_sparse | 171 | 225 | 0.9999998 | 1.64e-4 | 6.25e-4 |
| phimoe_sparse | 151 | 312 | 0.9999999 | 1.93e-4 | 7.60e-4 |

至此累计 X29（8）+ X30（7）= **15 个 MoE 架构稀疏层**单段全 NPU 0 回退。

## 验收

- `bench/x30_decoder_sweep.py --json docs/x30_decoder_sweep.json` → **7/7（100%）**。
- 新增 `tests/test_xpu_x30_moe_sparse.py` 12 项：7 个 MoE 稀疏整网 +
  `scatter_.value` 分组掩码微图 + `scatter.value(-inf) + softmax` 微图 +
  `max/min.dim` values+indices（keepdim=True/False）微图 + `torch.concat` 别名 +
  `F.linear` 权重 cast 透传微图。
- 更新 `tests/test_xpu_x8_shape.py::test_max_dim_indices_now_on_npu`（原「indices 必须回退」
  断言随 X30 能力升级改为全 NPU + ArgMax 检查）。
- 全量回归与 selfcheck 数字见 `README.md` / `docs/goal.md` 本轮更新。
- ATen lowering 注册表 341→**345** 键（新增 `scatter_.value`/`scatter.value`、
  `concat.default`/`concat` 别名）。

## 已知限制与后续候选

- **TopK 重复计算**：`topk` values/indices 仍各发一个 TopK 层，待 IR pass 合并为单次双输出。
- **分组路由 scatter 形态**：`_lower_scatter_value` 只支持 index 在 scatter 维长度为 1 的
  单索引切片；`topk_group>1` 或多索引 scatter 仍需扩展。
- 混合 attention+conv/SSM 架构（gemma3n / olmo_hybrid / zamba2 / jamba / Lfm2 混合层）未扫。
- `gptj`/`bloom`/`falcon_alibi`/`xglm` f16 cast overflow RuntimeWarning、
  `glm4_moe_lite` 微型配置退化图、`t5_encoder` vpux `TileActShaveKernelTask` 继续留档。
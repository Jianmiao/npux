# X27：decoder 类架构第六轮（更多 MoE 架构 dense 层）（2026-12-19）

## 目标

沿用 X26 的「MoE/MLA 架构先打通 dense 层路径」策略，继续覆盖主流 MoE 架构的
dense decoder 层：

- `glm4_moe_dense`：GLM-4-MoE（`first_k_dense_replace=1`）；
- `ernie45_moe_dense`：ERNIE-4.5-MoE（`moe_layer_start_index=1`，第 0 层 dense）；
- `exaone_moe_dense`：EXAONE-MoE（`first_k_dense_replace=1`）。

本轮不新增 lowering；只新增 `bench/x27_decoder_sweep.py` 与 3 项真 NPU 回归测试。

## 结果（统一 1 层 4 头 hidden=64、intermediate=128、seq=8、随机权重 normal_(0,0.05)、f16）

| 用例 | 配置要点 | 回退 | 段 | 节点 | graph_ops | cos | maxabs | rel |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| glm4_moe_dense | kv=2，first_k_dense_replace=1，n_routed_experts=4/topk=2 | 0 | 1（全 NPU） | 124 | 161 | 0.9999999 | 1.61e-4 | 6.24e-4 |
| ernie45_moe_dense | kv=2，moe_layer_start_index=1，moe_k=2/expert=4 | 0 | 1（全 NPU） | 127 | 170 | 0.9999999 | 1.61e-4 | 6.24e-4 |
| exaone_moe_dense | kv=2，first_k_dense_replace=1，num_experts=4/topk=2 | 0 | 1（全 NPU） | 140 | 185 | 0.9999998 | 1.87e-4 | 6.42e-4 |

- **3/3 单段全 NPU、0 回退、compile_errors 空**，全部满足验收口径。
- 未纳入项及原因：
  - `deepseek_v2_dense`：MLA 的 RoPE 走 `torch.polar` / `view_as_complex` 复数路径，
    当前 8+ 节点回退（`polar`/`mul`/`to`/`view_as_complex`/`unsqueeze`/...），
    与 X26 `deepseek_v3`（实数 RoPE 链）不同，需后续单独补复数 RoPE 重写。
  - `glm4_moe_lite`：本微型配置下 `TorchExportRunner` 导出段为空（模型输出退化为常量图），
    不作为有效覆盖率记录；待查清其 config 语义后再补。

## 验收

- `bench/x27_decoder_sweep.py --json docs/x27_decoder_sweep.json` → **3/3**。
- 新增 `tests/test_xpu_x27_decoder_sweep.py` 3 项。
- 全量 `pytest tests -o addopts="" -q --disable-warnings` → **406 passed**。
- `bench/selfcheck.py --full` → ALL GREEN（3 项 165.3s）。
- ATen lowering 注册表保持 **341** 键。

## 遗留（X28 候选）

- MoE 稀疏路由链（`topk` 静态 shape、`getitem` indices、`argsort`、`empty_like`、
  `index_put_`、`histc`、`transformers.grouped_mm_fallback`）仍未下沉；
  受影响的 sparse 层覆盖仍只能到 dense 层。
- `deepseek_v2` 复数 RoPE（`polar`/`view_as_complex`）待重写为实数 sin/cos 对。
- 混合 attention+conv/SSM 架构（gemma3n/olmo_hybrid/zamba2/jamba/Lfm2 混合层）未扫。
- `gptj`/`bloom`/`falcon_alibi`/`xglm` 的 f16 cast overflow RuntimeWarning 待追源。
- `t5_encoder` vpux `TileActShaveKernelTask` 编译限制继续留档。
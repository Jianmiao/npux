# X34：MiniMax / Jamba 混合架构整模型全 NPU — 2026-12-19

## 背景与动机

X33 把 Qwen3-Next / Qwen3.5-MoE / Lfm2 的混合层整模型打穿到 0 回退后，
本轮继续扫描 transformers 5.5.4 中其余带线性注意力 / 状态空间混合的架构，
目标是把 MiniMax（linear/full 混合 + MoE）与 Jamba（mamba + attention + MoE）
纳入统一全 NPU 验收。

## 关键发现

- **MiniMax**：默认 eager 专家路由会导出
  `argsort.default` / `histc.default` / `transformers.grouped_mm_fallback.default`
  等未适配节点；配置 `experts_implementation="batched_mm"` 后路由改走
  `batched_mm`，整图 0 回退且编译通过。
- **Jamba**：未安装 fast mamba kernel 时 transformers 自动走慢速 Torch 路径，
  导出为静态张量图（conv/SSM 展开）后整图 0 回退。
- 本轮不需要新增 lowering 或 IR 算子，注册表保持 **354** 键。

## 结果

`bench/x34_hybrid_arch_sweep.py`（hidden=64、seq=8、f16、weights
`normal_(0,0.05)`、`attention_dropout=0.0`）：

| case | fallback | segments | nodes | IR ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| minimax_linear | 0 | 1 (npu) | 108 | 128 | 0.9999995 | 4.43e-4 | 1.27e-3 | OK |
| minimax_full | 0 | 1 (npu) | 154 | 200 | 0.9999997 | 2.83e-4 | 1.06e-3 | OK |
| minimax_hybrid2 | 0 | 1 (npu) | 253 | 316 | 0.9999993 | 8.69e-4 | 1.56e-3 | OK |
| jamba_mamba2 | 0 | 1 (npu) | 357 | 513 | 0.9999998 | 2.99e-4 | 1.14e-3 | OK |
| jamba_attn2 | 0 | 1 (npu) | 185 | 255 | 0.9999998 | 1.68e-4 | 7.20e-4 | OK |
| jamba_mixed2 | 0 | 1 (npu) | 272 | 392 | 0.9999998 | 2.36e-4 | 7.38e-4 | OK |

**6/6 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x34_hybrid_arch_sweep.json`。

## 验收

- `bench/x34_hybrid_arch_sweep.py --json docs/x34_hybrid_arch_sweep.json`：6/6 OK
- `tests/test_xpu_x34_hybrid_arch_sweep.py`：**6 passed**
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**462 passed**
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**
- ATen lowering 注册表：保持 **354** 键

## 遗留 / 下一阶段候选（X35）

- GraniteMoeHybrid mamba+attention：`cumsum` 仅支持最后一维、`sort`/`index_add`/
  `item` 与 mamba SSM 动态分段；
- GraniteMoe / GraniteMoeShared / JetMoe 旧式路由 `tolist`/`item`/`split_with_sizes`；
- Gemma3n / Zamba2 / LongcatFlash / NllbMoe 混合架构（配置校验/双输入形态待解）；
- qwen3_next seq32/64 延长与 chunk 边界；topk 双输出合并 pass。
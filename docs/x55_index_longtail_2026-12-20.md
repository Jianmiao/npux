# X55：索引 / scatter 长尾与真实 MoE 整层回归（2026-12-20）

X55 在 X53 四类索引/scatter lowering 的基础上补齐长尾变体，并把 ATen lowering
注册表从 434 键扩到 **446 键**；同时回归 23 个 transformers 真实 MoE 稀疏层架构。

## 一、算子与实现

### 1. 新增注册键（+12 → 446 键）

| 算子 | 注册键 | 实现要点 |
|---|---|---|
| `index_fill` | `index_fill.int_Scalar` / `index_fill_.int_Scalar`、`index_fill.int_Tensor` / `index_fill_.int_Tensor` | 沿目标 dim 构造 `W[D,K]` one-hot 矩阵，`W @ ones(K,1)` 取行并集并 Clip 到 0/1 得到目标掩码，再做 `self*(1-mask) + value*mask`；value 支持标量常量、0 维张量节点与 lifted 标量参数 |
| `index_copy` | `index_copy.default` / `index_copy_.default` | source 形状同 self（dim 维长度等于 index 长度 K），逐 j 切片 source + one-hot 掩码覆盖写，后写覆盖先写；K ≤ 64 |
| `take` | `take.default` / `take` | 展平 self 后按 index 形状做 `Gather(axis=0)`；负索引按 `idx + (idx<0)*N` 归一并 Clip 到 `[0,N-1]`，再 Cast i32 |
| `scatter_reduce` | `scatter_reduce.two` / `scatter_reduce_.two`、`scatter_reduce.default` / `scatter_reduce_.default` | 支持 `sum` / `mean` / `amax` / `amin` / `prod` 与 `include_self=True/False`；逐源位置 j 构 one-hot 掩码，重复索引按归约语义合并，未命中位置保留 self |

### 2. 既有 lowering 的长尾扩展

- **`scatter_add` 源维 > 64**：上限从 64 提到 256，源维按 64 一块顺序累加，保持
  重复索引求和与未命中位置不变的语义。
- **`index_put` 多索引 trailing 维广播**：多索引（1..rank 个 1D index）的 values
  不再只限 `[K]`；首维必须为 K，尾维右对齐对齐到 `self.shape[naxes:]` 并支持
  1 广播（如 `[K,3]`、`[K,1]`、`[K,1,2]`），逐 k 切片后经
  Reshape→Expand 对齐到完整 self 形状再乘多维掩码。
- **`masked_scatter` 大 N 分块**：去掉 N ≤ 1024 限制，改为按 256 一块做上三角
  常矩阵 MatMul 前缀和；块间用上一块最后一个 inclusive cumsum 作为偏移累加，
  得到全局 1-based 序号后 clip、Gather 展平 source，最后 Concat 各块。
  每块常矩阵固定 256×256，支持任意静态 N。

## 二、验收结果

- 新增 `tests/test_xpu_x55_index_longtail.py` **23 passed**：
  - `index_add` 大 K=128：1 项；
  - `index_put` 多索引 trailing 广播（2 索引 2 项 + 3 索引 1 项）：3 项；
  - `masked_scatter` N=1200 分块：1 项；
  - `scatter_add` 源维 72（>64）：1 项；
  - `scatter_reduce` 5 种归约 × include_self × 2 + dim=0 1 项：11 项；
  - `index_fill`（标量 / 张量 value）：2 项；
  - `index_copy`（dim 0/1/2）：3 项；
  - `take`（二维 index 含负索引）：1 项。
- 全部用例：**1 段全 NPU、0 回退、`compile_errors={}`、cos ≥ 0.9999、
  相对误差 ≤ 3e-3**；多数 IR 断言覆盖 `MatMul`/`Mul`/`Add`/`Max`/`Min`/`Div`/`Gather`。
- X53 回归：`tests/test_xpu_x53_index_scatter.py` + X55 共 **38 passed**。
- 真实 MoE 整层端到端回归（`test_xpu_x29_moe_sparse.py` + `x30` + `x31`）：
  **33 passed**（含 23 个 transformers 真实 MoE 稀疏层架构：qwen2_moe / qwen3_moe /
  mixtral / olmoe / flex_olmo / afmoe / gptoss / lfm2_moe / glm4_moe / exaone_moe /
  solar_open / deepseek_v2 / mistral4 / ernie45_moe / phimoe / deepseek_v3 / dots1 /
  glm4_moe_lite / hunyuan_v1_moe / minimax_m2 / qwen3_next / qwen3_5_moe / glm_moe_dsa，
  加同文件微图测试），均为单段全 NPU 0 回退。
- 全量 pytest：**767 项收集，exit 0（1 skipped，0 failed）**。

## 三、边界

- `index_add` 的 source 非 dim 维必须与 self 完全一致——这是 PyTorch 自身语义
  （测试 shape 不匹配会直接 RuntimeError），不提供非 dim 维广播；任意静态 K 由
  单次 one-hot MatMul 支持（本阶段测到 K=128）。
- `scatter_add` 源维上限 256（按 64 一块）；`scatter_reduce` 源维上限 128 且要求
  index 与 src 同形、非 scatter 维与 self 一致；不支持 src 扩维广播形式。
- `index_put` 索引仍限 1D 张量（每个索引等长 K）、逐项路径 K ≤ 64；非 1D/切片/
  None 索引保持回退。
- `masked_scatter` 支持任意静态 N，但 mask 需为图内掩码节点（外部 bool placeholder
  仍拒绝）、输出为浮点；source 长度不足时按 PyTorch 语义应报错，lowering 侧按
  clip 到 M-1 处理（与 X53 一致）。
- `index_fill` index 仅 1D；`index_copy` K ≤ 64；`take` 负索引支持单次 `+N`
  归一（范围 `[-N, N-1]`），越界值 Clip。
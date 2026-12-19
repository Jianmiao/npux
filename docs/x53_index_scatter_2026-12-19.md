# X53：长尾索引 / scatter 算子（index_add / scatter_add / index_put / masked_scatter）

> 日期：2026-12-19。范围：`npux/frontend/aten_lowering.py`、`npux/frontend/torch_export.py`、`tests/test_xpu_x53_index_scatter.py`。验证平台：本机 REDMIBOOKPRO14（Lunar Lake / NPU 3720，f16 档）。

## 1. 结果摘要

- 新增 4 类通用 ATen lowering，共 8 个注册键：
  - `index_add.default`、`index_add_.default`
  - `scatter_add.default`、`scatter_add_.default`
  - `index_put.default`、`index_put_.default`
  - `masked_scatter.default`、`masked_scatter_.default`
- 注册表规模：**426 → 434 键**。
- 新增测试 `tests/test_xpu_x53_index_scatter.py`：**15 passed**（每项均要求 1 段全 NPU、0 回退、`compile_errors={}`、cos ≥ 0.9999、相对误差 ≤ 3e-3）。
- 全量 `pytest tests`：731 项收集，exit 0（1 skipped，0 failed）。
- 无模型专用分支；全部是通用 ATen 形态 lowering。

## 2. 核心技巧：数值 one-hot 掩码（`_x53_onehot_axis`）

NPU IR 没有布尔张量通道，索引比较统一转成 0/1 浮点掩码：

\[
\mathrm{eq} = 1 - \operatorname{clip}\bigl(|\mathrm{idx} - \mathrm{arange}| \times 4096,\ 0,\ 1\bigr)
\]

- 用显式 `Expand` 对齐形状，不依赖 IR 隐式广播（标量 numel==1 时隐式广播不可靠）；
- 支持 1D 标量索引（reshape 成各维 1 后与范围向量广播）和 `[K,1]` 形式的向量索引；
- 任意静态维度长度都只生成常数个 IR op，不按目标维长度展开循环；
- 整数索引先 `Cast` 到当前运算浮点 dtype，整数输出模式统一转 fp32 计算，末尾 Cast 回 i32。

## 3. 各算子实现

### 3.1 index_add（含 alpha）

常见于 MoE 的 `final_hidden_states.index_add_(0, token_idx, expert_out)`。实现不按 token 数循环：

1. 把 `dim` 用 `Transpose` 挪到最前，其余维合并成 \(R\)；
2. 构造 one-hot 矩阵 \(W \in \{0,1\}^{N \times K}\)，其中 \(W[n,j]=1 \iff index[j]=n\)；
3. 一次 `MatMul`：\(W[N,K] \times src[K,R] \to [N,R]\)；
4. reshape 回 `[N, *rest]`，`Transpose` 逆置换回原布局，与 `self` 相加。

- 任意静态 \(K\)（测试覆盖 K=16），不展开循环；重复索引天然在矩阵乘中求和；
- `alpha` 为标量时先把 source 乘以 alpha；
- 要求 `index` 为 1D，`source` 与 `self` 同秩、非 dim 维一致、dim 维长度等于 `index` 长度；
- 首次实现踩坑：\(W\) 构造成 `[K,N]` 后与 `[K,R]` 做 MatMul 维度不匹配（MatMul 收缩第一输入列与第二输入行），改为 \(W[N,K] = 1[\text{index}[j]=n]\) 后通过 VCL 形状推断。

### 3.2 scatter_add

`self.scatter_add(dim, index, src)`：对源 `dim` 上每个位置 \(j\)（长度 ≤ 64）取 `index`/`src` 切片，构造该切片 one-hot 掩码，`term = src_j * mask`，累加到当前结果。后写不覆盖，重复索引会累加，区别于 `scatter_.src` 的覆盖语义。

### 3.3 index_put

`self.index_put(indices, values, accumulate)`：

- `accumulate=True` 且单索引：与 `index_add` 同一套 one-hot MatMul（任意静态 K，values 需为 `[K]`、`[K,*rest]` 且非索引维与 self 一致）；
- 覆盖写或 2 个及以上索引：逐 \(k\) 切片索引，按每个被索引轴生成 one-hot 掩码并逐轴相乘得到多维位置掩码 `mask`，覆盖写执行 `cur = cur*(1-mask) + values_k*mask`，`accumulate=True` 执行 `cur += values_k*mask`；
- 逐项展开时 \(K \le 64\)；支持 1..rank 个等长 1D 索引张量；
- 单索引 values 允许非索引维为 1 的广播（测试覆盖 `[K,1]` 广播到 `[4,3]`）；多索引目前仅支持 values 形状 `[K]`。

### 3.4 masked_scatter

`torch.masked_scatter(self, mask, source)`：

1. 把 `self` 与广播后的 `mask` 展平成长度 \(N\)；`source` 展平成长度 \(M\)；
2. 对 `mask` 做 inclusive cumsum（`[1,N]` 乘上三角 ones 矩阵 `MatMul`），得到每个位置在 mask 序列中的 1-based 序号；
3. `rank = clip(cumsum - 1, 0, M-1)`，`Cast` 到 i32 后 `Gather(axis=0)` 从展平 source 取对应元素；
4. `out = self*(1-mask) + gathered*mask`，reshape 回原形状。

- 限制：展平长度 \(N \le 1024\)（cumsum 常矩阵为 \(N \times N\)）；只支持浮点输出；
- mask 必须是图内计算出的数值掩码节点（如 `x > 0`），外部 bool placeholder 会回退；`torch_export.py` 的 `_MASK_USERS` 加入 `aten.masked_scatter.default` / `aten.masked_scatter_.default`，使上游比较节点被标记为数值掩码；
- 首次测试时 `gt` 与 `masked_scatter` 同时回退，原因就是比较结果没有被识别为合法掩码消费者，加入白名单后 1 段全 NPU 通过。

## 4. 测试明细

`tests/test_xpu_x53_index_scatter.py` 15 项：

| 组 | 数量 | 覆盖形态 |
|---|---:|---|
| index_add | 4 | dim=0 重复索引、dim=1、3D dim=1、K=16 大索引数 + alpha=2 |
| scatter_add | 3 | dim=0/1/2，含重复索引累加 |
| index_put 单索引 | 4 | 覆盖写、accumulate=True、重复索引后写覆盖、`[K,1]` 值广播 |
| index_put 2D 点索引 | 2 | 覆盖写、accumulate=True 重复点累加 |
| masked_scatter | 1 | 图内 `x > 0` 动态掩码 + 源张量重排填充 |
| index_add + scatter_add 链 | 1 | 简化 MoE 路由聚合与计数同段融合 |

## 5. 边界与后续

- `index_add`：`source` 非 dim 维必须与 self 完全一致（暂不做广播），index 仅 1D；
- `scatter_add`：`index/src` 必须同形且非 scatter 维与 self 一致，src 的 scatter 维长度 ≤ 64；
- `index_put`：只支持 1D 张量索引（不支持 None/slice），逐项路径 K ≤ 64，多索引 values 仅 `[K]`；
- `masked_scatter`：图内掩码节点、浮点输出、展平 N ≤ 1024；
- `nonzero` / `unique`：输出长度依赖数据（动态 shape），NPU 没有动态输出 shape 能力，本轮未改，保留回退与文档记录；
- 后续优先：`conv3d` / `conv_transpose1d/3d` `groups>1`、`max_pool3d dilation>1`、真实 MoE 整层端到端回归。
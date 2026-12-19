# X35：Zamba2 混合架构全 NPU + cumsum 任意维 / concatenate 别名 — 2026-12-19

## 背景与动机

X34 完成 MiniMax / Jamba 后，继续扫描混合架构。Zamba2 探查时只剩 5 个回退节点：
- `cumsum_2/3/5/6`：mamba 块对非最后一维（dim=3/2）求前缀和，旧 lowering 只支持末维；
- `concatenate`：`torch.concatenate` 导出为 `aten.concatenate.default`，未注册别名。

## 改动（`npux/frontend/aten_lowering.py`）

1. **`_lower_cumsum` 支持任意维**
   - 末维保持原路径：`MatMul(x, triu(ones))`；
   - 非末维：构造 perm 把目标维移到最后一维 → `Transpose` →
     `MatMul(triu(ones))` → 逆 perm `Transpose` 回原布局；权重仍为静态上三角常量。
2. **`_lower_cat` 注册 `concatenate.default` / `concatenate` 别名**
   - 与 `cat.default` / `concat.default` 共用同一 lowering；
   - 注册表 354 → **356** 键。

## 结果

`bench/x35_zamba2_cumsum.py`（hidden=64、seq=8、f16、weights
`normal_(0,0.05)`、`attention_dropout=0.0`）：

| case | fallback | segments | nodes | IR ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| zamba2_mamba_hybrid | 0 | 1 (npu) | 375 | 497 | 0.9999956 | 9.58e-4 | 3.16e-3 | OK |
| zamba2_hybrid2 | 0 | 1 (npu) | 422 | 560 | 0.9999958 | 6.37e-4 | 2.31e-3 | OK |

**2/2 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘 `docs/x35_zamba2_cumsum.json`。

## 验收

- `bench/x35_zamba2_cumsum.py --json docs/x35_zamba2_cumsum.json`：2/2 OK
- `tests/test_xpu_x35_zamba2.py`：**7 passed**（2 个整模型 + cumsum rank-4
  dim=0/1/2/3 单项 + `torch.concatenate` 别名）
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**469 passed**
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**
- ATen lowering 注册表：**356** 键

## 额外探针（边界记录）

`qwen3_next_linear` seq32 / seq64 前端 0 回退（705 / 1217 节点），编译阶段触发
VPUX `TileActShaveKernelTask`（`VclError INVALID_ARGUMENT`），属于编译器限制，
暂不作为门禁。

## 遗留 / 下一阶段候选（X36）

- GraniteMoeHybrid mamba+attention：`sort`/`index_add`/`item` 与 mamba SSM 动态分段；
- GraniteMoe / GraniteMoeShared / JetMoe 旧式路由 `tolist`/`item`/`split_with_sizes`；
- Gemma3n / LongcatFlash / NllbMoe 混合架构；
- topk 双输出合并 pass；qwen3_next seq32/64 VPUX 编译限制。
# P10-D2：Qwen3.5-4B 静态桶化

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


日期：2026-12-14

## 结论

Meteor Lake NPU 不支持动态 shape，单 blob 任意长度已在 P10-D1 判死。
本阶段改用静态桶：`seq = 8 / 16 / 32`，每档单独导出 32 层 ONNX，逐层编译为 NPU blob。

## 数据

三档各 32 层，全部 NPU 编译并执行成功：

| seq | 层数 | cos min | cos avg | linear avg | full attn avg | 编译+运行 |
|---|---|---|---|---|---|---|
| 8  | 32 | 0.926889 | 0.987535 | 0.983380 | 0.9999985 | 228.8 s |
| 16 | 32 | 0.910886 | 0.984080 | 0.978774 | 0.9999983 | 248.9 s |
| 32 | 32 | 0.926216 | 0.991078 | 0.988105 | 0.9999984 | 289.1 s |

cos 参考仍是 PyTorch CPU f16；全注意力层稳定在 0.999998 级，线性注意力层是误差主要来源。

## 运行时

`bench/p10_qwen35_4b_bucket_runtime.py`：

- 按 token 数选最小可覆盖桶；
- 尾部 pad 到桶长，层内 causal mask 保证真实 token 不受尾部 pad 影响；
- 32 层顺序执行，输出裁回真实长度；
- 每层编译产物写入 `bench/artifacts/qwen35_4b/blobs/L{layer}_seq{bucket}.blob`，同桶第二次直接装 blob。

实测：

| 输入 tokens | 桶 | 首次（含编译） | 同桶第二次（全命中） |
|---|---|---|---|
| 1  | 8  | 237.6 s | 32.5 s |
| 10 | 16 | 254.0 s | 22.8 s |
| 21 | 32 | 300.2 s | 34.1 s |

96 个 blob 合计约 20.23 GB。

## 限制

- 这不是动态 shape，是“多个静态 blob + 运行时查表”。
- 首次每个桶仍要付一次逐层编译成本（约 4–5 分钟）。
- 目前只验证了定长前向；没有 KV cache / linear attention state cache，不能逐 token 自回归生成。
- 线性注意力层 cos 均值 0.978–0.988，数值质量尚未达到可发布标准；需要补 OV CPU f32 参考链或 f32 线性层实验。

## 产物

- `bench/p10_qwen35_4b_buckets.py`
- `bench/p10_qwen35_4b_bucket_runtime.py`
- `bench/npu_blob_cache.py`
- `bench/artifacts/qwen35_4b/chain_seq{8,16,32}.json`
- `bench/artifacts/qwen35_4b/bucket_runtime_all.json`
- `bench/artifacts/qwen35_4b/blobs/`

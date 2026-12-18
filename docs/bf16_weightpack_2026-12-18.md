# BF16 精度边界（2^k 缩放）接入通用 WeightPack（2026-12-18）

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


## 能力

新增 `npux/dynamic/bf16_boundary.py`：

- `round_to_bf16(arr)`：fp32 数组舍入到 bf16 语义（fp32 承载）。
- `fit_scale_array(arr, limit=32768)` / `scale_to_f16(arr)`：只缩不放选 2^k 因子，让 bf16 权重峰值落进 f16 可表示区；`scale_to_f16` 返回 `(h_f16, scale, info)`，info 记录 `k / max_abs / lossless / flushed / overflow / worst_rel`。bf16 尾数比 f16 窄，缩放后 f16 转换本身逐位无损；只有低于 f16 规格化下界（2^-14）的元素会损失尾数并计入 `flushed`。
- `inverse_scale_factors(scale)`：1/scale（2 的幂）拆成若干 ≤2^15=32768 的精确 f16 因子，保证在 f16 常量域内可精确表示。
- `scale_bf16_graph(graph, limit=32768, ops=("MatMul","Gemm","Conv"))`：只处理权重仅被支持算子以权重位消费的张量；权重按 s=2^k 缩放（bias 同步缩放），并把算子输出改临时名后串上 2^(-k) Mul 链恢复原尺度，整图数学语义不变；返回新图与统计（scaled_weights / compensated_ops / inserted_muls / weights 每张量 scale/k/lossless/flushed/worst_rel / lossy_weights）。原图不修改。
- `export_bf16_pack(graph, out_dir, ...)`：走 `build_dynamic_graph(weight_dtype="float16")` 导出 WeightPack（architecture=bf16_boundary，kind=npux-bf16），统计写入 `pack.metadata.bf16_boundary`；`WeightPack.precision_boundary()` 读取该元数据。

## 验证

- `tests/test_bf16_boundary.py` 3 项：
  - 缩放/回环：1e6 等超大值按 2^-5 压进 f16 且 `h/s` 与 bf16 语义逐位一致；1e-9 极小值被如实标为 `lossless=False, flushed=2`；2^-19 反向因子拆成 ≤2^15 的精确因子。
  - 图改写：Gemm(w,b) 权重/偏置同步缩放，图变 `Gemm + Mul*`，原图不动。
  - tiny MatMul(1×32 @ 32×64，含 1e6 权重) 导出 pack 后 CPU 与 **真实 NPU** 执行输出均有限，vs f32/bf16 参考 cos>0.9999，NPU vs CPU cos>0.9999；pool 条目 dtype=float16 且全部有限。
- 真实 `mobilenetv2.onnx`（224×224，176 权重，53 个 Conv/Linear 权重视为 bf16 语义，其中一个 Conv 权重乘 1e6 模拟 bf16 超 f16 范围）导出 `artifacts/packs/mobilenetv2_bf16`：scale=2^-8（k=-8），1 个权重触发缩放、插入 1 个 Mul，pool 6.98MB；45 个权重含低于 f16 规格化下界的小元素（worst_rel=1.0 出现在这些极小元素上）。NPU 运行 finite，vs f32 参考 **cos=0.999954 / maxabs=0.0298**，CPU pack vs f32 参考 cos=0.99999957 / maxabs=0.00347，NPU vs CPU pack cos=0.999950。5 次中位 wall：NPU 单次（run_pack 含装载）与 float 版同量级。
- 全量 `pytest tests` **100 passed**。

## 边界

- 缩放补偿只对 MatMul/Gemm/Conv 生效，且要求权重仅被这些算子以权重位消费；其他算子权重跳过并计入 `skipped`。
- 单张量单一 2^k 只能防溢出（高幅值），低于 f16 规格化下界的小元素无法靠缩放救回（只缩不放），按张量计入 `lossy_weights`。
- 需要超出 f16 范围的激活在非线性边界仍要靠 `npux/ir/range.py` 范围平衡或切到 GPU 段；本模块负责权重边界。

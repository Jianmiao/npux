# Z2 零编译运行时扩展报告（2026-12-20）

## 结论

`npux.zero_runtime.ZeroCompileRuntime` 已从 Z1 的 10 个内核 / 15 个 IR 算子扩展到：

- **36 个开发期预编译通用内核**（`artifacts/zero_kernels/`，合计 3,220,576 B，开发期重编 4.086 s）
- **69 个盘点 IR 算子中覆盖 68 个**；剩余 1 个 `Softplus` 在 `aten_lowering.py` 中没有任何发射点（`emit_sites=0`，lowering 直接展开为 `Abs/Neg/Exp/Add/Log/Relu/Add`），即**所有会被 lowering 实际发射的 IR 算子均已零编译支持**。
- 用户侧仍保持硬口径：**不 import `npux.vcl`、不调用编译器、`compile_calls == 0`**；任意权重、任意未见拓扑首次执行均只加载预编译内核 blob。

## Z2-0 算子盘点（`bench/z2_op_inventory.py` → `docs/z2_op_inventory.json`）

- ATen 注册键 **521** → lowering 函数 **238** → 最终 IR 算子 **69**。
- 分类：elementwise 32、norm_reduce 13、shape_layout 11、indexing 5、linear 4、pool 3、other 1。
- 支持状态（本轮更新后）：`z2_supported_now_count = 68`，唯一未列入 `SUPPORTED_OPS` 的是无发射点的 `Softplus`。

## Z2-1b / Z2-2 本轮新增算子与实现方式

| 类别 | 算子 | 实现方式（全部走预编译内核） |
|---|---|---|
| 逐元素 | `Abs/Neg/Sqrt/Log/Erf/Reciprocal/Ceil/Floor/Round/Softsign/HardSwish/HardSigmoid/Elu/Selu/LeakyRelu`、`Max/Min/Pow/Mod`、`Clip` | 64 宽一元/二元内核；`Mod fmod=1` 用 `mod` 内核，`fmod=0` 用 `div+floor+mul+sub` 组合 |
| 任意轴归约 | `ReduceSum/ReduceMean/ReduceMax/ReduceMin/ReduceProd/ReduceL2`、`Softmax`、`LogSoftmax` | `reduce_sum/max/min/prod` + `div/exp/log/sub` 内核组合；支持任意 axis、keepdims、宽度≠64、全负输入 |
| 归一化 | 任意宽度 `LayerNormalization`、`BatchNormalization`、`GroupNormalization`、`InstanceNormalization` | `reduce_*`/`div`/`sub`/`mul`/`add`/`sqrt` 内核组合；BN 推理态，GN/IN 支持任意分组与按通道仿射 |
| 形状/索引 | `Reshape/Transpose/Squeeze/Unsqueeze/Flatten/Concat/Slice/Expand/Tile/Pad/Gather/GatherElements/Cast/Trilu/ScatterND`、`ArgMax/TopK` | 视图/搬运在 host，数学计算走内核；`TopK` 支持双输出（values/indices）与单输出 |
| 卷积/池化 | `Conv`（普通/分组/深度/stride/dilation/非对称 pad）、`ConvTranspose`（含分组/stride/output_padding）、`AveragePool/MaxPool/GlobalAveragePool/GlobalMaxPool`（任意 kernel/stride/pad/dilation；Avg 支持 `count_include_pad`） | `Conv`：host im2col + 预编译 `linear` 分块；`ConvTranspose`：`linear` 逐像素投影 + 按 kernel tap 用 `add` 内核累加；池化：窗口展开 + `reduce_sum/max` + `div` |
| 上采样 | `Resize`（nearest / nearest-exact / linear 双线性，含 `half_pixel`/`align_corners`/`asymmetric`） | 坐标计算在 host，线性权重组合走 `mul/add` 内核；cubic 显式拒绝 |

## 实机基准（3720，已有结果）

- 任意宽度 LN/Softmax 拓扑 C（`bench/z2_zero_runtime_bench.py`）：首次 **0.1415 s**、二次 0.0465 s、cos **0.999999952**、maxabs **8.96e-6**、同拓扑换权 0.0374 s；`graphs_loaded=10`、`kernel_calls=333`、`compile_calls=0`、`vcl_loaded=false`。
- 未见 Tiny Attention 块（`bench/z2_attention_bench.py`：Q/K/V 线性 → 2 heads → QK^T/scale/Softmax/×V → O 投影 → 残差 + LN32 + MLP64(GELU-Via-Erf) + 残差 + LN32）：首次 **0.1633 s**、二次 0.0635 s、cos **0.999999663**、maxabs **0.00273**、换权 0.0527 s；`graphs_loaded=10`、`kernel_calls=477`、`compile_calls=0`、`vcl_loaded=false`。

## 本轮新增算子数值对拍（All on NPU via ZeroCompileRuntime，compile_calls=0）

- Conv2D（std stride2+pad、非对称 pad+dilation、depthwise、grouped）：maxabs ≤ 1.7e-3。
- MaxPool / AveragePool（含 count_include_pad 两种口径、dilation、pad）与 GlobalAvg/MaxPool：maxabs ≤ 5e-4。
- ConvTranspose2D（std stride2/pad1/output_padding1、kernel4、depthwise、group2）：maxabs ≤ 1.5e-3。
- Resize：nearest / nearest-exact 逐元素一致（maxabs 0）；bilinear（半像素、奇数倍率、align_corners）maxabs ≤ 9.2e-4。
- BatchNorm / GroupNorm / InstanceNorm：maxabs 分别约 5.7e-3、2.6e-3、6.8e-4（NPU 内部近似 f16 精度）。
- LogSoftmax：maxabs ≤ 2.2e-3；Mod（fmod=0/1）、Trilu、ArgMax、TopK、ScatterND 精确一致。

## 测试与门禁

- `tests/test_zero_runtime.py`：**10 passed**（覆盖 manifest 36 内核、未见拓扑 A/B + 换权、任意宽度 Norm/Softmax、基础逐元素/二元/任意轴归约/形状索引/Cast/参数拒绝、Conv2D、Pooling、Batch/Group/InstanceNorm/Mod/LogSoftmax/ArgMax/TopK/Trilu/ScatterND、ConvTranspose/Resize、batched attention、独立子进程不加载 VCL）。
- 全量 `pytest tests -q`：exit 0，**915 项收集，914 passed / 1 skipped / 0 failed**（日志 `artifacts/_pytest_full_z2.txt`，约 11 分钟）。

## 已知边界与下一步

1. **性能仍是小 tile 路径**：`Conv`/`ConvTranspose` 的 `linear` 按行调用内核、池化/Resize 按 64 宽调用，1080×1920 级别的真实 UNet/VAE 会非常慢；功能正确但需要大 tile 内核（如 `M×K×N` 多行 tile）、权重重排/常驻缓存、逐元素/归约融合，以及减少 host 逐行 Python 循环。
2. **Z2-3 项目入口接入**：`TorchExportRunner` / `nf.load` / Engine 尚未默认路由到 `ZeroCompileRuntime`，也未提供逐算子覆盖诊断与 `require_zero_compile` 开关。
3. **Z2-4 未见真实模型首次零编译验收**：尚未用 ResNet/MobileNet/BERT-tiny 等完整真实模型做首跑 `compile_calls=0` 验收；算子覆盖已就绪，主要待性能优化避免验收超时。
4. **X 路径**：VCL 整图模板路径保持可用但不再扩建；后续新算子能力以 Z 路径为准。
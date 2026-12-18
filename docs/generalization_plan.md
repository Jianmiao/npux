# NPUX 通用化收尾计划（2026-12-18 制定）

> 目标：把「主流结构能跑」推进到「任意模型、任意原始权重、任意场景都能走 NPUX 自研路径」，
> 并且不偏离初衷：**运行路径不引入 OpenVINO；权重默认直接读取原始缓冲、与 GPU 共用，不重打包、不额外复制**。
> 本计划只列当前通用性上还没做完的事，按 G1 → G8 顺序推进；每项完成写入 `docs/roadmap.md` 并更新 `docs/goal.md`。

## 现状边界（制定计划时）

- 已打通：自研 IR 导出 → 动态图构建 → WeightPack → RoutePlan/图切分多段混合路由 → NPU/CPU 执行。
- 已验证：真实 mobilenetv2 整图、bert-base IR、LLM 通用 WeightPack + KV cache、合成 Attention (1,1,4,4096)、SDXL UNet 主要段 NPU+GPU 并行。
- 未做完：SDXL `middle_block`/`up` 未上 NPU；长尾算子、动态 shape、控制流无系统验证；权重仍依赖导出器生成 pack；未 profile 新模型的自动路由误差偏大；缺统一泛化回归矩阵。
- 支线说明：权重离线 QDQ（写一份 int8 副本）与「共用原始权重」初衷相悖，降级为可选实验，不占主线队列；激活量化只有在确认不新增权重副本且确有 int8 算力收益时再单独立项。

## G1 SDXL 全路径 NPU 覆盖（middle_block + up）✅ 2026-12-18 完成

- 状态：真实 checkpoint + 136×240 索引经 `SDXLThinRuntime` 跑完 23/23 段全部在 NPU，整条 UNet 19.40s（首次冷图）、
  与旧 `rt.run()` maxabs=0 / cos=1.0；详录 `docs/g1_whole_unet_npu_2026-12-18.md`。

- 内容：把 SDXL UNet 的 `middle_block` 与 `up_blocks` 段接入 NPU 执行，打通与既有 down/mid 段的 skip 接线，跑 1080×1920 NPU+GPU 并行采样端到端。
- 验收：NPU+GPU 并行跑完 10 步采样，成图相对单 GPU 基线肉眼无差（无色块/结构崩坏）；记录并行相对单 GPU 加速比；各段输出 cos 与 CPU/GPU 参考对齐（≥0.999）。

## G2 算子覆盖清单与长尾算子补齐 ✅ 2026-12-18 完成

- 状态：CPU 后端算子注册 54 → 73（新增 19 个长尾算子：ReduceMin/ReduceProd/ReduceL2、LeakyRelu/HardSigmoid/HardSwish/Softplus/Softsign/Round/Reciprocal、LogSoftmax/InstanceNormalization/LRN、ConstantOfShape/Trilu/ArgMax/ArgMin/TopK/Resize）；
  IR 导出器补齐 ReduceMin/ReduceL2；修复 CPU Resize 在 IR 去掉空输入后的 scales/sizes 识别。
  审计脚本 `bench/g2_op_coverage.py` 扫描 2 真实 ONNX（mobilenetv2 100 节点、bert-base 651 节点）+ 2 张合成长尾模型：
  IR 算子种类 39、CPU 支持 39（缺失 0）、节点覆盖 100%、4/4 模型 NPU IR 导出通过；`pytest tests` **107 passed**。
  详录 `docs/g2_op_coverage_2026-12-18.md`。边界：whisper/resnet18/Swin-T ONNX 本地尚未落盘，并入 G3/G6 补扫。
- 内容：建立算子支持矩阵（已支持 / 可降级 fallback / 明确拒绝），用基准模型集（SDXL、bert、mobilenetv2、whisper、resnet18、Swin-T 等）跑整图扫描，按实际缺口补算子（重点补齐真实模型中出现的 Norm/激活/索引/Gather/Slice/Pad/Resize 等长尾）。
- 验收：基准模型集上 IR 导出整图可执行算子占比 ≥95%（其余显式走切段/回退而不是报错），扫描结果落盘为矩阵文档。

## G3 动态 shape 与控制流 ✅ 2026-12-18 完成

- 状态：Swin-T（`bench/artifacts/wild/swin_t.onnx`）折叠 3608→682 节点、bad shapes=0、输出 `(1,1000)`、float16 IR 导出通过；CPU 执行 vs ReferenceEvaluator maxabs=3.129e-7 / cos=0.99999988；动态 batch/seq 通过 `OnnxBucketRuntime` 分桶（maxabs=0.0，桶复用 compiles=1/runs=2，超上限报错）；If/Loop/Scan 前端识别并写 meta，`export_ir`/`CpuCompiled` 显式抛 `ControlFlowNotSupportedError`，`ControlFlowFallbackRuntime` 走 CPU 参考执行并记录回退策略；`pytest tests` **111 passed**。详录 `docs/g3_dynamic_shape_control_flow_2026-12-18.md`。
- 内容：修复 shape 链常量折叠残留（Swin-T 的 `Concat_5`/`Reshape_4` 未折成常量、输出残留 `-1`、stage2 推成 0×0）；支持常见动态维（batch、序列长度）；为 If/Loop/Scan 等控制流提供显式拒绝 + 切段回退路径。
- 验收：Swin-T 整图导出并执行不报 shape 错；动态 batch/seq 用例通过；带控制流模型不崩溃且明确记录回退策略。

## G4 权重入口直接化（不重打包、不额外复制）✅ 2026-12-18 完成

- 状态：`NativeWeightSource` 支持 ONNX / safetensors / pth / gguf 原地挂载；挂载型导出无 `weights.bin`；`DynamicModelRuntime(native_weights=...)` / `WeightPack.mount_native()` / `IRSegmentExecutor` 均可直接读原生文件；`native_stats` 记录直拷/转换字节与峰值临时内存。实测 mobilenetv2（ONNX）挂载导出 2.63s、init 0.09s、无 6.98MB weights.bin、vs ReferenceEvaluator cos=0.99999153；SDXL（safetensors）1672 权重/5.12GB、init 4.55s、直拷 1632 个/4.48GB、抽查 3 个权重 exact；Qwen3.5-4B GGUF（q4_k+f32 真实张量）挂载子图 init 0.83s、cos=0.99999992，NPU vs GPU(XPU) 共用池 maxabs=6.1e-5/cos=0.99999999965。新增 `tests/test_g4_native_mount.py` 4 项，全量 `pytest tests` **115 passed**；详录 `docs/g4_native_weights_2026-12-18.md`。
- 内容：原生权重文件（ONNX / safetensors / pth / gguf）直接挂载进 WeightPack/运行时，支持直接引用原始权重缓冲，不再强制由导出器重写成 pack；NPU 与 GPU 读到的是同一份内存里的原始权重，零复制。
- 验收：mobilenetv2、SDXL、LLM 三类真实权重可原地加载；NPU+GPU 共用同一权重缓冲（峰值内存增量≈0，无整份副本）；记录加载耗时与内存对比。

## G5 无 profile 新模型的自动路由 ✅ 2026-12-18 完成

- 状态：`model_fingerprint()` 模型指纹 + `profile.json` 校验/缓存；`plan=auto` 默认自动采集（`--no-auto-profile` 可关），
  实测 profile 单元格不再二次叠加段开销。未知模型 `unknown_cv_2seg`（真实 2 段 mobilenetv2）穷举 4 路由：
  oracle `npu+npu` 实际 6506.5µs，自动 profile 后路由 `npu+npu` 实际 6958.3µs（差距 **6.94% ≤10%**），
  预测 7050.0µs（误差 +1.32%，旧通用粗估预测误差 -20.0%）；首次自动采集 0.258s，二次缓存命中，输出 maxabs=0；
  新增 `tests/test_g5_auto_profile.py` 4 项，全量 `pytest tests` **119 passed**；详录 `docs/g5_auto_route_2026-12-18.md`。
- 内容：未提供 `profile.json` 的新模型自动采集段耗时（`--auto-profile` 已有基础），用实测替代 S5 的 40 段线性粗估；缓存 profile 并做模型指纹校验。
- 验收：未知模型上 `plan=auto` 的结果与「穷举/人工最优静态路由」差距在可接受范围（目标 ≤10%），不再出现粗估 17–39% 的中位偏差；采集过程无需用户手写配置。

## G6 泛化回归矩阵 ✅ 2026-12-18 完成

- 状态：`bench/g6_matrix.py` 三层真执行矩阵，`--reps 3` 一次跑通 **35/35 cells ALL GREEN**（failed=0、expected_gaps=1、66.36s）：五基准模型 × CPU/NPU/GPU 精度全部 cos≥0.99998；`mobilenetv2_2seg` 4 种混合路由全绿；ONNX/safetensors/pth/gguf 原生挂载（无 weights.bin）× CPU/NPU/GPU/混合 16/16 全绿；`abs_relu` 自动回退与 GPU `Abs` 已知缺口探针可定位到算子名。GPU 后端补 `Identity` 实现与共享权重别名（whisper 39 个 Identity 直接别名常驻权重，修复后 cos=1.0）。新增 `tests/test_g6_matrix.py` 2 项，全量 `pytest tests` **121 passed**；详录 `docs/g6_generalization_matrix_2026-12-18.md`。
- 内容：固化基准模型 × 权重格式 × 设备组合（CPU / NPU / GPU / 混合）的一键回归脚本与结果报表，覆盖精度（cos/maxabs）、覆盖率、时延、fallback 记录。
- 验收：矩阵全绿，输出一份可复跑的报表；新增模型/算子缺口的定位时间从人工排查缩短到看矩阵即可。

## G7 文档与对外收口 ✅ 2026-12-18 完成

- 状态：新增 `docs/usage.md`（安装、三行上手、mobilenetv2 Python/CLI/原生挂载/G6 矩阵、SDXL ComfyUI/整条 UNet 脚本、支持范围、已知不支持、QDQ 归档、排障）；README 更新测试数 **121 passed**、G1–G7 记录表、实测数据、`--plan auto` 默认自动 profile 与限制；`docs/qdq_int8_2026-12-18.md` 顶部加归档横幅（可选实验、非主线）。按文档实跑验证：mobilenetv2 三行 API 输出 `(1,1000)`、export-onnx 2.643s/pack 6.98MB、validate 通过、`run --plan auto` 落 NPU wall 8.694ms；SDXL `validate` 23 段/1672 张量通过，`verify_sdxl_whole_unet_npu.py --skip-legacy` 23/23 段全 NPU（load 6.9s / run 17.15s / finite）；`pytest tests` **121 passed**。详录 `docs/g7_docs_closeout_2026-12-18.md`。**G1–G7 全链路完成。**
- 内容：更新 README / 使用文档，写清支持范围、已知不支持清单、三行上手示例（加载原始权重 → 选设备/路由 → 运行）；归档可选 QDQ 实验说明，避免被误解为主线格式。
- 验收：文档与代码能力一致，新用户按文档可跑通 mobilenetv2 与 SDXL 两个示例。

## 执行顺序

G1 → G2 → G3 → G4 → G5 → G6 → G7。每项可独立提交、独立测试；完成一项立即更新 `docs/goal.md` 进度锚点与 `docs/roadmap.md`，然后继续下一项。
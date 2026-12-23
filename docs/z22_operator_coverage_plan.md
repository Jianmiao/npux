# NPUX 算子覆盖长线计划（Z22–Z27，2026-12-23）

> 主线仍是「任意、通用、0 编译」。Z21 已把任意 H/W 的 VAE 编码补齐；从 Z22 起转向算子覆盖与通用性，不再继续打磨 VAE 编码性能。本计划是 Z22 之后的执行队列，每轮按 `docs/goal.md` 的推进协议执行并更新实测数据。

## 一、目标与硬约束

**总目标**：对任意可由 `torch.export` 导出的 PyTorch 模型，在 Z 零编译路径做到「前端可导出 → IR 可覆盖 → NPU 可执行 → 数值达标」，且用户侧 `compile_calls=0`、`vcl_loaded=false`、数学计算不偷偷回退 CPU。

四条硬约束：

1. **任意形状**：覆盖任意 H/W、非 2 的幂、奇数尺寸、0/1 维、batch 1/3、非连续/负步长、动态 SymInt；固定 shape 桶只能作为加速，未命中必须回退到通用组合，不能拿桶冒充覆盖。
2. **通用算子**：优先用形状无关的通用分解/分块补齐；不按模型名、层名或单一分辨率打补丁；同类参数必须完整支持，不能只支持默认值。
3. **0 编译**：新增能力默认走 Z 零编译运行时；不恢复 X 路径整图模板扩建，不引入运行期编译器。
4. **不静默回退**：未覆盖算子显式抛 `UnsupportedOpError`；数据依赖动态输出（如非零元素个数）若无法静态下沉，登记为显式边界并报错，不做「看着能用」的隐式 CPU 数学回退。

**覆盖的分母**不是「注册了多少 ATen key」，而是 `可复现模型语料 × 参数/形状/dtype 语义用例`：一个算子只有在参数边界、非规则形状和真实模型链路都实跑并数值达标，才算真正覆盖。

## 二、当前基线（Z21 收尾）

- **Z 路径已支持顶层 IR 算子 68 个**（`npux/zero_runtime.py::SUPPORTED_OPS`，实测 68），入口已有 `diagnose_graph(graph)` 可静态统计 total/supported/unsupported 与 coverage（不初始化 NPU、不编译），未覆盖显式抛 `UnsupportedOpError`。
- **前端现状**：`docs/z2_op_inventory.json` 记录 ATen 注册表 521 键、lowering 函数 238 个、IR 算子总数 69；X60 四目标编译侧能力 67/68（唯一失败 `ReduceL2`，四目标一致）。
- **Z 路径已验证范围**：SDXL UNet/CLIP-L/CLIP-G/VAE Decoder、任意尺寸 VAE 编码（900×900→112×112、1920×1080→135×240）、真实 ComfyUI 文生图与 img2img；全部 `compile_calls=0`，cos ≥ 0.999。
- **初步已知缺口（待 Z22 实测确认优先级）**：
  - 顶层 IR 算子名已接近齐全，缺口更可能集中在 **ATen lowering 未注册项、已有算子参数/形状/dtype 语义边界、动态 shape/控制流与数值稳定性**，而不是「缺 IR 名字」；
  - 代码中已有显式限制示例：`LeakyRelu alpha` 只支持 0.01、`Elu alpha` 只支持 1.0、`Selu` 只支持标准 alpha/gamma（`npux/zero_runtime.py:1738-1748`）；
  - 尚未建立覆盖非 SDXL 模型族（Transformer 编解码器、视觉/音频/OCR/MoE 等）的 Z 路径覆盖审计与长期回归矩阵。

## 三、指标与验收口径

每轮报告同时记录以下指标，禁止只报「算子数增加」：

| 指标 | 定义 | 通过口径 |
|---|---|---|
| `E_export` | 语料中 `torch.export` + NPUX IR 导出成功的模型占比 | 失败项按阶段归类并列出原因 |
| `C_ir` | 导出后 IR 中 `diagnose_graph` 覆盖占比（按算子实例加权 + 整模型全支持占比） | 目标模型必须整模型 `all_supported=true` |
| `R_exec` | Z 零编译运行时实跑成功的模型占比 | `compile_calls=0`、`vcl_loaded=false`、无 `UnsupportedOpError`、无隐式 CPU 数学回退 |
| `A_acc` | 与 PyTorch 参考输出对拍 | `cos ≥ 0.999`、全部 finite，记录 `maxabs`/`rel_l2`/`q99`/`q999`；小输出用 maxabs 辅助判定 |
| `S_sem` | 参数/形状/dtype 语义矩阵通过率 | 68 个已支持算子的参数边界 + 非规则形状 + 空张量/广播/负索引/dtype 用例全部通过 |
| `P_guard` | 既有 SDXL/CLIP/VAE 基准回归护栏 | 稳态耗时退化不超过 5%，否则定位或回滚；新增算子不得引入 host 数学计算回退 |

**长期目标（Z27 收口）**：

- Tier 1 语料（见下）**100%** 满足「导出成功 + 整模型 IR 全覆盖 + Z 路径零编译实跑 + 数值达标」；
- Tier 2 语料 ≥ 90% 达标，其余全部登记为**显式边界**（附报错与原因，不静默回退）；
- 任意形状/dtype 压力矩阵全部通过，所有路径 `compile_calls=0`；
- 既有 SDXL/CLIP/VAE 与 ComfyUI 回归不退化，`bench/selfcheck.py --full` 保持 ALL GREEN。

## 四、分阶段路线图

### Z22 覆盖审计基建与基线（1 轮，已完成；基线见 `docs/z22_coverage_audit_baseline.md`）

**目的**：先把「哪里缺、缺在哪一层、占多少」量出来，避免盲目加算子。

- **Z22-0 审计工具**：
  - 新增 `bench/zero_coverage_corpus.py`：定义可复现小配置语料，固定随机种子、输入形状与构造方式：
    - **Tier 0 回归锚点**：SDXL UNet/CLIP-L/CLIP-G/VAE Decoder、任意尺寸 VAE 编码（复用现有基准入口）；
    - **Tier 1 通用架构**：Llama/Qwen/Mistral/Gemma/Phi 系列 decoder、BERT/RoBERTa/CLIP 文本编码器、ViT/Swin/DeiT/ConvNeXt/ResNet、Whisper encoder、基础 MoE；
    - **Tier 2 长尾**：音频/OCR/视频/3D 卷积、成对视觉编码-解码、RNN/GRU/LSTM、SSM/Mamba、动态输出算子模型；
    - 模型规格优先复用现有 X 系列 sweep 的小配置定义，避免引入新依赖与大权重。
  - 新增 `bench/zero_coverage_audit.py`：依次记录 export → NPUX IR 导出 → `diagnose_graph` →（可选 `--run`）Z 零编译实跑；失败归类为 `export_unsupported` / `lowering_unsupported` / `zero_unsupported` / `shape_dtype_error` / `dynamic_output` / `runtime_error` / `numeric_error`；输出 JSON 与 Markdown，按加权出现次数输出 Top unsupported 清单。
- **Z22-1 基线报告与快速门禁**：
  - 生成 `docs/z22_coverage_audit_baseline.md` + `docs/z22_coverage_audit_baseline.json`，记录 `E_export`/`C_ir`/`R_exec` 基线与 Top 20 缺口。
  - 新增轻量测试 `tests/test_zero_coverage_manifest.py`：只做静态导出/diagnose 的小样本，无 NPU 依赖，防止覆盖基线回退。
- **验收**：审计脚本可一键复现；基线数字与失败阶段齐全；不引入新算子实现；现有测试全绿。
- **Z22-2 实测收口（2026-12-23）**：语料 37 个（T0 4 / T1 17 / T2 16）；静态导出 36、全 NPU 32、静态覆盖 32；节点覆盖 1965/1996=98.4469%，IR 实例覆盖 2809/2809=100%；`--run` 尝试 32、通过 30，全部 `compile_calls=0`、`vcl_loaded=false`；T0/T1 21/21 全绿。剩余缺口：`LeakyRelu alpha`/`Elu alpha` 语义（Z23）、LSTM/GRU/Mamba/Mixtral 前端 lowering（Z24）、`nonzero` 数据依赖输出（Z26）。

### Z23 已有 68 个 IR 算子的语义完整化（2 轮，已完成；2026-12-23）

**目的**：先把「名字支持但参数/边界不支持」的坑补掉，这是零新增内核、收益最大的通用性工作。

- **Z23-0 参数边界补齐**：建立 68 个算子的参数清单，逐项补齐并给显式校验；首批明确项包括：
  - 激活：`LeakyRelu` 任意 negative_slope、`Elu` 任意 alpha、`Selu` 任意 alpha/gamma、其余激活的 beta/threshold 组合；
  - 归约：多轴 `dim`、`keepdims`、空轴/零尺寸、`ArgMax` tie-breaking、`TopK` largest/sorted；
  - 归一化：`LayerNorm`/`GroupNorm`/`BatchNormalization` 任意 groups、eps、affine 开关、广播 scale/bias；
  - 卷积/池化：`Conv`/`ConvTranspose` 的 groups/dilation/stride/padding（含非对称 padding）、`AveragePool`/`MaxPool` 的 ceil_mode/count_include_pad；
  - 形状/索引：`Pad` 各模式（constant/reflect/replicate/wrap）、`Resize` 各坐标模式与 align_corners、`Gather`/`GatherElements`/`Slice` 负索引与步长、`ScatterND` reduction、`Trilu` diagonal、`MatMul`/`Gemm` 批广播；
  - dtype：f32/f16/bf16（严格 RNE 与动态范围兜底）、int32/int64/bool 的索引/掩码/Cast 矩阵。
- **Z23-1 语义矩阵测试**：新增 `tests/test_zero_semantics_matrix.py`，参数化覆盖 `算子 × 非规则形状 × 参数边界`，每个用例断言 `compile_calls=0`、数值对拍达标。
- **验收**：语义矩阵全绿；Z22 基线中因参数/形状/dtype 导致的失败清零或显著下降；现有 SDXL/CLIP/VAE 基准退化 ≤ 5%。
- **Z23-0 批次 1 进展（2026-12-23）**：新增 `tests/test_zero_semantics_matrix.py`（首版 21 例，全部 `compile_calls=0`）并通过；`LeakyRelu/Elu/Selu/HardSigmoid` 任意参数走已有算子通用分解；`Slice` 任意正/负 step 与 ONNX 哨兵边界；`Pad` constant/reflect/replicate/edge/wrap/symmetric；`Gemm` 任意 alpha/beta。Z22 语料复跑：`zero_unsupported` 2→0，运行通过 30→32/32（`compile_calls=0`、`vcl_loaded=false` 保持）。
- **Z23-0/1 批次 2 收口（2026-12-23）**：池化支持 `auto_pad=SAME_UPPER/SAME_LOWER` 与 `ceil_mode`（修正 AveragePool 有效元素分母掩码，显式 padding 与 ceil 尾部 padding 均按 `count_include_pad` 计）；`Conv` 支持 `auto_pad=SAME_*`；`ScatterND` 支持 reduction none/add/mul/max/min；归约支持空轴 Sum=0 / Prod=1 / Mean=NaN、非归约轴零尺寸返回空张量、`noop_with_empty_axes=1` 空 axes 恒等，Max/Min 空轴显式报错；`LayerNormalization` 支持无 affine（1 输入）与仅 scale（2 输入）。语义矩阵扩至 **41 例全部通过**（均断言 `compile_calls=0`）；Z 路径测试集 **108 passed**（41 语义 + 64 zero_runtime + 3 manifest）；`tests/test_xpu_x56_conv_pool_longtail.py` 23 passed；Z22 语料复跑运行 **32/32** 通过（`compile_calls=0`、`vcl_loaded=false`，`artifacts/_z23_batch2_audit.*`）。全量回归：全量 `pytest tests` 收集 1047 项 **1046 passed / 1 skipped / 0 failed**（exit=0）。

### Z24 前端 ATen lowering 缺口补齐（2 轮，已完成；2026-12-23）

**目的**：补 `torch.export` 后 ATen → 自研 IR 这一层的未注册/未分解算子，优先用通用分解落到现有 68 个 IR 算子上。

- **Z24-0**：清理 521 个注册键之外、语料实际触发的未 lowering 项；每个新 lowering 先确认能否分解为已有 IR 算子，并保持形状无关。
- **Z24-1**：补动态 shape / SymInt 输入下的导出与 lowering 边界；对数据依赖动态输出算子（如 `nonzero`/`unique`/`repeat_interleave` 动态长度）给出显式报错与边界文档。
- **验收**：Tier 1 语料 `E_export=100%`；所有新增 lowering 带参数化/任意形状单测；无模型专属分支。
- **Z24-0 收口（2026-12-23）**：① `npux/frontend/rnn_decomp.py`：`aten.lstm.input` / `aten.gru.input` 导出期按时间步通用分解为现有 ATen 算子，支持 `train=False` 推理态下任意层数/双向/bias/batch_first/静态任意 seq_len；`train=True` 显式回退。② `npux/frontend/vmap_batch.py` + `aten_lowering.py`：把 functorch `_add_batch_dim`/`_remove_batch_dim` 区域标注为显式前导批次维（`npux_vmap_shape` 等 meta）并 lower 为 `Identity`/`Transpose`，中间节点按显式批维广播；无法安全标注时整体回滚为显式 fallback。③ `aten_lowering.py` 新增 `empty_like` 与 `transformers.grouped_mm_fallback`（静态专家数 E，逐专家 masked MatMul 累加，支持空专家/尾部空组）。④ 四模型静态审计 100%：`t2_lstm_small` 126/0、`t2_gru_small` 145/0、`t2_mixtral_moe_l1` 153/0、`t2_mamba_l1` 131/0 节点；合计 555/555 节点、981/981 IR 实例；四模型零编译实跑 OK（cos≥0.999999，`compile_calls=0`、`vcl_loaded=False`）。多形态变体脚本覆盖 8 组 LSTM/GRU、4 组 vmap、2 组 grouped_mm 全部通过。
- **Z24-1 收口（2026-12-23）**：`TorchExportRunner.from_module` 透传 `dynamic_shapes`；`partition_exported` 入口仅扫描输入 placeholder 的 `meta["val"].shape` 非 int 维（SymInt/符号维）并抛 `dynamic_shape_unsupported:`（`strict=True` 直接抛，`strict=False` 返回 eager runner、`degrade_reason` 以该前缀开头）；导出失败文本命中 `GuardOnDataDependentSymNode` 且含 size-like 符号（排除 `Size-like symbols: none` 的普通数据依赖分支）时归类 `dynamic_output:`（如 `nonzero`/`unique`/动态长度 `repeat_interleave` 参与分支），非严格 eager 回退、严格抛 `TorchExportError`；导出成功的数据依赖中间 `u0` 保留 X57 `dynamic_output_shape` lowering 诊断/fallback，常量 repeats 特化不变。`aten._to_copy.default` 委托 `_lower_to_layout` 统一 cast 语义（修复 strict=False 导出图 WavLM `gt.to(int64)` 等回退）。新增边界文档 `docs/zero_unsupported_boundaries.md`（登记 dynamic shape、动态输出两路径、vmap 嵌套/回滚、RNN 训练态、grouped_mm 静态 E 等）。新增 `tests/test_zero_z24_frontend_lowering.py`（14 例）与 `tests/test_zero_z24_boundaries.py`（2 例）；`tests/test_zero_coverage_manifest.py` 更新 known-gap 断言。⑤ 全量审计（`artifacts/_z24_full_audit.*`）：37 模型静态导出 36、全 NPU 36/36、节点 **2260/2260=100%**、IR 实例 **3235/3235=100%**；`--run` 尝试 36、通过 **36/36**、`compile_calls==0` 36、`vcl_loaded==False` 36；失败阶段仅 `{"dynamic_output": 1}`（`t2_dynamic_nonzero`）。

### Z25 缺失 IR 算子族与长尾补齐（已完成，2026-12-23）

**目的**：对 Z22 审计中高频且无法靠现有 68 算子分解的缺口，补通用 IR 算子能力。

- **Z25-A Transformer/注意力/归一化**：按语料需要补 `Where`/`CumSum`/`Sin`/`Cos`（RoPE）/`GLU`/`RMSNorm`/L2 Norm/attention 分解等；优先组合已有通用内核，必要时新增**形状无关**的通用内核（不建 shape 桶）。
- **Z25-B 卷积/池化/3D/RNN/SSM**：Conv1d/3d、ConvTranspose 变体、adaptive pooling、3D pool、RNN/GRU/LSTM、SSM scan 等，按「模型阻断频次 × 出现次数」排序。
- **Z25-C 索引/scatter/动态算子**：索引读写、masked_fill、index_put、scatter/gather 长尾；数据依赖动态输出若不能在 0 编译约束内下沉，明确登记到 `docs/zero_unsupported_boundaries.md`。
- **验收**：每批完成后刷新覆盖报告；新增算子必须有通用分块/分解实现、任意形状用例、`compile_calls=0` 断言；禁止只对单模型有效。
- **Z25 收口（2026-12-23）**：① 第一批落地 **36 个新 ATen lowering 注册键**（注册表 529→565，全部基于既有 68 个 IR 算子组合，不新增固定 shape 内核/编译）：
  - 累积/统计：`cumprod`、`cummax`（values+indices，tie-last 语义）、`logcumsumexp`、`var_mean`、`trapezoid`、`gradient`（标量 spacing，edge_order 1/2）；
  - 几何/索引：`diagonal`、`diag_embed`、`take_along_dim`、`pixel_unshuffle`、`channel_shuffle`（任意 rest 轴 rank）；
  - 线代/距离：`dot`、`ger`、`tensordot`（任意收缩维/外积）、`cdist`（p=1/2/inf，支持 3D batch）、`pdist`；
  - 搜索：`searchsorted`、`bucketize`（left/right、重复边界、任意 values 秩）；
  - 视觉/自适应池化：`upsample_trilinear3d`、`affine_grid`（2D/3D × align_corners 两态）、`adaptive_max_pool1d/2d/3d` 任意输出网格 values 与 indices；
  - `torch_export.py` 多输出吸收规则升级为 `_MULTI_OUT_ALL`，统一吸收 `cummax`/`var_mean`/`gradient`/`adaptive_max_pool*` 的 getitem 消费者。
  ② **验证**：`tests/test_zero_z25_longtail_lowering.py` 新增 **11 项**（61 个子用例，覆盖 3D/矩形/非整除/并列 tie/多轴等任意形状），全部走 `TorchExportRunner(zero_compile=True)`，断言 `compile_calls==0`、`fallback_segments==[]` 并数值/整数逐位对拍，**11 passed**（`artifacts/_z25_pytest.log`）；独立实跑脚本 `artifacts/_z25_runtime_check.py` **61/61 passed**。③ **边界登记**：`grid_sampler` 2D/3D、`index_reduce`、`nan_to_num`、FFT/STFT、外部 bool placeholder 掩码仍保持显式 `lowering_unsupported` fallback，已写入 `docs/zero_unsupported_boundaries.md` 第 8 节。④ **审计刷新**：`artifacts/_z25_full_audit.*`：37 模型静态导出 36、全 NPU 36/36、节点 2260/2260、IR 实例 3235/3235、`--run` 36/36、`compile_calls==0` 36/36，与 Z24 收口一致无回退。

### Z26 任意形状 / dtype / 动态 shape 压力矩阵（2 轮）

**目的**：把「任意、通用、0 编译」从声明变成可回归压力测试。

- **形状矩阵**：rank 0–5、height/width 含 1/7/31/47/113/900 等非规则值、零尺寸与空张量、batch 1/3、广播、非连续与负步长、torch.export `dynamic_shapes` 多组 SymInt。
- **dtype 矩阵**：f32 / f16 / bf16（严格语义）以及 int32/int64/bool 的 Cast/索引/掩码路径；记录 BF16 动态范围兜底触发情况。
- **数值稳健性**：softmax 长尾、LayerNorm/GroupNorm 大除数、归约溢出/下溢、重复运行确定性（同输入 `maxabs=0`）。
- **验收**：压力矩阵全绿；固定内核只加速、未命中自动走通用路径且数值达标；记录峰值内存与耗时，不要求性能优化。
- **Z26 收口（2026-12-23）**：① **压力矩阵**：新增 `tests/test_zero_z26_shape_dtype_matrix.py` **32 项**全绿（`artifacts/_z26_pytest.log`）：shape rank 0–5、非规则 1/7/31/47/113/900、900×900、零尺寸/空张量、广播、非连续/翻转、batch 1/3 conv、f32/f16 linear、BF16 严格 RNE 模拟（任意 `3×113` 形状）、int32/int64 cast/索引、图内 bool 掩码、外部 bool placeholder 显式边界、多 SymInt `dynamic_shapes` 显式拒绝/多形状对拍、softmax 长尾与 +10000 偏移、LayerNorm/GroupNorm 大除数/大偏移、归约下溢/大和、固定内核命中 vs 通用落空路径、重复运行确定性；所有全 NPU 用例断言 `compile_calls==0`、`fallback_segments==[]`、`fallback_nodes==[]`。② **真实 bug 修复**：`npux/zero_runtime.py::_div_scalar_safe` 在分子数量级 > f16 上界（`LayerNorm(900)` 输入 offset1000/scale10 时 `vsum≈90745`）被近似 f16 溢出成 inf → 输出全 0；改为 2 的幂范围归一（`[16384,32768)`）、分块除后必要时回升并累计还原指数、host `ldexp` 还原，修复后 LN `cos=0.999885/maxabs=0.0444`、GN `cos=0.999938/maxabs=0.0261`；`_reduce_with_axes` 对 sum 做 2 的幂范围归一 + 还原，修复 `1e-20` 求和被 flush 成 0（`maxabs=1.06e-21`、非零）与大和溢出；`ReduceMean` 改走 `_div_scalar_safe`。回归 `test_zero_runtime.py`/`test_zero_semantics_matrix.py`/`test_zero_z26_shape_dtype_matrix.py`/`test_z6_zero_unet.py` 全部通过（`artifacts/_z26_regression.log`）。③ **边界**：直接 bf16 输入显式 `fallback_nodes`（非全 NPU）、BF16 严格语义走 FP16 存储 + `bf16_round=True`、动态 shape 显式拒绝、外部 bool 掩码显式 fallback、ReduceProd 不做乘性缩放等登记于 `docs/zero_unsupported_boundaries.md` 第 9 节。④ **耗时/内存**：`artifacts/_z26_bench.py` 17 个代表用例（`_z26_bench.json/.log`）：`compile_calls=0` 17/17、全 NPU 用例 fallback 0；进程峰值工作集 **479.8 MB**；单用例建图最大 **2960.6 ms**（5D 通用图首例），首拍最大 76.9 ms、次拍最大 22.5 ms。⑤ **审计**：`artifacts/_z26_full_audit.*` 37 模型静态导出 36、全 NPU **36/36**、节点 **2260/2260**、IR 实例 **3235/3235**、`--run` **36/36**、`compile_calls==0` 36/36、`vcl_loaded==False` 36/36，与 Z25 一致无回退。⑥ **全量回归**：全量 pytest 与 `bench/selfcheck.py --full` 结果见 `docs/goal.md` / `docs/roadmap.md`。

### Z27 真实模型全链路验收与长期维护机制（1 轮 + 持续）

**目的**：把覆盖能力固化进仓库门禁，而不是一次性报告。

- **端到端验收**：Tier 1 语料整模型 Z 零编译实跑（小配置），逐模型记录 `C_ir`、`R_exec`、`A_acc`、耗时、内存；Tier 2 形成边界清单。
- **仓库门禁**：
  - `tests/test_zero_coverage_manifest.py` 纳入日常 pytest；
  - 新增 `bench/coverage_gate.py --quick/--full`：quick 为静态/小样本，full 为整模型实跑，独立于 `bench/selfcheck.py --full`，按里程碑执行；
  - 自动生成 `docs/zero_coverage_matrix.md`（模型族 × 形状档 × 支持状态）。
- **维护规则（长期）**：
  - 用户遇到的每个新模型/新算子都进入语料；
  - 新增算子必须同时提交：通用实现 + 参数边界测试 + 任意形状测试 + `compile_calls=0` 断言 + 覆盖矩阵更新；
  - 不建形状白名单、不以模型数刷指标；无法支持的明确写边界，不静默回退。
- **Z27 收口（2026-12-23）**：① **门禁脚本**：新增 `bench/coverage_gate.py`（独立于 `bench/selfcheck.py`），`--quick` 默认 10 个代表 case 静态/小样本门禁（Tier0 4 + Tier1 4 + Tier2 LSTM/dynamic_nonzero，PASS，`artifacts/_z27_gate_quick.log`），`--full` 全语料 37 模型整模型 Z 零编译实跑并自动生成 `docs/zero_coverage_matrix.md`（模型族 × 形状档 × 支持状态；列含 C_ir、R_exec、A_acc、耗时 s、内存 RSS/峰值 MB、边界清单与长期维护规则）。② **full 实测**：导出 36、全 NPU **36/36**、节点 **2260/2260**、IR 实例 C_ir **3235/3235**、R_exec **36/36**、`compile_calls==0` 36/36、`vcl_loaded==False` 36/36、最小 cos **0.99999898**、最大 maxabs **0.00853**、串行总耗时 **34.0 s**、最慢单模型 `t1_convnext_tiny` 6.44 s、主机峰值工作集 **1061.9 MB**；唯一失败为显式边界 `t2_dynamic_nonzero`（`dynamic_output`，已登记）。③ **日常 pytest 门禁**：新增 `tests/test_zero_coverage_gate.py` 2 项（矩阵渲染/门禁对 fallback 与 compile_calls 回归的拦截、quick 小样本），连同 `tests/test_zero_coverage_manifest.py` 纳入日常 pytest；`artifacts/_z27_gate_pytest.log` 2 passed。④ **长期维护**：5 条规则写入 `docs/zero_coverage_matrix.md` 固定区：新模型/新算子必须进入语料、新增算子必须带通用实现+参数边界+任意形状+0 编译断言+矩阵更新、禁止 shape 白名单/静默回退、不支持写边界、里程碑复跑 full gate。⑤ **全量回归**：全量 `pytest tests` 收集 **1108 项：1107 passed / 1 skipped / 0 failed**（exit=0，`artifacts/_z27_collect.log`）；`bench/selfcheck.py --full` **ALL GREEN 3 项 862.0 s**（单测 851.2 s / torch.export PoC 6.2 s / IR→VCL→NPU 最小闭环 4.6 s，均 exit=0，`artifacts/_z27_selfcheck_full.log`、`bench/selfcheck.json`）；`bench/coverage_gate.py --quick`/`--full` 均 PASS。

### Z28 现代新架构语料扩展（1 轮，已完成 2026-12-23）

**目的**：按 Z27 长期维护规则持续扩充真实架构语料，验证通用性不是对既有 37 个模型过拟合。

- **新架构纳入**：`bench/zero_coverage_corpus.py` 新增 15 个 Tier1 小配置架构（Qwen3、Gemma2、Gemma3-Text、Phi3、DeepseekV3 MLA+MoE、DINOv2、SigLIP Vision、SegFormer、EfficientNet-B0、DenseNet121、ShuffleNetV2-x0.5、SqueezeNet1.1、RegNetY-400MF、Whisper Decoder、Wav2Vec2）；全部静态首次导出即全 NPU、0 fallback、IR 覆盖 1.0。
- **Z28 收口（2026-12-23）**：① **语料规模** 37→52 模型；新增 `tests/test_zero_coverage_manifest.py::test_zero_coverage_corpus_z28_new_architectures_static` 覆盖 15 架构静态全 NPU/IR 1.0，manifest 文件 4 passed（`artifacts/_z28_pytest_manifest.log`）。② **full 覆盖门禁**：`artifacts/_z28_gate_full.json/.log`、`docs/zero_coverage_matrix.md`：52 模型导出 51、全 NPU **51/51**、节点 **4598/4598=100%**、IR 实例 **10381/10381=100%**、R_exec **51/51**、`compile_calls==0` 51/51、`vcl_loaded==False` 51/51；最小 cos **0.99999805**、最大 maxabs **0.01159257**；串行 73.2 s、最慢 `t1_efficientnet_b0` 9.88 s、峰值工作集 1518.3 MB；唯一显式边界仍为 `t2_dynamic_nonzero`（`dynamic_output`）。③ **不新增模型专用路径/固定 shape 桶**：15 个新架构全部复用既有通用 IR 算子与零编译运行时首次跑通；④ **回归**：全量 `pytest tests` 收集 1109 项（`artifacts/_z28_collect.log`）；`bench/selfcheck.py --full` **ALL GREEN 3 项 880.4 s**（单测 867.2 s / torch.export PoC 8.8 s / IR→VCL→NPU 最小闭环 4.4 s，exit=0，`artifacts/_z28_selfcheck_full.log`、`bench/selfcheck.json`）；`bench/coverage_gate.py --quick`/`--full` 均 PASS；后续继续按里程碑 `coverage_gate.py --full` 刷新矩阵并补充新架构/算子。

### Z29 边界算子收敛（1 轮，已完成 2026-12-23）

**目的**：把 Z25/Z26 登记为显式边界的算子/输入形态收敛为通用零编译路径，继续坚持「任意、通用、0 编译」，不新增固定 shape 内核或分辨率桶。

- **新增 IR 算子与 lowering**：`SUPPORTED_OPS` 68→71（`NanToNum`、`IndexReduce`、`GridSample`）；`npux/frontend/aten_lowering.py` 新增 `nan_to_num` / `index_reduce` / `grid_sampler` 三组 lowering（覆盖 inplace、2d/3d 别名；当前注册表 579 键）。索引归约支持任意 dim 与 prod/mean/amax/amin × include_self 两态；grid_sample 支持 2D/3D × bilinear/nearest/2D bicubic × zeros/border/reflection × align_corners 任意。
- **FFT/STFT**：新增 `npux/frontend/complex_fft.py`，导出期将 `fft_rfft`/`fft_irfft`/`stft` 及 `real/imag/abs/conj/view_as_real` 复数消费者改写成实数 DFT 矩阵乘（复用既有 IR MatMul/Arange/Cos/Sin 等），支持任意 dim、n 补齐/截断、Norm backward/forward/ortho、STFT window/normalized/onesided/center=False/win_length；改写后同步 `ep.graph_signature.output_specs`，避免旧输出名清理误删新节点。
- **输入边界**：外部非图输出 bool placeholder 掩码（全部消费者为掩码）在导出期标记为 f16 数值 0/1 输入，前端 `_mask_operand` 直接引用；直接 bf16 输入/权重经新增 `npux/frontend/bf16_boundary.py` 提升 f32 计算、输出还原 bf16；运行时 `_mul_scalar_safe` 对标量乘动态范围超出 f16 范围时走 f32 host 精确保底，常规范围仍走 NPU 内核。
- **显式剩余边界**：FFT 复数直接作为图输出或未列出复数逐元素运算不改写（显式 fallback）；rfft/irfft 矩阵规模 `k*n > 1<<22` 不改写；grid_sample 3D bicubic 不支持（PyTorch 3D 仅 bilinear/nearest）。已登记 `docs/zero_unsupported_boundaries.md` 第 8/10 节。
- **回归与门禁**：新增 `tests/test_zero_z29_boundary_ops.py` **60 项全通过**；更新 Z26 两个旧边界用例为全 NPU 断言（Z26 矩阵 32 passed）。`bench/coverage_gate.py --quick` PASS，`--full` PASS（52 模型 / 51 全 NPU / 节点 4598/4598=100% / IR 实例 10381/10381=100% / R_exec 51/51 / `compile_calls==0` 51/51 / `vcl_loaded==False` 51/51；唯一显式边界仍为 `t2_dynamic_nonzero` 的 `dynamic_output`）。

## 五、明确不做 / 非目标

- 不继续打磨 VAE 编码性能（仅保留多尺寸 encode runner LRU、batch 合并作为低优先级备选，暂不排期）。
- 不枚举分辨率或 shape 桶充当覆盖；固定桶只用于加速，未命中必须通用回退。
- 不扩建 X 路径 VCL 整图模板；新增覆盖以 Z 零编译路径为准。
- 不追求「看起来支持」的静默 CPU/GPU 回退；不支持就显式报错并登记边界。
- 不以 ATen 注册键数量或「跑通模型个数」单独作为验收，全部以语料 × 语义用例的实测矩阵为准。

## 六、执行节奏与下一轮入口

- 每个 Z 子阶段按 `docs/goal.md` 协议推进：基线 → 实现 → 单测/任意形状矩阵 → 整模型对拍 → 更新 `docs/roadmap.md` 与 `docs/goal.md` → 提交推送 `main`。
- **下一轮从 Z22 开始**：先搭 `bench/zero_coverage_corpus.py` 与 `bench/zero_coverage_audit.py`，产出第一份基线报告，再依据 Top 缺口决定 Z23/Z24/Z25 的具体批次排序。
# 长线目标与推进协议

> 本文件是 NPUX 项目的**唯一目标锚点**。每轮工作先读本文件，按「推进队列」直接执行，完成后更新这里与 `docs/roadmap.md`；实时接口与支持范围以 `README.md` / `docs/usage.md` 为准。

## 一、不可变主线

- **NPU 是唯一主线**，CPU 作为保底与混合执行路径；SDXL 并行的 GPU 分支继续使用 PyTorch XPU。
- 原实验性自研 OpenCL GPU 后端（`gpu_cl`）、离线 QDQ 实验与 ONNX 前端已于 2026-12-18 按用户要求删除，不再恢复。当前仅通过 VCL 编译器组件 `openvino_intel_npu_compiler_loader.dll` 产出 NPU blob，运行时不依赖 OpenVINO / ONNX Runtime。
- 任何新任务若不能回答「这对 NPU 主线有什么用」，不进队列。用户侧痛点与定位见 `docs/npu_user_painpoints.md`。

## 二、当前验收口径

| 维度 | 当前口径 | 现状（2026-12-20） |
|---|---|---|
| 算子与整模型覆盖 | PyTorch `torch.export` / ATen → 自研 IR → VCL blob；整模型单段全 NPU、0 回退，数值 cos ≥ 0.999、maxabs/rel 记录在报告 | X60 已完成：ATen lowering 注册表 **521 键**；X44–X49 共 83 个视觉/音频/OCR/文档模型 + X50 MobileViTV2 + X51 VideoMAE / Vivit 微型 + X52 微型 3D U-Net + X53 索引/scatter 算子组 + X54 分组 3D 卷积/转置卷积与 MaxPool3d 膨胀 + X55 索引/scatter 长尾与 23 个真实 MoE 架构回归 + X56 卷积/池化长尾 + X57 histc/repeat_interleave 静态化与动态输出回退诊断 + X58 注意力/Transformer 长尾 + X59 归一化/激活/数学与伪量化长尾 + X60 多目标运行时 ABI 适配与分目标能力表（逐阶段见下表） |
| 回归门禁 | `pytest tests` 全量通过；`bench/selfcheck.py --full` 三项全部通过 | **898 项收集：0 failed（1 skipped）**；最近一次 `selfcheck --full` ALL GREEN 3 项（X49 时 742.3s；X50–X60 后待重跑） |
| 多目标平台 | 目标表 3720/4000/5010/5020；离线编译 blob 兼容串与错平台拦截；运行时 graph ABI 跨代自动适配 | N00 离线编译 **4/4 目标 × 2 图通过**；X60 四目标编译侧能力标定 **67/68 ok**（唯一失败 `ReduceL2`，四目标一致），`zero.py` 支持 graph 1.0–1.8+ 自动选档；**5010（B390）实机冒烟 PASS**（新版 exe：`detected_target=5010`、驱动 graph 1.1–1.8 / 版本 1.18、`abi_profile=graph-1.8+`、relu/mlp maxabs=0 / cos=1.0，见 `docs/b390_smoke_out_2026-12-20.txt`）；4000/5020 无实机 |
| 性能与集成 | 五模型历史基准、X6 CPU/XPU 矩阵、SDXL 1080×1920 NPU+XPU 并行 | X6 矩阵 16/16 全绿；SDXL 并行路径保留；历史五模型计算覆盖 100%（ONNX 清理前口径） |

## 三、推进协议

1. **不要每完成一个小项就停下来等确认**：一轮内能推进多少推进多少，直到遇到真正需要用户决策的岔路（改驱动、新依赖、口径冲突）。
2. 每完成一项：写 `docs/roadmap.md`（含真实数据表），更新本文件「进度锚点」，继续下一项。
3. 只报真实数字（延迟、误差、覆盖、通过率、比值），不写空话。
4. 失败就回滚并记录「为什么不行」，然后进入下一项。
5. 每次改动后必跑 `pytest tests -q` 与至少一个整图对拍；发版前跑 `bench/selfcheck.py --full`。

## 四、进度锚点（2026-12-20）

- **当前阶段：X60 已完成** —— 多目标平台（4000/5010/5020）运行时 ABI 适配与能力表重标定：新增 `bench/x60_target_capability.py`，用 68 个统一 IR 探针对 3720/4000/5010/5020 做 QueryNetwork + 真 compile 标定，四目标均 **67 supported / 1 failed**（唯一 `ReduceL2`，四目标差异集合为空），结果 `docs/x60_target_capability.json`；`npux/zero.py` 按 `ze_graph_ext.h` append-only DDI 布局实现 graph 1.0/1.1/1.2+/1.8+ 自动选档（1.3 表只读 0–14 槽位，走旧 `GraphGetProperties` + `GraphGetArgumentProperties3`；1.1/1.0 再回退 argprops2/argprops；`GraphInitialize` 仅 `initStageRequired==2` 必需），新增 `ZeroAbiError` 与 `Runtime.abi_report()`、设备枚举/目标匹配；`NpuBackend.supports()` 接入分目标能力表；`bench/b390_runtime_smoke.py` 输出 ABI 报告并按 `ddi_max_slot` 安全读槽，`dist\b390_smoke_kit.zip` 已重建并在 3720 本机自检 PASS；**B390（5010）实机回传 PASS**（该机驱动实际暴露 graph 1.1–1.8 / 版本 1.18、22 槽齐全，走 graph-1.8+，relu/mlp maxabs=0 / cos=1.0；此前 N01 记录的 1.3 回退路径保留但本机未触发，原始输出 `docs/b390_smoke_out_2026-12-20.txt`）；新增 `tests/test_xpu_x60_multi_target_abi.py` **24 passed**（含 1.3/1.1/1.0 回调模拟与真机 Add 小图）；全量 pytest **898 项收集，897 passed / 1 skipped，exit 0（0 failed）**；报告 `docs/x60_multi_target_abi_2026-12-20.md`。
- **X59 上一阶段** —— 归一化 / 激活 / 数学与量化长尾：激活 `softshrink` / `hardshrink` / `celu` / `relu6`；数学 `erfc` / `exp2` / `log2` / `log10` / `trunc` / `frac` / `sinh` / `cosh` / `asinh` / `atanh` / `atan` / `asin` / `acos` / `erfinv` / `sinc` / `logaddexp` / `hypot` / `atan2`；`linalg_vector_norm` 补 `ord=±inf`（含 `F.normalize(p=inf)`）；QAT 伪量化 `fake_quantize_per_tensor_affine`（标量 + tensor_qparams）与 `fake_quantize_per_channel_affine`（buffer/内联常量）；新增 `_emit_sat01` / `_emit_sign_clip` 避免 f16 溢出，`atan2` 规避 vpux 负分母 Divide 异常；注册表 472→**521 键**（+49）；`tests/test_xpu_x59_norm_activation_quant.py` **28 passed**（全部单段全 NPU 0 回退），更新旧负向/回退样例 4 个文件；全量 pytest **874 项收集，873 passed / 1 skipped，exit 0（0 failed）**；报告 `docs/x59_norm_activation_quant_2026-12-20.md`。
- **X58 上一阶段** —— 注意力 / Transformer 长尾：SDPA 抽公共 `_build_sdpa`；真 GQA（`enable_gqa=True` 且 kv head 整除 q head）按 `repeat_interleave` 语义 Gather 重复 k/v 头；保留单 kv 头自动广播（Falcon MQA/ALiBi，不传 `enable_gqa`）；3D `(B,L,E)` 支持 `(L,S)` / `(B,L,S)` / bool 位置 mask；矩形 causal 左上对齐；新增 CPU flash attention 变体 lowering（仅主输出 0，logsumexp 显式回退）；einsum 支持 `...` 省略号展开、右对齐广播与单边省略号；新增 `embedding_bag` lowering（sum/mean/max、padding_idx、空袋/全 padding、include_last_offset、per_sample_weights、常量/运行期 offsets、N==0，辅助输出 1/2/3 显式回退）；`torch_export` 多输出吸收纳入 `embedding_bag*` 与 `flash_attention_for_cpu*` 并在回退时物化原 tuple；注册表 467→472 键（新增 5 键）；`tests/test_xpu_x58_attention_longtail.py` 34 passed，X7/X11/X18/X49/X56/X57 回归 160 passed，X23 Falcon 复测通过；全量 pytest 846 项收集，845 passed / 1 skipped；报告 `docs/x58_attention_longtail_2026-12-20.md`。
- **X57 上一阶段** —— 非零/唯一/动态输出形态的静态化与回退诊断：注册表 448→**467 键**（新增 `histc.default`/`histc`、`repeat_interleave.Tensor` 与 16 个动态输出诊断 stub 键）；`histc` 显式 min/max 用「分箱号 + one-hot + ReduceSum」全 NPU 下沉（覆盖 Aria MoE 的 `topk→flatten→float32→histc` 统计链），默认 `min==max==0` 自动量程保留显式回退；`repeat_interleave` 编译期常量 repeats（字面量 lifted 常量/buffer/标量张量/dim=None/output_size）用 `_const_eval_torch` 求值并覆盖 `_Builder` 静态输出 shape，展开成 Gather，绕开 torch.export 未绑定符号 `u0`；`nonzero`/`masked_select`/`unique`/`bincount` 与运行时 repeats 通过 `LoweringDynamicOutput` 给 `dynamic_output_shape` 前缀诊断，`TorchExportPlan.dynamic_output_fallbacks` 与 `summary()` 可查，`unique` 的 getitem 同步传播；`tests/test_xpu_x57_dynamic_output.py` **22 passed**（histc/repeat_interleave 全 NPU 精确对拍 + 动态诊断断言），相关回归 82 passed；全量 pytest **812 项收集，exit 0（1 skipped，0 failed）**；报告 `docs/x57_dynamic_output_2026-12-20.md`。
- **X56 上一阶段** —— 卷积 / 池化长尾：注册表 446→448 键（新增 `conv3d.padding`、`conv1d.padding` 重载键）；`conv3d` 支持 `padding="same"`（含偶有效核非对称补齐，与 groups/dilation 组合）；`conv2d` 支持 `padding="same"` / `"valid"`（原生 `Conv.group` 已验证 groups/depthwise）；`conv1d` 支持字符串 padding、任意 dilation 与分组/深度卷积组合；`conv_transpose2d` 支持 `groups>1`、`dilation>1` 及两者组合（按组 Slice+group=1 ConvTranspose+Concat，dilation 核零插值）；`max_pool1d/2d` 支持 `dilation>1`（显式 Pad + 逐 tap Gather + Max，含 ceil/不对称 padding）；`tests/test_xpu_x56_conv_pool_longtail.py` 23 passed（全部单段全 NPU 0 回退），X51/X52/X54 回归 43 passed，X43/X46/X47 回归 30 passed；全量 pytest 790 项收集，exit 0（1 skipped，0 failed）；报告 `docs/x56_conv_pool_longtail_2026-12-20.md`。
- **X55 上一阶段** —— 索引 / scatter 长尾 + 真实 MoE 整层回归：新增 `index_fill`（4 键）、`index_copy`（2 键）、`take`（2 键）、`scatter_reduce`（`sum/mean/amax/amin/prod` + `include_self`，4 键），注册表 434→**446 键**；`scatter_add` 源维上限 64→256（64 一块累加）；`index_put` 多索引 values 支持 trailing 维右对齐广播；`masked_scatter` 改 256 一块前缀和 + 块间偏移，支持任意静态 N；`tests/test_xpu_x55_index_longtail.py` **23 passed**（全部单段全 NPU 0 回退），X53+X55 38 passed，`test_xpu_x29/x30/x31_moe_sparse.py` 回归 **33 passed**（含 23 个真实 HF MoE 架构整层端到端）；全量 pytest **767 项收集，exit 0（1 skipped，0 failed）**；报告 `docs/x55_index_longtail_2026-12-20.md`。
- **X54 上一阶段** —— 分组卷积 / 转置卷积与 MaxPool3d 膨胀：`Conv3d groups>1` 直接把 `group` 透传给按时间核拆出的 2D Conv（整块 patch MatMul 快路径仍仅 groups=1）；`ConvTranspose1d` 支持 `groups>1 + dilation>1`（按组单轴 Slice + 每组 group=1 ConvTranspose + Concat，dilation 用核零插值展开为有效核宽）；`ConvTranspose3d groups>1` 权重按组重排 `[g,Cout/g,Cin/g,...] → [Cout,Cin/g,...]` 再翻转空间核走分组 2D Conv；`MaxPool3d` 支持任意三轴 dilation（时间轴核位置索引 `ki*dd+t*sd`，空间轴非 1 时按 tap 常量 Gather 采样再 Max，修复嵌套带步 Slice 的 `Max striding levels exceeded`）；注册表保持 434 键；`tests/test_xpu_x54_group_dilation.py` **13 passed**（全部单段全 NPU 0 回退），X51/X52 回归 30 passed；全量 pytest **744 项收集，exit 0（1 skipped，0 failed）**；报告 `docs/x54_group_dilation_2026-12-19.md`。
- **X53 上一阶段** —— 长尾索引 / scatter 4 类通用 lowering（`index_add` / `scatter_add` / `index_put` / `masked_scatter`，含 in-place 别名共 8 键）；`index_add` 与 `index_put(accumulate=True)` 用数值 one-hot 矩阵 `W[N,K] @ src[K,R]` 一次 MatMul 求任意静态 K 的重复索引求和；`scatter_add` 逐源切片 one-hot 累加（源维 ≤ 64）；`index_put` 覆盖写/多索引逐项多维掩码（K ≤ 64）；`masked_scatter` 展平后前缀和 + `Gather`（N ≤ 1024，且 `_MASK_USERS` 纳入 `masked_scatter` 使上游比较节点数值掩码化）；注册表 426→**434 键**；`tests/test_xpu_x53_index_scatter.py` **15 passed**（全部 1 段全 NPU 0 回退）；全量 pytest **731 项收集，exit 0（1 skipped，0 failed）**；报告 `docs/x53_index_scatter_2026-12-19.md`；`nonzero` / `unique` 受动态输出 shape 限制仍保留回退。
- **X52 上一阶段** —— 3D 池化（`max_pool3d` / `avg_pool3d` / `adaptive_avg_pool3d`）与 `conv_transpose1d` / `conv_transpose3d` 通用 lowering；3D 池化沿时间核折叠成 2D 池化（avg 支持 ceil_mode/count_include_pad/divisor_override），adaptive 非整除路径改平铺 Gather 规避 5D 多轴 Slice striding 限制；ConvTranspose3d 用零插值 + 翻转核 Conv3D 拆 2D 实现（groups=1，支持 dilation 与 output_padding≤stride-1）；注册表 415→**426 键**；`tests/test_xpu_x52_pool3d_convt.py` **24 passed**；微型 3D U-Net 5 节点 / 81 IR ops，**1 段全 NPU 0 回退**，cos 1.0000000000、maxabs 4.87e-5；全量 pytest **716 项收集，exit 0（1 skipped，0 failed）**；报告 `docs/x52_pool3d_convt_2026-12-19.md`；`conv3d groups>1` 与转置卷积 groups>1 仍待补。
- **X51 上一阶段** —— 通用 Conv3d（按时间核拆 `kD` 个 2D Conv 求和，支持任意 kernel/stride/padding/dilation，`groups=1`；整块 patch 仍走 MatMul 快路径）；VideoMAE 微型（52 节点，输出 `[1,32,32]`，cos 0.99999986、maxabs 2.18e-3、rel 9.42e-4）与 Vivit 微型（71 节点，输出 `[1,33,32]`，cos 0.99999978、maxabs 3.20e-4、rel 8.15e-4）均 **1 段全 NPU 0 回退 0 编译错误**；注册表保持 415 键；`tests/test_xpu_x51_conv3d_video.py` 6 passed；全量 pytest **692 项收集，exit 0（1 skipped，0 failed）**；报告 `docs/x51_conv3d_video_2026-12-19.md`。
- **X50 上一阶段** —— 高频缺口算子补齐：注册表 405→**415 键**；通用 4D `im2col` / `col2im`、`argsort` / `sort`（全长度 TopK）、`scatter_.src`（one-hot 逐源覆盖）、`empty.memory_format`（零张量）；MobileViTV2 微型整模型 **1 段全 NPU 0 回退**（274 节点 / 443 IR ops，cos 0.9999999652，maxabs 6.39e-5，rel 4.20e-4）；ViT-MAE 边界收敛为仅 `rand.default`×1，Reformer LSH 收敛为仅 `randn.default`×2（RNG 无设备 IR 层，保持 CPU 回退）。验收：`tests/test_xpu_x50_gap_ops.py` 18 passed、`docs/x50_gap_ops_2026-12-19.md`；全量 pytest 686 项 0 failed；负向回退样例由 `torch.sort` 改为 `grid_sample`。
- **X49 上一阶段** —— OCR / 文档视觉 **9/9 单段全 NPU 0 回退**（donut_swin、pix2struct_vision、pp_ocrv5_mobile_rec、pp_ocrv5_server_rec、uvdoc、got_ocr2_vision、florence2_vision、glm_ocr_vision、lighton_ocr_vision；cos ≥ 0.9999890、maxabs ≤ 1e-2 或 rel ≤ 7.962e-3、`compile_errors={}`）。新增 `prelu`、`upsample_linear1d`、`outer`、`conv3d` 整块 patch lowering、`sdpa` `enable_gqa=True` 放行、常量广播 Add/Sub 修复；注册表 396→405 键。验收：`bench/x49_ocr_document_sweep.py` 9/9、`docs/x49_ocr_document_2026-12-19.md`、`tests/test_xpu_x49_ocr_document.py` 15 项；全量 668 passed，`selfcheck --full` ALL GREEN。
- **N00 多目标平台（2026-12-19）**：`npux/targets.py` 支持 3720（MTL/ARL）、4000（Lunar Lake）、5010（Panther Lake）、5020（Wildcat Lake）离线编译与 `compat.check_blob(target=...)` 拦截；`bench/n00_multi_target_compile.py` **4/4 目标 × 2 图通过**（共 8 blob）；`bench/npu_target_probe.py` / `.ps1` 供云实例现场探测；报告 `docs/n00_multi_target_2026-12-19.md`。
- **N01 B390 实机探针回收（2026-12-19）**：朋友 HONOR XWC-P（Arc B390 GPU `0xB080` + AI Boost NPU `0xB03E`，驱动 32.0.100.5540，Win11 26200）探针确认 `0xB03E` 对应目标 5010，当时记录 NPU driver 18 个扩展含 `ZE_extension_graph` 及 `_1_1/_1_2/_1_3`（对照 3720 本机为 graph + 1.1–1.8）。**2026-12-20 更新**：X60 新版冒烟 exe 回传 `RESULT: PASS`，该机当前驱动暴露 graph + 1.1–1.8（版本 1.18，22 槽全 true），走 `graph-1.8+`；relu/mlp maxabs=0、cos=1.0（`docs/b390_smoke_out_2026-12-20.txt`）。报告 `docs/n01_b390_probe_2026-12-19.md`。
- **X48 上一阶段**：torchvision 经典/现代视觉 **21/21 单段全 NPU**（cos ≥ 0.9999990）；`unflatten`/`swapaxes`/`zero` lowering、`adaptive_avg_pool2d` 输出大于输入、活视图 `zero_` 功能化；注册表 389→396。报告 `docs/x48_torchvision_2026-12-19.md`。
- **历史收口**：X1–X6 已完成 PyTorch XPU 生态产品化；G1–G7 与 OpenCL/ONNX 清理已完成（见 `docs/generalization_plan.md`、`docs/cleanup_*_2026-12-18.md`）；原 GPU A–D 队列作废。
- **终局目标（保留）**：用 NPU + GPU 并行跑完一次 SDXL 采样，产出与单 GPU 当前效果一致的 1080×1920 图；精度基座为 NPU bf16 语义（bf16→f16 逐位精确 + 2^k 缩放兜底）与 GPU 原生 bf16 并行。

### 阶段总览（详情见 `docs/roadmap.md` 各 X 阶段报告）

| 阶段 | 主题 | 结果与关键增量 |
|---|---|---|
| X1–X6 | PyTorch XPU 生态产品化 | `TorchExportRunner`（动态分桶/权重零副本/fallback）、`torch.compile(backend="npux")`、ComfyUI 通用节点；CPU/XPU × 四基准 × 静动态 **16/16** 全绿；`pytest tests` 148 passed |
| X7–X16 | 算子与整块覆盖 | 最小集探针 **82/82=100%**、真实用法 **64/64=100%**、整块 **12/12=100%**；bool 数值掩码、SDPA causal/attn_mask、Gather/Cast、常量视图原地写、任意 `adaptive_avg_pool2d`；注册表 148→283 键 |
| X17–X20 | 真实模型与跨架构族 | ResNet18/MobileNetV3-Small/BERT-tiny 3/3、padding mask、token_type/DistilBERT/GPT-2/ViT 4/4；X20 5/6（T5 卡 vpux 编译器 pass，前端 0 回退）；注册表 283→330 键 |
| X21–X31 | Decoder / MoE / MLA | 多轮 decoder 累计 52 个配置（Llama/Qwen/Gemma/GPT-NeoX/Phi/Falcon/BLOOM/MPT/Gemma2/Phi3/Cohere2/OLMo/DeepSeek-V2 等）；MoE 稀疏路由累计 23 架构；注册表 330→345 键 |
| X32–X39 | 线性注意力 / SSM / 更多文本 | GatedDeltaNet（Qwen3-Next/Qwen3.5-MoE）2/2、混合层 5/5、MiniMax/Jamba 6/6、Zamba2 2/2、Mamba2/RWKV/Zamba v1/RecurrentGemma 5/5、SSM 9/9、剩余 dec/enc 16/16、FNet/Chameleon/Gemma3n 3/3；注册表 345→360 键 |
| X40–X43 | Seq2Seq 与遗留/多模态文本 | 遗留编码器 6/6、Seq2Seq+遗留编码器 12/12、遗留文本 19/19、多模态文本 6/6；补齐掩码链浮点化、`im2col`、标量 f64 降级等；注册表 360→378 键 |
| X44–X49 | 视觉 / 音频 / OCR 大规模扫描 | X44 视觉+xLSTM 14/14、X45 视觉骨干 15/15、X46 音频/语音编码器 12/12、X47 视觉基础 12/12、X48 torchvision 21/21、X49 OCR/文档视觉 9/9；注册表 378→405 键 |
| X50 | 高频缺口算子补齐 | 通用 im2col/col2im、sort/argsort（全长 TopK）、scatter_.src、empty；MobileViTV2 微型整模型单段全 NPU；注册表 405→415 键 |
| X51 | 通用 Conv3d + 视频骨干 | 时间核拆 Conv2D 求和（任意 kernel/stride/pad/dilation，groups=1）；VideoMAE / Vivit 微型整模型单段全 NPU 0 回退；全量 692 项 0 failed |
| X52 | 3D 池化 + ConvTranspose1d/3d | max/avg/adaptive_avg_pool3d（ceil/count_include_pad/divisor_override）；ConvTranspose1d 复用原生层、ConvTranspose3d 零插值拆 2D Conv；微型 3D U-Net 单段全 NPU；注册表 426 键，全量 716 项 0 failed |
| X53 | 长尾索引 / scatter | `index_add`（one-hot MatMul 任意 K）、`scatter_add`、`index_put`（覆盖/累加/多索引）、`masked_scatter`（cumsum+Gather）；15 项测试全 1 段全 NPU 0 回退；注册表 434 键，全量 731 项 0 failed |
| X54 | 分组 3D 卷积 / 转置卷积 + 膨胀池化 | `Conv3d groups>1`、`ConvTranspose1d groups>1 + dilation>1`、`ConvTranspose3d groups>1`、`MaxPool3d` 任意三轴 dilation；13 项测试全 1 段全 NPU 0 回退；注册表保持 434 键，全量 744 项 0 failed |
| X55 | 索引 / scatter 长尾 + 真实 MoE 回归 | 新增 `scatter_reduce`（sum/mean/amax/amin/prod）、`index_fill`、`index_copy`、`take`；`scatter_add` 源维 >64 分块、`index_put` 多索引 trailing 广播、`masked_scatter` N>1024 分块；注册表 434→446 键；23 项新测试 + 23 个真实 MoE 整层回归全通过；全量 767 项 0 failed |
| X56 | 卷积 / 池化长尾 | `conv3d/conv2d/conv1d` 字符串 `same` padding（含偶核非对称、分组/膨胀组合）、`conv_transpose2d groups>1/dilation>1`、`max_pool1d/2d dilation>1`；注册表 446→448 键；23 项新测试全 1 段全 NPU 0 回退；全量 790 项 0 failed |
| X57 | 动态输出形态静态化与回退诊断 | `histc` 显式区间分箱下沉（含 Aria 式 `topk→histc` 链）、`repeat_interleave` 编译期常量 repeats 静态推导 shape + Gather；`nonzero/masked_select/unique/bincount` 与运行时 repeats 给 `dynamic_output_shape` 诊断（`plan.dynamic_output_fallbacks` / `summary()`）；注册表 448→467 键；22 项新测试、回归 82 passed；全量 812 项 0 failed |
| X58 | 注意力 / Transformer 长尾 | SDPA 真 GQA（Gather 重复 kv head）、单 kv 头广播（Falcon MQA）、3D mask、矩形 causal、CPU flash 变体（主输出 0）；einsum `...` 省略号/广播；`embedding_bag` sum/mean/max + padding/空袋/psw/offset 变体；注册表 467→472 键；34 项新测试、回归 160 passed + X23 Falcon 复测；全量 846 项 845 passed / 1 skipped |
| X59 | 归一化 / 激活 / 数学与量化长尾 | 激活 `softshrink/hardshrink/celu/relu6`；数学 `erfc/exp2/log2/log10/trunc/frac/双曲/反三角/atan2/erfinv/sinc/logaddexp/hypot`；`linalg_vector_norm ord=±inf`（`F.normalize(p=inf)`）；`fake_quantize_per_tensor_affine`（标量 + tensor_qparams）/`fake_quantize_per_channel_affine`；注册表 472→521 键；28 项新测试全单段全 NPU；全量 874 项 873 passed / 1 skipped |
| X60 | 多目标运行时 ABI 适配与能力表重标定 | 68 探针 × 4 目标编译侧标定 **67/68 ok**（仅 `ReduceL2` 失败，差异为空）；`zero.py` 支持 graph 1.0–1.8+ 自动选档（1.3 走旧 props + argprops3）、`ZeroAbiError`/`abi_report()`；`NpuBackend.supports()` 接入分目标表；B390 冒烟包重建并实机 **PASS**（graph 1.18 / 1.8+，relu/mlp maxabs=0）；24 项新测试；全量 898 项 897 passed / 1 skipped |

## 五、推进队列

1. **持续扩大通用算子与架构覆盖（默认主线）**：继续按架构族扫描真实模型整网（优先尚未覆盖的架构/配置与失败边界），把新的 lowering/IR pass 归入 `npux/frontend/aten_lowering.py`、`npux/ir/` 与通用脚本，保持「单段全 NPU、0 回退、数值对拍 + 测试」门禁。X60 后下一批优先：X61 特殊函数（`lgamma`/`digamma`/`logaddexp2` 等）与 quantized dtype 长尾。
2. **多目标平台实机复核（进行中）**：**5010（B390）已实机验证 PASS**（`docs/b390_smoke_out_2026-12-20.txt`：detected_target=5010、graph 1.18 / 22 槽、relu/mlp maxabs=0 / cos=1.0）；4000（Lunar Lake）与 5020（Wildcat Lake）仍无实机样本，若后续拿到设备按同款免 Python 冒烟各跑一次即可。
3. **不做的事**：不恢复自研 OpenCL GPU 后端、离线 QDQ、ONNX 前端；不为单一模型写专用路径，算子保持通用；不为清理缓存删除月狐娘生图站 `web_queue` 目录。

## 六、参考入口

- 实时支持范围与命令：`README.md`、`docs/usage.md`
- 阶段详录：`docs/roadmap.md`、`docs/architecture.md`、各 `docs/x*_2026-12-*.md`（最新 `docs/x60_multi_target_abi_2026-12-20.md`）
- 用户痛点：`docs/npu_user_painpoints.md`；泛化与清理记录：`docs/generalization_plan.md`、`docs/cleanup_*_2026-12-18.md`、`docs/n00_multi_target_2026-12-19.md`、`docs/n01_b390_probe_2026-12-19.md`
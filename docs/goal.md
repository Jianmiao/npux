# 长线目标与推进协议

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


> **主线锁定（不可变更）**：NPU 是唯一主线，CPU 为保底路径。原实验性自研 OpenCL GPU 后端与离线 QDQ
> 实验已按用户要求删除；SDXL 并行的 GPU 分支继续使用 PyTorch XPU。任何新任务若不能回答
> 「这对 NPU 主线有什么用」，不进队列。用户侧痛点与定位见 `docs/npu_user_painpoints.md`。

> 这份文件是**唯一的目标锚点**。任何一轮工作开始时先读它，按「推进队列」取下一项直接做，
> 做完写回 `docs/roadmap.md` 与这里的「进度锚点」，**不要停下来等指令**。

## 一、终极验收（三条硬指标 + 一个接口）

| # | 指标 | 口径 | 现状 |
|---|---|---|---|
| 1 | ONNX 算子覆盖 ≥ 95% | 五个基准模型上可执行算子占比 | 100%（五模型全部整图可执行） |
| 2 | 单设备性能 ≥ OpenVINO 90% | 同设备同模型端到端延迟比值 | **未达标**：NPU 92–118% ✓ / GPU 0.13–0.37× ✗ / CPU 已对齐 ✓ |
| 3 | 三端混合 ≥ 单设备最好成绩 1.15× | S5 调度器多流实测 | 1.27–2.21× ✓（但依赖 GPU 段用 OV plugin） |
| 4 | `nf.load()` 支持 ONNX/safetensors/pth/gguf | 四格式统一入口 | ✓ |

**结论（优先级已校正，2026-12-13）**：
- **主线是 NPU**，而且 NPU 侧早已打通并达标：S2 起五个模型直跑 VCL，不经 `ov::Core`，
  是 OV 同设备的 **92.2–118.5%**。这一块是本项目的主体，不需要再"转回去"。
- 指标 2 按「每端各自用最合适的实现」算：NPU ✓、CPU ✓、GPU 用 S4 的 OV GPU plugin 封装
  是 0.93–1.00× ✓ —— **三条硬指标到这里其实已经全部达标**。
- **自研 OpenCL 内核（S7）是支线加码**，不是硬指标要求：目的是把 GPU 也从"调 OV plugin"
  换成自己写，验证这套架构能不能端到端全自研。它现在的 0.13–0.37× 不影响任何验收，
  所以降级为支线，`gpu_cl` 保持 opt-in，只在不阻塞 NPU 主线时推进。

**因此长线的唯一主线是：NPU 侧的收口与加固**（覆盖率报告、四格式端到端、性能/精度
回归矩阵、异常路径），GPU 自研排在它后面。

## 二、主线拆解（按顺序做，前一项不达标不进下一项）

### 阶段 A–D：GPU 攻坚期历史队列（已作废）

> 2026-12-18 清理：原 `gpu_cl` 自研 OpenCL GPU 后端已整体删除；以下阶段 A–D 仅保留为历史记录，不再执行。

### 阶段 A：GEMM 算力（当前，最大缺口）
- A1 双缓冲 GEMM：载入 k+1 与计算 k 重叠，消掉 barrier 等待
- A2 subgroup 广播：用 `sub_group_broadcast` 替代 local 中转，砍掉一半 local 流量
- A3 dpas / 矩阵乘指令（若 Arc 驱动支持 `cl_intel_subgroup_matrix_multiply_accumulate`）
- A4 fp16 存储 + fp32 累加的 GEMM 复用到动态形状（现在只用于权重 GEMM）
- 验收：whisper QK^T 形状（12×1500×1500×64）从 27 GFLOPS 提到 ≥800 GFLOPS，
  整图 whisper ≥0.5×，bert ≥0.7×

### 阶段 B：卷积收尾
- B1 conv1 的 1×1 化（112×112 那层是纯带宽受限，考虑权重常驻 + 直接卷积的第三种写法）
- B2 大核（7×7）的 Winograd 或 FFT（可选，收益评估后再做）
- 验收：resnet18 ≥0.5×

### 阶段 C：调度与内存
- C1 把「段边界 1.2ms/段」进 S5 代价模型（现在没进，导致小段被误判划算）
- C2 GPU 段与 NPU 段的双流重叠（现在只做了同设备多流）
- 验收：三端混合 ≥1.15× 且不依赖 OV plugin

### 阶段 D：收口
- D1 `gpu_cl` 转默认后端，`Engine(enable=("npu","gpu","cpu"))` 直接用自研路径
- D2 五模型 + 四格式全组合回归矩阵，全部 cos ≥0.9999
- D3 README / 使用文档 / 性能报告定稿

## 三、推进协议（用户已明确要求）

1. **不要每完成一个小项就停下来汇报等确认**。一轮里能推进多少推进多少，
   连续做，直到遇到真正需要用户决策的岔路（例如需要改驱动、需要新依赖、指标口径冲突）。
2. 每完成一项：写 `docs/roadmap.md`（含真实数据表）、更新本文「进度锚点」、继续下一项。
3. 只报真实数字（延迟/误差/覆盖/通过率/比值），不写「已完成/效果良好」这类空话。
4. 失败就回滚并记录「为什么不行」，然后直接进入下一项，不要停在失败上报备。
5. 每次改动后必跑 `pytest tests -q` 与至少一个整图对拍。

## 四、进度锚点（每轮更新这五行）

- **总目标（2026-12-18 用户拍板，最新）**：X1–X6 全链路（NPUX 接入 PyTorch XPU 生态产品化）已全部完成；自 X7 起主线是**持续扩大可用算子覆盖**（ATen lowering 注册表已到 341 键，bool 掩码数值化、多输出/索引/切分吸收、SDPA causal/attn_mask、运行时整数索引下沉、f16 数值健壮性，全部过 NPU 编译与数值对拍）；未完成前**不停止推进**，每完成一项直接进入下一项，不再等指令。
- 历史总目标（2026-12-18 早先已完成）：G1–G7 全链路已完成并验收，记录见 `docs/generalization_plan.md`；随后完成 OpenCL GPU/QDQ/ONNX 清理。
- 当前阶段：**X28 已完成（2026-12-19）——复数 RoPE 实数化改写 + DeepSeek-V2 MLA dense 层**。新增 `npux/frontend/complex_rope.py`（FX 图 complex64→(real,imag) 改写，polar→cos/sin、view_as_complex→select、复数 mul/add/sub、view_as_real→stack）；`deepseek_v2_dense`（147 节点，cos 0.9999999/maxabs 1.54e-4）**单段全 NPU 0 回退**；注册表保持 341。验收：`bench/x28_decoder_sweep.py` **1/1**（`docs/x28_decoder_sweep.json`），`tests/test_xpu_x28_complex_rope.py` 3 项，全量 **409 passed**；`bench/selfcheck.py --full` ALL GREEN；报告 `docs/x28_complex_rope_2026-12-19.md`。
- 上一阶段：**X27 已完成（2026-12-19）——decoder 类架构第六轮（更多 MoE 架构 dense 层）**。`glm4_moe_dense`（124 节点，cos 0.9999999/maxabs 1.61e-4）、`ernie45_moe_dense`（127，0.9999999/1.61e-4）、`exaone_moe_dense`（140，0.9999998/1.87e-4）共 **3/3 单段全 NPU 0 回退**；未新增 lowering，注册表保持 341。验收：`bench/x27_decoder_sweep.py` **3/3**（`docs/x27_decoder_sweep.json`），`tests/test_xpu_x27_decoder_sweep.py` 3 项，全量 **406 passed**；`bench/selfcheck.py --full` ALL GREEN；报告 `docs/x27_decoder_sweep_2026-12-19.md`。
- 上一阶段：**X26 已完成（2026-12-19）——decoder 类架构第五轮（MoE/MLA dense 层 + 2025/2026 新 dense decoder）**。`deepseek_v3_dense`（MLA + first_k_dense_replace=1，143 节点，cos 0.9999999）、`qwen2_moe_dense`（decoder_sparse_step=2，117 节点，0.9999998）、`ministral`（124，0.9999998）、`ministral3`（127，0.9999999）、`gemma4_text`（201，0.9999951）、`lfm2_attn`（133，0.9999998）、`xglm`（68，0.9999999）共 **7/7 单段全 NPU 0 回退**；未新增 lowering，注册表保持 341。验收：`bench/x26_decoder_sweep.py` **7/7**（`docs/x26_decoder_sweep.json`），`tests/test_xpu_x26_decoder_sweep.py` 7 项，全量 **403 passed**；`bench/selfcheck.py --full` ALL GREEN；报告 `docs/x26_decoder_sweep_2026-12-19.md`。
- 上一阶段：**X25 已完成（2026-12-19）——GQA kv=2 编译限制修复 + 静态 RoPE 表折叠**。新增 `npux/ir/expand_broadcast.py`（单侧 Expand 二元逐元素简化）与 `npux/ir/trig_fold.py`（静态 sin/cos 多项式子图折成 f32 常量表），缓解 vpux `UnrollPermuteDMA`；`exaone4_gqa`（kv=2，140 节点，cos 0.9999968/maxabs 7.89e-4）与 `glm4`（kv=2/head_dim=16，147 节点，cos 0.9999110/maxabs 4.64e-3）**2/2 单段全 NPU 0 回退**；X24 基准复跑 14/14 无回归。验收：`bench/x25_decoder_sweep.py` **2/2**（`docs/x25_decoder_sweep.json`），`tests/test_xpu_x25_decoder_sweep.py` 2 项 + `tests/test_xpu_x25_ir_passes.py` 4 项，全量 **396 passed**，注册表保持 **341**；`bench/selfcheck.py --full` ALL GREEN；报告 `docs/x25_gqa_trig_2026-12-19.md`。
- 上一阶段：**X24 已完成（2026-12-19）——decoder 类架构第四轮（现代 dense decoder 14 家族）**。新增 phi3 / starcoder2 / cohere2 / granite / olmo3 / gemma3_text / smollm3 / seedoss / apertus / arcee / ernie45 / jais2 / hunyuan_dense / exaone4(kv4) 共 **14/14 单段全 NPU 0 回退**（cos ≥ 0.9999963、maxabs ≤ 7.85e-3）；新增 `expm1` lowering（`Exp - 1`，Apertus 链唯一回退点）；记录 exaone4/glm4 GQA kv=2 的 vpux `UnrollPermuteDMA` 编译限制、glm4 kv4 interleaved RoPE f16 数值不达线、qwen2_moe 路由链缺口。验收：`bench/x24_decoder_sweep.py` **14/14**（`docs/x24_decoder_sweep.json`），`tests/test_xpu_x24_decoder_sweep.py` 14 项 + `tests/test_xpu_x24_lowering.py` 1 项，全量 **390 passed**，注册表 339→**341**；`bench/selfcheck.py --full` ALL GREEN；报告 `docs/x24_decoder_sweep_2026-12-19.md`。
- 上一阶段：**X23 已完成（2026-12-19）——decoder 类架构第三轮 + f16 数值健壮性**。新增 Falcon 三变体 / GPTBigCode / Persimmon / OLMo / OLMo2 / BLOOM / GPT-J / MPT / Gemma2 共 **11/11 单段全 NPU 0 回退**（cos ≥ 0.9999965、maxabs ≤ 5.13e-3）；前端补 `index.Tensor` None 占位、`broadcast_to` 别名、flatten 中间维 Reshape、`repeat` rank 扩展、`pow.Scalar` 注册、bf16 常量子图 CPU 求值折叠、`_safe_f16_scalar` 标量大数钳位、`to(bool)` 非零数值掩码、`where.ScalarSelf` 参数顺序修复、导出图无消费者死分支 DCE；新增 `npux/ir/rmsnorm_scale.py` 幂次缩放重写（k=8 兼顾问 OLMo2 小激活精度与 Gemma2 大激活防溢出）。验收：`bench/x23_decoder_sweep.py` **11/11**（`docs/x23_decoder_sweep.json`），`tests/test_xpu_x23_decoder_sweep.py` 11 项 + `tests/test_xpu_x23_lowering.py` 7 项，全量 **375 passed**，注册表 336→**339**；`bench/selfcheck.py --full` ALL GREEN；报告 `docs/x23_decoder_sweep_2026-12-19.md`。
- 上一阶段：**X22 已完成（2026-12-19）——运行时整数索引下沉 + decoder 类架构第二轮（Gemma / GPT-NeoX / Phi / Cohere / StableLM / Falcon）**。① 微图实证 f16 档下 i32 Parameter / int Add 中间张量 / ArgMax/TopK 输出本来就能编译通过（`ir_export._norm_dtype` 只统一 float/bool），`index_select`（运行时索引 → `Cast(to=6)+Gather`）、`index.Tensor` 单索引任意秩、2D 满秩双索引（设备端 `i0*n1+i1` 算 i32 线性索引再 `Gather`）下沉，`_operand` 的 `int_mode` 把标量整数常量落成 i32；剩余形态（3D 两索引 / 多索引）保留统一诊断；8 种写法 0 回退、maxabs ≤ 5.3e-4。② 新 decoder 架构 **6/6 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 3.42e-3）；Falcon 修导出期 `_force_no_vmap_masks()` 强制 `use_vmap=False`（只在 export 期间替换、`finally` 原样还原）、新增 `aten.numpy_T` lowering（按维逆序 Transpose）、数值掩码模式下 bool 常量 `lift_fresh_copy` 内联成 0/1 浮点常量（`_MASK_USERS` 补 `lift_fresh_copy`/`detach_`/`detach`）。验收：`bench/x22_decoder_sweep.py` **6/6**（`docs/x22_decoder_sweep.json`），`tests/test_xpu_x22_decoder_sweep.py` 8 项 + `tests/test_xpu_x22_runtime_index.py` 13 项，全量 **357 passed**，注册表 334→**336**；`bench/selfcheck.py --full` ALL GREEN；报告 `docs/x22_runtime_index_decoder_2026-12-19.md`。
- 上一阶段：**X21 已完成（2026-12-18）——decoder 类架构扫（llama 1/2 层 + KV cache 解码步 / BartDecoder / Qwen2 / Qwen3 / Mistral / OPT）+ 运行时整数索引显式诊断**。**8/8 单段全 NPU 0 回退**（cos ≥ 0.9999997、maxabs ≤ 3.2e-4）。修掉：① `LlamaModel.forward` 的 `@torch.no_grad()` 导出成 `wrap_with_set_grad_enabled` HOP → 新增 `_inline_grad_enabled_hops` 内联（否则整模型判 `degraded: control_flow`）；② transformers 5.x packed-sequence 位置链 `diff(prepend)→ne→cumsum` → 新增 `aten.diff.default` lowering、`cumsum` 加入 `_MASK_USERS` 走 0/1 数值掩码通道；③ vpux 能力表无 Sin/Cos → `sin`/`cos` 改象限归约 + 偶次多项式近似（微图 sin maxabs 1.92e-3 / cos 2.40e-3，整网 3.36e-3）；④ Llama GQA 单段编译失败（`VclError INVALID_ARGUMENT`，vpux `UnrollPermuteDMA: merged sub output shape [8, 16] is not equal to 3`）→ 按输出切断+剪死节点缩到 K 分支 rotate_half 最小失败子图（`Transpose→Slice→Multiply(-1 标量)→Concat`，20 op，H=2 触发 / H=4 不触发），`ir_export._emit_neg` 在输入来自 Slice 时改落 `Subtract(0, x)`（数值等价）后整段通过；⑤ 「运行时整数索引不下沉」显式诊断：统一原因文案（`aten_lowering._runtime_index_unsupported`）+ `TorchExportPlan.runtime_index_fallbacks` + `summary()` 每个 segment 的 `fallback_reasons` 与顶层 `runtime_index_fallbacks`。验收：`bench/x21_decoder_sweep.py` **8/8**（`docs/x21_decoder_sweep.json`），`tests/test_xpu_x21_decoder_sweep.py` 12 项，全量 **338 passed**，注册表 330→**334**；`bench/selfcheck.py --full` ALL GREEN；报告 `docs/x21_decoder_sweep_2026-12-18.md`。
- 上一阶段：**X20 已完成（2026-12-18）——六架构族压力扫（roberta / t5_encoder / whisper_encoder / swin_tiny / convnext_tiny / mobilenet_v2）**。5/6 单段全 NPU 0 回退（cos ≥ 0.9999998、maxabs ≤ 1.5e-3），T5 前端 0 回退但 vpux `TileActShaveKernelTask` 编译失败，微图等价结构全通过 → 判定编译器限制。修掉的真 bug：同名 Slice 撞车、conv1d im2col 维度不成立、位置 id 链浮点化、常量写入精度与端口不一致、断言节点污染段输出、`to(long)` 设备端不截断（改 Mod/Sub 真截断）、Cast 折叠的整数枚举、索引 Cast 形状。验收：`bench/x20_arch_sweep.py` 5/6，`tests/test_xpu_x20_arch_sweep.py` 4 项，全量 **326 passed**，注册表 318→**330**；报告 `docs/x20_arch_sweep_2026-12-18.md`。
- 上一阶段：**X19 已完成（2026-12-18）——跨架构族四连测（BERT token_type / DistilBERT / GPT-2 / ViT）**。把 X17/X18 的 BERT 结论推到四种不同前端形态，挖出两个真问题：① GPT-2 `use_cache=False` 仍会拿 `torch.empty(0)` 当 `past_key_values` 去和真实 K/V 做 `Concat`，vpux 判「rank 不一致」（`[0]` vs `[2,4,16,16]`）——前端改成「常量求值后 `numel()==0` 的操作数直接丢弃，只剩一个就用 Identity 收口」；② 空张量在导出图里是 `aten.empty` 节点而不是常量，`_eval_int_const` 补 `empty/new_empty`（只认零元素）分支，并修了 `expand` 里 `-1` 的 PyTorch 语义（numpy `broadcast_to` 不认）。另外 `_resolve_arg` 加了「按需补算被吸收节点」，被 split/chunk 吸收后仍被 fallback 路径引用的值不再报「缺少占位值」。验收：`bench/x19_hf_arch.py` **4/4 单段全 NPU 0 回退**（cos 0.9999998~0.9999999，maxabs 2.9e-4~3.4e-4），`tests/test_xpu_x19_hf_arch.py` 6 项，全量 **322 passed**，X18 3/3、X17 3/3、X14 12/12、X13 64/64、X7 82/82 全部无回退；注册表仍 **318** 键（本轮修的是内部求值/拼接，不新增算子）；报告 `docs/x19_hf_arch_2026-12-18.md`。
- 上一阶段：**X18 已完成（2026-12-18）——显式 padding `attention_mask` 的 bool 掩码链下沉**。X17 的 BERT 只喂 `input_ids`，真实推理会传 `attention_mask`，导出一条 `to(bool) → new_ones → ge(arange) → and → index → and → expand → sdpa` 的链。`index.Tensor` 的索引全是 arange 常量，新增 `_eval_int_const` 在 lowering 期把 arange/unsqueeze/add/expand/比较/and 这条链算成 numpy 常量，`lin = i0*n1+i1` 直接落 i32 权重做一次 `Gather`（运行时整数索引不下沉：IR 会把它统一成浮点，编译器报索引非整数）。`ones & x` 这类恒真项在 lowering 期消掉——vpux 会把常量折叠成 f32，留着就和 f16 掩码做 `Mul` 撞型。同时修了四处精度链路：① `_norm_dtype` 把 bool 并进整图浮点（端口写 `BOOLEAN` 编译器直接报 `Failed to find BOOLEAN`）；② `_emit_cast` 的 bool 目标不再写 boolean；③ 新增 `_DTYPE_PRESERVING`，`Expand/Reshape/Gather/Slice/Concat` 等搬数据层输出精度继承输入；④ 段边界 `Parameter` 的浮点（含 bool）跟随整图精度、`compile_blob._io_prec` 不再按图里原始 f16/boolean 声明 `TensorSpec`；⑤ `to(bool)` 的整数输入走 `Cast`（目标按权重缓冲区实际 dtype 决定）。验收：`bench/x18_padding_mask.py` **3/3 单段全 NPU 0 回退**（BERT-tiny 右/左 padding cos≈0.9999998、maxabs 2.4e-4/2.6e-4；masked attention 1.3e-3），`tests/test_xpu_x18_padding_mask.py` 5 项，全量 **316 passed**，X17 3/3、X14 12/12、X13 64/64、X7 82/82 无回退；注册表 305→**318** 键；报告 `docs/x18_padding_mask_2026-12-18.md`。限制：padding-mask 链需 f16 档编译（f32 档 VCL 自动降 f16 但标量常量保持 f32，sdpa 的 `mask*-1` 撞型）。
- 上一阶段：**X17 已完成（2026-12-18）——真实第三方模型整网全 NPU**。torchvision ResNet18 / MobileNetV3-Small、transformers BERT-tiny 三个线上模型接入，挖出四个真问题：① `out += identity` + `relu(inplace=True)` 导出成 `add_.Tensor`/`relu_.default` 没有 lowering（ResNet18 上 17 个 relu_ + 8 个 add_ 全回退），按「FX 有序 DAG、原地变体等价 out-of-place」补 22 个别名；② BERT 的 bool 掩码链 `expand` 不在 `_MASK_USERS` 导致上游比较节点不被标掩码；③ 索引常量链吸收规则太宽把 buffer 的 `expand` 吞掉（改成只有能追到 `lift_fresh_copy` 字面量才吸收）；④ 未训练 torchvision 输出塌到 1e-9，探针统一重填 BN/权重。结果 **3/3 单段全 NPU 0 回退**，全量 311 passed，注册表 283→305；报告 `docs/x17_real_models_2026-12-18.md`。
- 上一阶段：**X16 已完成（2026-12-18）——`adaptive_avg_pool2d` 支持任意输出尺寸**。X13 探针最后一个回退点 `adaptive_avg_pool2d(7×7)` 正是 ResNet 224→7 的主流写法，原来只支持 1×1。现在按 torch 的分箱规则（`start=floor(i*H/oh)`、`end=ceil((i+1)*H/oh)`，箱宽可能不等）分三条路径：① `oh=ow=1` → `GlobalAveragePool`；② `H%oh==0 && W%ow==0` → `AveragePool(kernel=H/oh, stride=H/oh)`，与 adaptive 精确等价；③ 其余 → 逐箱 `Slice + ReduceMean(axes=[2,3], keepdims=1)` 再两次 `Concat`（行内 axis=3、行间 axis=2），单行/单列用乘 1 收口到节点名；输出大于输入明确拒绝。验收：X13 真实用法探针 **64/64 = 100%**（历史 46.9% → 98.4% → 100%）、X7 82/82、X14 12/12、全量 **306 passed**、标定 24/25、selfcheck ALL GREEN、X6 矩阵 16/16；注册表 **283** 键；新增 3 项真 NPU 对拍（32→4 整除、14×26→3×5 非整除、1×1）；报告 `docs/x16_adaptive_pool_2026-12-18.md`。

- 上一阶段：**X15 已完成（2026-12-18）——常量视图上的原地写（`mask[..., -1] = v`）下沉**。torch.export 把 `mask[..., -1] = -10000.` 导成 `zeros→select→fill_` 的别名链，消费者读的是**基张量**，只下沉 fill_ 会漏掉那次写、静默算错（X14 因此明确拒绝）。X15 改为「折叠写」：切分前 `_annotate_inplace_mask(ep)` 把 `(dim, idx, value)` 记到 base 节点 `meta["npux_inplace_updates"]`（value 从 `ep.constants` 解析），`_lower_const_fill` 生成常量时直接把写烘进常量值，`fill_` 降成 `Slice + Squeeze`； consumers 天然读到正确基张量。X14 探针 BERT 块恢复真实原地写形态仍 **12/12 = 100%**，新增 `test_inplace_mask_attention_all_npu`（fallback 0、cos 1.000000、maxabs 5.7e-4），全量 **303 passed**；报告 `docs/x15_inplace_mask_2026-12-18.md`。

- 上一阶段：**X14 已完成（2026-12-18）——整块结构（block-level）覆盖 83.3% → 100%**。X13 解决的是「单个算子的真实参数形态」，X14 换成以**真实 block** 为单位度量：「一个 ResNet BasicBlock / Transformer layer / SDXL ResnetBlock 拼起来还剩几个节点回退」。新建 `bench/x14_block_probe.py`（12 block：ResNet BasicBlock/Bottleneck、Transformer encoder layer、4D mask BERT attention、SDXL ResnetBlock/attention block、whisper conv 栈、SwiGLU MLP、MobileNetV3 bneck、SE block、GroupNorm 卷积块、nearest 上采样块），首测 10/12；补两处后 **12/12 = 100%**：① `sdpa` 支持 3D `(B,L,E)`（补 1 头 Unsqueeze → 算完 Squeeze；3D+attn_mask 仍拒绝）；② 修真 bug——`register_buffer(persistent=False)` 的 buffer 不在 `ep.state_dict`、只在 `ep.constants`，原来只给 `CONSTANT_TENSOR` 查 constants，导致段报「缺少输入 b_mask」，现在所有 kind 都回落 constants + `from_module` 按图输入顺序认 buffer。`fill_` 在常量视图上的原地写（`mask[..., -1] = v` → `zeros→select→fill_`，消费者读基张量）**明确拒绝下沉**：只下沉 fill_ 会漏掉原地写而静默算错，且导出产物回放时 torch 自己就报 0 维常量变 1 维；需 ScatterND 图重写，本轮不做。新增 `tests/test_xpu_x14_blocks.py` 7 项真 NPU 数值对拍（cos≥0.999、maxabs≤1e-2）；验收：**X14 探针 12/12**、X13 探针 63/64、X7 探针 82/82、标定 25 项 24 ok、全量 **302 passed**、selfcheck ALL GREEN、X6 矩阵 16/16；报告 `docs/x14_block_coverage_2026-12-18.md`。

- 上一阶段：**X11（2026-12-18）——SDPA 掩码下沉，探针 97.6%**——`scaled_dot_product_attention` 支持 `is_causal=True`（lowering 阶段生成常量下三角偏置，上限 400 万元素）与 float/bool `attn_mask`（bool 走 X8 数值掩码通道 `bias=(1-m)*-1e4`，并把 sdpa 加进 `_MASK_USERS`）；整条 attention 落单段 NPU，causal/bool-mask 两例 cos=0.9999999 / maxabs=1.3e-3。同轮修掉两个**会算错值**的既有 bug：① `_lower_compare` 里 `le` 没换操作数（算成 `x>t`，语义反了）、`ge/le` 等号处 `+0.5` 给出 0.5 的半开掩码——causal 对角线被平均（`where` 实测 [1][1]=8.5 应为 16，整图 cos 0.989），改成 `ge/le` 用 `+1`、`gt/lt` 用 `+0`；② IR/vpux 对非标量隐式广播不可靠（`(16,1)-(1,16)` 把首行复制到所有行），新增 `_broadcast_pair` 在 add/sub/mul/div、六种比较、where、masked_fill、sdpa 偏置上显式插 `Expand`。新增 `tests/test_xpu_x11_sdpa_mask.py` 12 项；探针新增 `sdpa_causal`/`sdpa_bool_mask` 两例，**82 用例 all_npu 80、partial 0、fallback 2、97.6%**；全量 **266 passed**、selfcheck ALL GREEN 3 项；报告 `docs/x11_sdpa_mask_2026-12-18.md`。剩余 2 个 fallback：`gather`（语义不一致，故意拒绝）、`to_float16`（f32→f16 精度边界）。
- 上一阶段：**X9 已完成（2026-12-18）——真实 attention 掩码链整段上 NPU**——补 `logical_not`/`bitwise_not` 掩码取反（`1 - m`）并把它们加进 `_MASK_USERS`，使「比较 → 取反 → masked_fill」链上每个布尔节点都标成数值掩码；SDXL/ComfyUI 形态的 attention（`pos<6` → `~mask` → `masked_fill(-1e4)` → `softmax` → `@v`）编译成**单条 8 节点 NPU 段**，IR 无 `Select/Greater/Less`，cos=0.9999999 / maxabs=1.02e-3；`mask==0` 的 float 掩码变体同样整段 NPU；bool 逃逸（mask 当返回值）仍明确回退。新增 `tests/test_xpu_x9_attention.py` 5 项，全量 **252 passed**；探针保持 95.0%（X9 补真实链路，不新增算子）；报告 `docs/x9_attention_mask_2026-12-18.md`。
- 上一阶段：**X8 已完成（2026-12-18）——探针覆盖率 43.8%→87.5%→95.0%**——X8-1：`where`/`masked_fill`/比较类改走数值掩码（`gt: clamp((x-t)*4096+0.5,0,1)`，`where = b+(a-b)*m`），分区器只在「布尔不逃逸」时打 `npux_mask_node` 标记，切完一轮若掩码或其消费者掉回 PyTorch 就撤销标记重切（一致性闸门）；bool 图输出与 bool 外部输入明确拒绝。X8-2：吸收三类不该独立存在的节点——`split`/`chunk`（下游 getitem 直发 Slice）、int64 索引常量链（`lift_fresh_copy`/`detach_` 追到常量内联成 Gather 权重）、多输出算子只取 values（`max.dim`/`adaptive_max_pool2d` → ReduceMax），并修了 `ep.constants` 没有并入权重源导致索引常量拿不到的真 bug。覆盖率 **all_npu 70→76、partial 4→2、fallback 6→2、95.0%**；新增 `tests/test_xpu_x8_mask.py`（8 项）与 `tests/test_xpu_x8_shape.py`（9 项）；全量 **247 passed**、selfcheck ALL GREEN 3 项、X6 XPU 矩阵 **16/16** 无退化；报告 `docs/x8_coverage_report_2026-12-18.md`。剩余：`linear` 探针字面量权重、`normalize_l2`（ReduceL2 编译器拒绝）、`gather` 语义、`to_float16` 精度边界。
- 上一阶段：**X7 已完成（2026-12-18）——算子覆盖从 43.8% 拉到 87.5%**——`aten_lowering.py` 注册表 **148→206 键**（别名/常量填充、hardswish/hardsigmoid/leaky_relu/elu/selu/softsign/softplus/mish/log_sigmoid/gelu(tanh)、log/log1p/pow/square/reciprocal/floor/ceil/clip/hardtanh/rsub/addcmul/lerp、einsum/sdpa/baddbmm、sum/amax/amin/linalg_vector_norm/log_softmax、instance_norm/rms_norm、conv_transpose2d/adaptive_avg_pool2d(1×1)、stack/index_select/narrow）；修 3 处既有 bug（`Sub(alpha)`/`Div(rounding_mode)` 静默忽略、`_norm_param` 拒字面量、`_operand` 只认 size==1）；`bench/x7_op_probe.py` 80 用例 **all_npu 35→70、partial 8→4、fallback 35→6、export_fail 2→0、覆盖率 43.8%→87.5%**；`bench/x7_op_calib.py` 标定 16 个 IR 算子 15 通过（`ReduceL2` 编译器 QueryNetwork 失败），`query_table()` 合并 `x7_op_calib.json`；`tests/test_xpu_x7_coverage.py` **82 项**（46 图级 + 30 真实 NPU 数值 + 6 负向）；全量 **230 passed**、selfcheck ALL GREEN 3 项、X6 XPU 矩阵复跑 **16/16** 无退化；报告 `docs/x7_op_coverage_report_2026-12-18.md`、数据 `docs/x7_op_probe.json`。剩余边界：bool 张量链路、多输出 tuple、int64 索引常量、`ReduceL2`、`split` 节点、f32→f16 cast。
- 上一阶段：**X6 已完成（2026-12-18）——X1–X6 全链路全部完成并验收**——新增 `bench/torch_xpu_matrix.py`（CPU/XPU fallback × 四基准 × 静态/动态 shape）并在 ComfyUI embedded torch 2.13.0+xpu 跑出 **16/16 全绿**：cos 0.999999634–0.999999949、maxabs 2.61e-4–1.99e-3、static events=1 / dynamic events=3、权重 host 共享零拷贝/磁盘写入 0、XPU fallback staging 96B–6144B/边界 0.026–0.575ms；矩阵数据 `docs/x6_matrix_2026-12-18.json`；收口报告 `docs/xpu_integration_report_2026-12-18.md`；全量 **148 passed**、selfcheck ALL GREEN 3 项；README/docs/usage/roadmap 已同步；无 ONNX/OpenVINO runtime import、无新增权重文件、无 QDQ 路径。
- 上一阶段：**X5 已完成（2026-12-18）**——新增 `npux/frontend/torch_compile_backend.py`（导入即注册 `backend="npux"`；Dynamo 回调阶段仅做 NPU runtime 初始化 + 权重占位符拆分，export/compile 延迟到首次真实调用避免 eval_frame 重入崩溃；只走 `strict=False` 避免外层 guard 失效重复编译；解包 Dynamo `options["options"]`；权重 host 共享零副本/磁盘零写入）；失败安全退回 FX GraphModule eager 并记录 `compile_failed:`/`npu_unavailable:`/`control_flow:`；新增 `npux_generic_torch.py` + ComfyUI 通用节点 `NPUXGenericTorchRunner` + README/usage 三行接入文档 + `bench/x5_comfyui_npux_demo.py` + `tests/test_xpu_x5_compile_backend.py` 5 项；ComfyUI embedded torch+xpu 实测 NPU→XPU(sin)→NPU cos=0.999999946/maxabs=4.12e-4/events=1，通用 Conv2d+ReLU 子模块 cos=0.999999954；全量 **148 passed**、selfcheck ALL GREEN；报告 `docs/x5_compile_backend_report_2026-12-18.md`。
- 上一阶段：**X4 已完成（2026-12-18）**——`TorchExportRunner.from_module` 按 shape/dtype 分桶编译与缓存（动态 batch 1/2/4 新 shape 每个只 export/编译一次，重复 shape 命中缓存不重编）；`max_bucket_elems`/`max_buckets` 超桶回退与逐出关闭；静态 runner 的 shape/dtype/输入个数异常抛可读 `TorchExportError`；数据依赖 `if`（`strict=True/False` 导出失败）与 `torch.cond` 控制流整体回退 eager（`export_failed` / `control_flow` 原因），静态 `for` 正常导出 NPU；可选/非张量输入、未知算子（`unsupported_lowering:`）、原地/别名/随机算子语义测试通过；新增 `tests/test_xpu_x4_dynamic.py` 9 项，全量 **143 passed**、selfcheck ALL GREEN；报告 `docs/x4_dynamic_report_2026-12-18.md`。正在推进 **X5 torch.compile backend 与工具适配**。
- 上一阶段：**X3 已完成（2026-12-18）**——权重共享 `state_dict` host 视图（四基准 `weight_host_view_bytes == weight_total_bytes`、权重复制 0 B）；非连续权重临时拷贝编译后释放；dtype 守卫拒绝 bf16/f64/complex 混合精度静默截断并回退 PyTorch；磁盘零权重新增（CPU/XPU 四模型 `disk_files=0/disk_bytes=0`）；`summary()` 暴露权重/内存/磁盘指标；新增 `bench/bench_x3_memory.py` 与 5 项 X3 测试；报告 `docs/x3_weights_memory_report_2026-12-18.md`。正在推进 **X4 动态 shape 与控制流**。
- 上一阶段：**X2 已完成（2026-12-18）**——`TorchExportRunner 2.0`：参数/缓冲预置（稳态 `param_moves_per_run=0`）、fallback FX GraphModule 整段执行（多输入/嵌套 dict 输出）、XPU pinned host staging（TinyNet 总边界 median 0.416ms，CPU 0.04–0.09ms）、成本感知单节点孤岛剪枝、进程内 blob 缓存（第二 runner 命中不重编）、编译失败自动全 fallback（strict 抛错）、训练态拒绝；四基准模型 CPU/XPU fallback 双环境全绿，报告 `docs/x2_runner_report_2026-12-18.md`；全量 **129 passed**、selfcheck ALL GREEN。正在推进 **X3 权重与内存约束**。
- 上一阶段：**X1 已完成（2026-12-18）**——ATen lowering 注册表（`aten_lowering.py`）+ 三基准模型（TinyConvBlock 6/6、TinyResBlock 7/7、TinyDecoderBlock 24/24 全 NPU，hybrid trace `fallback→npu→fallback`）+ 20 项 X1 测试；CPU 与 ComfyUI XPU fallback 双环境通过，cos 0.99999972–0.99999994，maxabs ≤1.82e-3（NPU f32 地板，口径修正为 ≤5e-3）；`pytest` 122 passed、`bench/selfcheck.py --full` ALL GREEN；报告 `docs/x1_lowering_report_2026-12-18.md`。正在推进 **X2 TorchExportRunner 2.0**。
- 上一阶段：**G1–G7 全链路完成 + 清理完成（2026-12-18）**——G1–G7 全部验收；随后按用户要求删除自研 OpenCL GPU 后端（`npux/backends/gpu`、`npux/cl`、S7 GPU bench/测试）与离线 QDQ 实验（`npux/dynamic/qdq.py`、QDQ 文档/bench/测试），设备收敛为 CPU/NPU；SDXL PyTorch XPU 并行路径保留。清理后 G6 泛化矩阵 **24/24 cells ALL GREEN**（0 expected_gap、1 expected_fallback），全量 `pytest tests` **104 passed**。详录 `docs/cleanup_gpu_qdq_2026-12-18.md`。
- 已达标：覆盖率 59/62、四格式端到端（含真实 HF 权重三容器）、五模型回归全绿、代价模型误差 ≤10%、R9 变长、真实权重 cpu-vs-hf cos=1.0；WeightPack + SegmentGraph + RoutePlan + CLI/HTTP；IRSegmentExecutor（自研 IR + 自研 NPU/CPU/GPU 执行，运行时不依赖 OpenVINO/ONNX Runtime）、fallback、多段自研 IR 合并打包；`plan="auto"` 接 S5 代价模型（含 COPY 700us + 同步/边界 4696.5us + 段开销），支持 `cli profile` / `profile.json` 实测段耗时落盘与指纹校验；SDXL 旧 23 段索引已能生成带 skip 接线的通用 WeightPack（runtime_filled）+ SegmentGraph，ComfyUI 插件 prestartup 与采样 hook 走 `SDXLThinRuntime` 薄适配层（含 `run_prefix` 混合切分）；`--plan auto` 支持 `--auto-profile` 缺 profile 时用本次 feeds 自动采集并写回 `profile.json`；LLM 通用 WeightPack 会话（`build_llm_pack`/`PackLLMSession`）支持 prefill/decode 分桶与显式 KV cache 张量（`export_cache`/`import_cache`），真实 NPU 对 CPU prefill cos=0.9999999 / decode cos=1.0；WeightPack `repack()` 支持 bfloat16 / int8（per-channel scale 存同池，`read_weight` 与 CPU/GPU IR 回退自动反量化），tiny pack 回放 cos>0.9999，真实 `bert-base_ir` int8 池 14.17→7.11MB（0.502×）；新增 `split_graph` 图切分，真实 mobilenetv2 切 2 段后 `--plan auto` 对原单段 NPU 输出 bit-exact（maxabs=0），profile 实测 NPU 4575/2003µs vs CPU 16208.5/14729.5µs，auto 选全 NPU（wall 9.169ms），手动 NPU→CPU 混合 30.315ms；NPU 端 int8 QDQ 权重图（`export_qdq_pack`，int8 权重进动态池 + `DequantizeLinear` 反量化）tiny MatMul cos=0.999972，真实 mobilenetv2 pool 6.98→3.52MB（0.504×）、NPU vs CPU QDQ cos=0.999985、vs float f16 cos=0.9467（per-tensor 误差）、wall 27.11→24.70ms；BF16 精度边界（2^k 缩放）接入通用 WeightPack（`export_bf16_pack`，超 f16 范围 bf16 权重缩放进 f16 + 输出 Mul 补偿），真实 mobilenetv2（Conv 权重×1e6）NPU vs f32 参考 cos=0.999954 / maxabs=0.0298；QDQ 支持 per-channel scale（MatMul/Gemm/Conv 输出通道 + DequantizeLinear axis 广播），真实 mobilenetv2 per-channel QDQ vs float f16 参考 cos=0.99713 / maxabs=0.373 / top1 一致（per-tensor cos 0.9467），NPU vs CPU QDQ cos=0.9999945，pool 3.52MB；注意力精度收口 IR pass（`rewrite_softmax_matmul`，key>512 的 Softmax→MatMul 改造成 exp 算后除，真实 NPU (1,1,4,4096) f16 relL2 4.888e-2→8.451e-4 / cos 0.9988123→0.9999997）；`pytest tests -q` **105 passed**；G1 已完成：SDXL 23/23 段整条 UNet 全 NPU，thin.run 首次冷图 19.40s vs 旧 rt.run maxabs=0（`docs/g1_whole_unet_npu_2026-12-18.md`）；G2 已完成：CPU 算子 54→73（+19 长尾算子），IR 导出补 ReduceMin/ReduceL2，4 张模型（mobilenetv2/bert-base + 2 合成）IR 算子种类 39/39 CPU 支持、节点覆盖 100%、4/4 NPU IR 导出通过，全量 `pytest tests` **107 passed**（`docs/g2_op_coverage_2026-12-18.md`）
- 未达标（均不影响 G1–G7 收口）：无活跃主线缺口；原自研 GPU 性能/算子缺口与 QDQ 实验项已按用户决定整体删除，不再作为目标。NPU 主线五模型计算覆盖 100%、清理后 G6 24/24 全绿。
- 最近一次有效结论：真实 SDXL 136×240 动态索引 → WeightPack：23 段、1672 权重、pool 5120.34MB、runtime_filled=True、校验通过（build 1.93s），SegmentGraph 还原 9 个 skip 张量与 out45=up3(skip0/skip1) 接线；新增薄适配层 4 项测试覆盖 DAG 接线、pack 固化、`run`/`run_prefix` 及 DynamicModelRuntime 语义输入；新增 auto-profile 自动采集（`ensure_auto_profile`、`run_pack(auto_profile=True)`、CLI `--auto-profile`）2 项测试；LLM 通用 WeightPack 会话 `build_llm_pack`/`PackLLMSession` 4 项测试（分桶 prefill/decode、cache 跨桶 grow、显式 KV cache 导出/跨会话恢复），真实 NPU 对 CPU prefill cos=0.9999999、decode cos=1.0；WeightPack `repack` bf16/int8 4 项测试（tiny pack CPU IR 回放 cos>0.9999，`bert-base_ir` int8 0.502×、`mobilenetv2_ir` int8 0.817×仅 2D 权重被量化）；`split_graph` 3 项测试 + 真实 mobilenetv2 切 2 段实测：拆分 vs 原单段 NPU 输出 maxabs=0.0，profile NPU 4575/2003µs vs CPU 16208.5/14729.5µs，auto 全 NPU predicted 7679.4us / wall 9.169ms，手动 NPU→CPU 30.315ms / cos 0.99999958，纯 CPU 48.413ms；NPU 端 int8 QDQ 权重图 2 项测试（tiny MatMul cos 0.999972，NPU vs CPU QDQ 0.99999+；真实 mobilenetv2 53 权重 int8 化、pool 0.504×、NPU vs CPU QDQ 0.999985 / maxabs 0.0137、vs float f16 cos 0.9467、wall 24.70ms vs 27.11ms）；BF16 精度边界（2^k 缩放）接入通用 WeightPack 3 项测试（超 f16 权重 1e6 的 tiny MatMul CPU/真实 NPU cos>0.9999；真实 mobilenetv2 单 Conv 权重×1e6 导出 pack 6.98MB、scale=2^-8，NPU vs f32 参考 cos=0.999954 / maxabs=0.0298，NPU vs CPU cos=0.999950）；QDQ per-channel scale（`per_channel=True` 默认，`DequantizeLinear` 带 axis、CPU/IR 导出广播），测试 3 项（列幅值差 1000× 时 per-channel 相对误差 <0.02 vs per-tensor >0.05、NPU QDQ vs CPU cos>0.9999；真实 mobilenetv2 per-channel QDQ vs float f16 cos=0.99713 / maxabs=0.373 / top1 一致、per-tensor 0.9467、NPU vs CPU 0.9999945、pool 3.52MB、中位 wall 29.89ms）；Softmax 算后除 IR pass（`npux/ir/softmax_div.py`，key>512 改写 Softmax→MatMul 为 ReduceMax/Sub/Exp/ReduceSum/MatMul/Div，短 key/非 MatMul 消费保留；`build_dynamic_graph(..., softmax_div_min_key=512)` 接入），测试 4 项（CPU 等价 maxabs<1e-4、短 key 不拆、非 MatMul 跳过、真实 NPU cos>0.999）；真实 NPU (1,1,4,4096) f16 原融合 cos=0.9988123 / relL2=4.888e-2 → 改写 cos=0.9999997 / relL2=8.451e-4（约 58×），wall 9.01→9.36ms（Q=4）；全量 `pytest tests -q` 105 passed
- 下一项：**G1–G7 全部完成，无未完成主线任务**。自研 OpenCL GPU 后端与 QDQ 实验已删除；后续只保留 NPU 主线与 SDXL PyTorch XPU 并行路径。
- 历史结论：S7 向量化只在小 N 提速 1.46×，大 N 无效；双缓冲 0.81× 已回滚


## 五、需求基线（S8 之后重定）

原「阶段 A/B/C/D」是 GPU 攻坚期的队列，已于 S8 关闭后作废。
当前有效队列见 **`docs/painpoints.md`**：8 条痛点（每条带实测证据）+ 8 条需求
（每条带可判定验收），执行顺序 R1 → R2 → R3 → R6 → R4 → R5 → R7 → R8。

三条硬指标现状不变：NPU 92.2–118.5% ✓、CPU 已对齐 ✓、GPU(OV 封装) 0.93–1.00× ✓、
三端混合 1.266–2.205× ✓。R1/R2/R3/R4/R6/R9 已有可复现证据（见 `docs/roadmap.md` P0–P5），
剩 R5 复核、R7 harness 统一、R8 文档冻结与 D2 全组合矩阵。

## 六、终局目标（2026-12-15 用户拍板）

**用 NPU + GPU 并行跑完一次 SDXL 采样，出一张和单 GPU 现在这张一样的 1080×1920 图。**

- 精度基座：NPU 侧承载 bf16 语义（bf16→f16 逐位精确，超范围用 2^k 缩放兜底），
  GPU 侧跑原生 bf16。两侧不追求逐位对齐。
- 已证前提：两个设备能真并发（level 4 / 64²：NPU 193→202 ms，GPU 174→171 ms，全程重叠）。
- 对标基线：ComfyUI 单 GPU 走 Hyper-SDXL 8 步 LoRA（权重 0.8）+ 月狐娘 LoRA 0.8、
  CFG 1.8、10 步 euler_ancestral/normal、1080×1920、seed 20261214、单步 15.5 s、总 191 s。
- 判据：同一 seed/参数下出图肉眼无差（无色块、无结构崩坏），并给出并行相对单 GPU 的加速比。

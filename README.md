# NPUX — Intel NPU × XPU 自建推理后端

[![tests](https://img.shields.io/badge/tests-653%20passed-brightgreen)](https://github.com/Jianmiao/npux)
[![python](https://img.shields.io/badge/python-%3E%3D3.10-blue)](https://github.com/Jianmiao/npux)

NPUX 是一个自研 Intel NPU 推理后端：核心路径绕开 OpenVINO runtime，
直接使用编译器 C 接口（VCL）与 Level Zero 扩展（`ZE_extension_graph`）在 NPU 上执行；
当前实机验证平台为 Meteor Lake NPU3720，同时已接入多目标平台表，支持对
Lunar Lake (NPU4000) / Panther Lake (NPU5010/5020) 离线编译对应代际 blob。
同时支持 Intel Arc GPU（PyTorch XPU）参与 SDXL 计算，让 NPU 与 GPU 共用同一份 DRAM 原始权重池并行推理。
NPUX 自研整图执行后端只保留 NPU 与 CPU 两套；原实验性自研 OpenCL GPU 后端与离线 QDQ 实验已移除。

仓库：<https://github.com/Jianmiao/npux> ｜ 新用户上手与支持范围：[docs/usage.md](docs/usage.md)

```
safetensors / pth / gguf / torch.export
        │  原生 IR / WeightPack
        ▼
   VCL 编译 ──> blob(ELF64) ──Level Zero──> Intel NPU（目标表 3720/4000/5010/5020）
        │
        └── 共享 DRAM 权重池（zeMemAllocHost）──> NPU + XPU 并行
```

## 三行上手

```powershell
.\\.venv\\Scripts\\python.exe examples\mlp_e2e.py   # 自研 IR → VCL blob → NPU，最小闭环
```

PyTorch 模型见 `bench/poc_torch_export_npu.py`：`torch.export` 抓 ATen 图，自动切 NPU 子图、其余回退 XPU/CPU。

多段 pack 自动路由：`python -m npux.dynamic.cli run pack.json --input input=x.npy --plan auto`
（缺 profile 的未知模型默认自动采集并缓存，`--no-auto-profile` 可关）。
mobilenetv2 与 SDXL 的完整可复跑步骤见 [docs/usage.md](docs/usage.md)。

## 现在能做什么

| 能力 | 状态 |
|---|---|
| 原生 IR / torch.export → blob → NPU | 通；`npux.ir.Graph` 与 `torch.export` ATen 图两种前端；历史五模型回归（ONNX 清理前）计算覆盖 100% |
| 算子类型与长尾 | 59/62 = 95.16%（口径见 `docs/coverage_gap.md`）；CPU 执行器 73 算子、IR 导出 39 类；If/Loop/Scan 显式拒绝 + CPU 回退 |
| 原生权重加载 | `.safetensors` / `.pth` / `.gguf`；`NativeWeightSource` 直接挂载原始权重，无 `weights.bin`，NPU/CPU/XPU 共用同一份原始权重源 |
| 双端执行 | `device="cpu" / "npu" / "auto"`；混合 plan 支持 cpu/npu 组合（原自研 OpenCL `"gpu"` 后端已删除） |
| 通用权重包 | **WeightPack**：`pack.json + weights.bin + blobs/*.blob + ir/*.json`，与模型架构解耦；运行时不依赖 OpenVINO 等外部 runtime |
| 通用图与路由 | **SegmentGraph / RoutePlan / IRSegmentExecutor**：跨设备 DAG、自研 IR 执行、自动回退、多段合并打包、CLI 与 HTTP 服务 |
| 自动路由 | `--plan auto` 走 S5 代价模型；未知模型自动采集 profile（模型指纹校验/缓存失效重采），实测相对穷举 oracle 差距 6.94% |
| SDXL + ComfyUI | SDXL 23 段整条 UNet 全 NPU；共享 5.12GB DRAM 池；界面可切换纯 GPU / NPU only / NPU+GPU 并行 |
| 变长输入 | shape bucketing；超最大桶默认回退 CPU（可关）；Swin-T shape 链折叠通过 |
| KV cache | llama/qwen 构造器与 WeightPack 会话支持增量解码与显式 cache 张量 |
| 泛化回归矩阵 | G6 历史口径 24/24 全绿（ONNX 清理前，见 `docs/g6_generalization_matrix_2026-12-18.md`）；当前回归以 `pytest tests` 668 项为门禁 |
| PyTorch 图接入 PoC | `torch.export` ATen 图自动切 NPU 子图 + PyTorch XPU/CPU 回退，TinyNet 实测 NPU→XPU→NPU cos=0.99999994（`docs/poc_torch_export_npu_2026-12-18.md`） |
| XPU 生态接入 X1–X6 | ATen lowering 注册表 + `TorchExportRunner` 产品化（动态分桶/混合段/权重零副本）+ `torch.compile(backend="npux")` 自动接入 + ComfyUI 通用子模块节点；X6 矩阵 CPU/XPU × 四基准 × 静态/动态 **16/16** 全绿 |
| 算子覆盖（X7–X49） | 最小集探针 82 用例 **100%** + 真实用法探针 64 用例 **100%** + 整块结构探针 12 block **100%**（ResNet/Transformer/SDXL/whisper/LLM/Swin 类 block 全 NPU） 整段落 NPU（partial/fallback/export_fail 全 0）；注册表 405 个 ATen 键；bool 掩码走数值 0/1（vpux 无布尔链）；SDPA 支持 causal 与 float/bool attn_mask；`gather` 走 IR `GatherElements`、int64 索引常量内联为 i32、`f32↔f16` 走 `Cast`；`mask[..., -1] = v` 的常量视图原地写折叠进常量（X15）；torchvision ResNet18 / MobileNetV3-Small、transformers BERT-tiny **整网 0 回退单段全 NPU**（X17）；显式 padding `attention_mask` 的 bool 掩码链（`index` 常量索引 + 恒真 `and` 消去）**整网 0 回退单段全 NPU**（X18）；跨架构族四连测 BERT token_type / DistilBERT / GPT-2 causal / ViT **4/4 整网 0 回退单段全 NPU**（X19）；六架构压力扫 roberta / whisper / swin / convnext / mobilenet **5/6 单段全 NPU**（t5 卡 vpux 编译器 pass，前端已 0 回退）（X20）；decoder 类八例 llama_l1/l2、llama_kv_decode（DynamicCache past 8）、bart_decoder、qwen2、qwen3、mistral、opt **8/8 单段全 NPU 0 回退**（X21，含 diff/cumsum 掩码链、sin/cos 多项式、GQA `UnrollPermuteDMA` 绕行）；X22：运行时整数索引下沉（`index_select`/`index.Tensor` 1 索引与 2D 满秩两索引 i32 激活通道，剩余形态仍显式诊断）+ decoder 第二轮 gemma/gpt_neox/phi/cohere/stablelm/falcon **6/6 单段全 NPU 0 回退**（Falcon：导出期禁 vmap 掩码上下文、`aten.numpy_T`、bool 常量 `lift_fresh_copy` 掩码内联）；X23：decoder 第三轮 falcon_mqa/falcon_nd/falcon_alibi/gpt_bigcode/persimmon/olmo/olmo2/bloom/gptj/mpt/gemma2 **11/11 单段全 NPU 0 回退**（含 `where.Scalar*` f16 安全标量、`to(bool)` 数值化、导出图 DCE、RMSNorm 幂次缩放 k=8 精度重写）；X24：decoder 第四轮 phi3/starcoder2/cohere2/granite/olmo3/gemma3_text/smollm3/seedoss/apertus/arcee/ernie45/jais2/hunyuan_dense/exaone4 **14/14 单段全 NPU 0 回退**（新增 `expm1` lowering，注册表 341 键）；X25：GQA kv=2 修复（`expand_broadcast.py` 单侧 Expand 简化 + `trig_fold.py` 静态 RoPE 表折叠），exaone4_gqa / glm4 **2/2 单段全 NPU 0 回退**；X26：deepseek_v3_dense（MLA）/qwen2_moe_dense/ministral/ministral3/gemma4_text/lfm2_attn/xglm **7/7 单段全 NPU 0 回退**；X27：glm4_moe_dense/ernie45_moe_dense/exaone_moe_dense **3/3 单段全 NPU 0 回退**；X28：复数 RoPE 实数化（complex_rope.py）+ deepseek_v2_dense **单段全 NPU 0 回退**；X29：MoE 稀疏路由层（batched_mm）补齐 TopK indices 双输出 / 原地 `masked_fill_` 掩码链 / Clamp 单边界默认值，qwen2_moe/qwen3_moe/mixtral/olmoe/flex_olmo/afmoe/gptoss/lfm2_moe **8/8 单段全 NPU 0 回退**；X30：剩余分组路由/sparsemixer/MLA-MoE 稀疏层补齐线性权重 cast 透传、`scatter`/`scatter_` 数值掩码（含 ±inf 标量钳位）、`max.dim`/`min.dim` values+indices、`concat` 别名，glm4_moe/exaone_moe/solar_open/deepseek_v2/mistral4/ernie45_moe/phimoe **7/7 单段全 NPU 0 回退**（累计 15 个 MoE 架构稀疏层）；X31：多索引 scatter（静态 K 逐切片 one-hot 取 union）、`full(-inf)` 等非有限常量钳到 ±30000、`_MASK_USERS` 补 `select`/`alias`/`add` 让 DSA bool 掩码链数值化，deepseek_v3/dots1/glm4_moe_lite/hunyuan_v1_moe/minimax_m2/qwen3_next/qwen3_5_moe/glm_moe_dsa **8/8 单段全 NPU 0 回退**（累计 23 个 MoE 架构稀疏层）；X32：Qwen3-Next / Qwen3.5-MoE `linear_attention`（GatedDeltaNet）整层全 NPU——视图 `copy_` 功能化 + `slice_scatter`/`select_scatter`→单条 ScatterND、`chunk_size` 按 seq 自适应（绕开 63 轮 UT 循环与 `TileActShaveKernelTask`）、rank≥4 同形 Add 展平 / 3D Concat axis=2 转置 workaround、depthwise conv1d/eye/triu/tril 下沉，2/2 单段全 NPU 0 回退（cos 0.9999997、maxabs ≤ 4.35e-3）；X33：Qwen3-Next / Qwen3.5-MoE linear+full 2 层混合与 Lfm2/Lfm2Moe conv+full 2 层混合整模型全 NPU（int64→float32 Cast、slice_scatter 任意 step/越界钳位/空选择），qwen3_next_hybrid2/qwen3_5_moe_hybrid2/lfm2_hybrid2/lfm2_moe_hybrid2/qwen3_next_linear_seq16 **5/5 单段全 NPU 0 回退**（cos ≥ 0.9999887、maxabs ≤ 2.68e-2、rel ≤ 8.57e-3）；X34：MiniMax（linear/full/两层混合，batched_mm）与 Jamba（mamba 两层/attention+MoE 两层/attention+mamba 两层）整模型全 NPU **6/6 单段全 NPU 0 回退**（cos ≥ 0.9999993、maxabs ≤ 8.69e-4）；X35：`cumsum` 任意维（Transpose 到末维后 MatMul triu 再转回）+ `concatenate` 别名，Zamba2 mamba+hybrid / hybrid2 **2/2 单段全 NPU 0 回退**（cos ≥ 0.9999956、maxabs ≤ 9.58e-4）；X36：`movedim.int`/`movedim.intlist` → Transpose lowering（注册表 356→358）+ Bamba/FalconH1/NemotronH/OlmoHybrid、Mamba/FalconMamba（`use_associative_scan=False`）**9/9 单段全 NPU 0 回退**（cos ≥ 0.9999877、maxabs ≤ 1.90e-3）；X37：视图 `copy_` 活性检测功能化（RWKV wkv `select_scatter`/`slice_scatter`）+ 恒等原地写 `param.div_(1)`/`mul_(1)` 折叠 + constant Pad 负 padding（Slice 裁剪 + 正 padding Pad）+ `_MASK_USERS` 补 `aten.mul.Tensor`，Mamba2(2 层)/RWKV(2 层)/Zamba v1(3 层)/RecurrentGemma(2 层 recurrent / 3 层含 attention) **5/5 单段全 NPU 0 回退**（cos ≥ 0.9999962、maxabs ≤ 3.03e-3、rel ≤ 3.65e-3）；X38：剩余 Decoder / Encoder 架构 16 个（CodeGen / XLNet / ModernBERT / ModernBERTDecoder / BitNet / Helium / NanoChat / EuroBERT / GLM / DiffLlama / NomicBERT / ERNIE / MegatronBERT / ALBERT / GPT-Neo / XLM）**16/16 单段全 NPU 0 回退**（4D einsum 输出重排、bool lifted weight slice 内联、掩码 sum→unsqueeze 浮点链、where 大负常量 f16 溢出与抵消四类前端修复；cos ≥ 0.9999984、maxabs ≤ 2.72e-3、rel ≤ 1.872e-3）；X39：FNet `fft_fftn().real` 改写成实数 2D DFT 矩阵乘（`fnet_fourier.py` + trig_fold 上限放宽）、`multiply.Tensor` 别名、Chameleon/Gemma3n-Text 小配置，fnet/chameleon/gemma3n_text **3/3 单段全 NPU 0 回退**（cos ≥ 0.9999887、maxabs ≤ 1.55e-3、rel ≤ 6.756e-3）；X40：编码器 / 遗留架构 Reformer（local）/ RoFormer / DeBERTa-v2 / MPNet / RoBERTa-PreLayerNorm / ELECTRA——修复导出输出规格 `TensorArgument` 同步、`reshape_as` 别名、整数掩码链浮点端口传播、整数 `GatherElements` 浮点中转，**6/6 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 3.91e-4、rel ≤ 1.380e-3）；X41：编码器-解码器（Seq2Seq）BART / Marian / mBART / M2M100 / Blenderbot / Pegasus 与遗留编码器 DeBERTa-v1 / CamemBERT / FlauBERT / XLM-RoBERTa / XLM-RoBERTa-XL / BertGeneration **12/12 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 3.02e-4、rel ≤ 1.342e-3，现有 lowering 无需新增）；X42：遗留文本架构第三轮 BigBird / ConvBERT / I-BERT / MobileBERT / ReMBERT / SqueezeBERT / Splinter / Nystromformer / BioGPT / CTRL / OpenAI-GPT / GPT-NeoX-Japanese / Megatron-BERT / MarkupLM / LUKE / LayoutLM / FSMT / PLBart / BlenderbotSmall **19/19 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 3.80e-4、rel ≤ 2.044e-3；新增 `im2col`/`max.default`/`min.default` lowering 与标量 f64 常量链降级，注册表 366 键）；X43：遗留 / 多模态文本架构第四轮 ProphetNet / PegasusX / BigBirdPegasus / Bros / Canine / LayoutLMv3 **6/6 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 2.67e-4、rel ≤ 1.220e-3；整数输出 where 转浮点回 Cast、lifted 标量 f64 常量链降级、整数-浮点混合算术 Cast、`max_pool1d`/整数 `remainder`/`clip`/`t` lowering，注册表 378 键）；X44：transformers 5.5.4 视觉架构 + xLSTM 14 架构整模型扫描——xLSTM / DeiT / BEiT / ConvNextV2 / SegFormer / PoolFormer / DINOv2 / SwinV2 / PVT / GLPN / FocalNet / MobileViT / LeViT / PVTv2 **14/14 单段全 NPU 0 回退**（cos ≥ 0.9999950、maxabs ≤ 1.67e-3、rel ≤ 7.180e-3；零前端修改、零新增 lowering，注册表保持 378 键）；X45：视觉骨干 / 多模态视觉塔第二轮——ConvNeXt / MobileNetV1 / MobileNetV2 / RegNet / ViT / ViT-MSN / SwiftFormer / SigLIP Vision / CLIP Vision / Chinese-CLIP Vision / AltCLIP Vision / MetaClip-2 Vision / CLIPSeg Vision / OwlViT Vision / OwlV2 Vision **15/15 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 4.01e-4、rel ≤ 1.042e-3；新增 `conv2d.padding` overload lowering 解锁 SigLIP patch_embedding，注册表 378→379 键）；X46：音频 / 语音编码器 12 架构整模型全 NPU——wav2vec2 / hubert / wavlm / sew / sew_d / unispeech / unispeech_sat / wav2vec2_conformer / wav2vec2_bert / ast / whisper_encoder / speech_to_text_encoder **12/12 单段全 NPU 0 回退**（cos ≥ 0.9999997、maxabs ≤ 5.08e-4、rel ≤ 2.511e-3；新增 `_weight_norm` 静态折叠 + 均匀分组 conv1d 任意核、`avg_pool1d`/`glu`/`view_as`、dynamic linear bias、masked_fill lifted scalar、`to.device` 整数保持与 unary 浮点传播，注册表 379→387 键）；X47：视觉骨干 / 深度 / 超分 / 视频编码器 12 架构整模型全 NPU——DPT / DepthAnything / Swin / Swin2SR / Timesformer / Cvt / PPLCNet / PPLCNetV3 / HGNetV2 / AIMv2 Vision / DINOv3 ViT / DINOv3 ConvNeXt **12/12 单段全 NPU 0 回退**（cos ≥ 0.9999997、maxabs ≤ 1.00e-3、rel ≤ 1.377e-3；ConvTranspose bias 拆 Expand+Add、max_pool2d ceil_mode 尾部 Pad、tile 复用 repeat、meshgrid 多输出吸收 + getitem 重写，注册表 387→389 键）；X48：torchvision 经典/现代视觉架构 21 模型（AlexNet / VGG11-BN / DenseNet121 / SqueezeNet1.0 / ShuffleNetV2-x0.5 / MNASNet0.5 / EfficientNet-B0 / EfficientNet-V2-S / RegNetY-400MF / ResNeXt50 / WideResNet50-2 / ConvNeXt-Tiny / GoogLeNet / Inception-v3 / Swin-T / Swin-V2-T / ViT-B/16 / MaxViT-T / LRASPP / DeepLabV3 / FCN-ResNet50）**21/21 单段全 NPU 0 回退**（cos ≥ 0.9999990、maxabs ≤ 1e-2 或 rel ≤ 2.066e-3；`unflatten`/`swapaxes`/`zero` lowering + `adaptive_avg_pool2d` 输出大于输入 + 活视图 `zero_` 功能化，注册表 389→396 键）；X49：OCR / 文档视觉 9 架构（donut_swin / pix2struct_vision / pp_ocrv5_mobile_rec / pp_ocrv5_server_rec / uvdoc / got_ocr2_vision / florence2_vision / glm_ocr_vision / lighton_ocr_vision）**9/9 单段全 NPU 0 回退**（cos ≥ 0.9999890、maxabs ≤ 1e-2 或 rel ≤ 7.962e-3；新增 `prelu` / `upsample_linear1d` / `outer` / `conv3d` 整块 patch lowering、`sdpa` enable_gqa no-op 放宽、GLM 静态单图包装与常量广播 Add/Sub 修复，注册表 396→405 键） |
| blob 兼容预检 | `npux.compat.check_blob()`，按目标平台预检 `compiler/npu`；多目标平台表 `npux.targets`（3720/4000/5010/5020，`NPUX_NPU_TARGET` 可覆盖）；二代/三代离线编译 4/4 通过，实机运行时待云实例验证（`docs/n00_multi_target_2026-12-19.md`） |

### 实测结果（本机，非对外基准）

- 五模型 NPU 延迟（min of 7）：resnet18 3.40 ms、mobilenetv2 2.27 ms、bert 15.57 ms、
  whisper-tiny 33.73 ms、qwen2.5-0.5b prefill 39.24 ms，cos 全部 ≥0.99998。
- G6 泛化矩阵（ONNX 清理前历史记录，`--reps 3`，62.47s）：**24/24 cells 全绿**；清理后 ONNX 入口、
  相关资产与基准脚本已删除，当前回归以单测 322 项为准。
- SDXL 1080×1920，8 步（ComfyUI 0.19.3）：纯 GPU API wall 159.44 s、采样约 131 s；
  NPU+GPU 并行 API wall **134.95 s**、采样合计 **97.35 s**（稳态约 11.9 s/步），
  成图对纯 GPU PSNR 25.95 dB；10 步并行 API wall **155.56 s**、采样 117.41 s。
- 通用 WeightPack（独立 CLI / HTTP）与原子图运行时逐位一致（maxabs=0.0）：
  mobilenetv2 池 6.98 MB / 106 张量；bert-base 池 14.17 MB / 9 张量。
- G4 原生挂载：mobilenetv2 导出 2.63s、无 6.98MB `weights.bin`、cos=0.99999153；
  SDXL 1672 权重/5.12GB 挂载 init 4.55s（1632 权重直拷 4.48GB、40 权重转置、峰值临时 56.3MB）；
  Qwen3.5-4B GGUF（q4_k+f32）挂载子图 cos=0.99999992，NPU/XPU 共用池 maxabs=6.1e-5。
- 多目标平台适配（N00）：新增 `npux/targets.py` 目标表（3720 MTL/ARL、4000 Lunar Lake、5010 Panther Lake、5020 Wildcat Lake），`Compiler(target=...)` / `compat.check_blob(target=...)` / `runtime_info()` / 设备打开与共享池全部去硬编码；`bench/n00_multi_target_compile.py` **4/4 目标 × 2 图全通过**（blob 兼容串 `npu=3720/4000/5010/5020` 正确、错平台被拦、QueryNetwork 正常），新增 `bench/npu_target_probe.py` 云实例诊断探针；实机只验证 3720，二代/三代为离线编译级证据，报告 `docs/n00_multi_target_2026-12-19.md`。
- 测试：`.\.venv\Scripts\python.exe -m pytest tests -o addopts="" --disable-warnings -q` → **668 passed**。
- PyTorch 图接入 PoC：`torch.export` 抓 ATen 图，`Gemm/Relu/ReduceMean/Add` 下沉 NPU，`aten.sin` 自动回退到 PyTorch XPU（ComfyUI torch 2.13.0+xpu）或 CPU；实测 trace 为 NPU→XPU→NPU，cos=0.99999994，权重只在内存编译、不写 `weights.bin`。记录见 `docs/poc_torch_export_npu_2026-12-18.md`。
- XPU 生态接入（X5）：`torch.compile(model, backend="npux", options={"fallback_device": "xpu"})` 在 ComfyUI embedded torch+xpu 跑通 `NPU → XPU(sin) → NPU`（cos=0.999999946，maxabs=4.12e-4，events=1，权重 host 共享、磁盘写入 0）；通用子模块 `Conv2d+ReLU` 走 NPU、cos=0.999999954。演示：`bench/x5_comfyui_npux_demo.py`。
- XPU 生态接入（X6 矩阵）：`bench/torch_xpu_matrix.py` 在 ComfyUI embedded torch 2.13.0+xpu 跑 CPU/XPU fallback × TinyNet/TinyConvBlock/TinyResBlock/TinyDecoderBlock × 静态/动态 shape **16/16 cells 全绿**；cos 0.999999634–0.999999949，maxabs ≤0.00199，权重 host 共享/临时拷贝 0 B/磁盘写入 0 B；结果 `docs/x6_matrix_2026-12-18.json`，报告 `docs/xpu_integration_report_2026-12-18.md`。
- 算子覆盖（X7）：`bench/x7_op_probe.py` 80 用例 `all_npu` 35→**70**（覆盖率 43.8%→**87.5%**），partial 8→4、fallback 35→6、export_fail 2→0；`bench/x7_op_calib.py` 标定 16 个 IR 算子 15 通过（`ReduceL2` 编译器 QueryNetwork 失败）；新增 82 项 X7 测试含真实 NPU 数值对拍；报告 `docs/x7_op_coverage_report_2026-12-18.md`、数据 `docs/x7_op_probe.json`。
- 算子覆盖（X8）：`where`/`masked_fill`/比较类改走数值掩码（cos=1.0，maxabs≤8.9e-4），`split`/`chunk`、`index_select` 常量索引、`max(dim=)` 与 `adaptive_max_pool2d` 的 values 分支改为吸收后直发 `Slice`/`Gather`/`ReduceMax`；探针覆盖率 87.5%→**95.0%**（76/80），全量 **247 passed**；报告 `docs/x8_coverage_report_2026-12-18.md`。
- 真实掩码链（X9）：SDXL/ComfyUI 形态的 attention（`pos<6` → `~mask` → `masked_fill(-1e4)` → `softmax` → `@v`）编译成**单条 8 节点 NPU 段**，无 `Select/Greater/Less` 布尔链，cos=0.9999999 / maxabs=1.02e-3；`mask==0` 的 float 掩码变体同样整段 NPU；bool 逃逸（把 mask 当返回值）仍明确回退。全量 **252 passed**，记录 `docs/x9_attention_mask_2026-12-18.md`。
- 归一化收口（X10）：`F.normalize` / `linalg_vector_norm(ord=2)` 改走 `sqrt(sum(x^2))`（`ReduceL2` 在 vpux 上 QueryNetwork 直接失败），补 `expand_as` → `Expand`，`F.normalize` 整图 3 段全 NPU、cos=1.0 / maxabs=0；探针覆盖率 **97.5%**（78/80，partial 清零），全量 **254 passed**。
- SDPA 掩码下沉（X11）：`scaled_dot_product_attention` 支持 `is_causal=True`（常量下三角偏置）与 float/bool `attn_mask`，整段落 NPU，cos=0.9999999 / maxabs=1.3e-3；同轮修掉两个会算错值的 bug——`ge`/`le` 极性写反且等号处给 0.5、IR 非标量隐式广播把首行复制到所有行（改为显式 `Expand`）；探针 82 用例 **97.6%**、全量 **266 passed**，报告 `docs/x11_sdpa_mask_2026-12-18.md`。
- 算子覆盖收口（X12）：`gather` 改走逐元素语义的 `GatherElements`（字面量 int64 索引内联为 i32 权重，NPU 无 i64 激活），`f32↔f16` 跨精度转换走 `Cast`（单向位精确）；探针 **82/82 = 100.0%**（partial/fallback/export_fail 全 0），全量 **274 passed**；顺带修掉常量索引链 `lift_fresh_copy`/`detach_` 未吸收导致段输入悬空的真 bug；报告 `docs/x12_gather_cast_2026-12-18.md`。
- 真实用法算子覆盖（X13）：新建 `bench/x13_op_probe.py`（64 个取自真实模型的用例：SDXL UNet / ResNet / BERT-LLM / whisper），首测真实覆盖率仅 **46.9%**；两批补齐后 **63/64 = 98.4%**——统计/取整/余数/var-std/logsumexp/argmax/topk/triu、形状族（flip/roll/repeat/repeat_interleave/unbind/pixel_shuffle/unfold）、conv1d（im2col+MatMul）、上采样变体、pad reflect/replicate/circular、ceil_mode 池化、cumsum（x@triu）。注册表 230→**281** 键，全量 **295 passed**；唯一保留 `adaptive_avg_pool2d(7×7)`；报告 `docs/x13_op_coverage_2026-12-18.md`。
- 整块结构覆盖（X14）：新建 `bench/x14_block_probe.py`（12 个真实 block：ResNet BasicBlock/Bottleneck、Transformer encoder layer、带 4D mask 的 BERT attention、SDXL ResnetBlock/attention block、whisper conv 栈、SwiGLU MLP、MobileNetV3 bneck、SE block、GroupNorm 卷积块、nearest 上采样块），首测 10/12；补 `sdpa` 3D（`(B,L,E)` 自动补 1 头再 Squeeze）、修 non-persistent buffer 常量解析（`ep.constants` 回落，否则段报「缺少输入 b_mask」）后 **12/12 = 100%**；`fill_` 在常量视图上的原地写**明确拒绝**（别名语义 + 导出产物不可重放，需 ScatterND 图重写）；新增 `tests/test_xpu_x14_blocks.py` 7 项真 NPU 数值对拍；全量 **302 passed**；报告 `docs/x14_block_coverage_2026-12-18.md`。
- 常量视图原地写（X15）：`mask[..., -1] = -10000.` 在 torch.export 里是 `zeros→select→fill_` 的别名链，而消费者（`add(x, mask)`）读的是**基张量**——只下沉 fill_ 会漏掉那次写、静默算错。X15 在切分前加一遍图标注（`_annotate_inplace_mask`），把 `(dim, idx, value)` 记到 base 节点的 meta 上，`_lower_const_fill` 生成常量时把写**烘进常量值**，`fill_` 本身降成 `Slice + Squeeze`（只为可能的下游产出视图）。消费者天然读到更新后的基张量，无需重写图；只处理 `zeros/ones/full` 基张量 + 标量常量值，其余视图写仍明确拒绝。X14 探针的 BERT attention 恢复成真实原地写形态，仍 **12/12 = 100%**；新增 1 项真 NPU 数值对拍（cos=1.000000、maxabs 5.7e-4）；全量 **303 passed**。报告 `docs/x15_inplace_mask_2026-12-18.md`。
- 自适应池化（X16）：`adaptive_avg_pool2d` 原来只支持输出 1×1，ResNet 的 224→7 只能回退。现在三条路径：1×1 走 `GlobalAveragePool`；`H/oh`、`W/ow` 整除走 `AveragePool(kernel=H/oh)`（与 adaptive 完全等价）；其余按 torch 的分箱规则 `start=floor(i*H/oh)`、`end=ceil((i+1)*H/oh)` 逐箱 `Slice + ReduceMean` 再 `Concat`。X13 探针 63/64 → **64/64 = 100%**；新增 3 项真 NPU 对拍（整除 32→4、非整除 14×26→3×5、1×1）；全量 **306 passed**；报告 `docs/x16_adaptive_pool_2026-12-18.md`。
- 真实第三方模型整网（X17）：前几阶段都是「自造小模块」，X17 换成别人写好的线上模型——torchvision **ResNet18**、**MobileNetV3-Small**、transformers **BERT-tiny**。首次接入挖出四个真问题：① 真实模型的残差写 `out += identity` + `relu(inplace=True)`，导出是 `add_.Tensor`/`relu_.default`，原来没有 lowering（ResNet18 上 17 个 relu_ + 8 个 add_ 全回退）；FX 是**有序 DAG**、原地节点自己就是写后的值，所以把原地变体按 out-of-place 下沉数值等价，一次性补了 22 个原地别名（含 hardswish_/hardsigmoid_/dropout_）。② BERT 的 attention_mask 走 `ge → expand → sdpa` 的 **bool 链**，`expand` 不在掩码白名单里，导致上游比较节点没被标成数值掩码而拒绝——把 expand/unsqueeze/view/transpose 这类纯形状算子加进 `_MASK_USERS` 即可。③ 索引常量链的吸收规则太宽：`embedding` 的 lowering 是**运行时** Gather，不会内联索引，但吸收器把它当 `index_select` 一样处理，把 buffer 扩出来的 `expand` 节点吞掉，段里就缺输入 `expand`——改成「只有能追到 `lift_fresh_copy` 字面量才吸收」。④ 未训练 torchvision 模型输出会塌到 1e-9（cos 无意义），探针里统一重填 BN running stats 与权重到正常量级。结果：三个模型 **3/3 全部 0 回退、单段全 NPU**（ResNet18 cos=0.9999997、MobileNetV3 cos=0.9999998、BERT cos=0.9999999）；新增 `bench/x17_real_models.py` 与 `tests/test_xpu_x17_real_models.py` 5 项；全量 **311 passed**；注册表 283→**305** 键；报告 `docs/x17_real_models_2026-12-18.md`。
- 清理：自研 OpenCL GPU 后端与离线 QDQ 实验已移除（`docs/cleanup_gpu_qdq_2026-12-18.md`）；
  ONNX 前端 / `.onnx` 加载分支 / Qwen3.5 ONNX 图生成链路 / 相关测试、文档与资产已移除
  （`docs/cleanup_onnx_2026-12-18.md`）；设备收敛为 CPU/NPU，SDXL 并行保留 PyTorch XPU。

## 通用化收尾 G1–G7（2026-12-18 全部完成）

| 项 | 内容 | 记录 |
|---|---|---|
| X49 | OCR / 文档视觉 9 架构整模型全 NPU：donut_swin / pix2struct_vision / pp_ocrv5_mobile_rec / pp_ocrv5_server_rec / uvdoc / got_ocr2_vision / florence2_vision / glm_ocr_vision / lighton_ocr_vision **9/9 单段全 NPU 0 回退**（cos ≥ 0.9999890、maxabs ≤ 1e-2 或 rel ≤ 7.962e-3）；新增 `prelu` / `upsample_linear1d` / `outer` / `conv3d` 整块 patch lowering、`sdpa` enable_gqa no-op 放宽、GLM 静态单图包装与常量广播 Add/Sub 修复，注册表 396→405 键；全量 668 passed、selfcheck ALL GREEN 3 项（742.3s，单测 729.4s） | `docs/x49_ocr_document_2026-12-19.md` |
| X48 | torchvision 经典 / 现代视觉架构 21 模型整模型全 NPU：AlexNet / VGG11-BN / DenseNet121 / SqueezeNet1.0 / ShuffleNetV2-x0.5 / MNASNet0.5 / EfficientNet-B0 / EfficientNet-V2-S / RegNetY-400MF / ResNeXt50 / WideResNet50-2 / ConvNeXt-Tiny / GoogLeNet / Inception-v3 / Swin-T / Swin-V2-T / ViT-B/16 / MaxViT-T / LRASPP / DeepLabV3 / FCN-ResNet50 **21/21 单段全 NPU 0 回退**（cos ≥ 0.9999990、maxabs ≤ 1e-2 或 rel ≤ 2.066e-3）；新增 `unflatten`/`swapaxes`/`zero` lowering、`adaptive_avg_pool2d` 输出大于输入、活视图 `zero_` 功能化，注册表 389→396 键；全量 653 passed、selfcheck ALL GREEN 3 项（676.0s，单测 664.0s） | `docs/x48_torchvision_2026-12-19.md` |
| X47 | 视觉骨干 / 深度 / 超分 / 视频编码器 12 架构整模型全 NPU：DPT / DepthAnything / Swin / Swin2SR / Timesformer / Cvt / PPLCNet / PPLCNetV3 / HGNetV2 / AIMv2 Vision / DINOv3 ViT / DINOv3 ConvNeXt **12/12 单段全 NPU 0 回退**（cos ≥ 0.9999997、maxabs ≤ 1.00e-3、rel ≤ 1.377e-3）；ConvTranspose bias 拆 Expand+Add、max_pool2d ceil_mode 尾部显式 Pad、tile 复用 repeat、meshgrid 多输出吸收 + getitem 重写，注册表 387→389 键；全量 613 passed | `docs/x47_vision_foundation_sweep_2026-12-19.md` |
| X46 | 音频 / 语音编码器 12 架构整模型全 NPU：wav2vec2 / hubert / wavlm / sew / sew_d / unispeech / unispeech_sat / wav2vec2_conformer / wav2vec2_bert / ast / whisper_encoder / speech_to_text_encoder **12/12 单段全 NPU 0 回退**（cos ≥ 0.9999997、maxabs ≤ 5.08e-4、rel ≤ 2.511e-3）；新增 `_weight_norm` 折叠、任意核均匀分组 conv1d、`avg_pool1d`/`glu`/`view_as`、dynamic linear bias、masked_fill lifted scalar、`to.device` int 保持与 unary 浮点传播，注册表 379→387 键；全量 601 passed | `docs/x46_audio_encoder_sweep_2026-12-19.md` |
| X45 | 视觉骨干 / 多模态视觉塔第二轮 15 架构整模型全 NPU：ConvNeXt / MobileNetV1 / MobileNetV2 / RegNet / ViT / ViT-MSN / SwiftFormer / SigLIP Vision / CLIP Vision / Chinese-CLIP Vision / AltCLIP Vision / MetaClip-2 Vision / CLIPSeg Vision / OwlViT Vision / OwlV2 Vision **15/15 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 4.01e-4、rel ≤ 1.042e-3）；新增 `conv2d.padding` overload lowering（`_lower_conv2d` 解析 stride/padding="valid" schema），注册表 378→379 键；全量 589 passed | `docs/x45_vision_layer_sweep_2026-12-19.md` |
| X44 | transformers 5.5.4 视觉架构 + xLSTM 14 架构整模型全 NPU：xLSTM / DeiT / BEiT / ConvNextV2 / SegFormer / PoolFormer / DINOv2 / SwinV2 / PVT / GLPN / FocalNet / MobileViT / LeViT / PVTv2 **14/14 单段全 NPU 0 回退**（cos ≥ 0.9999950、maxabs ≤ 1.67e-3、rel ≤ 7.180e-3）；零前端修改、零新增 lowering，注册表保持 378 键；全量 574 passed | `docs/x44_vision_arch_sweep_2026-12-19.md` |
| X43 | 遗留 / 多模态文本架构第四轮 6 架构整模型全 NPU：ProphetNet 整数输出 where 浮点中转、PegasusX lifted 标量 f64 常量链降级 + divide/negative 别名 + 0-D shape、Bros/Canine 整数-浮点混合算术 Cast、Canine `max_pool1d` 与整数 `remainder` 浮点中转、LayoutLMv3 `clip`/`t` lowering 与截断链浮点端口，注册表 366→378 键；ProphetNet / PegasusX / BigBirdPegasus / Bros / Canine / LayoutLMv3 **6/6 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 2.67e-4、rel ≤ 1.220e-3）；全量 560 passed | `docs/x43_more_text_sweep_2026-12-19.md` |
| X42 | 遗留文本架构第三轮 19 架构整模型全 NPU：ConvBERT `im2col` lowering、CTRL 标量 float64 常量链降级、SqueezeBERT grouped 1×1 conv1d、Nystromformer `max.default`/`min.default` 全归约，注册表 362→366 键；BigBird / ConvBERT / I-BERT / MobileBERT / ReMBERT / SqueezeBERT / Splinter / Nystromformer / BioGPT / CTRL / OpenAI-GPT / GPT-NeoX-Japanese / Megatron-BERT / MarkupLM / LUKE / LayoutLM / FSMT / PLBart / BlenderbotSmall **19/19 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 3.80e-4、rel ≤ 2.044e-3）；全量 554 passed | `docs/x42_legacy_text_sweep_2026-12-19.md` |
| X41 | 编码器-解码器（Seq2Seq）与遗留编码器整模型扫描：BART / Marian / mBART / M2M100 / Blenderbot / Pegasus（含交叉注意力）与 DeBERTa-v1 / CamemBERT / FlauBERT / XLM-RoBERTa / XLM-RoBERTa-XL / BertGeneration **12/12 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 3.02e-4、rel ≤ 1.342e-3）；现有 lowering 无需新增，注册表保持 362 键；全量 535 passed | `docs/x41_seq2seq_legacy_sweep_2026-12-19.md` |
| X40 | 编码器 / 遗留架构 Reformer（local）/ RoFormer / DeBERTa-v2 / MPNet / RoBERTa-PreLayerNorm / ELECTRA：修复 `_inline_grad_enabled_hops` 输出规格 `TensorArgument` 名称同步、新增 `reshape_as.default`/`reshape_as` 别名（注册表 360→362 键）、整数掩码链浮点端口传播（MPNet）、整数 `GatherElements` 经浮点中转（RoBERTa-PreLayerNorm）；**6/6 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 3.91e-4、rel ≤ 1.380e-3）；全量 523 passed | `docs/x40_encoder_arch_sweep_2026-12-19.md` |
| X39 | 杂项剩余架构 FNet / Chameleon / Gemma3n-Text：FNet 实数 2D DFT 改写成两路实数矩阵乘（`arange→mul→cos/sin` 表经 X25 `trig_fold` 静态折叠，上限放宽到 2M 元素）；新增 `multiply.Tensor`/`multiply.default` → Mul 别名；Chameleon 补 `vocabulary_map`、Gemma3n-Text 显式 `layer_types` + `num_kv_shared_layers=0`；**3/3 单段全 NPU 0 回退**（cos ≥ 0.9999887、maxabs ≤ 1.55e-3、rel ≤ 6.756e-3）；注册表 358→360 键，全量 515 passed | `docs/x39_misc_arch_sweep_2026-12-19.md` |
| X38 | 剩余 Decoder / Encoder 16 架构单段全 NPU：4D einsum 输出重排修复、bool lifted weight slice 内联 0/1 常量、掩码 sum→unsqueeze 浮点精度链、where `a*m+c*(1-m)` 稳定式与 f16 大负常量钳位；CodeGen / XLNet / ModernBERT / ModernBERTDecoder / BitNet / Helium / NanoChat / EuroBERT / GLM / DiffLlama / NomicBERT / ERNIE / MegatronBERT / ALBERT / GPT-Neo / XLM **16/16 单段全 NPU 0 回退**（cos ≥ 0.9999984、maxabs ≤ 2.72e-3、rel ≤ 1.872e-3）；全量 510 passed | `docs/x38_decoder_encoder_sweep_2026-12-19.md` |
| X37 | 状态空间 / 线性循环第三轮：视图 `copy_` 活性检测功能化、恒等原地权重写折叠、constant 负 padding（Slice 裁剪 + Pad）、`_MASK_USERS` 补 `aten.mul.Tensor`；Mamba2 x2 层、RWKV x2 层、Zamba v1 x3 层、RecurrentGemma（2 层 recurrent / 3 层含 attention）**5/5 单段全 NPU 0 回退**（cos ≥ 0.9999962、maxabs ≤ 3.03e-3）；全量 492 passed | `docs/x37_state_space_arch_sweep_2026-12-19.md` |
| X36 | SSM / 混合架构第二轮：新增 `movedim.int`/`movedim.intlist` → Transpose lowering（注册表 358 键）；Bamba x3、FalconH1、NemotronH x2、OlmoHybrid、Mamba(seq8)、FalconMamba(seq8)（Mamba 系配置 `use_associative_scan=False`）**9/9 单段全 NPU 0 回退**（cos ≥ 0.9999877、maxabs ≤ 1.90e-3）；全量 482 passed | `docs/x36_ssm_arch_sweep_2026-12-19.md` |
| X35 | `cumsum` 任意维（非末维 Transpose→MatMul(triu)→Transpose 回）+ `aten.concatenate.default` 别名；Zamba2 mamba+hybrid / hybrid2 **2/2 单段全 NPU 0 回退**（cos ≥ 0.9999956、maxabs ≤ 9.58e-4）；全量 469 passed、注册表 354→356 键 | `docs/x35_zamba2_cumsum_2026-12-19.md` |
| X34 | MiniMax（linear/full/两层混合，batched_mm）+ Jamba（mamba 两层 / attention+MoE 两层 / attention+mamba 两层）整模型全 NPU **6/6 单段全 NPU 0 回退**（cos ≥ 0.9999993、maxabs ≤ 8.69e-4）；全量 462 passed、注册表保持 354 键 | `docs/x34_hybrid_arch_sweep_2026-12-19.md` |
| X33 | 混合层整模型全 NPU：int64/int32→浮点 Cast、`slice_scatter` 任意 step（slice 语义钳位/空选择，仍单条 ScatterND）；Qwen3-Next / Qwen3.5-MoE linear+full 2 层与 Lfm2/Lfm2Moe conv+full 2 层、qwen3_next_linear_seq16 **5/5 单段全 NPU 0 回退**（cos ≥ 0.9999887、maxabs ≤ 2.68e-2、rel ≤ 8.57e-3）；全量 456 passed、注册表保持 354 键 | `docs/x33_hybrid_layers_2026-12-19.md` |
| X32 | Qwen3-Next / Qwen3.5-MoE `linear_attention`（GatedDeltaNet）整层全 NPU：视图 `copy_` 功能化 + `slice_scatter`/`select_scatter`→单条 ScatterND、`chunk_size` 按 seq 自适应、rank≥4 同形 Add 展平 / 3D Concat axis=2 转置、depthwise conv1d/eye/triu/tril；qwen3_next_linear / qwen3_5_moe_linear **2/2 单段全 NPU 0 回退**（cos 0.9999997、maxabs ≤ 4.35e-3）；全量 448 passed、注册表 345→354 键 | `docs/x32_linear_attention_2026-12-19.md` |
| X31 | 第三轮稀疏 MoE / MLA-DSA：多索引 scatter（静态 K 逐切片 one-hot union）、`full(-inf)` 等非有限常量钳位 ±30000、DSA bool 掩码链 `_MASK_USERS` 补 `select`/`alias`/`add`；deepseek_v3/dots1/glm4_moe_lite/hunyuan_v1_moe/minimax_m2/qwen3_next/qwen3_5_moe/glm_moe_dsa **8/8 单段全 NPU 0 回退**（cos ≥ 0.9999078、maxabs ≤ 4.91e-3）；全量 442 passed、注册表保持 345 键 | `docs/x31_moe_dsa_2026-12-19.md` |
| X30 | 分组路由 MoE / sparsemixer / MLA-MoE 稀疏层：`_lifted_weight_name` 权重 cast 透传、`scatter_.value`/`scatter.value` 数值 one-hot 掩码（±inf 钳位防 NaN）、`max.dim`/`min.dim` values+indices（min 走 Neg+ArgMax）、`concat.default` 别名、`_emit_argmax` keepdims=1 别名输出；glm4_moe/exaone_moe/solar_open/deepseek_v2/mistral4/ernie45_moe/phimoe **7/7 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 1.93e-4）；全量 432 passed、注册表 341→345 键 | `docs/x30_moe_sparse_routing_2026-12-19.md` |
| X29 | MoE 稀疏路由层（transformers `batched_mm`）：TopK indices 双输出 lowering + 吸收 values/indices 双 getitem、`masked_fill_` 原地掩码白名单、`_emit_clip` 单边界默认 min/max 修正；qwen2_moe/qwen3_moe/mixtral/olmoe/flex_olmo/afmoe/gptoss/lfm2_moe **8/8 单段全 NPU 0 回退**（cos ≥ 0.9999905、maxabs ≤ 1.73e-3）；全量 420 passed、注册表保持 341 键 | `docs/x29_moe_sparse_2026-12-19.md` |
| X28 | 复数 RoPE 实数化改写 + DeepSeek-V2 MLA dense 层：新增 `npux/frontend/complex_rope.py`（polar/view_as_complex/复数 mul/view_as_real → (real,imag) 实节点对）；deepseek_v2_dense 147 节点、cos 0.9999999/maxabs 1.54e-4 **单段全 NPU 0 回退**；全量 409 passed、注册表保持 341 键 | `docs/x28_complex_rope_2026-12-19.md` |
| X27 | decoder 第六轮（更多 MoE dense 层）：glm4_moe_dense（124 节点，cos 0.9999999/maxabs 1.61e-4）、ernie45_moe_dense（127，0.9999999/1.61e-4）、exaone_moe_dense（140，0.9999998/1.87e-4）**3/3 单段全 NPU 0 回退**；全量 406 passed、注册表保持 341 键 | `docs/x27_decoder_sweep_2026-12-19.md` |
| X26 | decoder 第五轮：deepseek_v3_dense（MLA + first_k_dense_replace=1，143 节点，cos 0.9999999/maxabs 1.54e-4）、qwen2_moe_dense（117，0.9999998）、ministral（124，0.9999998）、ministral3（127，0.9999999）、gemma4_text（201，0.9999951）、lfm2_attn（133，0.9999998）、xglm（68，0.9999999）**7/7 单段全 NPU 0 回退**；全量 403 passed、注册表保持 341 键 | `docs/x26_decoder_sweep_2026-12-19.md` |
| X25 | GQA kv=2 编译限制修复 + 静态 RoPE 表折叠：`expand_broadcast.py` 单侧 Expand 二元逐元素简化 + `trig_fold.py` 静态 sin/cos 子图折成 f32 常量表；exaone4_gqa（kv=2，140 节点，cos 0.9999968/maxabs 7.89e-4）与 glm4（kv=2/head_dim=16，147 节点，cos 0.9999110/maxabs 4.64e-3）**2/2 单段全 NPU 0 回退**；X24 基准复跑 14/14 无回归；全量 396 passed、注册表保持 341 键 | `docs/x25_gqa_trig_2026-12-19.md` |
| X24 | decoder 第四轮（现代 dense decoder 14 家族）：phi3/starcoder2/cohere2/granite/olmo3/gemma3_text/smollm3/seedoss/apertus/arcee/ernie45/jais2/hunyuan_dense/exaone4(kv4) **14/14 单段全 NPU 0 回退**（cos ≥ 0.9999963、maxabs ≤ 7.9e-3）；新增 `expm1` lowering（`Exp - 1`，Apertus 链）；记录 exaone4/glm4 的 GQA `UnrollPermuteDMA` 编译限制与 glm4 interleaved RoPE 精度待攻坚；全量 390 passed、注册表 339→341 键 | `docs/x24_decoder_sweep_2026-12-19.md` |
| X23 | decoder 第三轮 + f16 数值健壮性：falcon_mqa/falcon_nd/falcon_alibi/gpt_bigcode/persimmon/olmo/olmo2/bloom/gptj/mpt/gemma2 **11/11 单段全 NPU 0 回退**（cos ≥ 0.9999965、maxabs ≤ 5.2e-3）；前端补 `index.Tensor` None 占位、`broadcast_to` 别名、flatten 中间维、repeat rank 扩展、`pow.Scalar`、bf16 常量子图折叠、`_safe_f16_scalar`、`to(bool)` 数值语义、`where.ScalarSelf` 参数顺序修复、导出图 DCE、`rmsnorm_scale.py` 幂次缩放（k=8）；全量 375 passed、注册表 336→339 键 | `docs/x23_decoder_sweep_2026-12-19.md` |
| X22 | 运行时整数索引下沉 + decoder 第二轮：`index_select` / `index.Tensor` 单索引任意秩 / 2D 满秩双索引改在设备端算 i32 线性索引并 `Gather`（8 种写法 0 回退、maxabs ≤ 5.3e-4，剩余多索引形态保留统一诊断）；新 decoder 架构 Gemma / GPT-NeoX / Phi / Cohere / StableLM / Falcon **6/6 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 3.4e-3）；Falcon 修导出期 `_force_no_vmap_masks` 关掉掩码构造的 `torch.vmap`（导出后原样还原）、`aten.numpy_T` lowering、数值掩码模式 bool 常量 `lift_fresh_copy` 内联；全量 357 passed、注册表 334→336 键 | `docs/x22_runtime_index_decoder_2026-12-19.md` |
| X21 | decoder 类架构扫：llama 1/2 层（GQA 4q/2kv + RoPE）、llama KV cache 解码步（`DynamicCache` past 8 + 1 token）、`BartDecoder`（cross-attn + encoder mask）、Qwen2 / Qwen3 / Mistral / OPT **8/8 单段全 NPU 0 回退**（cos ≥ 0.9999997、maxabs ≤ 3.2e-4）；修 `wrap_with_set_grad_enabled` HOP 内联、`aten.diff` lowering + `cumsum` 数值掩码通道、sin/cos 象限归约多项式近似、`_emit_neg` 对 Slice 输入改落 `Subtract(0, x)` 绕开 vpux `UnrollPermuteDMA`；「运行时整数索引不下沉」显式诊断（`runtime_index_fallbacks`）；全量 338 passed、注册表 330→334 键 | `docs/x21_decoder_sweep_2026-12-18.md` |
| X18 | 显式 padding `attention_mask` 下沉：`index.Tensor` 常量索引内联成 i32 Gather、恒真 `and` 链消去、bool 端口归一浮点、搬数据层继承输入精度；BERT-tiny 左右 padding 与 masked attention 单 block **3/3 单段全 NPU 0 回退**；全量 316 passed | `docs/x18_padding_mask_2026-12-18.md` |
| X20 | 六架构族压力扫：roberta（浮点位置 id 链）/ whisper（conv1d im2col 维度 + 同名 Slice 撞车）/ swin（单索引 Gather + adaptive_avg_pool1d）/ convnext / mobilenet **5/6 单段全 NPU 0 回退**；t5 前端 0 回退但卡 vpux `TileActShaveKernelTask`；修 `to(long)` 在设备上不截断（Mod/Sub 真截断）、Cast 折叠整数枚举、索引 Cast 形状；全量 326 passed、注册表 330 键 | `docs/x20_arch_sweep_2026-12-18.md` |
| X19 | 跨架构族摸底：BERT token_type_ids、DistilBERT（无 token_type）、GPT-2 causal（Conv1D 转置权重 + 空 `past_key_values` Concat）、ViT（patch-embed Conv2d + cls/pos 嵌入）；修「Concat 遇零元素常量 / 空 `empty` 张量」与 `_eval_int_const` 的 `expand(-1)`/`empty` 求值；**4/4 单段全 NPU 0 回退**；全量 322 passed、注册表 318 键不变 | `docs/x19_hf_arch_2026-12-18.md` |
|---|---|---|
| G1 | SDXL 23 段整条 UNet 全 NPU，thin vs 旧运行时 maxabs=0 / cos=1.0 | `docs/g1_whole_unet_npu_2026-12-18.md` |
| G2 | CPU 算子 54→73（+19 长尾），4 模型 IR 算子 39/39 支持、节点覆盖 100% | `docs/g2_op_coverage_2026-12-18.md` |
| G3 | Swin-T 折叠 3608→682；动态 batch/seq 分桶；If/Loop/Scan 显式拒绝+CPU 回退 | `docs/g3_dynamic_shape_control_flow_2026-12-18.md` |
| G4 | 权重入口直接化：原生权重挂载（safetensors/pth/gguf）、无 `weights.bin`、NPU/XPU 共用共享池 | `docs/g4_native_weights_2026-12-18.md` |
| G5 | 无 profile 新模型自动采集 profile + 指纹缓存，相对 oracle 差距 6.94%（≤10%） | `docs/g5_auto_route_2026-12-18.md` |
| G6 | 历史泛化回归矩阵 **24/24** 全绿（ONNX 清理前）；清理后以原生 IR/原生权重 + 单测为回归面 | `docs/g6_generalization_matrix_2026-12-18.md` |
| G7 | README/使用指南、支持/不支持清单、三行示例 | 本文 + `docs/usage.md` |
| 清理 | 删除自研 OpenCL GPU 后端与离线 QDQ 实验，保留 SDXL PyTorch XPU 并行 | `docs/cleanup_gpu_qdq_2026-12-18.md` |

## XPU 生态接入 X1–X6（2026-12-18 全部完成）

| 项 | 内容 | 记录 |
|---|---|---|
| X1 | ATen lowering 注册表 + 三基准模型（TinyConvBlock 6/6、TinyResBlock 7/7、TinyDecoderBlock 24/24 全 NPU），逐 op 能力检查/回退原因 | `docs/x1_lowering_report_2026-12-18.md` |
| X2 | `TorchExportRunner 2.0`：参数预置、fallback 整段 FX 执行、边界 staging 与 `last_trace`、进程内编译缓存、失败全 fallback | `docs/x2_runner_report_2026-12-18.md` |
| X3 | 权重/内存约束：host 共享视图零副本、非连续临时拷贝编译后释放、磁盘零权重写入、dtype 守卫 | `docs/x3_weights_memory_report_2026-12-18.md` |
| X4 | 动态 shape 分桶与缓存、超桶回退、控制流 eager 回退、静态 runner 可读错误、边界语义 | `docs/x4_dynamic_report_2026-12-18.md` |
| X5 | `torch.compile(model, backend="npux")` 自动接入、失败安全回退、ComfyUI 通用节点 `NPUXGenericTorchRunner`、embedded XPU `NPU→XPU→NPU` | `docs/x5_compile_backend_report_2026-12-18.md` |
| X6 | `bench/torch_xpu_matrix.py`：CPU/XPU × 四基准 × 静态/动态 **16/16** 全绿；矩阵 JSON 与收口报告 | `docs/xpu_integration_report_2026-12-18.md` |
| X7 | 扩大算子覆盖：ATen lowering 注册表 148→206 键，探针 80 用例覆盖率 43.8%→**87.5%**，新算子逐项过 NPU 编译标定 + 数值对拍 | `docs/x7_op_coverage_report_2026-12-18.md` |
| X8 | bool 掩码链路（数值 0/1 改写 where/masked_fill/比较）+ split/index_select/多输出 values 吸收，覆盖率 87.5%→**95.0%** | `docs/x8_coverage_report_2026-12-18.md` |
| X9 | 真实 attention 掩码链（长度掩码 → 取反 → masked_fill → softmax → @v）整段 8 节点上 NPU，cos 0.9999999；ComfyUI 风格 `mask==0` 同样全段 NPU | `docs/x9_attention_mask_2026-12-18.md` |
| X10 | `linalg_vector_norm` 改走 `Sqrt(ReduceSum(x²))` 绕开 vpux 建不出的 `ReduceL2`，补 `expand_as`；探针 **97.5%**、partial 清零 | `docs/x8_coverage_report_2026-12-18.md` |
| X11 | SDPA 支持 causal 与 float/bool attn_mask；修 `ge/le` 极性与等号 0.5、IR 非标量隐式广播两个真 bug；探针 **97.6%**（82 用例） | `docs/x11_sdpa_mask_2026-12-18.md` |
| X12 | `gather`→IR `GatherElements`（int64 字面量索引内联成 i32 权重）、`f32↔f16` 跨精度 `Cast`；探针 82 用例 **100.0%**（82/82，partial/fallback 全 0） | `docs/x12_gather_cast_2026-12-18.md` |
| X13 | 真实模型用法口径扩覆盖：新建 64 用例探针（46.9%→**98.4%**），补统计/形状族/conv1d/上采样/pad 模式/ceil 池化/cumsum；注册表 230→281 键，全量 295 passed | `docs/x13_op_coverage_2026-12-18.md` |
| X14 | 整块结构覆盖：12 个真实 block 探针 **100%**（首测 83.3%），补 SDPA 3D、修 non-persistent buffer 常量解析；`fill_` 视图原地写明确拒绝；全量 302 passed | `docs/x14_block_coverage_2026-12-18.md` |
| X15 | 常量视图原地写下沉：`zeros→select→fill_` 的写折叠进常量基张量、`fill_` 降成 Slice+Squeeze，BERT 掩码 attention 真实写法整块全 NPU；探针 12/12、全量 303 passed | `docs/x15_inplace_mask_2026-12-18.md` |
| X16 | `adaptive_avg_pool2d` 任意输出尺寸：整除走 AveragePool、非整除逐箱 Slice+ReduceMean+Concat；真实用法探针 64/64 = 100%，全量 306 passed | `docs/x16_adaptive_pool_2026-12-18.md` |
| X17 | 真实第三方模型整网：ResNet18 / MobileNetV3-Small / BERT-tiny **3/3 单段全 NPU 0 回退**；补 22 个原地变体别名、扩 bool 掩码白名单、收紧索引吸收规则；全量 311 passed | `docs/x17_real_models_2026-12-18.md` |

## 安装与跑通

环境要求：Windows + Intel Meteor Lake NPU（已安装 NPU 驱动）；Python ≥ 3.10。

```powershell
git clone https://github.com/Jianmiao/npux.git
cd npux
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,formats,hf]"
.\.venv\Scripts\python.exe examples\mlp_e2e.py          # 最小端到端 + numpy 对拍
.\.venv\Scripts\python.exe -m pytest tests               # 274 passed
```

运行时（`npux/`、`examples/`、`tests/`）不 import、不加载 OpenVINO runtime 或任何外部图推理 runtime。
NPU 编译仅借 Intel VCL 编译器独立组件 `openvino_intel_npu_compiler_loader.dll`（不经过 `ov::Core`/NPU plugin；
可用 `OV_NPU_LIBS` 指向系统或独立安装目录）。`bench/` 里的历史对照脚本可能使用 OpenVINO 作为离线尺子，
不属于推理链路。`models/` 与 `bench/artifacts/` 下的测试模型、中间张量和生成的 blob 属于本地运行产物，不入库。

真实 HF 权重验证（`bench/p6_hf.py`）会读取 `bench/artifacts/hf/` 下三个 tiny checkpoint：
`tiny-random-LlamaForCausalLM`、`tiny-Qwen2ForCausalLM-2.5`、`tiny-random-BertModel`。
目录不存在时先用 `huggingface_hub.snapshot_download` 拉取（bert 仓库需额外拉 `pytorch_model.bin`
再转 safetensors，脚本头注释有说明）。

## 用法

### Python API

```python
import numpy as np
import npux as nf

# 权重容器 + 架构构造器（safetensors / pth / gguf）
# 也可用 npux.ir.GraphBuilder 直接构图，或 npux.frontend.torch_export.TorchExportRunner 接 PyTorch 模型
m = nf.load(
    "bench/artifacts/p2/llama_tiny.safetensors",
    config=dict(model_type="llama", hidden_size=32, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2,
                intermediate_size=64, rms_norm_eps=1e-6),
    device="npu", buckets=[16, 32, 64, 128],
)
m.warm_buckets()
out = m.run({"hidden": np.random.randn(1, 40, 32).astype(np.float32)})
print(m.summary())
```

- `device="auto"`：按能力表逐算子选端；一段能整体落 NPU 就不切。
- `m.run(feeds, copy_output=False)`：返回 NPU IO 槽位视图，省一次输出拷贝；视图只在下一次
  run 前有效，跨轮保留请用默认 `copy_output=True`。
- 超最大桶：默认按真实长度现建 CPU 图跑完（`stats["overflow_cpu"]` 计数）；
  `NPUX_NO_OVERFLOW=1` 恢复严格报错。
- 显存/内存预检：`NPUX_MEM_LIMIT_GB`（默认 4 GiB），超限在编译前拒绝并给数字。

### 通用 WeightPack + CLI / HTTP

```powershell
# 原生 IR graph.json → 动态 blob/pool → WeightPack
.\.venv\Scripts\python.exe -m npux.dynamic.cli export-graph model.graph.json --out-dir out\pack_my `
    --name my_model --architecture my-arch --weight-dtype float16

# 多段自研 IR graph.json → 单个 WeightPack（段间按张量名连线）
.\.venv\Scripts\python.exe -m npux.dynamic.cli export-segments --out-dir out\pack_dag `
    --segment seg_a=seg_a.json --segment seg_b=seg_b.json --name my_dag

# 查看 / 校验
.\.venv\Scripts\python.exe -m npux.dynamic.cli info out\pack_my\pack.json
.\.venv\Scripts\python.exe -m npux.dynamic.cli validate out\pack_my\pack.json

# 独立推理：默认 NPU，可指定 CPU 或逐段 npu/cpu 混合 plan，失败自动回退 CPU
.\.venv\Scripts\python.exe -m npux.dynamic.cli run out\pack_my\pack.json `
    --input x=in\x.npy --out out\y.npy --repeat 3
.\.venv\Scripts\python.exe -m npux.dynamic.cli run out\pack_dag\pack.json `
    --plan '{"default":"npu","segments":{"seg_b":"cpu"}}' --fallback cpu `
    --input x=in\x.npy --out out\y.npy

# 自动路由：按 S5 代价模型 + 实测 profile 自动选设备
.\.venv\Scripts\python.exe -m npux.dynamic.cli run out\pack_dag\pack.json `
    --plan auto --fallback cpu --input x=in\x.npy --out out\y.npy

# 缺 profile 的未知模型：--plan auto 默认自动采集并写 profile.json；可显式预热或关闭
.\.venv\Scripts\python.exe -m npux.dynamic.cli profile out\pack_dag\pack.json `
    --input x=in\x.npy --devices npu,cpu --repeat 3 --warmup 1
.\.venv\Scripts\python.exe -m npux.dynamic.cli run out\pack_dag\pack.json `
    --plan auto --no-auto-profile --input x=in\x.npy --out out\y.npy

# 本机 HTTP 服务（GET /health、GET /info、POST /run；同样支持 --plan / --fallback）
.\.venv\Scripts\python.exe -m npux.dynamic.cli serve out\pack_my\pack.json --port 8765 --plan cpu
```

Python 侧可直接用 `WeightPack`、`SegmentGraph`、`IRSegmentExecutor`、`build_segment_pack` 和
`run_pack` 组合跨设备 DAG；原生挂载用 `NativeWeightSource` / `WeightPack.mount_native()` /
`build_dynamic_graph(..., native_source=..., native_names=...)` / `DynamicModelRuntime(native_weights=...)`。
打包格式、SegmentGraph / RoutePlan、跨设备执行、代价模型与 G1–G6 记录见：
[docs/usage.md](docs/usage.md)、[docs/generic_weightpack_phase1_2026-12-18.md](docs/generic_weightpack_phase1_2026-12-18.md)、
[docs/generic_weightpack_phase2_2026-12-18.md](docs/generic_weightpack_phase2_2026-12-18.md)、
[docs/auto_route_plan_2026-12-18.md](docs/auto_route_plan_2026-12-18.md)。

### 示例：mobilenetv2 与 SDXL

- **mobilenetv2 / 历史 ONNX 基准**：ONNX 模型资产已随 ONNX 入口清理移除，历史记录保留在 docs 与 git 历史；当前可跑示例见 `examples/mlp_e2e.py`、`bench/poc_torch_export_npu.py`。
  `export-graph → validate → run --plan auto`，以及 `--plan` 混合路由和原生挂载（无 `weights.bin`）。
- **SDXL**：按 `docs/usage.md` 第 4 节安装 ComfyUI 插件（`comfy_plugin/ComfyUI-NPUX/`），
  或直接运行 `bench/verify_sdxl_whole_unet_npu.py` 对 136×240 动态索引跑完整 23 段 UNet（含 middle_block + up）。

### ComfyUI 插件（SDXL，NPU + GPU 并行）

插件位于 `comfy_plugin/ComfyUI-NPUX/`：把整个目录复制到 ComfyUI 的 `custom_nodes/` 下，
复制 `npux_config.example.json` 为 `npux_config.json` 并填写本机路径后重启 ComfyUI。
prestartup 会把 136×240 动态索引转成带 skip 接线的通用 `SegmentGraph`，
NPU 采样与 hybrid 前缀切分走 `SDXLThinRuntime` 薄适配层执行。

- `NPUXLoadSDXL`：从共享 DRAM 池加载 SDXL UNet，输出 `MODEL / CLIP / VAE`。
- `NPUXSetMode` / `NPUXSampler`：在界面中控制 `enable_npu` 与 `npu_gpu_parallel`。
- `NPUXStatus`：查看共享池、驻留图与混合切分状态。
- `NPUXGenericTorchRunner`：通用节点，把注册的普通 torch 图像子模块包成
  `TorchExportRunner` 或 `torch.compile(backend="npux")`（`npux_generic_torch.py`，
  不依赖 ONNX/OpenVINO，不写 QDQ/权重副本）。

详细安装、配置项、节点说明与性能记录见
[comfy_plugin/ComfyUI-NPUX/README.md](comfy_plugin/ComfyUI-NPUX/README.md)。

## 性能：NPUX 五模型实测

`bench/p3_regression.py` 在本机跑五模型 CPU/NPU 回归（同进程中位，完整表见
[docs/performance.md](docs/performance.md)）：NPU 相对 CPU 参考实现快 **8.97–15.95×**。
resnet18 2.999 ms（CPU 29.968）、mobilenetv2 1.915 ms（30.537）、bert-base 14.616 ms（202.580）、
whisper-tiny-encoder 33.161 ms（297.506）、qwen2.5-0.5b-prefill 38.495 ms（589.207）；
NPU 输出余弦均 ≥0.999984。历史外部 runtime 对照脚本与结果已移出当前仓库，只保留在 git 历史。

## 覆盖率与异常语义

```powershell
.\.venv\Scripts\python.exe -m npux.coverage path\to\model.graph.json
.\.venv\Scripts\python.exe -m npux.coverage --types a.graph.json b.graph.json --probe bench\p1_corpus.json
```

- `GridSample` / `NonZero` / `NonMaxSuppression` 是本机 NPU 的硬限制（vpux 无层或真值不可得），
  已在 `docs/coverage_gap.md` 标清，不计入分母造假。
- 三端都不支持的算子直接报 `没有后端支持算子 X`，不静默降级。
- 部分算子缺实现时会真实混合：Abs→Relu→Abs→Add 切成 `cpu(1) → npu(1) → cpu(1) → npu(1)`，
  该 `abs_relu` 探针作为 `expected_fallback` 记录在 G6 矩阵中。

## 复现与基准

```powershell
.\.venv\Scripts\python.exe bench\p3_regression.py         # 五模型 × cpu/npu，退出码 0 为绿
.\.venv\Scripts\python.exe bench\p2_formats.py            # 四格式端到端
.\.venv\Scripts\python.exe bench\g6_matrix.py --reps 3    # G6 泛化回归矩阵（24 cells）
.\.venv\Scripts\python.exe bench\selfcheck.py             # 快检
.\.venv\Scripts\python.exe bench\selfcheck.py --full      # 全量自检（发布闸）
.\.venv\Scripts\python.exe -m pytest tests                # 148 项
.\.venv\Scripts\python.exe bench\torch_xpu_matrix.py --fallbacks cpu --iters 5
D:\ComfyUI_windows_portable_intel\python_embeded\python.exe bench\torch_xpu_matrix.py --fallbacks cpu,xpu --iters 5 --json docs\x6_matrix_2026-12-18.json
D:\ComfyUI_windows_portable_intel\python_embeded\python.exe bench\x5_comfyui_npux_demo.py
```

每个基准脚本会落一份同名 `.json`，数字以文件为准；进度与取舍记录在
[docs/roadmap.md](docs/roadmap.md)。

## 结构

```
npux/
  vcl.py            IR → blob，直调 openvino_intel_npu_compiler_loader.dll
  zero.py           blob → NPU，走 ZE_extension_graph DDI
  loader.py         nf.load 统一入口、桶化、内存预检、溢出回退
  frontend/         torch.export 前端、IR 导出、图重写、RNN 分解、架构构造器
  backends/         npu / cpu
  schedule/         代价模型与 DP 切分
  diffusion/        SDXL 动态 UNet、共享权重池、分段/布局/LoRA
  dynamic/          WeightPack、NativeWeightSource、SegmentGraph、RoutePlan、CLI、HTTP、ComfyUI hooks
comfy_plugin/
  ComfyUI-NPUX/     ComfyUI 插件：prestartup、节点、配置模板（SDXL GPU 分支走 PyTorch XPU）
bench/              可复现脚本与结果（含 g6_matrix.py）
docs/               usage、roadmap、goal、generalization_plan、g1–g6 验收记录、coverage_gap、performance
tests/              148 项单测
```

## 已知限制

- 通用路径的自动 RoutePlan 已接 S5 代价模型 + 自动 profile（`--plan auto` 缺 profile 的未知模型自动采集，
  模型指纹校验缓存；首次采集约 0.26s/2 段，之后复用）；CPU 段执行依赖 pack 内保留的自研 IR
  `ir/*.json`（旧 Phase 1 pack 没有 IR，只能走 NPU）；当前 DP 按拓扑序串行决策，尚未建模并行分支并发。
- SDXL ComfyUI 插件已接入 `SDXLThinRuntime` 薄适配层，但仍绑定单一 SDXL checkpoint、单一共享池与
  240×135 latent（1080×1920 竖图）；换 checkpoint/LoRA 需要重新建池并重启 ComfyUI。
- Meteor Lake NPU **不支持动态 shape**，必须 bucketing；桶外默认回 CPU；If/Loop/Scan 走 CPU 回退。
- `GridSample` / `NonZero` / `NonMaxSuppression` 为 NPU 硬限制；blob 只能用同一代编译器产
  （compatibility_string `compiler=8.4;npu=3720`）；NPU IO 不吃 int64，边界统一转 int32 再转回。
- `torch.compile` 捕获遵循 PyTorch 设备规则：模型权重在 CPU 而输入为 XPU 张量时会先报设备不匹配；
  推荐 CPU 输入 + `options={"fallback_device": "xpu"}`（已实测），或模型与输入同设备后再编译。
- 四基准是毫秒级微型模型：NPU 段稳态约 0.9–2.4 ms、边界开销约 0.02–0.58 ms、staging 峰值 96 B–6 KB，
  该量级下纯 CPU/XPU eager 仅 0.06–1.1 ms，延迟优势不成立（受 NPU 调度/同步地板支配），真实收益应在
  大模型上验证；本矩阵的门禁是正确性、零权重副本/零磁盘写入与稳定回退，不宣称微型模型加速。
- 自研 OpenCL GPU 后端与离线 QDQ 实验已移除：`device="gpu"` 不再支持，默认路径不会生成 int8 权重副本；
  SDXL 并行中的 GPU 分支仍走 PyTorch XPU。ONNX 入口、`.onnx` 加载、ONNX 版 Qwen3.5 图生成与全部 `.onnx`
  资产已删除；外部模型请走原生 IR（`GraphBuilder`）或 PyTorch `torch.export` 桥接。
- 单个 `Model` 不是线程安全的：命令列表与 IO 槽位复用，多线程请各自 `nf.load` 一份。
- 不重写 vpux 编译器、不改驱动/固件；blob 逆向结论见 `docs/blob_re.md`。
- 显式 padding mask（X18）：X17 的 BERT 只喂 `input_ids`，真实推理会传 `attention_mask`，导出一条 `to(bool) → new_ones → ge(arange) → and → index → and → expand → sdpa` 的链。`index` 的索引全是 arange 常量，直接算成 i32 权重做一次 `Gather`，不下沉运行时整数索引；`ones & x` 这类恒真项在 lowering 期消失（vpux 会把常量折成 f32，留着就和 f16 掩码撞型）；另外修了四处精度问题：bool 端口写成 BOOLEAN 编译器直接找不到类型、搬数据层按 weight_dtype 绑输出把整数/掩码精度改掉、段边界 Parameter 还是 f16、`TensorSpec` 和图里端口精度不一致。结果 3/3 单段全 NPU（BERT 左右 padding cos≈0.9999998、maxabs 2.4e-4；masked attention 1.3e-3），全量 316 passed，注册表 305→318。
- 六架构压力扫（X20）：换六个结构差异更大的族——RoBERTa（`ne→to(long)→cumsum→type_as` 的位置 id 链）、Whisper encoder（conv1d + 正弦位置编码）、Swin-tiny（`bias_table[view]` 单索引 Gather + 窗口切分）、ConvNeXt、MobileNetV2、T5 encoder（相对位置分桶 + LayerNorm 前置）。挖到的都是真 bug：① `_add_slice_op` 默认把输出落成节点名，conv1d 一次发三个 Slice 就重名，vpux 报「Attempt to access node N that not in graph」；② 修完层名暴露 conv1d im2col 的 MatMul 维度本来不成立（此前没有真实模型走过 conv1d），按 `(N,n_win,C·k)@(C·k,out_ch)` 重写；③ 4D 位置 id 链必须整条走浮点、只在 Gather/Embedding 消费端补 `Cast to=6`；④ `_const` 写入精度（i64 降 i32）必须与端口声明一致；⑤ `_assert_tensor_metadata` 断言节点让上游被误判成段输出（T5 多出 10 个 Result），分区侧加 `ignored_users` + 输出只保 `USER_OUTPUT`；⑥ 回归门禁抓到 `to(long)` 在设备上根本没截断（vpux 把 `Convert(f32→i32→f32)` 折成恒等），改成 `x − fmod(x,1)`。结果 5/6 单段全 NPU（cos ≥ 0.9999998），T5 前端 0 回退但卡 `TileActShaveKernelTask`，微图等价结构全通过，判定编译器限制。全量 326 passed，注册表 318→330。
- 音频 / 语音编码器整模型扫描（X46）：`bench/x46_audio_encoder_sweep.py` 覆盖 wav2vec2 / hubert / wavlm / sew / sew_d / unispeech / unispeech_sat / wav2vec2_conformer / wav2vec2_bert / ast / whisper_encoder / speech_to_text_encoder **12/12 单段全 NPU 0 回退**（cos ≥ 0.9999997、maxabs ≤ 5.08e-4、rel ≤ 2.511e-3），`compile_errors={}`。本轮按架构补齐通用 lowering：`_weight_norm` 静态权重折叠 + 任意核大小均匀分组 conv1d、`avg_pool1d`、`glu`、`view_as`、`linear` 动态 bias（cat→chunk→getitem 打包参数经 Gemm+Expand+Add）、`masked_fill` 标量 lifted 常量 value、`to.device` 同整数 dtype 保持 i32 端口、unary 透传浮点位置链；注册表 379→**387** 键。边界：CLAP 音频分支小配置构造/窗口相对位置维度不匹配，未纳入；data2vec_audio 在 transformers 5.5.4 不存在。`bench/x46_audio_encoder_sweep.py`；全量 601 passed、selfcheck ALL GREEN 3 项（509.8s，单测 501.7s）、报告 `docs/x46_audio_encoder_sweep_2026-12-19.md`。

- OCR / 文档视觉架构整模型扫描（X49）：`bench/x49_ocr_document_sweep.py` 覆盖 donut_swin / pix2struct_vision / pp_ocrv5_mobile_rec / pp_ocrv5_server_rec / uvdoc / got_ocr2_vision / florence2_vision / glm_ocr_vision / lighton_ocr_vision **9/9 单段全 NPU 0 回退**（cos ≥ 0.9999890、maxabs ≤ 1e-2 或 rel ≤ 7.962e-3），`compile_errors={}`。本轮补齐：`ir_export.py` 常量全形状 + Reduce 衍生小张量广播 Add/Sub 改显式 Reshape+Tile（修 pix2struct VPUX ConvertReduceSum/GroupConv 报错）；`aten_lowering.py` 新增 `prelu`（标量 LeakyRelu / 逐通道分解）、`upsample_linear1d`（复用 `_lower_upsample` 线性 Resize）、`outer`（Reshape+Expand+Mul）、`conv3d` 整块 patch 等价 MatMul、`sdpa` `enable_gqa=True` 在 head 数一致时按 MHA 放行；GLM-OCR 用固定单图 grid 的静态包装绕开 torch.export 数据依赖 `.tolist()`/split guard（CPU maxdiff 0.0、NPU cos 0.9999999、maxabs 4.36e-5）；注册表 396→**405** 键。边界：GLM 多图动态 grid 未下沉、conv3d 仅整块 patch、真实 GQA kv 重复未实现、got_ocr2 maxabs 2.16e-2（rel 7.96e-3 通过 OR 口径）。`bench/x49_ocr_document_sweep.py`；全量 668 passed、selfcheck ALL GREEN 3 项（742.3s，单测 729.4s）、报告 `docs/x49_ocr_document_2026-12-19.md`。
- torchvision 经典 / 现代视觉架构整模型扫描（X48）：`bench/x48_torchvision_sweep.py` 覆盖 AlexNet / VGG11-BN / DenseNet121 / SqueezeNet1.0 / ShuffleNetV2-x0.5 / MNASNet0.5 / EfficientNet-B0 / EfficientNet-V2-S / RegNetY-400MF / ResNeXt50 / WideResNet50-2 / ConvNeXt-Tiny / GoogLeNet / Inception-v3 / Swin-T / Swin-V2-T / ViT-B/16 / MaxViT-T / LRASPP / DeepLabV3 / FCN-ResNet50 **21/21 单段全 NPU 0 回退**（cos ≥ 0.9999990、maxabs ≤ 1e-2 或 rel ≤ 2.066e-3），`compile_errors={}`。本轮补齐：`unflatten`/`swapaxes`/`zero` lowering；`adaptive_avg_pool2d` 支持输出大于输入（AlexNet/VGG 小输入 6×6 / 7×7 分箱）；`_has_live_view_inplace_copy` 扩展到活视图 `zero_` 触发功能化，修掉 Swin V2 `clone(qkv_bias)` key 段清零被 DCE 误删的语义 bug（随机 bias 下 cos 0.99992 / rel 1.6% → 修复后 cos 0.9999997 / rel 6.59e-4）；注册表 389→**396** 键。`bench/x48_torchvision_sweep.py`；全量 653 passed、selfcheck ALL GREEN 3 项（676.0s，单测 664.0s）、报告 `docs/x48_torchvision_2026-12-19.md`。
- 视觉骨干 / 深度 / 超分 / 视频编码器整模型扫描（X47）：`bench/x47_vision_foundation_sweep.py` 覆盖 DPT / DepthAnything / Swin / Swin2SR / Timesformer / Cvt / PPLCNet / PPLCNetV3 / HGNetV2 / AIMv2 Vision / DINOv3 ViT / DINOv3 ConvNeXt **12/12 单段全 NPU 0 回退**（cos ≥ 0.9999997、maxabs ≤ 1.00e-3、rel ≤ 1.377e-3），`compile_errors={}`。本轮按架构补齐通用 lowering：ConvTranspose bias 改走 Reshape→Expand→Add（VCL 第 3 输入端口是整型 output_shape）、max_pool2d `ceil_mode=True` 尾部显式 Pad(-30000)、`tile` 复用 repeat Tile lowering、`meshgrid` 多输出吸收 + getitem 重写成 Unsqueeze+Expand；注册表 387→**389** 键。边界：Hiera 单段全 NPU 但 VCL 编译报 `Failed to find BLOCKED for 0` 未纳入；VideoMAE/ViViT 因 conv3d 无 lowering 未纳入。`bench/x47_vision_foundation_sweep.py`；全量 613 passed、selfcheck ALL GREEN 3 项（539.9s，单测 531.5s）、报告 `docs/x47_vision_foundation_sweep_2026-12-19.md`。
- 视觉骨干 / 多模态视觉塔第二轮（X45）：`aten_lowering.py` 的 `_lower_conv2d` 扩展注册 `conv2d.padding` overload（schema `input, weight, bias, stride=[1,1], padding="valid", dilation=1, groups=1`，正确解析 stride 第 3 参、padding 第 4 参并映射 `"valid"`→`(0,0)`），解锁 SigLIP Vision 的 stride patch_embedding，注册表 378→379 键；ConvNeXt / MobileNetV1 / MobileNetV2 / RegNet / ViT / ViT-MSN / SwiftFormer / SigLIP Vision / CLIP Vision / Chinese-CLIP Vision / AltCLIP Vision / MetaClip-2 Vision / CLIPSeg Vision / OwlViT Vision / OwlV2 Vision **15/15 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 4.01e-4、rel ≤ 1.042e-3），`compile_errors={}`；边界 ViT-MAE rand/argsort 掩码链、VitDet VPUX reshape 校验、EfficientNet 小配置构造、MobileViTV2 im2col/col2im、GroupViT 数值不达标、SigLIP2 额外输入见报告。`bench/x45_vision_layer_sweep.py`；全量 589 passed（447.58s）、selfcheck ALL GREEN 3 项（465.0s）、报告 `docs/x45_vision_layer_sweep_2026-12-19.md`。
- 视觉架构 + xLSTM 整模型扫描（X44）：transformers 5.5.4 的 xLSTM（`qk_dim_factor=1.0, v_dim_factor=1.0`）与 13 个视觉架构 DeiT / BEiT / ConvNextV2 / SegFormer / PoolFormer / DINOv2 / SwinV2 / PVT / GLPN / FocalNet / MobileViT / LeViT / PVTv2 统一小配置扫描 **14/14 单段全 NPU 0 回退**（cos ≥ 0.9999950、maxabs ≤ 1.67e-3、rel ≤ 7.180e-3），`compile_errors={}`，**零前端修改、零新增 lowering**，注册表保持 378 键；BEiT 需 `use_absolute_position_embeddings=False`，LeViT/PVTv2 的 `mlp_ratio(s)` 需 int 列表，Hiera/Dinat/LayoutLMv2/DBRX/SwitchTransformers 边界见报告。`bench/x44_vision_arch_sweep.py`；全量 574 passed（418.53s）、selfcheck ALL GREEN 3 项（436.7s）、报告 `docs/x44_vision_arch_sweep_2026-12-19.md`。
- 遗留 / 多模态文本架构第四轮（X43）：`aten_lowering.py` 的 `_lower_where` 整数输出分支改浮点中转再 Cast 回 i32、`_float_port` 按节点 meta 判上游 i32；`_lower_binary` 对整数激活与浮点常量混合算术先 Cast 到 float32 并同步 `npux_float_dtype`；新增 `max_pool1d`（Unsqueeze→MaxPool→Squeeze）、`clip.default`/`clip.Tensor`（复用 clamp）、`t.default`/`t`（2D Transpose）、`negative.default`/`negative`/`divide.*`/`true_divide.*` 别名；`_lower_mod_scalar` 整数 remainder 走浮点 floor 余数再 Cast 回 i32；`_lower_to_layout` 的 float→int 截断分支显式设置 `npux_float_dtype`/`out_dtype`；`torch_export.py` 扩展 `_downgrade_scalar_f64_ops` 支持 lifted f64 常量占位符与标量 f64 算术链，`_build_npu_segment` 修复 0-D `()` shape 被 falsy 吞掉。`bench/x43_more_text_sweep.py` 覆盖 prophetnet / pegasus_x / bigbird_pegasus / bros / canine / layoutlmv3 **6/6 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 2.67e-4、rel ≤ 1.220e-3）；全量 560 passed、selfcheck ALL GREEN 3 项（401.3s）、注册表 366→378 键、报告 `docs/x43_more_text_sweep_2026-12-19.md`。
- 编码器-解码器与遗留编码器整模型扫描（X41）：`bench/x41_seq2seq_legacy_sweep.py` 首次纳入完整 encoder+decoder（decoder seq=6、交叉注意力），BART / Marian / mBART / M2M100 / Blenderbot / Pegasus **6/6 单段全 NPU 0 回退**；遗留 encoder-only DeBERTa-v1 / CamemBERT / FlauBERT / XLM-RoBERTa / XLM-RoBERTa-XL / BertGeneration **6/6 单段全 NPU 0 回退**（合计 12/12，cos ≥ 0.9999998、maxabs ≤ 3.02e-4、rel ≤ 1.342e-3）。本轮现有 ATen lowering 已完全覆盖，无需代码改动；注册表保持 362 键，Marian 小配置需显式 `pad_token_id` 在 vocab 内；Funnel/Tapas 因导出图 unbacked 符号形状、Longformer 因 `item()` 数据相关控制流暂未纳入（边界见报告）。全量 535 passed、报告 `docs/x41_seq2seq_legacy_sweep_2026-12-19.md`。
- 编码器 / 遗留架构（X40）：`torch_export.py` 的 `_inline_grad_enabled_hops` 在末尾按节点名同步 `graph_signature.output_specs[].arg`（torch 2.14 的 `TensorArgument(name=...)` 包装也要改名，否则 DCE 误删 Reformer 的 dropout 节点）；`aten_lowering.py` 的 `_lower_reshape` 新增 `reshape_as.default` / `reshape_as` 别名（注册表 360→362 键），`_lower_binary` / `_lower_cumsum` / `_same_shape_copy` / `_lower_to_layout` / `_lower_type_as` 补齐整数掩码链浮点端口传播（MPNet 的 f16+i32 常量撞型），`_lower_gather` 对整数 data 改成 Cast→GatherElements→Cast 回 i32 的浮点中转（vpux 直接跑 i32 GatherElements 产错值，RoBERTa-PreLayerNorm 的 token_type_ids gather 曾变 inf）。`bench/x40_encoder_arch_sweep.py` 覆盖 reformer / roformer / deberta_v2 / mpnet / roberta_prelayernorm / electra **6/6 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 3.91e-4、rel ≤ 1.380e-3）；全量 523 passed、报告 `docs/x40_encoder_arch_sweep_2026-12-19.md`。
- 杂项剩余架构（X39）：新增 `npux/frontend/fnet_fourier.py`，导出后把 FNet 默认路径 `aten.fft_fftn.default → aten.real.default`（实数 3D 输入，`dim=(1,2)`、`norm=backward`）改写为实部公式 `C_seq·x·C_hid − S_seq·x·S_hid` 的四次双操作数 einsum，其中 cos/sin DFT 矩阵由 `arange→unsqueeze→mul→cos/sin` 构造并由 `trig_fold.py` 静态折成常量权重（`_MAX_STATIC_ELEMS` 65536→2M，覆盖真实 FNet 512×768 表）；`aten_lowering.py` 新增 `multiply.Tensor`/`multiply.default` → `Mul` 别名（Gemma3n-Text `gelu * select`）；Chameleon 小配置需 `vocabulary_map={"<image>": ...}`、Gemma3n-Text 小配置需显式 `layer_types` 且 `num_kv_shared_layers=0`。`bench/x39_misc_arch_sweep.py` 覆盖 fnet / chameleon / gemma3n_text **3/3 单段全 NPU 0 回退**（107/142、191/245、517/644 ops；cos ≥ 0.9999887、maxabs ≤ 1.55e-3、rel ≤ 6.756e-3）；全量 515 passed、selfcheck ALL GREEN 3 项（324.4s）、注册表 358→360 键、报告 `docs/x39_misc_arch_sweep_2026-12-19.md`。
- 剩余 Decoder / Encoder 架构（X38）：`_lower_einsum` 修复 4D+ 输出重排（先 Reshape 回完整形状再 Transpose，修 XLNet `Transpose order rank 不匹配`）；`_lower_slice` 对 bool lifted weight（GPT-Neo `attention_bias` buffer）在 host 侧切片并内联 0/1 浮点常量，避免 vpux 折出 boolean 常量与 f16 Mul 撞型；新增 `_adopt_masked_sum` + `npux_float_dtype` 沿 to/unsqueeze/squeeze/same-shape copy 传播，`_lower_compare` 两侧整数都 Cast 且跳过已浮点化节点（修 XLM `ne→sum→unsqueeze` i32 与 f16 相减）；`_lower_where` 改 `a*m+c*(1-m)` 避免 c=-30000 时 `(a-c)*m` 吃掉小分数，`ir_export._const` 把超过 f16 最大值的常量夹到 ±30000（GPT-Neo `torch.finfo.min` 掩码）；`_MASK_USERS` 新增 `aten.slice.Tensor`/`aten.slice`/`aten.expand_as.default`/`aten.sum.dim_IntList`。`bench/x38_decoder_encoder_sweep.py` 覆盖 16 个架构 **16/16 单段全 NPU 0 回退**（cos ≥ 0.9999984、maxabs ≤ 2.72e-3、rel ≤ 1.872e-3）；全量 510 passed、selfcheck ALL GREEN 3 项（309.8s）、注册表保持 358 键、报告 `docs/x38_decoder_encoder_sweep_2026-12-19.md`。
- 状态空间 / 线性循环第三轮（X37）：`torch_export.py` 新增 `_has_live_view_inplace_copy`（仅基张量被图内其它节点/用户输出读取的视图 `copy_` 触发 `run_decompositions` 功能化，RWKV wkv 循环的 `output[:, t] = ...` 转成 `select_scatter` → 单条 `ScatterND`，此前会被死代码清理静默丢掉整条 wkv 分支）与 `_fold_identity_inplace_param_ops`（折叠 RWKV 首次 eval `_rescale_layers()` 留下的 `param.div_(1)`/`mul_(1)`，避免 linear 权重不再是 lifted parameter）；`aten_lowering._lower_pad_common` constant 分支支持负 padding（多轴 Slice 裁剪 + 正 padding Pad，全裁剪只发 Slice，修掉 RWKV `ZeroPad2d((0,0,1,-1))` 在 NPU Pad 上静默算错）；`_MASK_USERS` 增加 `aten.mul.Tensor`（RecurrentGemma `~reset * multiplier` 数值掩码链）。`bench/x37_state_space_arch_sweep.py` 覆盖 mamba2_2layer（287 节点/370 ops，cos 0.9999962、maxabs 6.15e-4）、rwkv_seq8（557/616，0.9999998、1.97e-4）、zamba_v1_3layer（627/860，0.9999998、2.48e-4）、recurrent_gemma_recurrent（255/394，0.9999998、2.78e-3）、recurrent_gemma_attn（368/550，0.9999998、3.03e-3）**5/5 单段全 NPU 0 回退**；全量 492 passed、selfcheck ALL GREEN（3 项 283.0s）、注册表保持 358 键、报告 `docs/x37_state_space_arch_sweep_2026-12-19.md`。
- SSM / 混合架构第二轮（X36）：新增 `_lower_movedim` 注册 `movedim.int` / `movedim.intlist`（source 抽出后按 destination 升序插回构造 perm，折叠为 Transpose，identity 退化为同形 copy），注册表 356→358 键；`bench/x36_ssm_arch_sweep.py` 覆盖 Bamba x3、FalconH1、NemotronH x2、OlmoHybrid、Mamba(seq8)、FalconMamba(seq8) **9/9 单段全 NPU 0 回退**（132~432 节点 / 198~554 ops；cos 0.9999877~0.9999999、maxabs ≤ 1.90e-3）；纯 Mamba/FalconMamba 需 `use_associative_scan=False`（默认导出含 functorch `_add_batch_dim`/`_remove_batch_dim` vmap 包装，PyTorch CPU fallback 侧也无法直接执行）；全量 482 passed、selfcheck ALL GREEN（3 项）、报告 `docs/x36_ssm_arch_sweep_2026-12-19.md`。
- Zamba2 混合架构全 NPU + 长尾算子（X35）：`_lower_cumsum` 支持任意维（非末维先 Transpose 到最后一维，MatMul(triu(ones)) 后转回，dim=0/1/2/3 均单测通过），`_lower_cat` 注册 `aten.concatenate.default` 别名；`bench/x35_zamba2_cumsum.py` 覆盖 zamba2_mamba_hybrid / zamba2_hybrid2 **2/2 单段全 NPU 0 回退**（375/497、422/560 ops；cos 0.9999956/0.9999958、maxabs 9.58e-4/6.37e-4）；全量 469 passed、注册表 354→356 键；报告 `docs/x35_zamba2_cumsum_2026-12-19.md`。
- MiniMax / Jamba 混合架构整模型全 NPU（X34）：`bench/x34_hybrid_arch_sweep.py` 覆盖 minimax_linear / minimax_full / minimax_hybrid2（`experts_implementation="batched_mm"`，默认 eager 路由会出 `argsort`/`histc`/`grouped_mm_fallback`）与 jamba_mamba2 / jamba_attn2 / jamba_mixed2 **6/6 单段全 NPU 0 回退**（108/128、154/200、253/316、357/513、185/255、272/392 ops；cos ≥ 0.9999993、maxabs ≤ 8.69e-4）；无新增 lowering、注册表保持 354 键；全量 462 passed、selfcheck ALL GREEN（3 项）、报告 `docs/x34_hybrid_arch_sweep_2026-12-19.md`。
- 混合层整模型全 NPU（X33）：`bench/x33_hybrid_layers.py` 覆盖 qwen3_next_hybrid2（linear_attention+full_attention 2 层）/ qwen3_5_moe_hybrid2 / lfm2_hybrid2 / lfm2_moe_hybrid2（conv+full_attention 2 层）/ qwen3_next_linear_seq16 **5/5 单段全 NPU 0 回退**（494/618、505/737、167/222、167/222、449/548 ops；cos 0.9999887~0.9999997、maxabs ≤ 2.68e-2、rel ≤ 8.57e-3）；新增 int64/int32→float32/float16 Cast lowering 与 `slice_scatter` 任意 step（`slice.indices` 语义、越界钳位、空选择 copy）支持，仍落单条 ScatterND；全量 456 passed、selfcheck ALL GREEN（3 项 233.8s）、注册表保持 354 键；报告 `docs/x33_hybrid_layers_2026-12-19.md`。
- Qwen3-Next / Qwen3.5-MoE `linear_attention`（GatedDeltaNet）整层全 NPU（X32）：`bench/x32_linear_attention.py` 覆盖 qwen3_next_linear / qwen3_5_moe_linear **2/2 单段全 NPU 0 回退**（321/396 ops cos 0.9999997 maxabs 2.88e-3；304/379 ops cos 0.9999997 maxabs 4.35e-3）；`slice_scatter`/`select_scatter` 改落单条 `ScatterND`（CPU 执行器 + x7 标定 26 条），GatedDeltaNet 视图 `copy_` 功能化 + `chunk_size` 按 seq 自适应到 2 的幂，rank≥4 同形 Add 展平与 3D Concat axis=2 转置 workaround；全量 448 passed、selfcheck ALL GREEN（3 项 217.1s）、注册表 345→354 键；报告 `docs/x32_linear_attention_2026-12-19.md`。
- 第三轮稀疏 MoE / MLA-DSA 全 NPU（X31）：`bench/x31_decoder_sweep.py` 覆盖 deepseek_v3/dots1/glm4_moe_lite/hunyuan_v1_moe/minimax_m2/qwen3_next(full_attention)/qwen3_5_moe(full_attention)/glm_moe_dsa **8/8 单段全 NPU 0 回退**（cos ≥ 0.9999078、maxabs ≤ 4.91e-3）；`_lower_scatter_value` 支持任意静态多索引（逐切片 one-hot 取 union），`_lower_const_fill` 非有限常量钳到 ±30000，`_MASK_USERS` 补 `select.int`/`alias.default`/`add.Tensor`；全量 442 passed、selfcheck ALL GREEN（3 项）、注册表保持 345 键；报告 `docs/x31_moe_dsa_2026-12-19.md`。
- 分组路由 / sparsemixer / MLA-MoE 稀疏层全 NPU（X30）：`bench/x30_decoder_sweep.py` 覆盖 glm4_moe/exaone_moe/solar_open/deepseek_v2/mistral4/ernie45_moe/phimoe **7/7 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 1.93e-4）；补齐 `_lifted_weight_name` 权重 cast 透传、`scatter`/`scatter_` 数值掩码（`-inf` 钳到 -30000 避免 inf×0=NaN）、`max.dim`/`min.dim` values+indices（min 走 Neg+ArgMax）、`concat.default` 别名、`_emit_argmax` keepdims=1 别名输出；全量 432 passed、selfcheck ALL GREEN（3 项 196.7s）、注册表 341→345 键；报告 `docs/x30_moe_sparse_routing_2026-12-19.md`。
- MoE 稀疏路由层全 NPU（X29）：`bench/x29_decoder_sweep.py` 走 transformers `batched_mm`，补齐 `topk` indices 双输出 lowering、topk values/indices 双 getitem 吸收、`masked_fill_.Scalar/Tensor` 数值掩码白名单、`_emit_clip` 单边界默认 min/max 修正；qwen2_moe/qwen3_moe/mixtral/olmoe/flex_olmo/afmoe/gptoss/lfm2_moe **8/8 单段全 NPU 0 回退**（cos ≥ 0.9999905、maxabs ≤ 1.73e-3）；全量 420 passed、selfcheck ALL GREEN；报告 `docs/x29_moe_sparse_2026-12-19.md`。
- 复数 RoPE 实数化（X28）：新增 `npux/frontend/complex_rope.py`，在导出后把 complex64 RoPE 改写为 (real,imag) 实节点对（polar→cos/sin、view_as_complex→select、复数 mul/add/sub、view_as_real→stack），`deepseek_v2_dense` **单段全 NPU 0 回退**（147 节点，cos 0.9999999、maxabs 1.54e-4）；全量 409 passed、selfcheck ALL GREEN；报告 `docs/x28_complex_rope_2026-12-19.md`。
- decoder 第六轮（X27）：`bench/x27_decoder_sweep.py` 覆盖 glm4_moe_dense、ernie45_moe_dense、exaone_moe_dense **3/3 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 1.87e-4）；deepseek_v2 复数 RoPE 与 moe_lite 退化图留档；全量 406 passed、selfcheck ALL GREEN；报告 `docs/x27_decoder_sweep_2026-12-19.md`。
- decoder 第五轮（X26）：`bench/x26_decoder_sweep.py` 覆盖 deepseek_v3_dense（MLA + dense 第 0 层）、qwen2_moe_dense、ministral、ministral3、gemma4_text、lfm2_attn、xglm **7/7 单段全 NPU 0 回退**（cos ≥ 0.9999951、maxabs ≤ 2.34e-3）；MoE 稀疏路由链（topk/argsort/histc/grouped_mm_fallback）仍留档；全量 403 passed、selfcheck ALL GREEN；报告 `docs/x26_decoder_sweep_2026-12-19.md`。
- GQA kv=2 修复 + 静态 RoPE 表折叠（X25）：`bench/x25_decoder_sweep.py` 让 Exaone4 GQA（kv=2）与 GLM4（kv=2/head_dim=16）单段全 NPU 0 回退、compile_errors 空（cos 0.9999968 / 0.9999110，maxabs 7.89e-4 / 4.64e-3）；新增 `npux/ir/expand_broadcast.py`（Expand+二元算子简化）与 `npux/ir/trig_fold.py`（静态 sin/cos 多项式子图折成 f32 常量表）；X24 基准复跑 14/14 无回归，全量 396 passed、selfcheck ALL GREEN；报告 `docs/x25_gqa_trig_2026-12-19.md`。
- decoder 类架构第四轮（X24）：`bench/x24_decoder_sweep.py` 把 14 个现代 dense decoder 家族搬上单段全 NPU（phi3/starcoder2/cohere2/granite/olmo3/gemma3_text/smollm3/seedoss/apertus/arcee/ernie45/jais2/hunyuan_dense/exaone4），全部 0 回退、compile_errors 空、cos ≥ 0.9999963、maxabs ≤ 7.85e-3；新增 `expm1.default`/`expm1` lowering（`Exp - 1`，补齐 Apertus 唯一回退点），注册表 339→341。已知限制：exaone4/glm4 GQA kv=2 触发 vpux `UnrollPermuteDMA`，glm4 kv4 interleaved RoPE 数值不达线，qwen2_moe 路由链未支持；全量 390 passed、selfcheck ALL GREEN；报告 `docs/x24_decoder_sweep_2026-12-19.md`。
- decoder 类架构第三轮 + f16 数值健壮性（X23）：① `index.Tensor` 支持 None 占位（`x[:, None, :]` 单非 None 索引走常量或运行时 Cast(i32)+Reshape+Gather）、`expand` 补 `broadcast_to` 别名、`flatten` 中间维直接 Reshape；② `repeat` 支持 rank 扩展（GPT-J）、`pow.Scalar` 注册（MPT）、bf16 常量子图在 CPU 上用真实 torch 求值折叠成 f32 inline weight；③ f16 安全标量大数（`where.ScalarOther/ScalarSelf`、`masked_fill` 的 ±3.4e38 钳到 ±30000）、`to(bool)` 对 float 改为非零→1 数值掩码（`Sub→Abs→Mul(4096)→Clip`），并修掉 `where.ScalarSelf` 参数顺序 bug；④ `partition_exported` 清理无消费者的 call_function 死分支（Gemma2 残留滑窗 bool 分支不再切图）；⑤ 新增 `npux/ir/rmsnorm_scale.py` 识别 RMSNorm `Pow(2)→ReduceMean→Add→Sqrt→Div→Mul` 并改写为缩放形式，k=64 在 Gemma2 大激活下平方溢出（cos 0.9535），改为 k=8 后 OLMo2 小激活 cos 0.9999966 / maxabs 9.9e-4、Gemma2 cos 0.9999988 / maxabs 5.13e-3；⑥ 全部 11 个新 decoder 架构单段全 NPU 0 回退，全量 375 passed，注册表 336→339。
- 运行时整数索引下沉 + decoder 第二轮（X22）：① 微图实证 f16 档里 Graph 的 i32 Parameter / int Add 中间张量 / ArgMax/TopK 输出本来就能编译通过（`ir_export._norm_dtype` 只统一 float/bool，整数端口原样保留），把 `index_select`（运行时索引 → `Cast(to=6)+Gather`）、`index.Tensor` 单索引（任意秩）与 2D 满秩双索引（设备端 `i0*n1+i1` 算 i32 线性索引再 `Gather`）下沉，`_operand` 的 `int_mode` 把标量整数常量落成 i32；仍不支持的形态（3D 两索引 / 多索引）保留统一诊断；8 种写法 0 回退、maxabs ≤ 5.3e-4。② 新 decoder 架构 Gemma / GPT-NeoX / Phi / Cohere / StableLM / Falcon **6/6 单段全 NPU 0 回退**（cos ≥ 0.9999998、maxabs ≤ 3.4e-3）；Falcon 卡在 transformers 5.x 给 causal mask 套 `torch.vmap`（导出图留 `_add_batch_dim`/`_remove_batch_dim` 等 functorch 节点）：前端加 `_force_no_vmap_masks()` 只在 export 期间强制 `use_vmap=False`、`finally` 原样还原；补 `aten.numpy_T` lowering（Falcon 权重按 `[in,out]` 存，`weight.T` 导出成 `numpy_T`）；数值掩码模式把常量 True 的 `lift_fresh_copy` 内联成 0/1 浮点常量（`_MASK_USERS` 加 `lift_fresh_copy`/`detach_`/`detach`）。全量 357 passed，注册表 334→336。
- decoder 类架构（X21）：换到 LLM 解码器形态再扫八例——`Llama` 1/2 层（GQA 4q/2kv + RoPE + SwiGLU）、`Llama` KV cache 解码步（`DynamicCache` past 8 + 新 token 1）、`BartDecoder` 2 层（cross-attn + encoder mask）、Qwen2 / Qwen3（带 q/k RMSNorm）/ Mistral / OPT。挖到并修掉：① `LlamaModel.forward` 的 `@torch.no_grad()` 在导出图里是 `wrap_with_set_grad_enabled` HOP，前端新增 `_inline_grad_enabled_hops` 内联，否则整模型判成 `degraded: control_flow`；② transformers 5.x packed-sequence 位置链 `diff(prepend) → ne → cumsum`：新增 `aten.diff.default` lowering、把 `cumsum` 加入 `_MASK_USERS` 走 0/1 数值掩码通道；③ vpux 能力表没有 Sin/Cos：`sin`/`cos` 改象限归约 + 偶次多项式近似（微图 sin maxabs 1.92e-3、cos 2.40e-3）；④ Llama GQA 单段编译失败（`VclError INVALID_ARGUMENT` + vpux `UnrollPermuteDMA: merged sub output shape [8, 16] is not equal to 3`）：按输出切断+反向剪死节点缩到 K 分支 `Transpose→Slice→Multiply(-1 标量)→Concat` 的 rotate_half 最小失败子图（20 op，H=2 触发 / H=4 不触发），`ir_export._emit_neg` 在输入来自 Slice 时改落 `Subtract(0, x)` 后整段通过（重复 Unsqueeze / 换 Concat 等绕法均实测无效）；⑤ 「运行时整数索引不下沉」做成显式诊断：统一原因文案 + `TorchExportPlan.runtime_index_fallbacks` + `summary()` 的 `fallback_reasons`/`runtime_index_fallbacks`。结果 **8/8 单段全 NPU 0 回退**（cos ≥ 0.9999997、maxabs ≤ 3.2e-4），全量 338 passed，注册表 330→334。
- 跨架构族（X19）：把 X17/X18 的 BERT 结论推到四种不同前端形态——BERT 带 `token_type_ids`、DistilBERT（没有 token_type、LayerNorm 位置不同）、GPT-2（`Conv1D` 权重是转置存法，且 `use_cache=False` 仍会拿 `torch.empty(0)` 当 `past_key_values` 去 Concat）、ViT（stride=patch 的 Conv2d patch embedding + 可学习 cls/pos 嵌入）。踩到两个真问题：① `Concat` 的操作数里混进零元素常量（`[0]` vs `[2,4,16,16]`）会被 vpux 判「rank 不一致」，前端改成「常量求值后 `numel()==0` 直接丢弃，只剩一个操作数就 Identity 收口」；② 空张量在导出图里是 `aten.empty` 节点而不是常量，`_eval_int_const` 补了 `empty/new_empty`（只认零元素）分支，同时修了 `expand` 里 `-1` 的 PyTorch 语义（numpy 的 `broadcast_to` 不认）。结果 4/4 单段全 NPU（cos 0.9999998~0.9999999，maxabs 2.9e-4~3.4e-4），全量 322 passed。
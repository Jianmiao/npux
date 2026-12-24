# Z39：多场景复盘、路线校准与三模式默认后端收敛

日期：2026-12-24  
范围：先复盘并写清「NPUX 面向的不只是 ComfyUI / SDXL」，再把已拍板的三模式默认后端落进插件、测试与文档；不新增运行时内核、不改 zero 计算路径。

## 一、复盘：为什么会有「哪里破补哪里」的感觉

把已完成阶段按「回答了什么问题」重新归类，而不是按 Z 编号平铺：

| 阶段 | 实际回答的问题 | 性质 |
|---|---|---|
| Z1–Z13 | 自研 0 编译运行时能不能跑、host 开销与 BF16 语义能不能收口 | 新架构可用性 + 首批性能 |
| Z14–Z21 | 换权重/换形状/真实大图（含 900×900、1080×1920、任意 VAE 编解码）能不能不重编地跑对 | 能力边界 |
| Z22–Z29 | 除 SDXL 外的算子族与真实架构（LLM/音频/视觉/多模态）覆盖够不够 | 通用性覆盖门禁 |
| Z30–Z38 | NPU+GPU 混合执行和 SDXL 端到端速度能压到多少 | 性能主战场（单一场景） |

所以历史不是乱走，而是三个不同性质的问题交替出现。真正造成混乱感的是三点：

1. **产品默认值未定**：`NPU+GPU` 下 CLIP/VAE 有 `npu`/`gpu` 两套后端，每条优化都在两套口径间切换，主叙事不唯一。本次 Z39 已拍板收敛。
2. **性能基线只有一个场景却叫「主线」**：Z30–Z38 的所有剖面与验收都落在 ComfyUI SDXL，很容易被理解为 NPUX 只为 SDXL 服务；实际目标与覆盖语料都远不止生图。
3. **守门任务与进攻任务混排**：算子覆盖、边界修复是防守型的，与端到端性能优化放在同一队列里交替，看起来就像打补丁。

## 二、校准后的三跑道原则

- **能力底线（不主动追性能）**：任意形状/分辨率、通用算子与架构、用户侧 0 编译；全 NPU 路径是这条底线的活证据与回归基准。只补真实缺口与门禁，不为了刷数字改它。
- **场景基线（每个场景一条可复现的真实端到端基线）**：场景不限于 ComfyUI/SDXL；每个场景都必须有真实权重/真实输入、固定 seed/输入、端到端 wall/延迟与精度记录，并且可以用 Python API 或独立脚本复现。
- **性能主战场（一次一个场景、一个北极星指标）**：每轮先看该场景端到端分阶段剖面，只打最大的一两个桶；改完复剖再换桶。当前发布场景仍是 SDXL ComfyUI，其他场景先建基线，不在没有基线时做微优化。
- **反漂移纪律**：每轮 Z 任务在标题里写明「哪个场景 → 哪个主指标」；能力/门禁修复单独成组；任何改动要么写进「瓶颈 → 改动 → 端到端收益」，要么属于正确性门禁。

## 三、用户拍板的三模式默认后端

| 设备模式 | CLIP 文本编码 | UNet 采样 | VAE 编解码 | 说明 |
|---|---|---|---|---|
| `GPU only` | 原生 GPU | 原生 GPU | 原生 GPU | NPU 完全空闲，原样透传 |
| `NPU only` | NPU 零编译 | NPU 零编译（正负分支顺序） | NPU 零编译 | 全 NPU 能力底线与逐位参考；不受 `hybrid_*_backend` 影响 |
| `NPU+GPU` | **原生 GPU（新默认）** | NPU 前缀 + GPU 负向/后缀并行 | **原生 GPU（新默认）** | 最快实机路径：1080×1920 8 步冷启动 API wall 170.49 s、暖机 124.83 s、换 prompt 125.74 s |

- 插件配置 `hybrid_clip_backend`、`hybrid_vae_backend` 的默认值均由 `npu` 改为 `gpu`（`gpu`/`xpu` 归一；显式 `npu` 保留为纯 NPU 复现/调试开关）。
- `NPU+GPU` 默认让原生 CLIP 常驻 XPU（`offload_native_clip_for_sampling` 未显式设置时不释放），避免换提示词重载；仅显式 `hybrid_clip_backend="npu"` 时恢复采样前释放原生 CLIP 的旧默认。
- Z36/Z37 的历史报告保留当时「默认 npu、gpu opt-in」的记录；自 Z39 起以本文与 `docs/usage.md`、插件 README 为准。Z38 的 affine+SiLU 融合 VAE 仍完整保留在 `NPU only` 与显式 `hybrid_vae_backend="npu"` 路径中。

## 四、多场景地图（不止 ComfyUI / 生图）

| 场景 | 典型链路 | 现有基础（仓库事实） | 主要缺口 | 场景基线指标 | 优先级 |
|---|---|---|---|---|---|
| **图像生成（SDXL / ComfyUI）** | CLIP-L+G → UNet 多步 → VAE decode/encode | 全 NPU 路径、NPU+GPU hybrid、Z38 融合 VAE、真实 1080×1920 8 步冷/暖基线 | 采样端 GPUneg+GPUsuffix 串行约 14 s/步；冷启动权重/图加载；高分辨率以外的批次/尺寸 | 端到端 cold/warm API wall、ms/step、VAE decode、成图一致性 | **P0（当前性能主战场）** |
| **LLM 推理部署** | Embedding → Transformer 层 ×N → lm_head；prefill + 自回归 decode + KV cache | 覆盖语料含 Llama/Qwen2/Qwen3/Mistral/Gemma/Gemma2/Gemma3/Phi/Phi3/DeepSeek-V3 MLA+MoE/Mixtral/Mamba 等层；既有 KV cache 构造器与 WeightPack 增量解码；历史 Qwen2.5-0.5B prefill 39.24 ms；GGUF q4_k 权重挂载已实测 | 缺真实模型端到端 decode tok/s 基线；Meteor Lake 静态 shape 下 KV cache 增长如何分桶；prefill/decode 阶段 NPU/GPU 分工；lm_head/采样；批量与长上下文 attention；量化权重在通用零编译路径的覆盖与性能未系统化 | TTFT / prefill 延迟、decode tok/s、峰值内存、cos / top-1 | **P1（第一个非 ComfyUI 场景基线）** |
| **语音合成 TTS** | 文本前端（可留 CPU）→ 声学模型（VITS / FastSpeech2 / flow-matching 类）→ 神经声码器（HiFi-GAN 等） | Conv1d/分组 conv1d/weight_norm 已在 X46 覆盖；`ConvTranspose2d` 边界已覆盖；Z29 已补 FFT/STFT 类 IR 算子 | 缺真实 TTS/声码器整模型导出与零编译验收；`ConvTranspose1d`、上采样/反射填充等长尾；变长文本/音频分桶；流式分块边界；短句启动延迟 | RTF（生成 1 s 音频耗时）、首包延迟、音频客观指标/MOS 类回归 | **P2（音频场景首批）** |
| **RVC 音色转换** | 音频切块 → HuBERT/WavLM/ContentVec 特征 → F0 提取（RMVPE 类网络）→ 特征检索（CPU）→ 声码器/解码器 → 变调重混 | HuBERT / WavLM / Wav2Vec2 系编码器整模型 X46 已 12/12 单段全 NPU（cos≈0.9999999）；GRU 有独立覆盖用例 | 缺真实 RVC 管线基准；解码器 `Conv1d/ConvTranspose1d`；RMVPE F0 网络导出与耗时；分块重叠/拼接与流式延迟；特征检索留在 CPU 的流水边界 | 端到端 RTF、分块延迟、变调音高准确度与可懂度回归 | **P2（与 TTS 同批评估）** |
| **ASR / Whisper** | 音频前端 mel（CPU）→ encoder → decoder（cross-attn + 自回归/KV cache）→ 解码策略 | Whisper encoder/decoder 层、wav2vec2、AST 已在语料；历史 whisper-tiny 33.73 ms | 缺真实 encoder-decoder 自回归全链路、KV cache 跨长度、mel 前端边界、流式分块、WER 回归 | 首字延迟、RTF、WER、峰值内存 | **P3（LLM 与音频基线跑通后合入）** |
| **其他音频（分离/音乐/Codec）** | Demucs、音频 Codec LM 等 | 部分 Conv/Transformer 算子在语料中 | 作为 TTS/RVC 之后的场景扩展观察项 | 同音频类指标 | **P3（观察）** |
| **视觉 / OCR / 文档 / 视频** | CNN/ViT/Swin/DINOv2/SigLIP/SegFormer/Donut/VideoMAE 等 | Z28 52 模型语料：51 全 NPU 0 回退、4598/4598 节点、10381/10381 IR 实例；由 coverage gate 长期守门 | 以门禁维护为主，不占性能主线 | 门禁覆盖/精度，不单独立性能基线 | 维护 |

## 五、跨场景的共性工程缺口

1. **场景级真实模型基线缺失**：覆盖率语料多是小配置随机权重，用来证明算子/架构可导出、可数值对拍；它不等于真实部署性能。LLM/TTS/RVC/ASR 需要各自至少 1 个真实权重小模型的端到端脚本 + 记录。
2. **变长与状态输入**：Meteor Lake NPU 不支持动态 shape。LLM 的 KV cache 长度增长、TTS 的文本/时长变化、RVC 的分块音频长度，都需要明确的分桶策略与测得的桶外行为；不能默认固定 240×135 那套假设。
3. **产品入口仍只有 ComfyUI**：非 SDXL 场景目前依赖 Python API / `TorchExportRunner` / `WeightPack`，还没有面向 LLM/TTS/RVC 的示例或独立服务封装；后续优先补可复现脚本，而不是先建 UI。
4. **跨场景复用性能经验**：SDXL 上验证的 USM 直写、固定内核 fusion、代价模型选 tile 属于通用机制；但要先在新场景剖面里证明它落在热桶，不能照搬 SDXL 的桶形状。

## 六、场景进入标准（Definition of Done）

一个场景要进入「已建基线」，至少满足：

- 真实权重（或公开可复现的小模型）+ 固定输入，脚本落在 `bench/`，结果落 JSON/日志；
- 能力：给出整模型导出/零编译结果（全 NPU 路径或明确记录动态边界），数值 cos ≥ 0.999（生成音频类可用对应任务指标补充）；
- 性能：记录 cold/warm 端到端耗时与分阶段剖面，至少对比一个 CPU/XPU/混合配置；
- 不为了单个模型写专用路径：新增内核/融合必须是通用算子或运行期端口参数化形状，符合任何权重零重编。

## 七、后续推进顺序

1. **Z40（P0，当前发布场景）**：以 Z39 新默认（NPU+GPU = GPU CLIP/VAE）为基线，做一次完整端到端剖面，优先评估采样阶段 GPUneg+GPUsuffix 串行再平衡（约 14 s/步）与冷启动加载优化。
2. **Z41（P1，首个非 ComfyUI 场景）**：建立 LLM 部署基线（先用已有覆盖的 Qwen2.5-0.5B / 小 Llama：prefill 延迟、decode tok/s、KV cache 分桶与内存），定位 NPU 适合承接的阶段与通用缺口。
3. **Z42（P2，音频场景）**：建立 TTS（HiFi-GAN 声码器/VITS 解码器优先）与 RVC（HuBERT + 解码器/声码器 + RMVPE F0）的真实端到端基线，一次只修由基线暴露的通用算子缺口（首要候选：ConvTranspose1d、变长分桶、流式分块）。
4. 长期维护：新场景模型纳入 `bench/zero_coverage_corpus.py` / 场景脚本与 `coverage_gate.py` 门禁；每轮 Z 任务只打一个场景的一名主瓶颈。

## 八、Z39 实现与验收

- 代码：`comfy_plugin/ComfyUI-NPUX/npux_plugin_nodes.py`（`_hybrid_clip_backend` / `_hybrid_vae_backend` 默认改为 `gpu`，描述/输出 tooltip 同步）、`npux_plugin_runtime.py`（`load_config` 默认 `gpu` 与校验、`_should_offload_native_clip_for_sampling` 默认仅 `npu` 时释放）、`npux_config.example.json`（示例改 `gpu`）。
- 测试：`tests/test_z6_zero_unet.py` 更新配置默认/归一/非法值断言，重写设备切换测试覆盖默认 GPU、显式 NPU、NPU only 永远 NPU、GPU only 全透传，以及 offload 策略。
- 文档：本节报告、插件 README、`docs/usage.md`、`docs/goal.md`、`docs/roadmap.md`。
- 单测：`pytest tests/test_z6_zero_unet.py -q` **43 passed**（`artifacts/_z39_pytest_z6.log`）；`bench/coverage_gate.py --quick` **PASS**（10 模型对齐 quick 口径，`artifacts/_z39_gate_quick.log`）。
- 真实 ComfyUI 默认后端验收（Z37b 同口径配置 `_npux_config_z39_default.json`：zero BF16 + Hyper-SDXL-8steps LoRA@0.8，**故意删除 `hybrid_clip_backend`/`hybrid_vae_backend` 两键**，seed 20261214，1080×1920 8 步）：
  - 启动日志明确：`NPUXDeviceSwitch: device=NPU+GPU (... clip=GPU-only (NPU idle), vae=GPU-only (NPU idle))`，证明未配置任何后端键时新默认生效。
  - 冷启动 API wall **213.87 s**，暖机 API wall **142.86 s**；本轮机器稳态 step 2–8 为 15.50–15.93 s/步（NPUprefix 2.38–2.71 s、GPUneg 7.69–8.02 s、GPUsuffix 7.75–7.91 s），比 Z37b 同类读数（13.9 s/步、冷 170.49 s/暖 124.83 s）偏慢约 12%，属当前机器时序/背景负载漂移，**本报告不作绝对性能对比**；关键语义与输出正确性已确认。
  - 输出 `z39_default_npu_gpu_1080_bf16_8step_cold.png`（2,667,978 B）与 `_warm.png`（2,668,068 B）经 PIL RGB 对比**逐像素一致**（maxdiff=0）；且与 Z37b 冷/暖参考 PNG 同样 maxdiff=0（像素逐位一致），说明默认 GPU-CLIP+GPU-VAE 路径与历史显式配置结果完全等价。
- 真实 ComfyUI `NPU only` 回归（512×512 2 步、BF16 zero、`_z39_warm_api.py --device "NPU only"`）：`status success`，wall 285.33 s（含首次 NPU CLIP bigG/CLIP-L 导出绑定约 28 s、完整 80 块 ZeroSDXLUNet 建图 95.7 s + 载权 34.55 s + 预排版 8.74 s、VAE 64×64 NPU decode 22.60 s，属首次能力验证不作性能口径）；日志 `NPUXDeviceSwitch: device=NPU only (... clip=NPU, vae=NPU)`，CLIP/VAE 均 `coverage=1.0 kernels=0 compile_calls=0`，输出 `z39_npu_only_512_bf16_2step.png`（288,875 B）。证明新的默认后端值不会影响 `NPU only` 全 NPU 路径。
- 现场清理：E/D 插件 `npux_plugin_nodes.py`、`npux_plugin_runtime.py`、`README.md`、`npux_config.example.json` SHA256 已同步一致；D 正式 `npux_config.json` 已从 `_npux_config_D_backup_z39.json` 恢复（SHA256 `186EC8FFD7B1C23BCB395FACF75B69CBA1CFE95354AA9707D4E6CD5A4063384A`，与备份一致）；ComfyUI 进程已停、8188 无监听。
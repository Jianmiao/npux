# Z40 SDXL 端到端采样剖面与 NPU+GPU 再平衡评估（2026-12-24）

## 一、问题与口径

Z39 已把三模式默认后端定死：`GPU only` 全 GPU；`NPU only` 全 NPU；`NPU+GPU` 采样 = NPU 前缀（`input_blocks.0..3`）+ GPU 负向并行 + GPU 正向后缀，CLIP/VAE 默认原生 XPU。Z39 实机中暖机稳态单步约 15.5–15.9 s，其中 NPUprefix 仅 2.4–2.7 s、GPUneg 7.7–8.0 s、GPUsuffix 7.75–7.94 s——NPU 在前 2.5 s 后全程空闲，GPU 独占约 15.7 s。Z40-0 要回答的首要问题：**在当前硬件上，NPU+GPU hybrid 采样到底比纯 GPU 快多少？** 如果 hybrid 没有净收益，再谈切分点/流水线再平衡就是伪优化。

统一口径（与 Z39 相同）：真实 ComfyUI 0.19.3，1080×1920、8 步、seed 20261214、euler_ancestral/normal、cfg 1.8、BF16 zero 权重 + Hyper-SDXL-8steps LoRA@0.8，同 prompt（`1girl, solo, white hair, fox ears, white dress, sunset, rooftop...`），配置 `_npux_config_z40_hybrid.json` / `_npux_config_z40_gpuonly.json`（继承 Z39 默认，无 hybrid 后端键）。同一时段（14:53–15:06）同机连续测：先 GPU only 冷/暖，再重启 NPU+GPU hybrid 冷/暖，排除跨时段漂移。

**本机硬件口径**：`REDMIBOOKPRO14`，Intel Core Ultra 5 125H（Meteor Lake），NPU 为 **Intel AI Boost NPU3720**（PCI `8086:7D1D`），GPU 为 Intel Arc iGPU（PCI `8086:7D55`）。此前 N01/X60 文档里的 `B390` / `5010` 是朋友 HONOR XWC-P（Panther Lake，Arc B390 GPU + NPU 5010）那台机器，不是本机；本文所有 Z40/Z40-1 实测数字均来自本机 NPU3720 + Arc iGPU。

## 二、实测结果（同窗口对比）

| 模式 | 冷启动 API wall | 暖机 API wall | 暖机 KSampler（8 步） | 稳态单步 |
|---|---|---|---|---|
| **GPU only**（Native XPU 双分支顺序） | **178.17 s** | **141.39 s** | 125.1 s（15.64 s/it） | 15.48–15.66 s |
| **NPU+GPU hybrid**（NPU prefix input_blocks.3 + GPU neg/suffix） | 189.35 s | 143.98 s | 127.0 s（15.89 s/it） | 15.74–15.95 s（step 2–8 / 10–16） |
| hybrid − GPU only | **+11.18 s（+6.3%）** | **+2.59 s（+1.8%）** | +1.7 s（+1.4%） | ≈ +0.2 s/步 |

补充日志事实：
- GPU only 冷启动日志：`NPUXDeviceSwitch: device=GPU only (enable_npu=False, parallel=False, clip=GPU, vae=GPU)`；模型加载 21.62 s（含 LoRA 合并 5.24 s），KSampler 冷/暖均约 125 s，冷/暖 PNG 逐像素一致（maxdiff=0）；冷启动比暖机多 36.8 s，主要是模型加载 21.6 s + 首次 XPU/VAE 初始化约 15 s。
- hybrid 冷启动日志：`NPUXDeviceSwitch: device=NPU+GPU (... clip=GPU-only (NPU idle), vae=GPU-only (NPU idle))`；首步 `NPUprefix 14.88s / GPUneg 12.26s / GPUsuffix 7.97s / wall 22.86s`（首次前缀建图 14.88 s 中约 12 s 为一次性建图/载权），稳态步 `NPUprefix 2.37–2.62s / GPUneg 7.73–7.99s / GPUsuffix 7.78–7.94s / wall 15.69–15.95s`；暖机输出与 Z39 暖机参考逐像素一致（maxdiff=0），证明本轮测量可复现。
- 输出差异（预期，后端不同）：GPU only 暖机 PNG vs hybrid 暖机 PNG PSNR 25.19 dB / maxdiff 189 / meanabs 7.73（hybrid 正向分支的 prefix 走 zero BF16，纯 GPU 全走原生 XPU；8 步少步采样会放大数值差异）。

## 三、根因分析：为什么 NPU+GPU hybrid 没有更快

1. **NPU 只切下了最便宜的头部**：Z31 前缀剖析显示 zero NPU 下各 input_blocks 耗时：`0:0.178 / 1:1.062 / 2:0.937 / 3:0.145 / 4:7.667 / 5:7.351 / 6:0.064 / 7:9.717 / 8:9.711 s`。当前切点 `input_blocks.3` 累计 2.32 s，下一块 `input_blocks.4` 单块就 7.67 s（transformer self/cross-attn），到 `input_blocks.5` 已 17.9 s；因此继续往深切已被 Z31/Z36 证明负收益。
2. **省下的 GPU 工作量微乎其微**：原生 XPU UNet 全块仅约 6.68 s（Z36 基准，本轮机器漂移后约 7.8 s），其中 `input_blocks.0..3` 的 prefix 在 GPU 上只占约 0.4–0.5 s。hybrid 把这 0.4 s 挪给 NPU（2.4 s，藏在 GPUneg 7.9 s 内），但 GPU 仍要跑完整的负向（~7.9 s）+ 几乎完整长度的正向后缀（~7.8 s），合计 ≈ 2×7.8 s，和纯 GPU 两次前向（2×~7.8 s）几乎完全相同；同时还要付出 host→NPU→host 数据搬运、bf16 前缀转标准空间、同步与 Python 调度开销，净收益为负（暖 +1.8%、冷 +6.3%）。
3. **冷启动额外付出 NPU 建图**：hybrid 首次前缀建图/载权约 12–14 s，而 GPU-only 不需要；冷启动差距 +11.2 s 与此吻合。
4. **结论**：在本机 NPU3720（Core Ultra 5 125H，Meteor Lake；不是此前朋友 HONOR XWC-P 的 B390/5010）上，SDXL UNet 的算子（尤其 attention transformer 块）NPU 比 GPU 慢 10–15 倍，NPU 在采样阶段没有可承接的“便宜且体量大”的连续段；hybrid 的并行并未改变 GPU 是唯一瓶颈的事实。对 SDXL 单图延迟而言，**当前 NPU+GPU hybrid 采样 ≈ 纯 GPU 采样 + 额外冷启动开销**，继续在切分点/流水线层面调优的空间已被硬件实测封死。

## 四、路线决策（2026-12-24 用户拍板 + Z40-1 补测后更新）

- **A（已否决）——NPU+GPU 模式采样默认走纯 GPU**：用户明确否决。`NPU+GPU` 模式存在的意义就是让 NPU 与 GPU 异构协作；若采样全部回退原生 GPU，与 `GPU only` 没有区别，违背模式语义。因此不再把 A 作为待拍板项。
- **默认保持 B（已生效）——保留当前 hybrid 作为 `NPU+GPU` 采样默认**：NPU 承担正向 `input_blocks.0..3` 前缀并与 GPU 负向并行，GPU 承担负向后缀与正向后缀；CLIP/VAE 维持 Z39 的默认原生 XPU。单图延迟比纯 GPU 暖慢 1.8% / 冷慢 6.3%，作为“保留 NPU 实质参与”的代价接受；不再为省这 1.8% 把模式退化成 GPU only。
- **C（方向已调整）——寻找真正有收益的 NPU+GPU 分工**：同一 UNet block 内按 attention heads 拆分已被 **Z40-1 实测否决**（见第六节，负收益 3.3×）。后续 NPU 实质参与应转向**粗粒度、低同步、独立数据块**的分工：① 跨图流水线（GPU 采样当前图时，NPU 解码上一张 VAE / 编码下一张 CLIP，提升吞吐而非单图延迟）；② VAE 解码 spatial tiles 按设备分工后一次合并；③ 并行分支/多图 batch 分工；④ 其他场景（LLM prefill/decode、TTS/RVC）的异构分工。逐层拆 block / 拆 head 不再投入。

## 五、产物与证据

- `artifacts/_npux_config_z40_gpuonly.json`、`_npux_config_z40_hybrid.json`（Z39 默认克隆，仅改 log_file）
- `artifacts/_z40_gpuonly_plugin.log`、`_z40_hybrid_plugin.log`、`_z40_comfy_server.out.log/.err.log`、`_z40_comfy_hybrid.out.log/.err.log`、`_z40_comfy_pid.txt`
- `artifacts/_z40_gpuonly_cold_api.log` / `_z40_gpuonly_warm_api.log` / `_z40_hybrid_cold_api.log` / `_z40_hybrid_warm_api.log`
- `artifacts/z40_gpu_only_1080_bf16_8step_cold.png`、`z40_gpu_only_1080_bf16_8step_warm.png`、`z40_hybrid_1080_bf16_8step_cold.png`、`z40_hybrid_1080_bf16_8step_warm.png`
- `artifacts/_z40_gpu_block4_detail.py/.log/.json`、`_z40_gpu_partial_attn.py/.log`、`_z40_npu_head_attn.py` / `_z40_npu_head_attn_k1.log`、`_z40_split_concurrent_probe.py/.log`（Z40-1 证据）
- 现场已清理：ComfyUI 已停、8188 无监听、D 盘正式配置已恢复（SHA256 与 `_npux_config_D_backup_z39.json` 一致）。

## 六、Z40-1「同一个 block 由 NPU+GPU 一起算」实测验证（2026-12-24）

**问题**：用户追问 UNet 采样能否让 NPU 与 GPU 像两个工人共同打包同一个 block（例如同一个 attention 层按 heads 拆分并行），以在保留 NPU 实质参与的同时缩短单图延迟。以 `input_blocks.4` 的 `transformer_blocks.0.attn1`（tokens=8160、channels=640、heads=10、head_dim=64）为样本做三组同机实测：

1. **GPU 侧子模块明细**（原生 XPU fp16 权重，1080×1920 latent）：`input_blocks.4` 全块中位 568.83 ms；其中 SpatialTransformer 532.04 ms、单个 transformer block 约 261.5 / 257.7 ms；每块 `attn1` 约 210 ms、FF 约 28.8 ms、`attn2` 约 7.3 ms；ResBlock 21.16 ms。自注意力占 transformer block 约 80%，是唯一有拆分价值的子层。
2. **同进程并发探针**（权重直接从 checkpoint 切片加载，GPU fp16 原生 XPU；NPU 侧为 `HeadAttn` 自定义模块经 `TorchExportRunner(zero_compile=True)` 拿到的 1-head 独立零编译图，export 3.59 s、108 ops、compile_calls=0、稳态前首跑 0.541 s）：

| 项 | 中位数 | 说明 |
|---|---:|---|
| GPU 全 10 heads `attn1` | **137.81 ms** | 同进程基准（min 135.39 ms） |
| GPU 9 heads `[1,10)` | 126.43 ms | min 125.24 ms；相比全 10 heads 仅省 **11.4 ms（8.3%）** |
| GPU 1 head `[9,10)` | 15.93 ms | min 15.04 ms |
| NPU 1 head 零编译图稳态 | **396.4 ms** | min 388.6 ms；是 GPU 全 10-head 的 **2.9×**、GPU 1-head 的 ~25× |
| GPU→CPU `n1` f32 拷贝（20.89 MB） | 3.84 ms | 单次输入搬运 |
| CPU→GPU partial out fp16 回传 | 2.09 ms | 单次输出搬运 |
| **GPU 9h + NPU 1h 并发端到端**（不含 n1 copy_in） | **455.0 ms** | min 406.1 ms；含线程启动、输出回传与相加合并 |
| 零拷贝理想下界 `max(GPU9, NPU1)` | 396.4 ms | 仍为 GPU 全 10-head 的 **2.88×**；加实测搬运 402.3 ms = 2.92× |

**结论（否决）**：在当前本机 NPU3720（Core Ultra 5 125H + Arc iGPU）上，“同一个 block 内 NPU+GPU 按 heads 合作”不可行，负收益约 3.3×（并发 455 ms vs 纯 GPU 137.8 ms）。关键不是调度或 Python 线程，而是：
- NPU 仅 1 个 head 的独立图稳态就要 396 ms，已经超过 GPU 跑完整 10-head 自注意力（138 ms），更超过 GPU 整个 `input_blocks.4`（569 ms 中 `attn1` 仅 210 ms 量级）；慢工人决定每个同步点的节拍。
- GPU 拿掉 1 个 head 只从 137.8 ms 降到 126.4 ms（省 11.4 ms），即使 NPU 零开销、零搬运，理论最大收益也只有 8.3%，却要在每层 attention 增加两次跨设备搬运、一次合并同步和一条独立的 NPU 执行/权重加载链路（冷启动还会多出建图与载权）。
- 一个 `input_blocks.4` 有两个 transformer block，逐个 attention 同步会放大固定开销；沿 `input_blocks` 往下还有 5/7/8 等更大的块，NPU 更不可能跟上。

因此 Z40-1 结论为**不做**：不在同一 UNet block 内按 head/通道/空间切分给 NPU+GPU 同时算。NPU+GPU 要保留实质参与并追求收益，应选择**每个设备能独立完成一整块、同步次数极少**的粗粒度分工（跨图流水线 / VAE 独立 tile 分工 / 并行无关分支），而不是逐层拆同一个 block。

### 6.1 「9:1 不是 95/5」的细粒度复核（同机补测）

用户指出：95%/5% 应约为 19:1，而 9:1（让 NPU 拿 1 个整 head = 10% 工作量）并不是 95/5。确实如此——heads 只有 10 个，按整 head 切的最小非零份额就是 10%；5% 必须在单个 head 内再按 query 行拆。按实测吞吐：GPU 单 head 约 16 ms，NPU 单 head 约 396 ms（约 25× 慢），理论平衡点不是 5% 而是约 **3.4%**（约 96.6/3.4）。补测用 `head9` 的 query 行切分（NPU 负责前 `Q` 行、GPU 负责其余 `N-Q` 行 + 其余 9 heads，含 n1/K/V 搬运与结果合并），样本 `N=8160`：

| 分配（占 10-head attn1 总工作量） | 对应 Q 行 | NPU 稳态 | GPU 纯侧路径 | 并发端到端（中位 / min） | 相对 GPU full 139.5 ms |
|---|---:|---:|---:|---:|---:|
| 5.0%（≈95/5 目标） | 4080 | 217.3 ms | 139.6 ms | **215.8 / 194.4 ms** | **+54.7%** |
| 3.4%（理论平衡点） | 2774 | 126.3 ms | 137.6 ms | **157.9 / 143.9 ms** | **+13.2%** |
| 1.7% | 1360 | 79.3 ms | 141.7 ms | **151.2 / 143.4 ms** | **+8.4%** |

关键事实：即使按 95/5 精确切分，**GPU 自己拆成“9 heads + head9 剩余 query 行”也没有变快**（GPU 纯侧路径 137.6–141.7 ms ≈ full 139.5 ms，两次 `optimized_attention` 调用的固定开销抵消了少算的 1 个 head 份额）；同时 `n1_sub`（20.9 MB→10.4 MB f32）+ `k/v` 搬运约 4.4–5.1 ms、回传约 0.4–0.8 ms、线程/同步/合并还有 ~10–15 ms 固定开销。5% 时 NPU 自身 217 ms 成为瓶颈；3.4% 时 NPU 126 ms 已接近 GPU，但端到端仍 157.9 ms > 139.5 ms。三个点全部慢于纯 GPU，**95/5 细粒度切分同样否决**。证据：`artifacts/_z40_split_fine_probe.py/.log`。

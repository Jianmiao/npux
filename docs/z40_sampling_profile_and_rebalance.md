# Z40 SDXL 端到端采样剖面与 NPU+GPU 再平衡评估（2026-12-24）

## 一、问题与口径

Z39 已把三模式默认后端定死：`GPU only` 全 GPU；`NPU only` 全 NPU；`NPU+GPU` 采样 = NPU 前缀（`input_blocks.0..3`）+ GPU 负向并行 + GPU 正向后缀，CLIP/VAE 默认原生 XPU。Z39 实机中暖机稳态单步约 15.5–15.9 s，其中 NPUprefix 仅 2.4–2.7 s、GPUneg 7.7–8.0 s、GPUsuffix 7.75–7.94 s——NPU 在前 2.5 s 后全程空闲，GPU 独占约 15.7 s。Z40-0 要回答的首要问题：**在当前硬件上，NPU+GPU hybrid 采样到底比纯 GPU 快多少？** 如果 hybrid 没有净收益，再谈切分点/流水线再平衡就是伪优化。

统一口径（与 Z39 相同）：真实 ComfyUI 0.19.3，1080×1920、8 步、seed 20261214、euler_ancestral/normal、cfg 1.8、BF16 zero 权重 + Hyper-SDXL-8steps LoRA@0.8，同 prompt（`1girl, solo, white hair, fox ears, white dress, sunset, rooftop...`），配置 `_npux_config_z40_hybrid.json` / `_npux_config_z40_gpuonly.json`（继承 Z39 默认，无 hybrid 后端键）。同一时段（14:53–15:06）同机连续测：先 GPU only 冷/暖，再重启 NPU+GPU hybrid 冷/暖，排除跨时段漂移。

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
4. **结论**：在 B390 上，SDXL UNet 的算子（尤其 attention transformer 块）NPU 比 GPU 慢 10–15 倍，NPU 在采样阶段没有可承接的“便宜且体量大”的连续段；hybrid 的并行并未改变 GPU 是唯一瓶颈的事实。对 SDXL 单图延迟而言，**当前 NPU+GPU hybrid 采样 ≈ 纯 GPU 采样 + 额外冷启动开销**，继续在切分点/流水线层面调优的空间已被硬件实测封死。

## 四、可选路线（需要用户拍板默认值）

- **A（推荐）——NPU+GPU 模式采样默认走纯 GPU**：在 `NPU+GPU` 下不安装/不启用 NPU UNet hook，正向+负向都走 `calc_cond_batch`（native XPU），CLIP/VAE 维持 GPU（Z39 默认）。这样 NPU+GPU 的默认端到端变为 **冷 178.17 s / 暖 141.39 s**，比当前 hybrid 默认快 11.2 s / 2.6 s（−6.3% / −1.8%）；`NPU only` 仍全 NPU，显式 `hybrid_positive=true` + `zero_hybrid_stop_after` 保留为演示 NPU+GPU 并行/混合语义的可选项。代价：输出与 Z39 hybrid 不再逐位一致（换回与 Z37b/GPU only 同源的原生 XPU 正分支）。
- **B——保留当前 hybrid 默认**：语义上“NPU 参与采样”，但比纯 GPU 慢 1.8%（暖）/6.3%（冷），与“更快、榨干硬件”目标相悖。
- **C——继续让 NPU 在采样里承担更多**：需先把 NPU transformer attention 块从 ~7.6 s 压到 <1 s 量级（数量级差距，非本周期能实现），或改为“多图流水线”（采样时 NPU 并行编码下一张 prompt 的 CLIP / 预处理下一张 VAE），提升吞吐而非单图延迟。

## 五、产物与证据

- `artifacts/_npux_config_z40_gpuonly.json`、`_npux_config_z40_hybrid.json`（Z39 默认克隆，仅改 log_file）
- `artifacts/_z40_gpuonly_plugin.log`、`_z40_hybrid_plugin.log`、`_z40_comfy_server.out.log/.err.log`、`_z40_comfy_hybrid.out.log/.err.log`、`_z40_comfy_pid.txt`
- `artifacts/_z40_gpuonly_cold_api.log` / `_z40_gpuonly_warm_api.log` / `_z40_hybrid_cold_api.log` / `_z40_hybrid_warm_api.log`
- `artifacts/z40_gpu_only_1080_bf16_8step_cold.png`、`z40_gpu_only_1080_bf16_8step_warm.png`、`z40_hybrid_1080_bf16_8step_cold.png`、`z40_hybrid_1080_bf16_8step_warm.png`
- 现场已清理：ComfyUI 已停、8188 无监听、D 盘正式配置已恢复（SHA256 与 `_npux_config_D_backup_z39.json` 一致）。

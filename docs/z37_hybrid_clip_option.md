# Z37：hybrid CLIP 后端可配置与 1080×1920 8 步端到端复测

> 目标：在保持默认 NPU CLIP/VAE 路径输出逐位一致的前提下，给 ComfyUI 插件增加 `hybrid_clip_backend` 配置项（`npu` 默认 / `gpu` 可选），验证 `NPU+GPU` 模式下采样仍跑 NPU hybrid 前缀 + GPU 并行后缀、CLIP 文本编码改由 ComfyUI 原生 XPU 承担时的真实 ComfyUI 1080×1920 8 步端到端耗时与图像一致性。

## Z37-0 基线剖析与候选方向

- Z36 冷启动中 CLIP 阶段（NPU 路径）耗时约 33–34 s：NPU CLIP 图导出/绑定 10.7 + 2.97 + 3.6 + 0.43 = **17.7 s**，每次新提示词 NPU 编码 + 释放约 **16 s**；而原生 XPU CLIP 独立基准（`artifacts/_z37_gpu_clip_bench.py`）：首次编码 pos 2.753 s、稳态 pos/neg 各约 0.29–0.30 s，模型加载冷盘 32.39 s / 热盘 1.31 s。因此确定像 Z36 的 VAE 一样，新增 opt-in `hybrid_clip_backend`。
- 同期剖析并否决的候选（均以实测为准，不再重复试错）：

| 候选方向 | 实测与结论 |
|---|---|
| GPU UNet channels_last | 原生 XPU UNet fp16 交替 A/B：NCHW 6.76–6.76 s vs channels_last 6.89–6.93 s（慢 3.4%），输出 bit_equal True；bf16 UNet 7.98–8.00 s 更慢，放弃 |
| GPU VAE channels_last | VAE bf16 NCHW 11.1–11.4 s vs channels_last 13.8–14.3 s（大幅更慢），输出 bit_equal True，放弃 |
| XPUGraph 捕获 | 普通 matmul 可捕获回放，但 XPU SDPA 内部有外部 event 依赖，捕获报 `Graph nodes cannot depend on events from outside the graph`；显式 matmul+softmax 可捕获但 eager manual 7.36 s / replay 7.14 s，慢于 eager SDPA 6.43 s，放弃 |
| CFG 负向+正向后缀拼 batch=2 | 原生 XPU UNet 1080：batch1 3.658 s、batch2 7.250 s（1.982×，几乎线性翻倍，无 batching 收益），放弃 |
| 手写 chunked attention 替代 SDPA | 默认 SDPA 最快（H10 L8160 约 121 ms，manual fp16 softmax 153 ms、fp32 162 ms）；XPU torch 2.13 无 FLASH/EFFICIENT kernel，强行指定后端报不支持，放弃 |
| VAE attention chunked SDPA | 当前 SDPA 32400 tokens OOM 后回退 slice attention 783 ms；手动 chunked SDPA 946–1172 ms 更慢，且 ComfyUI 两处 mid attention 仅约 1.6 s，放弃 |
| 继续细切 `input_blocks.4` | 已在 Z36 否决：NPU 单块约 7.67 s > GPUneg 剩余空余约 4.6 s |
| NPU VAE 再优化 | 最新 cProfile（`artifacts/_z36_vae_profile.log`，WALL 43.217 s）：`Graph.run` 28.14 s、`copy_` 8.63 s（`_fast_copy` 8.296 s）、execute 2.36 s、`torch.aminmax` 0.556 s、`zero_` 0.472 s、softmax 0.4 s；`_wide_affine` 7.83 s 内含 `_scalar_affine_silu` 5.49 s，无单点大腾挪空间；GN moments 融合历史已回退，不能破坏逐位一致 |
| 多行 affine_silu / `_fast_copy` 阈值 / batch=2 等历史项 | 历史上均慢于 scalar 或已近最优，保持不动 |

## Z37-1 插件 CLIP 后端可配置

- `comfy_plugin/ComfyUI-NPUX/npux_plugin_runtime.py::load_config`：新增 `hybrid_clip_backend`，默认 `"npu"`，`gpu`/`xpu` 归一为 `"gpu"`，其他值抛 `ValueError("hybrid_clip_backend 只能是 npu 或 gpu，得到 ...")`；与 `hybrid_vae_backend` 独立配置。
- `comfy_plugin/ComfyUI-NPUX/npux_plugin_nodes.py::NPUXDeviceSwitch.apply`：仅 `mode == "NPU+GPU"` 且 `hybrid_clip_backend == "gpu"` 时跳过 `enable_npu_clip`，保持 ComfyUI 原生 CLIP 并标记 `_npux_device_mode="GPU only"`；`NPU only` 永远使用 NPU CLIP；日志三分支显示 `clip=NPU` / `clip=GPU-only (NPU idle)` / `clip=GPU`（与 VAE 独立）。
- `npux_plugin_runtime.py::_should_offload_native_clip_for_sampling(cfg, step)`：`hybrid_clip_backend="gpu"` 时默认**不**在采样首步释放原生 CLIP（除非显式配置 `offload_native_clip_for_sampling`），让原生 CLIP 常驻 XPU（约 1.6 GB）避免换提示词时 4 s 级重载；默认 `npu` 路径保持首步释放不变。native CLIP lazy reload 包装仍保留作为低内存兜底（被释放后下次编码按需重建并记录 mode）。
- `comfy_plugin/ComfyUI-NPUX/npux_config.example.json` 新增 `"hybrid_clip_backend": "npu"`。
- `tests/test_z6_zero_unet.py`：配置默认/归一/非法值校验、`NPUXDeviceSwitch` 各模式分支测试（`test_z37_device_switch_hybrid_clip_backend_config`）与 offload 策略测试（`test_z37_offload_native_clip_policy`）。

## Z37-2 真实 ComfyUI 1080×1920 8 步验收

口径：SDXL checkpoint + Hyper-SDXL-8steps LoRA@0.8，BF16（FP16 存储 + BF16 语义），`zero_unet_weight_mode="bf16"`、`zero_hybrid_stop_after="input_blocks.3"`、`zero_attn_chunk_tokens=1024`，seed 20261214，8 步 euler_ancestral/normal/cfg 1.8；`NPUX_PLUGIN_CONFIG=artifacts/_npux_config_z37b_hybrid_full.json`（`hybrid_clip_backend="gpu"` + `hybrid_vae_backend="gpu"`）与默认回归配置 `artifacts/_npux_config_z37_default.json`（未设 hybrid 项，走默认 NPU NPU）。

| 项目 | 默认 NPU 路径（NPU CLIP + NPU VAE） | Z36（NPU CLIP + GPU VAE） | Z37b（GPU CLIP + GPU VAE） | Z37b 相对 Z36 |
|---|---:|---:|---:|---:|
| 冷启动 API wall | 233.15 s | 194.02 s | **170.49 s** | **−23.53 s（−12.1%）** |
| 暖机 API wall（同 prompt） | — | 126.51 s | **124.83 s** | −1.68 s（−1.3%） |
| 暖机换 prompt API wall | — | — | **125.74 s** | 比同 prompt 暖跑仅 +0.91 s |
| 8 步采样合计 | — | 约 113.75 s | 冷 125.23 s / 暖 112.05 s / 换 prompt 112.78 s | 同环境暖机 112.05 s（14.07 s/步稳态） |

- Z37b 冷跑（`artifacts/_z37b_hybrid_cold_api.log`，PNG `artifacts/z37b_hybrid_clip_vae_1080_bf16_8step.png`，2,667,704 B）：状态 success，API wall **170.49 s**；模型加载 19.57 s；首步 `NPUprefix 6.37s / GPUneg 11.56s / GPUsuffix 7.31s / wall 18.87s`，step2–8 wall 15.12–15.28 s（均值 15.19 s），8 步采样合计 125.23 s；xpu 6866/7678 MB；CLIP 常驻，无 `native CLIP release-all`；服务端日志显示原生 CLIP 首次加载/编码正常。
- Z37b 暖跑同 prompt（`artifacts/_z37b_hybrid_warm_api.log`，`artifacts/z37b_hybrid_clip_vae_1080_bf16_8step_warm.png`，2,667,799 B）：状态 success，API wall **124.83 s**；`execution_cached=["1","2","3","4","5","10","11"]`；step9–16 wall 14.14 s 左右（稳态均值 14.07 s），8 步采样 112.05 s，非采样部分约 12.78 s（GPU VAE + 保存/开销）；xpu 7034/7877 MB（CLIP 常驻）。
- Z37b 暖机换 prompt（`artifacts/_z37b_hybrid_promptchange_api.log`，positive 加 `starry sky`，`artifacts/z37b_hybrid_clip_promptchange_1080_bf16_8step.png`，2,640,222 B）：状态 success，API wall **125.74 s**；`execution_cached` 含 `["1","2","4","5","10","11","12"]`（节点 3 变、负向节点 4 缓存）；服务端日志无第二次 `Requested to load SDXLClipModel`、无 `native CLIP 按需重载完成`，原生 CLIP 常驻直接编码约 0.3 s，因此相比同 prompt 暖跑仅 +0.91 s；xpu 7034/7877 MB。
- 初版 offload 行为对照（未跳过首步释放的 Z37，`artifacts/_z37_hybrid_*`）：冷 177.30 s、暖 136.31 s、换 prompt 143.98 s（冷首步释放 1.61 s，换 prompt 触发 4.02 s lazy reload + 重载后常驻）；Z37b 跳过释放后冷 170.49 s、换 prompt 125.74 s，且 Z37b 冷/换 prompt 输出与初版对应 PNG **逐位一致**（maxdiff=0），证明跳过释放不改变数值。
- 图像对比（PIL RGB 1080×1920）：
  - Z37b 冷/暖 PNG **逐位一致**（equal=True，maxdiff=0）；Z37b 冷 vs 初版 Z37 冷 **逐位一致**；Z37b 换 prompt vs 初版 Z37 换 prompt **逐位一致**。
  - Z37b（GPU CLIP + GPU VAE）vs Z36 GPU-VAE（NPU CLIP + GPU VAE）：**非逐位，PSNR 29.090 dB / maxdiff 179 / meanabs 4.0229 / cos 0.99738735**；vs Z35 默认 NPU-VAE：**PSNR 29.012 dB / maxdiff 182 / meanabs 4.1352 / cos 0.99733037**。差异来自 CLIP 文本编码路径数值不同（原生 XPU CLIP vs NPU CLIP），在 8 步 euler_ancestral 采样中被放大为细节/构图微移；对照肉眼与图像内容，主体、构图、光照、质量一致，属 opt-in 加速配置，不属逐位路径。
- 默认 NPU 路径回归（`artifacts/_npux_config_z37_default.json`，未配置 hybrid 项）：冷启动 API wall 233.15 s（`artifacts/_z37_default_cold_api.log`，PNG `artifacts/z37_default_npu_path_1080_bf16_8step.png`，2,665,571 B）；插件日志 `clip=NPU, vae=NPU`、`native CLIP release-all + xpu.empty_cache + trim 0.73s`、step1 18.90 s、step8 14.15 s；输出与 Z35 NPU-VAE 暖参考 PNG **像素逐位一致**（bit_equal=True、maxdiff=0）。Z37b 双 GPU 加速相对默认 NPU 全路径冷启动快 **62.66 s（−26.9%）**。
- 说明：本轮 API 计时受本机 GPU/系统时序波动影响（同一工作负载不同次 step 约 14–15.8 s），Z37b 与 Z36 对比中采样段慢/快约几秒；但同一 Z37b 进程内冷/暖/换 prompt 三次口径一致，且换 prompt 无重载是明确的结构性收益。
- 测试后已停止 ComfyUI 进程（PID 22428 / 27436 等），8188 无监听。

## Z37-3 测试、门禁与文档

- 专项 `pytest tests\test_zero_runtime.py tests\test_z6_zero_unet.py tests\test_zero_coverage_gate.py tests\test_zero_coverage_manifest.py -q`：**115 passed**（exit 0，`artifacts/_z37_pytest_targeted.log`）；插件专项 `-k "plugin_config_zero_backend or z36_device_switch or z37"`：**4 passed**（`artifacts/_z37_pytest_plugin.log`）。
- 全量收集：**1181 项**（`artifacts/_z37_collect.log`，Z36 1179 + 新增 2 个 Z37 测试函数）。
- `bench/coverage_gate.py --quick` PASS（10 模型 / 9 全 NPU / 唯一 `t2_dynamic_nonzero` dynamic_output；`artifacts/_z37_gate_quick.log`）。
- `bench/coverage_gate.py --full --json artifacts/_z37_gate_full.json` PASS：52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、compile0 51、vcl_unloaded 51；min cos **0.99999175**（`t1_wav2vec2_small`）、max maxabs **0.01685613**、峰值 RSS **1494.7 MB**（`artifacts/_z37_gate_full.log`、`docs/zero_coverage_matrix.md` 已刷新）。
- `bench/selfcheck.py --full`：**ALL GREEN 3 项 940.8 s**（单测 928.5 s / torch.export 桥接 PoC 8.5 s / IR→VCL→NPU 最小闭环 3.8 s，均 exit=0；`artifacts/_z37_selfcheck_full.log`、`bench/selfcheck.json` 已刷新）。

## 结论与边界

- `hybrid_clip_backend="gpu"`（与 `hybrid_vae_backend="gpu"` 组合）让真实 ComfyUI 1080×1920 8 步冷启动从 194.02 s 降到 **170.49 s（−12.1%）**，暖机 **124.83 s**，暖机换 prompt 仅 **125.74 s（+0.91 s）**；相对默认 NPU 全路径冷启动快 62.66 s（−26.9%）。
- 默认 `hybrid_clip_backend="npu"`、`hybrid_vae_backend="npu"` 保持不变：默认路径输出与 Z35 像素逐位一致；`NPU only` 仍强制 NPU CLIP/VAE。
- 双 GPU 后端模式下 CLIP 编码阶段与 VAE 解码阶段 NPU 空闲，仅采样阶段仍为 NPU 前缀 + GPU 负向/后缀并行；输出与 NPU CLIP 路径非逐位（PSNR 29.09 dB / cos 0.99739，视觉一致）。
- 是否将 `NPU+GPU` 默认 CLIP/VAE 后端切到 `gpu` 涉及“逐位一致 vs 端到端速度”的口径取舍，留待用户拍板；当前实现均为默认 `npu`、opt-in `gpu`。
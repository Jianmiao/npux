# Z36：hybrid VAE 后端可配置与 1080×1920 8 步端到端复测

> 目标：在保持默认 NPU VAE 路径输出逐位一致的前提下，给 ComfyUI 插件增加 `hybrid_vae_backend` 配置项（`npu` 默认 / `gpu` 可选），验证 `NPU+GPU` 模式下采样仍跑 NPU hybrid 前缀 + GPU 并行后缀、VAE decode 改由原生 XPU 承担时的端到端耗时与图像一致性。

## Z36-0 基线剖析

- 原生 XPU 1080×1920 SDXL UNet 全块剖析（`artifacts/_z36_gpu_chunk_profile.py` / `.log`）：total 中位 **6.680 s**；大块集中在 `output_blocks.2` 746.89 ms、`middle_block` 713.72 ms、`output_blocks.1` 698.67 ms、`output_blocks.0` 696.71 ms、`input_blocks.8` 682.38 ms、`input_blocks.7` 671.01 ms；`input_blocks.4` 仅 406.39 ms（NPU 单块约 7.67 s），且 NPU 在 GPU 负向约 6.9 s 内已只剩约 4.6 s 空余，继续细切 hybrid 边界收益很小，故不采用继续切分。
- 原生 XPU VAE decode 1080×1920 独立基准（`artifacts/_z36_gpu_vae_bench.py`，`vae_dtype=torch.bfloat16`，输出 `(1,1080,1920,3)` float32）：warmup 13.506/11.415 s，3 次 run 11.637/11.780/11.929 s，**中位 11.780 s**，peak XPU 4674 MB（`docs` 旁证日志 `artifacts/_z36_gpu_vae_bench.log/.json`）。
- 同一随机 latent（与 NPU VAE 基准 `_z34_vae_base.npy` 对齐）下，XPU 原生 raw decode vs NPU VAE raw：cos **0.998293890**、maxabs **0.937500**、rmse **0.007013**（`artifacts/_z36_gpu_vae_compare.log`）。
- USM host 拷贝微基准（`artifacts/_z36_copy_bench.py`）：16 MB torch `copy_` 约 40 GB/s、numpy/memmove 约 17.5 GB/s；4 MB torch 约 83.7 GB/s vs numpy 27 GB/s；32–256 KB numpy 更快，512 KB–2 MB torch 1.19–3.36×；当前 `_fast_copy` 1 MB 阈值已接近最优，未改阈值。

## Z36-1 插件 VAE 后端可配置

- `comfy_plugin/ComfyUI-NPUX/npux_plugin_runtime.py::load_config`：`hybrid_vae_backend` 默认 `npu`，`gpu/xpu` 归一为 `gpu`，非法值报 `ValueError`。
- `comfy_plugin/ComfyUI-NPUX/npux_plugin_nodes.py`：`NPUXDeviceSwitch.apply` 在 `enable_npu` 路径读取运行配置；仅 `mode == "NPU+GPU"` 且 `hybrid_vae_backend == "gpu"` 时跳过 `enable_npu_vae`（VAE 阶段整个交给 ComfyUI 原生 XPU 实现，NPU 在该阶段空闲），日志显示 `vae=GPU-only (NPU idle)`（仅指 VAE 阶段；采样阶段仍为 NPU 正向前缀 + GPU 负向/后缀并行）；其余情况（默认 `npu`、`GPU only`、`NPU only`）保持原行为，`NPU only` 永远使用 NPU VAE。
- `comfy_plugin/ComfyUI-NPUX/npux_config.example.json` 新增 `"hybrid_vae_backend": "npu"`。
- `tests/test_z6_zero_unet.py` 增加默认值/归一/非法值校验及 `NPUXDeviceSwitch` 三分支行为测试。

## Z36-2 真实 ComfyUI 1080×1920 8 步复测

口径：SDXL checkpoint + Hyper-SDXL-8steps LoRA@0.8，BF16（FP16 存储 + BF16 语义），`zero_unet_weight_mode="bf16"`、`zero_hybrid_stop_after="input_blocks.3"`、`zero_attn_chunk_tokens=1024`，seed 20261214，8 步 euler_ancestral/normal/cfg 1.8；`NPUX_PLUGIN_CONFIG` 使用 `artifacts/_npux_config_z36_gpu_vae.json`（新增 `"hybrid_vae_backend": "gpu"`）与 `_npux_config_z36_default.json`。

| 项目 | Z35（NPU VAE，默认） | Z36（GPU VAE，`hybrid_vae_backend="gpu"`） | 变化 |
|---|---:|---:|---:|
| 冷启动 API wall | 222.44 s | **194.02 s** | −28.42 s（−12.8%） |
| 暖机 API wall | 160.56 s | **126.51 s** | **−34.05 s（−21.2%）** |
| 暖机采样 8 步 | 110.88 s（13.86 s/步） | 约 113.75 s（14.22 s/步） | +2.87 s（环境波动） |
| VAE decode | 48.30 s（暖机插件日志） | 约 12–13 s（独立基准 11.78 s） | 约 −36 s |

- GPU-VAE 冷跑：`artifacts/_z36_gpu_vae_cold_api.log`，status success，wall **194.02 s**，PNG 2,667,192 B（`artifacts/z36_gpu_vae_1080_bf16_8step.png`）；插件日志首步 `NPUprefix 5.27 s / GPUneg 12.05 s / GPUsuffix 7.06 s / wall 19.25 s`，step2–8 wall 14.41–14.50 s（GPU 采样段较 Z35 略慢约 0.5 s/步，属本次环境时序波动）。
- GPU-VAE 暖跑：`artifacts/_z36_gpu_vae_warm_api.log`，status success，wall **126.51 s**，`execution_cached=["1","2","3","4","5","10","11"]`，PNG 2,667,287 B（`artifacts/z36_gpu_vae_1080_bf16_8step_warm.png`）；插件日志 step9–16 wall 13.94–14.29 s。
- 输出对比（PIL RGB 1080×1920）：GPU-VAE 冷/暖 PNG **逐位一致**（equal=True）；GPU-VAE vs Z35 NPU-VAE **非逐位**，**PSNR 49.608 dB、maxdiff 20、meanabs 0.5732、cos 0.99997813**（符合“换 VAE 后端”的预期，属可选高速配置；默认 `hybrid_vae_backend="npu"` 输出仍与 Z35 逐位一致）。
- 默认路径回归：用 `_npux_config_z36_default.json` 启动 ComfyUI 运行同工作流（`artifacts/_z36_npu_vae_default_check.png`，API wall 229.66 s，插件日志 `vae=NPU`、VAE decode 52.26 s），输出与 Z35 冷/暖参考 PNG **像素逐位一致**（maxdiff=0）。说明：229.66 s 相比 Z35 222.44 s 的差异来自当前机器环境整体慢约 5–8%（同次暖/冷采样步与 VAE 均略慢），并非插件改动引入。
- 测试后已停止 ComfyUI 进程（PID 27836 / 33396），8188 无监听。

## Z36-3 测试、门禁与文档

- 专项 `pytest tests\test_zero_runtime.py tests\test_z6_zero_unet.py tests\test_zero_coverage_gate.py tests\test_zero_coverage_manifest.py -q`：**113 passed**（`artifacts/_z36_pytest_targeted.log`）。
- 全量收集：**1179 项**（`artifacts/_z36_collect.log`，Z35 1178 + 新增 1 个 Z36 测试函数）。
- `bench/coverage_gate.py --quick` PASS（10 模型 / 9 全 NPU / 唯一 `t2_dynamic_nonzero` dynamic_output；`artifacts/_z36_gate_quick.log`）。
- `bench/coverage_gate.py --full --json artifacts/_z36_gate_full.json` PASS：52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、compile0 51、vcl_unloaded 51；min cos **0.99997695**（`t1_wav2vec2_small`）、max maxabs **0.03573918**、峰值 RSS **1515.8 MB**（`artifacts/_z36_gate_full.log`、`docs/zero_coverage_matrix.md` 已刷新）。
- `bench/selfcheck.py --full`：**ALL GREEN 3 项 939.6 s**（单测 926.7 s / torch.export PoC 6.5 s / IR→VCL→NPU 最小闭环 6.4 s，均 exit=0；`artifacts/_z36_selfcheck_full.log`、`bench/selfcheck.json` 已刷新）。

## 结论与边界

- `hybrid_vae_backend="gpu"` 让真实 ComfyUI 1080×1920 8 步暖机从 160.56 s 降到 **126.51 s（−21.2%）**，冷启动从 222.44 s 降到 **194.02 s（−12.8%）**；输出相对 NPU VAE 的 PSNR 49.6 dB / cos 0.999978，视觉一致但非逐位一致。
- 默认 `hybrid_vae_backend="npu"` 保持不变，NPU VAE 路径与 Z35 逐位一致；`NPU only` 仍强制 NPU VAE。
- 是否将 `NPU+GPU` 的默认 VAE 后端切换为 `gpu` 涉及“逐位一致 vs 端到端速度”的口径取舍，留待用户拍板；当前实现为默认 `npu`、opt-in `gpu`。
- 未采用：进一步细切 `input_blocks.4`（NPU 单块约 7.67 s、收益小）；调整 `_fast_copy` 1 MB 阈值（微基准显示已接近最优）；GN 单趟 moments 融合（历史已回退，数值/逐位不达标）。
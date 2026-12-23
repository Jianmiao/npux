# Z30 端到端性能与 NPU+GPU 并行

> 日期：2026-12-23
> 约束：严格围绕「任意、通用、0 编译」。不新增分辨率/形状桶，不引入固定模型专用路径；零编译图与测试门禁保持 `compile_calls=0`、`vcl_loaded=false`。

## 背景与基线

- Z29 已完成边界算子收敛，Z 路径稳定性门禁全绿；当前 SDXL 1080×1920 BF16 零编译单步纯前向稳态约 **105.6 s**（Z17），ComfyUI 插件端约 **118–141 s/步**（Z20），GPU 原生 BF16 约 **7.1 s/步**。
- 插件已有 `make_npu_hook(parallel=True)`：正向分支走 NPU、负向分支并发走 GPU。对 zero 后端，`hybrid_positive` 目前被强制关闭（`ZeroSDXLUNet 暂不支持 prefix 切分`），只能整网正反向串在 NPU 上；GPU 负向 ~7 s 跑完后全程空闲。
- 历史 legacy `DynamicUNetRuntime`/`SDXLThinRuntime` 已有 `run_prefix(stop_after=...)` + `_gpu_suffix_from_prefix` 的 NPU 前缀 + GPU 后缀混合路径；zero 后端缺少等价能力。

## 目标

1. **可复现的端到端性能基线**：覆盖 NPU-only、NPU+GPU parallel（正 NPU / 负 GPU）、zero 后端 NPU prefix + GPU suffix hybrid，记录切分点、各段耗时、wall 与加速比。
2. **ZeroSDXLUNet 通用 prefix API**：在已建好的 80 分块计划上按 chunk 边界提前停止，返回 `(h, remaining_skips)`，复用现有权重流式/arena/BF16 语义，不重建图、不额外编译；支持 `input` / `middle` / `output_blocks.<k>` 等通用停止点。
3. **插件 zero 后端 hybrid**：启用 `hybrid_positive` 时，worker 线程在 NPU 上跑 zero prefix；主线程同时用 GPU 跑负向分支；`th.join()` 后由 `_gpu_suffix_from_prefix` 在 GPU 上接手剩余 `output_blocks` + `out`，返回与单 NPU 等价的结果。默认切分点通过实测选择，配置可调，异常直接抛错/可显式回退。
4. **验收**：真实 checkpoint + Hyper-SDXL-8steps LoRA@0.8 + BF16 下，hybrid 相对 NPU-only 显著缩短 wall；输出与 NPU-only 的 cos/maxabs 在 BF16 容差内；插件真实 ComfyUI 路径至少完成一次冒烟出图。

## 步骤

- **Z30-0 基线与剖析**：写基线/分块耗时剖析脚本（真实 checkpoint，128×128 快速档；必要时补 1080×1920 档），统计 input/middle/output 各段占比，确定默认 `hybrid_stop_after`。
- **Z30-1 ZeroSDXLUNet prefix API**：扩展 `_exec_plan`/新增 `forward_prefix`，按 chunk 边界停止并返回 `(h, skips)`；补单测验证「NPU prefix + 参考 suffix」与整网一致，且 `plan` 复用、无新增编译。
- **Z30-2 插件 hybrid 接入**：放开 zero 后端的 `hybrid_positive`；worker 调 `forward_prefix`，主线程 GPU 负向并行，随后 GPU suffix；更新日志/配置/文档；补桩单测覆盖 zero hybrid 分支与回退行为。
- **Z30-3 性能与精度实测**：128×128 测 NPU-only / NPU+GPU parallel / zero hybrid（枚举中间切分点选优）；1080×1920 测选定切分点相对 NPU-only 的提速与精度；真实 ComfyUI API 冒烟出图。
- **Z30-4 收口**：Z30 专项测试、全量 `pytest tests`、`bench/selfcheck.py --full`、`bench/coverage_gate.py` 门禁；更新 `docs/roadmap.md`、`docs/goal.md`、本文件与 `bench/selfcheck.json`；提交推送 `main`。

## 验收标准

- zero 后端 `forward_prefix` 支持任意 latent 尺寸（沿用 `_pad8`/任意 context 长度），不新增编译调用。
- 插件 zero hybrid 在真实 SDXL 上工作，日志明确 `mode=NPU prefix(...)+GPU suffix ... backend=zero`；与 NPU-only 数值 cos ≥ 0.999（BF16 口径记录 maxabs）。
- 128×128 档 hybrid 相对 NPU-only 稳态单步 wall 有明显下降（目标 ≥ 20%），1080×1920 档记录实测提速。
- 全量门禁绿，文档与提交完整。

## 实现结果（2026-12-23）

### 1. ZeroSDXLUNet 通用 prefix API

- `npux/diffusion/zero_sdxl_unet.py`：新增 `_resolve_prefix_stop_index(stop_after)`，把 `input` / `middle` / `output_blocks.<k>` / `out` 解析为 `_exec_plan` 的 chunk 边界；`_exec_plan(..., stop_index=...)` 可提前停在前缀末尾并返回 `(h, remaining_skips)`；`forward_prefix_padded(x, temb, context, stop_after=...)` 在已建图上执行前缀，复用权重流式/arena/BF16 语义，不重建图、不新增编译。
- 任意 latent 尺寸沿用 `_pad8` 与任意 context 长度；`tests/test_z6_zero_unet.py` 增加前缀执行、切分点解析、stats 断言，单文件 **36 passed**。

### 2. ComfyUI 插件 zero hybrid + 关键 bug 修复

- `comfy_plugin/ComfyUI-NPUX/npux_plugin_runtime.py`：zero 后端放开 `hybrid_positive`，worker 线程跑 `forward_prefix`，主线程 GPU 并发跑负向分支，`join` 后 `_gpu_suffix_from_prefix` 在 GPU 接续剩余 `output_blocks` + `out`，日志输出 `mode=NPU prefix(input)+GPU suffix ... backend=zero NPUprefix ...s GPUneg ...s GPUsuffix ...s wall ...s`。
- **真实 1024/1080 首次输出彩色噪声的根因与修复**：zero 激活是内部转置布局 `(B,C,W,H)`，而 legacy 共享池的 3×3 权重也做过空间转置所以可直喂；zero-only 原生 GPU MODEL 是标准空间权重 `(H,W)`。原 `_gpu_suffix_from_prefix` 直接把转置激活喂给标准 GPU UNet，导致 suffix 端空间错位。修复：
  - `_gpu_suffix_from_prefix(..., from_zero=False)` 新增开关；`from_zero=True` 时把 `h_np` 与每个 skip 做 `transpose(0,1,3,2)` 回标准空间，输出不再转置裁剪而直接 `out[:, :, :lat_h, :lat_w]`；
  - hook 调用传 `from_zero=zero_enabled`，legacy 默认路径保持原逻辑；
  - `tests/test_z6_zero_unet.py` fake suffix 断言 `from_zero=True`，新增非方图（`lat_h=3, lat_w=5`）转置/裁剪测试。
- **默认切分点**：基于实测 1024×1024 hybrid `input` 19.17 s < `mid` 22.22 s（NPU output 段约占全图 57%），`load_config` 的 `zero_hybrid_stop_after` 默认值和 `make_npu_hook` fallback 默认从 `mid` 改为 `input`；legacy 的 `hybrid_stop_after` 默认仍 `out1`。
- 修复后独立单步 UNet eps 数值对拍（ComfyUI portable python，16×16 随机 latent，`artifacts/_z30_hybrid_debug.py`，日志 `_z30_debug.log`）：

| 对比 | cos | maxabs | meanabs |
|---|---|---|---|
| zero vs GPU | 0.99997649 | 0.025391 | 0.003136 |
| hybrid input vs GPU | 0.99999502 | 0.008301 | 0.001555 |
| hybrid input vs zero | 0.99997872 | 0.023438 | 0.003026 |
| hybrid mid vs GPU | 0.99999421 | 0.010742 | — |
| hybrid mid vs zero | 0.99997742 | 0.024414 | — |
| hybrid out0 vs GPU | 0.99999448 | 0.008789 | — |
| hybrid out0 vs zero | 0.99997820 | 0.023438 | — |

单步 eps cos 均 ≥ 0.99997，说明 suffix 转置/裁剪数学正确；残余差异来自 NPU 软件 BF16 vs GPU 原生 FP16 数值域。

### 3. 真实 ComfyUI 性能与精度

统一条件：SDXL 真实 checkpoint `🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors` + Hyper-SDXL-8steps LoRA@0.8 + zero BF16；euler_ancestral/normal/cfg1.8；临时配置 `artifacts/_npux_config_z30_*.json`，未改 D 盘正式配置；每次切换后停旧进程再起新 ComfyUI（8188）。

| 尺寸（2 步） | 配置 | step2 稳态 wall | NPU 前缀 / NPU 总计 | GPU neg / GPU suffix | API wall |
|---|---|---|---|---|---|
| 1024×1024 | NPU-only | **52.80 s** | 52.79 s | 2.73 s | 356.13 s |
| 1024×1024 | hybrid `input`（修复后） | **19.17 s** | 17.29 s | 2.69 s / 1.86 s | 290.89 s |
| 1080×1920 | NPU-only | **125.04 s** | 125.01 s | 6.66 s | 539.0 s |
| 1080×1920 | hybrid `input`（修复后） | **44.15 s** | 39.69 s | 6.58 s / 4.44 s | 356.12 s |

- 1024×1024：hybrid 相对 NPU-only 稳态单步降 **63.7%**、加速 **2.75×**；1080×1920：降 **64.7%**、加速 **2.83×**。GPU 负向分支被完全隐藏在 NPU 前缀时间内，尾部只多出 GPU suffix（1024 1.86 s / 1080 4.44 s）。
- 128×128（latent 16×16）功能冒烟：hybrid `mid` step2 稳态 wall 4.19 s（NPUprefix 3.92 / GPUneg 0.52 / GPUsuffix 0.27），验证插件 hybrid 在真实 ComfyUI 路径并发执行。
- 修复后 1024 首步与其他一次性开销（权重载入/建图/预排版）计入 API wall；1080 首步 wall 178.71 s（含首次 load/build/prelayout），NPU-only 首步 257.17 s。hybrid `mid` 1024 22.22 s 为修复前同计算路径计时（当时输出空间错位），修复后仅重测 `input`；GPU-only 参考 API wall 1024 **42.17 s**、1080 **49.8 s**。

**1080×1920 8 步 hybrid 最终质量图**（`_npux_config_z30_hybrid_input_bf16.json` + 最新默认 `input` 运行插件，`--save-latent`，日志 `_z30_hybrid_input_1080_8step_api.log` / `_z30_hybrid_input_plugin.log`）：

- 8 步全部 `backend=zero mode=NPU prefix(input)+GPU suffix`：step1 wall 173.98 s（NPUprefix 169.38 / GPUneg 11.78 / GPUsuffix 4.56，含首次 load/build/prelayout）；step2–8 稳态 wall **44.11 / 44.18 / 43.98 / 44.36 / 44.21 / 44.48 / 44.03 s，均值 44.19 s**（NPUprefix 均值 39.67 / GPUneg 6.76 / GPUsuffix 4.50）；8 步采样合计 483.33 s；VAE decode 导出 2.9 s + 绑定 0.08 s `segs=[('npu',382)]` coverage=1.0。
- API `status=success`，API wall **634.01 s**（execution_start→success 632.42 s）；输出 `artifacts/z30_comfy_hybrid_1080_bf16_8step.png` 1080×1920 RGB / 2,661,331 B（mean 119.31 / std 44.82 / min 17 / max 255），画面完整（白发狐耳少女白裙夕阳屋顶），无噪声/转置错位。相对 Z18 同尺寸 NPU-only BF16 8 步稳态均值 114.47 s 约 **2.59×**（跨时段参考）。

多步采样最终 latent / 图像精度（2 步，`safetensors` `latent_tensor`；PNG float32）：

| 尺寸 | 对比 | latent cos | latent maxabs | latent meanabs | 图像 PSNR | 图像 pixel cos |
|---|---|---|---|---|---|---|
| 1024×1024 | hybrid vs NPU-only | 0.98599005 | 4.244441 | 0.391071 | **33.024 dB** | 0.9989526 |
| 1024×1024 | GPU-only vs NPU-only | 0.97718882 | 4.81173 | — | 30.599 dB | 0.9982426 |
| 1024×1024 | hybrid vs GPU-only | 0.98439760 | 4.27110 | — | 31.596 dB | 0.9985628 |
| 1080×1920 | hybrid vs NPU-only | 0.94550576 | 10.82337 | 0.76742 | **29.157 dB** | 0.9973636 |
| 1080×1920 | GPU-only vs NPU-only | 0.925525 | 19.2287 | — | 26.043 dB | 0.995674 |
| 1080×1920 | hybrid vs GPU-only | 0.962677 | 21.012 | — | 28.025 dB | 0.996997 |

- 单步 eps cos ≥ 0.99997，多步采样最终 latent cos 受 BF16/FP16 数值域在采样链中的放大而下降（1024 0.9860 / 1080 0.9455），但 hybrid 位于 NPU-only 与 GPU-only 之间且始终比纯 GPU-only 更接近 NPU-only；图像 PSNR 33.0/29.2 dB，1080 构图方向与 NPU-only 一致（转置修复正确）。2 步图为 Hyper 8 步模型仅跑 2 步的模糊夕阳构图；最终 8 步 hybrid 输出 `artifacts/z30_comfy_hybrid_1080_bf16_8step.png` 画面完整（见上）。

### 4. 验收对照

- ✅ `forward_prefix` 通用任意尺寸/任意 context、不重建图不新增编译；单测覆盖。
- ✅ 真实 ComfyUI zero hybrid 日志明确 `backend=zero`、`NPUprefix/GPUneg/GPUsuffix/wall`；单步 eps cos ≥ 0.99997、多步图像 PSNR ≥ 29 dB。
- ✅ 1024 稳态单步 wall −63.7%、1080 −64.7%，远超 20% 目标。
- ✅ 默认切分点由实测确定并改为 `input`，配置可调。
- 门禁结果见 `docs/goal.md` / `docs/roadmap.md` Z30 条目（全量 pytest、`bench/selfcheck.py --full`、`bench/coverage_gate.py --quick/--full`、`bench/selfcheck.json` 刷新）。
# Z20 任意非规则 900×900 全链路与 1920×1080 横屏 8 步验收

> 日期：2026-12-23
> 约束：延续「任意、通用、0 编译」；本轮**未新增任何内核/分辨率枚举桶**，全部路径 `compile_calls=0`，`vcl_loaded=false`。
> 口径：SDXL，Hyper-SDXL-8steps LoRA@0.8，BF16（FP16 常驻权重 + 逐算子 BF16 RNE），attn_chunk_tokens=1024。

## Z20-0 900×900 非规则整图全链路（UNet 113×113 → VAE → 904×904 裁 900×900）

独立脚本 `artifacts/_z20_irregular_full.py`：真实 checkpoint + Hyper LoRA@0.8 + BF16 的 `ZeroSDXLUNet` 接受 `(1,4,113,113)`（900/8=112.5 → ceil 113），输出 latent 按 113×113 原尺寸返回；随后 `NpuVaeRuntime.decode(..., tile=32, overlap=8)` 按 5×5 贴边分块拼出 904×904，再裁出 900×900。

| 阶段 | 数值 |
|---|---|
| UNet 权重载入 f16 | 16.63 s（1672 张量） |
| UNet 首次建图 | 65.70 s（80/80 块）+ 预排版 6.58 s（linear_f=739 / conv_ohwi=51 / 5117.2 MB） |
| UNet 首次前向（含上述一次性） | 139.24 s |
| UNet 输出 | `(1,4,113,113)` float32，全部有限；mean 0.01798 / std 0.81287 / min −3.453 / max 3.516 |
| NPU VAE decode（tile32/overlap8，5×5=25 tiles） | **21.93 s**（复跑 22.34 s），输出 `(1,3,904,904)` float32 全部有限；mean 0.07289 / std 0.10182 / min −0.3669 / max 0.5614 |
| NPU 输出裁 900×900 | mean 0.07309 / std 0.10186；`artifacts/z20_irregular_900_npu.png`（944,939 B，SHA16 `d2f2507f3aa67f79`） |

### 与 XPU PyTorch VAE 对拍（区分整图 vs 分块口径）

| 参考口径 | 耗时 | 与 NPU tile32 对比 |
|---|---|---|
| XPU PyTorch VAE **整图** decode（`AutoencoderKL`，f16） | 6.43 s | cos 0.96822 / maxabs 0.6908 / meanabs 0.03104——整图在中间 attention 做全局混合，而 tile32 分块只做局部 attention，**两者不是同一算法口径**，仅作非退化参照 |
| XPU PyTorch VAE **同口径 tile32/overlap8** 5×5 拼图 | 7.13 s | **cos 0.999844** / maxabs 0.04541 / meanabs 0.002503，分块起点 ys=xs=[0,24,48,72,81] |

同口径 tile32 拼图与 NPU 输出差异来自 f16 分块数值路径（cos 0.999844、mean abs 0.0025）；证明非 8 倍数、非整 tile 的 113×113 latent 在 UNet 与 VAE 全链路均可按原尺寸运行，无需任何新内核/分辨率桶。`artifacts/z20_irregular_900_gpu_tiled.png`（947,934 B）、`artifacts/z20_irregular_900_gpu.png`（整图参考，804,837 B）。

## Z20-1 真实 ComfyUI 1920×1080 横屏 8 步整图（BF16，Hyper LoRA@0.8）

单进程 ComfyUI 8188（zero-only，`NPUX_PLUGIN_CONFIG=artifacts/_npux_config_z20_1080p_landscape.json`，`latent_height=135 / latent_width=240`，`offload_native_clip_for_sampling=true`，GPU 负向开启），工作流 `_z20_comfy_1080p_8step_api.py`：`NPUXLoadSDXL` → `NPUXSetMode(NPU+GPU)` → 正/负 `CLIPTextEncode` → `EmptyLatentImage(1920×1080)` → `KSampler(steps=8, cfg=1.8, seed=20261214, euler_ancestral/normal)` → `VAEDecode` → `SaveImage`。

| 项目 | 数值 |
|---|---|
| prestartup（zero-only） | 6.92 s（driver 0.04 / zero init 1.97） |
| 原生模型加载 + LoRA bake | 14.38 s（xpu 6877.6 MB） |
| CLIP bigG | 导出 10.7 s `segs=[('npu',802)]` / 零编译绑定 2.95 s / coverage=1.0 / compile_calls=0 |
| CLIP-L | 导出 3.5 s `segs=[('npu',326)]` / 绑定 0.38 s / coverage=1.0 / compile_calls=0 |
| 采样前释放 native CLIP + runner | release-all 1.49 s，释放 2 个 CLIP NPU runner |
| zero UNet 一次性 | 权重 f16 38.25 s + 建图 89.30 s + 预排版 8.07 s = **135.62 s**（Z18 140.48 s，属系统波动） |
| step 1 | NPU **262.18 s** / GPU 12.39 s / wall 262.34 s（扣一次性≈126.6 s） |
| step 2–8 NPU | 121.13 / 115.59 / 122.15 / 114.49 / 113.80 / 119.98 / 121.50 s，**均值 118.38 s**（GPU ~6.6 s/步） |
| 8 步 NPU 合计 | 1090.82 s（扣一次性≈955.2 s）；对比 Z18 均值 114.47 s 为 +3.4%，属同机波动区间 |
| VAE | 导出 3.2 s `segs=[('npu',382)]` / 绑定 0.08 s / coverage=1.0 / compile_calls=0；step8 结束到 execution_success≈104 s（含整图 135×240 decode） |
| execution_start→success | **1244.16 s**（timestamp 差）；API wall **1246.69 s**（Z18 1221.71 s，+2.0%） |
| 输出 | `artifacts/z20_comfy_zero_only_1920x1080_bf16_8step.png`，**1920×1080** RGB，2,630,718 B，SHA16 `621bbde0e8a172a7`；mean 115.21 / std 44.41 / min 18 / max 255，全部有限；白发狐耳少女白裙夕阳屋顶画面完整、横向构图正常 |

说明：Z18 已验证 1080×1920 竖屏 8 步质量图与像素级可复现性；本轮补齐 **1920×1080 真 1080P 横屏**全流程（含 CLIP、UNet 8 步、VAE 整图 decode 与输出），确认分辨率方向切换不影响任意形状路径。测试后已停止 ComfyUI，8188 无 LISTEN（仅 TimeWait），D 盘正式 `npux_config.json` 未改（SHA256 `186EC8FF...63384A`）。

## Z20-2 完整门禁与文档收口

- `bench/selfcheck.py --full`（`.venv` Python）：**ALL GREEN 3 项 816.4 s**（`artifacts/_z20_selfcheck_full.log`、`bench/selfcheck.json`）
  - 单测 `pytest tests`：exit=0，804.4 s
  - `torch.export` 桥接 PoC：exit=0，8.5 s
  - IR→VCL→NPU 最小闭环 `examples/mlp_e2e.py`：exit=0，3.5 s
- 本轮无代码改动（仅新增验证脚本/配置/报告与门禁记录），因此未改变既有单元测试集；Z19 全量记录为 1002 收集 / **1001 passed / 1 skipped / 0 failed**（`artifacts/_pytest_all_z19.log`）。

## 产物索引

- 非规则全链路：`artifacts/_z20_irregular_full.py`、`_z20_irregular_full.log`、`_z20_irregular_900_full.json`、`_z20_latent_113.npy`、`_z20_vae_tiled_check.py`、`_z20_vae_tiled_check.log`、`_z20_vae_tiled_check.json`、`_z20_vae_npu_904.npy`
- 900×900 输出与参考：`artifacts/z20_irregular_900_npu.png`、`z20_irregular_900_gpu_tiled.png`、`z20_irregular_900_gpu.png`
- 1080P 横屏：`artifacts/_npux_config_z20_1080p_landscape.json`、`_z20_comfy_1080p_8step_api.py`、`_z20_1080p_plugin.log`、`_z20_1080p_server.log/.err.log`、`_z20_1080p_server.pid`、`_z20_1080p_api.log`、`_z20_1080p_result.json`、`z20_comfy_zero_only_1920x1080_bf16_8step.png`
- 门禁：`artifacts/_z20_selfcheck_full.log`、`bench/selfcheck.json`
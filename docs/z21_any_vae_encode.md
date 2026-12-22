# Z21 任意尺寸 VAE 编码：整图动态直连（900×900 / 675×900 / 512×512 / 1920×1080）

> 目标锚点：`docs/goal.md`。本轮继续围绕 **「任意、通用、0 编译」**：不新增内核、不枚举分辨率桶、不编译 VCL，编码器按真实 H×W 动态建图整图直连；全部路径 `compile_calls=0`。

## 1. 问题与根因

`comfy_plugin/ComfyUI-NPUX/npux_npu_vae.py::NpuVaeRuntime.encode` 原先：

- 硬性要求图像 H/W 为 8 的倍数，非 8 倍数（如 900×900）直接 `ValueError`。
- 大尺寸走固定 256×256 像素分块 runner，并要求两维都可被 256 tile 覆盖；混合维度（如 320×128）存在形状/坐标对齐问题。
- 编码器内部 GroupNorm 是**整图统计**，按像素分块编码会在瓦片间引入归一化偏差。实测旧分块路径 512×512 对 GPU f32 参考仅 **cos 0.99550 / meanabs 0.1458 / rel_l2 9.48%**，而整图直连可达 **cos 0.999857 / meanabs 0.01511 / rel_l2 1.69%**。

LDM/ComfyUI encoder 的三次 stride-2 下采样均为 floor 语义（每个 downsample 前右下 pad 1 再 stride=2），因此任意 H/W（>=8）输出 latent 空间为 `floor(H/8) × floor(W/8)`。

## 2. 改动

`comfy_plugin/ComfyUI-NPUX/npux_npu_vae.py`：

- 新增 `NpuVaeRuntime.encode_plan(h, w)`：校验 `h>=8 and w>=8`，返回 `(h, w, h//8, w//8)` 的整图动态计划。
- `encode()` 对任意 H/W（含非 8 倍数）直接 `_get_runner(ckpt, "encoder", H, W)` 动态导出整图编码图并执行，不再走像素分块；保留 batch 维逐样本执行与 float32 CPU 输出。
- 删除 encoder 的 256px 分块 runner/`_encode_one` 分支与 `_enc_runner()`；`decode` 路径不变。

`tests/test_zero_runtime.py` 新增 `test_vae_encoder_arbitrary_shape_plan`，覆盖 900×900、675×900、64×96、8×8、320×128、256×320、512×512、1024×1024、512×256、1920×1080 及 <8px 报错。

## 3. 数值与性能实测（真实 checkpoint，BF16 严格口径，FP16 常驻）

测试输入为 `np.random.default_rng` 生成的 uniform[-1,1] f16 图像；GPU 参考为 XPU PyTorch 原生 `AutoencoderKL.encode`（float32），输出取 moments 前 4 通道 mean。

| 输入 H×W | 计划/输出 latent | NPU 耗时 | vs GPU f32 cos | meanabs | rel_l2 | 有限值 |
|---|---:|---:|---:|---:|---:|---|
| 900×900 | 900,900 → 112×112 | 20.27 s（runtime.encode 含导出） | 0.999814 | 0.02197 | 1.94% | 是 |
| 675×900 | 675,900 → 84×112 | 13.02 s | 0.999892 | 0.02078 | 1.47% | 是 |
| 512×512 | 512,512 → 64×64 | 6.41 s | 0.999857 | 0.01511 | 1.69% | 是 |
| 1920×1080 | 1920,1080 → 135×240 | 45.17 s | 0.999823 | 0.01739 | 1.88% | 是 |

900×900 细节：

- 纯 runner `run` 16.49 s，导出+绑定 6.13 s（`artifacts/_z21_encode_probe.json`）。
- NPU vs GPU f32：cos 0.999876 / meanabs 0.02104 / rel_l2 1.58% / q99 0.135 / q999 1.068 / maxabs 4.33（`artifacts/_z21_encode_check_900.json`）。
- 同一输入 GPU f16 vs GPU f32：cos 0.997731 / meanabs 0.08202 / rel_l2 6.82% / maxabs 11.05；即 NPU 的 FP16 存储 + BF16 逐算子舍入路径比 GPU PyTorch 原生 f16 更接近 f32 参考。
- 512×512 旧分块路径对照：旧代码（修改前）5.31 s / cos 0.995498 / meanabs 0.1458；新整图直连 6.41 s / cos 0.999857 / meanabs 0.01511，用 +1.1 s 换取精度恢复。

## 4. 真实 ComfyUI VAEEncode → KSampler → VAEDecode img2img（900×900 输入）

配置与工作流：

- 临时配置 `artifacts/_npux_config_z21_img2img_900.json`（zero-only / BF16 / Hyper-SDXL-8steps LoRA@0.8 / attn_chunk1024 / offload_native_clip_for_sampling=true / GPU 负向开启）。
- 工作流 `artifacts/_z21_comfy_img2img_900_api.py`：`NPUXLoadSDXL → NPUXSetMode(NPU+GPU) → CLIPTextEncode(正/负) → LoadImage(z21_input_900.png) → VAEEncode → KSampler(steps=2, cfg=1.8, denoise=0.55, seed=20261223, euler_ancestral/normal) → VAEDecode → SaveImage`。
- 输入图 `artifacts/z21_input_900.png` 为 Z20 横屏质量图的 900×900 中心裁剪。

实测（`artifacts/_z21_img2img_plugin.log`、`_z21_img2img_result.json`）：

- prestartup 6.36 s；原生 GPU 模型+LoRA bake 18.08 s（LoRA 788 张量合并 4.98 s，xpu_mem 6884 MB）。
- **VAEEncode**：ComfyUI 核心 `vae_encode_crop_pixels` 默认 `crop_input=True`，把 900×900 中心裁剪到 896×896（像素边缘各裁 2px，这是 ComfyUI 对非 8 倍数输入的既有语义，GPU 路径同样如此）；NPU encode 对 896×896 动态整图建图，导出 3.2 s / `segs=[('npu',203)]` / 绑定 0.09 s / coverage=1.0 / `compile_calls=0`。
- CLIP bigG 9.6 s + 7.29 s、CLIP-L 4.7 s + 0.61 s，coverage=1.0 / `compile_calls=0`；采样前释放 2 个 CLIP NPU runner。
- ZeroSDXLUNet 首次建图 shape=112×112：f16 权重 38.56 s + 建图 86.7 s + 预排版 8.47 s = 133.73 s（5117.2 MB，linear_f=739/conv_ohwi=51）。
- step1 NPU 189.60 s / GPU 11.51 s / wall 189.74 s；step2 NPU 48.29 s / GPU 2.30 s / wall 48.30 s。
- **VAEDecode**：112×112 动态整图导出 2.8 s / `segs=[('npu',230)]` / 绑定 0.10 s / coverage=1.0 / `compile_calls=0`。
- `status=success`，API wall **379.62 s**；输出 `artifacts/z21_comfy_img2img_900_bf16_2step.png`：**896×896** RGB / 1,054,401 B，SHA16 `7a403cdee55a156b`，mean 133.06 / std 41.82 / min 0 / max 255，画面完整。
- 运行后已停止 ComfyUI，8188 无 LISTEN；D 盘正式 `npux_config.json` 未改（SHA256 `186EC8FF...63384A`）。

> 说明：ComfyUI 节点默认会先把输入中心裁剪到 8 的倍数（900→896），所以节点实际编码 896×896；NPU VAE runtime 本身对 900×900 非裁剪整图的编码已在第 3 节单独实测（112×112 latent）。

## 5. 回归与收口

- 专项单测：`pytest tests/test_zero_runtime.py -k 'vae_decoder_adaptive_tile_plan or vae_encoder_arbitrary_shape_plan'` → **2 passed**。
- 全量门禁：`bench/selfcheck.py --full` → **ALL GREEN 3 项 825.3 s**（单测 812.8 s exit=0 / torch.export 桥接 PoC 6.5 s exit=0 / IR→VCL→NPU 最小闭环 6.0 s exit=0，`artifacts/_z21_selfcheck_full.log`、`bench/selfcheck.json`）；`pytest tests` 收集 1003 项（Z20 基线 1002 项 + 新增 `test_vae_encoder_arbitrary_shape_plan` 1 项），结果 **1002 passed / 1 skipped / 0 failed**。
- 插件同步：E 源 `comfy_plugin/ComfyUI-NPUX/npux_npu_vae.py` → D 运行副本 `D:\ComfyUI_windows_portable_intel\ComfyUI\custom_nodes\ComfyUI-NPUX\npux_npu_vae.py`，两者 SHA256 一致 `7A97958265C820908708CE108D041511C25B0B19670A3CB0C4A24143F40627F3`。
- 本轮改动文件：`comfy_plugin/ComfyUI-NPUX/npux_npu_vae.py`、`tests/test_zero_runtime.py`、`docs/z21_any_vae_encode.md`、`docs/roadmap.md`、`docs/goal.md`。
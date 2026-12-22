# Z15 BF16 1080×1920 实测 / GPU 对比 / ComfyUI zero 插件大图采样

> 2026-12-22。所有测试默认口径：Hyper-SDXL-8steps-lora@0.8，`--mode bf16`（FP16 常驻 + 逐算子 BF16 RNE 舍入），零编译（`compile_calls=0`）。

## 1. BF16 1080×1920 零编译 UNet 基准

命令（默认 Hyper LoRA）：

```
E:\NPUX\.venv\Scripts\python.exe bench\z6_zero_unet_bench.py --mode bf16 ^
  --height 135 --width 240 --runs 1 --reference --attn-chunk-tokens 1024 ^
  --stage Z14-BF16 --json artifacts\_z14j_bench1080_bf16_hyper.json
```

- `weight_mode=bf16`，`bf16_activation_rounding=true`，`bf16_f32_fallback_tensors=[]`。
- LoRA：`Hyper-SDXL-8steps-lora.safetensors@0.8`（788 个权重命中）。
- 一次性：权重 BF16 合并/载入 146.49 s（1672 张量 5,120,335,368 B）；建图 71.4124 s（export 48.2193 / bind 8.3649）；预排版 7.1627 s（739 linear / 51 conv，5,117,178,880 B）。
- `run_times_s=[347.681]`；扣除一次性载入+建图+预排版后 **首跑纯前向 ≈ 122.6 s**（`347.681−146.49−71.4124−7.1627`）。未跑第二次，因此不把它当稳态口径。
- 精度：`reference_cos=0.999996318` / `reference_maxabs=0.015737`（reference 同权重同 BF16 语义 torch f32 前向 55.542 s）。
- 规模：`kernel_calls=31444`、`graphs_loaded=30`、`static_feed_hits=11558`、`graph_bytes_total=929,848,324`、`graphs_evicted=0`、`compile_calls=0`、`vcl_loaded=false`。
- 内存：峰值 wset **11413.0 MB**，peak private 20733.3 MB，RSS after 7773.1 MB。
- 对比：同尺寸 f16 Z14 纯前向 94.1261 s（本次未同场再测 f16）；128×128 BF16 稳态 46.0647 s vs f16 39.4337 s（+16.8%）。1080×1920 的激活舍入工作量大，BF16 相对额外约 28 s（约 +30%，参考本次 reference 55.54 s 反而快于 Z14 f16 的 57.42 s，说明不是系统变慢掩盖了 BF16 开销）。

## 2. GPU 原生 BF16 / FP16 对比（Intel Arc XPU）

脚本：`bench/bench_gpu_unet_bf16.py`（ComfyUI embedded python，torch 2.13.0+xpu，`Intel(R) Arc(TM) Graphics`），同一 checkpoint、Hyper-SDXL-8steps LoRA@0.8（`patch_model()` 合并并 cast 到目标 dtype），latent `(1,4,136,240)`（与 NPU 内部 padded 尺寸相同的工作量）。

| dtype | warmup 1 | timed runs | 稳态 | 峰值 XPU alloc |
|---|---:|---:|---:|---:|
| bf16 | 11.597 s | 7.1323 / 7.1590 s | **7.1323 s** | 6864.5 MB |
| fp16 | 10.836 s | 6.8695 / 6.8818 s | **6.8695 s** | 6872.6 MB |

- GPU 原生 BF16 仅比 FP16 慢约 3.8%（7.1323 vs 6.8695 s），说明 Arc 上 BF16 算力基本与 FP16 同级；NPU zero BF16 的额外开销来自**软件模拟 BF16 舍入**而不是精度本身。
- 对比 NPU zero BF16 纯前向 ≈122.6 s：GPU 原生 BF16 7.1323 s，**GPU 快约 17.2×**（NPU zero f16 94.13 s：GPU 快约 13.2×）。这是单 UNet 前向稳态口径，不含 ComfyUI 调度/采样器/VAE；也说明当前 NPU zero 后端的瓶颈主要是 host/NPU 调度与软件 BF16 舍入，而不是硬件访存 8 GB/s 本身。

## 3. ComfyUI zero 插件真实 1080×1920 采样（BF16 + Hyper LoRA）

配置（临时 `artifacts/_npux_config_z15_zero_bf16.json`，测试后已恢复原配置，SHA256 `186EC8FF...63384A`）：

- `npu_unet_backend="zero"`、`zero_unet_weight_mode="bf16"`、`zero_attn_chunk_tokens=1024`；
- `loras=[Hyper-SDXL-8steps-lora.safetensors@0.8]`（只挂 Hyper）；
- `keep_heavy=false`、`prewarm=false`、`warmup_gpu=false`、`hybrid_positive=false`。

真实工作流：`NPUXLoadSDXL → NPUXSetMode(NPU+GPU) → CLIPTextEncode×2 → EmptyLatentImage(1080×1920) → KSampler(steps=1, cfg=1.8, seed=20261214, euler_ancestral/normal) → VAEDecode → SaveImage`。

- prestartup：池分配 5120.34 MB，冷启动 pool fill 272.48 s，`prestartup READY total=280.74 s`；首次 `NPUXLoadSDXL` 因配置 checkpoint 用 H 盘路径而 ComfyUI 解析成 D 盘路径（同一文件，SHA256 均为 `E7F8BB2E...074C6`）触发一次 31.75 s 共享池重灌，随后复用。
- CLIP：CLIP-G 导出 13.2 s / bind 3.21 s，CLIP-L 导出 4.7 s / bind 0.53 s，均 `coverage=1.0`、`compile_calls=0`。
- zero UNet 懒建图：`shape=136x240 ctx=77 mode=bf16`；载入 BF16 权重 75.57 s、80 块建图 108.0 s、预排版 9.93 s（739 linear / 51 conv，5117.2 MB）。
- step 1：`backend=zero NPU 356.34 s GPU 23.24 s wall 356.39 s`。其中一次性权重载入+建图+预排版约 193.5 s，**插件内含一次性开销的首步纯前向≈162.8 s**；比裸 bench 122.6 s 多约 40 s，与同时并行跑 GPU 负向分支（GPU 23.24 s）及 ComfyUI/插件线程 host 争用一致。
- VAE：`VAE decode tile 240x135` 导出 4.5 s / bind 0.09 s / `coverage=1.0` / `compile_calls=0`；未出现之前 256 冒烟的 `zeGraphInitialize OOM`。
- 端到端：`status=success completed=True`，`execution_start→success` **535.156 s**，API wall **538.17 s**。
- 输出：`artifacts/z15_comfy_zero_1080_bf16_1step.png`，1080×1920，2,140,759 B，RGB min 9 / max 255 / mean 115.91 / std 45.26，非退化；1 步 Hyper 0.8 仅是功能冒烟图，画面呈柔和黄昏云层/人物轮廓（步数不足，未按 8 步质量验收）。
- 测试后已停 ComfyUI（8188 无监听）、恢复 `npux_config.json` 并核对 SHA256 一致。

## 4. 发现的问题与下一步

1. **插件 zero 后端仍完整初始化 legacy 动态池**：即使 `npu_unet_backend=zero`，prestartup 仍分配并填充 5120.34 MB 共享池、加载 legacy 图并构建 pack，与 zero 的 5.1 GB 权重形成双份常驻，冷启动多耗 272 s，并压缩了 1080 大图的内存余量。下一步应做 zero-only prestartup 分支（跳过 `DynamicUNetRuntime`/pack/legacy 预热，只保留 te/le/CLIP/VAE 与 `ZeroSDXLUNet`），或至少按 backend 条件懒加载 legacy。
2. **checkpoint 路径规范化**：配置路径与 `folder_paths.get_full_path()` 返回路径同文件不同盘符会导致 `load_model_bundle` 误判热切换并重灌 5.1 GB 池；应按 realpath/文件指纹比较。
3. **BF16 1080 稳态复测**：本轮只跑 1 run，122.6 s 是扣一次性开销后的首跑纯前向；下一步补 2-run 稳态并检查系统平稳时 f16 1080 是否回到 ≤92 s 档。
4. 1080 大图 8 步采样成本仍高（BF16 单步 ~2.7 min，8 步约 22 min），后续需先做 host/调度优化与 BF16 舍入进一步向量化，再考虑端到端多步质量图。
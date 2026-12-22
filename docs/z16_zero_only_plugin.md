# Z16 系统平稳复测 / helper 修复剖析 / zero-only 插件 prestartup（2026-12-22）

> 严格围绕「任意、通用、0 编译」：不新增编译内核（manifest 保持 496）、无分辨率/固定宽度枚举桶，全部 `compile_calls=0`、`vcl_loaded=false`，快路径保留 numpy 通用回退。默认测试口径 Hyper-SDXL-8steps-lora@0.8、BF16（FP16 常驻 + 逐算子 BF16 RNE）。

## Z16-0 1080×1920 f16 复测与 helper 修复后 128 cProfile

| 项目 | 结果 |
|---|---|
| 1080×1920 f16 复测 | `artifacts/_z16_bench1080_f16.json`，stage `Z16-f16-1080`，命令 `bench/z6_zero_unet_bench.py --mode f16 --height 135 --width 240 --runs 1 --reference --attn-chunk-tokens 1024 --no-lora --stage Z16-f16-1080`。`run_times_s=[285.8584]`；一次性项：权重载入 **51.73 s**（冷页，1672 张量）、建图 **67.0314 s**、预排版 **70.2407 s**（冷页，正常约 5.8 s）→ 纯前向 **96.8563 s**（Z14 94.1261 s，+2.90%）；reference 58.534 s（Z14 57.415 s，+1.95%）；cos **0.9999998975831358** / maxabs **0.0030298233032226562** 与 Z14 一致；31444 calls、`compile_calls=0`、峰值 wset 9233 MB。结论：本次系统仍受冷页/波动影响（load+prelayout 多 115 s），纯前向未回到 ≤94 s，不能归因于代码回退。 |
| helper 修复后 128 cProfile | `artifacts/_z16_prof128.py` → `_z16_prof128.log/.pstats`：exec **40.7869 s**（旧 `_z14_prof128_b` 41.3168 s）。`_fast_ascontiguous` 488 calls / 0.733 s cum（line 5036）；`numpy.ascontiguousarray` 总 1501 calls / **0.016 s**（旧 1541 calls / 1.443 s，其中 180 calls/1.442 s 来自 `_fast_ascontiguous` 回退），回退热点已消除。新 top：`Graph.run` 22.070/25.741 s、`torch.copy_` 25696 calls/6.041 s、`_thread.lock.acquire` 51 calls/1.444 s（prefetch 等待）、`execute` 1.133 s、`contiguous` 1.081 s、`torch.softmax` 0.899 s、`_fast_copy` 16373 calls/2.475 s cum；static 6769 hits / 13.8615 GB。 |
| 插件同文件路径判定修复 | `npux_plugin_runtime.py` 新增 `_same_ckpt_path`：两路径均存在时用 `os.path.samefile`，异常回退 `normcase(abspath)`；`load_model_bundle` 用其替代纯字符串路径比较，避免同一文件经相对/大小写/`.` 片段误触发热切换。新增 `test_plugin_same_ckpt_path_detects_same_file_aliases`。注意：H: 与 D: 两份独立副本 `samefile` 为 False（不是硬链接），zero-only 下切换成本仅 0.46 s 懒重建，无 legacy 池重灌。 |

## Z16-1 zero-only 插件 prestartup（跳过 legacy 池 / 图 / pack / prewarm）

### 实现

- `ZeroSDXLUNet.__init__` 新增可选 `runtime=None` 并透传 `ZeroCompileBackend(runtime=runtime)`，允许插件在 prestartup 提前创建并共享 `npux.zero.Runtime()`。
- `init_runtime_from_config` 在 `npu_unet_backend=zero` 时走 zero-only 分支：**不再构造 `DynamicUNetRuntime`（5120 MB 共享池）、VCL 图、WeightPack、`SDXLThinRuntime`、prewarm**，也不要求 legacy `index` 文件存在；只构造 `ZeroSDXLUNet`（懒建图）+ 读 `time_embed/label_emb` 小权重 + 创建 `npux.zero.Runtime()`。**关键顺序**：`npux.zero.Runtime()` 必须在 ComfyUI 触碰 `torch.xpu` 之前构造（本次实测 driver 初始化 0.04 s，zero init 1.96 s），否则驱动被 GPU-only 枚举污染，NPU CLIP/UNet 报「没有找到带 ZE_extension_graph 的 NPU 驱动」。
- `NPUXLoadSDXL` 在 zero-only（`_STATE["rt"] is None`）下改用 ComfyUI 原生 `load_checkpoint_guess_config` 获取 MODEL/CLIP/VAE，并按 `loras` 用 `load_lora_for_models(..., strength_clip=0.0)` 只合 UNet（对齐 legacy 池只合 UNet 的口径）；GPU 负向/纯 GPU 走原生 XPU 模型，不再走共享池 staging。原生 CLIP/VAE 仍写入 `_npux_ckpt_path` 供 NPU 适配器定位权重。
- `_hot_switch_zero_only`：zero-only 切 checkpoint 时重建 `ZeroSDXLUNet`（复用同一个 `zero.Runtime()`）+ 原地刷新 TE/LE + 更新 `HotSwitchState`，无共享池重灌；`make_npu_hook` 允许 `rt=None`（legacy 后端缺失时显式报错）。
- 单元测试新增 `test_zero_unet_accepts_shared_prestartup_runtime`、`test_plugin_zero_only_prestartup_skips_legacy_pool`、`test_plugin_zero_only_hot_switch_rebuilds_zero_without_pool`、`test_plugin_zero_only_native_loader_applies_unet_lora_only`。

### 真实 ComfyUI 1080×1920 BF16 1 步验收

临时配置 `artifacts/_npux_config_z16_zero_only_bf16.json`：`npu_unet_backend=zero`、`zero_unet_weight_mode=bf16`、`zero_attn_chunk_tokens=1024`、仅 Hyper LoRA@0.8、latent 240×135、`keep_heavy=false`/`prewarm=false`/`warmup_gpu=false`、checkpoint 写 H 盘路径；ComfyUI embedded python `main.py --listen 127.0.0.1 --port 8188`，工作流 `NPUXLoadSDXL → NPUXSetMode(NPU+GPU) → CLIPTextEncode×2 → EmptyLatentImage(1080×1920) → KSampler(steps=1,cfg=1.8,seed=20261214,euler_ancestral/normal) → VAEDecode → SaveImage`。

| 项目 | Z15（legacy 池 + zero） | Z16 zero-only | 变化 |
|---|---|---|---|
| prestartup | 280.74 s（冷池 fill 272.48 s） | **6.20 s**（driver 0.04 + zero init 1.96；pool 0.0 MB / resident 0） | **−274.54 s（−97.8%）** |
| 首次加载 | 误热切重灌池 31.75 s + 池加载 5.32 s | zero-only 热切 0.46 s + 原生模型 11.64 s（`xpu_mem_after=6876.5 MB`，LoRA 1） | 无池重灌；原生 GPU 权重就绪 |
| CLIP NPU | bigG 导出 13.2/bind 3.21 s；CLIP-L 4.7/0.53 s，coverage 1.0 | bigG 导出 13.5/bind 2.90 s；CLIP-L 5.1/0.41 s；coverage 1.0 / `compile_calls=0`，无回退 | 持平 |
| Zero 一次性开销 | 权重载入 75.57 s + 建图 108.0 s + 预排版 9.93 s = 193.5 s | 权重载入 72.88 s + 建图 100.8 s + 预排版 8.56 s = **182.24 s** | −11.3 s |
| step 1 NPU+GPU | NPU 356.34 s / GPU 23.24 s / wall 356.39 s | **NPU 336.06 s / GPU 16.85 s / wall 336.25 s**；扣一次性首步纯前向≈**153.8 s** | NPU −20.3 s，GPU −6.4 s |
| VAE decode 240×135 | 导出 4.5 s/bind 0.09 s | 导出 4.5 s/bind 0.10 s，coverage 1.0 / `compile_calls=0` | 持平 |
| 端到端 | execution 535.156 s / API wall 538.17 s | **execution 497.31 s / API wall 500.31 s** | **−37.86 s** |
| 输出 | `artifacts/z15_comfy_zero_1080_bf16_1step.png` 2,140,759 B，mean 115.91/std 45.26 | `artifacts/z16_comfy_zero_only_1080_bf16_1step.png` 1080×1920 RGB，2,171,598 B，min 0/max 255/mean **115.08**/std **45.16**，有限值；与 Z15 图 mean abs diff **4.45/255**、逐像素相同 9.16% | 画面语义一致（差异来自原生 GPU 负向分支精度/执行路径） |

- 日志：`artifacts/layout/_z16_zero_only_plugin.log`、`_z16_comfy_zero_only_server.log`、`_z16_comfy_zero_only_api.log`；测试后已杀 ComfyUI（8188 无监听），临时配置通过 `NPUX_PLUGIN_CONFIG` 注入，未改 D 盘正式 `npux_config.json`（SHA256 仍 `186EC8FF...63384A`）。
- 发现并解决：① 单纯跳过 legacy runtime 后，ComfyUI 先初始化 torch.xpu 会导致 NPU 驱动报错 → 通过 prestartup 提前构造并共享 `npux.zero.Runtime()` 解决；② H:/D: 两份独立 checkpoint 副本不是硬链接，`samefile=False` → zero-only 下触发 0.46 s 懒重建，可接受；如需彻底消除可后续加 size+首尾块快速指纹。
- 回归：专项 `test_z6_zero_unet.py + test_zero_runtime.py` **88 passed / 1 warning / 25.31 s**；全量 `pytest tests -o addopts="" -q` **992 passed / 1 skipped / 199 warnings / 822.29 s**（Z14 为 987 passed，新增 5 项通过；日志 `artifacts/_pytest_all_z16.log`）。

## 下一步

1. 根据全量 pytest 结果收口提交。
2. BF16 1080×1920 补 2-run 稳态基准；在系统空闲/热页时再复测 f16 1080。
3. 1080 多步采样成本仍高（BF16 单步稳态约 2.5–2.8 分钟量级），优先压 host 调度/软件 BF16 舍入/与 GPU 并行争用，再做 8 步质量图。
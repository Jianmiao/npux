# Z19 任意非规则尺寸实跑与多提示词 CLIP 按需重载收口

> 日期：2026-12-23
> 约束：延续「任意、通用、0 编译」；未新增内核、未引入分辨率枚举桶，所有改动在插件 CLIP 生命周期与验证脚本层，`compile_calls=0`。
> 口径：SDXL UNet，Hyper-SDXL-8steps LoRA@0.8，FP16 常驻权重 + 逐算子 BF16 RNE，attn_chunk_tokens=1024。

## Z19-0 任意非规则尺寸真实前向（113×113，900/8=112.5→ceil）

独立 `ZeroSDXLUNet` 用真实 checkpoint + Hyper LoRA@0.8 + BF16 直接 `forward((1,4,113,113), temb, ctx)`，内部按 8 对齐 pad 到 120×120 再裁回：

| 项目 | 数值 |
|---|---|
| 权重载入 f16 | 16.11 s（1672 张量） |
| 首次建图 | 63.92 s（80/80 块） |
| f16 预排版 | 7.69 s（linear_f=739、conv_ohwi=51、5117.2 MB） |
| run1（含预取/首跑） | 139.46 s |
| run2 稳态 | **49.04 s** |
| 输出 | `float32`，shape `(1,4,113,113)`，全部有限，mean 0.01798 / std 0.81287 / min −3.453 / max 3.516 |
| 重复确定性 | run1 vs run2 `max abs diff = 0.0` |

证明零编译执行计划对非 8 倍数、非 2 的幂 latent 形状可真实前向并按原尺寸裁回；构建/前向不需要任何新内核编译。

## Z19-1 多提示词连续运行：CLIP lazy reload 重挂 NPU adapter

Z18 在采样前为省显存释放了原生 CLIP（`cond_stage_model=None`），下一 prompt 的 `NPUXDeviceSwitch` / CLIP encode 需要重新加载文本编码器。实跑第二个 prompt 暴露出两层问题：

1. 重载后没有重新挂 NPU adapter，会静默退回 CPU。
2. 原 lazy reload 用 `comfy.sd.load_clip(ckpt_paths=[ckpt], clip_type=CLIPType.STABLE_DIFFUSION)`，该入口面向**拆分出的独立 TE 权重文件**；对合并 SDXL checkpoint（键前缀 `conditioner.embedders.0/1.*`）只会构造出错误的单 CLIP-L（`layer=11`，bigG 缺失），第二 prompt 正向条件变成错误形状，KSampler 报 `mat1 and mat2 shapes cannot be multiplied (2x2304 and 2816x1280)`。

修复：

- `npux_npu_clip.py`：抽出幂等的 `attach_npu_clip_adapters(clip, mode)`（已挂 adapter 只更新 strict/启用，不重复包装）；`enable_npu_clip` 发现 `cond_stage_model is None` 或共享 state `released=True` 时先调用 `clip._npux_lazy_ensure_loaded(mode=mode, attach=False)` 重载，再对新 cond 重挂 adapter 并记录 `state["device_mode"]`。
- `npux_plugin_runtime.py::_install_native_clip_lazy_reload`：
  - 重载入口改为 `comfy.sd.load_checkpoint_guess_config(ckpt, output_vae=False, output_clip=True, output_clipvision=False, output_model=False)`，与首次加载同一条合并 checkpoint 猜配置路径，正确重建 SDXL 双编码器（bigG+CLIP-L）且不加载 UNet/VAE。
  - `_ensure_loaded(target, mode=None, attach=True)` 重载后按 `target._npux_device_mode` / `state["device_mode"]` 决定是否重挂 NPU adapter；`GPU only` 模式只重载不重挂。
  - 暴露 `target._npux_lazy_ensure_loaded(mode, attach)` 供 `enable_npu_clip` 调用；`_npux_lazy_rebind` 同步绑定 clone 的 ensure 回调。
- 新增单测：
  - `test_plugin_native_clip_lazy_reload_reattaches_npu_adapter`：NPU+GPU 重载后重挂 2 个 adapter；随后切 GPU only 重载但绝不重挂。
  - `test_plugin_enable_npu_clip_reloads_before_attaching`：`enable_npu_clip` 先 `ensure(mode, attach=False)` 再 attach，返回 clone 并写回 device_mode。
  - 既有 lazy reload 三例改为断言合并 checkpoint 的 `load_checkpoint_guess_config` 参数（`output_model=False, output_vae=False, output_clip=True`）。

## Z19-2 真实 ComfyUI 连续两 prompt 验收（128×128，BF16，Hyper LoRA@0.8，2 步）

单进程 ComfyUI 8188（zero-only，`offload_native_clip_for_sampling=true`，GPU 负向开启），同一工作流连续提交两条不同提示词（seed 20261223 白发狐耳少女 → 20261224 黑发红夹克少年）：

| 指标 | Prompt 1 | Prompt 2 |
|---|---|---|
| status / completed | success / True | success / True |
| API wall | 202.82 s（含一次性载入/建图/预排版） | **64.01 s**（复用已建 zero 图） |
| CLIP 路径 | bigG 导出 10.6 s `segs=[('npu',802)]` 绑定 2.72 s；CLIP-L 导出 3.5 s `segs=[('npu',326)]` 绑定 0.38 s | lazy reload **5.25 s (mode=NPU+GPU)**；bigG 导出 13.2 s `segs=[('npu',802)]` 绑定 6.93 s；CLIP-L 导出 6.0 s `segs=[('npu',326)]` 绑定 0.48 s；均 `coverage=1.0 compile_calls=0` 无回退 |
| 采样 | step1 NPU 137.90 s / GPU 5.73 s（含建图后首步）；step2 8.22 s | step 编号重置；step1 NPU 9.72 s / GPU 0.62 s；step2 8.42 s（已建图稳态） |
| VAE / 输出 | VAE NPU 导出 2.6 s+绑定 0.13 s；`z19_comfy_two_prompt_1.png` 128×128、27,237 B | VAE 复用；`z19_comfy_two_prompt_2.png` 128×128、28,357 B |
| 图像差异 | — | 两图 mean abs diff 105.34、max 255，确认确实换了提示词而非复用首图缓存 |

- 采样前两次均执行 `native CLIP release-all + xpu.empty_cache + trim` 并释放 CLIP NPU runner 2 个；第二 prompt 从磁盘/页缓存重建 CLIP 约 5.25 s，相比完整 cold load 的 13–17 s 明显低，且没有回退 CPU。
- 两 prompt 期间 zero UNet 未重新载入权重/建图（首次建图 84.0 s + 预排版 7.69 s 只发生一次），证明跨 prompt steady-state 生产路径打通。

## 产物索引

- 独立非规则形状脚本/数据：`artifacts/_z19_irregular_forward.py`、`artifacts/_z19_irregular_forward.log`、`artifacts/_z19_irregular_113_bf16.json`
- 两 prompt 脚本/配置/日志/结果：`artifacts/_z19_comfy_two_prompt_api.py`、`artifacts/_npux_config_z19_two_prompt.json`、`artifacts/_z19_two_prompt_plugin.log`、`artifacts/_z19_two_prompt_server.log/.err.log`、`artifacts/_z19_two_prompt_result.json`
- 两 prompt 输出图：`artifacts/z19_comfy_two_prompt_1.png`、`artifacts/z19_comfy_two_prompt_2.png`
- 回归日志：`artifacts/_pytest_z6_z19.log`（37 passed，EXIT=0）、`artifacts/_pytest_all_z19.log`（全量 1002 项：**1001 passed / 1 skipped / 0 failed / EXIT=0**）
- 代码改动：`comfy_plugin/ComfyUI-NPUX/npux_npu_clip.py`、`comfy_plugin/ComfyUI-NPUX/npux_plugin_runtime.py`、`tests/test_z6_zero_unet.py`
# NPUX 使用指南与支持范围

> 面向第一次接触 NPUX 的用户：按本文从安装走到 mobilenetv2 / SDXL 两个可复跑示例。
> 设计边界始终是：**运行路径不引入 OpenVINO runtime 或外部图推理 runtime；权重默认直接读取原始缓冲、
> 不重打包、不额外复制**。ONNX 前端、`.onnx` 加载与相关资产已于 2026-12-18 全部移除（见
> `docs/cleanup_onnx_2026-12-18.md`）；VCL 仅用独立的编译器 C 接口。

## 1. 安装与环境

要求：Windows + Intel Meteor Lake NPU（装好 NPU 驱动）；Python ≥ 3.10。
SDXL 的 NPU+GPU 并行分支使用系统 PyTorch XPU（Intel Arc），不依赖自研 OpenCL 后端。

```powershell
git clone https://github.com/Jianmiao/npux.git
cd npux
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,formats,hf]"
.\.venv\Scripts\python.exe examples\mlp_e2e.py     # 最小闭环：自研 IR → VCL blob → NPU → 对拍
```

`models/` 与 `artifacts/` 下的模型、索引、pack 和运行产物不入库；下文示例假设对应文件已在本地
（可用自己的模型导出，命令只依赖本地路径）。

## 2. 三行上手：原生权重 / PyTorch 图 → 选设备 → 运行

Python API 直接吃 `.safetensors` / `.pth` / `.gguf` 原始权重，不生成额外权重副本：

```python
import numpy as np, npux as nf
m = nf.load("bench/artifacts/p2/llama_tiny.safetensors",
            config=dict(model_type="llama", hidden_size=32, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2,
                        intermediate_size=64, rms_norm_eps=1e-6), device="npu")
y = m.run({"hidden": np.random.randn(1, 40, 32).astype(np.float32)})
```

PyTorch 模型走 `torch.export` 桥接（自动切 NPU 子图，其余算子留在 PyTorch XPU/CPU 回退）：

```powershell
.\.venv\Scripts\python.exe bench\poc_torch_export_npu.py
```

```python
from npux.frontend.torch_export import TorchExportRunner
runner = TorchExportRunner.from_module(model, (x,), fallback_device="auto")
y = runner.run(x)
```

- `device` 可选 `"npu"`（主线）/ `"cpu"`（保底）/ `"auto"`（按能力表选端）。
- 多段 pack 用 CLI 自动选路：`--plan auto`（缺 profile 的未知模型会自动采集并缓存 `profile.json`，
  `--no-auto-profile` 可关闭）。手动指定：`--plan npu`、`--plan cpu` 或
  `--plan '{"default":"cpu","segments":{"mnet_a":"npu","mnet_b":"cpu"}}'`。
- 原生权重容器（`.safetensors` / `.pth` / `.gguf`）统一由 `nf.load()` 加载；
  不带架构的容器传 `config=...`（见 README 的 Python API 示例）。

## 3. 示例一：最小闭环与原生 IR / WeightPack

### 3.1 最小闭环（自研 IR → VCL blob → NPU）

```powershell
.\.venv\Scripts\python.exe examples\mlp_e2e.py
```

### 3.2 torch.export 桥接（PyTorch 模型 → NPU 子图 + XPU/CPU 回退）

```powershell
.\.venv\Scripts\python.exe bench\poc_torch_export_npu.py
# ComfyUI 自带的 torch+xpu 环境也可直接跑（实测 trace: NPU → XPU sin → NPU）
D:\ComfyUI_windows_portable_intel\python_embeded\python.exe bench\poc_torch_export_npu.py
```

判据：`Gemm/Relu/ReduceMean/Add` 切进 NPU 段，`sin` 自动回退 PyTorch，混合输出 cos ≥ 0.99999。

#### 3.2.1 `torch.compile(backend="npux")`（X5 自动一步接入）

适合已有 PyTorch 模型/ComfyUI 子模块，希望不改 forward 代码就直接让能下沉的算子走 NPU、
其余算子留在 PyTorch XPU/CPU：

```python
import npux.frontend.torch_compile_backend  # 导入即注册 backend="npux"
cm = torch.compile(model.eval(), backend="npux")
y = cm(x)
```

XPU 回退可显式指定（ComfyUI embedded torch+xpu 环境实测）：

```python
cm = torch.compile(model.eval(), backend="npux", options={"fallback_device": "xpu"})
```

- 两种形态并存：
  - 显式稳定：`TorchExportRunner.from_module(model, (x,), fallback_device="auto")`
    （支持动态 shape 分桶、权重零副本、磁盘零写入、逐段 trace）；
  - 自动一步：`torch.compile(model, backend="npux")`，backend 内部复用同一套
    ATen lowering / 切分 / `TorchExportRunner`。
- 捕获/重写/导出/编译失败或 NPU 不可用时自动退回原 FX GraphModule eager 执行，
  原因记录在 `last_compile_summary()` / `compile_history()`。
- 权重只保持原始张量的 host 共享视图，不写 `weights.bin`、不生成 QDQ、不调用
  ONNX/OpenVINO runtime；`summary()` 中 `disk_weight_bytes_written=0`。
- ComfyUI 通用节点：`NPUXGenericTorchRunner`（`comfy_plugin/ComfyUI-NPUX/npux_generic_torch.py`），
  先 `register_torch_submodule(name, module, (example,))` 注册普通图像子模块，再在画布上接
  `IMAGE → NPUX 通用 Torch 子模块 → IMAGE`；SDXL `SDXLThinRuntime` 路径保持独立不动。
- 验收演示（ComfyUI embedded torch+xpu）：

```powershell
D:\ComfyUI_windows_portable_intel\python_embeded\python.exe bench\x5_comfyui_npux_demo.py
```

本机实测：`NPU → XPU(sin) → NPU`，cos=0.999999946，maxabs=4.12e-4，events=1，
`disk_weight_bytes_written=0`。

#### 3.2.2 X6 回归矩阵（CPU/XPU fallback × 四基准 × 静态/动态 shape）

```powershell
# CPU fallback（仓库 venv，torch 2.14.1+cpu）
.\.venv\Scripts\python.exe bench\torch_xpu_matrix.py --fallbacks cpu --iters 5
# CPU + XPU fallback（ComfyUI embedded，torch 2.13.0+xpu）
D:\ComfyUI_windows_portable_intel\python_embeded\python.exe bench\torch_xpu_matrix.py `
    --fallbacks cpu,xpu --iters 5 --json docs\x6_matrix_2026-12-18.json
```

- 16 格 = 2 fallback（cpu/xpu）× 4 模型 × 2 模式（static batch=2 / dynamic batch=2→1→3）；
  每格检查 cos ≥ 0.9999、maxabs ≤ 5e-3、NPU 节点 > 0、权重 host 共享零拷贝、磁盘权重写入 0，
  并记录冷编译耗时、首次调用、稳态耗时、边界/staging 开销与纯 fallback eager 基线。
- 本机实测全部 **16/16 OK**：cos 0.999999634–0.999999949，maxabs 2.61e-4–1.99e-3；
  static events=1、dynamic events=3。详细表见 `docs/xpu_integration_report_2026-12-18.md`。

### 3.3 通用 WeightPack CLI（原生 IR graph.json → 校验 → 自动路由运行）

```powershell
.\.venv\Scripts\python.exe -m npux.dynamic.cli export-graph model.graph.json `
    --out-dir artifacts\demo\pack --name my_model --architecture my-arch --weight-dtype float16
.\.venv\Scripts\python.exe -m npux.dynamic.cli validate artifacts\demo\pack\pack.json
.\.venv\Scripts\python.exe -m npux.dynamic.cli run artifacts\demo\pack\pack.json `
    --input x=x.npy --out y.npy --plan auto --repeat 3
```

### 3.4 原生挂载（无 `weights.bin`，NPU/CPU/XPU staging 共用同一份原始权重源）

```python
from npux.ir.serialize import load_graph
from npux.dynamic import build_dynamic_graph
man = build_dynamic_graph(
    load_graph("model.graph.json"), "artifacts/demo/mount", native_source="model.safetensors",
    native_names={"w", "b"}, native_format="safetensors", weight_dtype="float16",
)
assert man["pool"] is None
```

旧 ONNX 五模型基准与 G6 矩阵为清理前历史记录，已随 ONNX 入口移除；当前回归见 `pytest tests`。

## 4. 示例二：SDXL（ComfyUI 插件 / 整条 UNet 脚本）

SDXL 权重约 5.12GB，**仓库不携带 checkpoint、136×240 动态索引与 pack**；本机需先用匹配的
SDXL checkpoint/LoRA 生成 `artifacts/blobs/136x240_dyn/index.json`（及 `pack.json`）。
下面前置文件已就绪时直接可跑。

### 4.1 ComfyUI 插件（日常出图）

1. 把 `comfy_plugin/ComfyUI-NPUX/` 整个目录复制到 ComfyUI 的 `custom_nodes/`。
2. 复制 `npux_config.example.json` 为 `npux_config.json`，填写：
   `project_root`（NPUX 工程根）、`checkpoint`（启动时预建池的默认权重）、`index`、
   `loras`（必须与生成池时一致）、`latent_height=240` / `latent_width=135`（对应 1080×1920 竖图）。
3. 重启 ComfyUI（prestartup 会在 torch.xpu 初始化前建好共享池并走 `SDXLThinRuntime` 薄适配层）。
4. 工作流：`NPUX SDXL 共享池加载器` → CLIP 文本编码×2 → 空 Latent (1080×1920) →
   `NPUX KSampler`（或 `NPUX 推理模式切换` + 标准 `KSampler`）→ VAE 解码 → 保存图像。
5. 可选 opt-in 零编译 UNet（Z6/Z7/Z8）：在 `npux_config.json` 加
   `"npu_unet_backend": "zero"`、`"zero_unet_weight_mode": "f16"`（默认内存优先；充足内存可设
   `"f32"` 换取稳态速度）、`"zero_attn_chunk_tokens": 2048`（Z41-22 起默认 2048，Z8 原 1024；Z8 通用 attention query 分块阈值，
   默认 1024、`0` 关闭；任意 N 超过阈值时按连续 query 分块，数学等价）。zero 模式下 NPU 分支走
   `ZeroSDXLUNet` 80 分块懒建图（完整前向首次含整网建图/预排版；hybrid 前缀按需建图，Z33 起只建前缀 chunk 并只载前缀权重，`input_blocks.3` 仅 4/80 块、24 权重约 10.9 MB，之后每步复用图与计划缓存；
   16×16 f16 裸 bench 稳态约 11.3 s/步，真实 256×256 ComfyUI 8 步稳态约 13.5–16.1 s/步），
   接受任意 latent 尺寸；Z30 起 `NPU+GPU` 下 `hybrid_positive` 同样生效：NPU 跑 zero 前缀、GPU 并行负向并由 `_gpu_suffix_from_prefix(..., from_zero=True)` 接续剩余路径；Z31 起 `zero_hybrid_stop_after` 支持 `input_blocks.<0..8>` 细切分并默认 `input_blocks.3`（NPU 跑 input_blocks.0..3，GPU 续跑剩余 input_blocks+middle+output），BF16 + Hyper LoRA@0.8 实测 1024 稳态单步 52.80→**5.75 s**、1080 125.04→**13.91 s**（1080 8 步采样均值 13.97 s/步，Z30 `input` 档为 19.17/44.15 s）；Z32 优化 zero 运行时 VAE decode 热路径（Conv tile 实测 `conv_ms` 选桶 + 静态权重 feed、标量 affine+SiLU 融合、GroupNorm/Resize host 收口、导出分段虚假 QK 输出修复），1080 VAE decode 独立 64.74→**50.47 s**、ComfyUI 暖机 8 步 API wall 279.41→**172.25 s**（VAE 约 164→60.32 s，输出与 Z31 像素逐位一致）；Z33 前缀按需建图/按需载权让 1080 8 步冷启动 API wall 384.85→**238.78 s**、首步 142.52→**18.76 s**（只载 24 权重 10.9 MB，暖机稳态保持 173.64 s，冷/暖输出与 Z32 像素逐位一致）；Z34 继续优化 zero 运行时 VAE decode：Graph.input_array/prefilled 直写 USM 输入端口、tiled Conv 画布直填、scalar/wide affine 与 GN 统计直写、4D nearest F.interpolate 快路径，独立 1080 VAE decode 51.87→**46.96 s**（−9.5%，逐位一致），ComfyUI 冷启动 8 步 API wall 238.78→**231.32 s**（VAE decode 58.25→52.48 s）、暖机 173.64→**164.31 s**（VAE decode 58.98→**52.16 s**，−11.6%），冷/暖输出与 Z33 像素逐位一致；Z35 重做 Conv tile 代价模型并稳态重标定 78 个 conv `conv_ms`（8 warmup+20 次取最低 8 次中位数；按实际 patch 拷贝/边界 zero/每 tile 开销计费），独立 1080 VAE decode 46.96→**43.11 s**（−8.2%，逐位一致），ComfyUI 冷启动 8 步 API wall 231.32→**222.44 s**（首次 VAE 49.50 s）、暖机 164.31→**160.56 s**（VAE decode 52.16→**48.30 s**，8 步采样 110.88 s），冷/暖输出与 Z34 像素逐位一致；GPU 负向/纯 GPU/热切换仍走原生 XPU 模型。Z36 新增插件配置 `hybrid_vae_backend`（默认 `"npu"`；设为 `"gpu"`/`"xpu"` 时 `NPU+GPU` 模式下 VAE 阶段整个交给 ComfyUI 原生 XPU 解码，日志 `vae=GPU-only (NPU idle)`，仅该阶段 NPU 空闲、采样仍走 hybrid）：真实 ComfyUI 1080×1920 8 步冷启动 API wall 222.44→**194.02 s**、暖机 160.56→**126.51 s**（−21.2%，GPU VAE 独立基准中位 11.78 s）；GPU-VAE 输出与 NPU-VAE 参考 PSNR 49.608 dB / cos 0.99997813（非逐位），默认 `npu` 输出与 Z35 逐位一致。Z37 新增插件配置 `hybrid_clip_backend`（默认 `"npu"`；设为 `"gpu"`/`"xpu"` 时 `NPU+GPU` 模式下 CLIP 文本编码交给 ComfyUI 原生 XPU，跳过 NPU CLIP 接管，日志 `clip=GPU-only (NPU idle)`；`NPU only` 永远 NPU CLIP），且 gpu CLIP 默认让原生 CLIP 常驻 XPU 避免换提示词重载：`hybrid_clip_backend="gpu"` + `hybrid_vae_backend="gpu"` 实测真实 ComfyUI 1080×1920 8 步冷启动 API wall 194.02→**170.49 s**（相对默认 NPU 全路径 233.15 s −26.9%）、暖机 **124.83 s**、暖机换 prompt **125.74 s**（仅 +0.91 s）；GPU-CLIP 输出与 Z36 GPU-VAE 参考 PSNR 29.090 dB / cos 0.99738735（非逐位，视觉一致），默认 `npu` CLIP/VAE 路径输出与 Z35 逐位一致。**Z39 产品默认收敛（用户拍板）**：三种设备模式语义明确为——`GPU only` 全程原生 GPU；`NPU only` 的 CLIP、UNet 采样、VAE 编解码全部走 NPU（保持能力底线/逐位参考）；`NPU+GPU` 的采样继续 NPU 前缀 + GPU 负向/后缀并行，而 CLIP 与 VAE 默认改走原生 XPU（`hybrid_clip_backend="gpu"`、`hybrid_vae_backend="gpu"`，对应实测最快路径冷 170.49 s / 暖 124.83 s）；需要纯 NPU 复现时仍可显式在配置里写 `"npu"`。
   Z8 已实测 1080×1920（latent 135×240 → 内部 padded 240×136、attention 8160 tokens）f16 分块
   单次前向 753.2 s、有限值、cos 0.999999857 / maxabs 0.004457、峰值工作集 8702 MB，见
   `docs/z8_large_latent_plan.md` 与 `docs/z8_large1080_f16.json`（耗时仍显著慢于 legacy，
   属零编译通用路径的可执行性验收）。

插件节点、配置项与 8/10 步实测见 `comfy_plugin/ComfyUI-NPUX/README.md`：
1080×1920 8 步 NPU+GPU 并行 API wall 134.95s（纯 GPU 基线 159.44s），采样 97.35s；
支持界面切换纯 GPU / NPU only / NPU+GPU 并行。

### 4.2 独立整条 UNet 验收（不启动 ComfyUI）

```powershell
.\.venv\Scripts\python.exe -m npux.dynamic.cli validate artifacts\blobs\136x240_dyn\pack.json
.\.venv\Scripts\python.exe bench\verify_sdxl_whole_unet_npu.py `
    --ckpt "D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\你的SDXL.safetensors" `
    --index artifacts\blobs\136x240_dyn\index.json `
    --pack artifacts\blobs\136x240_dyn\pack.json --skip-legacy
```

- `validate`：23 段 / 1672 张量 / `runtime_filled=true`。
- 脚本用 `DynamicUNetRuntime` 灌共享池，套 `SDXLThinRuntime` 跑完整 23 段（含 middle_block + up/output）；
  实测（REDMIBOOKPRO14）加载 6.9s、首次整条 UNet 17.15s、23/23 段设备为 `npu`、输出 finite、
  maxabs=1.0859。去掉 `--skip-legacy` 会额外跑旧 `rt.run()` 对拍（G1 实测 maxabs=0 / cos=1.0）。
- 最小 Python 用法：

```python
from npux.diffusion.dyn_runtime import DynamicUNetRuntime
from npux.dynamic.sdxl_thin import SDXLThinRuntime
rt = DynamicUNetRuntime(ckpt, index, keep_heavy=True, prefetch=False)
thin = SDXLThinRuntime.from_pack(pack, runtime=rt)
out = thin.run(x, 0.0, ctx=ctx, emb=emb)   # x:(1,4,136,240) ctx:(1,77,2048) emb:(1,1280)
```

### 4.3 热切换（项目级 API，不依赖 ComfyUI）

核心模块 `npux.hot_switch` 把权重热切换从插件下沉为项目级能力：

- `HotSwitchState`：记录 active checkpoint / generation / switch_count / last_error / architecture 等统一状态；失败不改 active。
- `RuntimeBundleCache`：固定保护 active + LRU 缓存其余 bundle；上限 `NPUX_BUNDLE_CACHE`（默认 2），支持 release 回调清理。
- `switch_unet_weights(rt, ckpt_path, loras=..., extra_refresh=..., state=..., lock=...)`：
  对 `DynamicUNetRuntime` 原地重灌共享池（两遍校验，失败池不变）；`extra_refresh` 回调刷新池外小权重/CLIP/VAE，
  回调失败会尝试回滚旧 checkpoint + 旧 LoRA 并再次刷新。返回统一统计（fill/total s、weights、lora_hits、generation）。
- CLI：`python -m npux.hot_switch unet --index <index.json> --from-ckpt <old> --to-ckpt <new> [--lora path:scale ...] [--json]`
  （先建池再切换，日志走 stderr）。
- `RuntimeSwitcher`：跨架构/跨 bundle 切换编排。`activate(architecture, ckpt, builder=..., require_zero_compile=True)`
  命中缓存直接复用 bundle（不调用 builder、0 编译）；未命中调用 builder，若 builder 触发了模板编译则默认拒绝切换并保留原 active bundle。
  因此**跨架构 0 编译热切的前提是该架构的模板 blob 已缓存或已落盘**；全新未见架构仍需先完成一次模板编译（VCL 整图编译架构边界，不是只换个权重）。
- `TorchExportRunner.refill_external_weights(weights)`：`external_weights=True` 时对已编译 runner 原地重绑外置权重池，
  不重建图/不重新编译；先整体校验 key/shape/dtype/字节数，失败不改池；支持 bucket 子 runner 递归；
  `external_weight_specs()` / `external_weight_names()` / `read_external_weight(name)` 可查布局与旧值；
  `summary()` 增加 `external_refill_count` / `last_external_refill`。
- **LLM / WeightPack 路径**：WeightPack 的 NPU blob 本身就把权重放在共享池绑定端口上。`PackLLMSession(device="npu")`
  提供 `refill_weights(state_dict, reset_cache=True)`：直接传 HF/Qwen2 风格 state_dict，内部映射到 pack 内 LLaMA/Qwen2
  线性层并转置，模板常量（rope/mask/eps/scale 等）保留；原地重灌共享池，零编译、不重建已加载图，默认清 KV cache。
  `DynamicModelRuntime.refill_weights(weight_values=..., native_weights=..., partial=False)` 是更底层的通用入口
  （两遍校验，支持原生 safetensors/gguf/ckpt 挂载源）。CPU `PackLLMSession`（IRSegmentExecutor）没有 NPU 共享池，
  调用会明确报错；LLM pack 的层数/桶布局固定，换架构或换分桶仍需重新生成模板 pack。当前 `PackLLMSession.refill_weights`
  的 state_dict 映射覆盖 `llama.build` 生成的 LLaMA/Qwen2 pack；其他 WeightPack 可用底层 `DynamicModelRuntime.refill_weights`
  显式按权名重灌。

**零编译边界总结**

| 场景 | 是否零编译 | 说明 |
|---|---|---|
| 同架构/同拓扑，换 checkpoint 权重（SDXL / LoRA 组合 / LLM 同分桶） | 是 | 原地重灌共享池；模板与已加载 NPU 图全部复用 |
| 跨架构，目标架构模板已缓存/已落盘 | 是 | `RuntimeSwitcher` 复用模板/bundle；builder 触发编译会被 `require_zero_compile` 拒绝 |
| 全新未见架构或新 shape/分桶（VCL 整图模板路径） | 否（首次需编译） | 先编译并落盘模板，之后同模板可零编译切换 |
| 全新未见架构（走 `ZeroCompileRuntime` + 预编译通用算子内核库，算子在覆盖内） | **是** | 用户侧只加载预编译内核 blob，权重作为运行期端口，host 分块组合执行；见 §4.4 |
| 修改 LoRA 列表（SDXL 插件） | 否（需重启） | 插件 LoRA 仍在启动时按配置固定；核心 `switch_unet_weights` 支持传入 `loras` 供调用方扩展 |

### 4.4 零编译运行时（Z2/Z3：任意权重/全新未见架构首次 0 编译）

`npux.zero_runtime.ZeroCompileRuntime` 是独立于 VCL 整图编译的新执行路径：开发/打包阶段用
`bench/build_zero_kernels.py` 一次性预编译固定形状的通用算子内核（当前 **515 个 f32 内核**，Z38 最新 manifest；含 Z32 新增 7 档 `affine_silu_scalar` 标量 scale/bias affine+SiLU 融合内核（64K–4M，运行时使用 ≤2M 六档）与 Z38 新增 12 个 `affine_silu_conv2d_*` / `_res` 融合 tiled Conv 内核（GroupNorm 折叠 affine+SiLU 融入 Conv，可通过环境变量 `NPUX_ZERO_NO_AFFINE_CONV=1` 关闭）；Z4-29 时为 315 内核 / 105.293 s，含 Z4-28 的 GN+SiLU+Conv2D 融合桶与 width1024/4096 缩放 Softmax、Z4-29 的 tile64 decoder 原生 Conv/融合桶；Z4-33/35/36 后续扩展 tile96/tile128 融合桶、1M/4M 宽逐元素内核、`affine_silu` 与 GroupNorm 统计融合内核，Z4-38 新增 `sub_exp` 三档与 `linear_mtile_f32_m1024_k512_n512`（+`_relu`），详见 `docs/z4_universal_zero_plan.md`；
Z4-26 时 51,381,096 B / 44.126s，含 3 个 batch=20 与 4 个 batch=10 的 3D batched MatMul 内核、`gelu_tanh`/`geglu_tanh` 融合内核、2 个多行融合 Softmax 内核（`softmax_w256`/`softmax_w77`）、2 个融合标量缩放的多行 Softmax 内核（`softmax_scale_w256`/`softmax_scale_w77`）、1 个精确 K=N=640 的 M=256 linear tile 内核（普通+relu 共 2 个，`linear_mtile_m256_k640_n640`/`_relu`）、14 个常见宽隐藏维（32~4096，含 640）融合 LayerNorm 内核，以及 2 个 2560 行整批缩放 Softmax 内核（`softmax_scale_w256_r2560`/`softmax_scale_w77_r2560`）、1 个 256 行 640 宽 LayerNorm 内核（`layernorm_w640_r256`）、Z4-18 的 N=320 精确 linear tile 2 档（`linear_mtile_m256_k960_n320`/`linear_mtile_m256_k256_n320`，普通+relu 共 4 个）与 Z4-19 的 SDXL VAE Decoder 高频 8 档精确 linear tile（`(256,2304,512)`/`(64,2304,512)`/`(64,64,512)`/`(2048,1152,128)`/`(2048,1152,256)`/`(2048,1152,64)`/`(1024,2304,256)`/`(1024,2304,512)`，普通+relu 共 16 个））；Z4-20 不新增内核，仅优化 host 侧普通 3×3 im2col 与权重重排热缓存；Z4-21 新增 2 档 GroupNorm/GN+SiLU（4 内核）、10 档 Encoder/Decoder 精确 linear tile（20 内核）与 `softmax_scale_rows64_f32_w64`（1 内核）；Z4-22 新增 3 档 CLIP M=128 精确 linear tile（普通+relu 共 6 内核）、`bmm_12x96_k64_n80`/`bmm_12x96_k80_n64` 2 内核、`quick_gelu_f32_vec65536` 1 内核与 `softmax_scale_mask_rows_f32_w77` 1 内核）；Z4-24 新增 CLIP-G 4 档 M=128 与 2 档 M=80 精确 linear tile（普通+relu 共 12 内核）、`bmm_20x96_k64_n80`/`bmm_20x96_k80_n64` 2 内核与 `softmax_scale_mask_rows2560_f32_w77` 1 内核；Z4-25 新增 6 档 VAE 插件高分辨率 GroupNorm 普通+SiLU 共 12 内核（`(1,512,64,64)/(1,512,128,128)/(1,256,128,128)/(1,256,256,256)/(1,128,128,128)/(1,128,256,256)`，g32 eps1e-6），主库扩至 **246 内核 / 38,204,216 B / 31.472s**；Z4-26 新增 29 个原生 Conv2D 桶内核（SDXL VAE decoder/encoder 常见 3×3/1×1、stride2 与 residual 融合形状，x/w/b[/r] 全为运行期端口，未命中形状回退通用 im2col+linear），主库扩至 **275 内核 / 51,381,096 B / 44.126s**；Z4-28 新增 `softmax_scale_rows256_f32_w1024` 与 14 个 GN+SiLU+Conv2D 融合桶（主库 290 内核 / 61.184s）；Z4-29 新增 `softmax_scale_rows256_f32_w4096` 与 decoder tile64 所需原生 Conv/融合桶，主库扩至 **315 内核 / 105.293s**），产物为 `artifacts/zero_kernels/manifest.json` + `*.blob`。用户侧运行时只读 manifest 与
blob，通过 `npux.zero.Runtime` 在 NPU 上执行；**不 import `npux.vcl`，不调用编译器**。IR 盘点 69 个算子中
覆盖 68 个（唯一剩余 `Softplus` 在 lowering 中无发射点、会展开为现有算子），包含 Conv/ConvTranspose、
MaxPool/AveragePool/GlobalPool、Resize(nearest/linear)、Batch/Group/Instance/LayerNorm、任意宽
Softmax/LogSoftmax、任意轴归约、Shape/Index/Cast/TopK/ArgMax/ScatterND 等。

> **2026-12-22 Z4-32~Z4-38 更新**：零编译运行时支持任意 latent / 整图尺寸（非方形、900×900、1080P）的 VAE decode 整图直连（`decode(z, tile=None)`），显式 `tile=32/64/96/128` 走任意 H×W 空间分块合成（1080P tile32 52.735 s / 峰值 3.219 GB，直连 88.444–90.588 s / 13.924 GB），未命中形状自动回退通用零编译实现；`bench/build_zero_kernels.py` 预编译内核库当时为 **478 内核**（Z38 现为 515 内核，Z32 新增 7 档 `affine_silu_scalar`、Z38 新增 12 个 `affine_silu_conv2d_*`；含 1M/4M 宽逐元素内核、tile96/tile128 融合桶、GroupNorm 统计融合内核、`sub_exp` 融合与 M1024/K512/N512 线性档）；VAE attention 改为 `k*c**-0.5`、`exp(logits-max) @ v / den`，规避 `<6e-5` 尾部概率 flush；通用 `_softmax` 最终除法走 host f32，`ZeroCompiledGraph` 对所有零编译图自动执行长 key `Softmax→MatMul` 算后除改写（`cg.softmax_div`），`_matmul` 自适应 2 的幂缩放覆盖 2D×2D 与 batch>1 全部路径。全部探针保持 `compile_calls=0`、不加载 `npux.vcl` / `npux.backends.npu`；1080P 直连 kernel_calls 23170→9251，113×113 34.557→30.314 s，72×40 8.142→7.576 s，tile96 14.778→13.632 s（cos 0.999996193）、tile128 42.709→36.840 s（cos 0.999997037）；`tests/test_zero_runtime.py` 43 passed，全量 947 passed / 1 skipped / 812.76 s，详见 `docs/z4_universal_zero_plan.md`。

> **2026-12-22 Z5 更新**：`ZeroCompiledGraph` 绑定期自动执行 `prewarm_graph`——一次性把图常量权重转 f32、把 Gemm/MatMul 的 `transB` 有效视图权重提前转 C 连续、把未命中桶/折叠/tiled 原生路径的 4D Conv 权重重排为 OHWI（统计见 `cg.prewarm`）；`execute()` 的 12 元组静态窥孔融合计划缓存到图对象（`runtime/ops 表/weights 身份 + 标量值签名`），换任意权重仍自动失效重建且零编译。真实 CLIP-L bind 0.1658 s（linear_c=72）、三跑 0.3683/0.2595/0.2525 s，bind+首跑 0.534 s（基线 0.659 s，−19%）；VAE latent16 首跑 1.4054 s、bind+首跑 1.411 s（−6.4%）（`bench/z5_bind_prewarm_bench.py` → `docs/z5_bind_prewarm_bench.json`）。新增 `bench/z2_unet_whole_bench.py` 全 SDXL UNet 80 分块懒加载验收：10.24 GB 权重逐块读入释放，全部块 `compile_calls=0`、`vcl_loaded=false`、`degraded=false`，`final_cos=0.9999978821`、`final_maxabs=0.007448`、6795 kernel_calls/run、总墙钟 209.53 s、OS 峰值工作集 1176 MB（`docs/z2_unet_whole_bench.json`）。主内核库仍为 **478 内核**；`tests/test_zero_runtime.py` **44 passed**，详见 `docs/z5_universal_zero_plan.md`。

> **2026-12-22 Z6 更新**：新增 `npux.diffusion.zero_sdxl_unet.ZeroSDXLUnet` 通用 SDXL 零编译 UNet 运行时——80 分块按形状懒建 `ZeroCompiledGraph` 并 LRU 缓存，`forward(x,temb,context)` 接受任意 latent `(1,4,H,W)`（内部转置+右下 pad8 后裁回），不加载 `npux.vcl`/`npux.backends.npu`、`compile_calls=0`；权重模式 `f16`（默认，5.12 GB 常驻流式转 f32）或 `f32`（10.24 GB 常驻、重排缓存跨步保持）。ComfyUI 插件新增 opt-in `npu_unet_backend="zero"` 与 `zero_unet_weight_mode`（默认 `legacy`/`f16`，见 §4.1），zero 分支按每步实际 latent 执行并自动关闭 `hybrid_positive`，热切 checkpoint 时重建 zero 实例。（注：Z6 原基准 21.21 s / 8.30 s 等基于修复前错误内核口径，最终口径见下方 Z7 更新。）

> **2026-12-22 Z7 更新**：`ZeroSDXLUNet` 对 790 个 f16 权重（linear_f=739 / conv_ohwi=51，5117.2 MB）做一次性布局预排版（linear F 连续、conv OHWI backing + `as_strided` 逻辑视图，直接替换不保双份），`_f16_weight_f32` 单次连续转换重建 strides 视图，默认单线程 `prefetch` 下一块 f32 权重；修复 Z7-3 真实 ComfyUI 冒烟暴露的 Z6 三处正确性 bug（3×3 卷积核随内部 H/W 转置空间 `permute(0,1,3,2)`、ResBlock eps=1e-5 / SpatialTransformer eps=1e-6、GEGLU 改精确 `F.gelu`）。修复后裸 bench（全部 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`）：16×16 f16 建图 311.19 s + 预排版 9.41 s、三跑 387.03/10.954/**11.2615 s**（较 Z6 21.21 s 约 1.9×）、cos 0.9999991215 / maxabs 0.0061207、7590 calls/run、graphs 31、RSS 5343.8–5345.9 MB；24×24 f16 稳态 **12.5462 s**（cos 0.9999997859，8169 calls/run、graphs 36）；32×32 f16 稳态 **13.8186 s**（cos 0.9999997806，9507 calls/run、graphs 38）；16×16 f32 稳态 **8.3069 s**（cos 0.9999991214，RSS 10294.2 MB），f16/f32 数值一致到 1e-9、稳态差 2.95 s/步。真实 ComfyUI 0.19.3 便携版 zero/f16 256×256 8 步 NPU+GPU `status=success`：懒建图 32×32（f16 载入 44.43 s + 80 块建图 190.2 s + 预排版 13.47 s），step1 wall 266.92 s，step2–8 稳态 13.49–16.11 s，API wall 449.31 s，输出 coherent 屋顶人物场景（`artifacts/z7_comfy_zero_256_8step_fixed.png` 93608 B，与 GPU-only 对照 spatial_cos 0.8583）；VAE NPU 零编译绑定后因 32 GB 内存压力 `zeGraphInitialize 0x70000002` 回退 GPU 完成出图（非 zero UNet 错误）。1080×1920（latent 135×240 → 内部 padded 240×136，attention 8160 tokens）列为未实测边界，后续需通用空间/attention 分块。`tests/test_z6_zero_unet.py` 17 项 + `test_zero_runtime.py` 合计 **61 passed / 22.95 s**；全量 `pytest tests`：**965 passed / 1 skipped / 0 failed / 806.09 s**（exit 0），详见 `docs/z7_plugin_unet_perf_plan.md` 与 `docs/z7_zero_unet_*.json`。

> **2026-12-22 Z8 更新**：`ZeroSDXLUNet` 新增通用 attention query 分块（`attn_chunk_tokens`，默认 1024、`0` 关闭）：当 query token 数 N 超过阈值时在 `Layers._attn` 按连续 query 切片分别计算 `q_chunk @ k^T * scale → softmax → @ v` 后拼接，每块 softmax 覆盖完整 K/V，数学等价，对 self/cross-attn 统一生效；切片为 Python 常量静态子图，零编译运行时无需新内核、不按分辨率枚举。`bench/z6_zero_unet_bench.py` 新增 `--attn-chunk-tokens`，插件配置新增 `zero_attn_chunk_tokens`（默认 1024，负值报错）。实测（全部 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`）：128×128 f16 分块建图 191.1 s + 预排版 10.9 s，两跑 384.41/131.49 s（稳态 **131.4902 s**），cos 0.9999998804 / maxabs 0.002862，kernel_calls 38703/run、graphs 33，峰值 wset 8896.5 / private 19256.8 MB，RSS 6498.8–6502.5 MB；128×128 不分块 A/B（`docs/z8_nachunk128_f16.json`）建图 296.35 s（分块 −35.5%）、纯 forward≈131.7 s（持平）、cos 0.9999998824 / maxabs 0.0027361、35873 calls/run、峰值 wset 8784.7 MB（128 全进程峰值由 f16/导出主导，分块未降低、略高 1.3%，但单张 attention 张量 671→168 MB）；**1080×1920 latent (1,4,135,240)**（内部 padded 240×136）f16 分块建图 271.6 s + 预排版 10.96 s + 首跑 **753.2253 s**，输出 finite=True，参考对拍 cos **0.9999998573** / maxabs 0.0044569（reference 55.63 s），kernel_calls 106287/run、graphs 32，峰值 wset 8702.0 / private 19524.8 MB，RSS 6477.9 MB（`docs/z8_large1080_f16.json`）；单测新增分块 torch/zero 零编译对拍与配置校验，专项 **62 passed / 22.31 s**，全量 `pytest tests` **966 passed / 1 skipped / 0 failed / 827.85 s**（exit 0），详见 `docs/z8_large_latent_plan.md`、`docs/z8_chunk128_f16.json`、`docs/z8_baseline64_f16.json`。

项目入口已接入零编译执行器（Z2-3）：

```python
import npux as nf

# 1) 模型加载器：首次加载/首次推理均 0 编译，权重留在 host，覆盖诊断见 summary()
m = nf.load("model.safetensors", zero_compile=True)      # device="zero" 等价
out = m.run({"x": x})
print(m.summary()["zero_runtime"])                        # compile_calls=0, coverage, kernel_calls...

# 2) torch.export 路径
from npux.frontend.torch_export import TorchExportRunner
r = TorchExportRunner.from_module(mod, (x,), zero_compile=True)
out = r.run(x)
print(r.zero_diagnostics())                               # 逐段覆盖、fallback_reasons、vcl_loaded

# 3) 引擎路径（不加载 npu/vcl 后端）
from npux.engine import Engine
eng = Engine(enable=("zero", "cpu"))

# 4) 自查某张 IR 图是否可全零编译执行
from npux.zero_runtime import ZeroCompileBackend, diagnose_graph
print(diagnose_graph(ir_graph)["unsupported_ops"])        # [] 表示全覆盖
```

- 线性层与 MatMul：K/N 任意，manifest 内置多档 `(M,K,N)` 线性内核（M=1024/2048/64/256，K=64/256/512/1024，N=64/128/256，含 `*_relu` 融合版）；`_linear` 按 `ceil(m/M)*ceil(k/K)*ceil(n/N)*实测单次耗时` 自动选预计最省档位（m=1 也走 m64 小 M 档位，ReLU 只在最后一个 K tile 生效）；K 累加通过把上次部分和作为下一 tile 的 bias 传回内核完成（算术在 NPU 上）。3D batched MatMul（20 头 attention 的 QKᵀ/probs×V）走 3 个 `bmm` 内核，一次命令算完 20 个头部（cross-attn 的 N=77/K=77 走补齐档），其余形状自动回退逐 batch `_linear`。`_matmul` 对 2D 权重的任意 ND 输入 `(...,M,K) @ (K,N)`（含 4D `(1,16,16,640)` proj_in/out）合并全部前导维一次 `_linear`（Z4-14；此前把倒数第二维误当 batch 拆成多次 M=16 小线性），并保留权重转置视图切片，避免每轮 `ascontiguousarray` 拷贝整份权重；`_linear` 全尺寸 tile 直接切 x/w 视图喂内核，仅边缘补齐块使用复用零缓冲。
- 逐元素：`Add`/`Sub`/`Mul` 支持 numpy 广播后的逐元素分块，一元/二元内核统一按 `EVEC=65536` 宽向量分块并复用分块输入缓冲；`Add->Relu` 融合为 `add_relu`；Z4-6 静态窥孔把 `Sigmoid+Mul` 融合为 `silu`、GELU tanh 八算子链（`Pow/Mul/Add/Mul/Tanh/Add/Mul/Mul`，校验 3.0/0.044715/0.79788456/1.0/0.5 常量与单消费者）融合为 `gelu_tanh`、其后紧接 `Mul(val, gelu)` 时进一步融合为 `geglu_tanh`（未命中或中间张量被多消费/图输出则保持原链执行）；归约在“任意宽（>64）分层多行归约 / 多行 `reduce_*_mrow`（M=1024/4096/16384 自动选档） / 宽向量 add/max/min/mul 折叠 / 逐行 reduce”之间按估算耗时自动取最省者。
- 归一化与融合：`LayerNormalization` 对常见隐藏维桶（32/64/128/256/512/640/768/1024/1280/1536/2048/2560/3072/4096）且默认 eps、行不变 scale/bias 走预编译融合 `layernorm_w*` 内核（一次 128 行，Z4-7；其余宽度/每行独立参数自动回退分解链，仍零编译）；`Softmax`/其余 `LayerNormalization` 任意宽度，且对整批 rows 一次调用分层归约（`_reduce_with_axes`）后广播 `sub/exp/div/mul/add`，不再逐行逐 64 宽 tile 组合（单行 64 宽保留融合内核）；原始 BN/GN/IN 通过 `_norm_div` 自适应缩放 `var*factor + eps*factor` 后开方，规避 NPU 近似 f16 把 `0+1e-5`/`sqrt(1e-5)` 冲成 0 导致 NaN 的问题；GroupNorm 对常见 `(N,C,H,W)/groups/eps` 桶走预编译融合 `groupnorm_*` 单内核（Z4-8：SDXL VAE 6 档 `(1,512,8,8)/(1,512,16,16)/(1,512,32,32)/(1,256,32,32)/(1,256,64,64)/(1,128,64,64)` g32 eps1e-6 与 ResNetBlock `(1,1280,8,8)` g32 eps1e-6，其他任意形状/eps 自动回退分解链仍零编译）；静态窥孔识别紧邻 `GroupNormalization -> Sigmoid -> Mul`（SiLU）单消费者模式时走 `groupnorm_silu_*` 单内核（Z4-9），未命中桶/模式仍按 GN 分解 + silu 执行；其余 InstanceNorm/GroupNorm 分解路径额外按 group 取 2 的幂缩放输入（`eps_g=eps/s_g²`），保证同层跨 group 数百倍动态范围时平方不溢出、不下溢；静态窥孔融合把 `Conv -> BatchNormalization -> (Relu)` 的 BN 在 host 用 float64 合成仿射系数后折叠进 Conv 权重/偏置（推理态，主激活只走一次卷积，Relu 在最后 K tile 融合），独立 `BatchNormalization -> Relu` 走 `affine_relu`（单消费者、非图输出才融合）。
- Attention 融合算子（Z4-13）：新增 4 个 batch=10 精确 bmm 内核（自注意力 QK/PV 与 cross-attention QK/PV 的 256/128 维 tile）把 attn stage 每 run 80 次单头 `_linear` 回退降到 8 次 bmm；新增 2 个多行融合 Softmax 内核 `softmax_w256`（256 列）与 `softmax_w77`（真实 77 列，80 列右侧 padding 置 -100，切片只回填真实列），每 run 4 个 Softmax 由 128 次分解调用降到 40 次；主库 151→157。
- 注意力缩放融合（Z4-14）：静态窥孔匹配 `MatMul/Gemm -> Mul(标量) -> Softmax`，命中 `softmax_scale_w{width}` 内核时合并为一次 `(x*s)->Softmax` 命令（s 为 1 元素运行期端口，任意头缩放或温度不重编；w77 的 80 列 padding 按 `-100/s` 预补偿，乘 s 后仍下溢为 0）；attn stage 28 次/run 缩放 `mul` 全部消失，368→282 calls/run；未命中宽度自动回退 `mul` + 原 Softmax。同时修复 ND×2D `MatMul` 前导维被误拆 batch，proj_in/out 64→6 内核调用（linear 250→190/run）。
- 注意力投影精确 K=N=640 tile（Z4-15）：SDXL attn stage 的 linear 绝大多数是 K=640 投影（K=640/N=640 proj_in/out、to_q/k/v/out，K=640/N=5120 QKV 大投影，以及 K=2560/5760/8640 的 FFN），旧选型统一用 `m256_k1024_n256` 导致 K 补零到 1024、N=640 拆 3 块；新增 `linear_mtile_m256_k640_n640`（普通+relu），以转置权重视图微基准实测单次 1.91ms 计入 `_LINEAR_TILE_COST_MS` 自动选型：K=640/N=640 单块、K=640/N=5120 8 块、K=640 整数倍的 K 维全部复用精确 640 块；attn stage linear 190→99 calls/run、总 282→189 calls/run，稳态 0.368→0.284s（−22.9%），未命中形状仍自动选原 tile，全程零编译。
- 整批宽行 Softmax/LayerNorm（Z4-16）：在 256 行内核之外新增 2560 行档位，使 self-attn 缩放 Softmax（10 头×256 行=2560 行×256 列）与 cross-attn（10 头×256 行×77 列）=1 次内核（旧各 10 次），640 宽 LayerNorm 256 行整批命中 `layernorm_w640_r256`（旧 128 行档 2 次）；该类选择按行数/整除条件自动触发，未命中仍走 256/128 行档位，零编译与任意权重口径不变。attn stage 189→147 calls/run（−42），稳态 0.284→0.273s（−4.1%，首跑 0.393→0.367s）。
- 零拷贝内核输出（Z4-17）：`ZeroCompileRuntime._call` 改为 `graph.run(feeds, copy=False)` 直接返回映射输出视图，由各循环调用点立即写入本地输出缓冲后再复用内核，省掉每次内核调用的整块输出拷贝（cProfile 实测 attn stage 输出 copy 0.049→0.007s/3runs）；仅 `softmax`/`layernorm`/`groupnorm` 直返路径显式 `.copy()` 保持结果独立，`test_kernel_output_views_do_not_alias_prior_results` 回归保护。无新增内核，attn stage 调用数仍 147/run、首跑 0.367→0.345s、up 稳态 0.135→0.129s，数值口径不变。
- N=320 卷积 im2col 精确 linear tile（Z4-18）：down/up stage 的 3×3 卷积 im2col 全部是 M=256、N=320（内层通道），K=Ci×9 为 2880/5760/8640=3/6/9×960；旧 `m256_k1024_n256` 把 N=320 拆成 256+64 两 tile（后一块 75% 空算）且 K 补零。新增 `linear_mtile_m256_k960_n320`（中位 1.60ms）与 `linear_mtile_m256_k256_n320`（0.90ms）普通+relu 共 4 内核，主库 164→**168 内核 / 22,021,832 B / 17.960s**；代价模型自动选型：down 41→**28 calls/run**、稳态 0.065→**0.054s**、首跑 0.154→0.139s；up 82→**51 calls/run**、稳态 0.129→**0.103s**、首跑 0.173→0.147s；attn 147→146 calls/run（内部 1 个 N=320 卷积同享）。未命中形状仍自动选原 tile，全程零编译。
- SDXL VAE Decoder 精确 linear tile（Z4-19）：VAE Decoder 的 3×3 卷积 im2col 通道/空间形状集中在 `(256/64/1024/4096, 4608/2304/1152, 512/256/128/64/3)`；新增 `(256,2304,512)`、`(64,2304,512)`、`(64,64,512)`、`(2048,1152,128)`、`(2048,1152,256)`、`(2048,1152,64)`、`(1024,2304,256)`、`(1024,2304,512)` 共 8 档普通+relu 16 内核（主库 168→**184 内核 / 24,516,024 B / 18.100s**），并按 VAE 实测上调 M=64 旧档代价（`(64,1024/1280/2048,512)` 2.20/2.70/3.20ms），代价模型自动选型；VAE Decoder（latent8→64）285→**114 calls/run**（−60.0%）、首跑 0.942→**0.811s**、稳态 0.808→**0.657s**（−18.7%），cos 0.99999562、maxabs 0.002472；UNet down/up/attn 同步受益为 30/54/147 calls/run、稳态 0.048/0.099/0.252s，全部零编译。
- NHWC 顺序 im2col 与权重重排热缓存（Z4-20）：旧 `sliding_window_view` 从 NCHW gather 后 `ascontiguousarray` 拷贝 patches，cProfile 实测 VAE 每轮约 0.172 s；普通 3×3 Conv 改为先 NCHW→NHWC 连续转置，再按 `kh,kw,C` 展开 patches（读源为连续 C 块），权重按 `OIHW→(kh*kw*C,O)` 一次性重排并按源权重数组弱引用缓存（换新权重数组自动重建，原地修改可 `clear_weight_cache()` 一并清空）；仅 `group==1、非 BN 折叠、kH*kW>1 且 10*M>=3*O` 启用，1×1、8×8 小空间、group>1 与 BN 折叠保持原实现；无新增内核，主库仍 **184 内核 / 24,516,024 B / 18.100s**。真实 SDXL VAE Decoder（latent8→64，159 ops，`compile_calls=0`、`vcl_loaded=false`）Z4-20 首跑 **0.7703s** / 二跑 0.5642s / 三跑 **0.5491s**（Z4-19 0.8112/0.6273/0.6570s，首跑 −5.0%、稳态 −16.4%），kernel_calls 仍 **114/run**，cos **0.99999596**、maxabs **0.002949**；UNet stage Z4-20（`docs/z2_unet_stage_bench.json`）：down 0.1297/0.0488/0.0462s、30 calls/run、cos 0.99999954、maxabs 0.006293；up 0.1429/0.0915/0.0929s、54 calls/run、cos 0.99999924、maxabs 0.012041；attn 0.3692/0.2511/0.2587s、147 calls/run、coverage 132/132、cos 0.99998523、maxabs 0.057249；三 stage 全部 `compile_calls=0`、`vcl_loaded=false`。
- SDXL UNet attn stage（Z4-12）：新增 `layernorm_rows_w640_f32`（主库 150→151），`bench/z2_unet_stage_bench.py` 增加 `attn_stage_output_blocks_5`（output_blocks.5 的 ResBlock 960→640 + SpatialTransformer 640 2 个 BasicTransformerBlock self/cross-attn + GEGLU FFN + 3×3 Conv，132 ops、60 权重张量 / 134.18 MiB），真实权重首次零编译 0.689/0.568/0.540s、500 calls/run、cos 0.99998705、maxabs 0.0650、`compile_calls=0`。
- GroupNorm 融合桶（Z4-11）：除 VAE/ResBlock 7 档外，新增 SDXL UNet Down/Up stage 4 档形状 `(1,320,16,16)/(1,320,8,8)/(1,640,16,16)/(1,960,16,16)`（g32 eps1e-6）的 `groupnorm_*` 与 `groupnorm_silu_*` 单内核（共 8 个，主库 142→150）；命中桶走单内核，未命中形状仍自动回退分解链、零编译。
- 真实 SDXL VAE Encoder 与权重布局优化（Z4-21）：新增 `bench/z2_vae_encoder_bench.py`（encoder.* + quant_conv.* 共 108 权重张量，124 ops，输入 64×64，输出 mean `(1,4,8,8)`）；`bench/build_zero_kernels.py::GROUPNORM_SHAPES` 补 2 档 `(1,128,32,32,g32)`/`(1,256,16,16,g32)`（普通+SiLU 共 4 内核）、`_EXTRA_LINEAR_TILES` 加 10 档 Encoder/Decoder 精确 linear tile：`(4096,32,128)/(4096,1152,128)/(4096,1152,16)/(1024,1152,256)/(1024,1152,128)/(256,2304,256)/(256,256,512)/(1024,128,256)/(64,4608,16)/(64,512,512)`（普通+relu 共 20 内核）并新增 `softmax_scale_rows64_f32_w64`，主库 184→**209 内核 / 27,981,752 B / 19.912s**；`_conv_weight_ohwi()` 改为返回 C 连续 (K,O)（nhwc/nchw 两种 K 顺序分开缓存）且旧 NCHW 路径 `group==1` 卷积复用，`_linear` 新增 `_linear_weight_cache` 对非 C 连续 2D 权重按底层数组 `(data_ptr,shape,strides,dtype)` 缓存 C 连续副本并弱引用 base 失效（换权重自动重建，`clear_weight_cache()` 一并清空），全部仍 `compile_calls=0`、不加载 `npux.vcl`/`npux.backends.npu`。实机 `docs/z2_vae_encoder_bench.json` 首跑 **0.5301s** / 二跑 0.2416s / 三跑 **0.2174s**、69 calls/run、coverage 124/124、cos 0.999973745、maxabs 0.271887；`docs/z2_vae_bench.json` 首跑 **0.8214s** / 二跑 0.4669s / 三跑 **0.4652s**（稳态较 Z4-20 0.5491→0.4652s，首跑因一次性权重重排 +51ms）、97 calls/run、cos 0.999994148、maxabs 0.003064；`docs/z2_unet_stage_bench.json` down **0.1428/0.0435/0.0411s**（30 calls/run）、up **0.1750/0.0853/0.0761s**（54 calls/run）、attn **0.5623/0.2293/0.1991s**（147 calls/run、coverage 132/132、cos 0.99998523、maxabs 0.057249），三 stage 稳态较 Z4-20 −11.0%/−18.1%/−23.0%、首跑因首次 C 连续权重重排略增；zero 测试 29 passed。
- 真实 SDXL CLIP-L Text Encoder 与融合档（Z4-22/23）：新增 `bench/z2_clip_bench.py`（`conditioner.embedders.0.transformer.text_model.*` 196 权重张量、328 ops、seq77×hidden768×12 层×12 头、quick_gelu、因果 mask `(1,1,77,77)`、输出 `(1,77,768)`）；`_EXTRA_LINEAR_TILES` 新增 3 档 M=128 精确 linear tile `(128,768,768)/(128,768,3072)/(128,3072,768)`（普通+relu 6 内核）与 `bmm_12x96_k64_n80`/`bmm_12x96_k80_n64` 2 内核，并新增 `quick_gelu` 融合激活（`Mul(scalar)->Sigmoid->Mul(x,sig)`，48/run；标量走运行期 `s[1,65536]` 端口）与 `softmax_scale_mask_w77` 因果注意力三合一（`MatMul/Gemm -> Mul(scalar) -> Add(mask) -> Softmax`，77 列 padded 80、按 256 行分块，48/run），linear scratch buffer 改为复用；主库 **219 内核 / 29,521,848 B / 23.049s**（M=128 tile 仅 `m_rows<=128` 且 K/N 精确吻合时启用，避免误抢 VAE/UNet 精确档位）。实机 `docs/z2_clip_bench.json`（stage `Z4-22`）首跑 **0.6129s** / 二跑 0.2746s / 三跑 **0.2637s**（基线 209 内核库 1.1148/0.7620/0.7613s，稳态 **2.89×**）、kernel_calls 654 累计 = **218/run**（950→218，−77.1%）、coverage 328/328、cos 0.999998792、maxabs 0.0236368，全部 `compile_calls=0`、不加载 `npux.vcl`/`npux.backends.npu`；zero 测试 32 passed。
- 真实 SDXL CLIP-G 第二文本编码器（Z4-24）：新增 `bench/z2_clip_g_bench.py`（`conditioner.embedders.1.model.*` 390 权重张量、908 ops、hidden1280×32 层×20 头×seq77、quick_gelu、hidden `(1,77,1280)` + pooled `(1,1280)` 双输出、argmax token gather + `text_projection`）；`_EXTRA_LINEAR_TILES` 新增 4 档 M=128 `(128,1280,1280)/(128,1280,3840)/(128,1280,5120)/(128,5120,1280)` 与 2 档 M=80 `(80,1280,1280)/(80,5120,1280)`（普通+relu 共 12 内核），新增 `bmm_20x96_k64_n80`/`bmm_20x96_k80_n64` 与 `softmax_scale_mask_rows2560_f32_w77`（kind `softmax_scale_mask_w77_r2560`，`_softmax(mask=...)` 行数 > 宽行内核一半时整批一次）；`_linear` 的精确档 guard 扩为 `km in (80,128)`；主库 **234 内核 / 32,866,840 B / 27.117s**。实机 `docs/z2_clip_g_bench.json`（stage `Z4-24`）首跑 **3.3675s** / 二跑 1.3228s / 三跑 **1.2725s**（基线 219 内核库 4.5505/2.7128/2.7135s，稳态 **2.13×**）、kernel_calls 1548 累计 = **516/run**（3336→516，−84.5%）、coverage 908/908、hidden_cos 0.99999943、hidden_maxabs 0.0285473、pooled_cos 0.99999862、pooled_maxabs 0.00228713，全部 `compile_calls=0`、不加载 `npux.vcl`/`npux.backends.npu`；zero 测试 33 passed。
- ComfyUI 插件 CLIP/VAE 零编译迁移与 Z4-25：`comfy_plugin/ComfyUI-NPUX/npux_npu_clip.py` / `npux_npu_vae.py` 改为 `TorchExportRunner.from_module(..., fallback_device="cpu", dtype="float16", compile_now=False, zero_compile=True, bucketing=False)` + `runner.compile(allow_compile=False)`，不再走 VCL 裸权重模板；插件日志 `coverage=1.0`、`compile_calls=0`、不加载 `npux.vcl`/`npux.backends.npu`。修复 GroupNorm/LayerNorm 分解链标量除数 65536/131072 超过 f16 上限 65504 被当 inf 致均值/方差归零的 bug：新增 `_div_scalar_safe` 因子链（/1024→/64）；`GROUPNORM_SHAPES` 新增 6 档 VAE 高分辨率桶（+12 内核，主库 **246 内核 / 38,204,216 B / 31.472s**）；新增 `_weight_f32_cached` 按数组身份弱引用缓存 f16 图常量权重的 f32 副本（CLIP-G 插件探针稳态 1.295s；VAE decoder tile32 单 tile 7.059s、cos 0.9999913、maxabs 0.006857、coverage 159/159、575 calls/run）。真实 ComfyUI 0.19.3 便携版 1080×1920 steps=1 工作流回归（`NPU+GPU`，clip=NPU/vae=NPU）：CLIP-G 导出 23.4s/802 segs、CLIP-L 导出 7.9s/326 segs、VAE tile32 导出 5.1s/130 segs，全部零编译绑定并 `coverage=1.0`、`compile_calls=0`；采样 step1 wall 18.67s；端到端 `status=success`、execution_start→success 663.97s（VAE 60 tiles 约 9.6s/tile）、输出 `artifacts/_z425_comfy_plugin_1step.png` 1080×1920 2,032,185 B 非退化。zero 测试 35 passed（`artifacts/_pytest_zero_z425.log`）；详见 `docs/z2_zero_runtime_2026-12-20.md`。
- Z4-26 零编译 VAE 性能优化：`bench/build_zero_kernels.py` 新增 29 个原生 Conv2D 固定桶（`conv2d_n*`，x/w/b[/r] 运行期端口，覆盖 SDXL VAE decoder/encoder 常见 3×3/1×1、stride2、residual 融合形状；主库 **275 内核 / 51,381,096 B / 44.126s**）；`ZeroCompileRuntime._conv2d` 命中桶直接走单次原生 Conv 内核（未命中回退 im2col+linear，仍零编译）；host Conv 转置改 torch 并行 copy 且 1×1 也走 NHWC。VAE decoder tile32 单 tile 7.059→**1.248–1.250s**（4.8×，run0 1.99s，kernel_calls 575→144/run，cos 0.9999880、maxabs 0.01206、coverage 159/159），encoder tile256 3.04→**0.628s**（cos 0.999965、coverage 124/124）；真实 ComfyUI 1080×1920 steps=1 端到端 wall 666.27→**194.62s**（status=success，VAE 60 tiles 约 105s，输出 2,032,010 B 非退化），全部 `compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false`。zero 测试 36 passed（`artifacts/_pytest_zero_z426.log`）；详见 `docs/z2_zero_runtime_2026-12-20.md`。
- Z4-31 512×512 整图直连：`_decode_plan(64,64)` 返回 `(True,64,0)` 走单个 tile64 整图图并跳过 mask/den 合成，稳态 3.841/3.761 s（cos 0.999763196、maxabs 0.052802 不变，`compile_calls=0`）。
- Z4-30 零编译 VAE decoder host `_resize` 相位切片加速：`nearest+asymmetric+floor` 整数倍放大按相位直接 strided 写入预分配输出（微基准较 `take+astype` 约 2.3–2.4×，decoder tile32 `_resize` 0.119→0.046 s；tile32 direct 稳态 0.901/0.927→0.815/0.793 s，512×512 4×tile64 稳态 4.235/4.553→4.037/3.836 s，cos/maxabs 不变，`compile_calls=0`）；插件 `DEC_TILE_COST_S={32:0.800,64:3.840}`；zero 测试 41 passed。
- Z4-28/Z4-29 零编译 VAE 融合与自适应分块：新增 14 个 `gn_silu_conv2d_*` 融合桶（GN→SiLU→Conv，可吸收等形 residual Add）、`softmax_scale_w1024`/`w4096` 与 decoder tile64 所需原生 Conv/融合桶，主库 **315 内核 / 105.293s**（x/w/b/r/scale 全运行期端口，任意权重零重编）；`ZeroCompileRuntime.execute` 按最后使用位置释放中间激活；`npux_npu_vae.py` 新增 `choose_decoder_tile(h,w)`（按候选 tile 数 × 实测单 tile 耗时在 latent 32/64 间自适应选择，512×512 选 1×tile64 约 3.9s vs 旧 9×tile32 约 8.1s，512×768 选 2×tile64；1080×1920 仍选 tile32）。VAE decoder tile32 稳态 0.928/0.908s（Z4-26 1.248–1.250s，cos 0.99998989）；encoder tile256 0.444/0.417s（基线 0.628–0.635s）；全部 `compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false`，zero 测试 41 passed（`artifacts/_pytest_zero_z429.log`）；全量 `pytest tests` 946 项收集跑到 100% 无失败（`artifacts/_pytest_full_z429.log`，945 passed / 1 skipped）；详见 `docs/z2_zero_runtime_2026-12-20.md`。
- Conv/权重缓存：`Conv2D` 的普通 3×3 在 Z4-20 走 NHWC 顺序 `sliding_window_view` + `ascontiguousarray` 生成 im2col patches，权重转置视图按源数组弱引用缓存；1×1/小空间/group/BN 折叠仍用 NCHW 单次拷贝 im2col 与折叠缓存；Z4-10 静态窥孔把单消费者 `Conv/Gemm/MatMul -> residual Add`（两输入与输出形状完全一致）的残差作为线性层初始累加器（`A@W + bias + residual`），不新增内核、不改变数值语义，未命中/形状不等/广播自动回退原 Add；BN 折叠同时融合 OIHW→K×N 转置，折叠结果按源权重数组身份缓存（弱引用+上限 64，绑定新权重数组即失效重算，仍零编译）；如原地修改权重数组，可调用 `rt.clear_weight_cache()` 强制重算。
- 覆盖不足时显式暴露：`diagnose_graph` 返回 `unsupported_ops`/`unsupported_op_counts`/`coverage`；`nf.load` 默认 strict 未覆盖即 `LoadError`；`TorchExportRunner(strict=False)` 可降级 CPU 并在 trace/`zero_diagnostics()` 记录 `zero_runtime_error`，不会静默混跑。
- 实测（3720，见 `docs/z2_zero_runtime_2026-12-20.md`）：预训练 ResNet18 224×224 首次零编译 **0.3526s**（二跑 0.2149s / 三跑 0.1916s，Z2 基线 5.75s），`cos 0.99999922`、`maxabs 0.005627`、top1/top5 与 torch 一致，`coverage 69/69`、`compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`；kernel_calls 126/run（Z2 ~18145/run）。真实 SDXL VAE Decoder（8×8 latent→64×64，159 ops）Z4-19 精确 linear tile 后首次零编译 **0.8112s**（二跑 0.6273s / 三跑 0.6570s，Z4-10 0.9422/0.8076/0.8084s，首跑 −13.9%、稳态 −18.7%），`cos 0.99999562`、`maxabs 0.002472`、`coverage 159/159`、kernel_calls **114/run**（285→114，−60.0%）、`compile_calls=0`。真实 SDXL UNet middle_block SpatialTransformer 全部 10 个 transformer_blocks（538 ops，1280 通道 self/cross-attn + GEGLU FFN，真实权重，context 77×2048）首次零编译 **2.0716s**（二跑 1.9474s / 三跑 1.9414s），`cos 0.99999385`、`maxabs 0.05687`、`coverage 538/538`、kernel_calls 1121/run（1181→1121，`add` 62→2/run；`layernorm_w1280` 30/run、`geglu_tanh` 50/run、外圈 `groupnorm_*` 1/run）、`compile_calls=0`。真实 SDXL UNet ResNetBlock（`middle_block.0`，1280 通道 GN×2+Conv3×3×2+SiLU+时间嵌入，15 ops，真实权重）首次零编译 **0.2829s**（二跑 0.1658s / 三跑 0.1500s），`cos 0.9999997374`、`maxabs 0.0071249`、`coverage 15/15`、kernel_calls 44/run（88→50→46→44，`groupnorm_silu_*` 2/run + `silu` 1/run + `add` 2/run）。真实 SDXL UNet Down/Up/Attn stage 分块懒加载首次零编译（`bench/z2_unet_stage_bench.py`）：down stage（input_blocks.0-3，24 权重张量 / 20.77 MiB）Z4-19 0.1239/0.0514/0.0482s、30 calls/run、cos 0.9999995073、maxabs 0.0054862；up stage（output_blocks.6-8，36 权重张量 / 42.62 MiB）0.1391/0.0974/0.0993s、54 calls/run、cos 0.9999992254、maxabs 0.0147715；attn stage（output_blocks.5，60 权重张量 / 134.18 MiB）Z4-19 0.3578/0.2536/0.2515s、147 calls/run、coverage 132/132、cos 0.9999845941、maxabs 0.083541，三 stage 顺序懒加载并释放、峰值 stage 权重 134.18 MiB、全部 `compile_calls=0`；Tiny Attention 首跑 0.0997s / 二跑 0.0200s / 换权 0.0206s（29 calls/run、`layernorm_w32` 2/run）、`cos 0.99999965`、`maxabs 0.002926`、换权 cos 0.99999950。Z4-19 新增 SDXL VAE Decoder 高频 8 档精确 linear tile 并标定 M=64 旧档代价（主库 184 内核；VAE Decoder 285→114 calls/run、稳态 0.808→0.657s、cos 0.99999562；UNet down 41→30 calls/run 稳态 0.054→0.048s、up 54 calls/run 稳态 0.103→0.099s、attn 147 calls/run 稳态 0.263→0.252s）；Z4-20 普通 3×3 Conv NHWC 顺序 im2col+权重重排弱引用热缓存（无新增内核，仍 184 内核；VAE Decoder Z4-20 0.7703/0.5642/0.5491s，较 Z4-19 首跑 −5.0%、稳态 −16.4%，114 calls/run、cos 0.99999596、maxabs 0.002949；UNet down/up/attn Z4-20 0.1297/0.0488/0.0462s、0.1429/0.0915/0.0929s、0.3692/0.2511/0.2587s，全部零编译）；Z4-21 真实 SDXL VAE Encoder 基准与 C 连续权重缓存（209 内核 / 27,981,752 B / 19.912s；Encoder Z4-21 0.5301/0.2416/0.2174s、69 calls/run、cos 0.999973745、maxabs 0.271887、coverage 124/124；Decoder Z4-21 0.8214/0.4669/0.4652s、97 calls/run、cos 0.999994148、maxabs 0.003064；UNet down/up/attn stage Z4-21 0.1428/0.0435/0.0411s、0.1750/0.0853/0.0761s、0.5623/0.2293/0.1991s，稳态 −11.0%/−18.1%/−23.0%，全部 `compile_calls=0`）；Z4-22 补齐真实 SDXL CLIP-L Text Encoder 基准与融合档（219 内核 / 29,521,848 B / 23.049s；CLIP 0.6129/0.2746/0.2637s、218 calls/run、coverage 328/328、cos 0.999998792、maxabs 0.0236368，全部 `compile_calls=0`）；Z4-24 补齐真实 SDXL CLIP-G 第二文本编码器（234 内核 / 32,866,840 B / 27.117s；CLIP-G 3.3675/1.3228/1.2725s、516 calls/run、coverage 908/908、hidden_cos 0.99999943、hidden_maxabs 0.0285473、pooled_cos 0.99999862、pooled_maxabs 0.00228713，全部 `compile_calls=0`）；下一步补齐 CLIP pooled/projection 与 ComfyUI 插件真实接入回归、评估 linear+quick_gelu 融合或权重重排前移至绑定阶段，并推进 UNet 其余分块 stage 与整网分块执行。

## 5. 支持范围

| 维度 | 支持情况 |
|---|---|
| 运行路径 | 自研 NPU 执行（VCL 编译 + Level Zero `ZE_extension_graph`）；CPU 自研执行器；SDXL 并行 GPU 分支走 PyTorch XPU；全程不 import/不加载 OpenVINO runtime 或外部图推理 runtime |
| 权重格式 | `.safetensors` / `.pth` / `.gguf` 统一 `nf.load()`；原生 IR（`GraphBuilder` / `graph.json`）；`torch.export` 桥接；WeightPack 自包含包（`pack.json + weights.bin + blobs + ir`）；`NativeWeightSource` 原生挂载（无 `weights.bin`） |
| 已验证模型 | 历史五模型回归与 G6 24/24 为 ONNX 清理前记录；清理后保留 SDXL 23 段整条 UNet 全 NPU、LLM WeightPack + KV cache、XPU 生态接入 X1–X19 矩阵 16/16 与原生 IR 单测 322 项全绿 |
| 路由 | 手选 `cpu`/`npu`/混合 plan；`--plan auto` 走 S5 代价模型；未知模型自动 profile + `model_fingerprint` 指纹校验缓存；失败自动回退（默认 cpu，`--fallback none` 关闭） |
| 算子与异常 | CPU 执行器 73 个算子（含 19 个长尾：Reduce*/激活*/InstanceNorm/LRN/ConstantOfShape/Trilu/ArgMax/ArgMin/TopK/Resize 等）；IR 导出 39 类；显式回退/拒绝记录；`abs_relu` 探针实测自动切成 cpu(Abs)→npu(Relu)→cpu(Abs)→npu(Add) |
| 动态 shape / 控制流 | 动态 batch/seq 按桶编译复用；shape 链静态折叠；控制流静态 IR 导出显式拒绝 |
| SDXL / ComfyUI | `SDXLThinRuntime` + WeightPack + SegmentGraph 薄适配；插件 prestartup、共享 5.12GB 池、纯 GPU / NPU / NPU+GPU 并行切换；1080×1920 240×135 latent |
| 回归与自检 | `bench/selfcheck.py`（单测 + torch.export PoC，`--full` 加 mlp_e2e）；`pytest tests` 322 项；`bench/torch_xpu_matrix.py` X6 矩阵 16/16；`bench/x7_op_probe.py` 最小集探针 **100.0%**（82 用例）、`bench/x13_op_probe.py` 真实用法探针 **100%**（64/64）、`bench/x14_block_probe.py` 整块探针 **100%**（12/12）、`bench/x17_real_models.py` 真实模型整网 **3/3**（ResNet18 / MobileNetV3-Small / BERT-tiny，0 回退单段）、`bench/x18_padding_mask.py` **3/3**、`bench/x19_hf_arch.py` **4/4**（BERT token_type / DistilBERT / GPT-2 / ViT） |

## 6. 已知不支持 / 严格边界

- **Meteor Lake NPU 不支持动态 shape**：必须 shape bucketing；超过最大桶默认按真实长度建 CPU 图
  完成（`stats["overflow_cpu"]` 计数，`NPUX_NO_OVERFLOW=1` 恢复严格报错）。
- **NPU 硬限制算子**：`GridSample` / `NonZero` / `NonMaxSuppression`（vpux 无层或真值不可得，
  详见 `docs/coverage_gap.md`）；不支持的算子会显式切段回退或报「没有后端支持算子 X」，不静默降级。
- **控制流 If / Loop / Scan**：静态 IR 导出显式抛 `NotImplementedError`，不走外部引用运行时回退。
- **无自研 GPU 整图后端、无离线 QDQ 实验**：自研 OpenCL GPU 后端（`device="gpu"` / `gpu_cl`）
  及其测试、bench、内核已移除；SDXL ComfyUI 的 GPU 并行分支仍走 PyTorch XPU（不是 NPUX 自研后端）。
  `npux/dynamic/qdq.py` 与离线 QDQ 实验文档/bench/测试已移除，默认路径不会生成任何 int8 权重副本。
- **NPU IO 不吃 int64**：边界统一转 int32 再转回；blob 绑定目标 NPU 平台与编译器版本
  （如 `compiler=8.4;npu=3720`；多目标表支持 `3720/4000/5010/5020`，可用
  `NPUX_NPU_TARGET=4000` 覆盖离线编译目标），用 `npux.compat.check_blob()` 可在加载前预检；
  `npux.zero.Runtime(target=...)` 会按 deviceId / 目标表选择设备，并按驱动 `ZE_extension_graph`
  实际版本自动选 DDI 档位（1.8+ 新属性 API / 1.2–1.7 旧属性 + argprops3 / 1.1 / 1.0），`rt.abi_report()`
  可查目标、graph 版本、档位、槽位与 `missing_required`。实机已验证 3720 与 5010（B390，新版冒烟 PASS：
  graph 1.18、relu/mlp maxabs=0 / cos=1.0，`docs/b390_smoke_out_2026-12-20.txt`）；4000（Lunar Lake）
  与 5020（Wildcat Lake）已完成四目标编译侧 67/68 能力标定与运行时 ABI 回退路径，真机数值待对应设备验证。
- **单设备预检与线程**：`NPUX_MEM_LIMIT_GB`（默认 4 GiB）在编译前拒绝超限图；单个 `Model`
  不是线程安全的，多线程需各自 `nf.load()`。
- **旧 pack 兼容**：CPU 段执行依赖 pack 内自研 IR `ir/*.json`（旧 Phase 1 pack 没有 IR，
  只能走 NPU）；当前自动路由 DP 按拓扑序串行决策，尚未建模并行分支并发。
- **SDXL 插件边界**：单池 / 240×135 latent（1080×1920）；运行中可在节点里热切同拓扑 SDXL
  checkpoint（零编译：原地重灌共享池 + 刷新池外小权重 + 重建/缓存 CLIP/VAE 裸模板 bundle，
  LRU 上限 `NPUX_BUNDLE_CACHE` 默认 2，无需重启）；不同架构/形状 checkpoint 会在灌池前校验拒绝并保持原池；
  LoRA 仍随配置在启动时固定，修改 LoRA 需重启。NPU 分支只接受 batch=1、单条、无 area/mask 的文本条件，
  否则回退 PyTorch XPU。共享 5.12GB 池在 prestartup 常驻，即使界面选纯 GPU 也不会自动释放。
- **torch.export 算子边界（X12/X13 实测）**：82 用例探针 **100.0%** 整段落 NPU（partial/fallback/export_fail 全 0）。`gather` 落 IR `GatherElements`（逐元素语义；字面量 int64 索引自动内联成 i32 权重）；`f32↔f16` 走 `Cast`（单向位精确，相邻互转被编译器折成恒等）；int 输出统一按 i32 承载（`to(int32)` 仍拒绝）；bf16 仍回退。X13 追加：真实模型用法探针 64 例 **98.4%**，覆盖 var/std(dim,correction)、logsumexp、argmax/topk、triu/tril、flip/roll/repeat/unfold/unbind、pixel_shuffle、conv1d（im2col+MatMul）、upsample 三变体、pad reflect/replicate/circular、avg_pool2d(ceil_mode)、cumsum；`adaptive_avg_pool2d` 从 X16 起支持任意输出尺寸（整除走 AveragePool、非整除逐箱 Slice+ReduceMean+Concat），已无保留项。X14 追加：整块结构探针 12 个真实 block **100%** 全 NPU；`sdpa` 支持 3D `(B,L,E)`；non-persistent buffer 自动认成常量输入；`fill_` 在常量视图上的原地写（`mask[..., -1] = v`）从 X15 起改为把写烘进常量基张量、fill_ 降成 Slice+Squeeze，BERT 掩码 attention 真实写法整块全 NPU；边界仍是「`zeros/ones/full` 基张量 + 标量常量值」，非常量张量视图上的原地写照旧明确拒绝。SDPA 支持 `is_causal=True` 与 float/bool `attn_mask`（整条 attention 单段 NPU）；六种比较的极性与等号语义已对拍（`ge`/`le` 等号处为 1）。`where`/`masked_fill`/比较类走数值 0/1
  掩码（vpux 无布尔链，边界值按 round-to-nearest 处理）；`split`/`chunk`、`index_select` 常量索引、
  `max(dim=)`/`adaptive_max_pool2d` 的 values 分支已能整段上 NPU。仍会回退的是：bool 值作为图输出或外部输入、
  `max(dim=)` 的 indices、动态（非常量）索引、`gather`（IR 语义不一致，故意拒绝）、f32→f16 显式 cast。
  `linalg_vector_norm(ord=2)` 走 `sqrt(sum(x^2))` 绕开 `ReduceL2`（vpux 对后者 `QueryNetwork` 直接失败），`F.normalize` 已整图上 NPU。
  自查命令：`.\.venv\Scripts\python.exe bench\x7_op_probe.py --verbose`。
- **本地资产不入库**：`models/`、`artifacts/`（checkpoint 索引、pack、blob、测试产物）都在
  `.gitignore`，克隆后需按示例准备或生成。

## 7. 已移除的实验项

离线 QDQ、自研 OpenCL GPU 后端与 ONNX 链路均已按用户要求移除：

- `npux.load(..., device="gpu")` 不再支持；设备只保留 `cpu` / `npu` / `auto`。
- 权重始终直接读原始文件或共享池，不生成 QDQ int8 副本。
- ONNX 前端、`.onnx` 加载、ONNX 版 Qwen3.5 图生成链路、全部 `.onnx` 资产与相关 bench 脚本已删除；
  外部模型改走原生 IR 或 `torch.export` 桥接。
- SDXL ComfyUI 插件的 GPU 并行分支仍使用 PyTorch XPU，不受影响。

## 8. 自检与排障

```powershell
.\.venv\Scripts\python.exe -m pytest tests                  # 946 项收集：945 passed / 1 skipped
.\.venv\Scripts\python.exe bench\selfcheck.py --full        # 单测 + torch.export PoC + mlp_e2e
```

- NPU 不可用：确认 NPU 驱动已装；VCL 独立编译器加载失败时用 `OV_NPU_LIBS` 指向
  `openvino_intel_npu_compiler_loader.dll` 所在目录（仅借编译器，不加载 OV runtime）。
- 未知模型 `--plan auto` 首次会采集 profile（约 0.26s/2 段），之后缓存命中；模型/权重/IR 变化
  使指纹失效会自动重采，不需要手动删 `profile.json`。
- NPU 主线走 `device="npu"` 或自动回退 CPU；排查覆盖率/回退先跑 `bench/g6_matrix.py`。

## X18：显式 padding mask

传入 `attention_mask` 的 BERT 整网可全 NPU 跑（`bench/x18_padding_mask.py`）。这条链需要
`TorchExportRunner.from_module(..., dtype="float16")`：f32 档下 VCL 会把图自动降 f16，
但标量常量保持 f32，sdpa 的 `mask * -1` 会报 element type 不一致。

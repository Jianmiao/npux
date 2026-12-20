# ComfyUI-NPUX

让 ComfyUI 界面控制 SDXL 采样是否启用 NPU、是否让 NPU 与 GPU 并行推理；
GPU 与 NPU 共用同一份常驻 DRAM 原始权重池（`zeMemAllocHost`，5120MB）。

## 为什么需要 prestartup

`DynamicUNetRuntime` 必须在任何 `torch.xpu` 初始化 / ComfyUI 导入之前构造；
ComfyUI 的自定义节点执行时机太晚，因此本插件通过 `prestartup_script.py`
在 `main.py` 进入主流程前预建共享池与 NPU 图。启动后会常驻约 5.12GB
DRAM 池（即使界面选择“纯 GPU”也不会自动释放）。

## 安装

把整个 `ComfyUI-NPUX` 目录放到 ComfyUI 的 `custom_nodes` 下，先复制
`npux_config.example.json` 为 `npux_config.json`，再改成这台机器的实际路径
（`npux_config.json` 是本机配置，不随仓库提交）：

- `project_root`：NPUX 工程根（含 `npux` 包）
- `checkpoint`：与池匹配的 SDXL checkpoint
- `index`：`artifacts/blobs/136x240_dyn/index.json`
- `loras`：`[[lora_path, scale], ...]`，必须与生成池时一致
- `transpose`：true（池内 3x3 卷积核已空间转置，GPU 分支自动转置/裁剪）
- `latent_height` / `latent_width`：240 / 135（对应 1920×1080；其他尺寸回退 GPU 分支）
- `keep_heavy`：true（4 个重段/共享拓扑图常驻 NPU，稳态省约 1.9s/步，代价是多占约 5GB NPU 驱动 workspace）
- `hybrid_positive`：true（并行模式下正向分支改为 NPU 跑 prefix + GPU 接续剩余 output_blocks 的混合流水）
- `hybrid_stop_after`：`out1`（稳态时 NPU 跑到 output_blocks.1，GPU 跑 out2→out8 与 out；当前最优切分）
- `hybrid_first_stop_after`：`out0`（配合 `warmup_gpu=true`，首步 NPU 只跑到 out0，让 GPU 冷启动后的尾段更短）
- `warmup_gpu`：true（加载器返回后后台线程先跑一遍完整 UNet 预热 GPU 内核；与后续 CLIP 编码重叠，
  采样 hook/纯 GPU 前向前会 join，确保不与共享 staging 争用）
- `log_file`：启动与采样日志
- `pack_dir`（可选）：SDXL `WeightPack`（`manifest.json/pack.json`）输出目录；默认写到
  `index` 所在目录（不复制 blob）。prestartup 会把旧索引转成带 skip 接线的通用
  `SegmentGraph`，NPU 采样与 hybrid 前缀切分走 `SDXLThinRuntime` 薄适配层执行
  （旧 `DynamicUNetRuntime` 仍负责灌池/建图，另保留作兜底）。

`enabled=false` 或环境变量 `NPUX_PLUGIN_DISABLE=1` 可跳过 prestartup（此时节点
会提示共享池未就绪；需要重启 ComfyUI 才能重新预建）。

> 注意：prestartup 会导入 torch（此时 torch.xpu 尚未初始化），ComfyUI `main.py` 之后会
> 打印一次 `Torch already imported` 警告，这是预期行为；不要为消除警告而把 runtime
> 构造挪到节点里，否则 `zero.Runtime()` 会报错。

## 节点

1. **NPUX SDXL 共享池加载器** `NPUXLoadSDXL`
   - 输出 `MODEL / CLIP / VAE`
   - MODEL 是 meta 设备构建的 SDXL UNet，池内 1672 个权重全部走块级 staging 从共享池取，
     XPU 只常驻池外 `time_embed/label_emb` 约 14.6MB
   - CLIP/VAE 只实读 `conditioner` / `first_stage_model` 约 1.8GB，不读取 5.1GB UNet
   - `checkpoint` 必须与 `npux_config.json` 一致；切其他模型需要改配置并重启

2. **NPUX 推理设备选择** `NPUXSetMode`（显示名“NPUX 推理设备选择”）
   - 接在模型加载链之后，输入 `MODEL`（可选 `CLIP`、`VAE`），输出 `MODEL / CLIP / VAE`
   - 三档同时控制 UNet 采样、CLIP 文本编码、VAE 编解码（均在设备选择节点里按 `model/clip/vae`
     一并接入；下游全部使用 ComfyUI 原生节点 `CLIPTextEncode` / `KSampler` / `VAEDecode`/`VAEEncode`）
     - `GPU only`：纯 GPU（GPU 从共享池分块 staging），CLIP/VAE 原样透传
     - `NPU only`：CLIP 文本编码、正负 CFG 分支采样、VAE 编解码全走 NPU；接管失败直接报错
     - `NPU+GPU`：CLIP/VAE 走 NPU；正向 NPU prefix（默认跑到 out1，首步 out0）+ 负向 GPU 并行，
       随后 GPU 接续正向剩余 output_blocks（`hybrid_positive=true` 时）；CLIP/VAE 接管失败回退 GPU
   - `NPU only` 下只接 `model`、没接 `clip`/`vae` 时对应部分保持原样（需要三档全覆盖请把 CLIP/VAE 也接进来）
   - CLIP/VAE NPU 适配细节：
     - CLIP：SDXL 双文本编码器（CLIP-L + OpenCLIP bigG），固定 seq=77、batch=1，`CLIPTextEncode`
       每次编码两个分支；首次编译较慢（嵌入环境约 5 分钟），之后进程内缓存命中 ~0.15s
     - VAE：256×256 分块（latent tile 32，重叠 8），末块贴齐图像边缘避免补边误差；1080×1920
       全尺寸 NPU 解码约 13.5s，编码约 6.5s
   - 免编译运行时（离线预编译）：CLIP/VAE 的前端图 blob 由
     `build_frontend_cache.py` 离线编好，落在 `<project_root>/artifacts/blobs/frontend_cache`
     （可用 `NPUX_FRONTEND_CACHE_DIR` 覆盖），插件运行期只 `load_blob`、不调 VCL 编译器。
     换 checkpoint（权重哈希变了）/ 升级 NPUX 前端或编译器后需重跑一次：
     `python_embeded\python.exe -s ComfyUI\custom_nodes\ComfyUI-NPUX\build_frontend_cache.py`
     （约 5–10 分钟，产物约百 MB 级）。运行期缺 blob 时 `NPU+GPU` 回退 GPU、`NPU only` 直接报错；
     调试时可设 `NPUX_ALLOW_RUNTIME_COMPILE=1` 放宽为现编，`NPUX_BLOB_CACHE=0` 关闭落盘缓存。
   - 与 UNet 的免编译口径区分：UNet 走 B 路线动态权重模板（权重是 graph input 绑共享 DRAM 池，
     预建 `136x240_dyn/index.json` 一次编译长期复用）；CLIP/VAE 是常量权重 blob，按 checkpoint
     内容哈希预编译落盘，换权重需重新预编译（要换权重免重编需后续把权重外置成 graph input）。

3. **NPUX 状态** `NPUXStatus`
   - 可单独放在画布上执行，同时返回 `STRING` 输出与 UI 文本（池大小、LoRA、keep_heavy、
     hybrid 切分、驻留图数量、日志路径）

5. **NPUX 通用 Torch 子模块** `NPUXGenericTorchRunner`
   - 输入 `IMAGE`（ComfyUI BHWC），内部转 NCHW 执行已注册的普通 `torch.nn.Module`
     图像子模块，再转回 BHWC 输出 `IMAGE` 与 `STATUS` JSON
   - 支持 `method=export_runner`（显式 `TorchExportRunner`，失败安全降级）与
     `method=torch_compile`（`torch.compile(backend="npux")`）；`fallback_device`
     可选 `auto/cpu/xpu`，非 NPU 算子留在 PyTorch XPU/CPU 执行
   - 不依赖 ONNX/OpenVINO runtime，不写 `weights.bin`/QDQ 权重副本，权重共享原张量
   - 使用前在任意自定义节点或脚本里注册子模块（示例见 `npux_generic_torch.py` 顶部注释）：

```python
from npux_generic_torch import register_torch_submodule
register_torch_submodule("my_filter", MyImageFilter().eval(),
                         (torch.randn(1, 3, 64, 64),))
```

   - 现有 SDXL `SDXLThinRuntime` 路径保持不变；通用节点与它互不依赖。

## 推荐工作流

`NPUX SDXL 共享池加载器` →
（可选 LoRA / CLIP 设置）→
`NPUX 推理设备选择`（接 MODEL/CLIP/VAE，选 `GPU only` / `NPU only` / `NPU+GPU`）→
`CLIP 文本编码 ×2` + `空 Latent (1080×1920)` →
`KSampler`（ComfyUI 原生）→
`VAE 解码` → `保存图像`

## 性能实测（ComfyUI 0.19.3，1080×1920，8步/10步，euler_ancestral/normal，cfg=1.8，seed=20261214）

- 基线（旧配置 `keep_heavy=false`、无 hybrid、无 GPU 预热）8 步：
  - GPU only：API wall 159.44s，采样约 131s（16.38s/it）
  - NPU+GPU 纯并行（正向整段 NPU）：API wall 151.24s，采样合计 136.53s（稳态 NPU 16.2–16.3s，GPU 7.1–7.2s）
  - NPU only：API wall 270.56s
- 当前配置（`keep_heavy=true` + hybrid `out1` + 首步 `out0` + `warmup_gpu=true`）：
  - 8 步并行：API wall **134.95s**，采样合计 **97.35s**（首步 13.82s，稳态约 11.9s）；相对 GPU-only 基线 API 省 24.5s（15.4%）、采样省 33.7s（25.7%）
  - 10 步并行：API wall **155.56s**，采样合计 **117.41s**（首步 13.35s，稳态 11.48–11.84s，平均约 11.56s），达到 10 步采样 ≤120s、首步额外开销约 1.8s 的目标
  - 8 步成图对比 GPU-only 基线：PSNR **25.95dB** / MAE 5.87 / maxabs 188（纯 NPU 并行基线为 23.65dB，混合切分后画面更接近 GPU）
- 逐段剖析（`bench/profile_npu_segments.py`）：keep_heavy 使 22 张图常驻（run0 16.37s → run1 14.01s，稳态省约 1.9s），代价是多占约 5GB 驱动 workspace；当前 32GB 机器可承受。
- 基准脚本：`comfy_plugin/comfy_plugin_bench.py`；逐段剖析：`bench/profile_npu_segments.py`。

## 限制

- 只支持本池绑定的 SDXL checkpoint 与 240×135 latent（1080×1920 竖图）。
- NPU CLIP 只接受 batch=1、单条、seq=77 的 SDXL 文本条件（CLIPTextEncode 的常规路径）；
  其他形状回退原 transformer（`NPU only` 下回退会先抛错）。
- `NPU+GPU` 为保持三档一致，CLIP/VAE 走 NPU（不走 GPU 并行）；只有 UNet 采样做 NPU+GPU 并行。
- 这是单一池、单一模型配置的插件原型；切换 checkpoint/LoRA 需要重启（prestartup 重建池）。
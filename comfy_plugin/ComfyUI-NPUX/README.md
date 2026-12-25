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
- `checkpoint`：默认 SDXL checkpoint（legacy 启动时预建共享池；zero-only 启动只读 header/TE-LE，首次前向再装载权重。同架构其他 checkpoint 可在节点里直接热切，见「限制」）
- `index`：`artifacts/blobs/136x240_dyn/index.json`（legacy 后端必填；`npu_unet_backend=zero` 的 zero-only 路径不需要）
- `loras`：`[[lora_path, scale], ...]`，必须与生成池时一致（zero-only 的 zero UNet 与原生 GPU MODEL 都会按此合并）
- `transpose`：true（池内 3x3 卷积核已空间转置，GPU 分支自动转置/裁剪）
- `latent_height` / `latent_width`：240 / 135（对应 1920×1080；legacy 后端下其他尺寸回退 GPU 分支）
- `npu_unet_backend`：`legacy`（默认，共享池 + VCL 预编译图）/ `zero`（Z6/Z7/Z8/Z15 零编译 UNet：UNet NPU 分支走
  `ZeroSDXLUNet` 零编译 80 分块，任意 latent 尺寸/context 长度，不加载 VCL；Z16 起为 **zero-only prestartup**：
  不再构造 legacy 5.1GB 共享池/图/pack/prewarm，启动时先初始化 `npux.zero.Runtime()` 加载带 ZE_extension_graph 的
  NPU 驱动（必须早于 torch.xpu 初始化），`NPUXLoadSDXL` 改用 ComfyUI 原生加载器拿 MODEL/CLIP/VAE；NPU 正向/纯 NPU
  走 `ZeroSDXLUNet`，GPU 负向/纯 GPU 走原生 XPU 模型。首次采样含 ZeroSDXLUNet 权重载入/建图/预排版约 2–3 分钟，
  之后每步复用图与计划缓存。Z30 起 zero 后端在 `NPU+GPU` 下支持 `hybrid_positive`：NPU 跑 zero 前缀、GPU 并行负向并接续剩余路径；Z31 起支持 `input_blocks.<0..8>` 细切分，默认 `input_blocks.3`（NPU 跑 input_blocks.0..3，GPU 续跑剩余 input_blocks+middle+output，见 `zero_hybrid_stop_after`））
- `zero_unet_weight_mode`：`f16`（默认，常驻约 5.1GB f16 权重、一次性预排版 790 个权重（5117.2MB）后逐块转 f32 流式执行并预取，内存优先；
  16×16 稳态 11.26 s/步，较 Z6 21.2 s 约 1.9×）/ `f32`（常驻约 10.2GB f32，重排缓存跨步保持，吞吐优先；16×16
  稳态 8.31 s/步，与 f16 数值 cos 一致到 1e-9，但建图约 248 s；与 legacy 共享池同开时需充足内存）/ `bf16`
  （软件模拟 BF16：权重按 BF16 RNE 舍入后 FP16 常驻，逐算子激活 BF16 舍入；默认测试口径。1080×1920 裸 UNet
  首跑纯前向约 122.6 s，较 f16 94.1 s 多约 30%，精度 cos 0.9999963 / maxabs 0.0157；完整 1080×1920
  ComfyUI BF16 1 步冒烟已通过）
- `zero_attn_chunk_tokens`：`2048`（Z41-22 起默认；Z8 原默认 1024；>=0 整数；`0` 关闭）。attention query token 数 N 超过阈值时按连续 query 分块
  计算完整 K/V 的 softmax+加权和再拼接，数学等价、任意形状通用、零编译；1080×1920 实测 f16 单步 753.2 s /
  cos 0.999999857 / 峰值工作集 8702 MB。Z41-22 起默认 2048 使 1080×1920 b20 self-attn query 整块命中
  mq=2048 核；该阈值是通用 query 分块参数，不按分辨率枚举
- `keep_heavy`：true（4 个重段/共享拓扑图常驻 NPU，稳态省约 1.9s/步，代价是多占约 5GB NPU 驱动 workspace）
- `hybrid_positive`：true（并行模式下正向分支改为 NPU 跑 prefix + GPU 接续剩余 output_blocks 的混合流水）
- `hybrid_stop_after`：`out1`（稳态时 NPU 跑到 output_blocks.1，GPU 跑 out2→out8 与 out；当前最优切分）
- `hybrid_first_stop_after`：`out0`（配合 `warmup_gpu=true`，首步 NPU 只跑到 out0，让 GPU 冷启动后的尾段更短）
- `zero_hybrid_stop_after`：`input_blocks.3`（仅 zero 后端 hybrid 生效；可选 `input` / `input_blocks.<0..8>` / `middle` / `output_blocks.<k>` / `out`。`input_blocks.<k>` 表示 NPU 停在 input_blocks.k 之后，GPU 先续跑剩余 input_blocks k+1..8 并补 skip 栈，再跑 middle+output；`input` 表示 NPU 跑完整个 input_blocks、middle 与全部 output_blocks 交给 GPU。Z31 实测 1080×1920 稳态单步：`input` 44.15 s → `input_blocks.3` **13.91 s**（NPUprefix 2.99 s 被 GPUneg 6.89 s 完全掩盖，GPUsuffix 7.01 s），1024×1024 19.17→**5.75 s**，故默认 `input_blocks.3`）
- `zero_hybrid_first_stop_after`（可选）：zero 首步切分点覆盖；缺省沿用 `zero_hybrid_stop_after`
- `hybrid_vae_backend`（可选，Z39 默认 **`gpu`**；`xpu` 归一为 `gpu`，`npu` 可显式切回）：仅 `NPU+GPU` 模式生效，是 VAE 阶段的后端二选一（不是把 VAE tile 分给两端并行）：默认 `gpu` 时跳过 NPU VAE，VAE 阶段整个交给 ComfyUI 原生 XPU 解码，日志显示 `vae=GPU-only (NPU idle)`（仅该阶段 NPU 空闲；采样阶段仍 NPU 前缀 + GPU 负向/后缀并行）；`npu` 时 VAE 走 NPU 零编译解码（Z38 融合稳态 1080×1920 独立约 38.1s，插件实际约 41–48s；输出偏纯 NPU 口径）；GPU-VAE 输出 vs NPU-VAE 参考 PSNR 49.608 dB / cos 0.99997813（非逐位）；`NPU only` 永远使用 NPU VAE，`GPU only` 全 GPU。
- `hybrid_clip_backend`（可选，Z39 默认 **`gpu`**；`xpu` 归一为 `gpu`，`npu` 可显式切回）：与 `hybrid_vae_backend` 独立；仅 `NPU+GPU` 模式生效：默认 `gpu` 时跳过 NPU CLIP 接管，CLIP 保持 ComfyUI 原生 XPU 实现并常驻（默认不触发采样前释放，避免换提示词重载；如需释放可显式设 `offload_native_clip_for_sampling: true`），日志显示 `clip=GPU-only (NPU idle)`（仅 CLIP 阶段 NPU 空闲，采样仍 NPU 前缀 + GPU 负向/后缀并行）；`npu` 时 CLIP 文本编码走 NPU 零编译。实测默认 `gpu`（GPU CLIP + GPU VAE）在 1080×1920 8 步冷启动 API wall 170.49 s、暖机 124.83 s、换 prompt 125.74 s（+0.91 s）；GPU-CLIP 输出 vs Z36 GPU-VAE 参考 PSNR 29.090 dB / cos 0.99738735（非逐位，视觉一致）。`NPU only` 永远使用 NPU CLIP，`GPU only` 全 GPU。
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
   - **运行中热切同架构 SDXL checkpoint（零编译，无需重启 ComfyUI）**：在下拉框改选其他
     同拓扑 SDXL 权重后，节点会在 `npu_lock` 下原地重灌共享 DRAM 池（`DynamicUNetRuntime.refill_weights`：
     先纯元数据校验全部 index 权重 key/shape，不符直接报错且不改池；通过则逐张量读入/转 f16/合并
     LoRA/写回原池地址，池指针和已绑定的 NPU 图、GPU staging hooks 全部复用，不编译任何 blob），
     再原地刷新池外 `time_embed/label_emb` 小权重；CLIP/VAE 按新 checkpoint 重建裸模板适配器
     （模板命中缓存 `misses=0`）。已用过的 checkpoint bundle 进 LRU 缓存，切回直接复用；
     超出上限时释放旧 bundle 的 CLIP/VAE NPU 资源。节点 `IS_CHANGED` 以 `pool_generation`
     作为版本号，热切后下游节点缓存自动失效。实测星→NoobAI→星、以及经 LRU 淘汰后重建，
     1-step 输出与各自冷启动结果逐像素一致（MAE 0.0）。

2. **NPUX 推理设备选择** `NPUXSetMode`（显示名“NPUX 推理设备选择”）
   - 接在模型加载链之后，输入 `MODEL`（可选 `CLIP`、`VAE`），输出 `MODEL / CLIP / VAE`
   - 三档同时控制 UNet 采样、CLIP 文本编码、VAE 编解码（均在设备选择节点里按 `model/clip/vae`
     一并接入；下游全部使用 ComfyUI 原生节点 `CLIPTextEncode` / `KSampler` / `VAEDecode`/`VAEEncode`）
     - `GPU only`：纯 GPU（GPU 从共享池分块 staging），CLIP/VAE 原样透传
     - `NPU only`：CLIP 文本编码、正负 CFG 分支采样、VAE 编解码全走 NPU；接管失败直接报错
     - `NPU+GPU`：CLIP/VAE 默认走原生 XPU（Z39；显式 `hybrid_clip_backend="npu"` / `hybrid_vae_backend="npu"` 可切回 NPU 零编译）；正向 NPU prefix + 负向 GPU 并行，随后 GPU 接续正向剩余路径（`hybrid_positive=true` 时；legacy 默认 out1 / 首步 out0，zero 默认 `zero_hybrid_stop_after=input_blocks.3`，GPU 续跑剩余 input_blocks+middle+output）；CLIP/VAE 接管失败回退 GPU
   - `NPU only` 下只接 `model`、没接 `clip`/`vae` 时对应部分保持原样（需要三档全覆盖请把 CLIP/VAE 也接进来）
   - CLIP/VAE NPU 适配细节：
     - CLIP：SDXL 双文本编码器（CLIP-L + OpenCLIP bigG），固定 seq=77、batch=1，`CLIPTextEncode`
       每次编码两个分支；首次新拓扑编译裸权重模板（嵌入环境 CLIP-L 约 6s、bigG 约 40s），
       之后同拓扑命中模板，编码 ~0.15s
     - VAE：256×256 分块（latent tile 32，重叠 8），末块贴齐图像边缘避免补边误差；1080×1920
       全尺寸 NPU 解码约 13.5s，编码约 6.5s（模板编译 VAE 解码约 12s、编码约 7s）
   - **裸权重模板（与 UNet 同口径的 B 路线：换任意权重免重编、免预编译）**：
     - CLIP/VAE 的 `PARAMETER` / `BUFFER` 权重不再编进 blob（不落 Const 字节），而是 IR 里的
       `Parameter` 输入端口（激活输入之后，按名字排序）；blob 只由拓扑（算子/形状/端口名）+
       编译目标决定。4 个模板 blob 合计仅 37.9MB（CLIP-L 4.5MB、bigG 16.3MB、VAE 解码 9.5MB、
       VAE 编码 7.5MB；旧常量权重版是 1630MB）。
     - 运行期把当前 checkpoint 的权重拷进一块 host DRAM 池（`zeMemAllocHost`：CLIP-L 170.2MB、
       bigG 1259.6MB、VAE 解码 99.0MB、VAE 编码 68.3MB），用 `zeGraphSetArgumentValue` 把图
       Parameter 端口绑到池内地址（零拷贝执行）。换任意 checkpoint 同拓扑都命中同一模板：
       **不重编、不预编译**，只重建池 + 重绑 + `zeGraphCreate`（约 1–3 秒）。
     - 只有首次见到全新拓扑（新结构、新 seq 长度等）才会现编一次模板并落盘到
       `<project_root>/artifacts/blobs/frontend_cache`（可用 `NPUX_FRONTEND_CACHE_DIR` 覆盖）；
       `build_frontend_cache.py` 只是把这次「首次模板编译」提前到离线批量做（**可选**）：
       `python_embeded\python.exe -s ComfyUI\custom_nodes\ComfyUI-NPUX\build_frontend_cache.py`
       设 `NPUX_DISALLOW_RUNTIME_COMPILE=1` 可禁止运行期现编（缺模板即报错/回退），
       `NPUX_BLOB_CACHE=0` 关闭落盘缓存。
     - 缓存键 `_graph_signature` 对外置权重只 hash 名字/形状/精度、不 hash 权重字节，所以
       换 checkpoint 键不变；实测「星」→ NoobAI-XL-v1.0 换权，4 个模板全部 `disk_hits=1`、
       `misses=0`，CLIP cond cos 0.99907 / pooled cos 0.99978，VAE 解码 cos 0.99653
       (PSNR 42.81dB)、编码 cos 0.99740。
     - 与 UNet 的统一口径：两者都是「权重外置为 graph input、绑 host DRAM 池」的免编译模板；
       UNet 用按块切的 `136x240_dyn/index.json` 共用模板，CLIP/VAE 用 TorchExportRunner 导出的
       静态整段图模板（单段、无回退）。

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

- 只支持 SDXL 同拓扑 checkpoint 与 240×135 latent（1080×1920 竖图）；不同架构/不同形状的
  checkpoint 会在灌池前的元数据校验阶段被拒绝，原池权重保持不变。
- 运行中热切只为 UNet 共享池原地重灌（约 42–52s / 1672 权重 / 5.12GB）；新 checkpoint 首次加载
  CLIP/VAE 约 8–12s，之后命中 bundle 缓存（LRU 上限 `NPUX_BUNDLE_CACHE`，默认 2，每个约 1.8–3GB 内存）。
- LoRA 仍来自 `npux_config.json` 的 `loras`，每次灌池时合并；修改 LoRA 需要改配置并重启 ComfyUI。
- NPU CLIP 只接受 batch=1、单条、seq=77 的 SDXL 文本条件（CLIPTextEncode 的常规路径）；
  其他形状回退原 transformer（`NPU only` 下回退会先抛错）。
- `NPU+GPU` 为保持三档一致，CLIP/VAE 走 NPU（不走 GPU 并行）；只有 UNet 采样做 NPU+GPU 并行。
- Z16 起 `npu_unet_backend=zero` 走 zero-only prestartup：跳过 legacy 共享池（5.1GB）、legacy 图/pack/prewarm，
  启动只构造 `ZeroSDXLUNet` 与小 TE/LE（实测 prestartup 6.2 s，原含 legacy 池为 280.7 s），并在 ComfyUI 触碰
  torch.xpu 前先构造 `npux.zero.Runtime()` 加载 NPU 驱动。`NPUXLoadSDXL` 在 zero-only 下返回 ComfyUI 原生加载的
  MODEL/CLIP/VAE（LoRA 只合 UNet，CLIP strength=0），GPU 负向/纯 GPU 走原生 XPU，NPU 正向仍走 ZeroSDXLUNet。
  完整 1080×1920 BF16 + Hyper LoRA@0.8 ComfyUI 1 步冒烟：prestartup 6.2 s、原生模型加载 11.6 s、CLIP/VAE NPU
  全部 coverage=1.0 / `compile_calls=0`、step 1 NPU 336.06 s / GPU 16.85 s、端到端 success（API wall 500.3 s），
  输出 1080×1920 非退化图（与 Z15 旧路径图 mean abs diff 4.45/255）。
- Z30 起 zero 后端支持 hybrid prefix（`ZeroSDXLUNet.forward_prefix` + GPU suffix，`from_zero=True` 负责转置回标准空间权重布局）：真实 ComfyUI BF16 2 步实测 1024×1024 NPU-only 52.80 s/步 → hybrid `input` **19.17 s/步（−63.7%）**，1080×1920 125.04→**44.15 s/步（−64.7%）**；hybrid 相对 NPU-only 图像 PSNR 33.02 dB（1024）/ 29.16 dB（1080），且比纯 GPU 更接近 NPU-only（详见 `docs/z30_e2e_perf_parallel.md`）。
  剩余限制：zero-only 下 GPU 负向/纯 GPU 走原生 XPU 模型，不再使用 legacy 共享池；1080 多步 NPU-only 成本仍高（BF16 单步稳态约 2 分钟量级）；同文件跨盘符
  副本（H: vs D:）的 checkpoint 别名同一性仍只能按 samefile/路径判断，会触发 0.46 s 的 zero 懒重建（无池重灌）。
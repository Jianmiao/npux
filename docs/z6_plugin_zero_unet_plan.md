# Z6：通用 SDXL 零编译 UNet 运行时与 ComfyUI opt-in 接入计划

日期：2026-12-22
状态：已完成（Z6-0 计划、Z6-1 运行时、Z6-2 测试与基准、Z6-3 插件接入、Z6-4 回归收尾）

> **口径修正（Z7，2026-12-22）**：Z6 的基准数字（如 16×16 f16 稳态 21.21 s / f32 8.30 s、
> cos 0.999998115 等）基于修复前的自定义模块口径（3×3 卷积核未随内部 H/W 转置空间旋转、
> ResBlock GroupNorm eps 误用 1e-6、GEGLU 使用 tanh 近似），仅保留作历史基线。Z7-3 已在真实
> ComfyUI 冒烟中发现并修复这三处正确性问题；最终性能/精度口径与真实端到端结果见
> `docs/z7_plugin_unet_perf_plan.md` 与 `docs/z7_zero_unet_*.json`。

## 目标

把 Z5 验证过的「全 SDXL UNet 80 分块零编译」从一次性基准推进成可复用运行时，并让
ComfyUI 插件可以按配置切到零编译 UNet，同时继续满足「任意、通用、0 编译」：

- 任意 latent 尺寸：不再限定配置里的 `latent_height/latent_width`，支持 900×900、
  1080×1920 等任意 8 的倍数（内部 pad8）。
- 通用执行：80 个分块图只导出一次，后续重复前向（采样多步）复用
  `ZeroCompiledGraph` 与零编译执行计划，不重复 `torch.export`、不加载 VCL。
- 0 编译：用户侧 `compile_calls==0`、`npux.vcl` 与 `npux.backends.npu` 不进入进程；
  运行时只读 `artifacts/zero_kernels` 预编译内核。
- 不破坏现有 ComfyUI legacy 路径：插件默认仍是 `legacy`，零编译 UNet 是 opt-in
  （`npu_unet_backend: "zero"`）。

## 架构设计

### 1. 核心运行时 `npux.diffusion.zero_sdxl_unet.ZeroSDXLUnet`

职责：

- 复用 Z5-2 的 SDXL 分块构建器（ConvIn / ResBlock / ResBlockCat / Downsample /
  Upsample / SpatialTransformer proj_in + 2 层分组 layer + proj_out / OutConv），
  但改为从内存权重字典建模块，不在运行时逐块读 safetensors。
- 按 `(padded_h, padded_w, context_len)` 缓存整套 80 块 `ZeroCompiledGraph`：
  - 首次调用该形状：逐块转 f32、`TorchExportRunner.from_module(...zero_compile=True)`、
    `compile(allow_compile=False)`，导出后立刻丢弃 module/runner，仅保留
    `ZeroCompiledGraph`（图权重名映射回本地权重名）。
  - 后续调用：直接 `cg.run({name: np.ndarray f32})`，并依赖 Z5 的绑定预热与计划缓存；
    latent 形状变化时建立新形状的图集合，旧集合按 LRU 保留。
- 权重模式（默认 `f16` 内存优先）：
  - `weight_mode="f16"`（默认，插件同）：常驻 checkpoint f16 权重约 5.1GB，每块运行前转
    f32 临时数组、运行后把 `graph.weights` 换回占位数组并清空 runtime 权重重排缓存；
    权重数组长度和 key 不变，因此静态计划缓存仍命中，但每次前向接受一次权重重排开销。
  - `weight_mode="f32"`（吞吐优先，需充足内存）：把 UNet 权重转换一次为 f32 并常驻
    （约 10.2GB + 重排缓存），直接作为各块 `graph.weights` 的稳定数组，runtime 的
    linear C / conv OHWI 缓存跨前向保持，后续步稳态最快。
- 归一化/填充在类内完成：调用方传入标准 ComfyUI latent `(1,4,H,W)`、`temb
  (1,1280)`、`context (1,77,2048)`；内部转置+pad8 到 `(1,4,Wp,Hp)`，执行后切回并
  转置为 `(1,4,H,W)`。同时提供 `forward_padded` 供分块对拍/内核验证直接用转置空间。
- 统计：`stats()` 返回 `compile_calls`、`vcl_loaded`、`plans_built`、`plan_cache_hits`、
  `forward_calls`、`last_forward_s`、`per_shape`、`kernel_calls` 等。

### 2. 权重与 LoRA

- 复用 `npux.diffusion.lora.LoraSet`，按 legacy 共享池同一口径合并：
  `(base.float() + delta(mode="comfy")).to(torch.float16)`，再在建图/运行期转 f32，
  保持与现有插件 LoRA 语义一致；LoRA 文件不驻留。
- checkpoint 权重键按 `model.diffusion_model.` 前缀读取；只读描述表里出现的键，缺键
  明确报错。示例配置里的两项 LoRA（Hyper-SDXL-8steps 0.8、tsukifox_v3_step1200 0.8）
  在首次建图前合并。

### 3. ComfyUI 插件 opt-in

- `npux_config.json` 新增 `npu_unet_backend`：`"legacy"`（默认）/`"zero"`；
  `zero_unet_weight_mode`：`"f16"`（默认，内存优先）或 `"f32"`（吞吐优先）；
  旧配置完全不改行为。
- prestartup：`npu_unet_backend=="zero"` 时仍初始化 legacy 共享池（GPU 分支、GPU-only
  模式、热切换继续用），并额外构造 `ZeroSDXLUnet`（懒建图：不阻塞 prestartup，
  首次采样步构建并记录日志），挂到 `_STATE["zero_unet"]`。
- `make_npu_hook`：
  - NPU 分支选择 `zero_unet` 时，不再强制 latent 等于配置尺寸；每步取实际
    `(lat_h, lat_w)`，直接把 normalized latent / cond / emb 喂给 `zero_unet`。
  - zero 后端下禁用 `hybrid_positive` prefix 路径（`ZeroSDXLUnet` 暂不切 prefix），
    日志明确 `zero_unet` 模式；GPU 负向仍走 legacy 池。
  - legacy 后端行为不改。
- 更新 `npux_config.example.json`、`README.md` 与 usage 文档。

### 4. 验证

- 单元测试（不依赖真实 checkpoint 的轻量部分 + 真实 checkpoint 的 zero 专项）：
  - 计划缓存命中：同一形状两次前向 `plans_built` 不增、输出有限、命中计数增加；
  - 任意形状：`(16,16)` 与 `(15,21)`（非方/非整除 pad8）都能跑通并切回原 shape；
  - `weight_mode="f32"` / `"f16"` 两种模式都 `compile_calls==0`、不加载 VCL；
  - torch CPU 分块参考对拍（整网 cos / maxabs）。
- 基准 `bench/z6_zero_unet_bench.py`：真实 checkpoint、latent 16×16，跑 3 次前向，
  记录 build 时间、首跑、稳态、plan hit、kernel calls、RSS/峰值内存，写
  `docs/z6_zero_unet_bench.json`。
- 插件轻量测试：加载 `npux_plugin_runtime`（stub 掉 ComfyUI 依赖）验证 zero 配置解析
  与 hook 分支选择，不启动完整 ComfyUI。
- 回归：`tests/test_zero_runtime.py`、相关插件/适配层测试、全量 `pytest tests`；
  提交并推送 `main`。

## 风险与边界

- 双份内存：插件切 zero 时 legacy 共享池（约 5.1GB）与 ZeroSDXLUnet 权重同时存在；
  默认 `f16` 约 5.1GB（合计约 10.2GB + 单块临时），内存充足时可用 `f32`（约 10.2GB，
  合计约 15GB+，换来稳态更快）。
- 大 latent 性能：1080×1920 下 attention token 数大，零编译 UNet 预计明显慢于 legacy
  NPU prefix；本轮先把「可重复、任意尺寸、0 编译」跑通并给出 16×16 基准，大尺寸耗时
  作为 Z7 优化输入。
- hybrid prefix / `run_prefix` 本轮不实现，zero 后端下关闭 hybrid；后续可在 Z6+ 扩展。

## 任务拆分

- Z6-0 计划与重复前向架构设计
- Z6-1 通用 SDXL 零编译 UNet 运行时
- Z6-2 ZeroSDXLUnet 测试与重复前向基准
- Z6-3 插件 opt-in 零编译 UNet 接入
- Z6-4 回归、文档与提交推送

## 实施与实测结果（2026-12-22）

### 运行时

- 新增 `npux/diffusion/zero_sdxl_unet.py::ZeroSDXLUNet`：从内存权重字典构建 SDXL 80 分块
  （ConvIn / ResBlock / ResBlockCat / Down / Up / SpatialTransformer proj_in + 分组 2 层
  layers + proj_out / OutConv），按 `(padded_h, padded_w, context_len)` 懒建图并缓存
  `ZeroCompiledGraph`，计划 LRU 默认 2 套；后续前向直接 `cg.run` 不重复 `torch.export`。
- 任意 latent：`forward` 接收标准 `(1,4,H,W)`，内部转置到 `(1,4,W,H)` 并右下 pad 到 8 的
  倍数，执行后裁剪并转置回原形状；`forward_padded` 支持已转置/pad 的输入；`reference_forward`
  提供 torch CPU 分块参考。发现并修正非方图 pad 张量 `(hp,wp)` 维度写反的广播错误
  （由 15×21 用例捕获）。
- 两种权重模式：
  - `f16`（默认，内存优先）：常驻 1672 张量 5.120 GB f16 权重；每块运行前转 f32 临时数组、
    运行后把 `graph.weights` 换回占位并 `clear_weight_cache()`，静态计划缓存仍命中。
  - `f32`（吞吐优先）：常驻 10.241 GB f32 权重作为 `graph.weights` 稳定数组，linear C /
    conv OHWI 重排缓存跨前向保持。
- 每建一块 `gc.collect()` + Win32 `SetProcessWorkingSetSize(-1,-1)` trim 工作集 + 丢弃
  runner/module，控制 80 块导出残留；`stats()` 暴露 `compile_calls`、`vcl_loaded`、
  `plans_built`、`plan_cache_hits`、`kernel_calls` 等。

### 基准（真实 checkpoint，`bench/z6_zero_unet_bench.py`）

| 配置 | 建图 | 前向耗时 | 精度/计划 | 内存与开销 |
|---|---|---|---|---|
| 16×16，`f16`（`docs/z6_zero_unet_bench.json`，runs=3） | 80 块 91.03 s（export 39.89 / bind 8.26） | 113.6686（含建图）/ 21.9826 / 21.2069 s | `plans_built=1`、hits=2；repeat_maxabs=0；参考 cos **0.999998115**、maxabs 0.00814435 | 权重 5.120 GB；kernel_calls 6795/run、graphs 36、load 0.168 s；峰值工作集 6012 MB、稳态 RSS 5502 MB；compile_calls=0、vcl_loaded=false、compiler_backend_loaded=false；总墙钟 158.58 s |
| 15×21 非方图，`f16`（`docs/z6_zero_unet_nonsquare_bench.json`，runs=2） | padded 24×16，80 块 93.27 s（export 41.61 / bind 8.34） | 116.8534（含建图）/ 21.6114 s | plans=1、hits=1；repeat_maxabs=0；参考 cos **0.999999358**、maxabs 0.00700930 | kernel_calls 6815/run、graphs 33、load 0.175 s；峰值 6007 MB、RSS 5547 MB；compile_calls=0、vcl_loaded=false；总墙钟 140.37 s |
| 16×16，`f32`（`docs/z6_zero_unet_bench_f32.json`，runs=2） | 80 块 196.01 s（export 43.68 / bind 8.46） | 220.2098（含建图）/ **8.304 s** | plans=1、hits=1；repeat_maxabs=0；参考 cos 0.999998115、maxabs 0.00814435 | 权重 10.241 GB；kernel_calls 6795/run、graphs 36；峰值工作集 11740 MB、二跑 RSS 10044 MB；compile_calls=0、vcl_loaded=false |

- 口径差异：`f16` 稳态比 `f32` 慢约 13 s/步（21.2 vs 8.3 s），来自每步把 5.1 GB 权重转 f32
  并重排（linear C / conv OHWI 缓存不跨步保留）；`f16` 建图 91 s 明显快于 `f32` 的 196 s
  （f32 建图期私有提交约 22.7 GB，在 31.5 GB 内存机上发生换页）。默认保持 `f16`（内存优先），
  吞吐优先时可显式 `zero_unet_weight_mode="f32"`。
- 数值完全一致的 `f16`/`f32` 参考对拍（cos 0.999998115、maxabs 0.00814435）验证了两种权重
  模式共用同一执行路径。

### 插件

- `comfy_plugin/ComfyUI-NPUX/npux_plugin_runtime.py`：`load_config` 新增/校验
  `npu_unet_backend`（`legacy` 默认 / `zero`）与 `zero_unet_weight_mode`（`f16` 默认 / `f32`）；
  prestartup 在 zero 配置下懒构造 `ZeroSDXLUnet`（不阻塞启动），保留 legacy 共享池供 GPU 负向、
  纯 GPU 与热切换；`make_npu_hook` 的 zero 分支按每步实际 latent `(lat_h,lat_w)` 调用
  `ZeroSDXLUNet.forward`，不再限定配置的 240×135，自动关闭 `hybrid_positive`，GPU 负向仍走
  legacy `calc_cond_batch`；`_hot_switch_pool` 热切 checkpoint 时重建 `ZeroSDXLUnet`。
- 更新 `npux_config.example.json`（两个新字段，默认值保持 legacy/f16）与插件 `README.md`。
- 插件配置解析、`_zero_unet_eps` 任意形状、`make_npu_hook` 分支（含 15×21 任意 latent、
  hybrid 自动关闭、backend=zero 日志、GPU 负向调用）均由 `tests/test_z6_zero_unet.py` 覆盖。

### 测试与边界

- `tests/test_z6_zero_unet.py` 11 项 + `tests/test_zero_runtime.py` 44 项合计 **55 passed / 23.01 s**
  （`artifacts/_pytest_z6_zero.log`）；全量 `pytest tests` **960 项：959 passed / 1 skipped / 0 failed，
  exit 0 / 823.2 s**（`artifacts/_pytest_all_z6.log`、`artifacts/_pytest_all_z6.exit`）。
- 边界：本轮未启动完整 ComfyUI 进程做 zero 后端端到端采样（插件分支由轻量单测覆盖）；1080×1920
  大 latent 的 zero UNet 性能未验收，按 16×16 每步 21 s 预计显著慢于 legacy NPU prefix，作为
  下一阶段（Z7：权重流式/重排优化、大 latent 性能与 hybrid prefix）优化的输入。zero 模式下
  legacy 共享池仍会初始化，同进程内存约为共享池 5.1 GB + ZeroSDXLUNet（f16 5.1 GB / f32 10.2 GB+）。
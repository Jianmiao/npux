# Z7 计划：f16 流式 UNet 优化、尺寸缩放与 ComfyUI zero 后端真实端到端验收

状态：完成（Z7-0 计划与基线剖析、Z7-1 f16 流式优化、Z7-2 基准与尺寸缩放、Z7-3 ComfyUI 真实端到端冒烟与正确性修复、Z7-4 回归与文档）

## 背景与目标

Z6 已把 SDXL 全 UNet 80 分块收束成可复用的 `ZeroSDXLUNet` 零编译运行时，并在 ComfyUI 插件里
提供 opt-in `npu_unet_backend="zero"`。Z6 留下的三个明确缺口：

1. `f16` 流式模式 16×16 稳态 21.2 s/步，比 `f32` 稳态 8.30 s/步多约 13 s；这段开销来自
   每步重新做 5.1 GB f16 → f32 转换以及 `ZeroCompileRuntime` 的 linear C / conv OHWI 重排缓存
   重建（f16 模式为省内存每块结束后清空缓存）。
2. 插件 zero 路径只有轻量单测（配置解析 / `_zero_unet_eps` / `make_npu_hook`），还没有在真实
   ComfyUI 进程里完成一次端到端采样。
3. 大 latent（特别是 1080×1920）的耗时/内存边界尚未实测，只有 16×16 与 15×21 的数据点。

本轮继续围绕「**任意、通用、0 编译**」：

- 任意 latent 尺寸仍须直接支持（不引入固定分辨率桶/枚举预编译）；
- 优化必须是通用机制（权重布局预处理 + 运行时约定），不得为 SDXL 某个 shape 写死；
- 用户侧继续保持 `compile_calls=0`、不加载 `npux.vcl` / `npux.backends.npu`。

## 工作项与完成结果

- **Z7-0 计划与基线剖析**：写本计划；剖析确认 Z6 f16 稳态 21.2 s 中权重重排/转换类开销约
  13 s（逐块 f16→f32 转换 + linear C 连续拷贝 + conv OHWI 重排缓存每步重建）。Z7-1 早期
  探针（NumPy 转置版预排版）`artifacts/_z7_profile_opt.log`：预排版 56.35 s，稳态
  prefetch=ON 9.62/9.44 s、OFF 11.88 s（`cg_run=7.37 s`、`convert=4.13 s`、`clear=0.06 s`，
  `linear_c/conv_ohwi=0`）。随后预排版改用 torch 连续转置拷贝（快 8–12×），最终预排版降至
  9.41–11.03 s。
- **Z7-1 f16 流式权重重排优化**：
  - `ZeroSDXLUNet._apply_f16_prelayout`：按当前图中 `prewarm_graph` 标注的 `linear_names` /
    `conv_names` 对 790 个 f16 权重（linear_f=739、conv_ohwi=51，共 5117.2 MB）做一次性预排版，
    直接替换常驻 f16 数组（不保留双份，常驻内存仍约 5.1 GB）：linear 存成 F 连续 backing
    并暴露逻辑 `(N,K)` 视图（f32 转换后 `swapaxes` 即 C 连续，`_linear_weight_c` 零拷贝）；
    conv 按 OHWI 顺序存 backing，用 `as_strided` 暴露逻辑 `(O,C,kH,kW)` 视图（f32 转换后
    `transpose(2,3,1,0)` 即 C 连续，跳过重排）。布局只与 NumPy 视图 strides 有关，逻辑数值不变。
  - `_f16_weight_f32`：预排版权重只做一次底层连续 f16→f32 转换，再按原 strides 重建逻辑 f32 视图；
    未预排版权重按 `order="K"` 保持 C/F 布局。`_exec_plan` 支持 `prefetch`（默认开）：
    `ThreadPoolExecutor(max_workers=1)` 在当前块执行时预取下一块 f32 权重，`close()` 清理元数据。
  - 预排版后用独立小数组 detach 剩余 safetensors mmap 视图，释放旧文件页，RSS 回到约 5.1 GB。
  - `npux/zero_runtime.py`：`_weight_f32_cached` 保留 f32 权重原布局不再强制 C 连续拷贝；
    `_conv2d` 权重改 `np.asarray(..., dtype=float32)` 保留布局；`prewarm_graph` 增加
    `linear_names`/`conv_names` 供预排版分类复用。
- **Z7-2 优化后基准与尺寸缩放**：刷新 16×16 f16 三跑、24×24 / 32×32 f16 两跑与 16×16 f32
  两跑（均带 `reference_forward` 对拍与内存/内核统计），结果见下表与 `docs/z7_zero_unet_*.json`。
- **Z7-3 ComfyUI zero 后端真实端到端冒烟**：切换本机插件配置到 zero/f16，启动真实 ComfyUI
  0.19.3 便携版执行 256×256、8 步、NPU+GPU 工作流，验证出图、日志 `backend=zero`、80 块懒建图、
  `compile_calls=0`；过程中发现并修复 Z6 正确性 bug（见下节），修复后重新冒烟通过，结束后恢复
  原 `npux_config.json` 并核对哈希。
- **Z7-4 回归、文档与提交推送**：新增单测；同步 D 盘插件副本；更新本计划 / `goal.md` /
  `roadmap.md` / `usage.md` / 插件 README / `z6_plugin_zero_unet_plan.md` 口径说明；专项测试
  **61 passed / 22.95 s**（`artifacts/_pytest_z7_special.log`）；全量 pytest：**965 passed / 1 skipped / 0 failed / 806.09 s**（exit 0）
  （`artifacts/_pytest_all_z7.log` / `.exit`）；git 提交并推送 `main`。

## 权重预排版设计（Z7-1，已实现）

运行期会做两类可复用的布局变换（均在 `npux/zero_runtime.py` 现成逻辑里）：

1. `Gemm`（`transB=1`）或非 C 连续 2D 权重：`_linear_weight_c` 复制成 C 连续。
   - 把 f16 权重预先存成 **F 连续**（等价于先转置后 C 连续存储，逻辑 shape 不变），
     f16→f32 转换保持 F 序；运行期 `np.swapaxes` 后天然是 C 连续，`_linear_weight_c`
     直接命中零拷贝分支。
2. 走 im2col 的 `Conv`：`_conv_weight_ohwi` 把 OIHW 重排为 C 连续 `(K, O)`。
   - 预先把 f16 权重存成 OHWI 顺序的底层缓冲区，并用 `as_strided` 暴露一个逻辑
     shape 仍为 `(O,C,kH,kW)` 的 4D 视图；f16→f32 时只转换底层连续缓冲区一遍，
     再按同样 strides 重建 f32 视图，`w.transpose(2,3,1,0)` 已是 C 连续，跳过重排。
   - 仅对当前图确实走 OHWI 重排的 conv 生效（命中原生/tiled 桶的 conv 保持原布局），
     分类逻辑复用 `prewarm_graph` 对图 op 与静态 shape 的判断，避免与原生桶冲突。
3. 权重布局采用一次性预排版，替换原 f16 存储（不保留双份），内存仍为 5.1 GB；
   预排版后的视图逻辑值与原权重完全一致，`reference_forward` / 后续形状建图仍可正常使用。

## Z7-3 暴露并修复的 Z6 正确性问题

第一次真实 ComfyUI 冒烟（修复前）采样正常走 `backend=zero`，但 256×256 8 步出图为抽象
竖条纹（`artifacts/z7_comfy_zero_256_8step.png`），同参数 GPU-only 对照
`artifacts/z7_gpu_256_8step.png` 是 coherent 屋顶白发狐耳少女。根因是 Z6 的循环对拍
`reference_forward` 与运行中的自定义模块共用同一套自定义模块，未能发现自定义模块与真实
SDXL 架构的偏差：

1. **3×3 卷积核未随内部 H/W 转置空间旋转**：`ZeroSDXLUNet.forward` 内部把 latent H/W 互换
   （legacy transpose 空间），但旧 `_weight_f16` 直接用 checkpoint 原始 3×3 卷积核；legacy
   `dyn_runtime` 在 LoRA 合并/转 f16 后会执行 `arr.transpose(0,1,3,2)`。修复：`_weight_f16`
   对 `(O,C,3,3)` 卷积核在 LoRA 合并后统一 `permute(0,1,3,2).contiguous()`；1×1 卷积不变。
   该函数同时服务 f16 预载与 f32 按需读取，两种模式同时修复。
2. **ResBlock GroupNorm eps 错用 1e-6**：ComfyUI ResBlock/out 用默认 `nn.GroupNorm` eps=1e-5，
   `SpatialTransformer.norm` 才显式 eps=1e-6。修复：拆成 `EPS_GN_RES=1e-5`、
   `EPS_GN_TF=1e-6`，更新 OutConv / ResBlock / ProjIn。
3. **GEGLU 使用 tanh 近似**：由 `F.gelu(gate, approximate="tanh")` 改为精确 `F.gelu(gate)`
   （与 ComfyUI `GEGLU` 一致；zero lowering 支持 Erf 路径）。

新增回归测试（`tests/test_z6_zero_unet.py`）：
`test_conv_3x3_weights_spatially_transposed_for_transposed_latent_space` 与
`test_geglu_eps_constants_match_comfyui_sdxl`。修复前所有 Z6 基准（旧 21.21 s f16 /
8.30 s f32 等）均基于错误内核口径，仅作历史基线；最终口径以本页 Z7 数据为准。

## Z7-2 最终基准（修复后口径）

环境：REDMIBOOKPRO14，32 GB RAM，真实 SDXL checkpoint（含配置 LoRA 不用于 bench，
bench 直接读裸 checkpoint 权重），`compile_calls=0`、`vcl_loaded=false`、
`compiler_backend_loaded=false`，不加载 `npux.vcl` / `npux.backends.npu`。bench 输出：
`docs/z7_zero_unet_bench_f16.json`、`docs/z7_zero_unet_scale24_f16.json`、
`docs/z7_zero_unet_scale32_f16.json`、`docs/z7_zero_unet_bench_f32.json`（日志
`artifacts/_z7_bench_f16.log`、`_z7_scale24.log`、`_z7_scale32.log`、`_z7_bench_f32_fixed.log`）。

| 形状 / 模式 | 建图 plan build_s | 预排版 s | 三/两跑耗时 s | 稳态 s/步 | reference cos / maxabs | kernel_calls/run | graphs | 稳态 RSS MB | 峰值 wset / private MB |
|---|---|---|---|---|---|---|---|---|---|
| 16×16 f16（3 跑） | 311.19（含冷 HDD f16 载入 53.25 s） | 9.41 | 387.03 / 10.954 / 11.262 | **11.2615** | 0.9999991215 / 0.0061207 | 7590 | 31 | 5343.8–5345.9（after 5515.2） | 9097.3 / 18671.5 |
| 24×24 f16（2 跑，padded 24×24） | 125.60 | 10.30 | 197.19 / 12.546 | **12.5462** | 0.9999997859 / 0.0025012 | 8169 | 36 | 5516.2–5516.9（after 5601.2） | 9091.0 / 18719.8 |
| 32×32 f16（2 跑，padded 32×32） | 145.57 | 11.03 | 220.98 / 13.819 | **13.8186** | 0.9999997806 / 0.0029256 | 9507 | 38 | 5507.4–5506.7（after 5590.2） | 8591.0 / 18714.3 |
| 16×16 f32（2 跑） | 248.29 | 0（f32 不预排版） | 272.49 / 8.307 | **8.3069** | 0.9999991214 / 0.0061231 | 7590 | 31 | 10290.9–10294.2（after 1121.7） | 11123.2 / 22643.8 |

结论：

- f16 16×16 稳态由 Z6 21.21 s 降至 **11.26 s**（约 **1.9×**），每步少约 10 s 权重重排/转换开销；
  代价是一次性预排版 9.41 s（在首次建图后执行一次）与约 5.1 GB f16 常驻。
- 与修复后 f32 8.31 s 交叉校验：f16 稳态仅慢 **2.95 s/步**（原差距约 13 s），两者
  `reference_cos` 一致到 1e-9 量级（0.99999912148 vs 0.99999912142）、maxabs 0.0061207 vs
  0.0061231，证明 f16 预排版+流式转换保持数值等价；`repeat_maxabs=0`。
- 尺寸缩放：16×16 → 24×24（像素 2.25×）稳态 11.26→12.55 s（1.11×），16×16 → 32×32
  （像素 4×）11.26→13.82 s（1.23×），kernel_calls 7590→8169→9507；小尺寸下固定 host/调度
  开销占主导，内存稳定在 RSS 5.34–5.60 GB、峰值工作集 8.59–9.10 GB（torch.export 私有
  高水位约 18.7 GB 为导出残留，建图结束/进程退出释放）。建图时间受 HDD 冷页与 OS 状态影响
  波动（125.6–311.2 s），非算法差异。

### 1080×1920 边界评估（未实测）

- 1080×1920 对应标准 latent `(1,4,135,240)`，`ZeroSDXLUNet.forward` 内部转置后经 `_pad8`
  为 `(1,4,240,136)`（像素 32640，是 32×32 基准 1024 的 **31.9×**）。
- 1/2 尺度的 attention 块 token 数为 120×68=**8160**（32×32 基准同一层仅 256），token 数
  31.9×、自注意力 score 矩阵元素数约 1016×（单头 score 8160²×4 B≈266 MB，多头/激活峰值
  达数 GB 量级）；另有 10 层 2/10-depth attention 与全图 80 分块 conv/linear 计算随像素线性
  放大。仅按 32×32 的 13.82 s 像素线性外推已约 **7 分钟/步**，attention 二次项会进一步放大；
  32 GB 机器不建议直接整跑。
- 该尺寸列为**未实测边界**，不声称已通过；后续通用方案需做空间分块 + attention 分块/流式
  softmax（不能用固定分辨率预编译桶替代）。本轮只在文档记录形状换算、token 数与内存量级，
  未跑 1080×1920 性能/数值验收。

## Z7-3 真实 ComfyUI 端到端冒烟结果（修复后）

- 配置：`npu_unet_backend="zero"`、`zero_unet_weight_mode="f16"`、`transpose=true`、
  checkpoint「星」旗舰系列，LoRA `Hyper-SDXL-8steps-lora.safetensors` 0.8 +
  `tsukifox_v3_step1200.safetensors` 0.8，`hybrid_positive=true`（zero 分支自动关闭）。
- 工作流：ComfyUI 0.19.3 便携版 `--listen 127.0.0.1 --port 8188`，device=`NPU+GPU`，
  256×256，8 步，seed=20261214，cfg=1.8，euler_ancestral/normal，CLIP/VAE 走 NPU。
- 日志与结果（`artifacts/_z7_comfy_smoke2.log`、`_z7_comfy_zero_fixed.log`、
  `artifacts/layout/_comfy_plugin.log` 03:57–04:04）：
  - prestartup 正常；zero 懒建图 `shape=32x32 ctx=77 mode=f16`，f16 载入 1672 张量
    44.43 s，80 块建图 190.2 s，预排版 `linear_f=739 conv_ohwi=51 5117.2MB in 13.47s`；
  - step 1：`backend=zero`，`NPU 266.85s GPU 5.42s wall 266.92s`；step 2–8 稳态 NPU
    **13.66 / 13.88 / 15.83 / 16.11 / 15.22 / 13.72 / 13.49 s**，GPU 负向 1.24–1.66 s；
  - API `status=success`，execution_start→success wall 449.31 s，输出
    `artifacts/z7_comfy_zero_256_8step_fixed.png`（93608 B），画面是 coherent 傍晚屋顶人物场景；
    GPU-only 同参数对照 `artifacts/z7_gpu_256_8step.png`；像素统计 zero mean 113.24/std 66.83、
    GPU mean 110.82/std 68.78、meanabs_diff 19.85、spatial_cos 0.8583（8 步 Hyper LoRA 下
    场景语义一致）。
  - VAE：`VAE decode tile 32x32 ... 零编译绑定 coverage=1.0 compile_calls=0` 后 NPU
    `zeGraphInitialize failed: 0x70000002`（本项目 `vcl.py` 将 0x70000002 映射为
    `OUT_OF_MEMORY`），插件按既有逻辑回退 GPU VAE 并成功出图；原因是 32 GB 机器上 legacy
    共享池约 5.1 GB + zero f16 约 5.1 GB + torch.export 导出残留同驻导致内存压力，非 zero
    UNet 错误；不影响 UNet `backend=zero` 的数值与出图验收。
- 冒烟后已停止 ComfyUI、确认端口 8188 无监听，并把 `npux_config.json` 从备份
  `artifacts/_npux_config_backup_z7.json` 恢复，SHA256 核对一致
  `186EC8FFD7B1C23BCB395FACF75B69CBA1CFE95354AA9707D4E6CD5A4063384A`。

## Z7-4 回归与收尾

- `tests/test_z6_zero_unet.py` 共 17 项（新增预排版视图/预取/运行时零拷贝/f32 fallback、
  3×3 卷积核转置、GroupNorm eps 与精确 GEGLU 测试）；与 `tests/test_zero_runtime.py` 合计
  **61 passed / 22.95 s**（`artifacts/_pytest_z7_special.log`）。
- 全量 `pytest tests -o addopts="" -q`：**965 passed / 1 skipped / 0 failed / 806.09 s**（exit 0）（`artifacts/_pytest_all_z7.log` / `.exit`）。
- 文档已同步：`docs/goal.md`（进度锚点）、`docs/roadmap.md`（Z7 章节）、`docs/usage.md`
  （§4.1 可选 zero 配置与底部更新注）、`comfy_plugin/ComfyUI-NPUX/README.md`（配置说明与限制）、
  `docs/z6_plugin_zero_unet_plan.md`（历史口径提示）。D 盘部署副本中的 `npux_plugin_runtime.py`
  核对哈希一致；Z7 未改动插件运行时，`npux` 核心改动由 D 盘配置 `project_root=E:\NPUX`
  直接加载，无需复制核心代码。git 工作区改动提交并推送 `main`。
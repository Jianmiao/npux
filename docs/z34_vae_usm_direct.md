# Z34 1080P VAE decode USM 直写热路径优化与端到端复测

日期：2026-12-24

> 目标：在「任意、通用、0 编译」与数值逐位一致的前提下，继续压缩 zero 运行时 1080×1920 VAE decode 的 host/USM 搬运与发射开销。Z34 不新增分辨率专用方案、不重编主内核库（manifest 保持 **503** 内核），全部优化通过通用的 `Graph.input_array()` / `prefilled` 机制与运行时回退路径实现，并用独立真实 VAE decoder 基准 + 真实 ComfyUI 1080×1920 8 步冷/暖复测复核。

## 1. Z34-0 基线剖析

### 1.1 独立 1080P VAE decode 基准

脚本：`artifacts/_z34_vae_bench.py`（真实 checkpoint `H:\Stablediffusion模型\checkpoint\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors`，`VaeDecGraph(CKPT, 135, 240)`，输入 `torch.randn(1, 4, 135, 240, fp16)`，seed 1234，`TorchExportRunner.from_module(..., zero_compile=True, compile_now=False, strict=False)` + `r.compile(allow_compile=False)`，保存输出 npy 做逐位对拍）。

| 指标 | 基线 | 说明 |
|---|---:|---|
| 基线两跑 WALL | 52.415 s / 51.325 s | 均值 **51.870 s**，repeat_equal=True |
| 输出 | `(1, 3, 1080, 1920)` | 保存 `artifacts/_z34_vae_base.npy` 作为全轮对拍基准 |
| 每轮 tile 调用 | Conv 原生 tile 合计 1360 次 | 覆盖 VAE decoder 全部 Conv 层的空间分块 |
| 每轮 GN 统计 | gn_sum 875 次 + gn_stats 875 次 | 30 次 GroupNorm 调用对应的分组/分块统计 |
| 每轮 affine | `affine_silu_w4m` 136 次、`affine_silu_scalar_w512k` 1792 次、`affine_silu_scalar_w2m` 1024 次 | 对应 Z32 标量/满宽混合路径 |
| 每轮 linear tile | 3072 次 | `linear_mtile_k512_n512` 2048 次 + `linear_mtile_k1024_n512` 1024 次 |

Z33 遗留剖面（`artifacts/_z33_op_breakdown.log`，独立 VAE decode 50.823 s）：Conv 14.329 s、MatMul 3.088 s、Resize 0.968 s；cProfile 中 `zero.py:425(run)` 29.524 s、`TensorBase.copy_` 9.139 s、`_conv2d_tiled_native` cum 23.917 s、`_wide_affine` 9.359 s、`_gn_stats_mrow` 7.937 s、`_scalar_affine_silu` 6.739 s。

### 1.2 瓶颈归因

- **tiled Conv**：每 tile 先在 host `canvas` 填好输入 patch，再由 `Graph.run` 整块复制到 USM 输入缓冲；带残差时还有 host `rcanvas` 复制。1080P 下 Conv 有 1360 次 tile 调用，双重搬运显著。
- **scalar affine+SiLU**：`_scalar_affine_silu` 逐通道先把 `x`/`scale`/`bias` 写进 host scratch，再经 `_call` → `Graph.run` feed 到 USM，等于每通道两次搬运与一层 Python 包装；`_wide_affine` 的广播 `scale`/`bias` 同样先填 host scratch 再整块拷到 USM。
- **GroupNorm 统计**：`gn_sum`/`gn_stats` 两趟的 `scale`/`mean`（以及非整块尾块的 `x`）都先写 host scratch 再整块 feed，且逐块走 `_call` 包装。
- **Resize**：1080P 三层 nearest 2× 上采样仍走 `repeat_interleave` / 逐相位写入，Z33 剖面中 `repeat_interleave` 合计 0.789 s。

## 2. Z34-1 / Z34-2 优化实施（`npux/zero.py`、`npux/zero_runtime.py`）

### 2.1 通用 USM 直写馈送 API

- `Graph.input_array(name)`：返回指定输入端口的 USM numpy 视图，供调用方直接填写数据；端口不存在抛 `KeyError`，外部指针绑定的输入（无 host 侧 Tensor）抛 `ValueError`。
- `Graph.run(..., prefilled=None)`：接受调用方已直写 USM 输入端口的名称集合；执行前校验端口存在、非外部绑定、且不与 `feeds` 重叠；对 `prefilled` 端口作废旧 `_static_feed_cache` 条目并跳过 host→USM 拷贝，图输出仍按原方式回读。
- `ZeroCompileRuntime._call(..., _graph=None, _prefilled=None)`：允许热路径复用已加载图对象并把 `_prefilled` 透传给 `graph.run`，同时保留原有 `_static`/`_slot`/`_b_prev` 语义与统计计数。

### 2.2 tiled Conv 画布直填

- `_conv2d_tiled_native` 优先通过 `_kernel_graph(kind)` 取图与 `input_array("x")` / `input_array("r")`；校验端口形状确为 `(1, C, S, S)` / `(1, O, S, S)` 后，直接以 USM 输入缓冲作为 `canvas`/`rcanvas`。
- 带残差时仅首次 `_fast_zero(rcanvas)` 清一次边缘（之后每 tile 有效输出区整块覆盖，边缘永久为零）；每 tile 直接写 USM 画布后 `_call(..., _graph=graph_rec, _prefilled=("x","r") 或 ("x",), _static=("w","b"))`。
- 图/端口不可用（如外部绑定或形状不符）时保持原 host canvas 路径，保证任意形状零编译回退。
- 实测：独立 VAE decode 51.870→**48.993 s**（两跑 48.976/49.009，−2.88 s / −5.5%），输出与基线 `equal=True, maxabs=0.0`（`artifacts/_z34_vae_usm.log`）。

### 2.3 scalar / wide affine 与 GroupNorm 统计直写

- `_scalar_affine_silu`：优先取 `kind_s` 图与 `x`/`scale`/`bias` USM 端口；`s < vec` 时一次性 `_fast_zero(x_usm[0, s:])` 清零尾部，逐通道把 `xflat[ch*s:(ch+1)*s]` 直接拷入 `x_usm[0, :s]`，把 `sflat[ch]`/`bflat[ch]` 直接写入 `s_usm[0]`/`b_usm[0]`，再 `g0.run({}, copy=False, prefilled=("x","scale","bias"))` 并把输出前 `s` 个元素拷回；循环结束按通道数补 `kernel_calls`/`per_kind`/`graph_lru` 统计，端口不可用回退旧逐通道 `_call` 路径。
- `_wide_affine` 广播路径：优先取 `kind_a` 图与 `x`/`scale`/`bias` USM 端口；逐块把 `x` 直接拷入 `x_usm`，`_fill_bcast_chunk` 直接填 `s_usm`/`b_usm`（原先填 host scratch 再整块拷 USM），`m<vec` 时清零尾部三端口，`g0.run(..., prefilled=("x","scale","bias"))` 后拷回 out；补统计并保留旧 `_chunk_feed`/`_bcast_chunk_feed`/`_call` 回退。
- `_gn_stats_mrow`：优先加载 `gn_sum`/`gn_stats` 两张图并校验 `(M, vec)` / `(M, 1)` 端口；`exact_rows` 时整块 `_fast_copy` `wflat` 切片到 USM `x`，`scale`/`mean` 行直接 `write_scale_rows` 写入 USM；非 `exact_rows` 尾块也直接写 USM 端口；两趟分别 `gs.run(..., prefilled=("x","scale"))`、`gt.run(..., prefilled=("x","scale","mean"))`；保留旧 scratch 回退路径与 `nblocks` 统计。
- 实测：叠加后独立 VAE decode 47.083/47.103 s，均值 **47.093 s**（较上步 −1.90 s），与基线逐位一致（`artifacts/_z34_vae_direct.log`）。

### 2.4 Resize nearest 4D 专用快路径

- `_resize` 在 `nearest + asymmetric + floor` 整数倍放大路径中新增：`x.ndim == 4` 且仅放大空间维 `{2, 3}` 时走 `torch.nn.functional.interpolate(t, size=(out_h, out_w), mode="nearest")`，异常自动回退原 `repeat_interleave` / 逐相位写入。整数倍映射与 `i // k` 一致。
- 微基准显示 `F.interpolate` 明显快于 `repeat_interleave`（如 `(1,128,270,480)` 约 15–50 ms vs 64–254 ms，`(1,512,135,240)` 约 15 ms vs 70 ms）；端到端 1080 VAE decode 增益较小（约 −0.13 s），保留且输出逐位一致。
- 实测：最终独立 VAE decode 47.010/46.918 s，均值 **46.964 s**，与基线逐位一致（`artifacts/_z34_vae_direct2.log`）。相对 Z34 基线 51.870 s 总降幅 **−4.906 s / −9.46%**。

### 2.5 多行融合 `affine_silu_rows` 内核探针（已判定不采用）

- 试验按行广播 scale/bias 的 2D 融合内核候选（r16w256k、r8w512k、r32w128k、r16w512k、r32w256k，后续补充 r64kw64 等档）在独立 probe 目录编译并微基准：r16w256k **12.37 ms/4M**（2.71 GB/s）、r32w128k **10.51 ms/4M**（3.19 GB/s）、r8w512k 23.70 ms/4M（1.42 GB/s）、r16w512k 22.65 ms/8M（10.80 ms/4M）、r32w256k 20.94 ms/8M（9.99 ms/4M）；均慢于现有逐通道 scalar 内核（w2m 4.07 ms/2M ≈ 7.76 ms/4M、4.12 GB/s；w512k 1.49 ms/512k ≈ 11.36 ms/4M、2.82 GB/s）。
- 结论：按行广播的 2D 内核在 NPU 上 per-element 更慢，多行融合方案放弃；`bench/build_zero_kernels.py` 已恢复干净（`git diff` 无改动），主 manifest 仍 **503** 内核，probe 目录已删除。

## 3. 优化后剖面

- cProfile（直写后、Resize 改动前，`artifacts/_z34_vae_profile.log`，WALL 48.351 s）：`zero.py:438(run)` tottime 29.122 s / cum 30.101 s；`TensorBase.copy_` 16537 次 7.748 s；`_conv2d_tiled_native` own 4.329 s / cum 22.397 s；`_group_norm` 30 次 cum 16.452 s（`_wide_affine` 8.037 s、`_gn_stats_mrow` 7.808 s、`_scalar_affine_silu` 29 次 5.581 s）；`_linear` 64 次 5.400 s；`_resize` 3 次 0.951 s（`repeat_interleave` 0.789 s）；`_fast_copy` 11534 次 7.295 s；`_call` 4436 次 cum 19.481 s；`_fill_bcast_chunk` 285 次 0.443 s；`_fast_zero` 817 次 0.493 s。
- op breakdown（`artifacts/_z34_op_breakdown.log`，WALL 47.063 s）：按 op.type：Conv n=25 13.314 s、MatMul n=32 3.162 s、Resize n=3 0.896 s、GroupNormalization 0.115 s、Mul 0.060 s、Concat 0.018 s；按 `_call` kind：`linear_mtile_k512_n512` n=2048 2.757 s、`linear_mtile_k1024_n512` n=1024 2.004 s；conv 主要桶：`c128_h256_w256_o128_k3x3` n=120 1.534 s、`c256_h256_w256_o256` n=40 1.398 s、`c512_h192_w192_o512` n=18 1.364 s、`c512_h96_w96_o512` n=72 1.257 s、`c512_h96_w96_o512_res` n=54 1.176 s、`c128_h256_w256_o128_res` n=80 1.160 s、`c256_h128_w128_o256` n=120 1.121 s、`c256_h128_w128_o256_res` n=80 1.031 s、`c256_h256_w256_o128` n=40 0.887 s、`c512_h32_w32_o512_res` n=200 0.770 s 等；直接 USM 路径的 scalar/wide/GN 不再出现在 `_call` kind 统计中，但 `rt.stats` 计数仍正确。

## 4. 真实 ComfyUI 1080×1920 8 步复测

配置 `artifacts/_npux_config_z34_bf16.json`（与 Z33 相同：BF16 + Hyper-SDXL-8steps LoRA@0.8、`zero_hybrid_stop_after=input_blocks.3`、`zero_attn_chunk_tokens=1024`，log 指向 `_z34_plugin.log`）；启动参数同 Z33（`--whitelist-custom-nodes ComfyUI-NPUX`，`NPUX_PLUGIN_CONFIG` 指向该配置）。冷启动 8 步与暖机 8 步各跑一次，日志 `artifacts/_z34_plugin.log`、`_z34_1080_8step_api.log`、`_z34_1080_8step_warm_api.log`。

| 项目 | Z33 | Z34 | 变化 |
|---|---:|---:|---:|
| 冷启动 1080 8 步 API wall | 238.78 s | **231.32 s** | −7.46 s / −3.1% |
| 冷启动 VAE decode（首次含加载初始化） | 58.25 s | **52.48 s** | −5.77 s / −9.9% |
| 冷启动 8 步采样合计 | 119.08 s | 117.15 s（首步 18.27 + 后续 7 步 14.08–14.16） | −1.93 s |
| 暖机 1080 8 步 API wall | 173.64 s | **164.31 s** | −9.33 s / −5.4% |
| 暖机 VAE decode | 58.98 s | **52.16 s** | −6.82 s / −11.6% |
| 暖机 8 步采样合计（均值） | 113.12 s（14.14 s/步） | **110.96 s（13.87 s/步）** | −2.16 s |
| 冷/暖输出像素对拍 | — | 与 Z33 `z33_ib3_1080_bf16_8step.png` / `_warm.png` **像素逐位一致**（1920×1080×3，maxdiff=0） | 保持 bit-exact |

补充日志细节：

- 冷启动：插件 prestartup READY 7.73 s；原生 GPU MODEL+CLIP+VAE 就绪 20.05 s；CLIP-G 导出 10.2 s + 绑定 2.85 s、CLIP-L 导出 3.1 s + 绑定 0.38 s，`coverage=1.0 kernels=0 compile_calls=0`；前缀仅建 4/80 块（build 0.2/0.6/1.5/1.7 s，预排版 `linear_f=2 conv_ohwi=6 10.9MB in 0.01s`）；首步 `NPUprefix 4.91 / GPUneg 11.19 / GPUsuffix 6.96 / wall 18.27 s`；VAE 导出 3.0 s + 绑定 0.09 s + decode **52.48 s**。
- 暖机：8 步 wall 13.56/13.77/13.88/13.95/13.95/13.93/13.95/13.97 s（合计 110.96 s），VAE decode **52.16 s**（`to_cpu=0.00s`），Prompt executed 163.62 s；无前缀重复建图。
- D 插件目录 `D:\ComfyUI_windows_portable_intel\ComfyUI\custom_nodes\ComfyUI-NPUX` 的 7 个 py（无 `npux_generic_torch.py`）与本仓库 `comfy_plugin\ComfyUI-NPUX` 同名文件哈希全部一致（本轮未改插件源码）；D 正式 `npux_config.json` SHA256 `186EC8FFD7B1C23BCB395FACF75B69CBA1CFE95354AA9707D4E6CD5A4063384A` 未改；测试后已停 ComfyUI，8188 无 LISTEN 监听。

## 5. 验收清单

- [x] `npux/zero.py`：新增 `Graph.input_array()` 与 `Graph.run(..., prefilled=None)`（存在性/外部绑定/与 feeds 重叠校验、静态缓存失效）。
- [x] `npux/zero_runtime.py`：`_call` 扩展 `_graph`/`_prefilled`；`_conv2d_tiled_native` USM 画布直填；`_scalar_affine_silu`、`_wide_affine`、`_gn_stats_mrow` 直写 USM；`_resize` 4D nearest 整数倍 `F.interpolate` 快路径；全部保留旧路径回退。
- [x] `bench/build_zero_kernels.py` 保持干净；manifest 仍 **503** 内核，未重编主内核库；多行 `affine_silu_rows` 探针已确认不采用并清理。
- [x] 新增单测：`tests/test_zero_runtime.py` +2 项（`test_z34_graph_input_array_and_prefilled_run`、`test_z34_usm_direct_hot_paths_and_resize`，覆盖 prefilled 校验/静态缓存失效、scalar/wide affine 直写、GN 统计直写、tiled Conv 残差 USM 画布、4D Resize 快路径及 torch 缺失回退）；`pytest tests/test_zero_runtime.py` **66 passed**（`artifacts/_z34_pytest_zero_runtime.log`）；专项 4 文件 **112 passed**（`artifacts/_z34_pytest_targeted.log`）；`pytest tests --collect-only` 收集 **1178 项**（+2，`artifacts/_z34_collect.log`）。
- [x] `bench/coverage_gate.py --quick` PASS（10 模型 / 9 导出全 NPU / 唯一动态边界 `t2_dynamic_nonzero`）；`--full` PASS（52 模型导出 51、全 NPU 51/51、节点 **4598/4598**=100%、IR **10381/10381**=100%、R_exec 51/51、`compile_calls==0` 51/51、`vcl_loaded==False` 51/51，唯一 `t2_dynamic_nonzero` `dynamic_output`；通过模型最小 cos **0.99999847**、最大 maxabs **0.01217079**、峰值 RSS **1517.2 MB**；`artifacts/_z34_gate_quick.log`、`_z34_gate_full.log/.json`、`docs/zero_coverage_matrix.md` 已刷新）。
- [x] 独立 1080P VAE decode：基线 51.870 s → 48.993 s（tiled Conv 直填）→ 47.093 s（scalar/wide/GN 直写）→ **46.964 s**（Resize 快路径），总降幅 **−9.46%**，每阶段输出与基线 `_z34_vae_base.npy` 逐位一致（`maxabs=0.0`）。
- [x] 真实 ComfyUI 1080×1920 8 步：冷启动 API wall **231.32 s**（Z33 238.78 s）、暖机 **164.31 s**（Z33 173.64 s，−5.4%）、暖机 VAE decode **52.16 s**（Z33 58.98 s，−11.6%）；冷/暖输出与 Z33 参考 PNG 像素逐位一致。
- [x] `bench/selfcheck.py --full` **ALL GREEN 3 项 933.6 s**（单测 922.2 s exit=0 / torch.export 桥接 PoC 7.0 s exit=0 / IR→VCL→NPU 最小闭环 4.4 s exit=0；`artifacts/_z34_selfcheck_full.log`，`bench/selfcheck.json` 已刷新）。
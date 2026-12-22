# Z17 BF16 1080 稳态基准与软件 BF16 舍入快路径

> 日期：2026-12-22
> 约束：严格围绕「任意、通用、0 编译」；未新增内核、未引入分辨率/固定宽度枚举桶，`compile_calls=0`、`vcl_loaded=false`，快路径保留 numpy 通用回退。
> 口径：SDXL UNet，Hyper-SDXL-8steps LoRA@0.8，FP16 常驻权重 + 逐算子 BF16 RNE 语义，attn_chunk_tokens=1024，latent 240×136（输出 135×240）。

## Z17-0 BF16 1080×1920 2-run 稳态基线（优化前）

命令：

```powershell
$env:PYTHONPATH='E:\NPUX'
E:\NPUX\.venv\Scripts\python.exe bench\z6_zero_unet_bench.py --mode bf16 --height 135 --width 240 --runs 2 --reference --attn-chunk-tokens 1024 --stage Z17-bf16-1080 --json artifacts\_z17_bench1080_bf16.json
```

| 指标 | 结果 |
|---|---|
| `run_times_s` | `[488.8923, 118.3177]`（首跑含一次性：权重载入 290.22 s 冷页 + 建图 71.8438 s + 预排版 6.5218 s） |
| **BF16 稳态** | **118.3177 s**（rss 7936 MB，kernel_calls 62888，plans 1/hits 1） |
| 参考前向（torch CPU 原生） | 55.532 s |
| 精度 | `cos=0.9999963180858397`、`maxabs=0.015736818313598633`、repeat_maxabs=0 |
| 资源 | peak wset 11385.8 MB、`compile_calls=0`、30 graphs、static_feed_hits 23116（39.17 GB） |

## Z17-1 128 BF16 剖析定位：非连续激活多余 contiguous 拷贝

优化前 `artifacts/_z17_prof128_bf16.py`（`_z17_prof128_bf16_before.log/.pstats`）：

- `_exec_plan` 总耗时 **48.7976 s**（cProfile；同口径 f16 `_z16_prof128` 为 40.7869 s）。
- `_bf16_round_f32` 被调 2946 次，累计 **7.722 s**：`.to`（bf16→f32）3.215 s、`numpy.ascontiguousarray` 962 次/2.651 s、函数自身 1.657 s。
- 根因：`_bf16_round_f32` 在进入 torch 快路径前无条件执行 `if not C_CONTIGUOUS: np.ascontiguousarray(a)`；正步长跨步视图（attention transpose、切片等）本来可直接交给 `torch.from_numpy(...).to(bf16).to(f32)`，却先被单线程 numpy 拷了一遍大激活。

## Z17-1 优化：torch 直接吃跨步/只读视图，numpy 拷贝只留在回退路径

改动 `npux/zero_runtime.py::_bf16_round_f32`：

1. 不再在 torch 快路径前做 `np.ascontiguousarray`；`torch.from_numpy` 原生支持正步长非连续/只读视图。
2. 只读输入先在浅视图上尝试解除只读标志（不修改调用方数组），失败才在 warnings 上下文里交给 torch。
3. torch 不可用、负步长（torch 不支持）、异常时仍回退到原有 numpy 位运算路径；回退前再归一成连续可写数组，与非连续/只读输入语义一致。
4. 语义与数值完全不变：同一套 `to(bfloat16).to(float32)` RNE 转换，有限值逐位一致，NaN/Inf 行为不变。

新增回归断言（`tests/test_zero_runtime.py::test_bf16_activation_rounding_fastpath_and_numpy_fallback`）：正步长转置视图 `x0.T`、负步长视图 `x0[:, ::-1]` 与 contiguous 副本逐位一致。

### 微基准（`artifacts/_z17_round_microbench.py`）

| 输入 | 现行 `_bf16_round_f32` | 说明 |
|---|---|---|
| 32 MB contiguous（8192×1024） | 2.66 ms（12.61 GB/s 输入吞吐） | 整块 torch cast 吞吐正常 |
| 128 MB contiguous（8192×4096） | 8.49 ms（15.80 GB/s） | 无额外 numpy 拷贝 |
| 128 MB transposed（4096×8192） | 8.55 ms，与 contiguous 副本逐位一致 | 优化后不再先拷成连续 |

同时验证了 chunked/in-place 变体在当前 CPU 上更慢（chunk2M 128 MB 11.60 ms；inplace2M 44.25 ms/3.03 GB/s），故不采用。

## Z17-1 优化后验证

### 128 快速复测（`artifacts/_z17_bf16_quick128.py`、`_z17_bf16_quick128.log`）

- `prep=86.71 s`（权重载入 17.23 s + 建图 63.5 s + 预排版 6.39 s）
- run1 **43.7168 s**、run2 **43.5345 s**（finite=True）
- 对比优化前 Z13 基准稳态 **46.0647 s**：**−2.53 s / −5.49%**。
- 优化后 128 cProfile（`_z17_prof128_bf16.log/.pstats`）：exec **45.6609 s**（优化前 48.7976 s，**−3.14 s / −6.4%**）；`_bf16_round_f32` 累计 **5.157 s**（原 7.722 s，−2.565 s），`numpy.ascontiguousarray` 大块调用消失。

### 1080×1920 2-run 稳态（优化后）

命令同 Z17-0，输出 `artifacts/_z17_bench1080_bf16_opt.json`（stage `Z17-bf16-1080-opt`）：

| 指标 | 优化前（Z17-0） | 优化后（Z17-1） | 变化 |
|---|---|---|---|
| `run_times_s` | `[488.8923, 118.3177]` | `[204.2117, 105.5858]` | 首跑因 H 盘热页缩短，不用于 A/B |
| **稳态 forward** | **118.3177 s** | **105.5858 s** | **−12.7319 s / −10.76%** |
| 参考前向 | 55.532 s | 57.247 s | 系统波动 |
| 精度 | cos 0.9999963180858397 / maxabs 0.015736818313598633 | cos 0.9999963180858397 / maxabs 0.015736818313598633 | **逐位一致** |
| peak wset | 11385.8 MB | 11474.0 MB | 基本持平 |
| 配置 | kernel_calls 62888、plans 1/hits 1、`compile_calls=0` | 同左 | 无回退 |

- 对比 Z16 复测 f16 纯前向 96.8563 s：BF16 软件模拟额外开销从 +21.6% 降到 **+9.0%**；对比 Z14 f16 94.1261 s 为 **+12.18%**。
- 对比 GPU 原生 BF16 稳态 7.1323 s：优化后 NPU BF16 1080 纯前向仍约慢 **14.8×**（优化前 16.6×）。

## Z17-2 真实 ComfyUI 1080×1920 BF16 8 步质量图

临时配置 `artifacts/_npux_config_z17_zero_only_bf16.json`（`npu_unet_backend=zero`、`zero_unet_weight_mode=bf16`、Hyper LoRA@0.8、attn_chunk 1024、`keep_heavy=false`、`prewarm=false`、`warmup_gpu=false`、checkpoint 走 H 盘路径）；工作流同 Z15/Z16 但 `KSampler.steps=8`（cfg 1.8、euler_ancestral/normal、seed 20261214、latent 1080×1920）；脚本 `artifacts/_z17_comfy_zero_only_8step_api.py`，日志 `artifacts/layout/_z17_zero_only_plugin.log`、`_z17_comfy_zero_only_server.log/.err.log`、`_z17_comfy_zero_only_api.log`。

| 阶段 | 实测 |
|---|---|
| prestartup | **6.91 s**（driver 0.04 + init 2.08，pool 0.0 MB、resident 0） |
| 原生模型加载 | 15.34 s（xpu_mem_after 6876.5 MB，LoRA 1，zero-only 热切 0.45 s） |
| CLIP | bigG 导出 13.7 s/bind 2.81 s；CLIP-L 5.1 s/0.35 s；coverage 1.0、`compile_calls=0`、无回退 |
| Zero 一次性 | 权重载入 73.31 s + 建图 106.9 s + 预排版 8.96 s = **189.17 s**（linear 739/conv 51，5117.2 MB） |
| step 1（含一次性） | NPU 340.32 s / GPU 17.33 s / wall 340.51 s（扣一次性首步纯前向≈**151.15 s**） |
| step 2–8 稳态 | NPU 142.52 / 141.86 / 139.55 / 139.09 / 141.32 / 138.92 / 140.37 s，**均值 140.52 s**；GPU 负向每步 ~8.0 s；wall ≈ NPU |
| 8 步 NPU 合计 | 1323.95 s（GPU 负向并发，未拉长 wall） |
| VAE decode | 导出 4.2 s/bind 0.09 s，coverage 1.0、`compile_calls=0` |
| 端到端 | `status=success`、`completed=True`、execution_start→success **1488.25 s**、API wall **1491.3 s**（约 24.9 min） |
| 输出 | `artifacts/z17_comfy_zero_only_1080_bf16_8step.png`：1080×1920 RGB、**2,670,484 B**、min 0/max 255/mean **117.89**/std **44.29**、有限值；与 Z16 1 步图 mean abs diff 22.26/255 |
| 画面验收 | 主体语义完整：白发狐耳少女、白裙、夕阳屋顶、发丝与衣褶正常；8 步下画面明显比 1 步冒烟图干净，无噪声/色块/结构崩坏 |

- 观察：ComfyUI 进程内稳态单步 NPU ≈**140.5 s**，比同机独立进程基准 105.59 s 多约 **35 s**（+33%）；Z16 1 步基线与 Z17 优化前后的绝对差值（−13~14 s）在插件路径中同样成立，说明这是插件/ComfyUI 环境固定开销而非 BF16 舍入本身。
- 附加隔离（`artifacts/_z17_bf16_quick1080_dpy.log`、`_z17_bf16_thread128.log`、`_z17_cast_bench.py`、`_z17_cast_xpu_bench.py`）：
  - 用 ComfyUI 自带 `python_embeded`（torch 2.13.0+xpu）独立跑 1080 BF16（无 XPU 模型常驻）：权重 16.71 s + 建图 70.7 s + 预排版 6.85 s，run1 202.72 s、**run2 105.85 s**，与 `.venv`（torch 2.14.1+cpu）105.59 s 一致；排除 Python/torch 版本差异。
  - 128 BF16 全程 forward 主线程 45.00 s vs 后台线程 43.95 s（均 finite）；无“后台线程变慢”。
  - 128 MB torch CPU BF16 cast：主线程 best 8.44 ms，`torch.xpu.init()` 分配前后 8.76→8.97 ms 基本不变；微基准线程调用一次 13.37 ms，但整网 forward 未复现。排除 XPU 初始化导致 CPU cast 退化。
  - 结论：差距更可能来自 ComfyUI 进程内常驻原生 GPU 模型（~6.8 GB XPU）/并行负向分支与 NPU 运行时共存，下一步单独隔离（先测“仅 NPU 分支、不并发 GPU 负向”与“先加载原生 XPU 模型但无并发”的干净 A/B）。
- 测试后已停 ComfyUI（PID 记录在 `_z17_comfy_zero_only_server.pid`），8188 无监听；未改 D 盘正式 `npux_config.json`（SHA256 `186EC8FF...63384A`）；D 盘 `custom_nodes/ComfyUI-NPUX/npux_plugin_runtime.py` 未改（本段只改核心 `npux/zero_runtime.py`）。

## 回归

- `tests/test_zero_runtime.py -k bf16_activation_rounding`：**1 passed**
- `tests/test_z6_zero_unet.py`：**27 passed**
- 全量 pytest（`pytest tests -o addopts="" -q`，日志 `artifacts/_pytest_all_z17.log`）：**992 passed, 1 skipped, 199 warnings in 798.63 s**（与 Z16 用例数一致，新增 BF16 fastpath/fallback 断言包含在内）。

## 结论与下一步

1. 直接把跨步/只读激活交给 torch BF16 cast、把 numpy contiguous 拷贝留在回退路径，1080×1920 BF16 稳态从 118.32 s 降到 **105.59 s（−10.76%）**，精度逐位不变。
2. 软件 BF16 额外开销降到约 9–12%，瓶颈重新回到 NPU graph run + host→USM feed 拷贝。
3. 下一步：隔离 ComfyUI 插件路径相对独立基准的 ~35 s 固定差距（原生 XPU 模型常驻 vs 并发负向分支的干净 A/B），再评估 host 调度/静态 feed 优化空间。
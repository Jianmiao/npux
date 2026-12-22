# Z18 ComfyUI 插件路径额外开销定位与收口

> 日期：2026-12-22 / 2026-12-23
> 约束：严格围绕「任意、通用、0 编译」；未新增内核、未引入分辨率/固定宽度枚举桶，全部改动只涉及 host 侧内存复用、权重缓存生命周期与插件调度，`compile_calls=0`；激活舍入保留 numpy 通用回退，arena/保护表对任意连续/跨步形状通用。
> 口径：SDXL UNet，Hyper-SDXL-8steps LoRA@0.8，FP16 常驻权重 + 逐算子 BF16 RNE 语义，attn_chunk_tokens=1024，latent 128×128（诊断 128）与 135×240（1080×1920 质量图）。

## Z18-0 现象与根因隔离

同一 `ZeroSDXLUNet._exec_plan`、同权重、同 BF16 模式、同输入形状、同 runtime 源码：

| 路径 | 稳态单步 | kern | host |
|---|---|---|---|
| 独立基准 `_z18_standalone_infmode.py` | 42.30–44.98 s | 25.69–27.27 s | 16.40–17.49 s |
| ComfyUI 插件（优化前固定基线） | 63.71–65.05 s | ~32 s | ~29 s |

差值约 +20 s/步，且不是 NPU 算子或线程调度单点问题。排除项：输入随机数据（同样 65 s 级）、`torch.inference_mode`、线程优先级、CPU 核型、grad/infer flags、deterministic、IPEX、EcoQoS、GC 开关、CLIP/GPU 负向分支与导入顺序。

关键对照（bake25/26 插件进程内微基准）：

- 预分配 `tbf.copy_(ta); tb.copy_(tbf)` 与 `torch.softmax(..., out=)` 在插件内与独立同速：`preto=18.74 vs 17.15 ms/20`、`presm=15.02 vs 14.52 ms/10`。
- 走分配输出的 `ta.to(bf16).to(f32).numpy()` 插件 `86–98 ms/20` vs 独立 `19 ms/20`；`torch.softmax` 插件 `38–42 ms/10` vs 独立 `12–16 ms/10`。
- 结论：插件进程内 **torch CPU 张量分配/释放 + 大块新页首次写入缺页** 是主因，不是计算内核本身；同时 `torch.export` 会向 `torch._dynamo.functional_export` 注入全局 `__compiled_fn_*`，闭包持有完整 GraphModule，80 块导出会滞留约 13 GB 权重副本；`_weight_f32_cache` 仅靠 4096 上限淘汰也会滞留旧 f32 副本。

## Z18-1 修复内容

### 1. BF16 激活原地舍入（`npux/zero_runtime.py`）

- `_bf16_round_f32(arr, inplace=False)`：新增每线程复用 bf16 scratch（`_bf16_cast_scratch`），独占连续可写 f32 输出走 `f32→bf16→f32` 原地往返，零 torch 张量分配。
- `_ProtectedVals(dict)` + `_array_span`：执行期 `vals` 改为带地址区间表的 dict；store/update 时登记所有输入、权重、中间值内存区间（含跨步/负步长保守区间），`execute()` 仅在输出与全部已登记区间不重叠时允许原地舍入；视图/复用缓冲/只读/非连续/non-f32 保持拷贝路径。
- 新增/更新单测：`tests/test_zero_runtime.py::test_bf16_inplace_round_guard_and_protected_vals`、`test_bf16_activation_rounding_fastpath_and_numpy_fallback`。

### 2. f16→f32 双缓冲权重 arena（`npux/diffusion/zero_sdxl_unet.py`）

- 新增 `_F32ArenaSlot`：两个持久槽位，按每步权重需求一次性 `np.empty` 分配并切出 **64B 绝对地址对齐** 视图；稳态零大块新页分配/缺页。
- 新增 `_copy_to_f32_prealloc`：预分配目标用 `torch.from_numpy(dst).copy_(src)` 做 f16→f32，失败回退 `np.copyto`。
- `_exec_plan` 预取池把 step i 与 i+1 分别写入 `slots[i%2]`，主线程读另一槽；`_f16_weight_f32(rel, arena=...)` 对预排版视图/普通 f16 数组写 arena；`_f16_locals_for_step` 先 `arena.begin(_f16_step_arena_elems(step))` 并按 rel 缓存避免重复转换；`close()` 释放槽位。
- 权重载入侧同时收口：`_bf16_round_f16_torch` 用原地位运算完成 BF16 RNE + 有限/动态范围判断，避免每个权重多份整张量临时内存；LoRA delta 原地累加，合并后释放 mmap 句柄。
- 新增单测：`tests/test_z6_zero_unet.py::test_z18_f32_arena_dual_buffer_reuses_and_matches_copy_path`。

### 3. 权重缓存弱引用释放与导出全局清理

- `ZeroCompileRuntime._weight_f32_cached`：`weakref.ref(w, _evict)` 回调在原数组释放时立即从缓存移除，不再靠 4096 上限滞留（SDXL 80 块旧缓存累计约 +13 GB Private）。
- `TorchExportRunner.from_module`：导出前后快照 `torch._dynamo.functional_export` 全局，清理本次新增 `__compiled_fn_*`，避免 GraphModule 闭包滞留。
- 新增单测：`test_graph_weight_f32_cache_evicts_when_weight_released`、`test_from_module_cleans_dynamo_export_globals`。

### 4. ComfyUI 插件侧优化（`comfy_plugin/ComfyUI-NPUX/`）

- `_boost_current_thread_priority`：采样 worker 线程提到 Windows `THREAD_PRIORITY_HIGHEST`，避免被 Level Zero 忙等线程按时间片分掉 20–30% CPU（隐藏窗口下 45 s → 60 s+，提权后恢复）。
- `_bake_lora_patches_into_model`：加载阶段用 ComfyUI 同语义 `calculate_weight` 合并 LoRA patches 并清空，避免 `load_models_gpu` 对 SDXL 约 5 GB 权重做 CPU 备份。
- `_install_native_clip_lazy_reload` / `_offload_native_clip_for_sampling` / `release_npu_clip_runners`：文本编码完成后、首采样步前释放原生 CLIP 的 XPU 共享内存与 NPU runner host 池；保留 CPU 权重与 lazy reload 包装（`offload_native_clip_for_sampling` 默认 true，可配置关闭）。
- 全部 Z18 临时诊断 env/hook（`NPUX_Z18_*`、进程内微基准、cProfile 包装、内存日志、GC 追踪、线程 P 核亲和试验）已从交付代码移除；P 核亲和试验无收益已回退，仅保留线程优先级提升作为正式优化。

### 5. CLIP NPU 导出回归修复：lazy reload 浅拷贝重绑

首次 1080×1920 复测暴露回归：`NPUXDeviceSwitch clip=NPU` 后 CLIP bigG/CLIP-L 导出均为 `segs=[] fallback=0`，随后 `RuntimeError('NPU CLIP ... 零编译绑定失败: {}')` 并回退原生 transformer（Z17 同工作流为 bigG `segs=[('npu', 802)]`、CLIP-L `segs=[('npu', 326)]`）。

- 根因：`_install_native_clip_lazy_reload` 在原 CLIP 实例上装 wrapper 时闭包捕获的是原 CLIP 的 bound method；`enable_npu_clip` 返回 `copy.copy(clip)` 浅拷贝并给 clone 设置 `load_model=noop` 以防止权重搬回 XPU，但 clone 继承的 wrapper 仍调用原 CLIP 的 `encode_from_tokens` → 原 CLIP 的 `load_model`，把 `_ensure_cpu_f16()` 已搬到 CPU f16 的 `cond_stage_model` 重新搬上 XPU。`ClipTextGraph` 在 XPU 模块上导出失败，`from_module` 走 eager fallback（`plan.segments=[]`、`fallback_nodes=[]`），adapter 报绑定失败。
- 修复：`npux_plugin_runtime.py::_install_native_clip_lazy_reload` 新增 `_npux_lazy_rebind(target)`，用类级未绑定方法 `type(clip).encode_from_tokens_scheduled` / `encode_from_tokens` 重绑到指定 CLIP 对象；`enable_npu_clip` 在 `clone.load_model=noop` 之后调用 `clip._npux_lazy_rebind(clone)`。同时用共享 `_npux_lazy_state`（`released` + `owner`）同步原 CLIP / clone 的释放与重载状态。
- 回归单测：`tests/test_z6_zero_unet.py::test_plugin_native_clip_lazy_reload_rebinds_shallow_clone`（模拟真实 CLIP 的类方法链与 clone noop `load_model`，断言 clone 编码不触发原 CLIP `load_model`）。
- 修复后 1080 复测：bigG 导出 10.2 s `segs=[('npu', 802)]`、绑定 3.02 s coverage=1.0 parse/compile=0；CLIP-L 导出 3.5 s `segs=[('npu', 326)]`、绑定 0.37 s coverage=1.0 compile=0；CLIP NPU 路径恢复。

## Z18-2 实测结果

### 插件进程内微基准（bake27）

`to=97.20ms/20` → `newto=56.26ms/20`、`newin=18.03ms/20`、`empty=4.18ms/20`、`npempty=0.52ms/20`；预分配路径 `preto=20.72 vs 旧 18.74`、`presm=15.15 vs 15.02`，确认瓶颈是分配而非拷贝/softmax 计算。

### 插件实机单步（128×128 BF16、Hyper LoRA@0.8）

| bake | 代码状态 | step1 wall（kern/host） | step2 wall（kern/host） | 备注 |
|---|---|---|---|---|
| 旧基线 | 优化前 | 65.05 s | 63.71 s | 插件路径 |
| 27 | BF16 原地舍入，无 arena | 58.08 s（30.81/23.99） | 56.88 s（29.66/24.03） | 隔离口径：offload0、跳过 GPU 负向 |
| 28 | + f32 双缓冲 arena | 55.78 s（31.13/24.11） | **48.58 s（26.98/21.16）** | 隔离口径，wait=0/clear=0 |
| 30 | + 线程 P 核亲和试验 | 51.41 s（29.11/21.85） | 48.41 s（27.04/20.94） | 与28同噪声区间，亲和无收益，已回退 |
| 31 | 清理后生产代码（完整路径） | 189.28 s（含懒建图/载入） | **51.58 s（GPU 2.79 s）** | offload=true、GPU 负向开启、GC 开启，API wall 284.88 s，输出 1,041,611 B |

- 稳态相对旧插件基线从 63.71 s 降至隔离口径 **48.58 s（−15.13 s / −23.8%）**；清理后完整生产路径一步 **51.58 s**（含真实 GPU 负向并发；旧基线为隔离口径，不直接同口径比）。
- 同代码独立基准 `_z18_standalone_infmode.py`：A 44.98 s、B 42.30 s（无 prof 另一跑 46.27/43.55 s）。隔离口径剩余差约 +5–6 s（host +4.76 s、kern +1.29 s）。
- 剩余差分析（bake29 cProfile 对照）：`zero.py:run` tottime 插件 26.01 vs 独立 23.49 s（与 kern 差吻合）；`torch.copy_` 11.68 vs 10.78 s；`_run_op` 0.74 vs 0.28 s、`_fast_copy` 1.15 vs 0.73 s、`contiguous` 0.98 vs 0.90 s、`softmax` 0.31 vs 0.20 s；`_bf16_round_f32` 3.99 vs 4.14 s（BF16 惩罚已消除）、`_copy_to_f32_prealloc` 0.22 vs 0.20 s（arena 生效）。插件进程纯 Python/CPU 微基准稳定慢 `py 0.187 vs 0.107 s`，固定 P 核仅降到 0.146 s，同时主线程 asyncio 事件循环持续活跃（`_run_once` 1718 次、`GetQueuedCompletionStatus` 2814 次）。结论：剩余为 ComfyUI 进程整体 CPU/Python/调度环境带来的缩放式慢 1.2–1.5× + 主线程轮询，非单点 NPU 算子或 BF16 分配热点；本轮按已消除主因收口，保留后续单独优化空间。

### 1080×1920 BF16 8 步真实 ComfyUI 复测（CLIP 回归修复后）

`artifacts/_npux_config_z18_zero_only_bf16.json`、`_z18_comfy_zero_only_8step_api.py`（与 Z17 完全同 checkpoint/工作流/seed/latent：1080×1920、Hyper LoRA@0.8、steps=8 cfg1.8 euler_ancestral/normal；`offload_native_clip_for_sampling=true`，GPU 负向开启）：

| 项目 | Z17 | Z18（CLIP 修复后） | 变化 |
|---|---|---|---|
| prestartup | 6.91 s | **3.91 s** | −3.00 s |
| CLIP 导出/绑定（bigG / CLIP-L） | 13.7/2.81 s、5.1/0.35 s | **10.2/3.02 s**、**3.5/0.37 s** | coverage=1.0、compile=0、无回退 |
| zero 一次性（载入 + 建图 + 预排版） | 73.31 + 106.9 + 8.96 = 189.17 s | **37.07 + 94.5 + 8.91 = 140.48 s** | −48.69 s |
| step1 wall（含一次性） / 扣一次性前向 | 340.51 s / ≈151.15 s | **266.03 s / ≈125.38 s** | −74.48 s / −25.77 s |
| step2–8 稳态均值（NPU） | 140.52 s | **114.47 s** | **−26.05 s / −18.54%** |
| GPU 并行负向（稳态） | ~8.0 s | **~6.3 s** | −1.7 s |
| 8 步 NPU 合计（扣一次性） | 1323.95 s（≈1134.78 s） | **1067.18 s（≈926.70 s）** | ≈−18.3% |
| VAE decode 导出/绑定 | 4.2/0.09 s | **3.1/0.08 s** | segs=[('npu',382)] coverage=1.0 |
| execution_start→success / API wall | 1488.25 s / 1491.3 s | **1219.56 s / 1221.71 s** | **−268.7 s / −18.05%** |

- step2–8 NPU 逐步：113.56 / 113.04 / 113.18 / 117.60 / 113.59 / 117.79 / 112.56 s（均值 **114.47 s**）；step1 NPU 265.86 s、GPU 11.27 s，含一次性 140.48 s。
- 采样前 `native CLIP release-all + xpu.empty_cache + trim 1.59 s`，释放 CLIP NPU runner 缓存 2 个；输出 `artifacts/z18_comfy_zero_only_1080_bf16_8step.png`，1080×1920 RGB、2,670,484 B、mean 117.89 / std 44.29、有限。
- **与 Z17 质量图像素逐位一致（max abs diff = 0）**：本轮的 BF16 原地舍入、双缓冲权重 arena、weakref 缓存清理与插件侧内存优化不改变数值语义；1080 真实插件路径稳态单步从 ~140.5 s 降到 **114.47 s**，同时一次性载入/建图与 CLIP/VAE/NPU runner 开销一并收口。
- 复测后已停 ComfyUI（API 进程退出，8188 无监听）；D 盘正式 `npux_config.json` 未改（旧 SHA256 仍 `186EC8FF...63384A`）。

- 专项测试：`tests/test_z6_zero_unet.py` **31 passed**、`tests/test_torch_export_poc.py` **4 passed**（合计 35 passed，`artifacts/_pytest_z6_z18.log`，含 CLIP 浅拷贝重绑回归单测）。
- 全量回归：`pytest tests -q --disable-warnings` 收集 **1000 项**，**999 passed / 1 skipped / 0 failed，EXIT=0**（`artifacts/_pytest_all_z18.log`，含新增 CLIP 回归单测后的最终代码）。

## 产物与日志

- 配置/日志：`artifacts/_npux_config_z18_bake25..31.json`、`artifacts/_npux_config_z18_zero_only_bf16.json`、`artifacts/layout/_z18_bake27..30_plugin.log`、`artifacts/_z18_bake31_plugin.log`、`artifacts/_z18_bake31_api.log`、`artifacts/_z18_1080_plugin.log`、`artifacts/_z18_1080_server.log/.err.log`、`artifacts/_z18_1080_api.log/.err.log`。
- 1080 脚本：`artifacts/_z18_comfy_zero_only_8step_api.py`；CLIP 导出回归定位脚本 `artifacts/_clip_export_diag.py/.log`。
- 测试日志：`artifacts/_pytest_all_z18.log`（1000 collected、999 passed、1 skipped、EXIT=0）、`artifacts/_pytest_z6_z18.log`（35 passed、EXIT=0）。
- 对照脚本：`artifacts/_z18_standalone_infmode.py`、`_z18_inline_bench.py`、`_z18_bf16_bench.py`、`_z18_cast_bench.py`、`_z18_arena_check.py`、`_z18_cmp_*.py/.txt`。
- cProfile：`artifacts/_z18_plugin_cprofile_after.pstats`、`_z18_standalone_cprofile_after.pstats`。
- 诊断图：`artifacts/z18_noclipnpu_128_2step.png`、`artifacts/z18_diag_128_2step.png`；1080×1920 BF16 8 步质量图见 `artifacts/z18_comfy_zero_only_1080_bf16_8step.png`。
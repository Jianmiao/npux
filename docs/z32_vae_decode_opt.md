# Z32 1080P VAE decode 热路径优化与端到端复测

日期：2026-12-23

> 目标：按「任意、通用、0 编译」继续压缩 zero 后端 1080×1920 外围成本。Z31 收口时 8 步 hybrid 采样已降到 111.8 s，但同一 1080P API wall 279.4 s 中其余约 164 s 为 NPU VAE decode 与保存；Z32 不改采样算法、不新增固定分辨率方案，只优化 zero 运行时 VAE decode 热路径与导出分段输出，并用独立基准 + 真实 ComfyUI 端到端复核。

## 1. Z32-0 优化前剖析基线

脚本：`artifacts/_z32_op_breakdown.py --h 135 --w 240`（真实 SDXL VAE decoder 135×240 latent → 1080×1920 输出，BF16 严格语义 / FP16 存储，5 次重复暖机后计时；`artifacts/_z32_op_breakdown.log`）。

| 指标 | 基线 | 说明 |
|---|---:|---|
| WALL | **64.736 s** | `[1, 3, 1080, 1920]` 输出 |
| `execute` | 64.813 s | 运行时内部累计 |
| `_call` | 6309 次 / 43.929 s | 单内核 Graph.run + feed |
| `_conv2d_tiled_native` | 26.914 s cum | 其中 Conv 全部 kernel 自算约 18.35 s |
| `_wide_affine` | 15.608 s cum | 含 `affine_silu_w4m` 等 |
| `_gn_stats_mrow` | 8.710 s cum | `gn_stats_mrow_m65536` n=875 4.737 s + `gn_sum_mrow_m65536` n=875 2.431 s |
| `_fast_copy` / host `copy_` | 6.455 / 12.843 s | `Graph.run` feed copy_ 6.657 s、`_fast_copy` copy_ 6.186 s |
| Resize | 1.561 s | 3 次 nearest 2× 放大 |

同时发现 VAE 导出图只有 1 个真实输出 `conv2d_39`，但 `r.plan.segments[0].outputs` 有 **33 个**（32 个 attention QK `bmm` + 最终输出）：`_absorbed_nodes()` 把 `aten.max.dim` 等被吸收的多输出生产者从 decisions 移除，但 `_build_npu_segment` 只按 `ignored_nodes`（shape assert）过滤 consumers 中的 user，于是把每个 QK bmm 都误判为段输出，运行时多拷 32×132 MB 冗余张量。

真实 ComfyUI 插件侧（Z31 日志 `artifacts/_z31_ib3_plugin.log`）：1080 8 步采样结束后到 `execution_success` 约 164 s，VAE decode 绑定仅 3.6 s，意味着 decode 本身与冗余输出拷贝在 ComfyUI 进程/XPU 内存压力下被显著放大。

## 2. Z32-1 优化实施（`npux/zero_runtime.py`、`torch_export.py`、`bench/`）

### 2.1 Conv 空间分块：实测耗时选桶 + 静态权重 feed

- 新增 `bench/calibrate_conv_costs.py`：对 manifest 中 78 个带 `conv` 描述的固定 Conv 内核逐档实测单次 `_call` 耗时（中位数 `--reps 3`），写回 `manifest.json` 的 `conv_ms` 字段（`artifacts/_z32_calibrate_conv.log`）。`--only-missing` 可只补未标定档位。
- `ZeroCompileRuntime._conv_tile_opts` 改存 `(S, kind, conv_ms)`；`_conv2d_tiled_native` 选桶代价 = `ntiles * (conv_ms + copy_ms)`，其中 `copy_ms = 4*S²*(C + O*(2 if residual else 1)) / 1.5e6`（1.5 GB/s 为实测 host feed/回写聚合带宽）；manifest 缺失 `conv_ms` 时走字节量感知的通用代价模型并对 `S>128` 加大缓存压力惩罚，不依赖校准文件即可工作。
- Conv 权重 `w`/偏置 `b` 在会话内静态 feed（`_static=("w","b")`），跳过同权重的重复 host→NPU 搬运；输入 `x`/残差 `r` 保持动态。

### 2.2 标量 scale/bias 融合 `affine+SiLU` 内核与逐通道快路径

- `bench/build_zero_kernels.py` 新增 `_affine_silu_scalar` 内核（端口 `x:(1,evec)`、`scale:(1,)`、`bias:(1,)`、`y:(1,evec)`），标量 scale/bias 不再广播成整块张量；注册 7 档：`affine_silu_scalar_f32`（64K）与 `_w128k/_w256k/_w512k/_w1m/_w2m/_w4m`，manifest 内核数 **503**（`--only ... --merge` 增量编译，未重编全库）。
- 微基准 `artifacts/_z32_scalar_aff_bench.py`：64K 0.716 ms、128K 0.834、256K 1.091、512K 1.501、1M 2.299、2M 4.135、4M 13.542；对比满宽 broadcast `affine_silu` 64K 0.885、1M 4.964、4M 19.997 ms。
- `ZeroCompileRuntime.__init__` 从 manifest 读取 `affine_silu_scalar*` 宽度（运行时只收 ≤2M 六档）；`_scalar_affine_silu()` 只对 `N==1`、NCHW C-contiguous、scale/bias 为标量或 `(C,)`/`(1,C,1,1)` 的输入尝试，单通道空间尺寸 `S` 满足某档 `0.85*vec ≤ S ≤ vec` 且估算总耗时要低于满宽路径 10% 才切换；逐通道喂 `x` 切片（`S==vec` 时零拷贝视图，尾块用 scratch 缓冲）并写回。任意形状/不满足条件自动回退原满宽 broadcast，保持通用与零编译。
- 1080 路径实际命中：`affine_silu_scalar_w2m` 1024 次 / 2.661 s、`_w512k` 1792 次 / 1.831 s，其余小空间层仍走满宽 `affine_silu_w4m` 136 次 / 2.038 s；相关 kernel 总耗时 12.65 → 6.5 s。

### 2.3 GroupNorm 统计 host 收口

- `_gn_stats_mrow.block_feed`：当 `inner % vec == 0` 时按行整块直接切片喂 `(M,vec)`，跨组不再先拷进 `bx`，只有 `<M` 的尾块走复用缓冲；逐行 `inv_std`/`mean` 只在 `(M,1)` 小数组上按是否跨组填充常量或向量。非整除情形保留原 `fill_block_legacy`（组尾补零语义）。
- `partial[g]` / `qsum[g]` 改为 `float(y[...].sum(dtype=np.float64))` 直接 fp64 累加；`_group_norm` 在 `work.size >= 524288` 时用 `torch.aminmax(torch.from_numpy(work), dim=2, keepdim=True)` 单趟同时取每组 min/max，异常回退 numpy。

### 2.4 Resize 快路径

- `_resize` 在 nearest + asymmetric + floor 且整数倍放大、输入元素数 ≥65536 时走 `torch.from_numpy` 后按 H/W 轴 `repeat_interleave`；失败回退原 4-phase strided 写入。1080 三档放大合计 0.785 → 0.352 s（整图 Resize 1.561→0.980–1.029 s）。

### 2.5 导出分段输出误判修复（`npux/frontend/torch_export.py`）

- 根因：`_build_npu_segment` 仅把 `ignored_nodes`（shape assert）从 consumers 过滤，而 `_absorbed_nodes()` 吸收掉的 `aten.max.dim` 仍在 consumers 中；其输出被段内 `getitem` 消费，但生产者本身不在 decisions/produced 中，导致上游 QK `bmm` 被误标为段输出。
- 修复：`_build_npu_segment` 增加 `absorbed_users` 参数与 `_escapes()` 递归判定——吸收节点自身不产运行期张量，只有它的下游（递归）落到段外/回退段或图输出时，才保留上游为段输出。为保证 legacy VCL 编译路径不改变既有切图行为，只对 `aten.max.dim` 类型的吸收节点启用（MoE 语料中 `chunk`/`topk` 吸收节点保持旧行为，避免触发 vpux `UnrollPermuteDMA` 编译失败）。VAE `seg.outputs` 从 33 个（32 QK bmm + conv2d_39）降到 **1 个 `conv2d_39`**，消除了 32×132 MB 冗余拷贝。

## 3. 数值验收

| 项目 | 结果 |
|---|---|
| 标量 affine 快路径 vs 满宽 broadcast（135×240 真实 VAE decode，同一进程关闭/开启 `_scalar_affine_opts`） | `cos=1.0000000000000002`、`maxabs=0.0`、`meanabs=0.0`、全有限（bit-exact，`artifacts/_z32_validate_scalar.log`） |
| GN 收口 + `aminmax` 后 135×240 输出 vs 改动前保存输出 `_z32_val_opt.npy` | `cos=1.000000000000`、`maxabs=0.0`、全有限（bit-exact，`artifacts/_z32_compare_saved.log`） |
| 32×32 小图 zero VAE decode vs PyTorch CPU f32 参考（float32 权重同模型） | `cos=0.99999407`、`maxabs=0.0042994`、全有限（`artifacts/_z32_validate_32x32.log`；小图不触发标量快路径与 aminmax 路径，仅作端到端语义 sanity） |
| 真实 ComfyUI 1080×1920 8 步输出 vs Z31 参考 `z31_ib3_1080_bf16_8step.png` | **像素逐位一致**：shape `(1920,1080,3)`、`maxdiff=0`、`meandiff=0.0`（`z32_ib3_1080_bf16_8step.png`）；同服务暖机复跑输出同样逐位一致（`z32_ib3_1080_bf16_8step_warm.png`） |

## 4. 性能验收

### 4.1 独立 1080P VAE decode（135×240 latent，BF16/FP16 存储）

| 阶段 | WALL (s) | 变化 |
|---|---:|---|
| 优化前基线（`_z32_op_breakdown.log`） | 64.736 | — |
| Conv 选桶 + 静态 feed + 标量 affine + GN 收口（`_z32_op_scalar2.log`） | 56.316 | −8.42 s |
| 导出分段 outputs 修复后（`_z32_op_outfix.log`） | 53.041 | −3.28 s |
| 最终（加 GN `sum(dtype=float64)`/`aminmax`，`artifacts/_z32_compare_saved.log`） | **50.468** | 相对基线 **−14.27 s / −22.0%，1.28×** |

### 4.2 真实 ComfyUI 端到端（BF16 + Hyper-SDXL LoRA@0.8、euler_ancestral/normal/cfg1.8、seed 20261214、`zero_hybrid_stop_after=input_blocks.3`）

配置 `artifacts/_npux_config_z32_bf16.json`（与 Z31 相同，仅 log 指向 `_z32_plugin.log`）；日志 `artifacts/_z32_plugin.log`、`_z32_1080_8step_api.log`、`_z32_1080_2step_api.log`、`_z32_1080_8step_warm_api.log`。

- **冷启动 1080×1920 8 步**：API wall **384.85 s**；模型加载/CLIP 约 64 s（含 prestartup 6.5 s）、首步 UNet 建图+预排版+采样 142.52 s、后续 7 步 13.58–14.13 s、采样合计 240.10 s；VAE 导出 3.5 s + 绑定 0.10 s + 首次 decode **77.22 s**（含首次内核加载/初始化约 16 s），`coverage=1.0`、`compile_calls=0`、`kernels=0`。输出 PNG 2,665,500 B，与 Z31 8 步图逐位一致。
- **暖机 1080×1920 2 步**：API wall **89.05 s**（采样 13.27+13.58=26.85 s，VAE decode **61.24 s**）。
- **暖机 1080×1920 8 步**：采样 8 步 wall 13.40/13.77/14.00/14.02/13.98/13.93/13.98/13.92 s，合计 **111.00 s**（均值 13.88 s/步；NPUprefix 2.34–2.47 s、GPUneg 6.67–7.05 s、GPUsuffix 6.72–6.99 s）；VAE decode **60.32 s**；API wall **172.25 s**。
- 对比 Z31 同一暖机 1080 8 步 API wall 279.41 s：**−107.16 s / −38.4%，1.62×**；其中 VAE 段从约 164 s 降到 60.32 s（**−104 s / −63.4%，约 2.7×**）。剩余 wall 基本等于 8 步采样 ~111 s + VAE ~60 s + 保存 ~1 s。

> 说明：插件稳态 VAE decode 60.32 s 比独立进程暖机 50.47 s 多约 9.8 s，与 Z18 记录的 ComfyUI 进程内 host 分配/CPU 调度压力一致；首次 decode 77.22 s 的额外 ~16 s 为首次加载内核/运行时初始化，后续同一 runner 复跑即回到 60–61 s。

## 5. 验收清单

- [x] `npux/zero_runtime.py`：Conv tile `conv_ms` 选桶 + copy 代价、`w/b` 静态 feed、标量 affine+SiLU 6 档快路径、GN 跨组免拷/fp64 求和/`aminmax`、Resize torch 快路径。
- [x] `bench/build_zero_kernels.py`：新增 7 个 `affine_silu_scalar` 内核定义与注册（manifest 503 内核）；新增 `bench/calibrate_conv_costs.py` 标定 78 个 Conv 内核写 `conv_ms`。
- [x] `npux/frontend/torch_export.py`：分段输出按 absorbed `max.dim` 递归 `_escapes` 判定修复 VAE 32 个虚假 QK bmm 输出；`tests/test_xpu_x29_moe_sparse.py` MoE 用例回归通过。
- [x] 数值：135×240 标量路径 bit-exact、GN 收口后与改动前 bit-exact、插件 1080 8 步输出与 Z31 像素逐位一致。
- [x] 性能：独立 1080 VAE decode 64.736→50.468 s；真实插件暖机 1080 8 步 API wall 279.41→172.25 s（−38.4%），VAE 约 164→60.32 s。
- [x] 专项回归：`tests/test_zero_runtime.py`、`test_z6_zero_unet.py`、`test_torch_export_poc.py`、`test_zero_coverage_gate.py` 合计 **107 passed**（27.33 s，`artifacts/_z32_pytest_target.log`）。
- [x] `bench/coverage_gate.py --quick` PASS（10 模型 / 9 全 NPU / 唯一动态边界）；`--full` PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598=100%、IR 10381/10381=100%、R_exec 51/51、`compile_calls==0` 51/51、`vcl_loaded==False` 51/51，唯一 `t2_dynamic_nonzero` dynamic_output；通过模型最小 cos **0.99998850**、最大 maxabs **0.021967**，串行 74.5 s、最慢单模型 efficientnet_b0 9.965 s、峰值 1543.0 MB；`artifacts/_z32_gate_quick.log`、`_z32_gate_full.log/.json`、`docs/zero_coverage_matrix.md` 已刷新）。
- [x] 全量 `pytest tests` 与 `bench/selfcheck.py --full`：全量收集 **1173 项**（1172 passed / 1 skipped / 0 failed，由 `selfcheck.py --full` 的「单测」步骤执行，exit=0、936.7 s，`artifacts/_z32_collect.log`、`artifacts/_z32_selfcheck_full.log`）；`bench/selfcheck.py --full` **ALL GREEN 3 项 950.0 s**（单测 936.7 s / torch.export 桥接 PoC 9.8 s / IR→VCL→NPU 最小闭环 3.5 s，均 exit=0，`bench/selfcheck.json` 已刷新）。
- [x] D 运行副本：`npux_npu_vae.py` 已同步并新增 direct decode 计时日志（E/D SHA256 `6E0D70B9479E1DFDDC50FD6F9940826669962EE06403C1E4F74C031EBA9B2679`）；D 正式 `npux_config.json` 未改（SHA256 `186EC8FFD7B1C23BCB395FACF75B69CBA1CFE95354AA9707D4E6CD5A4063384A`）；测试后已停 ComfyUI，8188 无监听。
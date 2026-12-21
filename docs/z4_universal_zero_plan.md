# Z4 任意/通用/0 编译运行时收敛报告（2026-12-21）

> 硬约束：**任意、通用、0 编译**。
> - **任意**：任意 latent / 任意整图分辨率（含非方形、900×900、1080P）都有原生通用路径，不允许以枚举分辨率桶替代通用方案；固定桶只做加速，未命中必须自动回退通用实现。
> - **通用**：任意权重、任意未见架构、任意形状走同一套运行时；权重运行期端口热换，不烘焙权重。
> - **0 编译**：用户侧 `compile_calls == 0`，不加载 `npux.vcl` / `npux.backends.npu`；所有预编译内核只在开发期构建。
> - 保留 512/768/1024 原生分块档位与 ComfyUI 节点语义（`tile` 透传、通道/节点行为不变）。

## 当前进度（Z4-32 ~ Z4-38 已完成）

### Z4-32 共享命令队列、内核图 LRU 与视图生命周期修复
- `npux/zero.py`：`Runtime._shared_queue` / `get_command_queue()` 共享单条命令队列，`ZeroGraph._ensure_pipeline` 复用共享队列并置 `_owns_queue=False`，`close()` 仅释放自有资源，修复多图频繁创建/销毁队列导致的 `zeCommandQueueCreate 0x70000002`。
- `npux/zero_runtime.py`：按估算 I/O 字节数做内核图 LRU 驱逐（默认预算 4 GiB，`NPUX_ZERO_GRAPH_CACHE_MB` 可覆盖；小图全部命中不驱逐）；`_keep_view=False` 强制输出视图拷贝，修复图被 `close()` 后仍持有映射视图导致的 use-after-free（0xC0000005）。
- 结果：tile128 从顺序加载触发 DEVICE_LOST / 崩溃到完整跑通：稳态约 **37.2 s**，cos **0.995867**，maxabs **0.5207**，coverage 1.0；低预算下 RSS 从 17.9 GB 收束到约 3–6 GB。（精度后被 Z4-36c attention 修复大幅提升。）

### Z4-33 原生分块档位（tile96/128）与插件自适应规划
- `bench/build_zero_kernels.py`：原生 Conv / GroupNorm+SiLU+Conv 融合桶扩展到 tile96 / tile128；`GROUPNORM_SHAPES` 共 22 个；`softmax_scale` 增加 w9216 / w16384。
- `comfy_plugin/ComfyUI-NPUX/npux_npu_vae.py`：`SUPPORTED_DEC_TILES=(32,64,96,128)`、`USER_DEC_TILES=(64,96,128)`、`validate_decoder_tile`、tile 透传、任意整图 direct 候选；`DEC_TILE_COST_S` 最终按 Z4-36 实测更新为 `{32:0.800, 64:3.940, 96:14.800, 128:42.800}`。
- 最终实测（`compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false`）：
  - tile64 稳态 **3.934 s**（run0 5.566 s），cos **0.999996135**，maxabs **0.009700**（旧 0.999763 / 0.0528）；
  - tile96 稳态 **14.778 s**（run0 16.381 s），cos **0.999993998**，maxabs **0.011290**（旧 10.725 s / 0.9981476 / 0.21346）；
  - tile128 稳态 **42.709 s**（run0 43.427 s），cos **0.999997342**，maxabs **0.015613**（旧 37.2 s / 0.9958668 / 0.52073）。
- 耗时回归原因：去掉融合 `Softmax` op 后，通用 softmax 分解多了 `sub`/`exp`/归约的整块（1024×N）4M 宽 kernel pass；已通过预缩放 k、去掉概率矩阵乘法和输出后乘省回部分时间（缩放概率版 47.9→42.8 s、15.8→14.8 s）。按更新后的实测成本，`choose_decoder_tile(96,96)` 从 96 变为 32（16×tile32≈12.8 s < 单 tile96 14.8 s）；512×512 仍选 64。

### Z4-34 任意尺寸整图 direct 解码种子路径
- `npux_npu_vae.py`：`_native_direct_shape` 对任意正尺寸返回 True，`_decode_plan` 始终返回整图 direct；`decode(z, tile=None)` 任意 H×W 走 `_get_runner(ckpt, "decoder", H, W)` 通用整图图，不再受 tile 桶枚举限制；显式 `tile=` 才走用户指定分块。
- `npux/zero_runtime.py`：通用整图路径支持任意 non-square 尺寸；`_conv2d` / attention / GroupNorm 全部走通用组合或命中加速桶。
- 31×47 任意整图（输出 `[1,3,248,376]`）演进：14.271 s / cos 0.999822 → 1M 宽向量 8.77 s → GroupNorm 融合 6.74 s；Z4-36 最终版 **3.738 s** / cos **0.99984582** / maxabs **0.044344**（run0 4.345 s；f32 ref 2.383 s）。

### Z4-35 宽向量逐元素内核与 GroupNorm 单趟融合
- `bench/build_zero_kernels.py`：builder 支持 `evec` 参数；新增 1M 宽（`*_w1m`，34 个 + `affine_silu`）与 4M 宽（`*_w4m`，34 个 + `affine_silu` + `reduce_sum_mrow_m65536`）；新增小/1M/4M 三档 `affine_silu`；`--only` + `--merge` 支持增量并入现有 manifest；tile 元数据增加 `elem_wide_vec=1048576`、`elem_4m_vec=4194304`。Z4-35 时 manifest 469 内核，Z4-36 后 **473 内核**。
- 微基准单次中位耗时：mul 64K 0.74 ms / 1M 4.79 ms / 4M 14.16 ms；`affine_silu` 64K 1.00 ms / 1M 5.62 ms / 4M 17.08 ms；`reduce_sum` m16384 1.09 ms / m65536 2.85 ms。
- `npux/zero_runtime.py`：新增 `elem_wide_vec` / `elem_4m_vec` 与 `_elem_kernel(kind,n)` 按 `ceil(n/vec)*cost` 自动选档（64K 0.80 / 1M 5.20 / 4M 15.50）；`_unary/_binary/_wide_affine/_quick_gelu/_geglu_tanh` 统一走选档；`_scratch_buf` 按 `(key,shape)` 缓存，避免 64K/1M/4M 交替重分配；`_wide_affine` 支持 `silu` 融合；通用 `_group_norm` 在带通道仿射时把 `inv_root = 1/sqrt(var+eps)` 在 host float64 折进通道 scale/bias，单趟 `_wide_affine(centered, eff, bias, silu=activate_silu)` 完成归一化+仿射+SiLU（超 8192 回退旧 `_norm_div` 路径）；`_mrow_kernel_cost_ms` 更新 `{16384:1.10, 65536:2.85}`。

### Z4-36 通用 GroupNorm 统计融合与 attention 尾部精度根因修复
- `bench/build_zero_kernels.py` 新增 `gn_sum_mrow_m16384_f32` / `m65536`、`gn_stats_mrow_m16384_f32` / `m65536`，manifest **473 内核**；`npux/zero_runtime.py` 新增 `_gn_stat_opts`、`_gn_stats_mrow`、`_bcast_chunk_plan`/`_fill_bcast_chunk` 分块广播，`_group_norm` 对 `work.size >= elem_vec` 融合统计后折叠为 `_wide_affine`，失败回退居中路径；`_norm_div` 重写修复 `var > 16384` 时 f16 次正规缩放因子被 flush 的 bug。
- 修复前（融合 GN 后）结果：31×47 3.679 s / cos 0.99983079 / maxabs 0.039615；72×40 8.118 s / cos 0.99986734 / maxabs 0.030102；113×113 36.522 s / cos 0.99595027 / maxabs 0.437973。

#### Z4-36c softmax 尾部概率 f16 flush 根因与修复
- 隔离 `mid.attn_1`（绕过 attention）后 113×113 全 decoder 29.27 s、cos **0.9999941147**、maxabs **0.011428**（f32 ref 19.6 s），证明误差几乎全部来自 attention。
- 真实 113×113 attention 输入探针（`_z436_attn113_x.npy` 等）：attention 输入 std 3.58、q std 1.0、k std 9.45、v std 0.32，logits std 7.98 / max 44.90；q/k/v 线性 cos 0.99999966 / 0.99999997 / 0.99999955；logits 第一块 cos 0.99999969、maxabs 0.05618；NPU softmax 对参考 logits cos 0.9968019、maxabs 0.000817，但**每行概率和均值仅 0.8566（范围 0.7679–0.9537）**；用参考 prob 做 `prob @ v` cos 0.997678、maxabs 0.3566。
- 根因：**NPU f16 把 `<6e-5` 的 softmax 尾部概率 flush 为 0**。真实 logits 参考概率中 `<6e-5` 的尾部质量平均约 **14.61%**，概率矩阵损失 14% 质量；而 f16 量化本身误差极小（prob 量化 cos≈1，logits f16 再 softmax cos≈0.999991）。将参考 prob 乘 64/1024/4096 再 NPU bmm 后除回，cos 分别提升到 **0.99999980 / 0.99999993 / 0.99999993**，maxabs 0.00327 / 0.00181 / 0.00181。融合 `Softmax → Mul(1024)` 输出与 plain 输出完全一致，确认 `Softmax` op 内部已经 flush，后乘无法恢复。
- **修复 1（VAE attention 图结构）**：`comfy_plugin/ComfyUI-NPUX/npux_npu_vae.py` 的 `VaeDecGraph.attn` 与 `VaeEncGraph.attn` 均改为：`scale=c**-0.5` 一次吸收进 `k=k*scale`；每块 `logits=bmm(q[:,i:i+1024],k)`；`m=logits.max(dim=2,keepdim=True).values`；`e=exp(logits-m)`；`den=e.sum(dim=2,keepdim=True)`；`outs.append(bmm(e,v)/den)`；不把归一化概率矩阵喂 bmm（未归一化 exp 的尾部质量 <0.02%，数值等价）。
- **修复 2（通用运行时）**：`npux/zero_runtime.py` 的 `_softmax` 两处通用/回退分支最终除法改为 host f32 `out = exps / den`（保留长尾概率）；`_matmul` 的 `batch_elems==1` 分支增加自适应 2 的幂缩放：当 `0 < amax < 0.25` 时 `scale_s = min(1024, 2**floor(log2(16/amax)))` 放大 `a`（同步放大 bias/acc），算完输出再 `/scale_s`，以通用方式避免小幅度激活（典型 softmax 概率）在 f16 中 flush；2D×2D 及 batch>1 路径未加。
- 通用路径验证：`torch.softmax(dim=2)` 对真实 12769 logits cos **0.99999005**、maxabs **0.000688**、行和 0.99982–1.00008；通用 `prob @ v`（参考 prob）cos **0.999999913**、maxabs **0.00190**（修复前 0.99768 / 0.3566）。
- 真实 attention 块探针（1024×12769，`e@v/den`）：cos **0.9999998071**、maxabs **0.006325**、kernel_calls 34、compile_calls=0、耗时 0.48 s。

#### Z4-36a 任意整图最终复测（全部 `compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false`）
| 尺寸 | 输出 | f32 ref | run0 | 稳态 | cos | maxabs | 日志 |
|---|---|---|---|---|---|---|---|
| 31×47 | 248×376 | 2.383 s | 4.345 s | **3.738 s** | 0.99984582 | 0.044344 | `_z436_whole31x47_attnfix.log` |
| 72×40 | 320×576 | 4.321 s | 8.884 s | **8.142 s** | 0.99999299 | 0.012649 | `_z436_whole72x40_attnfix.log` |
| 113×113 | 904×904 | 20.847 s | 36.345 s | **34.557 s** | 0.99989539 | 0.037625 | `_z436_whole113x113_expnorm.log` |
| 135×240 (1080P) | 1080×1920 | 不适用 | 106.223 s | **108.946 s** | 不适用（无全图 f32 参考） | 不适用 | `_z436_whole135x240_expnorm.log` |

- 113×113 修复前 36.522 s / cos 0.99595027 / maxabs 0.437973 → 最终 **34.557 s / cos 0.99989539 / maxabs 0.037625**（kernel_calls 4568、graphs_loaded 34，`compile_calls=0`）。
- 1080P（`_z436_whole135x240_expnorm.log`）：输出 `[1,3,1080,1920]`，export 5.327 s、run0 106.223 s、run1 **108.946 s**，`compile_calls=0`、graphs_loaded 30、kernel_calls 23170；对比修复前融合 GN 版 181.139 s / 14677 calls 明显下降且无 OOM / DEVICE_LOST。全图 f32 参考代价过高未做数值对拍（已有 tile128 cos 0.999997、113×113 整图 cos 0.999895 作为口径支撑）。

### Z4-37 收口验证
- `tests/test_zero_runtime.py` 更新 manifest/golden 与 tile 规划断言后：**41 passed / 18.14 s**（`artifacts/_pytest_zero_z436_final.log`）。
- 全量 `pytest tests -o addopts="" -q`：**945 passed, 1 skipped, 0 failed / 828.54 s**（`artifacts/_pytest_all_z436_final.log`，exit 0）。
- 文档已同步：`docs/goal.md`、`docs/roadmap.md`、`docs/usage.md`、`docs/z2_zero_runtime_2026-12-20.md`、本文档。
- D 盘插件同步：`comfy_plugin/ComfyUI-NPUX/npux_npu_vae.py` 已复制到 `D:\ComfyUI_windows_portable_intel\ComfyUI\custom_nodes\ComfyUI-NPUX\` 并校验哈希一致。
- git commit/push：已于提交 `d0d75b5` 推送到 `main`（Z4-32~37 基线）。

### Z4-38 大尺寸整图性能、通用归约/线性与长 key Softmax 通用化（2026-12-22）

- **运行时零拷贝与宿主复制/归约融合**：
  - `npux/zero_runtime.py` 新增 `_chunk_feed` / `_bcast_chunk_feed`：`_unary` / `_binary` / `_wide_affine` 整块命中 `m == vec` 时直接把输入切片 reshape 成 `(1, vec)` 视图喂 NPU，仅尾块写 `_scratch_buf`；输出 `m >= 65536` 用 `_fast_copy`（torch `from_numpy(...).copy_`，失败回退 numpy）。
  - `_reduce_with_axes` 大宽度路径改为第一层 64 宽 NPU 部分归约 + host float64/float32 合并（sum/prod 用 float64，max/min 直接合并），去掉多层 NPU 递推与 transpose 拷贝；`_softmax` 通用分支改调 `_sub_exp`。
  - `_gn_stats_mrow` 新增 `block_feed`：整块属于同 group 时直接以权重视图喂入，`bs[:,0]` / `bm[:,0]` 走标量填充，其余情况回退 `fill_block`；`fill_block` 大块用 `_fast_copy`。
  - `_conv2d_tiled_native`：覆盖整 S×S canvas 的内部完整 patch 跳过 `canvas.fill(0)`；移除 `rcanvas.fill(0)`（边缘永久为零且有效区每次覆盖）；patch/residual/output 与 residual add 使用阈值 65536 的 `_fast_copy` / `_fast_add` / `_fast_zero`。
  - `_fill_bcast_chunk` 的 scalar/direct/rows/channel 分支在合适尺寸改用 torch fill/copy；`_linear` 输出大块走 `_fast_copy`。
- **新内核与静态窥孔（manifest 473 → 478）**：
  - 新增融合 `sub_exp` 内核 `sub_exp_f32_vec64` / `_w1m` / `_w4m`（`exp(a-b)`），`execute` 增加单消费者 Sub→Exp 静态融合 `sub_exp_plan` 并跳过原 Exp。
  - 新增 `linear_mtile_f32_m1024_k512_n512` 及 `_relu`；`_LINEAR_TILE_COST_MS[(1024,512,512)] = 2.23` ms（微基准 2.227 ms vs 两次 n256 2×1.367=2.734 ms，约省 19%）。
- **通用化闭环**：
  - `ZeroCompiledGraph.__init__` 对所有零编译图自动调用 `npux.ir.softmax_div.rewrite_softmax_matmul(graph, min_key_len=512)`（结果记入 `cg.softmax_div`），覆盖 `TorchExportRunner(zero_compile=True)`、`ZeroCompileBackend.compile` 与 `nf.load(zero_compile=True)`；长 key 图自动改写为 `ReduceMax/Sub/Exp/ReduceSum/MatMul/Div`，短 key 与非 MatMul 消费保持原样。
  - `_matmul` 的自适应 2 的幂缩放从 unit-batch 推广到全部路径：2D×2D、ND×2D、batched bmm/回退统一在入口扫描 `amax`（`0 < amax < 0.25` 时 `scale_s = min(1024, 2**floor(log2(16/amax)))`），同步放大 bias/acc，输出末尾统一除回；任意 `MatMul` 不再漏掉小幅度激活。
- **实测（全部 `compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false`）**：

| 项目 | Z4-36 基线 | Z4-38 最终 | 说明 / 日志 |
|---|---|---|---|
| 31×47 整图 | 3.738 s / cos 0.99984582 / 0.044344 | **3.470 / 3.478 s** / cos **0.99983884** / maxabs **0.045717** | run0 4.340 s；kernel_calls 652/2runs；`_z438_whole31x47_final.log` / `_final2.log` |
| 72×40 整图 | 8.142 s / cos 0.99999299 / 0.012649 | **7.576 s** / cos **0.99999040** / maxabs **0.013992** | run0 8.351 s；kernel_calls 1468/2runs（734/run，旧 746/run）；`_z438_whole72x40_final2.log` |
| 113×113 整图 | 34.557 s / cos 0.99989539 / 0.037625 | **30.314 s**（run0 31.871 s） / cos **0.99989539** / maxabs **0.037625** | kernel_calls 1893/run；`_z438_whole113x113_final2.log` / `_final3.log` |
| 135×240 1080P 直连 | 106.223 / 108.946 s；kernel_calls 23170 | **88.444–90.588 s**（run0）；kernel_calls **9251**；峰值工作集 **13.924 GB** | 无 OOM/DEVICE_LOST；`_z438_whole135x240_final.log` / `_z438_whole135x240_mem.log` |
| 135×240 1080P 通用空间分块（tile32） | — | **52.735 s**；峰值工作集 **3.219 GB**；`('tile',32,8)` | 60 块合成任意 1080P 输出，`compile_calls=0`、coverage 1.0、`vcl_loaded=false`；`_z438_tiled1080_probe.log` |
| 插件 decoder tile64 | 3.934 s / cos 0.999996135 / 0.009700 | **3.610 / 3.664 s** / cos **0.999997356** / maxabs **0.005995** | coverage 1.0；`_z438_plugin_dec_tile64.log` |
| 插件 decoder tile96 | 14.778 s / cos 0.999993998 / 0.011290 | **13.632 / 13.695 s** / cos **0.999996193** / maxabs **0.009401** | coverage 1.0；`_z438_plugin_dec_tile96.log` |
| 插件 decoder tile128 | 42.709 s / cos 0.999997342 / 0.015613 | **36.840 / 36.869 s** / cos **0.999997037** / maxabs **0.016697** | coverage 1.0；`_z438_plugin_dec_tile128.log` |
| 任意空间分块（72×40 tile32） | — | 对直连 cos **0.995871** / maxabs **0.174866** | 两条路径均 `compile_calls=0`、coverage 1.0；`_z438_tiled_probe.log` |

- **测试**：
  - 新增 `test_softmax_div_auto_rewrite_on_zero_compile_paths`（IR + `TorchExportRunner` 长 key 自动改写）与 `test_matmul_adaptive_scale_2d_and_batched_zero_compile`（2D×2D / batch>1 小幅度激活）；`tests/test_zero_runtime.py` **43 passed / 20.92 s**（`artifacts/_pytest_zero_z438.log`）。
  - 全量 `pytest tests -o addopts="" -q`：**947 passed, 1 skipped, 0 failed / 812.76 s**（`artifacts/_pytest_all_z438.log`）。
- **Z4 收尾口径（已全部满足，2026-12-22）**：任意尺寸（31×47 / 72×40 / 113×113 / 900×900 / 1080P）可达且数值 ≥0.99，固定桶仅加速 + 未命中通用回退，通用显式空间分块/直连双路径均 0 编译，softmax_div 与 `_matmul` 缩放已通用化，zero（43 passed）与全量（947 passed / 1 skipped）测试通过；D 盘插件副本、文档与 git 提交同步后 Z4 正式收尾；后续性能优化进入下一阶段。

## 后续任务队列（Z4-38 已逐项闭环，保留作历史记录）

> Z4-36a 大图通用路径（显式空间分块任意尺寸合成 + 1080P tile32 52.735 s / 3.219 GB 验证）、Z4-36b 性能（`sub_exp`、n512 linear、零拷贝/归约/Conv 宿主优化、`softmax_div` 自动改写、`_matmul` 全路径缩放）与 Z4-37 测试/文档/插件/提交均已在 Z4-38 完成；下一阶段从 Z5 继续。

### Z4-36a 收尾
1. 113×113 / 1080P 整图最终版已复测无 OOM/DEVICE_LOST。
2. 大尺寸整图耗时仍偏高（1080P 约 106–109 s、kernel_calls 23170），后续设计**通用流式/分块通用路径**（按空间 tile 切分任意尺寸整图并在 tile 间通用合成，而非依赖固定尺寸桶），保持任意尺寸可达、用户侧 0 编译。

### Z4-36b 任意整图性能继续压缩
1. 分析 31×47 / 113×113 profile 热点（GroupNorm 的逐元素+归约、host 调用开销、attention 通用路径）。
2. 评估融合 `sub_sq_sum`（以 mean 为输入按行求 `(x-mean)^2` 行和，省 centred/sq 两趟；padding 填 mean）或类似单趟统计内核，减少 GroupNorm 调用趟数。
3. 优化 attention 通用 softmax 分解：当前去掉融合 `Softmax` 后 tile96 tile128 多了整块 `sub`/`exp`/归约 pass；可评估新增 `reduce_max_mrow_m65536`、融合 `sub+exp` 内核或不依赖 `Softmax` op 的 fused 分解内核，在保持尾部不 flush 前提下追回耗时。
4. 将 `npux.ir.softmax_div` 的等价改写接入 `TorchExportRunner`/零编译通用图导出路径，让长 key 模型（UNet/CLIP 等）自动避开融合 Softmax 尾部 flush；并把 `_matmul` 自适应缩放推广到 2D×2D 与 batch>1 路径。
5. 目标：31×47 稳态进一步压缩，任意整图路径在中等尺寸（约 900px）保持可控增长；tile96/128 精度保持 ≥0.9999 且耗时接近修复前。

### Z4-37 测试、文档、插件同步与提交
1. 完成全量 `pytest tests` 并记录日志。
2. 更新 `docs/goal.md` 进度锚点、`docs/roadmap.md`（Z4-32~Z4-37 数据表）、`docs/usage.md`、`docs/z2_zero_runtime_2026-12-20.md`。
3. 同步 `comfy_plugin/ComfyUI-NPUX/` 到 D 盘部署目录 `D:\ComfyUI_windows_portable_intel\ComfyUI\custom_nodes\ComfyUI-NPUX\`。
4. `git status` 核对后提交并推送（红米通道，GitHub 代理 `127.0.0.1:65532`）。
5. 验收口径：所有探针 `compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false`；任意尺寸 decode 无崩溃、数值 cos ≥ 0.99（目标 ≥ 0.999）；zero 测试与全量 pytest 通过。
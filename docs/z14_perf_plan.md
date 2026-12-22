# Z14 计划：Graph feed 静态跳过与线性层 / Conv host 再压缩

> 范围：严格围绕「任意、通用、0 编译」；不新增预编译内核（manifest 保持 496）、不新增分辨率/固定宽度枚举桶；所有快路径保留 numpy 通用回退。全部基准 `compile_calls=0`、`vcl_loaded=false`。

## 1. 入口与基线

- 基线：Z13（`67d47a7`）+ BF16 语义（`7538e51`）。
  - 1080×1920 f16：纯前向 **92.1972 s**（`_z13g_bench1080.json`，run 163.9479 / build 65.6289 / prelayout 6.1218），cos 0.9999998976、maxabs 0.0030298，31444 calls/run。
  - 128×128 f16：稳态 **39.4337 s**（`_z13g_bench128.json`，run [107.7035, 39.4337] / build 61.9225 / prelayout 5.6662），cos 0.9999998934、maxabs 0.0027103，16409 calls/run。
- Z13 后 128 cProfile 热点：`Graph.run` tottime 22.882 s、`torch.copy_` 32573 calls 8.446 s、`numpy.ascontiguousarray` 1.447 s（其中 conv im2col 只读视图 180 calls 占 1.442 s）、`_fast_copy` 16373 calls 2.754 s、`_linear` cum 22.984 s。

## 2. 实现

### 2.1 Graph feed 静态跳过与失效修复（`npux/zero.py`）

- `Graph.run(feeds, ..., static_feeds=None, feed_session=None)`：仅对 `_static` 声明的端口启用静态缓存，按源签名 `(data_ptr, shape, strides, dtype.str, nbytes)` 命中则跳过 host→USM 拷贝，并保留源数组引用避免地址复用误命中。
- 缓存按 `feed_session` 隔离（`ZeroCompileRuntime.execute` 每次新建会话），跨 execute 必重拷；非静态 feed 写入同端口时立即 `_static_feed_cache.pop(name, None)`，修复本轮定位到的“静态端口被非静态尾块/残差覆盖后误跳过拷贝”导致 64 诊断 cos 0.935 / maxabs 1.065 的正确性 bug。
- 仅整块直切视图（w/b 广播视图/只读零缓冲/x 整行整 K 视图）可标静态；`lin_wt/lin_acc/lin_xt` 等可变 scratch 永不标静态。

### 2.2 多 K-tile 图槽位与自适应 x/w 复用（`npux/zero_runtime.py`）

- `_kernel_graph(kind, slot=0)` / `_call(..., _slot=ki)`：按 K-tile 开图槽（槽位数=K tile 数，不随 N 展开）；`_loaded_kinds` 保持 `graphs_loaded` 只计唯一内核 kind 数；`_evict_graph` 支持 tuple key。
- 单 K 分支：n0 外层、r0 内层，固定列块权重/偏置源地址不变，静态 feed 跳过重复拷贝；标量 bias 使用零拷贝广播视图。
- 多 K 分支：按预计静态复用字节自动选遍历序：
  - 权重复用：`n0` 外层、`r0` 内层，静态跳过重复 w；
  - 激活复用：`r0` 外层、`n0` 内层，静态跳过重复 x（整行满 tile 才可静态）。
  - 判据：`w_gain = (nr-1)*nn_full*nk_full*nt`，`x_gain = full_r*(nn-1)*nk_full*mt`，`x_gain > w_gain` 且 `full_r>0, nn>1` 时选激活复用；否则权重复用。尾部行/列/K 走 scratch 并清缓存。
- 图槽总字节：128 为 920.8 MiB、1080 为 929.8 MiB，均 <4 GiB 预算，`graphs_evicted=0`。

### 2.3 多 K 部分和 USM 外部绑定接力（`npux/zero.py` + `zero_runtime.py`）

- `Graph.output_pointer()` 暴露输出张量 USM 基址；多 K 链中槽位 `ki>0` 加载时 `Runtime.load(blob, bindings={"b": prev_output_ptr})`，将 b 输入直接绑定到上一 K 槽位输出 USM 指针，部分和留在片上/主机 USM 直接接力，不再从 host feed 拷贝。
- `_call(..., _no_b=True, _b_prev=prev_key)` 跳过 b feed；尾 K 若融合 ReLU，`relu_kernel` 槽位绑定到前一个 `use_kernel` 槽位输出。
- `_graph_dep/_graph_pinned` 记录依赖并钉住前驱图，LRU 驱逐跳过被依赖图，避免绑定指针悬空；`close()` 清理依赖表。
- 效果（128 cProfile，新 helper + 链式绑定）：`torch.copy_` 32573→28936 calls（−3637）、8.446→6.031 s；`Graph.run` tottime 22.882→21.993 s；`_linear` cum 22.984→20.336 s；profile exec 45.260→41.317 s（含下述 helper 修复）。

### 2.4 host helper 收口与回归修复

- `_TORCH_MOD/_torch_mod()` 缓存 torch 懒加载；`_np_to_torch` 对可写广播/只读视图用浅视图解除只读避免 warnings 上下文。
- 修复 Z14 初版 helper 回归：对 `sliding_window_view` 转置等底层只读视图，`setflags(write=True)` 失败曾直接返回 None，使 Conv im2col `_fast_ascontiguous` 全部退回 numpy（180 calls / 1.442 s）；改为带 warnings 抑制的 `torch.from_numpy` 回退，恢复 torch 并行 contiguous（8.86 MB 视图 0.27 ms vs numpy 2.0 ms）。普通只读广播视图仍走零告警浅视图路径。
- `_matmul` bmm 的 `bx/bw` 改 `_scratch_buf` 复用并清尾部行列；`out2_t` 复用 `torch.empty`；`y_t` 用可写浅视图。
- `_fast_copy/_fast_add2/_fast_ascontiguous/Graph.run feed` 阈值实测 512–768 KB torch 反而慢于 numpy，保持 **1 MiB**；保留 torch 模块缓存与去 warnings 优化。
- `_conv2d` 合并 NHWC im2col 对高通道小空间更慢，已还原 HEAD 原两步路径（本轮 diff 中 conv 无改动）。

## 3. 验证与基准

### 3.1 正确性

- 专项：`pytest tests/test_z6_zero_unet.py tests/test_zero_runtime.py -o addopts="" -q` → **83 passed / 1 warning / 26.10 s**（`artifacts/_z14_pytest_special4.log`）。
- 扩展 `test_z14_static_feed_skip_and_single_k_linear_reorder`：覆盖单 K 静态跳过与跨会话失效、标量 bias、多 K 图槽正确性、同会话静态 w → 非静态尾 N 覆盖 → 旧静态 w 回归、多 K 外部绑定链 + 不同 bias/ReLU 重调用、x 端口激活复用缓存断言。
- 全量：`pytest tests` 见 `artifacts/_pytest_all_z14.log`（完成后回填到 goal.md）。

### 3.2 性能（f16，`--no-lora` 与 Z13 同口径；`--attn-chunk-tokens 1024`）

| 口径 | Z13 基线 | Z14 最终 | 变化 |
|---|---|---|---|
| 128×128 稳态纯前向 | 39.4337 s | **38.1635 s** | **−1.2702 s / −3.22%** |
| 128×128 run1 纯前向 | 40.1148 s | 40.2088 s | +0.094 s（plan/首次波动） |
| 128×128 reference | 24.622 s | 25.679 s | +4.3%（同机当前较慢） |
| 128×128 cos / maxabs | 0.9999998934 / 0.0027103 | 0.9999998934 / 0.0027103 | 持平 |
| 128×128 静态跳过（两跑合计） | — | 13538 hits / 27.723 GB | Z14-5 7058 / 9.100 GB |
| 1080×1920 纯前向 | 92.1972 s | 94.1261 s | +1.929 s / +2.09%（详见下） |
| 1080×1920 reference | 55.432 s | 57.415 s | +3.58%（同机当前较慢） |
| 1080×1920 cos / maxabs | 0.9999998976 / 0.0030298 | 0.9999998976 / 0.0030298 | 持平 |
| 1080×1920 静态跳过 | Z14-1 旧单 K 4.57 GB | 11558 hits / 19.587 GB | 新多 K 槽位生效 |

- 128 最终 JSON `artifacts/_z14h_bench128.json`（stage `Z14-8`）：`run_times_s=[107.9987, 38.1635]`，build 62.1411 / prelayout 5.6488；repeat_maxabs=0；peak_wset 9231 MB；graphs 31、evicted 0、graph_bytes 920,804,356；`compile_calls=0`。
- 1080 最终 JSON `artifacts/_z14i_bench1080.json`（stage `Z14-8`）：`run_times_s=[183.2251]`，build 83.2818 / prelayout 5.8172（本次建图阶段较前几跑 64–65 s 明显偏慢，reference 也慢 3.58%，属系统状态波动）；peak_wset 9230 MB；graphs 30、evicted 0、graph_bytes 929,848,324；`compile_calls=0`。
- 结论：128 同机对比净收益明确（−3.22%，主要是激活复用静态跳过在 128 多整行块下每跑跳过约 13.86 GB）；1080 因整行块数少（2040/1024 仅 1 个满行块）静态跳过以 w/b 为主（每跑 19.59 GB），但本次系统偏慢导致绝对时间未体现收益；cProfile 已确认 host 拷贝/调用显著下降，保留实现。未新增任何编译内核或分辨率枚举桶。

## 4. 残留与下一步

- 1080 可在系统负载平稳后复测一次 f16 以降低波动；不阻塞后续。
- 后续主线按 goal.md：① BF16 1080×1920 实测（默认 Hyper-SDXL-8steps LoRA@0.8，FP16 存储 + BF16 语义）；② GPU 对比与 ComfyUI zero 后端真实大图采样验证；③ 继续压 host 热点（剩余 Graph.run 同步/feed、`_geglu_exact`、Conv 转置）。
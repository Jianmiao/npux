# Z11 计划：零编译 SDXL UNet host 拷贝 / 调度热路径压缩（1080×1920 f16 二次优化）

状态：Z11-0~Z11-4 全部完成（2026-12-22）

## 背景与目标

Z10 把 1080×1920 f16 单步从 364.01 s 压到 **241.29 s**、纯前向约 **169.3 s**（kernel_calls 31444）。
Z11 继续围绕「**任意、通用、0 编译**」压纯前向里的 host 侧大头；不新增分辨率/宽度桶，
不改 IR/数值口径，所有拷贝加速保留 numpy / 旧内核回退，用户侧继续 `compile_calls=0`。

目标：1080×1920 f16 纯前向 **169.3 s → ≤ 145 s**（−14% 以上），128×128 f16 稳态同步下降，
cos/maxabs 不劣于 Z10（1080 cos 0.9999998807 / maxabs 0.0028467；128 cos 0.9999998907 / maxabs 0.0033483）。

## Z11-0 二次剖析结果（Z10 后，1080×1920 f16）

产物：`artifacts/_z11_prof1080.prof` / `.json` / `.log` / `_tottime.txt` / `_callers.txt`、
`artifacts/_z11_graph_prof.py` / `.json` / `.log`。

### 1) Graph 阶段（`NPUX_PROFILE=1`，exec 167.415 s，kernel_calls 31444）

| 阶段 | 耗时 s | 说明 |
|---|---:|---|
| feed | **19.213** | host→USM 输入拷贝，linear tile 占 >15 s（k640_n640 6.36 s、k1024_n640 3.27 s、k4096_n64 3.00 s） |
| list | 0.362 | 命令列表准备 |
| submit | 3.248 | 队列提交 |
| sync | **55.692** | NPU 实际执行（线性/注意力/逐元素） |
| output | 0.299 | 输出视图组装 |

### 2) cProfile（exec 168.335 s）

- `Graph.run` tottime **78.168 s** / cum 79.354 s，`_call` 31444 次 cum 80.386 s。
- `_matmul` 1279 次 tottime **25.103 s** / cum **110.461 s**；`_linear` 3990 次 tottime 8.628 s / cum 66.478 s；
  `execute` 80 次 tottime 8.425 s / cum 165.965 s。
- `numpy.ascontiguousarray` 7565 次 **12.200 s**：`_matmul` 内 890 次 **6.422 s**（QK 的 K 转置视图 `(H,64,S)`
  gather 式拷贝），`_conv2d` 57 次 **3.094 s**，`_f32` 4167 次 2.390 s。
- `_matmul` 开头的自适应缩放扫描 `np.max`+`np.min` **8.2 s**；decomp 长 softmax 的 `ex=exp(...)` 行最大值恒为 1，
  永远不会触发 `<0.25` 放大，却每次都被全量扫描。
- `_fast_copy` 10693 次 3.643 s（`_linear` 输出拷贝 7518 次 3.124 s），torch 拷贝在小块/跨步切片上被无条件使用。
- `_host_postdiv_softmax` 200 次 7.995 s：`mul` 2.668 s（每次整张量复制并乘 scale）、`exp_` 1.665、
  `sub_` 1.495、`amax` 1.116、`sum` 1.015；`num/den` 另外整张量分配。
- `_geglu` 70 次 cum 6.524 s：每个宽向量 chunk 把 val/gate 再拷进 scratch（`bv/bg`），输出用 numpy 赋值。
- 按形状 QK bmm：`(1,10,1024,64)x(1,10,64,8160)` 70 次 **20.99 s**、`(1,20,1024,64)x(1,20,64,2040)` 120 次
  18.93 s（含 `_call` sync 仅约 10.8 s，其余为 host `ascontiguousarray` + tile 填充 + 输出拼装）。
  PV 走逐 head `_linear`：L1 k4096_n64 9.50 s / 1600 次、L2 k2048_n64 6.79 s / 2400 次。

### 3) 本机微基准（实际 USM `npux.zero.Tensor` 缓冲与普通 numpy 对照）

- Graph feed 同尺寸写 USM：2.6 MB numpy 0.089 ms (29.3 GB/s) vs torch `copy_` **0.028 ms (93.1 GB/s)**；
  1.6 MB 0.057 vs **0.021 ms**；strided `(640,640)` 0.079 vs **0.020 ms**。
- QK 输出拼装 `(10,1024,8160)` 16 个 N tile：新鲜 dst numpy **0.124 s**、torch **0.041 s**（约 3.0×）；
  复用缓冲 torch 0.014 s。
- 非连续 B `ascontiguousarray` 模拟转置视图：numpy 1.20 GB/s vs torch `.contiguous()` **5.18 GB/s**（约 4.3×）。
- `bw` tile 填充 torch 28.7 GB/s vs numpy 8.3 GB/s；`_fast_copy` 小块（0.65 MB 跨步 dst）numpy 14 µs 反而快于
  torch 30–36 µs，需要按尺寸阈值选路。

## 优化方案

### Z11-1 Graph.run feed 快路径与输入表缓存

- `npux/zero.py::Graph._discover` 缓存 `_input_by_name` / 输入输出信息列表，`run` 不再每次重建 dict。
- `Graph.run` feed：同 dtype 且 `nbytes >= 1 MiB` 的可写源数组走 `torch.from_numpy(dst).copy_(torch.from_numpy(src))`
  （USM 目标缓冲同样零拷贝），小数组/只读/跨 dtype/异常回退原 `dst[...] = src`。
  预计 feed 19.2 s → ~6 s，省 12–13 s。

### Z11-2 `_matmul` host 拷贝与自适应缩放扫描裁剪

- 新增通用 `_fast_ascontiguous(arr)`：非连续且 ≥1 MB 可写数组走 torch `.contiguous().numpy()`，否则 numpy
  `ascontiguousarray`；用于 `_matmul` bmm 的 `ax`/`bwc`、`_matmul`/`_f32`/`_conv2d` 大跨步拷贝。
- bmm tile 循环：`bx`/`bw` 填充与 `out2` 输出拼装统一走 `_fast_copy`（内部按尺寸/连续性阈值决定 torch/numpy），
  大块 QK 输出由 numpy 4.75 GB/s 提到 torch ~24 GB/s，预计省 8–10 s。
- `_matmul` 增加内部开关 `_auto_scale=True`：先算 `amax`，仅当 `amax < 0.25` 才需要继续算 `amin`；
  `decomp_softmax_plan` 调 `_matmul(ex, V, _auto_scale=False)`（`ex=exp(score-max)` 永不需要再放大），
  预计省 ~5–8 s。
- `_host_postdiv_softmax(..., inplace=False)`：当 score 非持久、最后使用点已到且可写连续时原地 `mul_(scale)`
  再 sub/exp/sum，避免整张量复制；`num/den` 用 `np.divide(num, den, out=num)` 原地除回。预计省 ~2 s。
- `_fast_copy` 增加尺寸阈值：小块/小行跨步写回退 numpy，大块走 torch，预计 `_linear` 拷贝少 0.5–1 s。

### Z11-3 GEGLU 直喂与逐元素/Conv 拷贝收口

- `_geglu`：满宽 chunk 直接把连续 `fv/fg` 的 1D 切片 reshape `(1,vec)` 喂 Graph.run（免 scratch 二次拷贝），
  尾块仍填零缓冲；输出大块走 `_fast_copy`。预计省 1–2 s。
- `_conv2d` 的 NCHW/W 大块非连续转换换 `_fast_ascontiguous`（预计省 ~1–2 s）。
- 确认无新增编译内核、manifest 仍 496。

### Z11-4 基准、精度、回归测试、文档提交推送

- 专项 `tests\test_z6_zero_unet.py tests\test_zero_runtime.py`、全量 `pytest tests`；
- 1080×1920 f16 单次（`docs/z11_large1080_f16.json`）与 128×128 f16 两跑（`docs/z11_chunk128_f16.json`）实测，
  对比 Z10 延迟、cos/maxabs、kernel_calls、peak wset，并校验 `compile_calls=0` / `vcl_loaded=false` / `compiler_backend_loaded=false`。
- 文档同步 `docs/goal.md` 进度锚点、`docs/roadmap.md`、本计划结果；Git 提交并走红米代理推送 `main`。

## Z11 实施结果与验收

### 代码改动

- **Z11-1 `npux/zero.py`**：`Graph._discover` 缓存 `_input_args` / `_output_args` / `_input_by_name`，
  `inputs`/`outputs` 属性直接返回缓存列表副本，`run` 不再每次重建输入 dict；新增 `_feed_copy(dst, src)`：
  同 dtype、`src.nbytes >= 1 MiB`、双方可写时走 `torch.from_numpy(dst).copy_(torch.from_numpy(src))`
  直接写 USM host 缓冲，小数组/只读/跨 dtype/异常回退`dst[...] = src`。
- **Z11-2 `npux/zero_runtime.py`**：新增 `_fast_ascontiguous`（≥1 MiB 可写非连续数组 torch `.contiguous()`，
  否则 numpy）；`_fast_copy` 加 1 MiB 阈值（小块回退 numpy，避免小行跨步写 torch 固定开销）；
  `_matmul` 增加内部 `_auto_scale` 开关：先算 `amax`，仅 `amax < 0.25` 才继续扫 `amin`，
  `decomp_softmax_plan` 调 `_matmul(ex, V, _auto_scale=False)`；bmm 分支 `ax`/`bwc` 走 `_fast_ascontiguous`，
  `bx`/`bw` 填充与 `out2` 输出拼装走 `_fast_copy`；`_host_postdiv_softmax(..., inplace=False)` 支持在确认独占
  的可写连续 score 上原地 `mul_(scale)`（独占判定：非 persistent + last_use<=当前 op + C 连续可写），
  `num/den` 改 `np.divide(num, den, out=num)` 原地除回；原地路径带 `mutated` 保护，torch 部分改写后异常直接抛出
  不出错回退重算。
- **Z11-3 `npux/zero_runtime.py`**：`_geglu` 满宽 chunk 直接切连续 `fv/fg` 1D 切片 reshape `(1,vec)` 喂
  Graph.run（免 scratch 拷贝），尾块才填 scratch 并清零补位，输出 ≥64K 走 `_fast_copy`；
  `_conv2d` 的 native/tiled 路径 `x/w/residual` 与 `gn_silu_conv` feed 改 `_fast_ascontiguous`；
  `_f32` 非连续数组改走 `_fast_ascontiguous`。未新增编译内核，manifest 保持 496。

### 基准与精度（全部 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`）

| 口径 | Z10 | Z11 | 变化 |
|---|---:|---:|---:|
| **1080×1920 f16** `run_times_s`（含建图/prelayout） | 241.2928 s | **195.6078 s** | **−18.9%** |
| 1080 纯前向（`run_times_s - build_s - prelayout_s`） | 169.3095 s | **124.4525 s** | **−26.5%** |
| 1080 建图 / 预排版 | 66.3607 / 5.6226 s | 65.5100 / 5.6453 s | 持平 |
| 1080 cos / maxabs | 0.9999998807 / 0.0028467 | **0.9999998807 / 0.0028467** | 一致 |
| 1080 kernel_calls / 峰值 wset / RSS after | 31444 / 9230.5 MB / 6696.1 MB | 31444 / **9230.9 MB** / 6668.2 MB | calls 持平 |
| **128×128 f16** `run_times_s`（累计首跑 / 稳态） | 133.755 / 64.123 s | **120.4551 / 49.4637 s** | 累计 −9.9% / 稳态 **−22.9%** |
| 128 首跑纯前向（扣 build+prelayout） | 64.4969 s | **50.6974 s** | −21.4% |
| 128 建图 / 预排版 | 63.2641 / 5.994 s | 63.3889 / 6.3688 s | 持平 |
| 128 cos / maxabs | 0.9999998907 / 0.0033483 | **0.9999998907 / 0.0033483** | 一致 |
| 128 kernel_calls per run / 峰值 wset / RSS after | 16409 / 9231.5 MB / 6516.8 MB | 16409 / 9232.0 MB / 6411.3 MB | 持平 |

- 1080 参考对拍 57.549 s（`docs/z11_large1080_f16.json`，latent `(1,4,135,240)` → padded `(240,136)`，
  输出 `(1,4,135,240)` finite=True）；128 参考对拍 25.052 s（`docs/z11_chunk128_f16.json`）。
- 微基准落点验证：feed 19.2 s、`_matmul` host 拷贝/扫描、softmax 复制、GEGLU scratch 拷贝合计约 44 s，
  实测纯前向减少 44.86 s，与剖析预期吻合；kernel_calls 未变（仍 31444 / 16409）。

### Z11-4 回归测试与收口

- 专项 `tests\test_z6_zero_unet.py tests\test_zero_runtime.py`：**72 passed / 1 warning / 23.23 s（exit 0）**
  （`artifacts/_pytest_z11_special.log` / `.exit`）；新增
  `test_z11_feed_copy_and_ascontiguous_fastpaths`（大块 feed/非连续 contig 的 torch 快路径与 numpy 回退逐位一致）、
  `test_z11_autoscale_shortcircuit_and_inplace_softmax`（原地算后除 softmax 与参考一致、amax≥0.25 时不再调用
  `np.min`、`_auto_scale=False` bmm 对拍、`compile_calls=0`）。`_host_postdiv_softmax` 的 `mutated` 异常保护补丁落盘后，最终代码复跑专项：**72 passed / 1 warning / 23.19 s（exit 0）**（`artifacts/_pytest_z11_special_final.log` / `.exit`）。
- 全量 `pytest tests`：**976 passed, 1 skipped, 199 warnings in 812.81 s（exit 0）**（`artifacts/_pytest_all_z11.log` / `.exit`）；Z10 基线 974 项收集，Z11 新增 2 条用例后共 977 项收集（976 passed + 1 skipped）。
- 文档同步 `docs/goal.md`、`docs/roadmap.md`，提交并走红米代理推送 `main`。
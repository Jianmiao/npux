# Z12 零编译 SDXL UNet host 拷贝 / Graph feed / host softmax 二次压缩

> 目标：在 Z11 后 1080×1920 f16 纯前向 **124.45 s** 基础上继续压缩 host 侧剩余开销。
> 硬约束不变：**任意、通用、0 编译** —— 不新增分辨率桶/固定宽度桶，用户侧
> `compile_calls=0`、不加载 `npux.vcl` / `npux.backends.npu`；拷贝/缓存快路径全部保留
> numpy 通用回退，任意 shape 行为一致。本轮不新增编译内核，manifest 保持 496。

## Z12-0 轻量剖析（Z11 后）

脚本 `artifacts/_z12_profile.py`，1080×1920 f16 latent padded `(240,136)`、ctx=77、
`attn_chunk_tokens=1024`，单进程两跑：第一跑低开销 Graph 阶段 + 关键函数包装 +
内核 kind 计时；第二跑恢复原函数后做 cProfile。产物 `artifacts/_z12_profile.json`、
`artifacts/_z12_prof1080.prof`、`artifacts/_z12_prof1080_stats.txt`。

### 干净执行与 Graph 阶段

- build+init=141.854 s（含本次磁盘冷页预排版 25.44 s；热页基准口径约 65 s）。
- clean exec=**125.232 s**（与 Z11 归档 124.4525 s 同量级），finite=True。
- Graph 阶段合计 **66.652 s**：
  - **feed 12.903 s**（Graph.run 入口循环 + `_feed_copy`）
  - list 0.353 s / submit 2.809 s / **sync 50.410 s** / output 0.177 s
- 即 host 侧（Graph.run 之外）仍有约 **58.6 s**；其中 NPU 内核累计约 72 s，
  其余是 host 拷贝 / 连续化 / softmax / Python 调度。

### 函数级累计（低开销包装，含子调用）

| 函数 | 累计耗时 | 调用数 | 备注 |
|---|---:|---:|---|
| `_matmul` | 76.922 s | 1279 | 含内部 `_linear` / bmm / 拷贝 |
| `_linear` | 56.922 s | 3990 | 含 NPU 调用 |
| `_conv2d` | 15.202 s | 51 | 含 im2col + `_linear` |
| `_fast_copy` | 11.404 s | 28623 | 其中 torch `copy_` 9.713 s |
| `_fast_ascontiguous` | 6.817 s | 831 | 其中 numpy 回退 6.352 s / 610 次 |
| `_host_postdiv_softmax` | 6.684 s | 200 | mul_1.48 + exp_1.69 + sub_1.43 + amax1.07 + sum1.04 |
| `_layernorm` | 4.548 s | 210 | 含 2.27+1.11 s LN 内核 |
| `_geglu_exact` | 3.935 s | 70 | 含内核 2.72 s |
| `_group_norm` | 3.426 s | 46 | — |
| `_wide_affine` | 1.999 s | 46 | — |
| `_softmax` | 1.505 s | 70 | 短 key 融合 softmax |

### cProfile 关键发现

- 总 124.532 s / 2,820,259 calls（函数调用量低，cProfile 本次开销几乎为零）。
- **torch `copy_` 17.759 s / 60,372 次**：Graph feed `_feed_copy` 48,766 次 **8.046 s**；
  `_fast_copy` 11,606 次 **9.713 s**，其中 `_matmul` bmm 输出 tile 拼装占大头。
- **`numpy.ascontiguousarray` 9.620 s / 3,328 次**：
  - `_fast_ascontiguous` 回退 **6.352 s / 610 次**。根因：`_matmul` 里
    `A = np.broadcast_to(a, target) / B = np.broadcast_to(b, target)` 即使 shape
    已相同也会返回 **只读视图**；`_fast_ascontiguous` 因 `writeable=False` 拒绝
    torch 路径，回退 numpy 慢转置（微基准 20.9 MB 转置：numpy 35.1 ms vs torch 3.0 ms，约 11.7×）。
  - `_conv2d` 3×3 im2col 的 `np.ascontiguousarray(sel.transpose(...))` **2.986 s / 57 次**。
    微基准 3×3 视图连续化：640×60×34 numpy 10.4 ms vs torch 1.5 ms（6.95×）；
    1280×30×17 6.1 vs 0.6 ms（10.16×）；320×120×68 20.2 vs 3.4 ms（5.94×），逐位一致。
- **bmm `out2` 拼装的冷页代价**：`np.empty((10,1024,8160))` 每次新分配 334 MB，
  torch 跨步写 tile 首次触碰页面约 **42–46 ms**；复用同一缓冲（热页）约 **17 ms**。
  70 次 L1 + 若干 L2 调用合计约 8–9 s，与 cProfile `_fast_copy`（`_matmul` 贡献 8.0 s）
  吻合。微基准复用输出缓冲后 334 MB 拼装 43.2 → 16.8 ms（约 2.5×）。
- **host 算后除 softmax**：200 次原地路径共 6.7 s；单次 334 MB L1 shape 全量 5 趟
  (43–49 ms) 受内存带宽限制。按 256 行分块（~8 MB/块，留在 L3）微基准 33.8 ms vs
  全量 49.6 ms，且 `ex` 与 `den` 与全量逐位一致；L2 shape 20.0 vs 30.1 ms。
- **Graph feed 12.9 s**：85,960 次 feed 中 48,766 次走 torch `copy_`（8.05 s），
  `_feed_copy` 自身 Python/小拷贝 3.70 s；每输入重复 `torch.from_numpy(dst)`（121,197 次
  `from_numpy` 共 0.796 s）。可预缓存 USM 目标张量视图并内联热路径。
- `_layernorm` 的 tile 输入/输出仍用 numpy 切片赋值（`bx[:rr] = rows` / `out[...] = y`），
  210 次调用可改走 `_fast_copy`。

### Z12 实施项（按收益排序）

1. **Z12-1 `_matmul` bmm host 拷贝收口**（`npux/zero_runtime.py`）：
   - `A/B` 仅在 shape 不等时 `broadcast_to`，相同 shape 保留可写视图；`_fast_ascontiguous`
     对非连续大数组（含只读视图）走 torch `.contiguous()`，保留 `<1 MiB`/异常/不可用回退 numpy。
   - bmm `out2` 改为每次 `torch.empty`（torch CPU 缓存分配器自动复用已触页内存，
     334 MB 拼装 42–46 ms → 约 17 ms），其 `.numpy()` 视图零拷贝返回并由张量保活；
     无显式缓冲池/别名回收问题，torch 不可用或异常回退 `np.empty`。任意 shape 通用。
2. **Z12-2 `_conv2d` im2col 与 `_layernorm` 拷贝**：
   - `_conv2d` 3×3 的 sliding-window 视图连续化改走 `_fast_ascontiguous`（torch 并行），
     1×1 保持零拷贝 reshape；残差转置同步走该路径。
   - `_layernorm` 宽隐藏维 tile 输入/输出大块改 `_fast_copy`。
3. **Z12-3 Graph feed 热路径**：
   - `Graph._discover` 后按输入名缓存 `_input_fast = {name: (arg, tensor, array)}`，
     `Tensor` 增加 `_pt_view` 惰性缓存 USM 目标 `torch.from_numpy(dst)`（`free`/`close` 清理）；
     `Graph.run` feed 同 dtype ≥1 MiB 可写源直接 `pt_dst.copy_(torch.from_numpy(src))`，
     其余 numpy 赋值；`Graph.run` 仅在 `NPUX_PROFILE` 开启时做 `perf_counter`；
     保留 `_feed_copy` 函数供单测与兼容。
4. **Z12-4 `_host_postdiv_softmax` 原地分块**：
   - `inplace=True` 且 total>4M 元素时按约 2M 元素/块（行块取 2 的幂，最多 1024 行）分块
     顺序执行 `mul_/amax/sub_/exp_/sum`，返回的 `ex`/`den` 与输入共享同一内存（视图），`den` cat
     回原前导形状；异常路径沿用 `mutated` 保护（原地开始即置位，异常直接 raise）；numpy 回退保持整块路径。
5. **Z12-5 验收**：新增单测（只读/广播 bmm 数值与回退、只读 contig、conv im2col 数值、
   LayerNorm tile 数值、softmax 分块逐位一致、feed 缓存快路径与回退）；1080/128 基准、
   cos/maxabs、`compile_calls=0`；专项 + 全量 pytest；更新 `goal.md` / `roadmap.md` 并提交推送。

### 目标

- 1080×1920 f16 纯前向 124.45 s → **≤110 s**（host 拷贝/连续化/softmax/feed 合计预计可省
  6.3 + 5 + 2.5 + 1.5 + 1 ≈ 16 s）；精度与 kernel_calls（31444）保持。
- 不新增编译内核，manifest 保持 496，`vcl_loaded=false` / `compiler_backend_loaded=false`。

## Z12 验收结果（2026-12-22）

### 实现落点

- `npux/zero_runtime.py`
  - `_fast_ascontiguous`：`nbytes>=1 MiB` 的非连续大数组（允许只读视图）走 torch
    `from_numpy(a).contiguous().numpy()`（抑制只读告警），小数组/异常/torch 缺失回退
    `np.ascontiguousarray`；输入源不被修改。
  - `_matmul` bmm 分支：`A/B` 仅在 shape 与广播目标不等时 `np.broadcast_to`；
    `out2` 优先 `torch.empty((batch_elems,m,n), f32)` + `.numpy()`（CPU 缓存分配器复用热页，
    无显式缓冲池），tile 拼装 `out2_t[...].copy_(y_t[...])`；torch 缺失/异常回退 `np.empty`
    与 `_fast_copy`。
  - `_conv2d`：NHWC/NCHW 3×3 im2col 与 residual 转置大块走 `_fast_ascontiguous`（1×1 保持零拷贝）。
  - `_layernorm`：宽隐藏维 tile 输入/输出改 `_fast_copy` / `_fast_zero`。
  - `_host_postdiv_softmax`：`inplace=True` 且 `numel>4194304` 时按约 2M 元素（行块取 2 的幂，
    上限 1024 行）原地分块 `mul_/amax/sub_/exp_/sum`，`den` cat 回原前导形状；`mutated` 保护下
    异常直接 raise，numpy 回退保持整块路径。
- `npux/zero.py`
  - `Tensor.__init__/free` 增加并清理 `_pt_view`；`Graph._discover` 构建
    `_input_fast = {name: (arg, tensor, array)}`；`Graph.run` feed 同 dtype 大块直接
    `pt_dst.copy_(torch.from_numpy(src))`（其他回退 numpy 赋值），仅在 `NPUX_PROFILE` 开启时
    做阶段 `perf_counter`；`Graph.close` 释放 `_input_fast`。
- `tests/test_zero_runtime.py`：新增 `test_z12_readonly_contig_broadcast_bmm_zero_compile`、
  `test_z12_conv_im2col_and_layernorm_fastpaths`、`test_z12_softmax_chunked_inplace_bitwise`。

### 基准与精度

| 项目 | Z11 | Z12 | 变化 |
|---|---:|---:|---:|
| 1080×1920 f16 总墙钟 `run_times_s[0]` | 195.6078 s | **178.0089 s** | **−9.0%** |
| 1080×1920 f16 纯前向（扣 build+prelayout） | 124.4525 s | **105.3024 s** | **−15.4%** |
| 1080×1920 f16 build / prelayout | 65.5100 / 5.6453 s | 67.0963 / 5.6102 s | 同量级 |
| 1080×1920 f16 cos / maxabs | 0.9999998807 / 0.0028467 | **0.9999998807 / 0.0028467** | 一致 |
| 1080×1920 f16 kernel_calls | 31444 | **31444** | 持平 |
| 1080×1920 f16 峰值 wset / RSS after | 9230.9 / 6668.2 MB | **9230.3 / 6691.3 MB** | 持平 |
| 128×128 f16 `run_times_s` | [120.4551, 49.4637] | **[112.6611, 43.2694]** | 首跑累计 −6.5%，稳态 **−12.5%** |
| 128×128 f16 首跑纯前向 / 稳态 | 50.6974 / 49.4637 s | **44.9583 / 43.2694 s** | 首跑 −11.3%，稳态 −12.5% |
| 128×128 f16 build / prelayout | 63.3889 / 6.3688 s | 61.6914 / 6.0114 s | 同量级 |
| 128×128 f16 cos / maxabs | 0.9999998907 / 0.0033483 | **0.9999998907 / 0.0033483** | 一致 |
| 128×128 f16 kernel_calls/run | 16409 | **16409** | 持平 |
| 128×128 f16 峰值 wset / RSS after | 9232.0 / 6411.3 MB | **9231.6 / 6437.4 MB** | 持平 |

- 1080 归档：`docs/z12_large1080_f16.json`（`compile_calls=0`、`vcl_loaded=false`、
  `compiler_backend_loaded=false`，输出 `(1,4,135,240)` finite=True，ref 56.957 s）；
  128 归档：`docs/z12_chunk128_f16.json`（`compile_calls=0`、`vcl_loaded=false`、
  `compiler_backend_loaded=false`，repeat_maxabs=0，ref 25.078 s）。
- manifest 内核数保持 **496**，未新增内核/分辨率桶/宽度桶。

### 回归

- Z12 新增用例专项：**5 passed / 4.17 s**（`artifacts/_pytest_z12_new.log`）。
- 零编译专项 `tests/test_z6_zero_unet.py tests/test_zero_runtime.py`：**75 passed / 1 warning / 23.64 s**
  （`artifacts/_pytest_z12_special.log`）。
- 全量 `pytest tests`：**979 passed, 1 skipped, 199 warnings / 820.81 s（exit 0）**
  （`artifacts/_pytest_all_z12.log` / `.exit`）。
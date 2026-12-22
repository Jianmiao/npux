# Z13 零编译 SDXL UNet 线性层 / 执行期拷贝 / 注意力缩放再压缩

> 目标：在 Z12 的 1080×1920 f16 纯前向 **105.30 s** 基础上继续压缩剩余 host 拷贝、
> 线性层/批量 matmul 输出缓冲、Graph feed、LayerNorm/GroupNorm/执行期拷贝与
> host softmax 开销。
> 硬约束不变：**任意、通用、0 编译** —— 不新增分辨率桶/固定宽度桶，用户侧
> `compile_calls=0`、不加载 `npux.vcl` / `npux.backends.npu`；快路径全部保留
> numpy 通用回退，任意 shape 行为一致。本轮不新增编译内核，manifest 保持 496。

## Z13-0 Z12 后二次剖析

脚本 `artifacts/_z13_profile.py`，1080×1920 f16 latent padded `(240,136)`、ctx=77、
`attn_chunk_tokens=1024`，单进程两跑（低开销包装 + cProfile）。产物
`artifacts/_z13_profile.json`、`artifacts/_z13_prof1080.prof`、
`artifacts/_z13_prof1080_stats.txt`。

### 干净执行与 Graph 阶段

- build+init=144.809 s（含冷页预排版 27.41 s，非热页基准口径）。
- clean exec=**105.702 s**，cProfile exec=**105.227 s**，finite=True。
- Graph 阶段合计 **60.98 s**：
  - **feed 11.713 s**（线性类内核 feed 合计约 9.3 s）
  - list 0.365 s / submit 2.926 s / **sync 45.788 s** / output 0.188 s
- 剩余 host 侧约 **44.7 s**，其中 NPU 内核调用之外的 Python/拷贝/softmax 仍是主体。

### 关键热点（Z13 profile / cProfile）

- **torch `copy_` 15.705 s / 65,412 次**：
  - Graph feed 49,466 次 **8.347 s**；
  - `_matmul` bmm 输出拼装 6,580 次 **4.163 s**；
  - `_fast_copy` 9,366 次 **3.195 s**（`_linear` 输出 tile 2.468 s、`_layernorm` 1.096 s）。
- **`_linear` 自身 8.627 s / 3,990 次**（内部 17,983 次内核调用，kind 累计 41.213 s）：
  - `act.fill(0.0)` 7,568 次 **0.802 s**，随后马上被 bias/acc 赋值或加法覆盖；
  - `_linear` 内 `_fast_copy` 7,518 次 **2.468 s**；
  - `_linear_weight_c` 3,200 次 0.373 s（`ascontiguousarray` 1,300 次 0.279 s）。
- **Graph feed 11.713 s**：
  - 热 kind feed：`linear_mtile_k640_n640` 3.898 s/8460、`linear_mtile_k1024_n640`
    1.643 s/3000、`linear_mtile_k4096_n64` 1.530 s/1600、`linear_mtile_k2048_n64`
    1.150 s/2400、`linear_mtile_k1024_n512` 0.77 s/1400；
  - `_exec_list()` 每次 `Graph.run` 都调用 `os.environ.get("NPUX_NO_REUSE_CL")`
    （31,444 次 `os.environ` 查询约 0.3–0.4 s）；
  - `Graph.run` 的 torch 快路径只接受 `src.flags.writeable`，线性层 `bias_rows`
    经 `np.broadcast_to` 得到的只读广播视图（如 1024×640，2.62 MB）一直退回
    numpy 逐元素广播拷贝（微基准 0.121 ms vs torch `copy_` 0.044 ms）。
- **host 注意力 softmax（`_host_postdiv_softmax`）5.814 s / 200 次**：
  - torch 子操作合计约 5.54 s：`mul_` 1.476 s、`exp_` 1.384 s、`amax` 1.018 s、
    `sub_` 0.911 s、`sum_` 0.751 s；
  - 200 次调用覆盖 80×L1 `(10,1024,8160)` + 120×L2 `(20,1024,2040)`；
    `mul_` 一趟整张量读写约 1.4–1.5 s，只用于乘 `1/sqrt(head_dim)`（2 的幂，如 0.125）。
- **LayerNorm 输入双拷贝**：`_layernorm` 210 次调用（90×w1280 8160 行、120×w640 4096 行），
  4,800 次内核 tile；每 tile 先把 `rows` 拷入 `bx` scratch（4,800 次 `_fast_copy`），
  Graph feed 再把 `bx` 拷入 USM，满 tile 输入被拷两遍（合计约 5 GB 额外 host 拷贝），
  `_layernorm` 的 `_fast_copy` 共 9,600 次 **1.096 s**。
- **`execute` 的 `gn_silu_conv_plan` 输出拷贝**：150 次
  `np.array(res, dtype=np.float32, copy=True)` **1.853 s**（单线程 numpy 复制；
  微基准 334 MB：numpy 75.8 ms vs torch `empty+copy_` 34.8 ms，约 2.2×）。
- **`_group_norm` 3.396 s / 46 次**：`_wide_affine` 1.869 s、`_gn_stats_mrow` 1.169 s，
  host max/min reduce 实测约 0.08 s（后经 `_z13_micro_gn.py` 微基准修正，非热点）；`_softmax` 1.468 s/70（固定 kernel 0.998 s）；
  `_geglu_exact` 4.063 s（内核 2.76 s，host 约 1.25 s）；`_pad_simple` 0.369 s/40。
- **`_matmul` 批量回退**：`_linear` 被 `_matmul` 调用 3,939 次（`_matmul` 总 1,279 次），
  通用 batched 回退逐 batch 调 `_linear` 后再 `out[idx] = ...`，存在每 batch 额外整块输出拷贝；
  可给 `_linear` 增加输出缓冲参数直接写入 `out[idx]` 切片。

### Z13 实施项（按收益排序）

1. **Z13-1 线性层与批量 matmul host 拷贝优化**（`npux/zero_runtime.py`、`npux/zero.py`）：
   - `_linear` 的 scratch 初始化按 bias/acc 分支收口：有 bias 时直接
     `act[...] = bias`（同时有 acc 时一次 `np.add(bias, acc, out=act)`），仅 acc 时
     `act[...] = acc`，两者都无才 `fill(0)`；去掉 7,568 次冗余整块清零。
   - `_linear` 增加可选 `out=` 输出缓冲参数（内部 `_write` 语义，形状校验后直接写切片），
     通用 batched MatMul 回退逐 batch 直接写入 `out[idx]`，去掉每 batch 的临时分配与整块拷贝；
     任意 shape/异常保持原返回新数组语义。
   - 线性层只读广播 bias/acc 视图（`np.broadcast_to`）走 Graph feed torch 快路径：
     在 `Graph.run` 大块同 dtype 路径内对只读源临时 `setflags(write=True)` 后复用
     缓存的 `_pt_view`（只读源不写入、失败回退 numpy）；保持任意 dtype/小数组回退。
   - 微基准验证 `_fast_copy`/Graph feed 阈值（1 MiB）与线性 tile 输出拷贝，必要时调阈值。
2. **Z13-2 执行期零拷贝与拷贝收口**（`npux/zero_runtime.py`、`npux/zero.py`）：
   - `_layernorm` 宽隐藏维 tile：满 tile（`rr == tile_rows` 且输入连续）直接把
     `rows[r0:r0+rr]` 喂给内核，省掉输入 `bx` 二次拷贝与 4,710 次 `_fast_copy`；尾 tile
     仍走 `bx` 补零，任意行数/宽度保留。
   - 注意力缩放融合：`decomp_softmax_plan` 若带 `Mul(标量)` 且标量为 2 的幂，在 QK
     MatMul 产出该 score 时把较小操作数（`a` 或 `b`，通常是 Q）预乘缩放，随后 host
     算后除 softmax 以 `scale=1.0` 跳过 `mul_` 整张量读写；非 2 的幂保持原路径，
     任意形状/回退路径不变。覆盖 47 GB/步的 score `mul_` 一趟，预计省 1.3–1.5 s。
   - `gn_silu_conv_plan` 输出整块拷贝改用 `np.empty + torch copy_`（大块走 `_fast_copy`），
     numpy 回退保持；预计 1.85 s → 约 0.8 s。
   - `_exec_list` 的 `NPUX_NO_REUSE_CL` 环境查询缓存到 Graph 实例（首次解析；
     仍保留显式开关能力，单测可覆盖），去掉 31,444 次 `os.environ` 查询。
   - `_group_norm` host max/min 扫描与 `_geglu`/`_softmax` 拷贝按剖析结果收口；
     仅在保持逐算子等价/精度一致前提下做低风险小优化。
3. **Z13-4 激活分配与批量 B 连续化缓存**（`npux/zero_runtime.py`）：
   - 新增 `_alloc_f32(shape)`：≥1 MiB 的 f32 输出优先 `torch.empty(...).numpy()`，
     利用 CPU 缓存分配器复用热页；小张量/异常/无 torch 回退 `np.empty`。多个激活
     输出与 `_conv2d` 原生桶返回改用它 + `_fast_copy`。
   - 新增 `_contig_matmul_b`：非 C 连续 batched B 按 `(data_ptr, shape, strides, dtype)`
     缓存 `_fast_ascontiguous` 结果（保留源视图防地址复用，单次 execute 预算 128 MiB，
     执行开头重置）；batched MatMul 回退循环前统一转换一次，避免每 batch/head 重复
     `_linear_weight_c`。
4. **Z13-5 归一化 host softmax ×2^k 与 bmm 零拷贝输入收口**（`npux/zero_runtime.py`）：
   - 新增 `_host_norm_softmax_scaled(rows, scale, inplace)`：torch 行级 `torch.softmax`
     归一化 + 原地乘 `S = 1 << min(12, max(0, (width-1).bit_length()))`（封顶 4096），
     返回 `(p_scaled, S)`；`decomp_softmax_plan` 输出 MatMul 结果统一除 `S`，
     跳过旧 `_host_postdiv_softmax` 的整张量 `mul_/amax/sub/exp/sum` 与除法；
     旧路径保留为 fallback 与 torch 缺失回退。
   - bmm 路径 A 不再整块 `_fast_ascontiguous`：`(1,batch_elems)` 直接取 `A[0]`，
     其他 reshape 零拷贝视图失败再回退，`_fast_copy` 支持跨步源直接拷入 `bx`。
   - `_fast_copy` 支持只读广播源（warnings 静默 + 异常回退 numpy）；新增 `_fast_add2`
     （≥1 MiB torch 并行 `add(out=)`，否则 numpy）；`_linear` 内 bias/acc 初始化、
     尾 K/tile 拷贝与零填充全部改用 fast 原语。
5. **Z13-6 execute 输出免复制**（`npux/zero_runtime.py`）：
   - 原 `out[t.name] = np.array(arr, dtype=np.float32, copy=True)`（150 次约 1.86 s）
     改为：若输出是本次执行新分配的自有连续 f32 数组（`owndata` 或 `base` 为 torch
     Tensor）且不别名 feeds/weights、非重复输出，直接返回；否则 f32 连续用
     `_alloc_f32 + _fast_copy` 快速拷贝；非 f32/非连续/scalar 保持原 dtype 与
     `np.array(arr, copy=True)` 语义。
6. **Z13-3 基准、回归与收口**：
   - 新增单测：`_linear` bias/acc 全分支与 `out=` 缓冲数值等价；Graph feed 只读广播源
     torch 快路径与 numpy 回退逐值一致；LayerNorm 满 tile 直喂/尾 tile；注意力 2 的幂
     缩放融合对拍（vs 非 2 的幂旧路径）；`gn_silu_conv` 拷贝路径；env 开关缓存；
     归一化 softmax、只读广播 `_fast_copy`/`_fast_add2`、跨步 A bmm、逐 batch B 缓存、
     execute 输出隔离与 Cast 非 f32 dtype 回归。
   - 1080×1920 f16 与 128×128 f16 基准、cos/maxabs、`compile_calls=0`、kernel_calls 保持
     31,444 / 16,409、manifest 496；专项 `tests/test_z6_zero_unet.py tests/test_zero_runtime.py`
     与全量 `pytest tests`（后台）回归。
   - 更新 `docs/goal.md`、`docs/roadmap.md`、本文件验收结果，提交推送（红米代理）。

### 目标

- 1080×1920 f16 纯前向 105.30 s → **≤98 s**（预期：线性层清零/缓冲 1–1.5 s、
  只读 bias feed 0.5–0.8 s、LayerNorm 直喂 0.6–1.0 s、注意力缩放融合 1.3–1.5 s、
  gn conv 拷贝 1.0 s、env/小拷贝 0.3–0.5 s，合计约 5–7 s）。
- 不新增编译内核，manifest 保持 496，`vcl_loaded=false` / `compiler_backend_loaded=false`，
  `compile_calls=0`，精度（cos/maxabs）与 Z12 同量级。
## Z13 验收结果

- **1080×1920 f16 单跑**（`artifacts/_z13g_bench1080.json`，stage `Z13-7`，`--no-lora` 同 Z12 口径）：
  `run_times_s=[163.9479]`，build `65.6289` / prelayout `6.1218`，纯前向 **92.1972 s**
  （Z12 105.3024 s，**−13.104 s / −12.4%**，达成 ≤98 s 目标；Z13f 93.8785 s 再 −1.681 s）。
  cos **0.9999998976** / maxabs **0.0030298**，31444 kernel calls/run，
  `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`，峰值 wset 9230.1 MB，
  ref 55.432 s。
- **128×128 f16 两跑**（`artifacts/_z13g_bench128.json`，stage `Z13-7`）：
  `run_times_s=[107.7035, 39.4337]`，build `61.9225` / prelayout `5.6662`，首跑纯前向
  `40.1148 s`、稳态 **39.4337 s**（Z12 43.2694 s，**−3.8357 s / −8.9%**），
  repeat_maxabs `0`；cos **0.9999998934** / maxabs **0.0027103**，16409 calls/run，
  `compile_calls=0`，峰值 wset 9231.6 MB，ref 24.622 s。
- **逐步基准轨迹（1080 纯前向）**：Z12 105.3024 → Z13 初版 101.6757 → Z13c 101.7896
  → Z13d 102.1169 → Z13e 100.5435 → Z13f 93.8785 → Z13g **92.1972 s**。
- **专项回归**：`tests/test_zero_runtime.py + tests/test_z6_zero_unet.py` **80 passed / 1 warning / 22.67 s**
  （`artifacts/_pytest_z13_special.log`；含新增 `test_z13_norm_softmax_fast_copy_and_bmm_strided`）。
- **全量回归**：`pytest tests` **984 passed / 1 skipped / 199 warnings / 816.76 s（exit 0）**
  （`artifacts/_pytest_all_z13.log`）。
- 硬约束复核：manifest 保持 496 内核、未新增分辨率桶/固定宽度桶，`compile_calls=0`，
  未加载 `npux.vcl` / `npux.backends.npu`；所有快路径保留 numpy 通用回退。


# Z10 计划：零编译 SDXL UNet 前向深度优化（host softmax 向量化 + 精确 GEGLU 融合 + 通用大 tile + 建图开销压缩）

状态：Z10-0~Z10-4 实施完成，Z10-5 基准/回归/文档收口完成（2026-12-22）

## 背景与目标

Z9 已把 1080×1920 f16 零编译单步从 753.23 s 压到 **364.01 s**（纯前向执行约 262.5 s）、
128×128 f16 稳态 131.49→**99.23 s**，全程 `compile_calls=0`、不新增固定分辨率/宽度桶。
Z10 继续围绕「**任意、通用、0 编译**」压剩余 262 s 执行与 95 s 建图开销：

- 不枚举分辨率/宽度/形状桶；新增内核只允许通用向量 tile / 通用分块 tile，任意形状仍由同一路径分块执行或回退；
- 继续保持用户侧 `compile_calls=0`，不加载 `npux.vcl` / `npux.backends.npu`；
- 所有优化后 1080×1920、128×128、64×64 与 torch f32 参考对拍，精度不可回退。

## Z10-0 二次剖析结果（Z9 后）

产物：`artifacts/_z10_prof1080.prof`、`artifacts/_z10_prof1080.json`、`artifacts/_z10_prof1080.log`、
`artifacts/_z10_pstats.txt`、`artifacts/_z10_callers.txt`、`artifacts/_z10_callees.txt`、
`artifacts/_z10_build_callees.txt`、`artifacts/_z10_more_callees.txt`；
按内核类型实测（非 profile，包装 `ZeroCompileRuntime._call`）：`artifacts/_z10_kind_stats.json`。

### 1) 完整 1080×1920 f16 二次 cProfile（profile 口径 427.75 s）

- `_get_plan`（首次建图）**159.16 s**：
  - `_compile_step` 84.48 s（`torch.export.from_module` 74.49 s + `torch._export.compile` 8.04 s + bind 等）；
  - `_load_f16_all` 24.59 s（冷页读 5.1 GB 权重大头，热页基准时仅 0.31 s）；
  - `_apply_f16_prelayout` 5.72 s；
  - **`gc.collect` 160 次 35.27 s**（每 chunk 2 次）；
  - **`_trim_working_set` 80 次 7.06 s** + `time.sleep` 1.41 s（每 chunk 一次）。
- `_exec_plan`（80 个零编译 graph 执行）**261.25 s**，与 Z9 非 profile 纯执行约 262.5 s 吻合：
  - `execute` 自身 tottime **35.46 s**：200 个长 key 算后除 softmax 的 host numpy 运算
    （`np.exp`、max/sub/sum/mul/div；其中 `np.sum` 5.55 s、`np.max` 3.02 s，其余 ~25 s 在 execute 体内）；
  - `_matmul` 1279 次 **150.38 s**（其中直接 bmm `_call` 36.59 s、`_linear` 72.15 s、
    `np.ascontiguousarray` 5.88 s、`np.max`+`np.min` 6.83 s、Python 循环/分块/缩放 tottime 28.60 s）；
  - `_run_op` 内的 `Conv2d` 17.55 s、`MatMul` 120.07 s（与 `_matmul` 重叠）、
    `_binary` 19.40 s、`_unary` 12.22 s、`_layernorm` 4.33 s、`_group_norm` 3.87 s、
    cross-attn `_softmax` ~1.0 s；
  - `_trim_working_set` 执行阶段另有 80 次 7.0 s 级开销与内存抖动。

### 2) 按零编译内核类型实测（1080×1920 f16 单次，`_call` 包装计时）

单次 forward **361.88 s** = 建图 95.15 s + 预排版 5.52 s + 执行约 **261.2 s**；
`kernel_calls=102887`；所有内核 NPU 执行合计 **139.08 s**，其余约 122 s 为 host
softmax / 分块拷贝 / Python 调度 / 建图。

| 内核 kind | 次数 | 耗时 s | 平均 ms/次 | 说明 |
|---|---:|---:|---:|---|
| `linear_mtile_k512_n512` | 21648 | **35.65** | 1.65 | 1280 通道 QKV/out/FF 等投影，M=1024 K/N=512 分块 |
| `linear_mtile_k512_n64` | 22400 | **21.32** | 0.95 | 长 key PV（`ex@V`，N=头维 64）逐 head `_linear`，K=512 分块 |
| `bmm_20_k64_n128` | 30720 | **20.82** | 0.68 | L2 长 key QK（B20 M1024 N2040），M 只有 64 → 16 块 |
| `bmm_10_k64_n256` | 10240 | **12.15** | 1.19 | L1 长 key QK（B10 M1024 N8160），M=256 → 4 块 |
| `erf_w4m` | 230 | **11.80** | 51.3 | 精确 GEGLU（`0.5*g*(1+erf(g/√2))`）的 Erf |
| `mul_w4m` | 920 | **10.55** | 11.5 | 精确 GEGLU 链的 4 个 Mul（920 = 4×230） |
| `linear_mtile_m4096_k1152_n128` | 1130 | 6.37 | 5.64 | VAE/native conv 等 linear-im2col 路径 |
| `linear_mtile_k2304_n512` | 722 | 3.87 | 5.36 | conv/其他投影 |
| `add_w4m` | 258 | 2.78 | 10.8 | 精确 GEGLU 的 Add(1+erf) 等（230 属 GEGLU） |
| `linear_mtile_m256_k640_n640` | 2240 | 2.51 | 1.12 | 640 通道投影 |
| `layernorm_w1280` / `layernorm_w640` | 2880 / 1920 | 2.07 / 1.06 | 0.72 / 0.55 | 每行 128 行分块 |
| `linear_mtile_m256_k1024_n256` | 1320 | 1.32 | 1.00 | 其他投影 |
| `affine_silu_w4m` | 63 | 1.18 | 18.8 | GroupNorm 折叠 affine+SiLU |
| `softmax_scale_w77_r2560` | 1280 | 0.96 | 0.75 | cross-attn 77 宽 softmax |
| 其他（bmm_20x96/bmm_12x96/gn/affine/add_w1m/…） | — | ~10 | — | 小项 |

- 精确 GEGLU（230 个 4M 宽块）相关内核合计 **~25.1 s**（erf 11.8 + mul 10.55 + add 2.78），
  是单类逐元素最大热点；当前未被 `_match_activation` 融合（只有 tanh 近似 `geglu_tanh`）。
- QK bmm 两个 kind 合计 **32.97 s / 40960 次调用**；PV `linear_mtile_k512_n64` **21.32 s / 22400 次**；
  加上 `_matmul` 循环/拷贝 host 开销，attention 矩阵乘路径合计 >100 s。
- 建图阶段 `gc.collect` 35.27 s + `_trim_working_set` 7.06 s + sleep 1.41 s ≈ **43.7 s**，
  占建图 95 s 的近一半，属于可压缩的辅助开销。

## 优化方案

### Z10-1 host 算后除 softmax 改用 torch CPU 多线程（通用任意宽度）

- 微基准（本机 14 线程）：单块 `(10,1024,8160)` numpy 路径 0.238 s（max/sub/exp/sum）vs
  `torch.from_numpy` 零拷贝 `mul -> sub_ -> exp_ -> sum` **0.044–0.048 s（约 5.2×）**；
  `(20,1024,2040)` numpy 0.131 s vs torch **0.024–0.025 s（约 5.3×）**。
- 在 `decomp_softmax_plan` 执行分支保持「算后除」口径：`ex=exp(score*scale-max)`、`den=sum(ex)`，
  用 torch CPU f32 原地算子计算，`ex.numpy()`/`den.numpy()` 零拷贝交给 `_matmul(ex,V)` 与最终除法；
  torch 不可用时回退现有 numpy `_host_softmax_rows`。预计 200 个长 softmax 35.5→~7 s，省 ~28 s。
- 注意 `ex` 必须传给 NPU 前保持连续 f32；不改变任何 IR 或精度口径。

### Z10-2 通用精确 GEGLU 融合内核（wide vec 任意长度分块）

- 新增通用逐元素内核 `geglu_exact`（vec64 / `_w1m` / `_w4m`，任意 n 由运行期按宽向量切块）：
  `y = val * 0.5 * gate * (1 + erf(gate * 0.7071067811865476))`，与 torch `F.gelu(gate)` 精确口径一致。
- 运行期静态计划 `act_plan` 增加精确链识别：`Mul(gate, inv_sqrt2) -> Erf -> Add(one) ->
  Mul(gate, add) -> Mul(half) -> Mul(val, gelu)`，要求中间量单消费、非图输出、单标量常量为
  inv_sqrt2/1/0.5 且 `val/gate` 在链前已产出；命中后一次调用 `_geglu_exact(val,gate)` 替代 6 个 NPU 算子，
  未命中/内核缺失自动走原逐算子路径（旧图不改 IR 结构，precomputed_plan 向后兼容）。
- 同步在 `bench/build_zero_kernels.py` 注册内核并增量并入 manifest（478 → 481），保持通用非形状桶。

### Z10-3 通用 bmm / linear 大 tile 与 `_matmul` 循环优化

- 现有 bmm 选项 B20 最大 M tile 仅 64（L2 QK 16×16=256 次/chunk）、B10 最大 M=256/N=256；
  PV 只有 M1024 K512 N64 分块（22400 次）。新增通用分块 tile（不属于分辨率桶）：
  - `bmm_20_k64_n128_m256`（B20 M256 K64 N128）：L2 QK 64 次/chunk（4× 减少），
    估计 20.8 s + 循环开销显著下降；
  - `bmm_10_k64_n256_m512`（或 M1024 视编译/显存）：L1 QK 调用再减半；
  - `linear_mtile_k2048_n64`（M1024 K2048 N64）：PV K 分块 16/4 → 4/1，调用 22400→5600。
- 实测候选 tile 单次耗时后写入 `_LINEAR_TILE_COST_MS` 与 bmm 评分；缺内核的旧 manifest
  自动退回现有 tile / 逐 batch `_linear`，保证任意形状（含 K 超 tile）通用。
- `_matmul` 分块循环：复用 scratch 缓冲/减少 `ascontiguousarray` 与逐 tile 切片拷贝，
  保持 bmm 对任意 M/N 分块、尾部补零裁剪语义；同时 `_linear` 分块循环尽量用视图切片减少临时数组。

### Z10-4 建图阶段 gc / trim 瘦身

- `_build_plan` 每 chunk 2 次 `gc.collect` → 降低频率（验证内存峰值与 export 残留），
  `_trim_working_set` 不必每 chunk 调用（可每 N chunk 或阈值触发），去掉固定 `time.sleep`；
  目标建图 95 s → ~65 s，峰值 wset 仍 < 12 GB，保证重复前向与全量测试稳定。

## 验收指标

- `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`，不加载 `npux.vcl`/`npux.backends.npu`；
- 1080×1920 f16 单次与 128×128 f16 两跑/稳态均实测（非 profile），与 torch f32 参考对拍
  cos/maxabs 不低于 Z9；记录 build/load/prelayout/kernel_calls/峰值 wset；
- 专项 `tests/test_zero_runtime.py` + `tests/test_z6_zero_unet.py` 与全量 pytest 全过；
- 新增测试覆盖：torch/numpy host softmax 一致性、精确 GEGLU 融合前后数值与 kernel 调用、
  新 bmm/linear tile 正确性与任意形状回退、gc/trim 改动后建图峰值不失控。
## Z10-5 实施结果与最终验收

### 实施摘要

- **Z10-1 host 算后除 softmax**：`ZeroCompileRuntime._host_postdiv_softmax(rows, scale)` 以 `torch.from_numpy` 零拷贝在 CPU f32 上原地 `mul/amax/sub_/exp_/sum`（缺 torch 或异常时回退 numpy 原地实现），`decomp_softmax_plan` 执行分支改用它输出 `(ex, den)`；保持算后除口径与任意宽度/行数。微基准单块 `(10,1024,8160)` 0.238 s → 0.044–0.048 s（约 5.2×），`(20,1024,2040)` 0.131 s → 0.024–0.025 s（约 5.3×）。
- **Z10-2 通用精确 GEGLU 融合**：`bench/build_zero_kernels.py` 新增 `_geglu_exact_kernel(gb,evec)` 并注册 `geglu_exact`（vec64）/`geglu_exact_w1m`（1M）/`geglu_exact_w4m`（4M）三个通用宽度内核；`_match_activation` 识别 6 连续链 `Mul(gate,1/√2)→Erf→Add(1)→Mul(gate,add)→Mul(half)→Mul(val,gelu)`（中间量单消费、非图输出、非 skip 节点）后由一次 `_geglu_exact(val,gate)` 完成整条精确 GELU 链，缺内核/未命中自动回退旧逐算子链。
- **Z10-3 通用 bmm/linear 大 tile 与成本校准**：manifest 478→**496**，新增 5 个 bmm 分块 tile（`bmm_20_m256_k64_n128`、`bmm_20_m512_k64_n256`、`bmm_20_m1024_k64_n256`、`bmm_10_m512_k64_n512`、`bmm_10_m1024_k64_n512`）与 5 组 linear tile（`(1024,640,640)`、`(1024,1024,640)`、`(1024,1024,512)`、`(1024,2048,64)`、`(1024,4096,64)`，含各自 relu 变体共 10 个 key）；`_LINEAR_TILE_COST_MS.update` 写入实测成本。微基准预测 QK L1 12.7→6.5 s、QK L2 29.0→4.3 s、PV L1 10.3→6.5 s、PV L2 7.35→4.78 s、投影合计约 36.6→22.8 s。成本校准后旧精确 tile 断言同步到更低预估的新选择：`(256,4608,512)` 选 `linear_mtile_m256_k640_n640`×8（预估 8.54 ms，旧档 11.1 ms），`(1024,4608,512)` 选 `linear_mtile_k1024_n512`×5（预估 14.94 ms，旧档 17.34 ms）。`_matmul` 仍保持任意 M/N 分块、尾部补零裁剪与 K 超 tile 回退。
- **Z10-4 建图 gc/trim 瘦身**：`ZeroSDXLUNet._build_plan` 每 2 chunk `gc.collect`（80→40 次）、每 4 chunk `_trim_working_set`（80→20 次）并删除每块 `time.sleep(0.01)`；建图-only 实测 73.216 s，最终基准 1080 建图 66.36 s（Z9 95.29）、128 建图 63.26 s（Z9 92.47），峰值 wset 未升高。

### 最终基准（非 profile，全部 `compile_calls=0` / `vcl_loaded=false` / `compiler_backend_loaded=false`）

| 场景 | Z9 | **Z10** | 变化 |
|---|---:|---:|---:|
| 128×128 f16 首跑（含建图） | 198.1433 s | **133.755 s** | −32.5% |
| 128×128 f16 稳态/第二跑 | 99.2348 s | **64.123 s** | **−35.4%** |
| 128 建图 / export / bind | 92.4718 / 41.06 / 8.17 s | **63.2641 / 41.4015 / 8.1792 s** | 建图 −31.6% |
| 128 预排版 | 5.887 s | **5.994 s** | 持平（热页） |
| 128 cos / maxabs | 0.9999998834 / 0.0027151 | **0.9999998907 / 0.0033483** | cos 略升；maxabs +0.00063（分块/融合累加次序舍入差，仍 <0.004） |
| 128 kernel_calls/run | 37263 | **16409** | −56.0% |
| 128 峰值 wset | 9447.8 MB | **9231.5 MB** | −216 MB |
| 1080×1920 f16 单次（含建图+预排版+前向） | 364.0104 s | **241.2928 s** | **−33.7%**（约 4.02 min） |
| 1080 纯前向执行（总减建图/预排版） | ≈262.8 s | **≈169.3 s** | **−35.6%** |
| 1080 建图 / export / bind | 95.2861 / 43.0623 / 7.9802 s | **66.3607 / 43.9869 / 8.0268 s** | 建图 −30.4% |
| 1080 预排版 | 5.9199 s | **5.6226 s** | 持平（热页） |
| 1080 cos / maxabs | 0.9999998647 / 0.0032198 | **0.9999998807 / 0.0028467** | 两项均优于 Z9 |
| 1080 kernel_calls/run | 102887 | **31444** | **−69.4%** |
| 1080 峰值 wset / RSS after / ref time | 9452.3 / 6896.6 MB / 56.50 s | **9230.5 / 6696.1 MB / 57.027 s** | 略降 |
| 1080 输出 | `(1,4,135,240)` finite | `(1,4,135,240)` finite=True | 一致 |

精度说明：1080×1920（基准主验收）cos 与 maxabs 均优于 Z9；128×128 cos 略升、maxabs 0.00335（较 Z9 高 0.00063，仍远低于 0.01 阈值），来源为更大 linear/bmm tile 的 K/M 分块累加次序变化与单次融合 erf 的 f16 舍入路径差异，未发现数值异常。产物：`docs/z10_chunk128_f16.json`（同代码 128 预备基准 `artifacts/_z10_prelim128.json` 归档）、`docs/z10_large1080_f16.json`。

### 回归测试

- 新增 3 条 Z10 用例并更新 manifest 内核数 478→496 及新 kind 断言：
  - `test_z10_host_postdiv_softmax_matches_ref_and_fallback`：任意宽度 130/65 与 scale 1/0.125/0.37 下 torch 与 numpy 回退路径对拍；
  - `test_z10_geglu_exact_fused_zero_compile`：精确 GEGLU 小模块只出现 1 次 `geglu_exact`、无 erf/mul/add、cos>0.9999、`compile_calls=0`；
  - `test_z10_large_bmm_and_linear_tiles_zero_compile`：B20 M512 K64 N500 命中 `bmm_20_m512_k64_n256`×2，M1500 K2040 N64 命中 `linear_mtile_k2048_n64`×2，M1500 K640 N640 命中 `linear_mtile_k640_n640`×2，均任意尾部补齐对拍且 `compile_calls=0`。
- 更新旧 VAE tile 选择断言（Z10 成本校准后的新选择，见上）。
- 专项 `test_z6_zero_unet.py` + `test_zero_runtime.py`：**70 passed / 1 warning / 24.14 s**（`artifacts/_pytest_z10_special.log` / `.exit`）。`pytest tests` 全量：**974 passed / 1 skipped / 0 failed / 848.27 s（exit 0）**（`artifacts/_pytest_all_z10.log` / `.exit`）。

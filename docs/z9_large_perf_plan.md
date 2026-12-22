# Z9 计划：大 latent 零编译前向性能优化（通用宽 softmax 快速路径 + attention 调度收敛）

状态：Z9-0/Z9-1/Z9-2/Z9-3/Z9-5 已完成（128/1080 基准已出，专项测试 67 passed，全量 pytest 971 passed / 1 skipped / 0 failed / 833.32 s exit 0）；Z9-4 回归、文档与提交推送已完成

## 背景与目标

Z8 用通用 attention query 分块把 1080×1920（latent `1×4×135×240` → 内部 padded `240×136`）
零编译前向首次跑通：单次 forward **753.23 s**、峰值工作集 **8702 MB**、cos 0.9999998573 /
maxabs 0.0044569、`compile_calls=0`。但 128×128 稳态 131.49 s，像素约 2× 的 1080p 却慢
5.73×，说明大宽 attention 与 host/NPU 调度存在明显放大项。

Z9 仍严格围绕「**任意、通用、0 编译**」：

- 不枚举/预编译固定 latent 分辨率或固定宽度的 softmax 桶；任意宽度/行数仍由同一通用路径执行；
- 继续不加载 `npux.vcl` / `npux.backends.npu`，用户侧 `compile_calls=0`；
- 所有优化必须保持与 torch f32 参考等价，1080×1920 与 128×128/64×64 复测对拍。

## 初步剖析（Z9-0）

### 完整 1080×1920 f16 cProfile 结果（Z9-0 收口）

cProfile 会放大 Python/建图开销；以下为 profile 口径，正式验收仍以非 profile 基准为准。
产物：`artifacts/_z9_prof1080.prof`、`artifacts/_z9_prof1080.json`、`artifacts/_z9_prof1080.log`、
`artifacts/_z9_pstats.txt`（top tottime/cumtime）。

- 单次 `forward_padded` 总耗时 **849.19 s**，其中：
  - `_get_plan`（首次建图）**409.64 s**：`_build_plan` 409.64 s，内含 `_compile_step` 303.54 s
    （`_local_weights_for_build` 211.29 s、Torch export 82.48 s）、`_apply_f16_prelayout` 61.67 s。
    `torch.Tensor.float` 1672 次累计 208.87 s、`torch.contiguous` 1056 次 59.47 s、`gc.collect` 37.12 s、
    `np.full` 27.73 s、`torch.copy_` 26.21 s；均是一次性建图/权重预排版成本，非稳态逐算子执行。
  - `_exec_plan`（80 个零编译 graph 执行）**439.55 s**：`ZeroCompiledGraph.run` 80 次，
    `execute` 436.50 s；`kernel_calls=106287`、`compile_calls=0`、峰值 wset **8333.3 MB**。
- `_exec_plan` 算子热点（cumtime，存在层级重叠）：
  - `_matmul` 1539 次 **171.71 s**（其中 `_linear` 13590 次 163.59 s、`_linear_weight_c` 7.30 s）；
  - `_reduce_op` 400 次 **77.73 s**（`_reduce_with_axes` 73.40 s、`_mrow_reduce_flat` 32.98 s）；
  - `_binary` 778 次 **67.39 s**（含 200 个长 softmax 前置 scale Mul 与输出 Div）；
  - `_sub_exp` 200 次 **59.79 s**；
  - `_fast_copy` 49923 次 26.29 s、`_conv2d` 51 次 22.58 s、`_fill_bcast_chunk` 8058 次 15.25 s、
    `_unary` 87 次 12.22 s、`_trim_working_set` 80 次 5.74 s、`_layernorm` 210 次 4.59 s、
    `_group_norm` 46 次 4.18 s、`_softmax` 200 次仅 1.50 s。
- 根因定位：
  1. 200 个长 key 自注意力 softmax（80 个 L1 self chunk + 120 个 L2 self chunk）在
     `ZeroCompiledGraph.__init__` 被 `rewrite_softmax_matmul(min_key_len=512)` 展开为
     `ReduceMax -> Sub -> Exp -> ReduceSum -> MatMul(ex,V) -> Div`，**不经过 `_softmax`**；
     因此仅优化 `_softmax` 的 host 快速路径不会命中该主耗时模式，必须另做模式级融合。
     200 个 cross-attn softmax 宽度 77，命中 `softmax_scale_w77`，仅 1.5 s。
  2. 长 key self-attn 的 batched QK/PV MatMul 形状（B10 M1024 N8160、B20 M1024 N2040 等）
     超过既有固定 bmm tile 的整块范围，回退逐 batch `_linear`，产生大量 kernel/拷贝调用
     （`_linear` 13590 次）；按通用 M/N 分块复用 bmm tile 可减少这部分开销。
  3. cross-attn 的 K/V 仅 77 tokens，却在 query 方向被按阈值切 8/2 块，放大静态图节点数和调度。

### 1080×1920 形状与 attention 层数

- level1（640 通道 / 10 头）：tokens = 120×68 = **8160**，query 分块 1024 → 8 块；
  5 个 SpatialTransformer 分块 ×2 层 = **10 层**（self + cross 各 10 次）。
- level2（1280 通道 / 20 头）：tokens = 60×34 = **2040**，query 分块 1024 → 2 块；
  6 个 SpatialTransformer 分块 ×10 层 = **60 层**（self + cross 各 60 次）。

### 单块 attention 三阶段微基准（直接调用 `ZeroCompileRuntime`，warm）

| 形状 | QK matmul | softmax | PV matmul | 合计 |
|---|---|---|---|---|
| L1 自注意力 chunk：H=10, M=1024, K=64, N=8160 | 0.486–0.505 s | **1.263–1.288 s** | 0.284–0.289 s | 约 2.06 s |
| L2 自注意力 chunk：H=20, M=1024, K=64, N=2040 | 0.318 s | **0.693 s** | 0.154 s | 约 1.165 s |
| L2@128 全量：H=20, M=1024, K=64, N=1024 | 0.148–0.160 s | 0.106–0.120 s | 0.085–0.099 s | 约 0.34–0.37 s |
| L1@128 chunk：H=10, M=1024, K=64, N=4096 | 0.314 s | 0.141–0.151 s | 0.152–0.157 s | 约 0.61 s |

- 按上述单块成本估算，1080p 自注意力约 305 s、分块 cross-attn 约 10 s，合计约 **315 s**；
  剩余约 **438 s** 落在未定量的 Conv/Linear/归一化/逐元素/图调度（待完整 cProfile 定量确认）。
- 宽 softmax 慢因：`_softmax` 仅精确匹配 `softmax_scale_w{width}`；width=8160/2040 均未命中
  （虽然存在 `softmax_scale_w9216/w16384` 填充内核，但实测 w9216 填充路径行和偏差达
  ~1.3%、需额外归一化且耗时 0.33 s，不采用），于是回退通用链：
  `_binary mul` + `reduce max` + `sub_exp` + `reduce sum` + host div，width8160 拆分耗时
  约 0.295 / 0.286 / 0.430 / 0.260 / 0.109 s，五趟累计 1.38 s。
- Host f32 原地 softmax（单份临时缓冲）微基准：width8160×10240 行 **0.283 s**（maxabs=0 vs
  float64 参考、行和误差 1.8e-7）；width2040×20480 行 **0.154 s**（旧 0.693 s）；
  width4096×10240 行 0.157 s（已有精确 `softmax_scale_w4096` 内核路径仍更快 0.14–0.20 s，保留）。
- Cross-attn query 分块：短 K/V（m=77）也被按 query 切 8/2 块，导致每层多 7/1 组静态节点与调度；
  SDXL context 77 的全量 scores 仅约 25 MB，无需分块。
- QK matmul 批 bmm 探针：现有 `bmm_10_k64_n64/n128/n256`、`bmm_20_k64_n128` 等固定 tile 内核
  可按通用 M/N 填充切块复用（B10 M1024 N8160 用 `bmm_10_k64_n256` 4×32 次约 0.302 s vs
  默认线性路径 0.505 s；B10 N4096 0.154 vs 0.314 s；B20 N2040 0.260 vs 0.270 s；
  B20 N1024 0.111 vs 0.120 s），但需权衡调用次数/填充主机开销与精度，待完整 profile 后决定是否纳入。

## 工作项

- **Z9-0 大 latent 逐算子剖析与优化计划（已完成）**：
  - 完成微基准与完整 1080×1920 f16 单次前向 cProfile（结果见上）；确认主耗时来自
    算后除展开后的长 softmax 链（reduce/binary/sub_exp）与 batched attention MatMul 回退线性路径。
- **Z9-1 通用宽度 softmax 大张量快速路径（已完成，专项测试通过）**：
  - `ZeroCompileRuntime._host_softmax_rows(rows, scale)`：任意宽度/任意行数 host f32 原地
    max/sub(scale)/exp/sum/div，仅一份临时缓冲；正 scale 先减原始 max 再乘 scale 少一趟。
  - `_softmax`：精确固定宽度内核（`softmax_scale_w*` / `softmax_w*` / `softmax`）全部保留；
    未命中且 mask 为空的任意宽度（有/无 scale）改走 `_host_softmax_rows`，不再发多趟 NPU
    逐元素/归约命令；精度与 torch f32 参考一致、无 f16 长尾下溢问题。
  - **Z9-1b 算后除模式运行期融合**：在 `ZeroCompiledGraph.execute` 的静态窥孔计划新增
    `decomp_softmax_plan`，完整识别（可选标量缩放 Mul ->）`ReduceMax -> Sub -> Exp ->
    ReduceSum -> MatMul(ex,V) -> Div` 单消费链（末轴 softmax、中间量非图输出），执行期改为
    **host f32 精确算后除（`ex=exp(score*scale-max)`、`den=sum(ex)`，再调现有自适应缩放
    `_matmul(ex,V)` 后除以 `den`）**一次算完，跳过 5~6 个整张量逐元素/归约算子及 scale Mul/Div；
    不改 IR/rewrite 结构，未命中则原样逐算子执行。该模式覆盖 1080 全部 200 个长自注意力
    softmax，同时保留 `softmax_div` 统计与语义。
    取舍：① 融合结果若先归一化概率再 MatMul（初版 `_softmax` 固定内核路径或 host 归一化概率
    + MatMul），64/128/1080 精度分别出现 maxabs 0.00524 / 0.0286（固定内核）/ 0.0189（归一化 host）；
    改为在 host 保持「算后除」口径后，64×64 对拍恢复为 cos **0.999999882** / maxabs **0.002744**
    （Z8 64 基线 0.999999853 / 0.002250），128/1080 最终精度亦略优于 Z8，且不再落到 f16
    固定宽度 softmax 内核。
  - 新增测试：
    - `tests/test_zero_runtime.py::test_z9_wide_softmax_host_fast_path_zero_compile`
      （任意宽度 130/100/2040、非末轴、scale、与 f64 参考 cos>0.999999/maxabs<1e-5、
      `compile_calls=0` 且 kernel_calls=0）；
    - `tests/test_zero_runtime.py::test_z9_decomposed_softmax_pattern_fused_zero_compile`
      （缩放+长 key 算后除展开链经 `ZeroCompileBackend` 跑两次，cos>0.99999/maxabs<5e-3，
      运行期只剩 linear/bmm 内核、无 softmax/reduce/exp/div 内核）。
- **Z9-2 attention 分块与矩阵乘路径优化（已完成，专项测试通过）**：
  - `_matmul` batched 分支：固定 bmm tile 内核从「整块单次命中」扩展为通用 M/N 分块填充复用
    （`B<=b0`、`K<=k0`，任意 M/N 按 ceil(M/m0)×ceil(N/n0) 切块，尾部补零裁剪；
    选档按填充后总算量最小、其次调用次数最少）；K 超 tile 不拆，回退逐 batch `_linear`。
  - `_make_module` 的 `Layers._attn` 分块条件改为 `chunk>0 and n>chunk and m>chunk`：
    query 与 K/V 都超过阈值才切 query；短 context 的 cross-attn 整块计算，减少静态节点/调用；
    任意形状语义不变（自注意力 n=m，行为不变；长 context 交叉注意力仍分块）。
  - 新增测试：
    - `tests/test_zero_runtime.py::test_z9_bmm_tiled_matmul_matches_ref_zero_compile`
      （B10/B3 × M300 K64 N700 两形状对拍 f64 参考，cos>0.9999/maxabs<5e-2，
      全部走 bmm tile 分块内核、`compile_calls=0`）；
    - `tests/test_z6_zero_unet.py::test_z9_cross_attention_small_kv_not_query_chunked`
      （自注意力 NV=10/M=5 chunk=5 切 2 块，cross KV=5 整块，总 Softmax 节点数 3、
      cos>0.9999、`compile_calls=0`）。
- **Z9-5 f16 建图占位权重免转换（已完成，专项测试通过）**：
  - `_local_weights_for_build(spec, f=None, for_export=False)` 新增 `for_export`：
    `_compile_step` 建 `nn.Module` 时传 `for_export=True`；f16 模式下 `torch.export` 只读取
    参数的 shape/dtype，图结构不依赖权重数值（导出后真实权重会在 `_compile_step` 替换为
    运行期权重/占位符），因此直接构造同形状 `torch.zeros(shape, float32)`，跳过每块权重的
    `np.ascontiguousarray + torch.from_numpy(...).float().clone()` 转换/拷贝；
    非建图路径（参考/单测）仍返回实际数值，f32 模式保持原逻辑不变。
  - 效果：128×128 建图（`build_s`，不含 f16 载入与预排版）由 Z8 191.12 s 降至 92.47 s
    （−51.6%），1080×1920 建图由 271.62 s 降至 95.29 s（−64.9%），1672 个权重张量的
    逐张量转换从热点中移除；f16 载入/预排版耗时随 OS 文件页缓存冷热波动（冷页时预排版约
    55 s，热页约 5.7–6.0 s），不改变常驻权重与数值。
  - 新增 `tests/test_z6_zero_unet.py::test_z9_f16_export_stub_weights_match_shapes_and_skip_conversion`
    （占位参数 shape/dtype 正确且全零、非建图路径仍返回真实数值）。
- **Z9-3 128/1080 基准与精度验收（已完成）**：
  - 最终实现（host f32 算后除融合 + bmm M/N 分块 + cross 短 KV 不分块 + f16 建图 stub）
    产物：`docs/z9_chunk128_f16.json`、`docs/z9_large1080_f16.json`；全部 `compile_calls=0`、
    `vcl_loaded=false`、`compiler_backend_loaded=false`、`finite=True`、`repeat_maxabs=0`。
  - **128×128 f16 两跑**：
    - 首跑 **198.1433 s**（Z8 384.4112 s，**−48.5%**），稳态第 2 跑 **99.2348 s**
      （Z8 131.4902 s，**−24.5%**）；`build_s=92.47 s`（Z8 191.12 s，**−51.6%**；
      export 41.06 / bind 8.17）、f16 载入 0.3 s（热页）、预排版 5.89 s（热页）；kernel_calls **37263/run**
      （Z8 38703，−3.7%）；RSS 6409→6412 MB、峰值 wset 9448 MB（Z8 8896.5 MB）。
    - 精度：cos **0.9999998834** / maxabs **0.002715**（Z8 0.9999998804 / 0.002862，
      精度不降反略好；repeat_maxabs=0）。
  - **1080×1920 f16 单次（latent 135×240 → padded 240×136）**：
    - 首跑/单次 **364.0104 s**（Z8 753.2253 s，**−51.7%**，约 6.1 min）；其中建图
      `build_s=95.29 s`（Z8 271.62 s，**−64.9%**；export 43.06 / bind 7.98）、f16 载入 0.3 s
      （OS 热页；冷页视磁盘）、预排版 5.92 s（热页 5117 MB）；纯前向执行约 **262.5 s**
      （Z8 约 419 s，**−37.3%**）；kernel_calls **102887/run**（Z8 106287，−3.2%）；
      RSS after 6897 MB、峰值 wset **9452 MB**（Z8 8702 MB；建图占位张量峰值略高，仍在 32 GB 内）。
    - 精度：cos **0.9999998647** / maxabs **0.0032198**（Z8 0.9999998573 / 0.0044569，
      精度不降反略好；输出 `(1,4,135,240)` finite=True，参考对拍 56.50 s）。
- **Z9-4 回归、文档与提交推送（已完成，commit `6171032`）**：
  - 专项 `tests/test_z6_zero_unet.py` + `tests/test_zero_runtime.py` 67 passed；全量 `pytest tests`
    971 passed / 1 skipped / 0 failed / 833.32 s（exit 0）；`docs/goal.md`、`docs/roadmap.md`、本计划文档已同步，
    改动已提交并走红米代理推送 `main`。

## 约束与风险

- Host softmax 输出与参考基本逐位一致，但会改变通用宽度路径的 kernel_calls 分布；
  保留所有精确固定宽度融合内核与 mask 融合内核，测试断言覆盖精度与 0 编译。
- Cross-attn 不分块后单层 scores 在 1080p L1 为 `10×8160×77×4 ≈ 25 MB`，远低于分块前
  5.3 GB 量级；对超长 context（m>chunk）仍自动分块，避免任意上下文下内存失控。
- 1080×1920 的 full cProfile 会显著拉长单次测量时间（建图+前向约 18 min），完成后以正式
  优化后基准（不用 cProfile）作为验收数字。
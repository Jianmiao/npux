# Z41-0 零编译 1080×1920 单步性能攻坚：fresh 剖析与大重构方案

日期：2026-12-24  
机器口径：RedmiBook（Intel Core Ultra 5 125H，NPU3720 + Arc iGPU）  
模型口径：SDXL 1080×1920 latent（内部 pad 后 136×240、ctx=77），BF16（FP16 常驻权重 + 逐算子 BF16 RNE），Hyper-SDXL-8steps LoRA@0.8，seed 20261224，`compile_calls=0`，不加载 VCL/compiler backend。

## 1. 结论摘要

- 当前零编译 SDXL UNet 1080×1920 完整前向 fresh 实测：**run1 112.42 s**，带 cProfile 的 run2 **106.57 s**（chunk 累计 106.08 s），与 Z18 插件稳态 114.47 s/步 同一量级。
- 耗时结构非常集中：**transformer layers 89.53 s（84.4%）**，ResBlock/Conv 13.39 s（12.6%），proj/输入输出卷积 3.44 s（3.2%）。优化主战场只能是 SpatialTransformer。
- 单次前向仍发出 **31,444 次内核调用**（2 次累计 62,888）：线性/矩阵乘类 17,983 次（57.2%）、注意力 bmm 6,580 次（20.9%）、LayerNorm 4,800 次（15.3%）、注意力 softmax 1,280 次（4.1%）、其余逐元素/GN 约 800 次（2.5%）。
- 时间对半分成两桶：**NPU 内核执行/同步 50.25 s（47.2%）**；**host 侧 56.32 s（52.8%）**，其中权重/激活/输出拷贝与 BF16 舍入 copy 合计约 26.55 s，运行时自身循环 10.28 s，host 注意力 softmax 约 5.0 s。
- 根因不是某个小算子慢，而是三件事叠加：
  1. **31k 次小内核同步调度**：按 Z2/Z35 标定的单次命令固定开销约 0.5 ms 计，光调度/同步底噪就约 15.7 s；
  2. **注意力得分矩阵在 host 物化**：QK^T 输出、host softmax、PV 输入三趟大张量往返，且得分矩阵高达 10×1024×8160×4B≈334 MB/块；
  3. **每个算子输出都走 host BF16 RNE + 下一算子再拷回**：`copy_` 26.55 s 里 BF16 舍入 9.24 s、Graph feed 6.36 s、`_fast_copy`（主要线性 tile）5.49 s、`_matmul` 5.47 s；这些拷贝随融合度提升才能成片消失，靠零散 micro-opt 榨不出 20 s。
- 粗算 SDXL UNet 1080×1920 BF16 单次前向约 **1.0×10^13 FLOP（≈10–11 TFLOP）**。当前内核侧有效吞吐约 **220 GFLOPS**；现有最快 f32 linear tile `(1024,640,640)` 实测 2.263 ms = **370 GFLOPS**。**Z41-1a 刚补测（见第 10 节）：NPU3720 f32 大 tile 纯内核热形状 0.85–0.94 TFLOPS，追加 FFN 超宽投影最高达 1.37 TFLOPS（`m2048_k5120_n1280`），是现有热 tile 的 3–4×；按 1.37 TFLOPS 计 11 TFLOP 纯计算下限约 8 s，20 s 目标要求平均达到峰值约 40–50%，不再必须依赖 f16。** 关键路径仍是 **大 M tile + FFN/注意力超级内核融合 + 消除 host 往返**（全局自动放大 tile 已试，单独只有 −0.9%，且破坏非目标形状选择，已回退）。

## 2. Fresh 剖析方法与产物

脚本：`artifacts/_z41_zero1080_profile.py`（独立进程，`ZeroRuntime()` 先于 torch 初始化；`ZeroSDXLUNet(weight_mode="bf16", prefetch=True, attn_chunk_tokens=1024, loras=[Hyper@0.8])`；1280 以外形状不建桶，只跑 136×240×77 这一实际 plan）。

流程：init 1.77 s → 建 plan 374.31 s（其中权重 f16 载入 275.96 s，明显是本次磁盘冷/抖动异常，历史同口径 13.01 s；建图 90.15 s + 预排版 8.19 s 正常）→ run1 112.42 s（无 cProfile）→ run2 106.57 s（cProfile）。权重载入异常只影响一次性冷启动，不影响稳态前向结论。

产物：

- `artifacts/_z41_zero1080_profile.py`
- `artifacts/_z41_zero1080_profile.log`
- `artifacts/_z41_zero1080_profile.json`（逐 chunk 秒数、runtime per-kind 调用数、pstats top）
- `artifacts/_z41_zero1080_profile.pstats`

## 3. 分块与分类耗时（run2，chunk 累计 106.08 s）

| 分组 | 耗时 | 占比 | 说明 |
|---|---:|---:|---|
| `transformer_layers` | 89.53 s | 84.4% | 35 个 layers chunk，全部注意力/FFN/LayerNorm |
| `resblock_conv` | 13.39 s | 12.6% | 19 个 ResBlock/down/up |
| `inout_conv` | 1.66 s | 1.6% | conv_in/out |
| `proj_linear` | 1.49 s | 1.4% | proj_in/proj_out |
| `out` | 0.28 s | 0.3% | 最终输出卷积 |

按主网阶段：`input_blocks` 37.11 s、`middle_block` 10.26 s、`output_blocks` 58.42 s、`out` 0.28 s。输出段比输入段重约 1.57×，因为 output blocks 的 concat ResBlock 通道更宽且带 transformer 的高分辨率块占 3 个（Z34 后 output 段一直是重头）。

Top 单块：

| chunk | 耗时 | 备注 |
|---|---:|---|
| `input_blocks.5.1.layers_0_2` | 6.924 s | 640 通道、8160 tokens、2 个 transformer block |
| `input_blocks.4.1.layers_0_2` | 6.887 s | 同上 |
| `output_blocks.5.1.layers_0_2` | 6.635 s | 同上 |
| `output_blocks.4.1.layers_0_2` | 6.621 s | 同上 |
| `output_blocks.3.1.layers_0_2` | 6.573 s | 同上 |
| `output_blocks.6.res` | 2.118 s | 320 通道 1×1/3×3 卷积 |
| `middle_block.1.layers_8_10` | 2.097 s | 1280 通道、2040 tokens |
| 其余 1280 通道 layers 块 | 1.75–2.01 s/块 | 共 30 个 chunk，覆盖 60 个 block |
| `output_blocks.7/8.res` | 1.45/1.41 s | 低分辨率大通道卷积 |

关键观察：高分辨率 640 通道的 5 个 layers 块合计 **33.64 s（31.7%）**；所有 1280 通道 layers 块合计 **约 55.9 s（52.7%）**。两者就是 FFN 与 self-attention 两大头。

## 4. Host 与内核剖分（cProfile run2，总 106.566 s）

| 桶 | 耗时 | 占比 | 主要来源 |
|---|---:|---:|---|
| NPU 内核提交/同步/执行（`zero.py::Graph.run` tottime） | 50.248 s | 47.2% | 31,444 次同步提交，平均 1.598 ms/次 |
| `Graph.run` 输入 feed `copy_` | 6.359 s | 6.0% | 每算子输入/权重 tile → USM |
| `_bf16_round_f32` 内 `copy_` | 9.236 s | 8.7% | 3,563 个算子输出的 f32→bf16→f32 往返 |
| `_fast_copy` 内 `copy_` | 5.487 s | 5.1% | 主要 `_linear` 输入/输出 tile 装配（线性 5.49 s） |
| `_matmul` 内 `copy_` | 5.467 s | 5.1% | 注意力求和/头切分与结果拼装 |
| `execute` 自身 host 循环 | 10.277 s | 9.6% | 算子循环、策略选择、scratch、窥孔匹配 |
| host 注意力 softmax | ≈5.035 s | 4.7% | `torch.softmax` 3.500 s + `mul_` 1.535 s（另有 contiguous 1.445 s 部分相关） |
| 其余 host（`_linear/_matmul/_conv2d` 选择、`_fast_copy` 非 copy、pad、连续化等） | ≈14.4 s | 13.5% | 含 cProfile 采样开销与 numpy pad 0.47 s |

`Graph.run` 单次调用 1.598 ms 是平均值：既有 `(1024,640,640)` 线性 tile 的 2.263 ms，也有大量 0.5–1 ms 的小 bmm/LayerNorm/softmax。host 总耗时 56.3 s 与 Z18 128 档诊断「kern 25.7–27.3 s / host 16.4–17.5 s」结论一致，只是 1080 把两桶都放大了。

## 5. 内核调用次数排行（单次前向，per-kind / 2）

| 族 | 次数/前向 | 占比 | 现状 |
|---|---:|---:|---|
| `linear_mtile_k640_n640` | 8,460 | 26.9% | M=1024 档，QKV/out/FF 主力 |
| `linear_mtile_k1024_n640` | 3,000 | 9.5% | 1280/2560 通道线性 |
| `linear_mtile_k2048_n64` | 2,400 | 7.6% | 注意力 PV（N=头维 64） |
| `linear_mtile_k4096_n64` | 1,600 | 5.1% | 注意力 PV 长 K |
| `linear_mtile_k1024_n512` | 1,400 | 4.5% | 大 N 线性 |
| `linear_mtile_m256_k640_n640` | 1,060 | 3.4% | 边界/小 M 档 |
| 其余线性（`k512_n512`、m80/m4096 等） | 63 | 0.2% | CLIP/VAE 外溢档 |
| **线性族合计** | **17,983** | **57.2%** | 其中含卷积 im2col 回退 |
| 注意力 bmm（6 种 kind） | 6,580 | 20.9% | 10/12/20 批次 × m1024/96 tile |
| LayerNorm（w640 + w1280） | 4,800 | 15.3% | 1,920 + 2,880 |
| attention softmax（w77_r2560） | 1,280 | 4.1% | 高分辨率 self-attn |
| GN/affine/SiLU/Add/GEGLU 等 | ≈800 | 2.5% | 35 chunks 的逐元素尾巴 |
| **合计** | **31,444** | **100%** | runtime `kernel_calls=62,888` 累计 2 次 |

## 6. 为什么必须大重构，而不是继续调小算子

1. **调度底噪随调用数线性增长**：31,444 次 × 0.5 ms 底噪 ≈15.7 s，已超过 20 s 目标的大半预算；哪怕把每次计算做到 0 耗时，不收敛调用数也到不了 20 s。
2. **注意力是「host 物化得分矩阵」结构**：以 `input_blocks.4` 为例，10 头 × 1024 query × 8160 key × 4 B ≈334 MB/query-chunk，QK^T 写回 host、host softmax 再读回、PV 再读入；单块自注意力有 8 个 query chunk，乘 10 个高分辨率 block，host 侧反复搬运。换成融合 attention 内核后，得分矩阵不落 host，softmax 在 NPU 内完成，bmm+softmax 的 7,860 次调用可压到约 1k 次。
3. **逐算子 BF16 RNE 与拷贝是耦合开销**：只要还是「每个 op 一个 kernel graph」，每个输出都必然被 host 拷出、舍入、再拷进下一图。把 LN→QKV、FFN（LN→proj→GEGLU→down→residual）、attention 内核化后，中间张量留在 NPU/USM，BF16 舍入与 copy 自然从 26.55 s 量级降到个位数秒。
4. **纯 f32 tile 吞吐可能封顶 20 s 之上**：按 11 TFLOP 粗算，现有最快 f32 tile 370 GFLOPS 下纯计算下限约 30 s；所以 Z41-1 第一步必须实测 M=2048/4096 大 tile 与 f16 输入矩阵乘的硬件可达峰值，确定「f32 大 tile + 超级内核」能到多少，再决定是否启用 f16 计算路径。

## 7. Z41 大重构方案（按依赖顺序）

### Z41-1 硬件矩阵峰值与护栏标定（先行）

- 写 `artifacts/_z41_matmul_peak.py`：分别测 f32 与 f16 输入/ f32 累加的重复大 tile 矩阵乘，覆盖 M=1024/2048/4096 × K=640/1280 × N=640/2560；测：
  - 单次 `_call` 固定开销（空/极小张量）；
  - 稳态 tile 有效 GFLOPS；
  - USM feed、输出 copy、host 同步各占多少；
  - 不同 M tile 的边际收益（确认是否值得新增 M=2048/4096 内核）。
- 建立正确性护栏：`_z41_compare.py` 固定随机输入 + 真实 SDXL 形状，对比当前逐算子路径与后续融合路径的输出 cos / maxabs / rmse；融合路径验收门槛沿用项目口径（cos≥0.9999、maxabs≤1e-2 或相对峰值≤1e-2），不要求逐位一致（逐位路径保留可回退开关）。

### Z41-2 通用融合线性与 FFN 超级内核

- 内核库新增（全部运行期端口，权重任意换零重编；不按分辨率建桶）：
  - 更大 M tile 的 `linear_mtile`（M=2048/4096），覆盖 K=640/1280/2560 与 N=640/2560/5120 的热组合，其余形状继续走现有 tile 循环；
  - `layernorm_linear`：LN → Linear（Q/K/V 可一次多输出或分别），把 4,800 次 LayerNorm + 18k 线性中的一部分合并，目标线性+LN 调用从 22.8k 降至 4k 以内；
  - `ffn_geglu` 两段式超级内核：LN→Linear→GEGLU 一段、down Linear+residual 一段；中间 1024×2560/5120 不落 host，BF16 舍入按逐算子语义在核内或段边界保留（精度对拍决定）；
  - 失败/非热形状自动回退现有逐算子路径，保持任意 hidden/任意序列长度可用。
- 预期：transformer 内 host copy 与 BF16 舍入大头消失；高分辨率 640 通道 5 个 layers 块（33.6 s）和低分辨率 1280 通道 30 个 layers 块（55.9 s）开始明显下降。

### Z41-3 融合注意力超级内核（Flash-style tiled attention）

- 预编译通用 tiled attention 内核：固定 head_dim=64（SDXL 热路径；其他 head_dim 回退组合路径），query tile=1024（或 512）、key tile=512/1024，支持任意 seq 长度通过 runtime tile 循环 + 边界 padding；head 数作为 batch 运行期维度或固定 bmm 批次档。
- 内核内完成 `score = QK^T * scale → online max/exp/sum → PV 累加`，得分矩阵不物化到 host；彻底删掉 6,580 次 bmm + 1,280 次 softmax + 5 s host softmax 与 `_matmul` 5.5 s copy。
- 先做数值对拍（对当前 host softmax 路径），再接入 `execute` 的注意力模式识别与回退；支持因果 mask 预留（SDXL 无 mask，但为 LLM/其他架构保留）。
- 预期：attention 调用数 7,860 → ~1,000 以内；高分辨率 self-attn 从当前各块中的大头降到可接受比例。

### Z41-4 零拷贝链、BF16 舍入与调度收口

- 超级内核之间优先复用 USM 缓冲区/静态权重 feed，减少 `Graph.run` 输入 copy_ 6.36 s 与 `_fast_copy` 5.49 s；
- BF16 RNE 收敛为更少张量（只在内核段边界或大张量批量处理），并评估 torch int32 位运算原地 RNE（减少 f32→f16→f32 双向拷贝）；保留逐位精确回退开关；
- `execute` 自身 10.28 s 逐项压：缓存策略选择结果、减少 scratch 分配/保护表查询、避免在热循环里重建 Python tuple/dict。

### Z41-5 f16 矩阵/卷积硬件路径评估（决定能否稳定 20 s）

- 若 Z41-1 证明 f32 大 tile 峰值上限不足 500–550 GFLOPS：在保持「BF16 语义」前提下测试 f16 输入 + f32 累加 kernel。SDXL 的 BF16 舍入后值若落在 f16 规格化范围内且无溢出，f16 表示对 BF16 值逐位无损（BF16 7 位尾数 ≤ f16 10 位尾数），仅极小值 (<2^-14) 可能 flush；运行时按张量检查范围，异常/尾部走 f32 路径。
- 精度门禁必须过：真实 1080 输出与当前路径 cos/maxabs 达标、8 步图视觉一致、0 回到 `compile_calls>0`；若精度不达标或硬件无收益则明确否决并记录。

### 里程碑与验收

| 里程碑 | 目标（1080×1920 BF16 稳态单步） | 验收 |
|---|---|---|
| M1（Z41-2 后） | **< 60 s** | `compile_calls=0`、无 `npux.vcl`/compiler backend、cos/maxabs 过门禁、900×900/1080P 任意形状 smoke 通过 |
| M2（Z41-3 后） | **< 35 s** | 同上 + HUD/profile 复测 host≤15 s、kernel calls ≤8k |
| M3（Z41-4/5 后） | **20–30 s** | 同上 + 8 步 ComfyUI 实机图验收与门禁回归 |

## 8. 约束与风险

- **不破坏三原则**：所有新增 tile/超级内核都是算子级（hidden/head_dim/tile 尺寸）通用库，不枚举分辨率/固定 shape 桶；任意形状、任意权重、用户首次 `compile_calls=0` 不变；非热架构/形状必须自动回退现有路径。
- **数值口径**：融合会改变中间舍入点；每个融合路径都必须与当前逐算子 BF16 路径对拍，保留 `NPUX_ZERO_NO_*` 开关回退，验收指标沿用项目阈值（不要求所有路径逐位一致，但逐位路径必须可复现）。
- **内存与构建体积**：FFN 超级内核权重端口大（1280×5120 tile 可达 26 MB），需确认 3720 graph/USM 端口上限；必要时拆成 val/gate 两段或更小 tile。内核库当前 516 blobs / 495 MB，新增内核后需重新标定 manifest/构建时间。
- **时间预期管理**：20 s 是「超级内核 + 零拷贝 + 可能的 f16 矩阵路径」组合后的冲刺目标，不是眼前小改动能直接兑现；M1 60 s 与 M2 35 s 是硬里程碑，达不到就记录负结果并调整，不空口承诺。

## 9. 下一步

立即执行 **Z41-1**：跑 `_z41_matmul_peak.py` 标定 NPU3720 f32/f16 大 tile 峰值与单次调用固定开销，产出第一版融合正确性对比脚本；根据峰值结果决定 M=2048/4096 内核与 f16 路径的投入优先级，然后进入 Z41-2。

## 10. Z41-1a 峰值探测首批实测（2026-12-24）

脚本 `artifacts/_z41_matmul_peak.py`（开发期 `NpuBackend.compile_blob` 临时编译，不改 manifest；`Runtime().load` 运行）。每档先测普通 `ng.run(feeds)`（含 x/w/b feed 与输出 copy 的 wall），再测 `ng.run({}, prefilled=("x","w","b"), copy=False)`（预填 USM 输入端口，纯 NPU 内核+同步），各 6 次取中位/最好：

| tile (M×K×N) | 纯内核中位 | 纯内核最好 | 纯内核 GFLOPS（中位/最好） | 含 feed+copy 中位 | 含拷贝 GFLOPS（中位） |
|---|---:|---:|---:|---:|---:|
| 1024×640×640 | 2.567 ms | 2.533 ms | 326.8 / 331.2 | 4.143 ms | 202.5 |
| 2048×640×640 | 4.119 ms | 3.941 ms | 407.3 / 425.7 | 6.816 ms | 246.1 |
| 4096×640×640 | 6.329 ms | 5.528 ms | 530.2 / 607.0 | 11.133 ms | 301.4 |
| 1024×640×2560 | 5.908 ms | 5.443 ms | 568.0 / 616.5 | 10.311 ms | 325.4 |
| 2048×640×2560 | 9.394 ms | 8.322 ms | 714.3 / 806.4 | 19.541 ms | 343.4 |
| 1024×1280×1280 | 4.520 ms | 4.410 ms | 742.4 / 760.9 | 6.845 ms | 490.2 |
| 2048×1280×1280 | 7.926 ms | 7.135 ms | **846.6 / 940.5** | 14.418 ms | 465.4 |

关键结论：

1. **NPU3720 f32 MatMul 硬件可达约 0.85–0.94 TFLOPS**（大 K/N/M tile），当前 `(1024,640,640)` 2.567 ms 纯内核只有 331 GFLOPS，说明不是硬件不行，是 tile 太小 + 调用/权重组织方式低效。把 M 从 1024 提到 4096 同 K/N 纯吞吐提升 **1.6–1.8×**；大 K/N（1280×1280、2560 宽）提升 **2.1–2.8×**。
2. **拷贝在 wall 中不可忽视**：M2048 K1280 N1280 纯内核 7.926 ms vs 含 feed+copy 14.418 ms，拷贝占 45%；M4096 K640 N640 纯 6.329 ms vs 含拷贝 11.133 ms（拷贝占 43%）。这正对应全场剖析里 `copy_` 26.55 s 的问题——超级内核融合把中间张量留 NPU/USM 后，这部分能成片消失。
3. **20 s 可行性重估（追加 FFN 超宽投影探测后进一步上修）**：追加 `artifacts/_z41_matmul_peak2.log/.json`（同脚本同口径）实测：`m2048_k2560_n640` 纯内核 8.353 ms = **803–883 GFLOPS**；`m4096_k2560_n640` 10.480 ms = **1281–1288 GFLOPS**；`m4096_k640_n2560` 13.547 ms = **991–1016 GFLOPS**；`m2048_k1280_n5120` 21.834 ms = **1229–1233 GFLOPS**；`m2048_k5120_n1280` 19.828 ms = **1354–1371 GFLOPS**。NPU3720 f32 MatMul 硬件可达约 **1.37 TFLOPS**；按 11 TFLOP 前向，纯计算下限约 **8 s**，20 s 目标只需平均约 40–50% 峰值利用率，**f32 融合路线完全够用**，f16 只保留为可选加分项。但 wall 仍被拷贝吞掉 40–50%（如 `m2048_k1280_n5120` 纯 21.834 ms vs 含 feed+copy 41.693 ms），所以核心仍是减少 host 往返而非堆大 tile。
4. **对 Z41-2 的直接指导（含一次负结果）**：优先新增 M=2048/4096 的 `linear_mtile`（尤其 K=640/N=640、K=640/N=2560、K=1280/N=1280 的热组合），并在超级内核内把同层多个投影/FFN 合并以减少独立 `_call` 次数；权重端口保持运行期可换（现有 `compile_blob` 只是开发期构建预编译通用内核，用户侧仍 `compile_calls=0`）。**Z41-2a 全局自动选大 tile 已试并回退**：把 9 组大 tile（18 内核）合并进 manifest 533 + 更新代价表后，1080 前向 run1 **111.40 s vs 基线 112.42 s（仅 −1.0 s / −0.9%，且 resblock/out 段抖动变慢）**；同时大 K 大 N tile 会被误选进 VAE 2304/1152 等非目标形状，导致 `test_zero_runtime.py` 3 个断言失败。结论：**大 tile 不能全局放开自动挑选**；回退 manifest 到 515、回退代码与测试（`test_zero_runtime.py` 67 passed），后续只在超级内核内部固定/受控使用大 tile。

Z41-1 已完成：峰值首测数据见上，正确性护栏 `artifacts/_z41_compare.py` 已补齐（支持 `.npy/.npz`，输出 cos/maxabs/meanabs/rmse/rel_maxabs 与 pass 判定，自测通过）。下一步进入 Z41-2 内核构建与接入。
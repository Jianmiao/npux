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
## 11. Z41-2 / Z41-3 落地结果（2026-12-24）

### 11.1 实现与数值

- **Z41-2 超级内核（叠加在旧路径之上，未命中自动回退普通链）**：manifest 由 515 增至 529 内核，新增 12 个通用档位：
  `layernorm_gemm`（m1024_k640_n640 / m512_k1280_n1280）、`layernorm_qkv`（同两档）、`layernorm_ffn`（m1024_c640_h2560 / m512_c640_h2560 / m256_c1280_h5120）、`layernorm_ffn2`（m1024/m512_c640_h2560 与 m256/m512/m1024_c1280_h5120）。
- **Z41-3 Flash-style 自注意力**：新增 2 个融合自注意力 tile（b10_m512_n1024_d64、b20_m512_n1024_d64），单内核内完成 QK MatMul → mask Add → ReduceMax → Sub → Exp → ReduceSum → PV MatMul，输出局部 `o/mx/l`，宿主 online softmax 合并 key tiles；任意序列长度由尾部补零 + additive mask 处理，cross attention（n=77）不匹配保持原路径。
- **正确性对拍**：真实 c640（2 blocks, tok=8160）两层 chunk 输出 cos **0.9999998295**、maxabs **0.009507**；真实 c1280（2 blocks, tok=2040）chunk cos **0.9999997369**、maxabs **0.010720**（相对峰值口径通过）；输出 finite，`compile_calls=0`。
- **负结果（已清理）**：尝试 IR `Softmax` 单内核 `flash_softmax`（4 档），大 tile 吞吐虽达 211–281 GFLOPS，但同 tile 精度 rel_l2 0.4–1.5%、同尺寸更慢；未接入 runtime，已从构建脚本与 manifest 移除，manifest 回到 529 并通过 `test_zero_runtime.py` 全绿。

### 11.2 性能（1080×1920 前向）

| 版本 | 前向耗时 | 说明 |
|---|---:|---|
| Z41-0 fresh 基线 | 112.42 s | 无超级内核/Flash |
| Z41-2c（LN/FFN 超核） | 100.306 s | 仅 Z41-2 |
| Z41-3（+ Flash self-attn） | **89.245 s**（profile run1）/ **87.732 s**（sync A/B wall） | transformer 70.397 s、resblock 15.022 s、proj 1.929 s、inout 1.799 s |
| Z41-4 首刀（Flash q 直写 USM prefilled） | watchdog 通过（chunk probe 4.292 s c640 / 1.186 s c1280） | 省去每次 Flash 调用的 1.3MB 级 q 重复拷贝 |

### 11.3 热点与下一步证据

- **c640 单 chunk 内部**（2 blocks, tok=8160, bf16_round=True，约 4.30 s）：`Graph.run` 2.699 s、`_exec_flash_attention` cumtime 2.865 s（自身 host tottime 0.414 s + `_flash_key_tiles` 0.208 s + `copy_` 约 0.478 s）、12 次 `_matmul` 0.462 s、`_bf16_round_f32` 0.285 s、execute 自有循环 0.145 s。即 Flash 自注意力仍占 chunk 约 2/3，其中 NPU kernel ≈2.2 s、host merge/key tile/copy ≈0.7–1.1 s；cross attention 合计约 0.26 s/chunk（c1280 约 0.14 s/chunk）。
- **全量 c1280 chunk 慢于独立 probe 的原因已定位**：每轮流式 f32 权重都是新数组，跨 chunk 无法命中 Graph 静态 feed 缓存，需重新把 ~256 MB 权重拷入 USM。chunk probe 加 `--fresh-weights --flip-round` 后：c1280 1.091→1.359 s（+0.23–0.27 s/次），c640 4.431 s（+0.15 s）；全前向 30 个 c1280 + 5 个 c640 chunk 合计约 **8–9 s 纯权重新鲜度开销**。
- **f16 硬件路径探针（`_z41_f16_hot_probe.py`，未改 manifest）**：真实热超核 f16 对比 f32 单核精度与吞吐：

| 内核 | f32 ms | f16 ms | 加速 | f16 cos（单核） | rel_peak |
|---|---:|---:|---:|---:|---:|
| layernorm_gemm m1024 k640 n640 | 3.912 | 2.479 | 1.58× | 0.9999949 | 0.00041 |
| layernorm_qkv m1024 k640 n640 | 7.536 | 3.907 | 1.93× | 0.9999951 | 0.00039 |
| layernorm_ffn2 m1024 c640 h2560 | 22.728 | 14.702 | 1.55× | 0.9999948 | 0.00060 |
| layernorm_ffn2 m512 c1280 h5120 | 41.511 | 22.493 | 1.85× | 0.9999937 | 0.00126 |

  结论：f16 权重 + f16 激活 + f16 输出在单个超级内核上精度余量充足（cos≈0.999994，相对峰值≈1e-3），吞吐 1.55–1.93×。但端到端采用还需处理激活 f32↔f16 转换、f16 权重常驻（可直接复用 5GB f16 预排版权重，消除每 chunk f32 转换与 fresh feed 拷贝）、跨 kernel 误差累积、plain linear 与 conv 的 f16 变体。**下一阶段主线：Z41-5 f16 热路径（超核 + linear + conv）+ Z41-4 host 收口（Flash online merge、权重 freshness 消除）+ Flash no-mask full-tile 内核，向 M1/M2 推进。**

### 11.4 当前测试状态

- `tests/test_zero_runtime.py`：**67 passed**（manifest 529 断言与 Flash/LN 超核路径）。
- 全量 pytest 日志：`artifacts/_z41_full_pytest.log`（随提交记录最终状态）。

## 12. Z41-5 / Z41-6 / Z41-7 落地结果（2026-12-24，1080 零编译 86.6→32–35 s）

### 12.1 实现要点

- **Z41-5 f16 常驻权重与矩阵/卷积热路径**：ZeroSDXLUNet 首次建图时把线性/卷积权重预排版为 `float16` 常驻（1080 共 4.46 GB，预排版约 6.3 s），激活按逐算子 BF16 RNE 语义在 host f32 承载；线性层走 `linear_mtile_*_f16`，LayerNorm+QKV/FFN/Gemm 走 f16 超级内核，卷积走 24 个 `conv2d_f16_*` 原生 tiled 卷积内核（不再把 f16 权重临时转 f32）。任意形状/任意权重未命中 f16 档位时自动回退原 f32 链，无预编译分辨率桶、用户侧 `compile_calls=0`。
- **Z41-6 Softmax 原语融合注意力（混合布局）**：4 个 `flash_attn_sm_f32_*` 内核重建为 token-major K/V 输入 `(1,n,b,d)` + head-major Q `(1,b,mq,d)`，图内 `Transpose/Reshape` 由 VCL 融合进 MatMul；输出为 token-major `(1,mq,b,d)`，宿主逐 query tile 拷贝/写回均为整块连续内存，避免非连续 Q/K/V 视图跨步拷贝。
- **Z41-7 舍入/调度/权重快路径收口**：
  - 纯视图算符（`Identity/Reshape/Transpose/Squeeze/Unsqueeze/Flatten/Concat`）在输入均已完成 BF16 RNE 时不再重复整块舍入；Flash 输出对底层连续 `out_tm` 做保布局原地 RNE 并标记完成。
  - 修复 `zero_runtime.py` 缺失的 `import weakref`（`_bf16_done` 弱引用缓存），`execute` 每轮重置完成表；`_ProtectedVals` 过期区间与 USM span 保护生效，避免原地舍入写坏共享内核输出。
  - `affine_conv_plan` 遇到 f16 权重时跳过只接受 f32 权重的旧融合，改走 GN(+SiLU) → f16 tiled Conv → 残差 Add 的通用快路径，避免每 chunk 复制整块 f32 权重。
  - `_linear_f16` 的零 bias scratch 只首次清零，满 tile 不再无条件清零 `act` 暂存；Flash 输出写回改走 `_fast_copy`（≥1 MiB 走 torch 并行 copy）。
  - f16 ffn2 的 LN 参数/偏置/激活只在进入内核前转 f16，权重直接消费预排版视图（零转置/零拷贝）。

### 12.2 性能（1080×1920、136×240 latent、BF16、Hyper@0.8、`compile_calls=0`）

| 里程碑 | 稳态前向耗时 | 相对基线 | 说明 |
|---|---:|---:|---|
| Z41-0 fresh 基线 | 112.42 s | 1.00× | 无超级内核 / Flash / f16 权重 |
| Z41-3 超核 + Flash online | 89.245 s（run1）/ 87.732 s（sync A/B） | −21% | f32 权重 |
| Z41-5 超核 + SM 融合注意力 + f16 常驻权重 | 86.642 s | −23% | f32 原生 conv 仍在 |
| Z41-6 f16 原生 tiled Conv | 43.806 s | −61% | transformer 33.67 s、resblock 等约 10 s |
| Z41-7 混合布局 SM 注意力 + 舍入/宿主收口 | **34.454 s**（首轮）/ **32.920 s**（第二轮 cProfile） | −69% | `_z41_7_1080_res16.log`、`_z41_7_1080_prof2.log` |
| Z41-7 追加线性 scratch / 输出拷贝优化 | **35.312 s**（首轮）/ **32.129 s**（暖跑） | **−69%～−71%** | `_z41_8_1080_res17.log`（系统波动约 ±1 s；暖跑刷新最好值） |

- 最新完整前向（`_z41_8_1080_res17.log`）：`plan_build 85.58 s`，`run1 35.312 s / run2 32.129 s`，输出 `(1,4,136,240)` `finite=True`，`runtime_stats.compile_calls=0`、`graphs_loaded=51`、`kernel_calls=3362/轮`。
- 分段（最新 run2）：`transformer_layers 24.805 s`、`resblock_conv 5.773 s`、`proj_linear 0.944 s`、`inout_conv 0.551 s`。
- cProfile 热点（`_z41_7_1080_prof2.pstats`，run2 32.92 s）：NPU `Graph.run` 主体约 24.3 s；host 主要还剩 `copy_` 4.28 s（Graph feed 0.98、BF16 RNE 1.09、f16↔f32 1.27、`_fast_copy` 0.89）、`execute` 循环 0.69 s、`_exec_flash_attention` host 约 1.1 s、`_wide_affine` broadcast fill/copy 约 0.5 s。
- **仍未达 30 s 门槛**：当前暖跑 32.13 s，距 30 s 还差约 2.1 s。attention 仍是第一大块（约 11 s，受 d=64、大 score 矩阵带宽/小 K 维限制），其次为 FFN2 超核约 4.2 s、resblock GN+Conv 约 5.8 s、linear 约 3.1 s。

### 12.3 数值与回归验证

- c640 两层 chunk（tok=8160，f16）：runs 1.782–1.834 s，`cos=0.99999513`、`rel_peak=0.0133`、`maxabs=0.078125`，finite；c1280（tok=2040）：runs 0.487–0.494 s，`cos=0.99999505`、`rel_peak=0.01676`、`maxabs=0.09375`，finite。chunk 随机权重下 `rel_peak` 略超 1e-2（1.3–1.7e-2），cos 稳定在 0.999995 级别，是否按相对峰值口径接受作为 f16 路径开放决策点记录。
- 完整 64×64 latent 整网 f16 快路径 vs `NPUX_ZERO_F16=0` f32 回退路径（`_z41_9_acc64_*.log`，`_z41_compare.py`）：`cos=0.99999573`、`rel_peak=0.004587`（<1e-2，pass）、`maxabs=0.015625`（>1e-2，绝对值在阈值边缘；按相对峰值口径 pass）。f32 回退前向 24.81 s、f16 快路径 12.57 s（同 64×64）。
- `tests/test_zero_runtime.py`：**67 passed**（manifest 573 内核含 4 个 `flash_attn_sm_*`、LN/FFN 超核断言全绿；日志 `artifacts/_z41_8_pytest_runtime.log`）。
- 尚待补：1080×1920 整图 f16 vs f32 输出对拍未跑（仅 64×64 整网 + 真实 c640/c1280 chunk）；ComfyUI 实机 8 步验收与全量 pytest 另行补跑。

## 13. Z41-10 ～ Z41-16 落地结果（2026-12-25，零编译 1080 稳态进入 28 s 档）

### 13.1 实现要点

- **Z41-10 ～ Z41-13**：f16 路径补齐 2048 行线性 tile、向量化 bias f16 超核与线性核；`torch_export.py` 修复 `chunk` split 虚拟吸收问题；f16 常驻权重预排版与混合布局注意力在真实 1080 流程中收口。
- **Z41-14**：f16 affine+SiLU+3×3 Conv 融合档（12 组通道对，运行期 f16 端口）；f16 权重不再每 chunk 转 f32；后续保存的 FFN2 残差融合超核经实测改为**默认不启用**（见 13.2 精度根因）。
- **Z41-15**：`_bias_vec16` 以 `(1, nt)` 向量偏置端口替代 `mt×nt` 偏置矩阵展开；cross-attn 增加 `nk=80` 档（ctx=77 不再补到 128）；Flash Q 缩放与 Q 拷贝合并为单趟乘法；f16 线性层 `x` 的 f32→f16 转换跨 N tile 复用；FFN2 超核宿主直写 USM `x` 端口。
- **Z41-16**：宿主快路径收口——大张量纯 Add 走 host torch `add(out)`、非激活逐通道仿射（GN 归约后的 affine）走 host torch `mul/add_`、大张量 GroupNorm 均值/有偏方差走 host torch `mean/var`；三者均为任意形状通用路径，不绑定分辨率。另修复 `_wide_affine` 中误写 `tm.add_` 导致回退的问题。
- **精度根因与修复（Z41-16）**：`_exec_ln_ffn2_fused_f16` 的残差融合分支把 `x` 写入了非残差 `fgraph` 的 `input_array("x")`，却以 `_prefilled=("x",)` 调用独立的残差 `rgraph`（其 `x` 端口从未填充），导致整网 f16 在 FFN2 处严重失真（64×64 对 f32 `cos=0.951`）。修复为使用 `rgraph.input_array("x")`；同时关闭 FFN2 残差折入（保留独立 Add 与逐算子 BF16 RNE 舍入语义），最终 f16/f32 整网对齐。

### 13.2 性能（1080×1920、136×240 latent、BF16、Hyper@0.8、`compile_calls=0`）

| 里程碑 | 稳态前向耗时 | 说明 |
|---|---:|---|
| Z41-15 基线 | 30.363 s | `_z41_15_1080.log` |
| Z41-16d（host Add/affine/GN 快路径） | 29.072 s | `_z41_16d_1080.log`，run2 |
| Z41-16e（修复 FFN2 残差缓冲 + 关闭残差折入） | **28.893 s** | `_z41_16e_1080.log`，run2；run1 32.180 s，chunk 合计 28.841 s |

- Z41-16e 分段：`transformer_layers 23.339 s`、`resblock_conv 4.537 s`、`inout_conv 0.537 s`、`proj_linear 0.428 s`；`compile_calls=0`，`kernel_calls=4628`。
- 同一口径 f32 回退 1080 前向 62.539 s（`_z41_16e_acc_f32.json`）。

### 13.3 数值与回归验证

- 64×64 latent 整网 f16 vs 当前 f32：`cos=0.99999642`、`rel_peak=0.00340`、`maxabs=0.01172`，pass（`_z41_16_acc64_f16_fix1.npy` 对 `_z41_16_acc64_f32.npy`）。
- **1080×1920 整网 f16 vs 当前 f32**：`cos=0.99999703`、`maxabs=0.01171875`、`rel_peak=0.002907`，**pass**（`_z41_16e_acc_f32.npy` vs `_z41_16e_acc_f16.npy`，`_z41_16e_acc_compare.json`）。
- `tests/test_zero_runtime.py` + `tests/test_z6_zero_unet.py` + `tests/test_torch_export_poc.py`：**115 passed**（`_z41_16_pytest_final.log`）；全量 `pytest -q` 已完成，退出码 0（`_z41_16_pytest_all.log`）。
- 历史 Z41-9 参考（`_z41_9_acc64_*.npy`）与当前版本存在约 `cos=0.99956 / rel_peak=0.055` 的漂移，已定位与本轮 f16 残差缓冲故障无关，属于 Z41-9 之后共享路径的数值口径变化；当前版本自身的 f16/f32 整网对拍满足验收阈值。

### 13.4 ComfyUI 零编译实机 8 步验收（1080×1920，BF16，Hyper@0.8）

- 用独立配置 `artifacts/_npux_config_z41_zero.json`（`npu_unet_backend=zero`、`zero_unet_weight_mode=bf16`、`zero_hybrid_stop_after=input_blocks.3`）经 `NPUX_PLUGIN_CONFIG` 启动 ComfyUI；正式部署的 `npux_config.json` 未改动。prestartup 日志确认 `backend=zero`、zero-only（无 legacy 池/VCL 图），`pool=0.0MB resident=0`。
- NPU+GPU、`clip=GPU-only / vae=GPU-only`（按 Z39 默认分工）：首次 8 步 `wall=182.14 s`（含权重装载与 4 个前缀 chunk 的懒建图），暖机复跑（增加一个 `RepeatLatentBatch(amount=1)` 直通节点改变图签名避免 KSampler 缓存命中）`wall=129.62 s`；采样稳态 `14.1–14.6 s/步`，其中 `NPUprefix 0.72–0.80 s`、`GPUneg 7.1–7.3 s`、`GPUsuffix 7.1–7.3 s`。输出 `1080×1920` 图像质量正常（`artifacts/_z41_16e_comfy_zero_1080_bf16_8step.png` / `..._warm.png`，日志 `_z41_16e_comfy_zero_cold.log` / `_z41_16e_comfy_zero_warm.log`、`artifacts/layout/_comfy_plugin_z41_zero.log`）。
- 对照：正式部署配置未写 `npu_unet_backend`，按默认走 `legacy`（VCL 预编译图 + 共享池）；同机同 workflow 实测首次 `143.79 s`、暖机 `111.73 s`（8 步约 12 s/步，采样 `NPU prefix(out1)+GPU suffix`）。zero 路径当前 hybrid 切分只让 NPU 承担 4 个轻量卷积前缀（GPU 承担全部 transformer），因此端到端仍比 legacy 慢约 16%，但保持了零 VCL/零编译、任意尺寸和任意权重；后续若继续压缩，需要让 NPU 分担更多 transformer 子块（不能靠枚举分辨率桶）。

### 13.5 Z41-17 宿主热路径收口（2026-12-25）

- **f16 输出合并 BF16 舍入**：`zero_runtime.py` 新增 `_exec_bf16_round` / `_write_f16_to_f32_bf16` / `_emit_f16_to_f32`。f16 内核输出原路径为 f16→f32 一次写回、execute 再 f32→bf16→f32 两趟；f16 值在 f32 中可精确表示，直接 f16→bf16→f32 两趟写回与两段舍入逐位一致（有限值），省一趟大张量读写。覆盖 `_exec_ln_gemm_fused_f16`、`_exec_ln_qkv_fused_f16`、`_exec_ln_ffn2_fused_f16`、`_linear_f16`、`_conv2d_tiled_native` 的 f16 输出；输出对象标记 `_mark_bf16_done`，execute 跳过重复舍入。`affine_conv_plan` 分支原先不显式逐算子 BF16 舍入，`affine is not None` 时保持原口径不提前舍入，避免 f16/f32 语义分叉。
- **tiled Conv 边界条带并行填充**：`_fast_fill_bcast` 在条带 ≥16384 元素时走 torch 广播 `copy_`，替代 numpy 单线程广播赋值；用于 `_conv2d_tiled_native` 的 `_fill_boundary_canvas` 四边条带。`_fill_boundary_canvas` cProfile 自耗时 0.652 s → 对应 resblock_conv 分桶由 4.537 s 降到 3.613 s。
- **实测（1080×1920，BF16，Hyper@0.8，`compile_calls=0`）**：`_z41_17d_1080.json`：run1 31.445 s、run2 **28.558 s**、run3 **28.652 s**，last_chunk_sum 28.602 s；分段 `transformer_layers 24.058 s`、`resblock_conv 3.613 s`、`inout_conv 0.489 s`、`proj_linear 0.443 s`。相对 Z41-16e（28.893 s）稳态再有约 0.3 s 净收益，resblock 分桶约 −0.9 s（系统 ambient 波动约 ±0.5 s）。
- **bitwise 与精度**：Z41-17 输出与 Z41-16e f16 输出逐位一致（`_z41_17_acc_f16.npy` / `_z41_17d_acc_f16.npy` vs `_z41_16e_acc_f16.npy`）；`_z41_17d_acc_compare.json` 对 f32 参考 `cos=0.99999703`、`maxabs=0.01171875`、`rel_peak=0.002907` pass。64×64 输出与 Z41-17 前逐位一致，稳态 10.725 s → 9.951 s。
- **回归**：`tests/test_zero_runtime.py tests/test_z6_zero_unet.py tests/test_torch_export_poc.py` 115 passed（`_z41_17_pytest_subset.log`），退出码 0。
- **Attention 瓶颈探查（记录，未改 manifest）**：内核级 trace（`_tmp_trace_kinds.py`）1080 前向 NPU `_call` 合计 22.18 s，其中高分辨率 self-attn `flash_attn_sm_b10_m512_n8192_d64` 160 次共 6.09 s、中分辨率 `flash_attn_sm_b20_m1024_n2048_d64` 120 次共 4.30 s、全部 cross-attn 约 0.62 s，attention 合计 11.0 s。探针显示纯 QK MatMul `[10,512,64]×[10,64,8192]` 中位 ~33 ms，d=32/64/128/256 耗时 32.5/33.4/35.8/44.8 ms（输出 168 MB score 的写回/材料化主导，非单纯 FLOPs）；SM 融合全核 38.07 ms。f16 SM 全核 35.49 ms（仅 −6.8%，含转换后收益更小）；缩小 mq（256/128）或 nk（4096/2048/1024）吞吐反而下降；b10 mq1024 nk8192 f16 编译挂起（120 s 未出核，已终止）。结论：attention 要再下一层需减少 score 矩阵外部材料化或换硬件执行单元，不能靠继续调 tile。
- **Attention 输出组装合并 BF16 舍入**：`_exec_flash_attention` 的 SM 分支原来先把每个 query tile 的 f32 内核输出 `_fast_copy` 到 `out_tm`，execute 再对整块做 f32→bf16→f32 两趟舍入。新增 `_write_f32_to_f32_bf16` / `_emit_f32_to_f32`，在写入 `out_tm` 时直接完成 BF16 RNE（省掉对目标整块的一次回读），返回前 `_mark_bf16_done`。输出与改前逐位一致（`_z41_17c_acc64.npy` vs `_z41_17b_acc64.npy`、`_z41_17f_acc_f16.npy` vs `_z41_17d_acc_f16.npy` 均 bitwise equal）；1080 实测 `_z41_17f_1080.json` run1 30.906 s、run2 28.619 s、run3 **28.455 s**（last_chunk_sum 28.403 s）。

### 13.6 Z41-18 无 mask Add 的 Q/K 额外维掩码注意力（2026-12-25）

- **问题定位**：Z41-17 内核级 trace 显示 self-attn 的 `flash_attn_sm_b10_m512_n8192_d64`（160 次 6.095 s）与 `flash_attn_sm_b20_m1024_n2048_d64`（120 次 4.327 s）仍是最大单类热点；带 mask 内核在 MatMul 后对整张 score 矩阵执行一次 `Add(mask)`，而无 mask 版本单核约 25 ms、带 mask 约 38 ms。目标是在不枚举分辨率桶、任意形状通用的前提下消除这次整矩阵 mask 写读。
- **方案**：`_flash_attn_sm_kernel(..., with_l=True)` 生成 `flash_attn_sml_*`：Q 尾维扩为 `d+1` 且恒定填 `-1e4`，K 尾维扩为 `d+1`（真实行填 0、补零行填 1，前 d 维补零行为 0），V 保持 d 维，输出保持 d 维。真实 key 的 score 不变，补零 key 的 score 为 `-1e4` 在 Softmax 内下溢为 0，等价于原 `-1e30` mask，但内核不再对 score 做整矩阵 Add，也不需要输出 `l` 或宿主除法。`zero_runtime.py` 新增 `_flash_sm_l_opts` 解析并优先选择同 `nk` 档位的 sml 内核；K 缓冲仅写真实行与补零尾行（`n<nk` 时才清尾行），Q/V 仍走原填充路径；输出含非有限值时回退同档 masked 内核。
- **已否决的中间方案**：`ReduceSum(p, axes=[2])` 求真实 key 占比 `l` 实际恒约为 1（Softmax 权重总和），不能作为占比，曾导致 80 个 tile 回退、稳态变慢到 29.5–29.7 s 且精度未过门禁；V 额外指示列可正确得到 `l` 但需宿主除法和额外输出列，单核慢于最终方案；`Mul(p, kmask)+ReduceSum` 触发进程 `0xC0000005` 崩溃；`BIG=1e9` 的 Q/K 掩码会导致 NaN，`1e4` 稳定。
- **内核库**：manifest 597 → **599** 内核，新增 `flash_attn_sml_b10_m512_n8192_d64`（blob 1,858,656 B，编译 32.0 s）与 `flash_attn_sml_b20_m1024_n2048_d64`（blob 2,286,640 B，编译 5.5 s）；`build_zero_kernels.py` 增加 `_FLASH_ATTN_SML_TILES`。
- **实测（1080×1920、136×240 latent、BF16、Hyper@0.8、`compile_calls=0`）**：`_z41_18b_1080.json`（含 K-tail 宿主拷贝优化的最终代码）run1 28.064 s、run2 **25.321 s**、run3 **25.171 s**，last_chunk_sum **25.120 s**；相对 Z41-17f（28.455 s）稳态提升约 **3.3 s / −11.6%**。分段：`transformer_layers 20.403 s`（前值 23.777 s）、`resblock_conv 3.714 s`、`inout_conv 0.520 s`、`proj_linear 0.483 s`。`vcl_loaded=false`、`compiler_backend_loaded=false`；`per_kind` 中 `flash_attn_sml_b10_m512_n8192_d64=480`、`flash_attn_sml_b20_m1024_n2048_d64=360`，同档 masked self-attn 未出现（回退 0 次）。
- **数值**：`_z41_18b_acc_f16.npy` 对 f32 参考 `_z41_16e_acc_f32.npy`：`cos=0.99999703`、`maxabs=0.01171875`、`rel_peak=0.002907`，**pass**；对 Z41-17f 输出 `_z41_17f_acc_f16.npy` 及 Z41-18 早期输出 `_z41_18_acc_f16.npy` 均 `cos=1.0 / maxabs=0.0`，**逐位一致**。64×64 整网实测 `_z41_18_acc64.json` run2 8.642 s（前值 9.901 s），对 f32 参考 `cos=0.99999651`、`rel_peak=0.003394` pass，与 `_z41_17c_acc64.npy` 逐位一致。
- **运行时微基准**（`_z41_18_sml_bench.log`）：整次 attention 调用 sml vs masked：b10 m8160 422–431 ms vs 626.5–626.8 ms；b20 m2040 50–54 ms vs 81.9–83.4 ms；b20 m510 24.6–26.7 ms vs 41.1–41.8 ms。
- **回归**：`tests/test_zero_runtime.py` 更新 manifest 断言为 599 并加入两个 sml 内核名；新增 `test_z41_18_maskless_qk_bias_attention_matches_mask` 验证 sml 选项解析、同档 masked 输出逐位一致与 `compile_calls=0`。子集 `tests/test_zero_runtime.py tests/test_z6_zero_unet.py tests/test_torch_export_poc.py` 116 项全部通过（退出码 0，`_z41_18_pytest_subset.log`）；全量 `pytest tests -q` 退出码 0（`_z41_18_pytest_all.log`）。
- **ComfyUI 零编译 1080×1920 8 步端到端复跑**（配置 `artifacts/_npux_config_z41_zero.json`：`npu_unet_backend=zero`、`zero_unet_weight_mode=bf16`、`zero_hybrid_stop_after=input_blocks.3`，NPU+GPU 下 `clip=GPU-only / vae=GPU-only`）：冷启动 `wall=168.47 s`（前值 182.14 s），暖跑（换 seed 20261215 使 KSampler 重新执行，模型/CLIP/VAE 缓存命中）`wall=126.25 s`；采样稳态约 `14.0 s/步`（其中 `NPUprefix 0.63–0.74 s`、`GPUneg ~7.0 s`、`GPUsuffix ~7.0 s`）。输出 `artifacts/_z41_18_comfy_zero_1080_bf16_8step.png` 与 `..._warm.png`，日志 `_z41_18_comfy_zero_cold.log` / `_z41_18_comfy_zero_warm.log`、插件日志 `artifacts/layout/_comfy_plugin_z41_zero.log`。该配置 NPU 仅承担 4 个前缀 chunk，因此端到端收益主要来自建图/加载阶段且受 GPU 波动影响，核心验证为全链路成功、输出正常。
- **后续可评估**：cross-attn 的 `nk=80` 档仍走带 mask 的 `flash_attn_sm_b10_m1024_n80_d64`（240 次）与 `b20 n80`（360 次），trace 前值合计约 0.625 s，尚未套用 sml 方案。

### 13.7 Z41-19 FFN2 大 M 档、cross-attn nk=80 无 mask 与宿主热路径（2026-12-25）

- **FFN2 大 M 档 `m=2048`**：探针实测 `c=1280,h=5120` 的 f16 FFN2 单次 `m=2048` 为 45.14 ms，两次 `m=1024` 合计 54.52 ms（约 −17%，逐位一致）；`c=640,h=2560` 的 `m=2048` 更慢未接入。`build_zero_kernels.py` 在 `_EXTRA_LN_FFN2_TILES` 注册 `layernorm_ffn2_m2048_c1280_h5120`（f32→f16 孪生），运行时 `_ln_fused_cost` 补 `layernorm_ffn2_m2048_c1280_h5120: 69.0`，`_pick_tile(..., allow_pad=True)` 仅用于 FFN2，行数为 2040 时用 2048 tile 零填充一次完成。trace 中该核每前向 60 次、合计 2.896 s（旧 m1024 为 120 次、3.630 s）。
- **cross-attn `nk=80` 无 mask 档**：`_FLASH_ATTN_SML_TILES` 新增 `(10,1024,80,64)`、`(20,1024,80,64)`，避免 ctx=77 补到 128 的浪费；微基准 b10 `2.420 ms vs 3.658 ms`、b20 `3.946 ms vs 5.330 ms`，输出与 masked 版本 `maxabs=0.0`。
- **attention 宿主跨步拷贝优化**：`_exec_flash_attention` 的 `sm_l` 分支原先对 `d+1` 尾维非连续视图做 numpy 切片赋值/乘法，改走 torch `copy_`/`mul`（`_fast_copy_scale`）；`_exec_flash_attention` cProfile 自耗时 1.413 s → 0.326 s。对应 `_z41_19c_trace.log`：`flash_attn_sml_b10_m512_n8192_d64` 160 次 3.982 s、`layernorm_ffn2_m2048_c1280_h5120_f16` 60 次 2.896 s、`flash_attn_sml_b20_m1024_n2048_d64` 120 次 2.198 s、`layernorm_qkv_m512_k1280_n1280_f16` 240 次 1.252 s。
- **宿主转换再收口**：`_linear_f16` 尾 tile 仅写/清实际行与尾部列，避免每次整块 5.2 MB `fill(0)`；微基准显示 torch f16→bf16 直接转换约 0.921 ms/2.6M 元素、f16→f32 0.168 ms、f32→bf16 0.143 ms，`_write_f16_to_f32_bf16` 改为 f16→f32→bf16→f32 快路径（约 0.567 ms，1.94×），对全 65536 个 f16 位型验证有限值/Inf 逐位一致、NaN 仍为 NaN。
- **实测（1080×1920、136×240 latent、BF16、Hyper@0.8、`compile_calls=0`）**：`_z41_19d_1080.json` run1 26.254 s、run2 23.579 s、run3 **23.404 s**，last_chunk_sum **23.348 s**；相对 Z41-18 的 25.171 s 再快约 **1.77 s / −7.0%**。分段：`transformer_layers 18.715 s`、`resblock_conv 3.665 s`、`proj_linear 0.444 s`、`inout_conv 0.524 s`。
- **精度**：`_z41_19d_acc_f16.npy` 与 `_z41_19c_acc_f16.npy` 逐位一致（`cos=1.0 / maxabs=0.0`），对 f32 参考保持 `cos=0.99999703`、`maxabs=0.01171875`、`rel_peak=0.002907` pass。
- **内核库**：manifest 601 → **603**（FFN2 m2048 f32/f16、cross-attn nk=80 b10/b20 sml）；`tests/test_zero_runtime.py` 断言更新为 603。
- **已探测未采用**：QKV `m=2048`（19.553 ms vs 4×m512 19.346 ms）、LN+Gemm `m=2048`（12.762 ms vs 4×m512 11.422 ms）均无收益，保留 `m=512`；f16 `b20 m1024 n2048` attention 19.798 ms 慢于 f32 ~18.3 ms；`b10 mq1024 nk8192` f16 探针单 tile 39.872 ms（8 tile 约 319 ms vs 当前 16×m512 约 398 ms），已单独编译验证但与 f64 参考 `cos=0.9999954 / maxabs=1.25e-4`，尚未接入 manifest/运行时，留待后续评估全模型精度门禁后再决定。
- **回归与验收**：子集 `tests/test_zero_runtime.py tests/test_z6_zero_unet.py tests/test_torch_export_poc.py` 116 passed（`_z41_19_tests_subset.log`）；全量 `pytest tests -q` 退出码 0（`_z41_19_tests_full.log`）。
- **ComfyUI 零编译 1080×1920 8 步复跑**（同 Z41-18 配置 `artifacts/_npux_config_z41_zero.json`）：冷启动 `wall=169.52 s`、暖跑（seed 20261215）`wall=127.66 s`；采样稳态约 `14.0–14.2 s/步`（`NPUprefix 0.63–0.78 s`、`GPUneg ~7.0 s`、`GPUsuffix ~7.0 s`），全链路成功、输出正常（`_z41_19_comfy_zero_1080_bf16_8step.png` / `..._warm.png`，日志 `_z41_19_comfy_zero_cold.log` / `_z41_19_comfy_zero_warm.log`、`_z41_19_comfy.out.log`；测后 8188 已停止监听）。

### 13.8 Z41-20 f16 长序列大 query tile 注意力（2026-12-25）

- **问题定位**：Z41-19d 内核级 trace 中 `flash_attn_sml_b10_m512_n8192_d64` 仍是单类最大热点：1080 前向 160 次、合计 3.982 s（24.89 ms/次），对应 c640 顶层 self-attn 的 8160 个 token 被切成 16 个 query tile。此前的 f16 探针（`b10 mq1024 nk8192`）单 tile 39.87 ms，8 tile 约 319 ms 优于 f32 的 16×24.89≈398 ms，且与 f64 参考对齐良好，但尚未接入 manifest 与运行时。
- **方案**：`bench/build_zero_kernels.py` 新增 `_FLASH_ATTN_SML_F16_TILES=[(10,1024,8192,64)]`，以 `float16` 编译 `flash_attn_sml_f16_b10_m1024_n8192_d64`（kind `flash_attn_sml_b10_m1024_n8192_d64_f16`，端口 `q=(10,1024,65) k=(1,8192,10,65) v=(1,8192,10,64) → o=(1,1024,10,64)`）。`zero_runtime.py` 新增 `_flash_sm_l16_opts` 按 manifest dtype 分流；`_flash_attn_match` 仅当同 `nk` 档存在 mq 更大的 f16 选项且 `m > f32_mq` 时启用 f16（短序列仍走 f32 小 tile，任意 m 自动分块）；`_exec_flash_attention` 新增 `f16_attn` 分支：K/V 用 `_write_f32_to_f16` 直接写入补齐后的 f16 端口（K 真实行尾列 0、补零行尾列 1，Q 尾列 `-1e4` f16），Q 走 torch 拷贝/缩放，输出经 `_emit_f16_to_f32` 一步完成 f16→f32+BF16 RNE；若 f16 输出非有限，整次递归退回同档 masked f32 路径重算，避免跨 query tile 宽度拼接（已用强制 NaN 单测验证回退可用）。
- **内核库**：manifest 603 → **604**；新内核 blob 2,366,864 B，编译 33.379 s（日志 `_z41_20_build_attnf16.log`，备份 `manifest.json.bak_z41_20_pre_attnf16`）。
- **实测（1080×1920、136×240 latent、BF16、Hyper@0.8、`compile_calls=0`）**：`_z41_20_1080.json` run1 26.293 s、run2 22.940 s、run3 **22.564 s**，last_chunk_sum **22.511 s**；相对 Z41-19d 的 23.404 s 再快约 **0.84 s / −3.6%**。分段：`transformer_layers 17.960 s`（前值 18.715 s）、`resblock_conv 3.604 s`、`proj_linear 0.421 s`、`inout_conv 0.527 s`。
- **内核 trace（`_z41_20_trace.log`，单次前向）**：`flash_attn_sml_b10_m1024_n8192_d64_f16` 80 次、合计 3.268 s、均值 40.85 ms/次；原 `flash_attn_sml_b10_m512_n8192_d64` 160 次 3.982 s 不再出现；kernel call 合计 16.495 s（run1 22.739 s）。其余 `flash_attn_sml_b20_m1024_n2048_d64` 120 次 2.198 s、`layernorm_ffn2_m2048_c1280_h5120_f16` 60 次 2.888 s、`layernorm_qkv_m512_k1280_n1280_f16` 240 次 1.245 s。
- **数值**：`_z41_20_acc_f16.npy` 对 f32 参考 `_z41_16e_acc_f32.npy`：`cos=0.99999702`、`maxabs=0.013671875`、`rel_peak=0.003391`、`rmse=0.001981`，**pass**（`maxabs_ok=false`，按相对峰值口径通过）；对 Z41-19d 输出 `_z41_19d_acc_f16.npy`：`cos=0.99999900`、`maxabs=0.008789`、`rel_peak=0.002182`，pass（f16 注意力引入微小差异，不要求逐位一致）。
- **回归**：`tests/test_zero_runtime.py` manifest 断言 603→604 并加入 `flash_attn_sml_b10_m1024_n8192_d64_f16`；新增 `test_z41_20_f16_attention_large_tile_matches_f32`（f16 mq1024 vs f32 mq512：cos>0.99999、maxabs<2e-3、compile_calls=0、f16 kind 命中）。相关子集 3 passed（`_z41_20_pytest_attn.log`）；全量 `pytest tests -q` 退出码 0（`_z41_20_tests_full.log`，进度 100%）。
- **Z41-21 预探针记录（未改 manifest）**：b20 self-attn f32 `mq=2048 nk=2048` 探针中位 32.97 ms/2048 行 vs 当前 `mq=1024` 18.31 ms×2=36.62 ms（约 −10%，`_z41_21_attn_b20_mq2048_f32.log`）；b10 self-attn f16 `mq=2048 nk=8192` 83.63 ms/2048 行×4=334.5 ms 慢于 mq1024 的 40.85×8=326.8 ms（否决，`_z41_21_attn_b10_mq2048_f16.log`）；cross-attn `mq=2048 nk=80` b20 10.06 ms vs 3.53×2=7.06 ms、b10 5.36 ms vs 1.70×4=6.8 ms（均更慢，否决）。

### 13.9 Z41-21 多档注意力择优 + mq2048 内核；Z41-22 K/V 转换缓存与 query 分块默认 2048（2026-12-25）

- **Z41-21 多档位与 `b20 mq=2048`**：manifest 604 → **605**，新增 `flash_attn_sml_f32_b20_m2048_n2048_d64`（blob 3,354,920 B，编译 10.283 s，`sha256=fed3a94ebe01...`，`build_zero_kernels.py` 的 `_FLASH_ATTN_SML_TILES` 增加 `(20,2048,2048,64)`）。`zero_runtime.py` 的 sml 解析改为按 `(h,d)->nk->list[(kind,mq)]` 保留多档，`_pick_tile(cands)` 以 `((m+mq-1)//mq*mq, -mq)` 最小化（同一次前向优先选择能整块覆盖 query 的较大 mq），f32 候选不够时仅在 `m>max(f32 mq)` 才用 f16 档；非有限输出触发的整次回退条件扩展为 `f16_attn or fallback_mq != mq`，保证不同 tile 宽度不跨宽度拼接、任意形状可回退 masked f32 重算。修正此前“新内核未命中”的误判：1080 图 `n=m=2040`、`attn_chunk_tokens=1024` 时 `ZeroSDXLUNet._attn` 在图级别先把 query 切成 1024/1016 两段，运行时看到的 m 只有 1024/1016，自然选 mq1024；这是分块逻辑的预期行为而非内核匹配失败。
- **Z41-22 K/V 转换缓存**：`_exec_flash_attention` 每次调用原会重做 K/V 转置、连续化、f32→f16/f32 写入与尾列/补零；同层 query 分块共享同一 K/V 源数组，且同一 kernel kind 的 fgraph 端口跨调用复用。新增 `ZeroCompileRuntime._flash_kv_cache`（`close()` 清空）：按 `kind -> (fgraph, weakref(k_raw), weakref(v_raw), n, h, d)` 校验，命中直接跳过 K/V 转换与填充，弱引用保证源数组释放失效，fgraph 身份校验覆盖图缓存驱逐/重载；fallback 路径在 `k_tm is None` 时惰性重建。新增 `test_z41_22_flash_kv_cache_reuse_and_invalidate`（同 K/V 换 Q 命中缓存输出与清缓存冷写入逐位一致，换 K 失效重写，`compile_calls=0`）。
- **宿主 `_ProtectedVals` 与重复舍入跳过（同批验证）**：`_ProtectedVals` 改为增量区间表维护，避免每个算子重建 spans；execute 的 flash 分支当输出已带 `_mark_bf16_done` 时不再重复 BF16 舍入。相关单测通过。
- **query 分块默认 2048**：`ZeroSDXLUNet(..., attn_chunk_tokens=2048)`、ComfyUI 插件 `zero_attn_chunk_tokens` 缺省值 2048、`npux_config.example.json`、插件 README 与 `docs/usage.md` 同步（显式传 1024/0 仍生效；`tests/test_z6_zero_unet.py` 配置默认断言更新）。这是通用 query 分块阈值，不是分辨率白名单；1080 下 b20 self-attn 整块 2040 行命中 mq2048，b10 self-attn 由 8 段图级分块降为 4 段（kernel 仍 8 个 mq1024 tile）。
- **1080 全前向运行（受驻留进程内存压力污染，不作绝对性能验收）**：`_z41_21b_chunk2048_1080.json`（`--attn-chunk 2048`，3 次）权重加载 280.42 s、plan build 354.77 s、run 36.305 / 31.377 / 31.235 s（last_chunk_sum 31.145 s，`by_kind`: transformer_layers 23.935 s、resblock_conv 5.718 s、inout_conv 0.760 s、proj_linear 0.732 s）；所有 chunk 统一比 Z41-20 慢约 1.35×，同期系统 commit 79–80.6/84.8 GB、ComfyUI/系统常驻占满导致，不可与 Z41-20 的 22.564 s 对比。`per_kind` 确认 `flash_attn_sml_b20_m2048_n2048_d64` 3 次累计 180（60/前向），`b20_m1024_n2048` 不再出现；输出对 f32 参考 `cos=0.99999702 / maxabs=0.013671875 / rel_peak=0.003391` pass（`_z41_21b_chunk2048_acc_compare_f32.json`），对 Z41-20 输出逐位一致 `cos=1.0 / maxabs=0.0`（`_z41_21b_chunk2048_acc_compare_prev.json`）。
- **微基准证据（同环境相对口径）**：`artifacts/_z41_22_attn_host_bench.py` / `.log`，b20 self-attn h=20,d=64,n=2040，8 层数组×8 轮=64 层等价：A `mq1024` 无 KV 缓存 4.059 s；B `mq1024` + KV 缓存 3.308 s（−18.5%）；C `mq2048` 整块 + KV 缓存 3.017 s（相对 A −25.7%）。`artifacts/_z41_22_attn_b10_bench.py` / `.log`，b10 self-attn h=10,d=64,n=8160，2 层×5 轮=10 层等价：A 无缓存 4.789 s；B KV 缓存 3.510 s（−26.7%）。按 1080 前向 60 个 b20 self 层 + 10 个 b10 self 层线性折算，K/V 缓存约省 0.70 + 1.28 = 1.98 s，b20 mq2048 再省约 0.27 s，合计约 **2.25 s/前向**；正式绝对性能仍需在无内存争用的窗口重跑 1080 验收（当前系统空闲物理内存约 5 GB，ComfyUI 服务在跑，不能终止用户进程，故本段只记录微基准与受污染运行）。
- **停用常驻服务后的独立 1080 验收（2026-12-25）**：用户要求停止开发常驻资源后，停掉生图站看门狗 + app.py + tunnel_agent/cloudflared + qq_bridge + ComfyUI(main.py)，系统 commit 54.62→34.37 GB、空闲物理内存 5.4→12.4 GB；随后独立进程运行 `--runs 3 --attn-chunk 2048`：`_z41_22_clean_1080.json` / `.log`，run1 27.512 s、run2 23.212 s、run3 **22.2116 s**（last_chunk_sum 22.157 s），`transformer_layers 17.291 s`（Z41-20 为 17.960 s，−0.669 s）、`resblock_conv 3.859 s`（前值 3.604，环境波动 +0.255）、`inout_conv 0.531 s`、`proj_linear 0.476 s`；相对 Z41-20 的 22.564 s 净 −0.352 s。`per_kind` 确认 `flash_attn_sml_b20_m2048_n2048_d64` 3 次累计 180（60/前向）、b10 f16 累计 240（80/前向）。精度：`_z41_22_clean_acc_f16.npy` 对 f32 参考 `cos=0.9999970204 / maxabs=0.013671875 / rel_peak=0.003391` pass；对 `_z41_20_acc_f16.npy` 逐位一致 `cos=1.0 / maxabs=0.0`。此次为停服务后磁盘缓存已释放的冷读取：f16 权重载入 335.04 s（4.46 GB 权重读盘慢）、80 个 chunk 建图 108.3 s、预排版 8.77 s、`plan_build_s 452.43 s`；前向稳态已回到 22 s 档。微基准中 b20 K/V 缓存收益在默认 `chunk=2048` 下大部分不兑现（b20 self-attn 每层只剩一次 `_exec_flash_attention` 调用，无多 query 分块可复用），实际净收益为 −0.35 s；后续若要继续向 20 s 推进，需继续压非 transformer 主路径和 kernel/宿主剩余热点。
- **回归**：默认值变更后定向 `pytest tests/test_z6_zero_unet.py tests/test_zero_runtime.py -q -k "plugin_config or z41_18 or z41_20 or z41_21 or z41_22 or protected_vals or manifest_kernel_library_metadata or attn_chunk or lazy_plan or zero_only"` **10 passed**；子集 `tests/test_zero_runtime.py tests/test_z6_zero_unet.py tests/test_torch_export_poc.py` **119 项进度 100%、退出码 0**（`artifacts/_z41_22_tests_subset.log`，在默认 2048 变更后重跑；输出无 pytest 汇总行，按进度与退出码验收）。全量 `pytest tests -q` 待补。

### 13.10 Z41-23/24/25 宿主收口、小 M f16 线性档与全注意力 f16（2026-12-26）

- **Z41-23 宿主/USM 热路径收口**：
  - `_linear_f16` 在单 N tile 且图端口形状匹配时，把 f32→f16 转换直接写入内核图的 USM `x` 端口并 `_prefilled=("x",)` 执行，省掉“宿主 scratch 写入 + Graph.run 整块拷入 USM”的一趟搬运；多 N tile 保留 `xtall` 复用路径（修复收口时漏填 `xtall` 的回归，恢复尾行/整块转换，微基准 sum 与旧路径逐位一致）。
  - `_exec_flash_attention` 对正步长转置 Q 不再先整块 `ascontiguousarray`（仅负步长归一）；f16 Q 缩放复用按 `(h,mq,d)` 缓存的 f32 暂存区；K/V 非缓存路径改为 torch 单趟 permute+copy 写入 USM 布局（带 numpy 回退），替代单线程 numpy 转置拷贝。
  - GroupNorm 大张量统计抽出 `_gn_stats_torch_fast` 供 `_gn_stats_mrow` 与 `_group_norm_affine_params` 共用，原地平方再取均值（省大临时张量）；小张量仍走原内核/回退路径，保持动态范围兜底语义。
  - 注意力 maskless 输出护栏新增 `_all_finite_fast`（f16/f32 指数域位运算判定非有限，torch 异常/非连续回退 numpy），替代整块 `np.isfinite`。
- **Z41-24 通用小 M f16 线性档**：cross-attn K/V 投影输入仅 `ctx=77` 行，旧内核按 `M=1024/K=2560` padding 产生约 13–15 倍无效计算。`bench/build_zero_kernels.py` 新增通用档 `linear_mtile_m80_k2048_n640_f16` 与 `linear_mtile_m80_k2048_n1280_f16`（任意 `M<=80` 命中；`M>80` 走 `ceil(M/80)` 分块或代价模型选大 tile；其他 K 自动补零/通用处理）。微基准 `m77,k2048,n1280`：新 1.72 ms vs 2×n640 3.03 ms vs 旧 10.52 ms；`n640` 新 1.05–1.10 ms vs 旧 4.52 ms，输出 sum 与旧逐位一致。1080 前向确认命中 `m80_k2048_n1280_f16` 127 次、`m80_k2048_n640_f16` 30 次。已否决并清理：单 N `m2048_k1280_n1280`（11.74 ms vs 旧 7.68 ms）与 `layernorm_qkv_m1024_k1280_n1280`（13.07 ms vs 2×m512 11.30 ms）；cross-attn `mq=2048` f32 b10/b20 微基准收益微小且 b20 更慢，亦已从源码、manifest 与 blob 删除。
- **Z41-25 全注意力 f16 内核与通用 tile 择优**：`_FLASH_ATTN_SML_F16_TILES` 新增 `(20,2048,2048,64)`、`(10,1024,80,64)`、`(20,1024,80,64)`，manifest 607 → **610**（新增 `flash_attn_sml_b20_m2048_n2048_d64_f16`、`flash_attn_sml_b10_m1024_n80_d64_f16`、`flash_attn_sml_b20_m1024_n80_d64_f16`）。`_flash_attn_match` 选择规则改为在 f32 与 f16 候选间统一比较补齐后总计算行数，平手优先 f16，不再要求 `m > f32_mq_max`；非有限输出仍触发整次 masked f32 回退。微基准：b20 self m2040 f16 33.88 ms vs f32 37.08 ms（输出 RMS 差 1.6e-6、maxabs 1.2e-4）；b20 cross m2040 f16 11.41 ms vs f32 15.77 ms、b10 cross f16 5.64 ms vs f32 7.15 ms（最大输出差约 1e-3，均有限）。
- **完整 1080×1920 干净验收**（`artifacts/_z41_25_clean_1080.json` / `.log`，3 runs，`attn_chunk=2048`，`NPUX_ZERO_F16=1`）：`plan_build_s=349.31 s`，run1 24.2895 s、run2 **19.8911 s**、run3 **19.7347 s**，last_chunk_sum **19.6857 s**；相对 Z41-22 干净基线 22.2116 s 下降约 **2.48 s / −11.2%**，首次进入 20 s 内。分段：`transformer_layers 15.1946 s`、`resblock_conv 3.5659 s`、`inout_conv 0.5193 s`、`proj_linear 0.4059 s`；`compile_calls=0`、`graphs_loaded=42`、`load_seconds=0.2543 s`，runtime kernel calls 5952 累计（约 1984/前向）。`per_kind` 确认新 f16 注意力全部命中：`flash_attn_sml_b20_m1024_n80_d64_f16` 120 次/前向、`flash_attn_sml_b20_m2048_n2048_d64_f16` 60 次/前向、`flash_attn_sml_b10_m1024_n80_d64_f16` 80 次/前向、`flash_attn_sml_b10_m1024_n8192_d64_f16` 80 次/前向；旧 f32 注意力均不再出现。其他热点：`layernorm_ffn2_m1024_c640_h2560_f16` 80 次、`layernorm_ffn2_m2048_c1280_h5120_f16` 60 次、`layernorm_qkv_m512_k1280_n1280_f16` 240 次、`linear_mtile_m2048_k1280_n640_f16` 264 次（均按 3 次累计 ÷3）。
- **数值对拍**：`_z41_25_clean_acc_f16.npy` 对 f32 参考 `_z41_16e_acc_f32.npy`：`cos=0.9999970243`、`maxabs=0.01171875`、`rel_peak=0.002907`、`rmse=0.0019804`、**pass**（相对峰值口径；maxabs 相比 Z41-22 的 0.013671875 略降）。对 Z41-22 干净输出 `_z41_22_clean_acc_f16.npy`：`cos=0.9999989284`、`maxabs=0.0078735`、`rel_peak=0.001953`、pass（f16 注意力引入微小差异，非逐位一致）。
- **回归**：`tests/test_zero_runtime.py` 更新 manifest 断言 605 → 610 并加入 3 个新增 f16 注意力内核名；改动后 `tests/test_zero_runtime.py` 单独 **71 passed**（`_z41_25_tests_zero_runtime.log`）。全量 `pytest tests -q` 进度到 100%、退出码 0（`_z41_25_tests_full.log`；日志仅保留进度与 warnings，按进度与退出码验收）。
- **后续观察**：全注意力 f16 使 attention 内核耗时进一步下降，但 transformer 内 `FFN2`、`QKV`、`Linear` 仍是大头；`resblock_conv` 与宿主 GroupNorm/转换开销已压到约 3.57 s / 1 s 级。若要继续向更低耗时推进，应优先做 FFN/QKV/Linear 的硬件吞吐标定与更少 host↔USM 往返的数据流融合，而不是再枚举 tile 或分辨率桶。

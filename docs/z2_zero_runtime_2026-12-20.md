# Z2 零编译运行时扩展报告（2026-12-20）

## 结论

`npux.zero_runtime.ZeroCompileRuntime` 已在 Z2-1/2 算子扩展基础上完成性能优化（Z2 性能 -> Z3 性能）、项目入口接入（Z2-3）与未见真实模型首次零编译验收（Z2-4）：

- **128 个开发期预编译通用内核**（`artifacts/zero_kernels/`，合计 15,935,248 B，开发期重编 12.401 s；tile `vec64/k64/n64/m1024/elem_vec65536`，Z4-3 新增 3 个 3D batched MatMul 内核 `bmm_20_k64_n64/k64_n128/k128_n64`，Z4-5 新增 4 档 M=64 大 K/N linear tile 普通+relu 共 8 个内核，Z4-6 新增 `gelu_tanh_f32_vec64` / `geglu_tanh_f32_vec64` 两个融合激活内核并复用已有 `silu` 内核，Z4-7 新增 13 个宽隐藏维融合 LayerNorm 内核 `layernorm_rows_w{32,64,128,256,512,768,1024,1280,1536,2048,2560,3072,4096}_f32`）
- **69 个盘点 IR 算子中覆盖 68 个**；剩余 1 个 `Softplus` 在 `aten_lowering.py` 中没有任何发射点（`emit_sites=0`，lowering 直接展开为 `Abs/Neg/Exp/Add/Log/Relu/Add`），即**所有会被 lowering 实际发射的 IR 算子均已零编译支持**。
- 用户侧仍保持硬口径：**不 import `npux.vcl` / `npux.backends.npu`、不调用编译器、`compile_calls == 0`**；任意权重、任意未见拓扑首次执行均只加载预编译内核 blob。
- Z2-3 入口：`nf.load(zero_compile=True)`、`TorchExportRunner(zero_compile=True)`、`Engine(enable=("zero","cpu"))` 与 `ZeroCompileBackend`/`diagnose_graph` 全部走零编译执行器并有覆盖诊断。
- Z2-4 / Z3-3 / Z4 / Z4-3 / Z4-5 / Z4-6 / Z4-7 验收：预训练 ResNet18 224×224 首次零编译 **0.4091 s**（二跑 0.2460 s / 三跑 0.2222 s，Z2 基线 5.75 s）、cos **0.99999922**、maxabs **0.005627**、top1/top5 与 torch 一致、kernel_calls **126/run**、`compile_calls=0`、`vcl_loaded=false`；真实 SDXL VAE Decoder（latent 8×8 → 64×64，159 IR ops）首次零编译 **1.8943 s**（二跑 1.6956 s / 三跑 1.6957 s，torch CPU 154.3 ms）、cos **0.99999200**、maxabs **0.004110**、`coverage 159/159`、kernel_calls **1373/run**、`compile_calls=0`、`vcl_loaded=false`；真实 SDXL UNet middle_block SpatialTransformer 全 10 层 transformer_blocks（538 IR ops，1280 通道、self/cross-attn + GEGLU FFN，真实权重）首次零编译 **2.4476 s**（二跑 2.1134 s / 三跑 2.0489 s，torch CPU 222.8 ms）、cos **0.99999460**、maxabs **0.06029**、`coverage 538/538`、kernel_calls **1200/run**（`layernorm_w1280` 30/run、`geglu_tanh` 50/run）、`compile_calls=0`、`vcl_loaded=false`；真实 SDXL UNet ResNetBlock（middle_block.0，15 ops，真实权重）首次零编译 **0.3256 s**（二跑 0.1921 s / 三跑 0.1843 s）、cos **0.99999971**、maxabs **0.00903**、kernel_calls **88/run**（`silu` 5/run）。

## Z2-0 算子盘点（`bench/z2_op_inventory.py` → `docs/z2_op_inventory.json`）

- ATen 注册键 **521** → lowering 函数 **238** → 最终 IR 算子 **69**。
- 分类：elementwise 32、norm_reduce 13、shape_layout 11、indexing 5、linear 4、pool 3、other 1。
- 支持状态（本轮更新后）：`z2_supported_now_count = 68`，唯一未列入 `SUPPORTED_OPS` 的是无发射点的 `Softplus`。

## Z2-1b / Z2-2 本轮新增算子与实现方式

| 类别 | 算子 | 实现方式（全部走预编译内核） |
|---|---|---|
| 逐元素 | `Abs/Neg/Sqrt/Log/Erf/Reciprocal/Ceil/Floor/Round/Softsign/HardSwish/HardSigmoid/Elu/Selu/LeakyRelu`、`Max/Min/Pow/Mod`、`Clip` | 64 宽一元/二元内核；`Mod fmod=1` 用 `mod` 内核，`fmod=0` 用 `div+floor+mul+sub` 组合 |
| 任意轴归约 | `ReduceSum/ReduceMean/ReduceMax/ReduceMin/ReduceProd/ReduceL2`、`Softmax`、`LogSoftmax` | `reduce_sum/max/min/prod` + `div/exp/log/sub` 内核组合；支持任意 axis、keepdims、宽度≠64、全负输入 |
| 归一化 | 任意宽度 `LayerNormalization`、`BatchNormalization`、`GroupNormalization`、`InstanceNormalization` | `reduce_*`/`div`/`sub`/`mul`/`add`/`sqrt` 内核组合；BN 推理态，GN/IN 支持任意分组与按通道仿射 |
| 形状/索引 | `Reshape/Transpose/Squeeze/Unsqueeze/Flatten/Concat/Slice/Expand/Tile/Pad/Gather/GatherElements/Cast/Trilu/ScatterND`、`ArgMax/TopK` | 视图/搬运在 host，数学计算走内核；`TopK` 支持双输出（values/indices）与单输出 |
| 卷积/池化 | `Conv`（普通/分组/深度/stride/dilation/非对称 pad）、`ConvTranspose`（含分组/stride/output_padding）、`AveragePool/MaxPool/GlobalAveragePool/GlobalMaxPool`（任意 kernel/stride/pad/dilation；Avg 支持 `count_include_pad`） | `Conv`：host im2col + 预编译 `linear` 分块；`ConvTranspose`：`linear` 逐像素投影 + 按 kernel tap 用 `add` 内核累加；池化：窗口展开 + `reduce_sum/max` + `div` |
| 上采样 | `Resize`（nearest / nearest-exact / linear 双线性，含 `half_pixel`/`align_corners`/`asymmetric`） | 坐标计算在 host，线性权重组合走 `mul/add` 内核；cubic 显式拒绝 |

## Z2 性能优化（大 tile / 宽向量 / 归约折叠 / 数值修复）

- **多行 linear 内核 `linear_mtile`**：NPU 单次命令开销约 0.5 ms，原 `linear` 每行调用一次。新增 `M_TILE=1024` 与 `_linear_mtile` builder（`linear_mtile_f32_m1024`，kind=`linear_mtile`，blob 122,560 B，编译约 0.07 s/首次进程含初始化约 1.9 s）；`zero_runtime._linear` 在 `m_rows >= 4` 且有 `linear_mtile` 时走 `(1024,64)` 多行分块，权重/偏置仍是运行期端口、不编进 blob；`m_rows < 4` 仍走单行 `linear`。Attention 基准 kernel_calls 477→387、first 0.1633→0.1531 s、second 0.0635→0.0563 s。
- **宽逐元素内核 `EVEC=1024` + 归约折叠**：所有一元/二元逐元素内核构建为 `(1,1024)` 宽向量（manifest `elem_vec:1024`，内核 key 名仍沿用历史 `*_f32_vec64`）；`_unary/_binary` 按 `elem_vec` 分块；`_softmax_comb`/`_layernorm` 内 5 处 64 宽直接 `_call` 改为 `_binary/_unary`。`_reduce_with_axes` 在“逐行 reduce kernel 调用数”与“沿宽度用 add/max/min/mul 宽向量折叠”之间自动选更少者，MaxPool 3×3 padding 与 GlobalAveragePool 从数万次 reduce 降到千级/几十级。Attention 基准（最新 `docs/z2_attention_bench.json`）per-run kernel_calls 477→104、`erf` 调用 12→3、二跑 0.0635→0.0532 s（首次 0.2926 s，含本轮内核库加载 0.37 s 波动）。
- **BN/GN 小方差 NaN 修复**：ResNet18 首次验收暴露预训练模型输出 NaN。定位到 NPU f32 内核近似 f16：`sqrt(1e-5)` 被冲成 0、`0 + 1e-5` 也被冲成 0，导致 8 个 `running_var < 1e-10` 通道整通道 `0/0`。新增 `_norm_div(centered,var,eps)`：按 var 的 vmin/vmax 选 factor（1024/64/4/1），先在 NPU 上算 `var*factor + eps*factor`，开方后按 `centered*sqrt(factor)/root` 还原；`_batchnorm`/`_group_norm`/InstanceNorm 全部改用 `_norm_div`。

## Z3 零编译性能优化（大 tile linear / 融合 / 宽向量）

目标：在保持“任意权重、未见拓扑首次 0 编译”不变的前提下压缩单跑耗时与内核调用数。

- **大 K/N tile linear**：新增 `linear_mtile_k256_n128(_relu)` 与 `linear_mtile_k256_n64(_relu)`（M=1024、K tile=256、N tile=128/64，权重/偏置仍是运行期端口）；`k>=128` 的 `_linear` 自动选用大 tile。实测 `k256_n128` 综合最优（`k256_n256` 单次 2.3 ms 不如两次 n128 各 0.95 ms，未入库）。
- **Conv+BN 折叠 + 静态窥孔融合**：`execute()` 在单消费者且非图输出时做静态融合：① `Conv -> BatchNormalization -> (Relu)` 将推理态 BN 系数在 host 用 float64 合成 `a=scale/sqrt(var+eps)`、`b=bias-mean*a` 后折叠进 Conv 权重/偏置（float32 乘法），主激活只走一次卷积，末级 Relu 在最后一个 K tile 上融合；② 独立 `BatchNormalization -> Relu` 走 `affine_relu`；③ `Add -> Relu` 走 `add_relu`。BN 折叠同时绕开 NPU 近似 f16 下 `sqrt(1e-5)→0` 的 NaN 隐患。
- **宽逐元素内核 `EVEC=16384`**：一元/二元逐元素内核从 `(1,1024)` 扩到 `(1,16384)`（manifest `elem_vec:16384`，历史 key 名保留 `*_vec64/*_vec1024`）；Add/Mul/Sub/Div/Relu/仿射等调用数再降最多 16 倍，ResNet `add_relu` 降到 52 次/run。
- **多行归约内核 `reduce_{sum,max,min,prod}_mrow`**：`(1024,64)->(1024,1)` 多行归约，覆盖宽度 `1<width<=64` 的归约；`_reduce_with_axes` 比较 `ceil(R/1024)` 与宽向量折叠调用数自动取更少者（GlobalAveragePool 走 `reduce_sum_mrow` 1 次/run；MaxPool 在 EVEC=16384 下折叠 104 次/run 优于 mrow 196 次/run，自动选折叠）。
- **构建清理**：`bench/build_zero_kernels.py` 全量重建时删除不在当前 KERNELS 中的旧 `.blob`（Z3 第一轮产物 48 个核心内核 / 4,958,752 B / 5.05 s；Z3-3 扩展后 102 个 / 11,444,808 B / 9.464 s）。

## Z3-3 零编译性能优化（多档 tile 自动选型 / 更宽归约 / host 拷贝压缩）

- **多 M/K/N tile 线性内核自动选型**：新增 23 组 `(M,K,N)` tile（`M=64/256/1024/2048` × `K=256/512/1024` × `N=64/128/256` 中的实测优档，如 `m64_k1024_n256`、`m256_k1024_n256`、`m2048_k256_n64`、`m1024_k512_n128`），每组同时生成普通与 `_relu` 版本（共 46 个新内核，内核库 48→94）。`_linear` 从 manifest 自动收集所有 `linear_mtile*` 档位，按 `ceil(m/M)*ceil(k/K)*ceil(n/N)*实测单次耗时` 选预计总耗时最低者；`m_rows=1` 也可走 m64 小 M 档位；`_relu` 变体只在最后一个 K tile 应用，否则回退输出后 `_unary("relu")`。ResNet18 最终 Gemm（m=1）与各层不同 M 形状不再被固定 M=1024 空算拖慢。
- **更宽多行归约**：新增 `reduce_{sum,max,min,prod}_mrow_m4096/m16384`（8 个内核，内核库 94→102）；`_mrow_opts` 自动收集所有 `reduce_*_mrow*` 档位，`_reduce_with_axes` 在 M=1024/4096/16384、宽向量折叠、逐行 reduce 之间按估算耗时选最省；MaxPool 7×7/3×3 归约由 104 次 `max` 折叠降为 13 次 `reduce_max_mrow_m16384`。归约 padding 缓冲按 `(M,mode,width)` 复用，避免每次 `np.full(4MB)` 清零。注：中间曾发现非 relu 线性层误用所选档位 `_relu` 内核导致 cos 0.877，已修复为仅当 `relu and relu_kernel and 最后一个 K tile` 才用 `_relu` 内核并通过逐形状对拍。
- **Conv2D host im2col 单次拷贝**：改用 `sliding_window_view` + 步长/膨胀切片 + transpose/reshape，直接生成连续 patches，去掉旧版 `cols` 填窗 + 二次转置拷贝。
- **BN 折叠转置融合 + 权重缓存**：`_conv_bn_fold` 把 BN 缩放与 OIHW→`(cin*kH*kW, out_ch)` 转置融合成一次写入并作为预转置权重传给 `_conv2d`，免去 `_linear` 对非连续 `wg` 的 `ascontiguousarray` 拷贝；按“源数组对象身份 + 数据指针 + shape/strides/dtype + group/eps”缓存折叠结果（弱引用跟踪源数组，上限 64 条），绑定新权重数组即失效重算且仍零编译；原地改权重可调用 `clear_weight_cache()` 强制失效。
- **本机实测（ResNet18 224，3720）**：Z3 第一轮 0.9172 / 0.7625 / 0.7519 s（689 calls/run）→ Z3-3 多档 tile（94 内核）0.5693 / 0.4287 / 0.4185 s（255 calls/run）→ 宽 mrow + Conv 优化 + fold cache（102 内核）**0.4707 / 0.3048 / 0.2896 s（492 calls/run）**，cos/maxabs 与 torch 对拍保持一致（0.99999922 / 0.005627）。

## Z4 真实 SDXL VAE Decoder 首次零编译验收与数值/性能修复

- **测试对象**：`bench/z2_vae_bench.py` 把 `npux.diffusion.vae.VaeDecoder` 的 SDXL decoder（`post_quant_conv` / `conv_in` / 2×mid ResNet+Attention / 4 级 up ResNet×3+nearest upsample / `norm_out` SiLU / `conv_out`）包装为固定 shape `torch.nn.Module`，走 `TorchExportRunner.from_module(..., zero_compile=True, strict=False, bucketing=False)`；latent `(1,4,8,8)` → 输出 `(1,3,64,64)`，共 159 个 IR 算子，首次运行 `coverage 159/159`、单段全零编译、`compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`。
- **首次实测问题**：初始 8×8 latent 跑 54.7 s、683,964 calls 且输出 NaN。根因有三层：① GroupNorm 的 inner 宽度 1024–16384 走逐行 64 宽 `reduce_sum`，产生 672k 次宽归约；② NPU 内核近似 f16 下，SDXL VAE ResBlock 中间激活同层跨 group 动态范围达数百倍（如 max≈727 与 std≈0.24 同时存在），全局平方/求和会溢出或下溢，导致 GroupNorm 输出失真甚至 NaN；③ 逐元素/仿射内核命令数过多（每条命令 ~0.4–0.6 ms）。
- **修复**：
  1. `_reduce_with_axes` 增加任意宽度（>VEC=64）的分层多行归约：先把每行切成 64 宽块，用 `mrow` 内核压成部分和，再对块数重复直到宽度 ≤64；padding 缓冲复用。
  2. `_group_norm` 按 group 选取 2 的幂缩放 `s_g`，使每组 `max|x/s_g| ∈ [1,2)`，同时 `eps_g = eps / s_g²`（归一化正尺度不变、2^k 不丢尾数）；`_norm_div` 支持逐组 eps，常规档位走 `var+eps → sqrt → div` 快路径，小方差档位按组选安全缩放因子避免 f16 下溢/溢出。
  3. 一元/二元/宽仿射/线性 tile 输入缓冲复用（`_elem_scratch` 与 `_linear` tile scratch），去掉每次内核调用分配清零 EVEC 缓冲的开销。
  4. 逐元素内核宽度 `EVEC` 由 16384 扩到 65536（102 内核 / 11,970,640 B / 重建 9.512 s；ResNet18 kernel_calls 492→147/run，VAE 4814→1602/run；对比试建 EVEC=131072 对 VAE 仅再快约 2% 且缓冲翻倍，取 65536 为综合最优）。
- **最终实机结果（`docs/z2_vae_bench.json`）**：导出/建 runner 4.3434 s，NPU 首跑 **2.2819 s** / 二跑 **2.0496 s** / 三跑 **1.9829 s**（torch CPU 143.4 ms），对 torch cos **0.9999909436**、maxabs **0.00391148**、重复运行 maxabs 0；`coverage 1.0 (159/159)`、`fallback_segments=[]`、`graphs_loaded=20`、`load_seconds=0.1155`、kernel_calls 3 次合计 **4806（1602/run）**；`compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`。（批量化 LN/Softmax 后刷新见下方：首跑 2.1727 s / 二跑 1.9210 s / 三跑 1.9422 s、1543 calls/run、cos 0.99999200、maxabs 0.004110。）

## Z4-2 真实 SDXL UNet SpatialTransformer 子图首次零编译验收

- **测试对象**：新增 `bench/z2_unet_bench.py`，从 SDXL checkpoint `model.diffusion_model.middle_block.1.*` 懒加载真实 fp16→fp32 权重（206 tensors；不载入整份 6.6GB checkpoint），构造真实 `SpatialTransformer`：外层 `GroupNorm(32,1280)` + `proj_in`/`proj_out` 线性投影（use_linear_projection）+ 全部 10 个 `BasicTransformerBlock`（每个含 self-attn、cross-attn（context 2048→1280，77 tokens）、GEGLU FFN 1280→10240→5120→1280、3×LayerNorm）+ residual；输入 `(1,1280,8,8)` + 随机 context `(1,77,2048)`，导出为 538 IR ops 的单段单次零编译图（`coverage 538/538`、12 种算子：Add/Gemm/GroupNormalization/LayerNormalization/MatMul/Mul/Pow/Reshape/Slice/Softmax/Tanh/Transpose）。
- **实机结果（`docs/z2_unet_bench.json`）**：导出/建 runner 6.7957 s，torch CPU 202.115 ms，NPU 首跑 **6.5401 s** / 二跑 **6.1431 s** / 三跑 **6.1768 s**，重复运行 maxabs 0，cos **0.9999935025**、maxabs **0.0690856**；`graphs_loaded=15`、`load_seconds=0.1082`、kernel_calls 3 次合计 **12306（4102/run）**（大 tile linear 2810/run：k1024_n256 1810、k256_n64 600、k256_n128 200、m256_k1024_n256 200；其余为归约/逐元素 ~1292/run）；`compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`。
- **批量化 LayerNorm / Softmax 优化（本子图主要提速点）**：此前 `_layernorm` / `_softmax` 对任意宽度按行 × 64 宽 tile 逐个组合内核，UNet Transformer 单块 13.8625 s、33,782 calls/run（其中 `reduce_sum` 10,240、`sub` 6,402、`div` 2,564 等，几乎全耗在 norm/softmax 逐行循环）。现改为：① `_layernorm` 对整批 rows 调用 `_reduce_with_axes(rows,[1],1,"sum")`（内部自动选任意宽分层多行归约），广播 `div sub mul`，再复用 `_norm_div` 保证近似 f16 下数值安全，最后广播乘 scale 加 bias；② `_softmax` 对整批 rows 调用 `_reduce_with_axes` 做 max/sum，再广播 `sub/exp/div`，仅当单行 64 宽时保留融合 `softmax` 内核，单行 64 宽 LayerNorm 同理保留融合 `layernorm` 内核。效果：单块 Transformer 13.8625→0.6922 s（20×，kernel_calls 101,346→1722/3 run = 574/run，cos 0.99999962、maxabs 0.00784 与改前一致）；全 10 块 Transformer 6.1768 s、4102 calls/run、cos 0.99999350；Tiny Attention 内核调用 104→51/run、二跑 0.0601→0.0343 s、首跑 0.1322→0.1055 s（cos 0.99999972、maxabs 0.002926）；VAE Decoder 1602→1543 calls/run、二跑 2.0496→1.9210 s（cos 0.99999200、maxabs 0.004110）。
- **试过的 tile 扩展（未入库）**：临时预编译 `(64,1280/2048/2560,256/512)` 共 12 个新内核（114 内核库，10.78s 构建）使 UNet 10 块 kernel_calls 4102→2700/run、耗时仅 6.14→5.86 s（约 5%），VAE 反而略慢（~2.00 vs 1.92 s）且大 tile 在 K/N padding 上收益有限、按经验 cost 公式还可能在别的模型选错档位；已回退，主内核库保持 102 个 / EVEC=65536。

## Z4-3 零编译 batched MatMul + 权重转置视图免拷贝（2026-12-21）

- **3D batched MatMul 内核**：`bench/build_zero_kernels.py` 新增 `_bmm_tile(b,m,kt,nt)` 与 3 个内核 `bmm_f32_20x64_k64_n64`（kind `bmm_20_k64_n64`，20×64×64 @ 20×64×64）、`bmm_f32_20x64_k64_n128`（`bmm_20_k64_n128`，cross-attn QKᵀ 的 N=77 走补齐）、`bmm_f32_20x64_k128_n64`（`bmm_20_k128_n64`，cross-attn probs×V 的 K=77 走补齐）；主内核库重建为 **105 个 / 12,492,520 B / 10.169 s**，EVEC 改写循环跳过 `bmm*` 内核。`npux/zero_runtime.py` 从 manifest 收集 `_bmm_opts`，`_matmul` 对无 bias 且可装入某 bmm tile 的 batched 乘法一次命令算完（补零摊平后裁剪），否则回退逐 batch `_linear`；UNet 10 层中 20 头 attention 的 80 次单头 MatMul/层压成 40 次 bmm/10 层，kernel_calls 4102→3342/run，但设备同步时间测试显示单次 bmm 内核约 0.8~0.96 ms、2D m64 tile 约 0.8~1.1 ms，单靠 bmm 仅 6.14→6.05 s（−1.5%）。
- **真正瓶颈定位（cProfile 单块 + 1 块实时分解）**：`_matmul` 的逐 batch 回退分支对 `B[idx]` 调用 `np.ascontiguousarray`，而 UNet 的 `F.linear` 导出为 `(1,64,K) @ 2D 转置权重视图`，导致每个 linear 节点每轮运行把整份权重（FF proj 1280×10240=52.4MB、ff2 5120×1280=26.2MB 等，单块合计约 100 MB）全部转连续拷贝一遍：单块 26 个 linear 约 0.23~0.34 s 纯重复拷贝（`docs` 探针 `artifacts/_probe_slow_copies.py` 逐笔列出 134.2ms/65.0ms/28.3ms/27.0ms 等）。其余开销：UNet 单块 498 次 kernel call 中 NPU graph.run 约 0.30~0.35 s，Python 侧剔除权重拷贝后仅约 0.07 s。
- **修复**：① `_matmul` 对前导 batch 维全为 1 的 `(1,M,K)@(K,N)`（任意 `batch_shape` 乘积为 1）直接降为 2D `_linear`，随后把结果 reshape 回 `batch_shape+(M,N)`，避免整权重转连续；② 逐 batch 回退也去掉 `np.ascontiguousarray(A[idx]/B[idx])`，由 `_linear` 按 tile 切片直接读取非连续权重；③ `_linear` 不再对 x/w 强求连续（只统一 dtype），且全尺寸 tile 直接切 `x2[r0:r0+mt,k0:k0+kt]`/`w[k0:k0+kt,n0:n0+nt]` 视图喂内核，只有边缘补齐块使用零缓冲（WT 仍按需分配），省掉每 tile 一次先拷进临时数组的二次拷贝。
- **实机结果（全部 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`）**：`docs/z2_unet_bench.json` 导出/建 runner 6.8952 s，torch CPU 224.459 ms，UNet SpatialTransformer 10 层（538 ops、coverage 538/538）首跑 **3.4438 s** / 二跑 **3.0575 s** / 三跑 **2.9699 s**（Z4-2 6.5401/6.1431/6.1768 s，约 2.0×），重复运行 maxabs 0，cos **0.9999935025**、maxabs **0.0690856**（与改前逐位一致）；`graphs_loaded=16`、`load_seconds=0.3442`、kernel_calls 3 次合计 10026（**3342/run**：m64 linear 1810、m256 linear 200、bmm_20_k64_n64 20、bmm_20_k64_n128 10、bmm_20_k128_n64 10、reduce_sum_mrow_m4096 92、reduce_sum_mrow 62、reduce_max_mrow_m4096 30、mul 416、add 255、div 164、sub 102、pow 50、tanh 50、exp 40、sqrt 31）。
- **关联刷新**：`docs/z2_vae_bench.json` 首跑 **1.9049 s** / 二跑 1.7124 s / 三跑 1.7614 s（Z4-2 2.1727/1.9210/1.9422 s；torch CPU 152.8 ms），cos 0.99999200、maxabs 0.004110、coverage 159/159、graphs_loaded=21、load 0.1054 s、kernel_calls 4629 累计=1543/run；`docs/z2_real_model_bench.json` 0.4056/0.2442/0.2296 s（torch CPU 41.6ms）、cos 0.99999922、maxabs 0.005627、147 calls/run（波动范围内）；`docs/z2_attention_bench.json` 首跑 0.1049 s / 二跑 0.0359 s / 换权 0.0336 s、49 calls/run、cos 0.99999972、maxabs 0.002926；拓扑 C 与 Z1 基准未受本改动影响。
- **试验（未切换主库）**：EVEC=131072 + 105 内核（临时目录 `artifacts/zero_kernels_e128_bmm`）UNet 10 层 calls 3342→2895/run，但耗时 6.49/6.09/6.12 s，与 EVEC=65536 持平；结合 bmm 只省 0.09s、线性大 tile 264 个也仅 5% 的事实，确认瓶颈是权重拷贝/2D MatMul 设备执行，而 EVEC 扩宽在 64×5120 等宽度下只带来少量调用数下降；主库保持 EVEC=65536。
- **回归**：`tests/test_zero_runtime.py` 更新 manifest 105 内核与 3 个 bmm kind 断言、batched attention 允许 `linear` 或 `bmm`，**18 passed**；全量 pytest 见下方测试与门禁。
- **Z4-4 真实 SDXL UNet ResNetBlock 子图验收**：新增 `bench/z2_unet_resblock_bench.py`，从 checkpoint `model.diffusion_model.middle_block.0.*` 懒加载 10 个真实 fp16→fp32 权重 tensor（1280 通道 ResnetBlock2D：GN×2 + Conv3×3×2 + SiLU + 时间嵌入 SiLU→Linear→broadcast add，in==out 无 shortcut），输入 `(1,1280,8,8)` + `temb(1,1280)`；导出 15 IR ops 单段全零编译（`coverage 15/15`，`compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`）；`docs/z2_unet_resblock_bench.json` 首跑 **0.3341 s** / 二跑 **0.1914 s** / 三跑 **0.1911 s**（torch CPU 19.6 ms），重复运行 maxabs 0，cos **0.9999996446**、maxabs **0.0099525**，kernel_calls 3 次累计 **552（184/run）**（linear_mtile_m64_k1024_n256 130/run：2 个 Conv im2col 各 60 + 时间嵌入线性 10；逐元素/归约 54/run：sigmoid 5、mul 17、add 10、div 8、reduce_sum_mrow_m4096 4、reduce_sum_mrow 4、sub 4、sqrt 2），graphs_loaded=9、load_seconds=0.1348。ResBlock per-run 184 calls 以 im2col→大 linear tile 为主（130/run），相对 torch CPU 19.6ms 还有约 10× 优化空间，后续可与 conv 大线性 tile/融合路径一起压。

### Z4 实机基准（3720，均已刷新 docs 基准 JSON）

- **ResNet18 224×224 预训练**（`docs/z2_real_model_bench.json`）：NPU 首跑 **0.3742 s** / 二跑 **0.2390 s** / 三跑 **0.2162 s**（Z2 基线 5.75 s）；对 torch CPU cos **0.9999992233**、maxabs **0.00562716**、重复运行 maxabs 0；`coverage 69/69`、`graphs_loaded=14`、`load_seconds=0.0743`；kernel_calls 3 次合计 **378（126/run，Z2 ~18145/run）**；`compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`。
- **Tiny Attention**（`docs/z2_attention_bench.json`）：首跑 0.1045 s、二跑 0.0359 s、换权 0.0337 s、`kernel_calls_after_first=49`、cos 0.999999719、maxabs 0.002926、换权 cos 0.99999944 / maxabs 0.004004。
- **拓扑 C**（`docs/z2_zero_runtime_bench.json`）：首跑 0.1011 s、二跑 0.0360 s、换权 0.0347 s、85 calls、cos 0.999999951、maxabs 8.96e-6。
- **Z1 拓扑 A/B**（`docs/z1_zero_runtime_bench.json`）：拓扑 A 首跑 0.0571 s / 二跑 0.0057 s（10 calls）、换权 0.0056 s、cos 0.99999985、maxabs 0.00163；拓扑 B 首跑 0.0163 s、cos 0.99999958、maxabs 9.42e-5。
- **真实 SDXL VAE Decoder**（`docs/z2_vae_bench.json`）：首跑 1.8943 s、二跑 1.6956 s、三跑 1.6957 s、1373 calls/run、cos 0.99999200、maxabs 0.004110、`coverage 159/159`、`graphs_loaded=19`、load 0.0843 s。
- **真实 SDXL UNet SpatialTransformer（10 个 transformer_blocks）**（`docs/z2_unet_bench.json`）：首跑 2.4476 s、二跑 2.1134 s、三跑 2.0489 s、1200 calls/run（`layernorm_w1280` 30/run、`geglu_tanh` 50/run）、cos 0.99999460、maxabs 0.06029、`coverage 538/538`、`graphs_loaded=17`、load 0.1104 s。
- **真实 SDXL UNet ResNetBlock（middle_block.0，1280ch）**（`docs/z2_unet_resblock_bench.json`）：首跑 0.3256 s、二跑 0.1921 s、三跑 0.1843 s、88 calls/run（3 跑累计 264，`silu` 5/run）、cos 0.99999971、maxabs 0.00903、`coverage 15/15`、`graphs_loaded=10`、load 0.1314 s（torch CPU 21.1ms）。
- 以上基准均 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`。

## Z2-3 项目入口接入（`ZeroCompileBackend` / `Engine` / `nf.load` / `TorchExportRunner`）

- `npux/zero_runtime.py`：新增 `SUPPORTED_SET`、`diagnose_graph(graph)`（`total_ops/supported_count/unsupported_ops/unsupported_op_counts/coverage/all_supported/op_counts`）、`ZeroCompiledGraph`（`backend="zero"`、`inputs/outputs/meta/diagnostics/run/stats/close`）、`ZeroCompileBackend`（`name="zero"`、`priority=5` 低于 npu 10/cpu 90、`available()` 只查 manifest、`compile()` 直接返回 `ZeroCompiledGraph` 不编译、`get_runtime()` 懒建 runtime）。
- `npux/frontend/torch_export.py`：`TorchExportRunner.from_module(..., zero_compile=True, zero_kernel_dir=None)`；`_compile_zero` 对每个 npu 段做 `diagnose_graph`，strict 下未覆盖/异常抛 `TorchExportError`，否则 `_degrade(msg)`；运行期 `ZeroRuntimeError` 非 strict 显式回退 CPU 并把该段加入 `_zero_fallback_segments`、trace 记 `zero_runtime_error: ...`；trace 的 npu 段带 `"backend":"zero"`；新增 `zero_diagnostics()`；从 `from_module`/`_make_eager_runner` 入口不再无条件 import `NpuBackend`，bucket 子 runner 透传 zero 参数。
- `npux/engine.py`：`_load_backends` 按 enable 名称条件 import（zero/cpu/npu），`Engine(enable=("zero","cpu"))` 不加载 npu/vcl；单段 zero 时 `Engine.compile` 直接返回 `ZeroCompiledGraph`。
- `npux/loader.py`：`nf.load(..., zero_compile=True)`（`device="zero"` 等价）在 zero 路径做覆盖诊断、写 `_zero_coverage`、未覆盖抛 `LoadError`、不调用 `_preflight_memory`（权重留 host）、不增加 `stats["compiles"]`、`zero_loads += 1`；`summary()` 附 `zero_compile` 与 `zero_runtime`（含每桶覆盖诊断）。

## Z2-4 未见真实模型首次零编译验收（预训练 ResNet18 224×224）

- 权重：`torchvision.resnet18(weights=IMAGENET1K_V1)` → `artifacts/weights/resnet18-f37072fd.pth`（46,830,571 B，sha256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`，`download.pytorch.org` 直连）。
- 拓扑：69 个 IR 算子（20 Conv、20 BatchNormalization、17 Relu、1 MaxPool、8 Add、1 GlobalAveragePool、1 Flatten、1 Gemm），首次运行无编译、无回退。
- 实机结果（`bench/z2_real_model_bench.py` → `docs/z2_real_model_bench.json`）：输入 `(1,3,224,224)`，导出/建 runner 2.85 s，NPU 首跑 **5.7512 s**、二跑 5.8344 s、三跑 5.4751 s，重复运行 maxabs 0；对 torch CPU 输出 cos **0.999997509**、maxabs **0.0127993**、top1 均 107、top5 overlap 5；`coverage 1.0 (69/69)`、`covered_segments=1`、`fallback_segments=[]`；`graphs_loaded=9`、`kernel_calls=54435`（3 次合计，约 18k/run，其中 `linear_mtile` 2871/run、`linear` 128/run）、`compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`。修复前 64×64 首跑 9.7 s 且 NaN、224×224 约 102 s；加入 mtile+evec+fold 后 64×64 首跑 1.83 s、cos 0.99999505。
- 实机基准（Z2 收口时数据，Z3 刷新后的最新数字见下方“Z3 实机基准”）：Tiny Attention 首次 0.2926 s（含加载波动）、二次 0.0532 s、换权 0.0417 s、`kernel_calls_after_first=104`、`erf` 3 次/run、cos 0.999999663、maxabs 0.00273；拓扑 C 首次 0.0987 s、二次 0.0367 s、换权 0.0308 s、cos 0.999999952、maxabs 8.96e-6；Z1 拓扑 A 首次 0.0509 s / 二次 0.0044 s（13 calls）、拓扑 B 首次 0.016 s；三个基准均 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`。
- 入口实测：`TorchExportRunner zero_compile` 与 `nf.load(zero_compile=True)` 探针均 `compiles=0`/`compile_calls=0`/`vcl=false`；新增隔离进程测试确认 Engine/nf.load/TorchExportRunner 三入口都不 import `npux.vcl` 与 `npux.backends.npu`。

## Z4-5 M=64 更大 K/N linear tile 选型（2026-12-21）

- **背景**：Z4-3 去掉整权重拷贝后，UNet 10 层仍以 m64_k1024_n256 为主（每块约 185 次 linear call，单次约 1.12ms），其中 1280/5120/10240 维投影的 K/N tile 切分过碎。Z4-5 在开发期新增 M=64 的更大 K/N 通用内核（权重/偏置仍是运行期端口，任意权重不重编）。
- **微基准选型**（`artifacts/_probe_tile_speed.py`，单次内核调用中位数）：`m64_k1024_n256` 1.115ms、`m64_k1024_n512` 1.128ms（N 翻倍耗时几乎不变，30→60 GFLOP/s）、`m64_k1280_n256` 1.172ms、`m64_k1280_n512` 1.701ms（49 GFLOP/s）、`m64_k2048_n512` 2.216ms（60.6 GFLOP/s）、`m64_k2560_n512` 2.535ms、`m64_k5120_n512` 5.723ms。
- **取舍**：先试 6 档（另含 2560×512、5120×512）并建 117 内核实验库：UNet `3.27→3.04/2.61~2.73s`、calls `10026→6060`，但 VAE 稳态变慢约 5%（新 `k2560_n512` 实际在真实非连续切片下约 3.64ms/次，比微基准慢且 pad 浪费大），ResBlock 几乎无收益；删去 `k2560_n512` 与 `k5120_n512`、保留 `m64_k1024_n512 / m64_k1280_n256 / m64_k1280_n512 / m64_k2048_n512` 四档普通+relu 共 8 个内核后（实验库 113 内核，10.729s），UNet 稳态约 2.60~2.86s（三跑 2.598s），VAE 1487 calls/run 且稳态 1.69~1.71s（不降反升），ResBlock calls 184→93/run、稳态 0.179~0.191s，ResNet18 calls 147→126/run、稳态 0.216~0.239s，Tiny Attention 保持 49 calls/run、0.0359s。最终只把 4 档写入 `bench/build_zero_kernels.py`，主库重建为 **113 个 / 13,561,256 B / 10.852 s**。
- **运行时**：`npux/zero_runtime.py` 的 `_LINEAR_TILE_COST_MS` 为 `(64,1024,512)=1.13ms`、`(64,1280,256)=1.17ms`、`(64,1280,512)=1.70ms`、`(64,2048,512)=2.22ms`；`_linear` 仍按 `ceil(M/mt)*ceil(K/kt)*ceil(N/nt)*cost` 选最低档，不针对模型硬编码。
- **基准脚本**：`bench/z2_unet_bench.py` 补 `NPUX_ZERO_KERNEL_DIR` 覆盖，`z2_unet_bench.py`/`z2_unet_resblock_bench.py` stage 更新为 `Z4-5`。
- **测试**：`tests/test_zero_runtime.py` manifest golden 断言更新为 113 内核并断言 4 个新 kind 普通+relu 存在，zero 测试 **18 passed**。

## Z4-6 激活融合：GELU tanh / GEGLU / SiLU（2026-12-21）

- **背景**：Z4-5 UNet 10 层仍有 1332 次/run 逐元素与归约命令，其中每个 GEGLU FFN 的 GELU tanh 导出为 8 算子链（`Pow -> Mul -> Add -> Mul -> Tanh -> Add -> Mul -> Mul`）再接 `Mul(val, gelu)`，每块重复 5 次（10 层共 50 次），另有 `Pow/Tanh/Mul/Add` 共 400 次/run 可合并为 50 次 `geglu_tanh`；VAE/ResBlock 的 SiLU 导出为 `Sigmoid+Mul` 两次调用。
- **内核（开发期预编译）**：`bench/build_zero_kernels.py` 新增 `_gelu_tanh_kernel` / `_geglu_tanh_kernel`（常量作为内核内置权重 `c_three=3.0 / c_c3=0.044715 / c_sqrt_2_over_pi=0.7978845608028654 / c_one=1.0 / c_half=0.5`，输入/输出均 `(1,EVEC=65536)`；`gelu_tanh` 8 节点、`geglu_tanh` 9 节点，blob 分别 136,600 B / 151,040 B），复用已有 `silu` 内核（78,832 B）。主库重建为 **115 内核 / 13,848,896 B / 11.262 s**。
- **运行时静态窥孔**（`npux/zero_runtime.py`）：新增 `consumers_ops`/`producer_idx` 记录消费者算子序号；`_match_activation` 在 `execute()` 规划阶段匹配：① `Sigmoid(x)->sig` 仅被紧邻 `Mul(x,sig)` 消费且 `sig` 非图输出 → `silu`；② 连续 8 算子类型与单元素常量 3.0/0.044715/0.79788456/1.0/0.5 完全匹配、所有 7 个中间张量均单消费者且非图输出 → 若 `gelu` 输出唯一消费者为 `Mul(val,gelu)`（`val` 生产者早于链起点）则融合为 `geglu_tanh` 并跳过该 `Mul`，否则融合为 `gelu_tanh`；未命中则原样逐算子执行，兼容任意权重与任意形状（`_geglu_tanh` 按 `elem_vec=65536` 分块复用 scratch 缓冲）。新增 `_geglu_tanh` helper 与 `act_plan` 调度。
- **测试**：`tests/test_zero_runtime.py` 新增 `test_fused_silu_gelu_geglu_zero_compile`（torch.export 小模块三例：`F.silu`、`F.gelu(approximate="tanh")`、`y*F.gelu(...)`，断言 `compile_calls=0`、`zero_compile=True`、`per_kind` 出现 `silu`/`gelu_tanh`/`geglu_tanh` 且不再出现 `sigmoid/pow/tanh/mul/add`、重复运行逐位一致且不加载新图）；manifest golden 更新为 115 内核并断言 `gelu_tanh`/`geglu_tanh` kind；`test_zero_runtime.py` **19 passed**（日志 `artifacts/_pytest_zero_z46.log`）。全量 `pytest tests -q` 见下节。
- **实机刷新**（全部 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`，stage `Z4-6`）：
  - UNet SpatialTransformer 10 层（`docs/z2_unet_bench.json`）：首跑 **2.8150 s** / 二跑 2.5341 s / 三跑 **2.3099 s**（Z4-5 3.0099/2.8641/2.5979 s，三跑 −11.1%），cos 0.99999376（原 0.99999311）、maxabs 0.07302（原 0.09442）、kernel_calls 5130 累计 = **1710/run**（2110→1710，−19.0%；`geglu_tanh` 50/run 替代原 50×(pow+3×mul+2×add+tanh+mul)=400 次链），graphs_loaded=16、load 0.1186 s；逐项/run：m64_k1280_n512 428、m256_k1024_n256 200、mul 166、div 164、add 155、m64_k1024_n512 150、sub 102、reduce_sum_mrow_m4096 92、reduce_sum_mrow 62、geglu_tanh 50、exp 40、sqrt 31、reduce_max_mrow_m4096 30、bmm 40。
  - VAE Decoder：首跑 **1.9593 s** / 二跑 1.6841 s / 三跑 1.7060 s，kernel_calls 4119 累计 = **1373/run**（1487→1373），`silu` 342 累计 = 114/run；cos/maxabs 与 Z4-5 逐位持平（0.9999919979 / 0.00410984），graphs_loaded=19、load 0.0852 s。
  - UNet ResNetBlock：首跑 **0.3098 s** / 二跑 0.1800 s / 三跑 0.1779 s，kernel_calls 264 累计 = **88/run**（93→88，`silu` 5/run）；cos 0.99999971、maxabs 0.00903 不变，graphs_loaded=10、load 0.1128 s。
  - ResNet18 224：0.3820/0.2342/0.2123 s、126 calls/run、cos 0.99999922、maxabs 0.005627（ReLU 网络未命中激活融合，保持持平）；Tiny Attention：首跑 0.1048 s / 二跑 0.0352 s / 换权 0.0325 s、49 calls/run、cos 0.9999997189、maxabs 0.00292599、换权 cos 0.99999944、maxabs 0.00400448。
- **误差边界**：融合内核与未融合 8 算子链在 [-5,5] 扫描上逐点差异 ≤1 个 f16 量化步（最大 0.00195，cos≈1.0）；对 torch tanh-GELU 的 maxabs 约 0.0028 来自 NPU 内部近似 f16 量化（原 tanh 内核自身 maxerr 5.75e-4），为既有精度口径，不改变模型 cos（UNet cos 反而由 0.99999311 升至 0.99999376）。

## Z4-7 宽隐藏维融合 LayerNorm（2026-12-21）

- **背景**：Z4-6 后 UNet 10 层总 calls 1710/run，其中 30 个 LayerNorm（每层 3 个，rows=64/77、width=1280）仍走通用分解链：每个 LN 18 次内核调用（reduce_sum/div/sub/mul/reduce_sum/sqrt/mul/div/mul/add 等），单次约 11~13 ms，30 个 LN 占 540 calls/run 与约 0.35 s。
- **内核（开发期预编译）**：`bench/build_zero_kernels.py` 新增 `LAYERNORM_ROW_TILE=128`、`LAYERNORM_WIDTHS=(32,64,128,256,512,768,1024,1280,1536,2048,2560,3072,4096)` 与 `_layernorm_rows(width, rows)`（单节点 `LayerNormalization(x, scale, bias, axis=-1, epsilon=1e-5)`），注册 13 个 `layernorm_rows_w*_f32`（kind `layernorm_w*`，每个 blob 约 160~162 KB）。主库 115→**128 内核 / 15,935,248 B / 12.401 s**。非桶宽度、非默认 epsilon、每行独立 scale/bias 自动回退原分解链，仍零编译、不限制任意宽度。
- **运行时**（`npux/zero_runtime.py::_layernorm`）：默认 eps 且 `layernorm_w{width}` 存在时，先校验 scale/bias 为行不变（标量或长度=width；若与 x 同形且 rows>1 则回退）；按 manifest 中 x 形状推导 `tile_rows=128`，用 `layernorm_x_{width}` 复用行缓冲分块（>128 行多块，尾块清零 padding），每次内核调用处理最多 128 行并直接返回 `out.reshape(x.shape)`。
- **测试**：`tests/test_zero_runtime.py` 新增 `test_fused_wide_layernorm_zero_compile`（`nn.LayerNorm(1280)` 输入 `(3,5,1280)` 与 `(2,80,1280)`（160 行=2 块）断言 `layernorm_w1280` 命中、`reduce_sum==0`、`compile_calls=0`、cos>0.9999、maxabs<0.015；`nn.LayerNorm(100)` 非桶宽度断言走分解链）；manifest golden 更新为 128 内核并断言 13 个 `layernorm_w*` kind；`test_zero_runtime.py` **20 passed**（日志 `artifacts/_pytest_zero_z47.log`）。
- **实机刷新**（全部 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`，stage `Z4-7`）：
  - UNet SpatialTransformer 10 层（`docs/z2_unet_bench.json`）：首跑 **2.4476 s** / 二跑 2.1134 s / 三跑 **2.0489 s**（Z4-6 2.8150/2.5341/2.3099 s，三跑 −11.3%，首跑 −13.0%），cos 0.99999460（原 0.99999376）、maxabs 0.06029（原 0.07302），kernel_calls 3600 累计 = **1200/run**（1710→1200，−29.8%），graphs_loaded=17、load 0.1104 s；逐项/run：m64_k1280_n512 428、m256_k1024_n256 200、m64_k1024_n512 150、add 65、geglu_tanh 50、mul 46、div 44、sub 42、exp 40、reduce_sum_mrow_m4096 32、reduce_max_mrow_m4096 30、layernorm_w1280 30、bmm 40、reduce_sum_mrow 2、sqrt 1。
  - 单 LN 微测（`artifacts/_probe_ln_current.py`）：width 1280 rows 64 由 18 calls / 13.15 ms → **1 call / 1.23 ms**（maxabs 0.00585 vs 0.00685，cos 0.99999935 vs 0.99999933）；rows 77 由 18 calls / 11.13 ms → **1 call / 1.18 ms**（maxabs 0.00631 vs 0.00728，cos 0.99999899 vs 0.99999901）。
  - Tiny Attention（`docs/z2_attention_bench.json`）：首跑 0.0985 s / 二跑 **0.0227 s** / 换权 0.0222 s（Z4-6 0.0352/0.0325 s，二跑 −35.5%），kernel_calls 87 累计 = **29/run**（49→29，`layernorm_w32` 2/run 替代 20 次分解），cos 0.99999965、maxabs 0.002926、换权 cos 0.99999950 / maxabs 0.004004。
  - VAE Decoder：首跑 1.8943 s / 二跑 1.6956 s / 三跑 1.6957 s、1373 calls/run、cos 0.9999919979、maxabs 0.00410984（无 LN 节点，持平）；ResBlock：首跑 0.3256 s / 二跑 0.1921 s / 三跑 0.1843 s、88 calls/run、cos 0.99999971、maxabs 0.00903（无 LN，持平）；ResNet18 224：0.4091/0.2460/0.2222 s、126 calls/run、cos 0.99999922、maxabs 0.005627（无 LN，持平）。

## 测试与门禁

- `tests/test_zero_runtime.py`：**20 passed**（覆盖 manifest 128 内核 / tile `m:1024,elem_vec:65536` / 3 个 `bmm_20_*` kind 与 Z4-5 4 个 `m64_k*` 大 tile kind、Z4-6 `gelu_tanh`/`geglu_tanh` kind 及 SiLU/GELU/GEGLU 融合回归、Z4-7 13 个 `layernorm_w*` kind 与宽 LN 分块/回退回归、未见拓扑 A/B + 换权、任意宽度 Norm/Softmax（批量化组合断言不绑定具体归约内核 key）、基础逐元素/二元/任意轴归约/形状索引/Cast/参数拒绝、Conv2D、Pooling、Conv->BN->Relu 跨 K tile 融合与 Add->Relu 融合回归、Conv+BN 折叠权重缓存换权/原地改权重清缓存、GroupNorm 同层跨 group 700× 动态范围 + 2048 宽分层归约回归、Batch/Group/InstanceNorm/Mod/LogSoftmax/ArgMax/TopK/Trilu/ScatterND、ConvTranspose/Resize、batched attention（允许 `linear` 或 `bmm`）、`ZeroCompileBackend`/`diagnose_graph`/Engine zero/nf.load zero/TorchExportRunner zero，以及独立子进程入口全链路不加载 VCL/NPU 后端）。
- 全量 `pytest tests -q`：exit 0，**923 项收集，922 passed / 1 skipped / 0 failed**（Z4-6 复跑日志 `artifacts/_pytest_full_z46.log`；最终源码复跑 `tests/test_zero_runtime.py` **19 passed**，日志 `artifacts/_pytest_zero_z46b.log`）。

## 已知边界与下一步

1. **性能继续优化**：ResNet18 224 稳态约 0.22~0.25 s（torch CPU 约 35 ms，126 calls/run）；真实 SDXL VAE Decoder 稳态约 1.69~1.70 s（torch CPU 约 154 ms，1373 calls/run）；真实 SDXL UNet SpatialTransformer 10 层稳态约 2.05~2.11 s（torch CPU 约 223 ms，1200 calls/run）；ResNetBlock 稳态约 0.184~0.192 s（torch CPU 约 21 ms，88 calls/run）；Tiny Attention 二跑 0.0227 s（29 calls/run）。Z4-7 把 30 个 LN 从 18 calls/13ms 压到 1 call/1.2ms，UNet calls 1710→1200/run（−29.8%），剩余 1200/run 中 linear 778、bmm 40、layernorm_w1280 30、geglu_tanh 50，其余 352 为逐元素/归约（add 65、mul 46、div 44、sub 42、exp 40、reduce_* 64、sqrt 1 等）；下一步优先做 GroupNorm 组合融合内核（VAE/ResBlock 仍 88 calls/run 且稳态 ~0.18s）、conv residual Add 融合与 UNet Down/Up 分块懒加载整网首次零编译验收。
2. **SDXL UNet 整网级真实模型**：已从 VAE Decoder 推进到 UNet middle_block SpatialTransformer 全部 10 个 transformer_blocks 真实权重子图（538 ops、coverage 538/538、首次零编译 2.448s / 稳态 2.05~2.11s）；完整 2.6B 参数 UNet fp32 约 10 GB 超出当前可用物理内存（约 4.7 GB），后续按块/分片懒加载接入 ResNetBlock+Down/Up stage，并继续压缩逐元素/归约命令开销。
3. **内核 key 命名**：逐元素内核 key 仍为 `*_f32_vec64`、部分 `*_vec1024`，实际输入形状已是 `(1,65536)`；运行期按 kind 查找不影响功能，后续可按需统一命名。
4. **X 路径**：VCL 整图模板路径保持可用但不再扩建；后续新算子能力以 Z 路径为准。
# NPUX 技术原理与功能说明

> 面向读者：第一次了解 NPUX 的开发者、评估者与使用者。  
> 版本基准：2026-12-20，`main` 分支 X60 阶段。

## 1. NPUX 是什么

NPUX 是一个面向 **Intel NPU** 的自研推理后端（Engine / Compiler / Runtime），不是模型、不是量化格式，也不是某个推理框架的插件外壳。它做的事情可以概括为三句话：

- **把模型图变成 NPU 能执行的 blob**：接收 PyTorch `torch.export` 的 ATen 图或自研 IR 图，经过图层重写、算子 lowering、静态 shape 处理，直接调用 Intel NPU 编译器 C 接口（VCL）生成 ELF64 blob。
- **把 blob 直接跑在 NPU 上**：通过 Level Zero 的 `ZE_extension_graph` 扩展加载并执行，**核心路径不导入、不加载 OpenVINO runtime**，也不依赖其他外部图推理 runtime。
- **让整张图尽可能留在 NPU，剩下的安全回退**：算子覆盖不足或硬件不支持的节点自动切段，回退到 PyTorch CPU / Intel XPU 执行，并给出逐段 trace 与原因，而不是静默算错。

一句话概括：**NPUX = 自研图前端 + 自研 ATen→IR lowering + 直接驱动 VCL 编译器 + 直接驱动 Level Zero 的 NPU 运行时**。

当前实机验证平台是 Intel **Meteor Lake NPU3720** 与 **Panther Lake NPU5010（B390，X60 实机冒烟 PASS）**；同时已经建立 3720 / 4000 / 5010 / 5020 多目标平台表，能离线编译第二、三代 NPU（Lunar Lake / Panther Lake / Wildcat Lake）对应的 blob。X60 已完成四目标编译侧能力标定（68 探针 × 67 ok）与运行时 `ZE_extension_graph` DDI ABI 的跨代自动适配（graph 1.0–1.8+ 自动选档）；5010 实机驱动 graph 1.18 / 1.8+ 下 relu/mlp maxabs=0、cos=1.0，旧 1.2–1.7 回退路径保留并仅由回调模拟覆盖；4000 / 5020 的实机运行验证仍待对应设备。

---

## 2. 为什么可以自建：编译器与运行时是解耦的

Intel 官方推理栈大致分为两层：

```
应用
 └─ OpenVINO Core / NPU plugin
     ├─ Compiler Adapter ──> VCL 编译器（IR → blob）
     └─ Zero Backend ──────> Level Zero + ze_graph 扩展 → npu_level_zero_umd.dll → npu_kmd.sys → NPU
```

关键事实是：**Level Zero 用户态驱动（UMD）只认 ELF64 格式的 blob，并不关心这个 blob 是谁生成的**。只要我们按照 VCL 的 IR 打包格式送图、用同一个 `compatibility_string` 生成 blob，驱动就会像执行 OpenVINO 产物一样执行它。

因此 NPUX 把官方栈中我们不想要的“整图框架层”拿掉，只保留两件必要的底层能力：

1. **VCL 编译器动态库** `openvino_intel_npu_compiler_loader.dll`：NPUX 只使用它的 C 接口做 IR → blob 编译，不创建 `ov::Core`、不加载 NPU plugin、不加载 OpenVINO runtime。
2. **Level Zero + `ZE_extension_graph`**：NPUX 自己管理设备、上下文、命令队列、IO 内存和 graph 执行。

这带来四个直接收益：

- **可控**：图长什么样、哪些算子下沉、哪里切段、权重放哪、内存什么时候复用，全部由 NPUX 自己决定。
- **轻**：运行时不需要解析 ONNX、不需要 OpenVINO 图对象、不需要额外图执行框架。
- **可诊断**：每个算子是否支持、为什么回退、每段在哪个设备执行，都能在 NPUX 内逐层记录。
- **可优化**：可以直接把 NPU 分配的 host 共享内存同时交给 PyTorch XPU 使用，实现 NPU + GPU 共享同一份权重池并行推理。

---

## 3. 总体架构与数据流

```
┌──────────────────────────────────────────────────────────────────────┐
│ 输入前端                                                              │
│   PyTorch 模型 ──torch.export──> ATen FX 图                            │
│   torch.compile(backend="npux") / TorchExportRunner                   │
│   自研 IR（GraphBuilder / graph.json）/ 架构构造器                     │
│   原生权重 .safetensors / .pth / .gguf（nf.load 统一入口）             │
└───────────────────────────┬──────────────────────────────────────────┘
                            │ 图重写 / ATen lowering / 切分 / 静态 shape
                            ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 自研 IR 与编译层                                                      │
│   521 个 ATen lowering 键 → 归一化 IR → VCL 编译 → blob(ELF64)        │
│   多目标平台表 3720 / 4000 / 5010 / 5020；兼容串与错平台预检           │
└───────────────────────────┬──────────────────────────────────────────┘
                            │ Level Zero（ZE_extension_graph）
                            ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 执行层                                                                │
│   NPU3720（主路径） ｜ CPU 自研执行器（保底/混合段）                   │
│   PyTorch XPU（SDXL 并行分支 / Torch 回退分支）                        │
│   共享 DRAM 权重池（zeMemAllocHost）：NPU + XPU 共用同一份原始权重      │
└───────────────────────────┬──────────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 对外接口                                                              │
│   Python API / WeightPack / CLI / HTTP / torch.compile backend         │
│   ComfyUI 插件（SDXL 共享池、NPU 模式切换、通用 Torch 子模块节点）      │
└──────────────────────────────────────────────────────────────────────┘
```

| 层 | 主要模块 | 职责 |
|---|---|---|
| 图前端 | `npux/frontend/torch_export.py`、`aten_lowering.py`、`rewrite.py`、`shapes.py`、`torch_compile_backend.py` | `torch.export` 抓图、图清理与重写、ATen 到 IR 的 lowering、静态 shape 与分桶、切分 NPU 子图 |
| 架构与权重 | `npux/frontend/rnn.py`、`npux/ir/`、`npux/formats/`、`npux/loader.py` | 原生 IR 构图、safetensors/pth/gguf 读取、原生权重挂载、模型构造器与 `nf.load` |
| 编译器 | `npux/vcl.py`、`npux/compat.py`、`npux/targets.py` | IR 打包与 VCL 调用、blob 兼容预检、多目标平台表 |
| 运行时 | `npux/zero.py`、`npux/device.py`、`npux/memory/`、`npux/backends/` | Level Zero 设备/命令队列、`ze_graph` 执行、共享内存池、NPU/CPU 后端 |
| 调度与打包 | `npux/schedule/`、`npux/dynamic/`、`npux/engine.py` | 多段图/跨设备 DAG、代价模型、自动路由、WeightPack、CLI/HTTP |
| 融合与专用图重写 | `npux/ir/`、`npux/frontend/complex_rope.py`、`fnet_fourier.py` | 静态 RoPE 表折叠、RMSNorm 缩放改写、softmax 后除、复数 RoPE 实数化、DFT 矩阵化等 |
| 集成 | `comfy_plugin/ComfyUI-NPUX/` | ComfyUI 插件节点、SDXL 共享池与 NPU+GPU 并行 |
| 验证 | `bench/`、`tests/` | 算子探针、整模型扫描、性能回归、全量单测 |

---

## 4. 核心工作原理

### 4.1 前端：先把 PyTorch 图变成可分析的 ATen 图

NPUX 不要求用户改写模型 forward。面对一个 PyTorch 模型，主线入口是 `torch.export`：

1. **捕获**：`torch.export` 把模型导出成 ATen FX 图，保留算子语义、参数和常量。
2. **图清理与归一化**：把导出图中不适合直接下沉的结构整理掉，例如：
   - 内联 `torch.no_grad()` / `set_grad_enabled` 等 HOP，避免整图被误判为控制流；
   - 对确实有下游读取的视图原地写（如 `output[:, t] = ...`、`param.div_(1)`、`mask[..., -1] = v`）做活性检测与功能化/常量折叠，保证语义等价；
   - 折叠静态形状链、常量 subgraph、静态 sin/cos 表（RoPE / 位置编码）；
   - 处理空 tensor、标量 f64 常量链、0-D shape 等导出边界。
3. **算子 lowering**：把 ATen 算子转换成 NPUX 内部 IR 的通用算子序列。当前注册表有 **521 个 ATen 键**，覆盖数学、归约、索引、形状、卷积、归一化、注意力、scatter、排序、直方图统计、RNN/状态空间分解等。
4. **切分**：支持下沉的连续算子合并成 NPU 子图；不能下沉的节点留给 PyTorch XPU 或 CPU。切分以“能合成一段就不切碎”为原则，目标整模型单段全 NPU、0 回退。
5. **编译与缓存**：按 shape 编译并缓存 blob；对动态 shape 使用分桶策略（见 4.4）。

`TorchExportRunner.from_module(model, (x,), fallback_device="auto")` 是稳定显式入口；`torch.compile(model, backend="npux")` 是自动一步接入入口，两者复用同一套 lowering、切分和运行机制。编译失败、捕获失败或 NPU 不可用时自动回退到原 PyTorch eager，并记录原因。

### 4.2 lowering：不是为某个模型写算子，而是把算子语义映射到 NPU 能执行的形状

NPUX 的算子实现遵循一个原则：**按算子语义与图模式做通用 lowering，模型扫描是用来发现缺口的，不是用来写模型专用分支的**。每一轮用一批模型/block 做全 NPU 扫描，暴露缺失的 ATen 算子或编译器限制，再修在通用 lowering / 图重写层。

之所以需要大量 lowering，而不是简单把 ATen 算子一一发到 IR，是因为 vpux 编译器和 NPU3720 有几类硬约束：

| 约束 | NPUX 的通用处理方式 |
|---|---|
| 没有布尔张量执行链（`Select/Greater/Less` 链在 vpux 上不可用或会触发类型问题） | 把 `where` / `masked_fill` / 比较类图标成**数值 0/1 掩码链**，用乘加、加减与 `Clip` 等价表达；边界值按 round-to-nearest 语义对齐 PyTorch |
| NPU 端口不吃 int64 激活 | int64 字面量索引内联为 i32 权重；运行时整数索引通过 `Cast(i32) + Gather`，或先在设备端算线性索引；整数输出需要时经浮点中转再 Cast 回 i32 |
| `ReduceL2` 等算子在 vpux `QueryNetwork` 阶段就失败 | `linalg_vector_norm(ord=2)` 改成 `Sqrt(ReduceSum(x²))`，`F.normalize` 整图可下沉 |
| `Sin/Cos` 不在能力表 | 用象限归约 + 偶次多项式近似；静态 RoPE 表走 `trig_fold` 直接折成 f32 常量 |
| GQA `Expand`/重复输入触发 `UnrollPermuteDMA` 等编译器断言 | 简化单侧 `Expand`、必要时拆成等价的逐元素/转置组合；`Concat` 重复端口时插入恒等 Mul |
| `conv1d/2d` 没有原生等价层 | 通用 `im2col` 滑窗（Pad + Gather + Concat + Reshape）后用 `MatMul`/2D Conv 执行 |
| `conv3d` 形态长尾 | X49 起支持“整块 patch 等价 MatMul”快路径；X51 新增 `groups=1` 通用形态：按时间核位置 `kd` 拆成 `kD` 个 2D Conv 累加，支持任意 kernel / stride / padding / dilation |
| `3D 池化 / ConvTranspose3d` | X52 把 `max_pool3d` / `avg_pool3d` / `adaptive_avg_pool3d` 的时间核折叠成 2D 池化（avg 支持 ceil_mode / count_include_pad / divisor_override；adaptive 非整除走平铺 Gather）；`conv_transpose1d` 复用原生层，`conv_transpose3d` 用“零插值 + 翻转核 Conv3D 拆 2D”等价实现 |
| `index_add / scatter_add / index_put / masked_scatter` | X53 用数值 one-hot 掩码 `1 - clip(|idx-arange|*4096, 0, 1)` 实现：`index_add`（及单索引 `index_put(accumulate=True)`）构造 `W[N,K]` 后一次 MatMul 对任意静态 K 求和；`scatter_add` / 覆盖写 `index_put` 逐切片累加或覆盖；`masked_scatter` 展平后 MatMul 前缀和 + Gather（X55 起按 256 一块分块+块间偏移，支持任意静态 N） |
| 分组卷积 / 转置卷积 / 膨胀池化 | X54 支持 `Conv3d groups>1`（透传 2D Conv group）、`ConvTranspose1d groups>1+dilation>1`（按组独立 ConvTranspose + 核零插值）、`ConvTranspose3d groups>1`（按组重排翻转权重走分组 2D Conv）、`MaxPool3d` 任意三轴 dilation（空间 dilation 用常量 Gather 采 tap，规避 vpux `Max striding levels exceeded`） |
| 索引 / scatter 长尾 | X55 新增 `scatter_reduce`（sum/mean/amax/amin/prod × include_self）、`index_fill`（`W@ones` 取并集掩码）、`index_copy`（逐位置覆盖写）、`take`（展平 Gather + 负索引归一）；`scatter_add` 源维上限提到 256（64 一块累加）；`index_put` 多索引 values 支持 trailing 维右对齐广播；`masked_scatter` 大 N 按 256 一块前缀和 |
| 卷积 / 池化长尾 | X56 支持 `conv3d/conv2d/conv1d` 字符串 `padding="same"`（仅 stride=1；显式 Pad 按 `total=dilation*(k-1)` 做左 `total//2`、右 `total-total//2` 的非对称补齐）与 `valid`；`conv2d groups>1` 走原生 `Conv.group`；`conv1d` 任意 dilation 与分组/深度组合（im2col Slice 起点 `off*d`）；`conv_transpose2d` 按组 Slice + `group=1` ConvTranspose + Concat，dilation 用核零插值展开；`max_pool1d/2d` 膨胀用显式 Pad（-30000 哨兵） + 逐 tap Gather + Max |
| 动态输出形态（X57） | `histc` 显式区间用「分箱号 Floor + 区间掩码 + one-hot + ReduceSum」全 NPU 下沉（覆盖 Aria MoE `topk→histc` 链）；`repeat_interleave` 编译期常量 repeats/buffer/标量张量用 `_const_eval_torch` 求值并推导静态输出 shape，展开 Gather（绕过 torch.export 未绑定符号 `u0`）；`nonzero`/`masked_select`/`unique`/`bincount`/运行时 repeats 以 `LoweringDynamicOutput` 给 `dynamic_output_shape` 显式回退诊断，`plan.dynamic_output_fallbacks` 与 `summary()` 可查 |
| 注意力 / Transformer 长尾（X58） | SDPA 共用 `_build_sdpa`：真 GQA（`enable_gqa=True` 且 kv head 整除）按 `repeat_interleave` 生成 `np.repeat(arange(Hkv), reps)` 索引 `Gather(axis=1)` 重复 k/v 头；单 kv 头不传 `enable_gqa` 时保留 MatMul 广播（Falcon MQA）；3D `(B,L,E)` 支持 `(L,S)` / `(B,L,S)` / bool mask；矩形 causal 左上对齐；CPU flash attention 变体仅下沉主输出；einsum 双操作数 `...` 省略号右对齐展开/广播；`embedding_bag` 逐袋掩码 + sum/mean/max（padding_idx、空袋、include_last_offset、per_sample_weights、常量/运行期 offsets） |
| 归一化 / 激活 / 数学与量化长尾（X59） | 激活 `softshrink`/`hardshrink`/`celu`/`relu6`；数学一元 `erfc`/`exp2`/`log2`/`log10`/`trunc`/`frac`/双曲/反三角/`atan`/`erfinv`/`sinc` 与二元 `logaddexp`/`hypot`/`atan2`；`linalg_vector_norm` 补 `ord=±inf`（`F.normalize(p=inf)`）；`fake_quantize_per_tensor_affine`（标量 + tensor_qparams）与 `fake_quantize_per_channel_affine` 按 `q=Clip(Round(x/scale)+zp,qmin,qmax)`、`y=(q-zp)*scale` 下沉；`_emit_sat01`/`_emit_sign_clip` 先归一化再乘安全增益避免 f16 掩码溢出，`atan2` 用恒正分母规避 vpux 负分母 Divide 异常 |
| 多目标平台与跨代 runtime ABI（X60） | 68 个统一 IR 探针在 3720/4000/5010/5020 四目标做 QueryNetwork + compile，均 67 ok / 1 fail（唯一 `ReduceL2`，四目标差异为空）；`Runtime` 按 `ZE_extension_graph` 版本限制只读 0..max_slot 槽位，1.8+ 用 `GraphGetProperties2 + GraphInitialize`，1.2–1.7 回退旧 `GraphGetProperties + GraphGetArgumentProperties3`，1.1/1.0 再退 argprops2/argprops；`ZeroAbiError` 与 `abi_report()` 给诊断；`NpuBackend.supports()` 接分目标表；**B390（5010）实机冒烟 PASS**（graph 1.18 / 1.8+，22 槽全 true，relu/mlp maxabs=0 / cos=1.0；原始日志 `docs/b390_smoke_out_2026-12-20.txt`） |
| `cumsum` 任意维 | 非末维先 Transpose 到末维，乘上/下三角矩阵（等价矩阵乘）再转回 |
| FNet 的 `fft_fftn().real` | 改写成实数 2D DFT 的两路矩阵乘：`C·x·C − S·x·S`，DFT 表静态折叠 |
| 复数 RoPE（DeepSeek MLA 等） | `complex_rope.py` 把 `polar/view_as_complex/复数 mul/view_as_real` 改写为 real/imag 实节点对 |
| f16 数值范围与抵消误差 | 大负常量钳到安全范围（如 `-1e4`/`-30000`）；`where` 写稳定形式 `a*m + c*(1-m)`；RMSNorm 做幂次缩放；softmax 做后除 pass |
| `adaptive_avg_pool2d` 任意输出尺寸 | 1×1 走 GlobalAveragePool；整除走 AveragePool；非整除按 PyTorch 分箱规则用 `Slice + ReduceMean + Concat` |
| 视图原地写与别名语义 | 活视图 `copy_`/`fill_` 触发功能化或把常量视图写烘进常量基张量，避免 DCE 误删或读到旧值 |

这些 lowering 都是**语义级通用实现**：同一个 `pool2d`、`conv2d`、`compare`、`gather`、`scatter`、`sort` 路径服务所有架构；不会出现 “if model == xxx 就走专用推理路径”。少数据于固定数学结构的前端模式改写（FNet 实数 DFT、复数 RoPE、静态 RoPE 表折叠）也是通用图模式改写，并配有单元测试。

### 4.3 编译：IR → VCL → ELF64 blob

- **IR 打包**：NPUX 自己生成 VCL 需要的 IR（XML + weights），只借格式，不通过 `ov::Model` / `opset13` / `ov.save_model`。打包头、输入输出 precision/layout、opset 版本等细节都按照实测 VCL 8.4 的约束处理。
- **调用 VCL**：使用 `openvino_intel_npu_compiler_loader.dll` 的 `vclExecutableCreate` 等 C 接口生成 **ELF64 blob**。它包含 `.metadata`、DMA/DPU 任务、MappedInference、常量数据等 section。
- **兼容性**：blob 内含 `compatibility_string`（如 `compiler=8.4;npu=3720;t=2;elf=1.2.0;mi=7.0.4`），NPUX 的 `npux.compat.check_blob()` 可以在加载前按目标平台校验 compiler / npu 字段，避免把错误代际的 blob 拿到实机上才失败。
- **多目标平台表**：`npux/targets.py` 支持 3720（Meteor Lake / Arrow Lake）、4000（Lunar Lake）、5010（Panther Lake）、5020（Wildcat Lake）四个目标；`Compiler(target=...)` 与 `compat.check_blob(target=...)` 不再硬编码 3720。N00 阶段 4/4 目标 × 2 图离线编译通过（共 8 blob）；X60 用 68 个统一 IR 探针对四目标做编译侧能力标定，均 67 supported / 1 failed（仅 `ReduceL2`，四目标差异为空），结果 `docs/x60_target_capability.json`。实机运行已验证 3720 与 **5010（B390，X60 冒烟 PASS：graph 1.18 / 22 槽、relu/mlp maxabs=0 / cos=1.0）**；4000/5020 的运行时 ABI 回退路径已实现并用回调模拟测试覆盖，真机数值仍需对应设备确认。
- **编译缓存与内存编译**：同一 shape/图的编译结果可复用；编译过程权重以 host 共享视图读取，不生成额外的 `weights.bin`。小图（如 1×64×512 @ 512×512 f16 MLP）的 VCL 编译约百毫秒级，稳定单次执行约 0.85 ms，说明 NPU 调度地板低，但大型模型耗时主要在权重搬运、分段调度与计算本身。

### 4.4 运行时：Level Zero + `ZE_extension_graph`

NPUX 的 NPU 运行时直接操作 Level Zero：

```
zeInit(0)
  → 枚举 driver/设备，按 deviceId + 目标表（3720/4000/5010/5020）选择 NPU
  → 读取 ZE_extension_graph 版本，按 append-only DDI 表安全读 0..max_slot 槽位
  → zeDeviceGet / zeContextCreate
  → zeGraphCreate(NATIVE, blob)
  → 属性查询：1.8+ 用 GraphGetProperties2；1.2–1.7 回退旧 GraphGetProperties
     参数属性：1.2+ 用 GraphGetArgumentProperties3（dims_count 精确 rank）
              1.1/1.0 回退 ArgProps2 / ArgProps（截尾部 1 启发式）
  → zeMemAllocHost(64 对齐) 绑定每个 IO 参数
  → GraphInitialize（仅 initStageRequired==2 且驱动提供 slot 22 时）
  → zeCommandListCreate → AppendGraphExecute → 命令队列提交并同步
```

几个实测确定的工程要点：

- **跨代 graph ABI 是 append-only，不能盲读高槽位**：3720 驱动暴露 graph 扩展 `(1,20)` 并带 `_1_8`（表到 slot 22，有 `GraphGetProperties2`/`GraphInitialize`）；X60 实机回传的 B390（5010）当前驱动暴露 graph 1.1–1.8（版本 `(1,18)`），同样 22 槽齐全、走 `graph-1.8+`；而 N01 时该机探针曾记录只有 1.1–1.3（表到 slot 14）。`Runtime` 仍按扩展版本限制读取范围，并自动选择 `graph-1.8+` / `graph-1.2+` / `graph-1.1` / `graph-1.0` 四档；1.2–1.7 路径不依赖 slot 21/22（保留给旧驱动，本机回调模拟覆盖），`abi_report()` 可打印设备号、扩展版本、档位、槽位存在性与 `missing_required`。
- **IO 内存必须来自 `zeMemAllocHost`**：普通 numpy/malloc 指针传给参数绑定接口会返回 `ERROR_INVALID_ARGUMENT`。NPUX 统一管理 IO 槽位和复用，并支持 `copy_output=False` 返回 NPU 输出视图以减少一次拷贝。
- **设备判定靠扩展而非厂商字符串**：枚举 Level Zero driver，扩展列表包含 `ZE_extension_graph` 的即 NPU（NPU3720 是 `0x7D1D`，Arc iGPU 是 `0x7D55`）；同驱动下多设备时再按 deviceId 匹配目标平台。
- **精度与 layout 枚举按实测表绑定**：FP16/FP32/BF16/I32 等 precision 与 NCHW/CHW/NC 等 layout 都有固定编码，错误猜测会静默算错或绑定失败。
- **blob 加载很轻**：加载 `zeGraphCreate` 是亚毫秒级，首次执行有初始化开销，之后是稳定态执行；NPU 子图被切得越碎，段边界的调度与同步固定开销越多，因此 NPUX 优先“合段”。

### 4.5 动态 shape：分桶 + 尾部 padding

Meteor Lake NPU 的硬件/编译器约束是不支持动态 shape，因此 NPUX 的通用策略是 **shape bucketing**：

- 为 batch / seq 等动态维准备有限桶（例如 16/32/64/128），运行时向上取整选桶并做尾部 pad。
- 对因果模型（Llama/Qwen 等），尾部 pad 不会被前面的 query 看到；
- 对双向模型（BERT 等），尾部 pad 会被 attention 看到，必须显式传入 `attention_mask`（构造器 `mask_input=True` 在 scores 上加 0 / 大负数），否则数值会静默错误；
- 超过最大桶默认按真实长度临时建 CPU 图完成（`stats["overflow_cpu"]` 计数），`NPUX_NO_OVERFLOW=1` 可恢复严格报错。
- 支持动态 batch/seq 的 `TorchExportRunner` 路径会在桶切换时复用编译缓存；`bench/torch_xpu_matrix.py` 的静态/动态矩阵 16/16 全绿。

### 4.6 回退与多段执行：能全 NPU 就全 NPU，不能的部分明确交还 PyTorch

- **算子级切分**：不支持或当前未覆盖的 ATen 节点不硬塞进 NPU 段，而是由 PyTorch CPU/XPU 执行。输出 trace 形如 `NPU → XPU(sin) → NPU`，可用于定位回退点。
- **CPU 自研执行器**：保留 73 个算子的 CPU 执行器，支持非 NPU 图的纯 CPU 运行与 NPU/CPU 混合 plan。
- **显式诊断**：新增不支持算子时给出明确原因；`fallback_reasons`、`runtime_index_fallbacks` 等字段记录回退原因，不静默降级。三端都不支持的算子直接报错。
- **自动路由**：多段 pack 支持 `--plan auto`，按 S5 代价模型与实测 profile 选择设备；未知模型首次自动采集 profile，并用模型指纹校验缓存；`bench/g5` 相对穷举 oracle 差距 6.94%。
- **SDXL 的 NPU + GPU 并行**：GPU 分支走 PyTorch XPU，不使用自研 OpenCL 后端；NPU 负责 23 段 UNet 中的一部分，GPU 负责其余部分，两路并发执行。

### 4.7 权重与共享内存：原生读取、不落 `weights.bin`、NPU/XPU 共用池

这是 NPUX 与“导出 ONNX/IR 后重新打包权重”的路径最大的工程差异之一。

- **原生权重挂载（NativeWeightSource）**：`nf.load` 直接读取 `.safetensors` / `.pth` / `.gguf` 的原始权重缓冲，支持按原生名字映射到图；不生成 `weights.bin`，不做离线 QDQ，不复制一份量化权重。
- **共享 DRAM 池**：`npux/memory/` 用 `zeMemAllocHost` 在 NPU context 下分配一个大缓冲池，权重直接放在池中。实测约束是 **单向零拷贝**：GPU 可以读写 NPU 分配的缓冲，但 NPU 只接受自己 context 分配的指针；因此池的所有者是 NPU，GPU/CPU 作为借用方。这样 NPU 和 PyTorch XPU 可以引用同一份权重地址做并行计算，不必把 5GB 级权重各拷一份。
- **实测规模**：SDXL UNet 1672 个权重、约 5.12GB，挂载初始化 4.55s（其中 1632 个权重直拷 4.48GB、40 个权重转置、峰值临时内存 56.3MB）；MobileNetV2 池 6.98MB / 106 张量；BERT-base 池 14.17MB / 9 张量。通用 WeightPack（独立 CLI/HTTP）与原子图运行时逐位一致（maxabs=0.0）。
- **内存预检**：`NPUX_MEM_LIMIT_GB`（默认 4 GiB）在编译前拒绝超限图并给出数字；`NativeWeightSource` 权重 host 共享、临时拷贝编译后释放、磁盘写入 0 B。
- **WeightPack 打包**：`pack.json + weights.bin + blobs/*.blob + ir/*.json` 是可选的自包含分发格式，与模型架构解耦；也可以选择原生挂载路线不落 `weights.bin`。

---

## 5. 功能总览

### 5.1 输入与接入方式

| 入口 | 用途 |
|---|---|
| `nf.load(path, config=..., device="npu")` | 读取 safetensors / pth / gguf 原生权重，按架构构造器建图并运行 |
| 自研 IR（`GraphBuilder` / `graph.json`） | 直接构图或从 JSON 图导出/运行 |
| `TorchExportRunner.from_module(model, (x,), fallback_device="auto")` | PyTorch 模型稳定接入，自动切 NPU 子图，支持动态分桶、权重零副本、trace |
| `torch.compile(model, backend="npux")` | 不改 forward 的一步接入，自动回退到 PyTorch XPU/CPU |
| `python -m npux.dynamic.cli ...` | WeightPack 导出/校验、profile、自动路由、CPU/NPU 混合 plan、本地 HTTP 服务 |
| ComfyUI 插件 `comfy_plugin/ComfyUI-NPUX/` | SDXL 共享池加载、NPU/GPU/NPU+GPU 模式切换、通用 Torch 子模块节点 |

### 5.2 设备与执行策略

- `device="npu"`：NPU 主路径，按能力表逐算子选择。
- `device="cpu"`：自研 CPU 执行器，作为保底与回退。
- `device="auto"` / `--plan auto`：按能力与代价模型选端；支持 `--plan '{"default":"npu","segments":{"seg_b":"cpu"}}'` 这类逐段混合。
- GPU 不提供自研整图后端；SDXL 并行与 PyTorch 回退中的 GPU 分支统一走 PyTorch XPU。

### 5.3 算子与整模型覆盖

**三个探针口径均满覆盖：**

| 口径 | 结果 |
|---|---|
| 最小集算子探针 | **82/82 = 100%**（partial / fallback / export_fail 全 0） |
| 真实模型用法探针（64 用例） | **64/64 = 100%**（X16 补完任意输出 `adaptive_avg_pool2d` 后） |
| 整块结构探针（12 个真实 block） | **12/12 = 100%** |

**整模型 / 架构扫描（X17–X60 重点结果）：**

- **X17–X20**：torchvision ResNet18、MobileNetV3-Small、transformers BERT-tiny 3/3 单段全 NPU 0 回退；padding `attention_mask` 3/3；BERT token_type / DistilBERT / GPT-2 / ViT 4/4；六架构压力扫 5/6（T5 卡 vpux 编译器 pass，前端 0 回退）。
- **X21–X31**：多轮 decoder 扫描累计 52 个配置（Llama / Qwen / Mistral / Gemma / GPT-NeoX / Phi / Falcon / BLOOM / MPT / Gemma2 / Phi3 / Cohere2 / OLMo / DeepSeek-V2 等）；MoE 稀疏路由累计 23 个架构；每轮均为单段全 NPU 0 回退。
- **X32–X39**：Qwen3-Next / Qwen3.5-MoE GatedDeltaNet 线性注意力 2/2、混合层 5/5、MiniMax / Jamba 6/6、Zamba2 2/2、Mamba2 / RWKV / Zamba v1 / RecurrentGemma 5/5、SSM 9/9、剩余 Decoder/Encoder 16/16、FNet / Chameleon / Gemma3n-Text 3/3。
- **X40–X43**：遗留编码器 6/6、Seq2Seq + 遗留编码器 12/12、遗留/多模态文本 19/19 + 6/6。
- **X44–X49**：视觉 / 音频 / OCR 大规模扫描共 **83 个架构**——X44 视觉 + xLSTM 14/14、X45 视觉骨干 15/15、X46 音频/语音编码器 12/12、X47 视觉基础/深度/超分/视频 12/12、X48 torchvision 21/21、X49 OCR/文档视觉 9/9。
- **X50**：通用 4D `im2col`/`col2im`、`argsort`/`sort`、`scatter_.src`、`empty` 等高频缺口算子；MobileViTV2 微型整模型单段全 NPU 0 回退。
- **X51**：通用 Conv3d（时间核拆 2D Conv 求和，`groups=1`）；VideoMAE 微型、Vivit 微型整模型单段全 NPU 0 回退（52 / 71 节点）。
- **X52**：3D 池化（`max_pool3d` / `avg_pool3d` / `adaptive_avg_pool3d`）与 `conv_transpose1d` / `conv_transpose3d`；微型 3D U-Net（5 节点 / 81 IR ops）单段全 NPU 0 回退，cos 1.0000000000，maxabs 4.87e-5。
- **X53**：`index_add`、`scatter_add`、`index_put`、`masked_scatter` 4 类长尾索引/scatter 通用 lowering，15 项测试全部 1 段全 NPU 0 回退；注册表 426→434 键。
- **X54**：`Conv3d groups>1`、`ConvTranspose1d groups>1+dilation>1`、`ConvTranspose3d groups>1`、`MaxPool3d` 任意三轴 dilation，13 项测试全部 1 段全 NPU 0 回退；注册表保持 434 键。
- **X55**：索引/scatter 长尾：新增 `scatter_reduce`（sum/mean/amax/amin/prod）、`index_fill`、`index_copy`、`take`；`scatter_add` 源维 >64 分块（上限 256）、`index_put` 多索引 trailing 广播、`masked_scatter` N>1024 分块；23 项新测试 + 23 个真实 MoE 稀疏层架构整层回归全通过（全部 1 段全 NPU 0 回退）；注册表 434→446 键。
- **X56**：卷积/池化长尾：`conv3d/conv2d/conv1d` 字符串 `same` padding（含偶有效核非对称、groups/dilation 组合）、`conv_transpose2d groups>1/dilation>1`、`max_pool1d/2d dilation>1`（显式 Pad + Gather tap + Max，含 ceil）；23 项新测试全 1 段全 NPU 0 回退；注册表 446→448 键。
- **X57**：动态输出形态静态化与诊断：`histc` 显式区间分箱下沉（含 Aria 式 `topk→histc` MoE 统计链）；`repeat_interleave` 常量 repeats（含 buffer/标量张量/dim=None/output_size）静态推导 shape + Gather；`nonzero/masked_select/unique/bincount` 与运行时 repeats 给 `dynamic_output_shape` 诊断并进 `plan.dynamic_output_fallbacks` / `summary()`；22 项新测试（全 NPU 项精确对拍）；注册表 448→467 键。
- **X58**：注意力 / Transformer 长尾：SDPA 真 GQA（`enable_gqa=True` + kv head 整除 → Gather 重复）、单 kv 头广播（Falcon MQA/ALiBi）、3D `(B,L,E)` 带 `(L,S)/(B,L,S)/bool` mask、矩形 causal、CPU flash attention 变体（仅主输出 0）；einsum `...` 省略号与广播；`embedding_bag` sum/mean/max + padding/空袋/include_last_offset/per_sample_weights/常量与运行期 offsets；34 项新测试全单段全 NPU 0 回退（含 mini GQA block）；注册表 467→472 键。
- **X59**：归一化 / 激活 / 数学与量化长尾：激活 `softshrink`/`hardshrink`/`celu`/`relu6`；数学一元/二元 `erfc`/`exp2`/`log2`/`log10`/`trunc`/`frac`/`sinh`/`cosh`/`asinh`/`atanh`/`atan`/`asin`/`acos`/`erfinv`/`sinc`/`logaddexp`/`hypot`/`atan2`；`linalg_vector_norm ord=±inf`（含 `F.normalize(p=inf)`）；QAT 伪量化 `fake_quantize_per_tensor_affine`（标量 + tensor_qparams）与 `fake_quantize_per_channel_affine`（buffer/内联常量）；28 项新测试全部单段全 NPU 0 回退（含 Linear→ReLU6→normalize p=inf→fake_quant 混合块，maxabs 9.28e-5 / cos 0.9999999979）；注册表 472→521 键。
- **X60**：多目标平台（4000/5010/5020）运行时 ABI 适配与能力表重标定：68 探针 × 4 目标编译侧标定均 **67 supported / 1 failed**（唯一 `ReduceL2`，四目标差异为空）；`Runtime` 按 graph 1.0–1.8+ 自动选 DDI 档位（旧 1.2–1.7 走旧 props + argprops3），新增 `ZeroAbiError` 与 `abi_report()`；`NpuBackend.supports()` 接入分目标表；B390 冒烟包重建并在 3720 自检 PASS；**5010（B390）实机回传 PASS**（graph 1.18 / 1.8+，22 槽齐全，relu/mlp maxabs=0 / cos=1.0，日志 `docs/b390_smoke_out_2026-12-20.txt`）；24 项新测试通过（含 1.3/1.1/1.0 回调模拟与真机 Add 小图；不增 lowering 键，仍 521 键）。
- **注册表规模**：从 X7 的 148 键增长到 **521 个 ATen lowering 键**（X50/X51 保持 415，X52 +11，X53 +8，X54 保持 434，X55 +12，X56 +2，X57 +19，X58 +5，X59 +49，X60 不增）。
- **回归门禁**：全量 `pytest tests` 收集 **898 项**，897 passed，0 failed，1 skipped（exit 0）。阶段 `bench/selfcheck.py --full` 最近一次全绿在 X49（3 项，742.3s），X50–X60 后待重跑。

> 注：以上数字来自各阶段真机 NPU 数值对拍（X60 含四目标编译侧能力标定、回调模拟与 3720 / B390 5010 实机冒烟验证），阈值与逐模型明细见 `docs/x7_…` 至 `docs/x60_…` 报告。

### 5.4 性能与集成实测（参考平台）

**硬件与软件环境（所有未特别说明的实测数字均在此平台采集）：**

| 项目 | 配置 |
|---|---|
| 设备 | Redmi Book Pro 14 2024 |
| 处理器 | Intel Core Ultra 5 125H（Meteor Lake，14 核 18 线程） |
| 内存 | 32 GB LPDDR5X（8×4 GB SK Hynix H58G76BK7HX095，标称 8533 MT/s，实际配置频率 7467 MT/s） |
| 核显 | Intel Arc Graphics（共享系统内存，驱动 32.0.101.9261） |
| NPU | Intel AI Boost NPU3720（Meteor Lake，PCI 8086:7D1D，标称 11 TOPS INT8，驱动 32.0.100.5600） |
| 操作系统 | Windows 11 家庭版 10.0.26300 |
| 编译器与运行时 | VCL 编译器 8.4；Level Zero `ZE_extension_graph`；NPU3720 兼容串 `compiler=8.4;npu=3720;t=2;elf=1.2.0;mi=7.0.4` |
| 软件栈 | Python ≥ 3.10；PyTorch XPU 分支：ComfyUI 0.19.3 内置 torch 2.13.0+xpu；测试用 torch 2.14.1+cpu |

**五模型 NPU 延迟（min of 7，cos 全部 ≥ 0.99998）：**

| 模型 | NPU 延迟 |
|---|---|
| ResNet18 | 3.40 ms |
| MobileNetV2 | 2.27 ms |
| BERT-base | 15.57 ms |
| Whisper-tiny encoder | 33.73 ms |
| Qwen2.5-0.5B prefill | 39.24 ms |

`bench/p3_regression.py` 的同进程中位口径下，NPU 相对 CPU 参考实现快 **8.97–15.95×**（完整表见 `docs/performance.md`）。

**SDXL 1080×1920，8 步（ComfyUI 0.19.3）：**

| 指标 | 纯 GPU（PyTorch XPU） | NPU + GPU 并行 |
|---|---|---|
| API wall | 159.44 s | **134.95 s** |
| 采样耗时 | 约 131 s | **97.35 s**（稳态约 11.9 s/步） |
| 成图质量 | 基线 | 对纯 GPU PSNR 25.95 dB |

10 步并行：API wall **155.56 s**、采样 117.41 s。

**其他实测点：**

- `torch.compile(backend="npux", options={"fallback_device": "xpu"})` 的 `NPU → XPU(sin) → NPU` trace：cos `0.999999946`，maxabs `4.12e-4`，events=1，权重 host 共享、磁盘写入 0。
- X6 矩阵（CPU/XPU fallback × 4 个基准 × 静态/动态 shape）：**16/16 全绿**，cos `0.999999634–0.999999949`，maxabs ≤ 0.00199，权重临时拷贝 0 B、磁盘写入 0 B。
- G4 原生挂载：MobileNetV2 导出 2.63s、无 6.98MB `weights.bin`、cos `0.99999153`；Qwen3.5-4B GGUF（q4_k+f32）子图 cos `0.99999992`，NPU/XPU 共用池 maxabs `6.1e-5`。

---

## 6. 已知边界与适用性

| 维度 | 边界 |
|---|---|
| 动态 shape | Meteor Lake NPU 不支持动态 shape，必须分桶；超最大桶默认 CPU 完成（可关）；If/Loop/Scan 走 CPU 回退 |
| 算子硬限制 | `GridSample` / `NonMaxSuppression` 在 NPU3720/vpux 上无可用层或真值不可得，明确回退；`rand` / `randn` 属于非确定性 RNG，不伪造静态值，保持回退；`nonzero` / `unique` / `masked_select` / `bincount` 等运行时长度输出保留回退并给 `dynamic_output_shape` 诊断 |
| 当前 X 系列未覆盖（截至 X60） | 字符串 `padding="same"` 仅支持 `stride=1`（PyTorch 语义）；`conv_transpose2d` 仍要求输出形状与导出形状一致且不改无效 padding/output_padding 组合；`max_pool1d/2d` 膨胀路径以 `-30000` 作填充哨兵且图规模随 `kH*kW` 个 tap 增长；`max_pool3d` 核体积 >125；索引/scatter 剩余边界（`index_add` 非 dim 维需与 self 完全一致、`scatter_add` 源维 >256、`scatter_reduce` 源维 >128/index-src 不同形、`index_put` 非 1D 索引/逐项 K>64、`masked_scatter` 外部 bool placeholder、`index_copy` K>64、`take` 超出单次 `+N` 范围的越界负索引）；`histc` 默认 `min==max==0` 自动量程与非有限输入未下沉，显式区间 one-hot 中间张量 `[N,bins]`；`repeat_interleave` 仅常量 repeats，运行时 repeats 即使给 `output_size` 也未展开索引；SDPA GQA 仅 `enable_gqa=True` 且 kv 头整除、`dropout_p!=0` 不支持、矩形 causal 常量掩码上限 4M；CPU flash attention 仅主输出 0（logsumexp 辅助输出回退）；einsum 仍限双操作数，单输入重复下标与显式输出缺失省略号拒绝；`embedding_bag` 仅 2D 权重 + 1D indices/offsets、`per_sample_weights` 仅 sum、辅助输出 1/2/3 未下沉；X59 新增边界：`lgamma`/`digamma`/`polygamma`/`logaddexp2`/Bessel `i0/i1` 等特殊函数未覆盖，`atan`/`asin`/`acos`/`erfinv`/`sinc` 为多项式或迭代近似（f16 abs 误差 1e-3~3e-3），`atanh` 仅验证 `|x|≤0.9`，`linalg_vector_norm` 仅补带显式 dim 的 `ord=±inf`（`ord=2` 全轴无 dim 仍保持原边界），`fake_quantize` 仅前向伪量化且要求 `scale>0`/通道数一致，`quantize_per_tensor`/`dequantize` 等 quantized dtype 未实现；通用复数/FFT/STFT 长尾、动态 expert 循环与未绑定符号形状 |
| 编译器边界 | T5 等个别结构前端已 0 回退但卡在 vpux `TileActShaveKernelTask` / `UnrollPermuteDMA`；遇到时记录为编译器限制，不伪装成全 NPU |
| 多代 NPU | 5010（B390）已实机冒烟 PASS（当前驱动 graph 1.18 / 1.8+，relu/mlp maxabs=0）；4000/5020 目前只有离线编译级证据（X60 四目标 68 探针标定），实机驱动与数值验证仍待对应设备；graph 1.0–1.7 旧 ABI 路径仅回调模拟覆盖，旧 API shape 推断用截尾部 1 启发式 |
| 线程安全 | 单个 `Model` 非线程安全（命令列表与 IO 槽位复用），多线程请各自 `nf.load()` |
| 已移除实验 | 自研 OpenCL GPU 后端、离线 QDQ、ONNX 前端/加载均已移除；SDXL GPU 并行使用 PyTorch XPU，不是 NPUX 自研 GPU 后端 |
| 不做什么 | 不重写 vpux 编译器，不修改 NPU 驱动/固件；兼容性以 `compatibility_string` 预检为准 |

---

## 7. 最小上手路径

```powershell
# 最小闭环：自研 IR → VCL blob → NPU → 数值对拍
.\.venv\Scripts\python.exe examples\mlp_e2e.py

# PyTorch 模型：torch.export 抓 ATen 图，自动切 NPU 子图
.\.venv\Scripts\python.exe bench\poc_torch_export_npu.py

# 全量回归
.\.venv\Scripts\python.exe -m pytest tests

# 全量自检（发布闸）
.\.venv\Scripts\python.exe bench\selfcheck.py --full
```

```python
import torch
import npux.frontend.torch_compile_backend  # 导入即注册 backend="npux"

model = model.eval()
cm = torch.compile(model, backend="npux", options={"fallback_device": "cpu"})
y = cm(x)
```

更完整的安装、WeightPack CLI、SDXL/ComfyUI 配置与支持范围见 `docs/usage.md`；底层接口实测记录见 `docs/architecture.md`；各阶段实现与验收数据见 `docs/roadmap.md` 以及各阶段报告（`docs/x7_…` 至 `docs/x57_…`）。

---

## 8. 术语表

| 术语 | 含义 |
|---|---|
| VCL | Intel NPU Compiler Library，`openvino_intel_npu_compiler_loader.dll` 暴露的 C 接口，负责 IR → blob |
| blob | VCL 生成的 ELF64 可执行图，内含操作任务描述、常量与兼容性元数据 |
| `ZE_extension_graph` | Level Zero 的图执行扩展 DDI，NPUX 通过它 `zeGraphCreate` / `zeGraphInitialize` / `AppendGraphExecute` |
| ATen | PyTorch 的 C++ 算子层，`torch.export` 导出的图由 ATen 算子组成 |
| lowering | 把 ATen / 高层算子改写为 NPU 可执行的 IR 算子组合的过程 |
| vpux | Intel NPU 编译器的后端图优化/代码生成组件，许多形状与算子限制来自它 |
| 分桶（bucketing） | 把动态 shape 向上取整到预编译的固定 shape 桶，尾部 padding 后执行 |
| WeightPack | NPUX 的自包含权重包格式：`pack.json + weights.bin + blobs/*.blob + ir/*.json` |
| NativeWeightSource | 直接挂载 `.safetensors`/`.pth`/`.gguf` 原始权重、不写 `weights.bin` 的加载方式 |
| XPU | PyTorch 对 Intel GPU（Arc Graphics）的设备后端，NPUX 只把 XPU 用作 SDXL 并行分支与 Torch 回退设备 |
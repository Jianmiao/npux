# P11 兼容性工程：从“模型白名单”到“尽力执行”

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


> 本计划解决的不是“NPU 算力再高一点”，而是用户指出的根问题：
> **模型必须先经过专用格式转换和厂商编译器准入，否则连跑都跑不了。**
>
> 目标不是承诺“所有 GPU 能跑的模型都能在 NPU 上跑得快”，而是把 NPU 从
> “过不了闸就 0”改成“能跑的部分跑 NPU，不能跑的部分自动切走，且告诉用户为什么”。
> 一句话：**从“准入制”改成“尽力执行 + 可解释失败”。**
>
> **总计划已合并 P12 图像垂直**，统一排期与门禁见 `docs/p11_p12_master.md`；
> 本文保留 P11 的详细工作包与验收口径。
>
> **2026-12-14 决策：Qwen3.5-4B 作为 P11 主验收目标；9B 降为尺寸扩展/负向边界，
> 不再作为“全 NPU 必须 logits≥0.99”的门禁。** 4B 三段切分 seq8/16/32 已录入
> logits cos ≥0.99999；32 层 prefill 2.72s，logits 投影热调用 0.04s；已用可变
> attention mask 跑出连续 16 token 生成。9B 只保留“可跑、可解释、可混合”的记录。

---

## 一、现状基线（计划的事实起点）

| 项目 | 当前结果 | 含义 |
|---|---|---|
| P9 通用 ONNX 模型 | 9/10 整图 NPU，cos 0.9999889–1.0 | “未适配模型”并非全无希望，缺口主要在前端静态化 |
| 算子语料 | 59/62 = 95.2%，OV 神谕 60/62 | 硬限制 2 个：GridSample、LogSoftmax |
| Qwen3.5 4B | 全 NPU 质量不达标；三段切分 seq8/16/32 过线，logits cos ≥0.99999 | 数值问题可以用“NPU 前缀 + CPU recurrent + NPU 后缀”绕开 |
| 动态 shape 单 blob | 不可行（vpux `AffineReshape` 拒绝动态维） | 只能桶化，不能承诺任意长度零浪费 |
| 量化 | 当前是离线反量化，省磁盘不省内存；NPU 无原生 int4 | 9B Q4 在 NPU 侧会膨胀成 f16 |
| Qwen3.5-9B Q4_K_M | 8.954B 参数；磁盘 5.67GB；f16 17.91GB；int8 8.95GB | 整模 f16 在 31.5GB 机器上余量很小；逐层 f16 约 560MB/层可行 |
| 运行时 | 已有 blob 缓存、compat 四元组预检、三端调度 | 具备做“自动落端”的基础，但缺统一准入入口 |

**结论**：兼容性问题的主因不是“NPU 没有这个算子”，而是三件事叠加：
1) 前端不能把陌生模型静态化；2) 编译器只接受有限的 shape/精度/算子组合；
3) 失败后没有自动回退和可读原因。P11 按这三层拆。

---

## 二、兼容性的定义（避免空泛承诺）

一个模型算“兼容”，必须满足下面三条之一，并且有记录：

1. **整图 NPU**：`device="npu"` 严格编译通过，全图 NPU 执行，cos ≥ 0.9999。
2. **自动混合**：`device="auto"` 能给出切分方案，NPU 段执行、CPU/GPU 段回退，
   端到端数值达标，报告中列出每个回退段及原因。
3. **可解释失败**：确实无法执行时，返回结构化失败码（F1–F9）+ 中文可操作建议，
   不允许只甩驱动错误码。

“兼容”不等于“快”。9B 逐层流式能跑但慢，算兼容；Z-Image 编译通过但 20 步要几分钟，
不算可用，计划里只作为负向对照。

---

## 三、验收指标（Definition of Done）

| # | 指标 | 口径 | 目标 |
|---|---|---|---|
| D1 | 一站式准入 | 一条命令跑完模型矩阵，不需要模型专用脚本 | `nf run <model> --device auto` 或 `bench/admission.py` 一条命令 |
| D2 | 模型矩阵覆盖 | 12 个模型，记录 full/hybrid/fail | full ≥ 7，hybrid ≥ 4，unexplained fail = 0 |
| D3 | 4B 主目标 | Qwen3.5-4B，三段切分（NPU 前缀 + CPU recurrent + NPU 后缀） | seq8/16/32 桶；logits cos ≥0.99；连续生成 ≥16 token |
| D4 | 4B 常驻化 | int8 权重 + 图内 DequantizeLinear | 峰值内存 ≤10GB；cos ≥0.99；连续 ≥16 token |
| D3b | 9B 尺寸扩展（非门禁） | Qwen3.5-9B Q4，逐层流式 | 记录最终 logits cos、混合形态与失败边界；不要求 ≥0.99 |
| D5 | ASR 结构扩展 | Cohere transcribe，3 个音频桶 | CER/WER 相对 GPU 参考劣化 ≤2%；回退段有记录 |
| D6 | 前端覆盖 | P9 通用模型 + 算子语料 | 通用模型 full ≥9/10；算子语料维持 ≥59/62，硬限制有解释 |
| D7 | 回归 | 五基准模型 × 三端 | cos ≥0.9999；延迟相对基线劣化 ≤10% |
| D8 | 可解释性 | 失败样本 | 每个 fail 都有 F 码、根因层、下一步建议；`nf plan` 可打印落端预判 |

> 性能指标只对五基准模型和已有混合调度生效；9B、ASR 的速度单独记录，不设硬门槛。
> 兼容性优先于速度，这是本阶段的明确取舍。

---

## 四、模型矩阵（12 个，按“缺口类型”选，不按知名度选）

| 模型 | 格式 | 域 | 当前状态 | 主要缺口 | P11 目标 |
|---|---|---|---|---|---|
| ResNet18 | ONNX | CV | full NPU | 无 | 回归基线 |
| MobileNetV2 | ONNX | CV | full NPU | 无 | 回归基线 |
| BERT-base | ONNX | NLP | full NPU | 无 | 回归基线 |
| Whisper-tiny | ONNX | Audio | full NPU | 固定长度 | 音频桶回归 |
| Qwen2.5-0.5B | ONNX | LLM | full NPU | 无 | 回归基线 |
| Qwen3.5-4B | HF safetensors | LLM | 三段切分 | recurrent 精度 | 保持 seq8/16/32 过线 |
| Qwen3.5-9B | GGUF Q4_K_M | LLM | 未接入 | 尺寸 + 量化 + 新架构 | 先逐层 f16，再 int8 常驻 |
| Cohere transcribe | safetensors | ASR | 未接入 | Conformer/变长音频/新算子 | 3 桶 hybrid 或 full |
| GPT-2 small | ONNX | NLP | full NPU | 无 | 文本整型 IO 回归 |
| ViT-B/16 | ONNX | CV | full NPU | 无 | 通用 Transformer 回归 |
| Swin-T | ONNX | CV | fail | shape 链未折干净 | full NPU |
| Z-Image Turbo int8 | safetensors | Diffusion | 未接入 | DiT 计算量 | 只做“计划判定为不可用”的负向对照 |

选型理由：
- 9B 是“同架构、只放大尺寸”，用来证明方法可复制，不引入新算子变量。
- Cohere 是“新结构、变长输入”，用来证明不是只会跑 Transformer 解码器。
- Swin 是“前端 shape 链”失败样本，修它等于修一类静态化问题。
- Z-Image 是“算力边界”样本，用来防止把“编译成功”误当成“能交付”。

---

## 五、工作包（W0–W8）

### W0 准入测试与失败分类（先做，不改模型）

产出 `bench/admission.py`：
- 输入模型路径、格式、参考后端（CPU/OV/llama.cpp）。
- 流程：`detect_format → nf.load → coverage → 严格 NPU 编译 → 失败则 auto 切分 → 参考对拍 → 记录`。
- 输出 `bench/model_cards/<model>.json`，字段固定：
  `format / params / ops_total / folded / npu_segments / fallback_segments / cos / max_abs / compile_s / peak_mem_mb / tokens_s / failure_code / root_cause / next_action`。
- 失败码 F1–F9 见第六节；每个失败必须能落到一个 work package。

验收：12 个模型各出一张卡；同一命令可重复；不新增任何模型专用脚本。

### W1 前端通用化（把“陌生模型”变成“可分析图”）

- ONNX opset 17–21 的 shape inference 与静态折叠补强，优先修 P9 遗留的
  `Concat_5`/`Reshape_4` 这类 shape 链；Swin 作为验收样本。
- GGUF 直读扩展到 Qwen3.5 hybrid 架构：`qwen35.*` 元数据、linear attention、
  `ssm.*`、tied embedding；先支持 Q4_K_M 反量化到 f16。
- safetensors 构造器补 Cohere ASR 的 Conformer/CTC 结构；不要求一次全图，
  先让 `nf.load` 能产出可分析图。
- 量化算子词汇：`MatMulNBits`、`DequantizeLinear`、`QuantizeLinear`、
  `DynamicQuantizeLinear` 的 IR 映射与常量折叠边界。
- `nf coverage --explain`：按算子类型输出“NPU 执行 / 前端折叠 / 回退 / 硬限制”，
  并给出该算子对应的 OV IR 层名或分解配方。

验收：Swin 整图编译通过；Cohere 图能加载并出 coverage；Qwen3.5-9B GGUF 能解析出
32 层参数与张量名，不要求立刻跑。

### W2 形状与桶（把“动态”变成“有限静态”）

- 统一桶注册表：文本 seq 8/16/32/128；音频 1/5/10/30 s；图像 224/384/512。
- `nf.load(..., buckets="auto")`：按模型声明的动态轴自动选桶，溢出回退到更大桶，
  超上限给明确错误；不再要求手工传 `--bucket`。
- attention mask / padding 语义固化：桶内 pad 不参与 attention；seq 变化导致的
  top 差异必须归因到参考后端，不混入切分误差。
- KV cache / linear attention state cache 的桶化接口预留；P11 先做 prefill，
  自回归状态缓存单列 P12，不阻塞兼容性验收。

验收：Qwen3.5-4B seq8/16/32 一条命令跑通；Cohere 3 个音频桶能选桶；
桶命中率、溢出次数、编译耗时进 model card。

### W3 切分与回退（把“跑不了”变成“部分跑”）

- 能力查询：`NpuBackend.query` 输出每层/每算子是否可编译；前端折叠后再查。
- 代价模型加入段边界、回退传输、内存峰值三项；DP 切分输出“NPU 段 / CPU 段 / GPU 段”。
- 两种模式：
  - `--device npu`：严格模式，失败即报错，用于验收“全 NPU”；
  - `--device auto`：尽力模式，失败段自动回退，用于兼容性。
- 段边界数值对拍：每个切点输出 cos/max_abs；切点选择按张量名而非固定节点名，
  避免 seq 变化后切错（P10 已踩过 `Reshape_16` 的坑）。
- 回退记录进报告：段号、算子列表、原因码、回退端、耗时占比。

验收：Cohere 至少 1 个桶走 hybrid 且数值达标；Qwen3.5-4B 三段切分不回归；
`nf plan` 能在不执行的情况下打印预计落端与内存。

### W4 量化直通（真正的杠杆）

当前 `quant.py` 是离线反量化：int8 存盘、加载还原 f32，省磁盘不省内存。
P11 要把它改成**图内反量化**：

- 权重按输出通道（或 group）量化成 int8 + scale，IR 中保留 `DequantizeLinear`
  或 `Convert + Mul`，让 NPU 在 MatMul/Conv 前就地反量化。
- 先验证 NPU 是否接受 `int8 权重 → f16 激活` 的 MatMul；若不接受，退回
  “逐层 f16 流式”，不硬碰。
- int4 只做存储格式（nibble pack）和 GGUF 兼容，不承诺 NPU 原生 int4；
  因为硬件/编译器没有这条路径。
- 9B 目标：int8 权重 8.95GB + 激活/中间层，峰值 ≤10GB；对比 f16 逐层流式，
  记录 tokens/s 和 cos。

验收：9B int8 常驻连续 16 token；cos ≥0.99；内存 ≤10GB；若失败，输出明确的
F5/F6 失败码和退回方案，不静默降级。

### W5 模型攻坚（三个样本，按顺序）

1. **Qwen3.5-9B**
   - 阶段 1：单层 f16 编译 + 峰值探针（目标 <1.2GB/层）。
   - 阶段 2：32 层逐层流式，复用 4B 的桶化 + 三段切分；只验 prefill + 连续 token。
   - 阶段 3：int8 直通常驻；对比 llama.cpp Q4 / OV f16 的 logits。
   - 速度只记录，不设门槛；若单层编译不过，立刻退回 Cohere，不耗在 9B。

2. **Cohere transcribe**
   - 先解析模型结构，列出 Conformer/Conv/RelativeAttention/CTC 的算子缺口。
   - 音频前端：16kHz、30s 上限、1/5/10/30s 桶；特征提取放 CPU，编码器上 NPU。
   - 验收：3 桶 CER/WER 相对 GPU 参考劣化 ≤2%；至少 1 桶 hybrid。

3. **Swin-T**
   - 只修 shape 链：`Concat_5`、`Reshape_4`、patch merging 的 `-1` 归一化。
   - 时间盒 3 个工程日；修不好就标记“前端静态化失败”，不阻塞主线。

### W6 运行时、缓存与打包

- blob 缓存 key 从“文件名 + tag”升级为
  `graph_hash + shapes + compiler_version + npu_platform + flags`；驱动/固件升级自动失效。
- `nf doctor`：检查 UMD、驱动、编译器和 NPU 平台号，输出兼容四元组。
- `nf plan`：只做前端 + 能力查询，不编译，打印每段落端、预计内存、硬阻塞。
- `nf run`：统一入口，支持 `--device npu|auto|cpu`、`--bucket auto`、`--explain`。
- 失败信息统一中文模板：现象、根因层、可操作建议、相关文档链接。

验收：同一模型第二次运行命中缓存；换驱动版本时缓存失效并提示重编；
`nf plan` 与 `nf run --explain` 的落端一致。

### W7 回归、报告与文档

- 扩展 `bench/regression.py`：五基准 × 三端 + 12 模型准入矩阵。
- 固化 `bench/baseline.json`；任何 cos 或延迟超阈值退出码非 0。
- 产出 `docs/p11_report.md`：真实数字表、失败样本、9B/ASR 结论、未解问题。
- README 增加“兼容性”章节：怎么读 model card、怎么读 F 码、怎么选 strict/auto。

验收：`pytest tests -q` 全绿；回归矩阵单命令 ≤15 分钟；报告数字可复现。

### W8 NPUX IR / 通用虚拟指令集（用户侧零转译）

**定位（2026-12-14 决策）**：W8 是**接口层地基，不是能力地基**，也不作为 D1–D8 之外的新门禁。

- 它拴住的是“所有模型走同一套词汇和同一套落端判决”，不是“让 NPU 算得更强”。
  数值精度（recurrent f16 分叉）、动态 shape、算子缺失这些硬件现实，NFIR 改不了；
  它能做的是把这些现实变成**结构化的落端结论 + 回退记录**，而不是驱动错误码。
- 实现路径是**反向抽取**，不是先设计大而全 IR：4B 的三段切分（prefix/recurrent/suffix）、
  能力查询、回退记录已经是事实上的 NFIR 雏形，先把它固化成 schema 和接口，
  再逐模型扩算子。
- 硬约束：不写通用 SSA、不做类型推导系统、不自建调度器；最小可用形态是
  `段图 + 每算子能力判决 + 回退记录 + 稳定 graph_hash`，量级控制在几百行。
- **施工顺序：接口前置，实现后置。** W8 拆两半：
  - **W8a 契约层（必须先做，已完成）**：只定词汇和边界，不改任何执行路径。
  - **W8b 能力表与 lowering（随模型长）**：每接一个新模型往表里加条目，
    不做一次性全模型覆盖；当前只有 4B 是跑通样本，其余都还没碰，提前写等于猜。
- 顺序上：W8a 已提前到 M0 之后；W8b 跟在 W1/W3/W6 之后（M7b）；D3/D4 不等 W8b。

**W8a 已落地（2026-12-14）**：

- `npux/nfir.py`：`TensorSpec / Artifact / Verdict / Segment / Link / NFGraph`，
  JSON 单格式带版本号，`graph_hash()` 是结构指纹（不含绝对路径与时间），可 round-trip。
- `bench/nfir_from_4b.py`：从 4B 三段切分反向抽图，不改执行。
- 实测：seq8/16/32 各 **80 段**（npu 56 / cpu 24）、**4728 算子**，
  `pending=0`（所有产物已落盘）、round-trip 后 hash 完全一致。
- 这层现在就能给 W1/W3/W4/W6 用：切分结果、能力判决、缓存 key 都挂在同一张图上。

目标：把“必须手工转 blob”变成“`nf.load` 直接吃原模型”。这里的“通用指令集”是
**软件虚拟指令集**，不是硬件 ISA；不碰驱动、固件、微码，也不承诺让 VPUX 变成通用 CPU。

- 定义 **NFIR（NPUX IR）**：统一表达算子、张量布局、tiling、内存空间、
  执行顺序和段切分；文本/二进制双格式，带版本号，可 round-trip。
- 能力表：每个 NFIR 算子登记可用的 DPU / SHAVE / DMA 原语、支持 dtype/shape、
  代价和回退条件；查不到原语就明确标“只能 CPU”，不静默失败。
- Lowering：NFIR → 现有 `npux` 图 → ONNX/OV → blob；blob 只作为内部缓存，
  用户不感知。无法 lowering 的算子按 W3 自动切 CPU，并记录段号/原因。
- 统一入口：`nf.load(path)` 自动识别 HF safetensors / GGUF / ONNX，自动选桶、
  切分、编译、缓存；`nf explain` 打印每个算子落到哪个硬件原语、哪些回退。
- 明确非目标：不自建硬件 ISA、不改 UMD/固件、不做逐算子 NPU 解释器。

验收：
1. Qwen3.5-4B 只传 HF 目录路径，`nf.load` 一条命令跑通，首次编译、第二次命中缓存，
   连续 ≥16 token，不需要手工 `build_split`/`compile_model`。
2. 同一入口跑 ResNet18 ONNX、BERT ONNX、Qwen3.5-4B，三种格式无模型专用脚本。
3. 4B 全图无“未知算子”；每个回退算子有 NFIR op、硬件能力结论和 CPU 回退记录。
4. NFIR round-trip 后图 hash 稳定；同一图两次编译的 blob key 一致。

工作量：4–6 个有效工程日；依赖 W1 前端、W3 切分、W6 缓存，先做 4B 单模型闭环，
再扩到三格式。W8 不阻塞 D3/D4，但决定“用户能不能不碰 blob”。

**W8b 最小可用已落地（2026-12-14）**：`npux/nf_load.py`

- `nf.load(path)` 自动识别：含 `config.json` 的 HF 目录 → Qwen3.5-4B decode 链路；
  `.onnx` → 单图 NPU 编译。图缺失时自动调 `bench/build_all_decode` + `build_int8_decode` 生成。
- 编译缓存：key = 文件名 + 大小 + 头部 64KB + 设备（确定性，同图两次一致），
  用 OV `export_model()` 存 blob，命中后 `import_model` 直接装。
- `handle.generate(text, max_new)` / `handle.explain()`（每层落端 + 回退原因）/ `handle.run(feed)`。

实测（REDMIBOOKPRO14 / NPU / int8 / kv32）：

| 场景 | 结果 |
|---|---|
| 4B 首次 | 81 张图编译 **91.5 s**，blob 落盘 3.97 GB |
| 4B 二次 | 命中 **81/81**，加载 **6.4 s**（14×），16 token，198 ms/token |
| ResNet18 ONNX | 0.5 s（二次命中），输出 `[1,1000]` |
| BERT ONNX | 0.0 s（二次命中），输出 `[1,128,768]` |
| blob key | 同图两次一致 |

- 编译 vs import 的单图实测：2.25 s → 0.07 s，**31.9×**；这才是缓存的真实价值（不是省内存，
  import 后 RSS 只从 460 MB 降到 410 MB）。
- 验收 1、2、4 已过；验收 3（逐算子能力表 + 无未知算子）见下节；GGUF 分支仍未接。

**能力表与无未知算子判决（验收 3，已过）**：`npux/capability.py`

登记 42 个算子，每个带四项：落端原语（DPU / SHAVE / DMA / MIXED / FOLD）、支持的 dtype、
shape 约束、证据等级。证据分三档，不混用——`E2E` = 在我们实跑并对拍过的图里出现过；
`LOG` = 编译器日志里能看到 lowering（`IE.AffineReshape`、`builtin_Convert`、`builtin_RMS`）；
`DOC` = 按 VPUX 架构推断、本机未单独验证（只有 Gemm / Erf / Tanh / ReduceMax / Pad / Split /
Gather / ScatterElements 共 8 个）。

判决覆盖 **153 张图**（4B 的 151 张 decode 图，含 `i8/`；加 ResNet18、BERT），去重后 **37 种算子**，
**未知算子 0**。

```
图 153 张，算子 37 种
Mul            SHAVE  150/1322  E2E      Cast        SHAVE  150/834  E2E+LOG
Reshape        DMA    102/768   E2E+LOG  Div         SHAVE  150/353  E2E
DequantizeLinear MIXED  58/208  E2E      Conv        DPU     49/68   E2E+LOG
ScatterND      MIXED   25/50    E2E      Softmax     SHAVE   29/40   E2E
...
未知算子：0
```

这条判决的口径要说清楚：它证明的是"我们跑过的图里没有未登记的算子"，不等于"任意模型都能跑"。
真正的硬约束在约束列里——动态轴上的 Reshape/Slice、动态 indices 的 Gather/Scatter、
非末维且不可折叠的 Softmax 仍然是 CPU 回退项，这些才是 W3 自动切分要处理的边界。

一处实测修正：`Cast` 原先以为是 DMA 搬运，编译器日志里它是 `builtin_Convert` 且被 VPUNN
标成 SHAVE 操作，按 SHAVE 记。

### W8b 的 GGUF 分支：权重直接注入，不重导出 ONNX

`nf.load` 现在多一条输入路径：给的是 `.gguf` 就直接解析张量、按槽位注入 decode 图，
跳过"HF 权重 → 构造器 → 导出 ONNX"这一段。跑通依据是同一张图、同一份随机输入下
GGUF 注入版与 HF 版的余弦一致性，以及端到端文本逐 token 相同。

| 图族 | 层 | prefix | recur(recur_state) | suffix |
|---|---|---|---|---|
| linear | L0 | 0.999601 | 1.000000 | 0.999716 |
| linear | L1 | 0.999661 | 1.000000 | 0.999726 |
| full | L3 | — | — | 0.999407 |

纯 Q4_K_M 量化噪声量级。端到端：80 张图冷编译 122.6 s，prefill 2.7 s，299 ms/token，
16 token 输出 `，并说明你与ChatGPT的区别。\n\n thinking\n\n\n\n你好`，
与 HF 模板路径**逐 token 相同**（ids 完全一致，两条路径交叉验证过）。

注入不是"同名搬运"，GGUF 与 HF 的张量布局有三处系统性差异，全部逐张量对拍确认：

1. **norm 权重带 +1 偏移**（GGUF 存 `w+1`，全正利于量化）。我们的图上存的也是有效尺度
   `1+w`，所以注入时 norm 一律**原样**、不做加减。早期按直觉减 1，full 层 cos 从 0.9994
   掉到 0.9757，回退。
2. **偶奇拆半**（`concat(偶数位, 奇数位)`）。位置：`in_proj_qkv` 只有 k 半做（轴 0、块 128），
   `in_proj_z`（轴 0、块 128）、`out_proj`（轴 1、块 128）、`in_proj_a/b`、`dt_bias`、
   `A_log`（轴 0、块 1）；q 半原样。
3. **`A_log` 已被参数化**：GGUF 的 `ssm_a` 就是 `-exp(A_log)`，与图上 `neg_a` 同一套
   （cos 1.0000），只是被偶奇打散。另：GGUF 一律 `[out,in]`，图一律 `[in,out]`，需转置。

**conv1d 最后也解开了**（之前是唯一例外，曾靠 `KEEP_DEFAULT` 保留模板原值兜底）。
它在 GGUF 里是 F32，却和 HF 对不上（cos 0.89247）。精确到每一行的匹配给出真相：
**128 行一块的块级重排，块内顺序完全不变**——所以按元素做偶奇还原只会把数据搅乱，
这也是早期一直对不上的原因。块映射在 64 块时是

```
[0..32] 原序  →  [34,36,…,62]  →  [33,35,…,63]
```

L0/L1/L4/L5/L8 五层实测完全一致（p 是双射、块内偏移不变、无重复行、无未匹配行），
所以它是转换器的固定常量，不是逐层噪声。注意偏移是 33 而不是半程的 32——第 32 块确实原地不动。
还原后 conv 是**逐元素精确**的：cos=1.000000、max|diff|=0（F32 无量化误差）。
`KEEP_DEFAULT` 因此清空，GGUF 现在完全不依赖模板权重。

两个在排查里踩到的真 bug，已修：

- **blob 缓存 key 撞车（两次）**：原 key 只取"文件名+大小+头 64KB"，GGUF 注入图与 HF 图结构
  相同、大小相同、头部也相同 → 命中同一 blob，`import_model` 报 `input_size > 0` 失败。
  改成 5 段采样后仍有残留问题：几 MB 的 initializer 可能整段落在采样点之间，于是"权重不同、
  key 相同"，冷启动跑出来的是**旧 blob 的结果**——本轮的 `\n\n\n\n你好`（缺 ``）
  就是这么来的假基线。现在按 1/16 间隔取 16 段、覆盖到 1MB 粒度，并给 `_Cache.compile`
  加"空 blob 或 import 异常则删缓存重编"。
- **C 盘写满**：7.83 GB 派生图集曾写进会话目录，把 C 盘剩 0.10 GB 撑爆，`export_model`
  写出 0 字节 blob。缓存与图集已迁 `E:\`，`DEFAULT_CACHE` 改为 env → 仓库内 → 用户主目录三级回退。

---

## 六、失败分类（F1–F9）

| 码 | 类型 | 典型现象 | 根因层 | 处理 |
|---|---|---|---|---|
| F1 | 格式/解析 | GGUF tensor type 不支持、safetensors key 缺失 | 前端 | 补格式解析或明确转格式建议 |
| F2 | 算子词汇 | `opset1 doesn't contain operation type X` | 前端 IR 映射 | 按 OV 配方改发 IR 层名或分解 |
| F3 | shape 链未闭合 | 残留 `-1`、`0×0`、Concat 轴错位 | 前端静态化 | 扩折叠轮次、补 shape 传播、归一化负步长 |
| F4 | 动态 shape | `AffineReshape doesn't support dynamic shapes` | 编译器硬限制 | 选桶；超上限明确拒绝 |
| F5 | 精度/量化 | f16 下溢/溢出、int8 MatMul 被拒 | 编译器/数值 | 功率缩放、CPU 回退、int8 直通或改流式 |
| F6 | 内存 | 权重/激活超预算、`zeCommandQueueCreate` 失败 | 运行时/资源 | 逐层流式、切分、`net.close()`、减 batch/seq |
| F7 | 编译器内部 | vpux pass failed、布局推断失败 | vpux | 隔离子图、换等价写法、回退 |
| F8 | 驱动/固件 | compatibility_string 不匹配、blob 拒载 | 驱动 | 重编 blob；`nf doctor` 预检 |
| F9 | 运行时资源 | 命令队列/内存池创建失败 | Level Zero | 释放句柄、重试、降并发 |

原则：**F4/F7/F8 不承诺“修编译器”，只承诺识别、绕开、告知**。F1/F2/F3/F5/F6
是 P11 的主攻方向。

---

## 七、里程碑与门禁

> 时间是有效工程日，不是日历日；可与 P10 收尾并行，不要求一次全部做完。

| 里程碑 | 工作量 | 内容 | 门禁 |
|---|---|---|---|
| M0 准入基线 | 2–3 日 | W0：12 模型 model card、F 码分类 | 12/12 有卡；unexplained fail = 0 |
| M1 9B 能跑 | 5–7 日 | 单层探针 + 32 层 f16 流式 | 单层峰值 <1.2GB；连续 16 token；cos ≥0.99 |
| M2 9B 常驻 | 7–10 日 | W4：int8 权重直通 | 峰值 ≤10GB；cos ≥0.99；连续 16 token |
| M3 ASR 结构 | 5–7 日 | W5：Cohere 3 桶 | CER/WER 劣化 ≤2%；至少 1 桶 hybrid |
| M4 前端收口 | 3–5 日 | Swin shape 链 + P9 矩阵 | 通用模型 full ≥9/10；Swin 通过或明确归因 |
| M5 打包交付 | 3–5 日 | W6/W7：CLI、缓存、报告 | 回归全绿；单命令准入；文档可复现 |

**总投入约 25–35 个有效工程日。** 其中 M1 是“能不能跑”的证明，M2 是“能不能常驻”的
证明，M3 是“是不是只会跑 LLM”的证明，M4 是“前端能不能通用”的证明。

---

## 八、风险与止损

| 风险 | 概率 | 影响 | 止损 |
|---|---|---|---|
| vpux 不接受 int8 权重 MatMul | 中 | M2 失败 | 先做单层探针；失败就保留 f16 逐层流式，int8 只做存储 |
| 9B 逐层流式太慢 | 高 | 只能“能跑”不能“好用” | 速度不设门槛；把常驻化希望放 int8；仍不行就明确标注“实验性” |
| Cohere 算子缺口大 | 中 | M3 延期 | 时间盒 5 日；至少做到 1 桶 hybrid，其余 CPU 回退 |
| Swin shape 链修不动 | 中 | M4 不完整 | 时间盒 3 日；标记为前端债，不阻塞其他模型 |
| 内存不足/峰值误判 | 中 | 编译或执行 OOM | 逐层、`net.close()`、统一内存池、峰值实测进卡 |
| blob 缓存跨驱动失效 | 高 | 首次编译慢 | key 加 compiler/firmware；`nf doctor` 预检；缓存可重建 |
| 范围蔓延到扩散/训练 | 中 | 主线失焦 | 明确非目标；Z-Image 只做负向对照 |

**非目标（本阶段不做）：**
- 不追求单 blob 任意长度动态 shape；
- 不逆向 vpux、不改驱动/固件、不替换 UMD、不改 blob tile；
- 不承诺 SDXL/Z-Image/视频模型“可用速度”；
- 不做训练；不为了兼容性牺牲数值正确性。

---

## 九、交付物

| 类型 | 文件/入口 |
|---|---|
| 计划 | `docs/p11_compatibility.md`（本文） |
| 准入工具 | `bench/admission.py`、`bench/model_cards/*.json` |
| 9B | `bench/p11_qwen35_9b_stream.py`、`bench/p11_qwen35_9b_int8.py` |
| ASR | `bench/p11_cohere_asr.py` |
| 前端 | `npux/frontend/` 的 shape 折叠/量化算子补丁 |
| 运行时 | `npux/compat.py` 扩展、`nf doctor/plan/run` |
| 回归 | `bench/regression.py`、`bench/baseline.json` |
| 报告 | `docs/p11_report.md` |

---

## 十、执行顺序与下一步

**实际执行路径（已完成）：W0 → M1/M2（9B 探针与边界记录）→ M2B/M2C/M3（4B 三段切分、
KV/state cache decode、int8 常驻、D4 门禁）→ W8a/W8b（`nf.load` 零转译入口、缓存、
explain、算子能力表、GGUF 直接注入、NFIR 契约、构造器进库）。**

W8b 收口时补的两块，实测数据：

| 项 | 做法 | 结果 |
|---|---|---|
| NFIR 接线 | `_SimpleGraph` 换成 `npux.nfir.NFGraph`：81 段（24 linear×3 + 8 full + logits）、81 条 Link、25 条 Verdict | `pending=0`，`hash` 稳定 |
| 构造器进库 | `build_all_decode / build_int8_decode / build_gguf_decode` 及 5 个依赖搬进 `npux/decoders/qwen35/`，bench 里改成模块别名兼容层 | 入口不再注入 `bench/` 到 `sys.path` |

NFIR 的两个口径是这轮定下来的：

- **段 = 一落端一产物**，不是"层"的别名。linear 层因此拆成 `L00.pre`(npu) / `L00.rec`(cpu) /
  `L00.suf`(npu) 三段，`Verdict` 里写明"SSM 递推 state 是 f32 逐元素乘加，NPU 段间保不住精度"。
- **hash 不含产物字节数**。最初把 `size` 算进去，同一张图换个"还没生成产物"的目录就得到不同
  hash——那是文件多大，不是图长什么样。抹掉之后跨目录 hash 一致，round-trip 也一致。

`bench/check_nfir.py` 把这几条固化成自检：f16/i8 两张契约、落端计数、round-trip hash、
换目录 hash 不变，四项一起过才算通过。

下一步按压力大小排：D4 余量（9.98/10 GB，方向是只量化 o_proj+MLP 或收掉 80 张图的常驻
infer buffer）、KV 桶从 32 往 128/256 推。GGUF 分支已经没有"模板依赖"这个尾巴了。

# Blob 逆向：从「交给 UMD」到「自己当 loader」

目标：把 NPU 的 blob 从黑盒变成可控对象，从而拿到**依赖轻、启动快、调度自由、可调试**。

## 一、已确认的结构（resnet18_nf.blob，23.76 MB）

它不是不透明二进制，而是**可重定位 ELF64**（`ET_REL`），31 个节、10 个符号、1624 条 RELA：

| 节 | 作用 | 大小 |
|---|---|---|
| `.data.ConstIO` | 权重（常量区，PROGBITS） | 23.65 MB |
| `.data.BuffersIO` | 激活（NOBITS，只占地址空间） | 101.1 KB |
| `.text.dmaTasks0/1` | DMA 任务指令 | 8.6 / 7.9 KB |
| `.text.DPUInvariants` | DPU 不变量描述符（每层的 tile 配置） | 28.0 KB |
| `.text.DPUVariants` | DPU 变体（每次调用） | 6.3 KB |
| `.text.BarrierConfigs` / `.text.MappedInference` | 同步与任务图入口 | 0.6 / 0.4 KB |
| `.metadata` / `.perf.metrics` | 元数据、每层性能描述 | 20.0 / 0.3 KB |
| `.note.LoaderABIVersion` / `.note.MappedInferenceVersion` | ABI 版本 | 32 B ×2 |

符号表（加载期锚点）：

- `.symtab.input` → `input` 301.1 KB，`SHN_UNDEF`：**由运行时提供地址**
- `.symtab.output` → `/fc/Gemm/Bias` 2.0 KB，`SHN_UNDEF`
- `.symtab.buffers` → `sym_bufferSection`(→BuffersIO)、`sym_constSection`(→ConstIO)
- `.symtab.tasks` → dmaTasks0/1、BarrierConfigs、DPUInvariants、DPUVariants、MappedInference

重定位分布（按目标节）：DPUInvariants 710、dmaTasks0 334、dmaTasks1 309、DPUVariants 266、MappedInference 5。

**结论：加载 = 分配三块地址空间 + 按 RELA 把地址写进指令/描述符。** 不需要逆向机器码。

## 二、已实现（`npuforge/blob.py`）

`Blob.load(path)` → `describe()` / `footprint()` / `layout()` / `apply_relocations(ext)`：

- `footprint()`：常量+代码 23.70 MB / 激活 101.1 KB / 外部 IO 303.1 KB
- `layout()`：给每个节与外部张量分配虚拟地址（4096 对齐），返回三段空间的上界
- `apply_relocations()`：1624 条里 **1623 条成功写入**，1 条跳过（目标是 NOBITS，无需写）

这一步已经能回答「这份 blob 需要多少内存、每块放哪、哪些地址是运行时注入的」。

## 三、待解（下一步）

1. `.rlt.text.*` 有 5 张表的 `sh_link = 65312 (0xFF20)`，不是节索引而是格式私有标记
   （指向 dmaTasks/DPUInvariants 的**段内符号**）。目前按「节锚点」记录，语义要对
   `third_party/openvino-src` 里的 vpux_elf 定义解——那是唯一权威。
2. `.metadata`（19952 B）与 `.perf.metrics`（320 B）：疑似每层耗时/tile 描述，
   解出来就能**不跑就有每层预期周期**，直接喂给 S5 的代价模型。
3. `DPUInvariants` 里的 tile 结构（input/output tensor 的 shape、stride、存储序、
   量化 scale/zero-point）：解出来才能"按层改 tile"做优化。

## 四、拿到之后的三个可交付收益

- **启动快**：ConstIO 一次 mmap 常驻、blob 预编译落盘 → 冷启动只做重定位（微秒级），
  不含编译与权重上传。
- **调度自由**：`layout()` 已经能把激活区按自己的规划摆（共用 arena、复用、零拷贝
  输入输出），不再受 UMD 内部 buffer 分配策略约束。
- **可调试**：能 dump 每层 tile 配置 + 每层 perf 计数器，定位到具体卷积层的
  DMA/DPU 瓶颈，而不是只看端到端。

## 五、边界

驱动仍是必需的（`npu_level_zero_umd.dll` + Level Zero），我们省掉的是 **UMD 的加载与
内存管理逻辑**，不是驱动；blob 与 NPU 代际/驱动 ABI 绑定，跨代必须重编。

## 六、S8-2 私有重定位表（sh_link = 0xFF20 = SHN_LOOS）

`0xFF20` 不是节索引，是 ELF 的 `SHN_LOOS`（OS 私有区间），这里被用作「符号表借用
合并符号空间」的标记。反推出来的索引空间 = **各 symtab 按节序拼接**：

| idx | 符号 | 出现在 |
|---|---|---|
| 0 | null（纯偏置，值为 addend） | 725 条 |
| 1 | input | 100 |
| 2 | /fc/Gemm/Bias | 2 |
| 3 | sym_bufferSection | 75 |
| 4 | sym_constSection | 177 |
| 5 | sym_dmaSection0 | 99 |
| 6 | sym_dmaSection1 | 443 |

重定位类型宽度（按偏移分布反推，`DPUVariants` 是 64 B 定长记录可直接验证）：

| rtype | 0 | 1 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| 宽度 | 8 | 4 | 4 | 2 | 2(高16) | 1 | 1(高8) |

实测：**1624 条重定位全部写入成功，0 条跳过**（此前的 1 条 skip 是位宽判错导致的边界）。

落点自检（写入值是否落在模块地址空间内）：dmaTasks0 264/334、dmaTasks1 246/309、
DPUInvariants 184/710、DPUVariants 98/266、MappedInference 5/5。
剩下没命中的大头是 `<null>` 符号的纯偏置——这些字段本身就是「段内偏移」而非绝对地址，
不该按指针校验，因此这不是错误率。

## 七、下一步（可判定的验证）

符号映射有两套候选（合并表 / 各自 symtab），靠静态分析已无法区分。判据是**跑起来**：
用 `probe/mlp.blob`（输入输出都是小张量）分别按两套映射装载，喂同一组输入，
看 NPU 出数是否等于 OV 参考值——对的那套即为 vpux_elf 的真实语义。

## 八、S8-3 装载成本实测（决定这条线值不值得继续）

`bench/s8_load_timing.py`，同一进程内测三段：自研 loader（Python）、驱动装载、
稳态执行。

| blob | 大小 | 驱动 `Graph(init)` | 自研 loader | 驱动有效带宽 | 稳态执行 |
|---|---|---|---|---|---|
| mlp | 0.56 MB | **1.7 ms** | 3.4 ms | 319 GB/s | 0.70 ms |
| resnet18 | 23.76 MB | **17.8 ms** | 28.0 ms（解析 19.7 + 重定位 8.3） | 1.33 TB/s | 2.84–3.15 ms |

两个结论都很硬：

1. **「启动快」这条收益不成立**。UMD 装载 23.76 MB 只要 17.8 ms（含解析、分配、
   1624 条重定位、建图），比我们纯 Python 的 loader 还快 1.6×。要追平得用 C 写，
   而追平后也只省十几毫秒，且是一次性成本。
2. **API 层根本不给替换 loader 的机会**。Level Zero 的 `ZE_extension_graph`
   只接受「blob 字节 + 输入输出缓冲」，装载、分配、重定位全在 UMD 内部完成，
   没有暴露"我自己装好的 image"的入口。所以「自己当 loader 去直接驱动 NPU」
   在当前驱动接口下无法实现——能替换的只有上层 `ov::Core`，那个 S2 已经做到了。

因此 blob 逆向的定位修正为：**分析工具链，不是执行路径**。
它真正能兑现的只有「可调试」和「调度参考」两条：解 `.perf.metrics` 得到每层预期
周期，喂给 S5 代价模型；解 `DPUInvariants` 看清 tile 配置，判断某层是否被 tile 切碎。

「依赖轻」在 S2 已经拿到（部署只需 `npu_level_zero_umd.dll`），不需要 blob 逆向。

## 九、S8-4 描述符结构（深挖第一层）

**记录切分（整除验证，不是猜的）**

- `.text.DPUInvariants` 27968 B = **92 × 304 B**
- `.text.DPUVariants` 6272 B = **98 × 64 B**

**`.metadata` 头部**：`32, 544, 1, 512`（u64 四连）+ 平台名 `NPU3720`；
`compatibility_string` = `compiler=8.4;npu=3720;t=2;elf=1.2.0;mi=7.0.4`——这一行就是
blob 的兼容性判据，装之前先比它，比驱动报错再回溯便宜得多。

**`.perf.metrics`**：16 B 头（700, 150, 2000, 100）+ 一串 u64，实测是
`83367 ×5, 68655 ×5, 58357 ×5, 50745 ×5 …`，按 5 个一组递减。
5 组这个数正好对上 DMA 通道数/DPU 组数，量级像是每层周期数。

**`.text.DPUInvariants` 一条 304 B 的记录**（u32 视角，rec0 非零项）：
offset 64→49264、68→**224**、76→2048、108→512、120→335937536、
136→1826818、140→111、152→1、156→1027、196→65537、208→65536、
228→2147483647(INT_MAX)、240→128、248→0x3F000000(=**0.5f**)。

已经能认出来的：**224 = 输入图像宽**、**0.5f**、**INT_MAX**（padding 填充值）。
rec0 与 rec1 除末尾一个 u64 外完全相同，说明同一 tile 配置被相邻层复用。

**`.text.DPUVariants` 一条 64 B**：首字段 `0xe00000c070` 在 rec0/rec1 重复，
rec2 变成 `0x82c030001c800e`，疑似「tile 起点 + 该层 descriptor 链头」的打包值。

到这里可判定：结构是**可解的定长记录**，不是压缩流；把 92 条按字段画成表，
配上 `.perf.metrics` 的周期数，就能得出「哪一层的 tile 被切碎、代价多少」。

## 十、S8-5 字段表（`bench/s8_inv_table.py`）

92 条 × 304 B 铺开：**49 个常量字段 + 27 个变化字段**。认出的三个维度字段：

| 字段 | 偏移 | 取值 | 判定 |
|---|---|---|---|
| u32[17] | 68 | 224, 48, 64, 128, 256, 512 | 通道/ tile 宽；224 是输入宽，64/128/256/512 是 resnet 各 stage 通道 |
| u32[35] | 140 | 0, 6, 13, 27, 55, 111 | **空间尺寸 − 1**：112/56/28/14/7/1 减一，与 resnet 下采样完全对齐 |
| u32[72] | 288 | 2, 4, 6, 9…14 | 每层 tile 个数或 DPU 编号 |

**`.perf.metrics` = 38 条 u64，就是 38 个 DPU 任务的周期数**，且按 stage 聚成 5 档：
83367 / 68655 / 58357 / 50745 / 44890。降序排列说明越往后的 stage（空间小、通道大）
单位效率越高——这正是「按层」而不是只看端到端才能看见的信息。

**修正一处此前的判断**：上一节说「rec0 与 rec1 完全相同」，严格比对后是
**0 对完全相同**，两者只差末尾一个 u64（`0x100000002` vs `0x10001`）。
结论改为：「相邻记录近同、末字段区分」，不影响其余推断。

## 十一、S8-6 层成本表 → 第一个可用的结论

`bench/s8_npu_cost.py` 导出 `bench/npu_layer_cost.json`（92 条 tile 配置 × 38 条周期）。

- 周期总和 **1,530,070**
- S5 实测 NPU 整图 **2319.9 µs**
- 若按 1.4 GHz 折算 → DPU 实际只占 **约 1093 µs，即 47%**
  （换个说法：等效满载时钟 0.66 GHz）

这个 47% 是这批数据里最有价值的一条：**NPU 上有一半时间不在跑 DPU，而是在等
DMA 与 barrier**。它与 S7 在 GPU 侧得到的「conv1 内存流量受限、带宽下限 230 µs」
是同一类瓶颈，但发生在 NPU 上，而且现在有每层的分工数据可以验证：
38 个任务里前 9 个（stage0/1）吃掉 6 档周期中的两档，对应的正是通道最少的层。

行动含义：与其继续抠 tile 形状，不如查 DMA 与 DPU 的重叠度——两路 DMA 任务
（`dmaTasks0` 334 条、`dmaTasks1` 309 条重定位）本来就是为双缓冲准备的。

## 十二、S8-7 依赖边：BarrierConfigs

600 B = **50 条 × 12 B**，结构 `{0xFFFF, 0xFFFF, A, B, id, 0}`：

- 前两个 u16 恒为 `0xFFFF`（全部 50 条无一例外）= 无后继/无效标记
- `id` 在 offset 8 处，**严格 0..49 连续**
- `A` 合计 226，取值 1..11；`B` 合计 218，取值 0..10

`A/B` 的量级与两侧任务数吻合（92 条 DPU 任务 + 258 条 DMA 任务），判定为
**生产者数 / 消费者数**。也就是说：每个 barrier 记录了「几个任务写它、几个任务等它」，
这就是全图的依赖边计数。

配 `MappedInference`（448 B，入口表）使用：前者给出每条边的宽度，后者给出任务图
入口。到此已经可以**不执行就重建出「谁等谁」的骨架**，而不是只知道总耗时。

（注：一开始我把 offset 8 的字段当成 id，实际 id 在 offset 8 且 0..49 连续，
offset 10 恒 0 是填充/对齐位——已按实测改正。）

## 十三、S8-8 依赖骨架（部分成功，含自我纠错）

- DMA 任务描述符 = **64 B 定长**（dmaTasks0 134 条 / dmaTasks1 124 条，合计 258）
- offset 6..24 是 <50 的小整数 → 判为 barrier 索引而非指针
- 修正一次：首版把 0 也当索引，导致 barrier 0 被「引用 1945 次」，那是空槽填充。
  排除 0 后：45/50 个 barrier 被引用，最高引用 14 次（id 4/8/7/32）
- **但**「只挂 1 个 barrier 的任务占 0.8%」这个数不合理——真做依赖，多数任务该只等
  1~2 个 barrier。说明 6..24 这批字段里混着非 barrier 的小整数（引擎号、dtype 等），
  字段语义还没有切开。这一条不算解完，标为待办。

**结论**：依赖边可以定位到「哪几个字段」，但字段内部的编码还没拆开；
在此之前不做任何「按 DMA 边界切分」的决策。

## 十四、S8-9 依赖边闭合（对上账了）

交叉验证否掉了「6..24 全是 barrier 列表」：没有一个槽位的分布能等于 A+B / A / B。
真正的字段是两个**单值**：

- DMA 描述符 offset 16 = 等哪个 barrier，offset 20 = notify 哪个 barrier
  （dmaTasks0 各 66/66 条有效，dmaTasks1 各 62/61，合计 **255** 次引用；id 唯一值 32~36 个）
- `DPUInvariants` 里 addend=0 的那批引用 = DPU 侧的 **184** 次

**255 + 184 = 439，对照 `BarrierConfigs` 声明的 A+B = 444，吻合度 98.9%。**

至此依赖骨架是闭合的：50 个 barrier、444 条边、节点是 92 个 DPU 任务 + 258 个 DMA 任务。
个别 5 条差异落在「声明了但没被任何任务引用」的 barrier 上（此前已列出 5 个未被引用的 id）。

**可用的结论**：每条边的两端任务数已知，配上 38 条周期数，就能算出「某个 barrier
上所有任务都在等同一个事件」的串行段——这是 53% 空转定位的最后一环。

## 十五、收尾：这条线交付什么、不交付什么

### 已解（可复现，脚本在 bench/）

| 项 | 结果 | 脚本 |
|---|---|---|
| 容器格式 | ELF64 可重定位，31 节 / 10 符号 / 1624 RELA | `s8_blob_dump.py` |
| 地址规划 | 常量+代码 23.70 MB / 激活 101.1 KB / IO 303.1 KB 三段独立 | `blob.layout()` |
| 重定位 | 1624/1624 全写入；类型宽度 8/4/4/2/2/1/1 | `blob.apply_relocations()` |
| 私有表 sh_link=0xFF20 | = SHN_LOOS，借合并符号空间（index 0=null） | `s8_rlt_probe.py` |
| DPU 描述符 | 92 条 × 304 B；u17=通道、u35=空间-1、u72=tile 数 | `s8_inv_table.py` |
| 变体 | 98 条 × 64 B | `s8_inv_table.py` |
| 层周期 | 38 条，5 档：83367/68655/58357/50745/44890 | `s8_npu_cost.py` |
| DMA 描述符 | 64 B 定长，134+124=258 条 | `s8_dag.py` |
| 依赖边 | 50 barrier / 444 边，字段 off16=wait、off20=notify，核实 439/444 | `s8_dag.py` |
| 装载成本 | 驱动 23.76 MB 只要 17.8 ms（1.33 TB/s），自研 Python loader 28.0 ms | `s8_load_timing.py` |

### 明确不做

1. **不替换 UMD 做装载**：Level Zero 只收「blob 字节」，没有注入自定义 image 的入口。
2. **不改 blob 内容做优化**：改 tile 需要保证 DPU 微码的隐含约束，收益不确定、风险高。
3. **不逆向机器码**：不需要，加载语义在 ELF 层就闭合了。

### 净收益（进主线的部分）

- `bench/npu_layer_cost.json`：38 条真实层周期 + 92 条 tile 配置，可直接给 S5 代价模型
  做 NPU 侧标定，替掉「CPU/GPU 外推」。
- 53% DPU 占用的结论：说明 NPU 段瓶颈在 DMA/barrier 重叠度，而不是 tile 形状。
- `compatibility_string` 判据：装 blob 前先比 `compiler/npu/elf/mi` 四元组。

**收尾状态：S8 关闭，工具与数据留在仓库，主线回到 NPU 收口四项。**

## 十六、S8-10 时间线最后一环：同步粒度

把 439 条已核实的边按 barrier 归类：

- DPU 侧 **92 条记录 × 2 个引用**（字段偏移 264 = wait、272 = notify），恰好 184 条，
  与前面的账完全对上。
- 50 个 barrier 里 **只有 1 个是线性边（A+B≤2）**，其余 **49 个都是汇合/发散步**。
- 扇入最大 **9**（barrier 7），扇出最大 **9**（barrier 6）；5 个任务的扇入/出很常见。

**结论（53% 空转的成因）**：NPU 侧的任务图是**宽同步**结构——一批 DMA/DPU 任务
一起等同一个 barrier，再一起放行，没有做「按层流水、算一层搬一层」的细粒度重叠。
于是 DPU 算完只能等整批搬运完成，DPU 利用率停在 47%。

这不是 tile 形状问题，也不是 kernel 效率问题，而是**编译器的依赖图粒度**问题。
在现有 blob 上无法改动（改依赖图等于重写调度），所以这条结论的价值是
**解释现状**，而不是给出可执行的 NPU 侧优化——NPU 段的 92.2–118.5% 已经是
OpenVINO 同口径的水平，继续提只能靠换编译器，那是另一个工程。

**S8 到此完全关闭。**

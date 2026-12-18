# P12 范围平衡：在 FP16 硬件上拿到 BF16 的动态范围

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


## 一、为什么不能直接要 BF16

`bench/probe_bf16_npu.py` 的三档探针给出两个硬结论：

1. vpux 编译器拒绝 bf16 张量——`'IE.MatMul' op operand #0 must be ranked tensor of
   16-bit float or 32-bit float ... but got 'tensor<1x8xbf16>'`。方言里没有 bf16。
2. 声明成 f32 的图**实际按 f16 执行**：喂 1e5 得 inf、喂 1e-30 得 0、
   喂 6e4 得 60000、喂 1+2⁻⁹ 得 1.00195。f32 只是 IO 声明。

所以硬件层没有第二条浮点通道可走，改 MLIR 类型系统也变不出指数位。

## 二、缺的是范围，不是精度

| | 指数位 | 尾数位 | 相对精度 | 范围上限 |
|---|---|---|---|---|
| BF16 | 8 | 7 | 1/128 | 3.4e38 |
| FP16 | 5 | 10 | 1/1024 | 65504 |

**f16 的尾数比 bf16 宽 3 位**，bf16 → f16 在范围内是无损的。真正缺的只有指数。
色块的成因不是精度不够，是溢出：中间激活超过 65504 之后被压平，
归一化/decode 出来就是一块死色。

而且这块 NPU 的溢出是**饱和**，不是 inf。实测（`bench/probe_range_balance.py` C 组，恒等 MatMul ×40000）：

```
输入  : 1.8458  1.6635  1.9000  1.0000  0.5000  0.1000  1.6376  0.9000
精确  : 73832   66540   76000   40000   20000    4000   65504   36000
NPU   : 65504   65504   65504   40000   20000    4000   65504   36000
```

凡是超限的都塌到同一个 65504——这正是"死平块"的数值来源，也是它比 inf 更阴的原因：
不会报错，只是画面里多一块说不出哪里不对的颜色。

## 三、做法：幂次范围平衡

把每个张量看成「真实值 × 2^k」的存储形式。能这么做的前提是算子满足

    f(sx) = s·f(x)

| 类别 | 算子 | 处理 |
|---|---|---|
| 可折叠 | MatMul / Gemm / Conv / ConvTranspose | `W' = W·s_out/s_in`，`b' = b·s_out` |
| 常量吸收 | Mul / Div（另一个操作数是常量） | `c' = c·s_out/s_in` |
| 尺度透明 | Reshape/Transpose/Concat/Pad/Slice/Relu/LeakyRelu/PRelu/Abs/Max/Min/MaxPool | 上下游必须同尺度，并成一组 |
| 同尺度 | Add / Sub / AveragePool（双张量） | 并成一组，组内统一取一个尺度 |
| **锁死 1** | SiLU/Sigmoid/Tanh/GeLU/Softmax/Exp/Log/Sqrt/GroupNorm/LayerNorm/Clip… | 上下游尺度必须为 1 |

`2^k` 在 f16 里是精确值，折进权重不引入任何舍入误差——这是选幂次而不是任意实数的原因。

非线性算子那一格是数学上绕不开的：`SiLU(x/2^k) ≠ SiLU(x)/2^k`。
所以非线性入口的值必须真的落进 ±65504，做不到就只能点名，不能硬改。

## 四、实现

`npux/ir/range.py`，四个阶段：

- `calibrate(graph, feeds)`：用 numpy 执行器跑真实样本，记录每个张量 absmax。
  复用 `backends.cpu.executor.OPS`，不另写一套语义；全程内存内。
- `plan(graph, ranges, limit=32768)`：并查集把透明算子串成尺度组，
  图输入/输出与非线性边界钉 1，其余组取 `k = floor(log2(limit/absmax))`。
  钉住的张量里 absmax 仍超 65504×0.9 的，进 `report.breaches`。
- `rewrite(graph, rep)`：按上表折权重；折不动的地方才插 Mul（计数在 `rep.inserted`）。
- `balance()`：三步串起来。

目标值取 32768 而不是 65504，是给校准样本之外的漂移留一倍余量。

## 五、验证

`bench/probe_range_balance.py`，构造 `h = x·(4e4·I)`、`y = h·(I/4e4)`，数学上 y == x：

| | 输出 | 说明 |
|---|---|---|
| f32 参考 | 1.4376 1.8458 1.6635 0.8378 0.9502 1.8103 0.5079 1.7318 | |
| f16 模拟（裸） | nan ×8 | 溢出 |
| **NPU 裸跑** | 1.4365 **1.6357 1.6357** 0.8369 0.9492 **1.6357** 0.5073 **1.6357** | 4 个值被压到同一档（65504/4e4） |
| **NPU 适配后** | 1.4375 1.8467 1.6631 0.8379 0.9507 1.8115 0.5083 1.7314 | 相对误差 6.5e-4 |

适配后算子数 2 → 2，blob 29064 B 不变——缩放全部折进权重，运行期零开销。

第二组把 Sigmoid 接在 h 后面，`plan` 点名 `h absmax=7.4e4 Sigmoid 入口`，
改写器不动这张图（`folded=0, inserted=0`）。这就是"硬不可行"该有的表现：
不假装能修，只把位置报出来。

单元测试 `tests/test_range.py` 6 项全过（溢出确实发生、k 是整数次幂、线性链不增算子、
Relu 属于透明算子的判定、Sigmoid 边界被点名、校准覆盖全部张量）。

## 六、接上 SDXL 的 ResBlock

`bench/probe_unet_block.py` 按 `ResnetBlock2D` 的结构搭了一个小块：

    x ──GN──SiLU──Conv(W1)──GN──SiLU──Conv(W2)──(+)──y

32 通道、16×16、8 组归一化，W2 按 SDXL 的习惯接近零初始化，残差支路留在自然尺度。
W1 放大到让第一个卷积冲到 7.6e4。

为此补了三件事：

1. **SiLU 进导出器**（`_emit_silu`）：拆成 `Sigmoid` + `Multiply` 两个原生层。
   之前整张 UNet 连编译都进不去，卡的就是这一步。
2. **numpy 执行器补 GroupNormalization**：校准跑不过它就没法做范围分析。
3. **归一化输入不钉尺度**（`SCALE_INVARIANT_INPUT`）：`GN(s·x) == GN(x)`，
   所以卷积输出可以直接缩放、不必再缩回来。这是 UNet 里最有用的一条——
   ResBlock 的卷积后面紧跟着就是 GN，等于白送一个免费的自由度。

结果：

| gain=3e4 | 相对误差 | 非有限元素 | 折叠 | 算子数 |
|---|---|---|---|---|
| NPU 裸跑 | 2.71e-2 | 576 / 8192 | — | 7 |
| NPU 适配后 | **4.83e-4** | **0** | 1（W1 × 0.25） | 7 |

裸跑那 576 个非有限值是饱和之后的连锁反应：卷积把值顶到 65504，GN 里
`(x-μ)/σ` 的 σ 被压成 0 附近，除法直接出 NaN。这类图在 ComfyUI 里就是
"某一块永远是死色"。折一次权重就全回来了，算子数和 blob 都没变。

### 这一节附带的两个 bug

- **只降不升**：早期版本取 `k = floor(log2(limit/absmax))`，遇到幅值 4.5 的张量会
  往上抬 8192 倍，把上一层权重顶出 f16 上限，整条链炸成 NaN。改成 `k = min(0, k)`
  ——目标是别溢出，不是把动态范围用满。
- **CPU 卷积权重缓存串味**（`backends/cpu/executor.py`）：缓存键原来是
  `(节点名, 形状)`，同进程里换成另一张同拓扑、不同权重的图会静默命中上一张的权重。
  对拍、校准、基准全走这条 torch 快路径，撞一次就是错结果且毫无声响。现在键里带
  数据地址，并核对首尾元素指纹；`tests/test_cpu_conv_cache.py` 锁住这个行为。
  历史上凡是同进程跑过"同拓扑不同权重"对比的结论，都值得重跑一遍确认。

## 七、VAE：实测下来 f16 比 bf16 更准

权重直接从 checkpoint 里取 `first_stage_model.decoder.*`（本来就是 f16 存的），
在 Arc 上用 f32 跑一遍完整解码，逐层记 absmax；再跑两遍「每步压回 f16 / 压回 bf16」的模拟，
拿 f32 当参考。潜空间按 8× 下采样给。

激活幅值（f32）：

| 分辨率 | absmax | 距 65504 | 解码耗时 | 峰值显存 |
|---|---|---|---|---|
| 512×512 | 2958 | 22× 余量 | 6.2 s | 1.06 GB |
| 1080×1920 | 3793 | **17× 余量** | 35.9 s | 7.11 GB |

**一个张量都没超。** 分辨率从 0.26 MP 涨到 2.07 MP（8 倍像素），absmax 只从 2958 涨到 3793
（1.28 倍）——VAE 解码器的激活是被 GroupNorm 反复拉回 O(1) 的，跟 UNet 那种深堆叠不是一个性质。

精度对比（1080×1920，差异按 0~255 计）：

| 数据通路 | 最大差 | 平均差 | >2 的像素 | PSNR |
|---|---|---|---|---|
| f16 模拟 | 1.12 | 0.016 | 0.000% | **75.85 dB** |
| bf16 模拟 | 9.09 | 0.127 | 0.030% | 62.12 dB |

f16 比 bf16 准 13.7 dB。原因是尾数：f16 10 位、bf16 7 位，而这个 VAE 根本用不到 bf16 的指数范围。
所以「VAE 必须 bf16」在这条链上不成立——**bf16 在这里是纯精度损失**。

NPU 侧因此定成：VAE 走 f16，范围平衡 pass 常开当兜底（零算子开销）。
真要复现 GPU 上 `--bf16-vae` 的数值，反而是往差的方向走；
如果哪天真的撞上溢出（比如分块解码的边界块拼错），先看 `plan()` 的 breaches 报告，不要直接换精度。

## 八、编码器与「训练用 bf16」这件事

`mzm_sdxl.toml` 里 `mixed_precision = "bf16"`，kohya 会把 VAE 一起按 bf16 装上
（没开 `no_half_vae`），所以**训练时的 VAE 确实是 bf16 的**。那训练 latent 到底带多少误差？

`bench/probe_vae_encode.py`，1024² 输入，编码器（down×4 + mid attn + quant_conv）：

| 通路 | latent max 差 | 平均差 | 相对 std | 编码器激活 absmax |
|---|---|---|---|---|
| f16 | 9.72 | 0.054 | **0.65%** | 1750（远低于 65504） |
| bf16 | 10.10 | 0.394 | **4.80%** | 1750 |

bf16 编码的误差是 f16 的 7 倍多。也就是说：**训练 latent 本身自带约 4.8% 的编码噪声**
（相对 latent 标准差），这是 bf16 尾数只有 7 位付出的代价。

但这不构成"推理也要用 bf16"的理由：
- LoRA 学的是「从带噪 latent 去噪」，噪声逐样本随机，学不到规律，也无法被反演；
- 推理时用 f16 编码，喂进去的是"真值 + 0.65%"，只是比训练时更干净，不是分布突变；
- 解码器更无关：训练不经过解码，它接受的是 latent，不是像素。

结论（NPU 侧）：
- **解码 f16**，比 bf16 准 13.7 dB；
- **编码 f16**，误差只有 bf16 的 1/7；
- 两条路径的激活都远离 65504（解码 3793、编码 1750），**VAE 完全没有溢出风险**，
  范围平衡 pass 在 VAE 上只是兜底，不需要真的去缩放。
- 如果哪天要严格复现训练条件（img2img 对拍用），加一个 `vae_encode_dtype=bf16` 的开关即可，
  但那是主动往 latent 里注 4.8% 噪声，默认不该开。

## 九、还没做的

- 残差双支路（Add 两路都是激活）已并组，但两支路幅值差太远时仍会把其中一路压扁，
  还需要"分支级再平衡"。
- VAE **编码器**（img2img / inpaint 用）没测。编码器入口是 0~1 的像素，
  中间还有下采样堆叠，溢出风险比解码器高，值得单独跑一遍。
- UNet 还没上真实靶子：需要从 checkpoint 抽一个 down block 导出 ONNX，
  才能知道真实激活的 absmax 分布。

## 十、VAE 定精度：bf16，代价 +4 秒

结论先摆：**VAE 解码定 bf16，跑在 GPU 上**。这是用户拍板的观感偏好，不是数值最优解。

数值上 f16 更贴 f32（1080×1920 解码，f16 PSNR 75.85 dB / bf16 62.12 dB），
但把同一个 latent 走两条路各出一张图对比，两者只差 0.244% 的像素、最大 11/255，
肉眼分不出——所以"BF16 图更好看"这个观感，差异源不在 VAE 这一段，
更可能在 UNet 精度或 10 步采样的分叉上。

既然差别看不出来，就用用户偏好的那个。原生 bf16 走 GPU 的 bf16 通路，
不做掩尾数模拟（NPU 上没有 bf16，模拟要多付算子且不可能比 f16 更准）。

性能代价（Arc 核显，1080×1920，原生 dtype，`bench/bench_vae_dtype.py`）：

| 精度 | 解码耗时 | 峰值显存 | 对拍 f32 |
|---|---|---|---|
| f32 | 12.90 s | 7.13 GB | — |
| f16 | 6.66 s | 3.57 GB | 最大 19/255，PSNR 51.0 dB |
| bf16 | 10.69 s | 3.57 GB | 最大 10/255，PSNR 52.2 dB |

**bf16 比 f16 慢 4.04 秒（1.61×）。** 这颗 Arc 核显的 bf16 是走 fp32 换算的软路径，
不像 f16 有原生点积。但放到整条链上看：十步出图总耗时 190 s 左右，
VAE 多花 4 s 约等于 **2%**，可以接受。显存两者一样（3.57 GB）。

latent 从 NPU 搬到 GPU 只有 253 KB，单次 0.26 ms，忽略不计——
"VAE 留在 GPU"这条路本身不产生额外搬运成本。

落地：`npux/diffusion/vae.py`，`VaeDecoder(dtype="bfloat16")`，
`DEFAULT_DTYPE = "bfloat16"`，另一档 `float16` / `float32` 随时可切。
权重直接从 checkpoint 读，不落盘、不留第二份副本。

## 十一、真实 UNet 靶子：范围不是问题，算力才是

真权重跑通了。`bench/probe_unet_down.py` 按 checkpoint 的键名还原 down 路径
（conv_in → ResBlock320×2 → down → [ResBlock640+Transformer]×2 → down →
[ResBlock1280+Transformer]×2），逐算子记 absmax。

这条 checkpoint 的实际布局和"教科书 SDXL"有两处不同，实现时踩过：
320 这一级**没有注意力**（attention 从 640 才开始），BasicTransformerBlock 的
norm 是 LayerNorm 不是 GroupNorm，注意力投影**不带 bias**，proj_in/proj_out 是
Linear（use_linear_projection）而不是 1×1 卷积，ResBlock 的 out conv 落在
`out_layers.3`（中间插了 Dropout）。

激活范围（t=800，随机 latent / 随机 context）：

| 分辨率 | 记录张量 | absmax 中位数 | 最大 | 离 65504 | 超限张量 |
|---|---|---|---|---|---|
| 96×96 | 142 | 5.47 | 147.1 | 445× | 0 |
| 135×240 | 142 | 5.65 | 240.4 | 272× | 0 |

结论翻转了一半：**真实 UNet 的激活比 VAE 还温和**，最大 240，离 f16 上限差
两个半数量级。之前 ResBlock 探针要 gain=3e4 才溢出，现在看那个 3e4 确实是
人造的——真模型里没有这么陡的地方。范围平衡在 UNet 上同样只是兜底。

最热的位置是时间嵌入那一支（`emb_layers.1` / `plus_emb`，峰均比只有 1.8~2.2，
说明是"整体抬高"而不是"少数尖峰"），卷积和注意力输出反而小。

### 真块上 NPU

`bench/probe_unet_npu.py`：ResBlock 用 torch.onnx.export 导到 **BytesIO**
（8.6 MB，0.31 s，不落盘），`OnnxFrontend.load_proto` 吃 ModelProto，
`NpuBackend.compile` 直接编译。

| 项目 | 64×64 | 128×128 |
|---|---|---|
| IR 节点 | 24（Conv×2/Gemm/InstanceNorm×2/Sigmoid×3/Mul×5/Add×4/Reshape×4/Unsqueeze×2/Shape） | 同 |
| 编译耗时 | 0.6 s | 1.2 s |
| NPU 稳态 | **14.2 ms** | **38.1 ms** |
| GPU 稳态 | 9.65 ms | 34.50 ms |
| 相对误差 | 4.27e-4 | 4.53e-4 |

两件事值得记：

1. **编译很便宜**。单块 0.6~1.2 秒，之前那个"8 分钟不可接受"是全模型冷启动的
   账，不是单块的账。分块编译 + 并行，8 分钟是可以压下去的。
2. **NPU 不比 GPU 快**（64² 慢 1.47×，128² 慢 1.10×），但**同一个量级**。
   对并行来说这反而是好消息：NPU 和 GPU 各跑一半块，理论吞吐接近翻倍，
   不需要谁比谁快，只需要两边都别闲着。

精度 4.3e-4 的相对误差是 f16 通路该有的水平，没看到 f16 特有的塌陷。

## 十二、整个 down level 上 NPU：注意力进去了，但精度要盯

`bench/probe_unet_level.py` 把 ResBlock + 两层 BasicTransformerBlock（self/cross
注意力 + GeGLU FFN）+ 下采样打包成一张图，ONNX 走 BytesIO，174 个 IR 节点。

| 项目 | 32×32 输入 | 64×64 输入 |
|---|---|---|
| IR 节点 | 174 | 174 |
| 编译 | 4.5 s | 22.6 s |
| NPU 稳态 | 34.2 ms | 192.5 ms |
| GPU 稳态 | 36.4 ms | 237.9 ms |
| 相对误差 | 1.24e-3 | **1.48e-2** |

两件事：

1. **NPU 在这个负载上反超 GPU**（32² 0.94×、64² 0.81× 的耗时）。
   注意力那堆 MatMul/Transpose 在 GPU 上被 oneDNN 拆得碎，NPU 反而占便宜。
   这对并行是明确的利好：不只是"别闲着"，是把注意力段放 NPU 更划算。
2. **精度随 token 数退化**。32²（1024 token）相对误差 1.24e-3，
   64²（4096 token）跳到 1.48e-2，差了一个数量级。单块 ResBlock 只有 4.3e-4。
   指向两处：softmax 在 f16 上的长行累加，以及 cross-attn 前的 LayerNorm 链。
   这个量级还不会出死块，但已经进入"放大 10 倍能看见"的区间，得查。

### 顺手修的两个前端 bug

- `shapes.py`：`_UNARY_SAME` 里漏了 `InstanceNormalization` / `GroupNormalization` /
  `BatchNormalization` / `MVN`。ONNX 的 value_info 给这些层记成 `(-1,C,-1)`，
  被当成有效形状，一路把后面的 Reshape 全推成 -1，最后 vpux 判成零尺寸。
- `ir_export.py` 的 Reshape：原来只要 pattern 里有 0/-1 就拿 shape 表里的
  out_shape 覆盖成常量。多头拆分那几处 ONNX value_info 是错的
  （`/tr/blocks.0/a1/v` 记成 [1,640,10,64]，元素数对不上），照它发常量，
  vpux 直接报 "Requested output shape ... incompatible"。改成：
  有 0 必须解析成具体数字，只剩 -1 就原样交给 OV 自己推。

另外，torch 的 `nn.GroupNorm` 在 ONNX 里会拆成 InstanceNorm + 动态 Reshape
（目标来自 Shape 链），静态图上必炸。探针里用 `StaticGN`（用 Python 整数
reshape）绕开；这条以后要么进导出器做等价替换，要么在 torch 侧统一换成静态写法。

## 十三、NPU 与 GPU 能不能真并发：实测能

方法：同一份 level 4 权重（320→640，2 层 transformer，64×64 输入），
开两个进程各跑一侧，两边都用同一个 `--start-at` 绝对时刻起跑，
避开任何 IPC 和启动时间差，看墙钟是否重叠。

| | 单独 | 并发 | 变化 |
|---|---|---|---|
| NPU | 193.1 ms | 202.0 ms | +4.6% |
| GPU（bf16） | 173.8 ms | 170.6 ms | −1.8%（噪声内） |

两边的起跑时间差 14 ms、结束时间差 0.6 s（15 轮），全程重叠。

结论：**驱动没有把两个设备串起来，NPU 和 GPU 能同时吃满。**
唯一的代价是内存带宽争用，NPU 掉了 4.6%，GPU 基本无感。
这一条把"并行"从设想变成可依赖的事实——后面切图不用再考虑"会不会退化成串行"。

顺带把 bf16 的事说清楚：bf16 的尾数（隐含 1 + 7 位）比 f16（1 + 10 位）窄 3 位，
只要数值落在 f16 的范围内（±65504），**bf16 转 f16 是逐位精确的**。
所以"NPU 跑软件模拟 bf16"这件事，本来的形态就是：权重和激活按 bf16 读进来，
转成 f16 交给 NPU，NPU 用 f16 算——每一算子都比真 bf16 更细一点。
超出 f16 范围的部分由 `precision.py` 的 2^k 缩放兜住。

如果非要和 GPU 上的真 bf16 **逐位对齐**，得在每个算子后面把结果舍回 bf16，
相当于人为往低精度靠，多花算子还让结果更差。没有理由这么做。

## 十四、把 1.48e-2 拆开：不是累加，是 softmax 的归一化

给探针加了 `--part`，把 level 4 在 64×64 下逐段送上去（真权重、同输入）：

| 段 | 内容 | 相对误差 | 耗时 |
|---|---|---|---|
| res | ResBlock 320→640 | 3.96e-4 | 25.7 ms |
| gn | GroupNorm + proj_in/out | 6.45e-4 | 13.5 ms |
| a1 | self-attn（4096 token） | **2.84e-3** | 62.3 ms |
| a2 | cross-attn（77 key） | 3.88e-4 | 17.1 ms |
| ffn | GeGLU | 6.90e-4 | 32.7 ms |
| down | 3×3 步长 2 卷积 | 6.72e-4 | 8.1 ms |
| tr | 整个 transformer（2 块） | 9.35e-3 | 179.7 ms |

两个结论：

1. **卷积、GroupNorm、cross-attention、FFN 全都在 4e-4~7e-4，和 GPU f16 一个水平。**
   单算子的 GEMM 微探针也证明 vpux 的 matmul 是 f32 累加（K 从 640 拉到 4096，
   误差恒在 4.5e-4 不动）。所谓"NPU 只能 f16 所以精度差"并不成立。
2. **掉精度的是 4096 token 的 self-attention。** 同段 GPU f16 是 6.9e-4，
   NPU 是 2.84e-3，差 4 倍。

### 概率乘 2^k 没用，改归一化顺序才有用

先猜是 softmax 概率（量级 1/4096）掉进 f16 非规格化区，于是把 p 乘 2^6/2^8/2^10 再除回来。
**三档结果和不缩放逐位一致**——这本身是个好消息：说明乘除是精确的指数搬移，
而且 matmul 内部是 f32 累加，缩放不影响。假设被否掉。

真正的写法问题在"先归一化再乘 V"：那要对 4096 个概率各做一次 f16 除法。
改成 `o = (exp(x-max) @ V) / sum(exp)`——p 留在 [0,1]，只除一次：

| | 预归一化 | 算后除 |
|---|---|---|
| a1 误差 | 2.84e-3 | **3.84e-4**（7.4×） |
| a1 耗时 | 62.3 ms | 159.1 ms |
| a2 误差 | 3.88e-4 | 3.88e-4（不变） |
| ffn 误差 | 6.90e-4 | 6.90e-4（不变） |

a1 修完是 **3.84e-4，比 GPU f16 的 6.9e-4 还好**。

代价要说清楚：softmax 拆成 exp/sum/div 之后，那个 4096×4096×10 = 168M 元素的
中间量要真的落内存（约 336 MB），vpux 的融合 softmax 用不上了，单段 62→159 ms。
a2 只有 77 个 key，拆开纯亏不赚（17→31 ms，精度一模一样）。

所以最终策略是**按 key 长度决定写法**：key ≤ 512 用融合 softmax，
key 更长才拆成算后除。self-attention 吃这个红利，cross-attention 保持原样。

剩 tr 整段还有 5.43e-3（两块串联的复合误差），比单段高一个档，
但已经从 9.35e-3 下来近一半。要不要继续压，等出图看了再说——
数值上的最后一位，比不上真图上一块色块重要。

## 十五、8×8 golden 对拍：库里的 SDXLUNet 与 ComfyUI 原生 UNet 不一致（2026-12-16）

### 事实
- 用 `bench/comfy_unet_golden.py`（ComfyUI python，真 CLIP 条件、y=2816、t=800、seed 0、8×8）导出 golden，
  `bench/unet_vs_golden.py`（项目 venv，`load_sdxl_unet` 同一份权重）对拍：
  - ComfyUI 输出 absmax **3.234**，库里输出 absmax **1.403**
  - 最大差 **2.90**，相对 **8.97e-1**，平均 6.89e-1
- 结论：**此前「参数 2.567B 与 checkpoint 逐项对齐」只证明了参数量/键名一致，没有证明数值一致**。
  这条要在文档里纠正：结构逆推对了，算子/细节仍有偏差。
- `bench/comfy_unet_structure.py` 打印真实结构，与我们逆推的拓扑**完全一致**：
  - in: conv_in / res320 / res320 / down / [res640+ST(depth2,h10)] ×2 / down / [res1280+ST(depth10,h20)] ×2
  - mid: res + ST(depth10,h20) + res
  - out: [res1280+ST10] ×3（第 3 个带 up）/ [res640+ST2] ×3（第 3 个带 up）/ res320 ×3
  - out head: GroupNorm(32,320) + SiLU + Conv(4,320,3,3)
  ⇒ 差异不在拓扑，在**算子细节**。

### 已确认的第一处细节差异
- ComfyUI 全部 norm 的 eps 都是 **1e-5**（resblock GroupNorm、out head GroupNorm、Transformer 的 LayerNorm 都是 1e-5）；
  库里 `StaticGN` 默认 **1e-6**。需要全局改成 1e-5。

### 待做
- ComfyUI 的执行走的是 ModelPatcher 复制出来的模块，实例/类级 forward 钩子都抓不到中间量；
  改法：自写 driver，按 `UNetModel._forward` 的顺序**自己调用** `unet.input_blocks/middle_block/output_blocks`，
  记录逐段 absmax 与张量，再与库里逐段对拍，定位首个发散段。

## 十六、定位并修掉三处算子 bug：8×8 与真值相对误差 2.1e-3，真尺寸 NaN 消失（2026-12-16）

### 定位手段（可复用）
- `bench/comfy_unet_stages.py`：**自己驱动** ComfyUI 的 UNet（按 `UNetModel._forward` 顺序手调
  `input_blocks/middle_block/output_blocks`），逐段打 absmax。与官方 `unet(...)` 输出的差是 **0.000e+00**，
  说明驱动忠实，逐段表可信。这绕开了「实例/类级 forward 钩子都抓不到」的问题。
- `bench/comfy_unet_tensors.py` → `bench/unet_cmp_stages.py`：把 in4/in5/in6/in7 及
  `in4_res/in4_tr/in7_res/in7_tr` 的张量跨进程导出（base64 npz 走 stdout，不落盘），逐段算相对误差。
- `bench/unet_stages_mine.py`：项目侧同样的逐段表。

### 第一个发散段（旧实现，8×8）
```
in0 1.669 / in1 3.179 / in2 3.275 / in3 5.789(真值 4.953) / in4 10.520(8.898)
in5 10.388(9.445) / in6 12.847(12.992) / in7 5669.5(14.547!) / FINAL 1.403(3.234)
```
- `in2` 相对误差 2.3e-3 → 到此还是对的；`in3`（=Downsample）相对 1.3 → **Downsample 错**。
- 修完 Downsample 后 `in4_res` 对得上（3.6e-3），`in4_tr` 相对 21% → **SpatialTransformer 错**；
  1280 级 `in7_tr` 放大到 4009（真值 14.5），即 NaN 的真正来源。

### 三处 bug（全部修在 `npux/diffusion/unet.py`）
1. **Downsample**：ComfyUI 是 `conv3x3 stride2 padding=1`（对称补零）；我们原来是「右下补边 + conv 无 pad」。
   → 改成 `nn.Conv2d(..., stride=2, padding=1)`，forward 直通。
2. **self-attention 的 k/v 取错**：`BasicTransformerBlock` 里 ComfyUI 是
   `n = norm1(x); attn1(q=n, kv=n)`；我们写成 `attn1(self.n1(x), x)`（q 归一化了、k/v 用的是原始 x）。
   → 改成 `h = self.n1(x); x = x + self.a1(h, h)`。这一处就是 4000 倍放大的元凶。
3. **GroupNorm eps**：ComfyUI 的 norm 实测 eps 全是 1e-5，`StaticGN` 默认从 1e-6 改成 1e-5（数值影响很小，2e-3 量级）。

### 修后结果
- 8×8 逐段全部对上（相对 4e-3 ~ 9e-3，残差是 golden 用 fp16、我们 f32 的舍入差）：
  `in7 14.580(真值 14.547) / mid 24.621(24.625) / out2 61.459(61.563) / FINAL 3.231(3.234)`
- 8×8 最终输出对 golden：**最大差 6.92e-3，相对 2.14e-3，平均 1.26e-3**。
- 真尺寸 136×240（1080×1920 补边）在真 NPU 上重编译 24 段（3 进程 **652 s**，blob 5319 MB，全部常驻），
  整条 UNet 一次前向 **26.2 s**，输出 absmax **5.402**，**无 NaN、无饱和**（修前是 in8_tr 全 NaN）。
  作为对照，ComfyUI GPU fp16 同尺寸整链最终输出 max 4.95。
- 注：`in7_tr` 那类「torch f32 也放大到 8.4e5」的现象随着 bug 修掉一并消失——它本来就是实现错误造成的，
  不是 SDXL 固有性质，之前「该段输入离开训练分布」的猜测作废。

### 提交
`7552c33` 修 SDXL UNet 三处与真值不符的算子细节；新增 `comfy_unet_stages.py / comfy_unet_tensors.py /
comfy_unet_structure.py / unet_stages_mine.py / unet_cmp_stages.py / unet_vs_golden.py` 六个对拍脚本。

## 十七、真尺寸 NPU(f16) vs GPU(f16) 整条 UNet 对拍：相对 5.1e-3（2026-12-16）

新脚本 `bench/npu_vs_gpu_unet.py`：stdin 收 `comfy_unet_golden.py --latent-h 136 --latent-w 240`
打出的 base64(npz)（同一份 x/ctx/y 与 ComfyUI 原生 UNet 在 xpu fp16 上的输出），这边用同一份输入在真 NPU 上跑 24 段。

| 项 | 数值 |
|---|---|
| 编译 | 659 s（3 进程） |
| blob | 5319 MB |
| 整条 UNet 一次前向 | **28.7 s** |
| NPU 输出 absmax | 4.602（无 NaN） |
| 对 GPU 最大差 / 相对 | 2.344e-2 / **5.10e-3** |
| 平均差 / RMS | 2.13e-3 / 2.83e-3 |

即整条 SDXL UNet 在真 NPU 上（f16 存储 + f16 计算）与 GPU fp16 的差在 0.5% 量级，
**已经具备接采样器的精度条件**。下一步：LoRA 感知编译（把 Hyper-SDXL 8 步 LoRA 0.8 与月狐娘 LoRA 0.8 合进权重再编 blob）+ 采样循环，
再谈 NPU/GPU 分工并行。

## 十八、blob 到底是什么：ELF64 容器解剖（2026-12-16）

新脚本 `bench/blob_lens.py` 直接读编译产物的 ELF 段表（不解机器码、不碰签名），
在 1080×1920 的 `conv_in`（65,096 B）上得到：

| 段 | 类型 | 大小 | 是什么 |
|---|---|---|---|
| `.metadata` | 私有 2326440618 | 19,952 | 图的 IR：平台名 `NPU3720`、层名 `/Conv`、张量名 `y/sink` |
| `.text.dmaTasks0/1` | PROGBITS | 640×2 | DMA 任务链（每条网络一份） |
| `.text.BarrierConfigs` | PROGBITS | 72 | DPU/DMA 之间的屏障配置 |
| `.text.MappedInference` | PROGBITS | 448 | 整个网络的执行顺序表 |
| `.text.DPUInvariants` / `DPUVariants` | PROGBITS | 1,216 / 256 | DPU 指令（不变体 / 变体） |
| `.data.ConstIO` | PROGBITS | 35,840 | **权重**（占 55%） |
| `.data.BuffersIO` | NOBITS | 512 | 运行时激活区，blob 里不占字节，加载时才分配 |
| `.rlt.*` | REL | 11 个 | 重定位表，加载时按实际地址打补丁 |
| `.note.LoaderABIVersion` / `compatibility_string` | NOTE | 32 / 45 | 加载器 ABI 与兼容串 |

两个硬结论：

1. **权重是被重排过的**。把 checkpoint 里 `input_blocks.0.0.weight`（320×4×3×3, f16）
   按各种转置去 ConstIO 里找，只有 `(0,2,3,1)`（OIHW→**OHWI**）能逐字节命中，偏移 5120。
   也就是说权重不是「原样拷进去」，而是按 DPU 的（输出通道主序、输入通道最内）布局重排 + 对齐填充，
   35,840 B 对原始 23,680 B 的 1.51 倍差额就是填充。**这就是换权重必须重编的物理原因**。
2. **调度在编译期就定死了**：DMA 任务、屏障、`MappedInference` 顺序表全在 blob 里，
   运行时不做算子调度，只按表下发。所以编译慢的 92 s 花在 tiling/CMX 分配/DMA 流水/重定位上，
   这部分是 Intel 编译器的黑盒，我们这层没有可优化空间，只有缓存与并行。

编译耗时拆解（mid 段，136×240，763 MB 权重）：vcl 编译 92 s（80%）、ONNX 导出 14 s、
前端 lowering 4 s、IR 导出 3 s；`debug_level=0` 无收益（83 s vs 92 s，噪声级）。

配套落地：`seg_compile.py` 增加 blob 落盘缓存（键 = checkpoint 大小 + 段名 + latent + dtype + LoRA 文件指纹），
命中直接读回；实测第二次 `hit 0.00s`。设 `NPUX_BLOB_CACHE=0` 关闭，目录 `artifacts/blobs/`。

## 十九、再往深一层：符号表、描述符步长、SHAVE 内核段（2026-12-16）

样本：`conv_in`（8×8，65 KB）与 `mid`（136×240，829.7 MB，编译 118 s）。工具 `bench/blob_deep.py`、`bench/mk_blob.py`。

**1. 符号表就是它的「网络清单」。** `.symstrtab` 里 10 个名字：
`x`、`/Conv`、`sym_bufferSection`、`sym_constSection`、`sym_dmaSection0/1`、`sym_barrierSection`、
`sym_inVariantsSection`、`sym_variantsSection`、`MappedInference_entry`。
`.symtab.input/output` 里的 size 就是张量的真实字节数：8×8 时 input **512 B**（4×8×8×f16）、
output **40,960 B**（320×8×8×f16）——**shape 是烧死在 blob 里的**，这一条从字节上得到确认。

**2. metadata 不是 protobuf，是定长记录表。** 头 32 B：`{0x20, 0x220, 0x1, 0x200}`，
后接 16 字节平台串 `NPU3720`、网络名 `seg`（就是 `OnnxFrontend(name="seg")` 传进去的），
之后每个算子一条 **832 B 定长记录**，记录头 256 B 是算子名（`/Conv`），
随后是小整数与两个指向描述符表的偏移（conv_in 里是 `0x5b0` / `0x730`）。

**3. DMA 描述符 128 B 一条，编号从 1 单调递增**（用「首字段==序号」扫步长，128 时 50/50 全中）。
mid 一个 block 一次前向 = **33,004 + 22,589 = 55,593 条 DMA**。
这就是「编译 118 s / 运行 28.7 s」的真实内容：编译器在静态排 5.5 万次搬运。

**4. 它不是纯 DPU 跑的。** mid 比 conv_in 多出这些段：

| 段 | 大小 | 含义 |
|---|---|---|
| `.text.KernelText` | 102,208 B | SHAVE 激活内核的指令（熵 6.70，非 zlib/lzma、无内嵌 ELF、尾部补零） |
| `.text.KernelParams` | 3,534,324 B | 每次调用的参数块 |
| `.text.ActKernelInvocations` | 883,712 B | 内核调用表 |
| `.text.ActKernelRanges` | 331,392 B | 张量区间表 |
| `.text.actKernelRtConfigSec` | 6,112 B | 运行时配置 |
| `.text.DPUInvariants` / `DPUVariants` | 8,091,264 / 1,778,944 B | DPU 指令（不变体 / 变体） |
| `.data.BuffersIO` | NOBITS 127.0 MB | 激活区，加载时才分配 |
| `.data.ConstIO` | 792 MB | 权重（占 blob 95.5%） |

即：**卷积/矩阵乘走 DPU，SiLU/softmax/LayerNorm 这类走 SHAVE 内核**，两条流水由 `.text.MappedInference`
和 `.text.BarrierConfigs` 串起来。所谓「NPU 一次前向」，实际是 DPU + 8 个 SHAVE + DMA 的静态排程。

**5. 版本指纹与校验方式。** `compatibility_string` 内容是
`compiler=8.4;npu=3720;t=2;elf=1.2.0;mi=7.0.4`（编译器 8.4 / 平台 3720 / 2 tiles / ELF ABI 1.2.0 /
MappedInference 7.0.4），`.note.MappedInferenceVersion` 里是 `MIV` v7。
**blob 里没有签名段**，加载器只按 ABI 串与 platform 做兼容性校验——格式上没有密码学门槛。
`tiles` 是编译参数：同一段 `tiles=1` 只产出 1 条 network（`.text.dmaTasks0`），`tiles=2` 产出 2 条，
`tiles=4` 也还是 2 条（该平台物理上就 2 个 tile）。

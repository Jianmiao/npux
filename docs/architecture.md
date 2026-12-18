# 架构与已验证接口

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


> 本文只记录**实测通过**的东西。未验证的推断放在最后一节。
> 历史记录中的 ONNX 前端 / `.onnx` 资产已于 2026-12-18 移除，当前入口为原生 IR 与 `torch.export` 桥接（见 `docs/cleanup_onnx_2026-12-18.md`）。

## 一、分层

```
┌─────────────────────────────────────────────────────────────┐
│ 前端                                                         │
│   torch.export / 原生 IR / GGUF → 自有图 → VCL IR(xml+bin)   │
│   + shape bucketing + 算子级切分                              │
├─────────────────────────────────────────────────────────────┤
│ 编译层  npux/vcl.py                       ★ 已验证        │
│   IR 打包 → vclExecutableCreate → blob(ELF64)                │
│   直接 LoadLibrary openvino_intel_npu_compiler_loader.dll     │
├─────────────────────────────────────────────────────────────┤
│ 运行时  npux/zero.py                      ★ 已验证        │
│   ze_loader → NPU driver → ZE_extension_graph DDI 表          │
│   zeMemAllocHost 绑 IO → zeCommandListAppendGraphExecute      │
├─────────────────────────────────────────────────────────────┤
│ 硬件  npu_kmd.sys + NPU3720                                  │
└─────────────────────────────────────────────────────────────┘
```

## 二、已验证的接口细节

### 2.1 VCL 编译器

| 项 | 值 |
|---|---|
| DLL | `openvino_intel_npu_compiler_loader.dll`（pip 的 `openvino/libs` 下也有） |
| 编译器 id | `2026.5.0-1-a4b1ef7632b-...-f45de310cbf.7.10` |
| VCL API 版本 | 7.10（`vclGetVersion`） |
| **编译器版本** | **8.4**（`vclCompilerGetProperties`）← 拼包必须用这个 |
| 支持的 IR opset | 11 |
| 设备描述 | `deviceID=0x7D1D, tileCount=2, revision=0xFFFF` |

**IR 包字节布局**（20 字节头 + 数据）：

```
u16 major | u16 minor | u32 numOfElements(=2) | u64 xmlSize | xml | u64 weightsSize | weights
```

`major.minor` 取 `vclCompilerGetProperties().version`，不是 VCL API 版本。
写成 VCL 版本会得到 `INVALID_IR`。

**options 必须带 IO 描述**，否则也是 `INVALID_IR`：

```
--inputs_precisions="0:FP16" --inputs_layouts="0:CHW" --outputs_precisions="0:FP16" --outputs_layouts="0:CHW"
```

- 序号是 Parameter / Result 在模型里的顺序
- precision 用 `FP16` / `FP32` / `U8` / `I8`（Legacy 名字，大写）
- layout 由 rank 决定：3 维 → `CHW`，4 维 → `NCHW`，2 维 → `NC`

**blob** 是 ELF64（`7f 45 4c 46 02 01 00 00`），section 布局：

```
.metadata
.text.dmaTasks0 / .text.dmaTasks1
.text.BarrierConfigs
.text.MappedInference          ← 执行描述符
.text.DPUInvariants / .text.DPUVariants  ← DPU 机器码
.perf.metrics
.note.LoaderABIVersion / .note.MappedInferenceVersion
.meta.PlatformInfo
compatibility_string
.data.ConstIO                  ← 常量权重
.symtab.input / .output / .buffers / .tasks
.rlt.*                         ← 重定位
```

与 OpenVINO `export_model()` 产物的唯一差别：后者多包了一层 metadata 头（本例 2079 B）。

### 2.2 Level Zero 运行时

机器上有 **两个** Level Zero driver：

| driver | device id | 名称 |
|---|---|---|
| 0 | `0x7D55` | Intel(R) Arc(TM) Graphics |
| **1** | **`0x7D1D`** | **Intel(R) AI Boost** |

判定方法：扩展列表里含 `ZE_extension_graph` 的那个就是 NPU。
NPU 侧共 21 个扩展，graph 扩展从 `ZE_extension_graph` 一直到 `ZE_extension_graph_1_8`。

**取 DDI 表**：

```c
zeDriverGetExtensionFunctionAddress(driver, "ZE_extension_graph", &table)
```

`table` 是 `ze_graph_dditable_ext_t*`，按字段顺序索引：

| idx | 字段 |
|---|---|
| 0 | pfnCreate |
| 1 | pfnDestroy |
| 2 | pfnGetProperties |
| 3 | pfnGetArgumentProperties |
| 4 | pfnSetArgumentValue |
| 5 | pfnAppendGraphInitialize |
| 6 | pfnAppendGraphExecute |
| 7 | pfnGetNativeBinary |
| 8 | pfnDeviceGetGraphProperties |
| 9 | pfnGraphGetArgumentMetadata |
| 10 | pfnGetArgumentProperties2 |
| **11** | **pfnGetArgumentProperties3** |
| 12–14 | pfnQueryNetworkCreate / Destroy / GetSupportedLayers |
| 15 | pfnBuildLogGetString |
| 16 | pfnCreate2 |
| 17–18 | pfnQueryNetworkCreate2 / pfnQueryContextMemory |
| 19 | pfnDeviceGetGraphProperties2 |
| 20 | pfnGetNativeBinary2 |
| **21** | **pfnGetProperties2** |
| **22** | **pfnGraphInitialize** |

**执行流程**（全部实测 SUCCESS）：

```
zeInit(0)
→ 找带 ZE_extension_graph 的 driver
→ zeDeviceGet / zeContextCreate(stype=0xD)
→ zeGraphCreate(stype=0x2, format=NATIVE(0x1), blob)
→ pfnGetProperties2  → numGraphArgs, initStageRequired(=2)
→ pfnGetArgumentProperties3 ×N  → name/type/dims/precision/layout
→ zeMemAllocHost(stype=0x16, 64 对齐) ×N → pfnSetArgumentValue
→ pfnGraphInitialize
→ zeCommandListCreate(stype=0xF) → pfnAppendGraphExecute → Close
→ zeCommandQueueExecuteCommandLists → zeCommandQueueSynchronize
```

### 2.3 两个必踩的坑

1. **IO 内存必须是 `zeMemAllocHost` 分配的**。普通 numpy / malloc 指针传给
   `pfnSetArgumentValue` 会返回 `ERROR_INVALID_ARGUMENT`，而且不报原因。

2. **枚举值不能猜**：

```
precision: FP64=0x0F  FP32=0x01  FP16=0x02  BF16=0x09
           U32=0x0A   U16=0x03  U8=0x04    I32=0x05  I16=0x06  I8=0x07
layout:    NCHW=0x01  NHWC=0x02  NCDHW=0x03  CHW=0x80  NC=0xC1  C=0x60
```

`FP16` 是 `0x02` 不是 `0x0B`。猜错会静默算错或拒绝绑定。

### 2.4 IR v11 格式事实（S2 实测，全部会导致静默错误或 `node.cpp index out of range`）

导出器（`npux/frontend/ir_export.py`）完全自建，只借 IR 的文件格式，
不经过 `ov.Model` / `opset13` / `ov.save_model`。以下每一条都是踩过的：

1. **Transpose 的 `order`、Unsqueeze/Squeeze 的 `axes`、Reshape 的 `pattern`、
   Slice 的 starts/ends/axes/steps、Gather 的 axis，全部是「输入张量」而不是层属性。**
   写成属性会被忽略，随后读图时端口数不足直接 `index 'N' out of range`。
2. **Slice 与 Gather 必须 `version="opset8"`**（其他算子默认 opset1）。
3. **Gather 是 3 输入**：data / indices / axis。
4. **GroupConvolution 的 filters 是 5 维 `[G, O/G, I/G, kH, kW]`**，`<data>` 里没有 group 属性。
5. **Conv 的 bias 要拆成独立 Add**，IR reader 对 Conv 第三输入会崩。
6. **ReduceMean/ReduceMax 的 axes 必须是第二个输入的 Const**。
7. **ONNX LayerNormalization 要展开成 9 个 primitive**（opset13 Python API 无 layer_norm）。
8. **Identity 不出层**，直接把输出名指向同名生产者。
9. 单层子图编译时 VCL 会打印
   `[ERROR] [function-outliner-vertical-fusion] At least one instance has no outputs values`，
   属噪声，编译仍然成功。

**两个静默错误的根因**（现象是 cos 0.06 / -0.13，但图能编译能跑）：

- `_has()` 原本只查已建层张量，没查常量表，导致 **Conv/Gemm 的 bias 全部被静默丢弃**。
  现象是对 ONNX 恒定的偏移（0.2301/0.2299/0.2298…），不是随机噪声。
- CPU 执行器 `_concat` 无条件 `astype(np.float32)`，把 i64 的 shape 常量链污染成 float，
  于是 Reshape 的 pattern 变成 f16 → `PartialShape pattern must be an integral number`。
  改为「任一输入非 float 就原样 concatenate」。

**端口命名**：VCL/IR 会把 Result 层名改写成层名，丢掉 `_output_0` 后缀，与图里的张量名不一致。
纯整图执行时进出都是 `input`/`output` 看不出来，多段混合执行必须按位置映射
（`NpuCompiled(port_names=...)`），否则下游段拿不到值。

### 2.5 vpux 对 IR 的三条形状限制（S3-2 实测）

这三条都不是「不支持的算子」，而是**图能导、能过 JSON 校验，但 `vclExecutableCreate` 直接
`INVALID_ARGUMENT`**。报错文案只有 `merge_into` 断言，不指向具体层，只能靠最小图二分。

1. **`Neg` 不在 vpux 的 opset1 里**。`vclQueryNetworkCreate` 会明说
   `Opset opset1 doesn't contain the operation with type: Neg`；真编译则是 `UNKNOWN`。
   导出器把 `Neg` 落成 `Multiply(-1)`，改名不改语义。
2. **`Slice` 的输出被 vpux 判成动态维，接 `Concat` 必崩**：
   ```
   Check 'TRShape::merge_into(output_shape, in_copy)' failed at concat_shape_inference.hpp:49
   ```
   对照实验（`bench/ir/s3_cat.xml` 是失败那一份）：

   | 图 | 结果 |
   |---|---|
   | Concat 两 Parameter，axis = 0 / 1 / 3 | 全部 OK |
   | Slice 单独出图 | OK |
   | Slice → Mul | OK |
   | Slice → Concat | **崩** |

   所以 RoPE 的 `rotate_half` 不能用 `Slice + Concat`。改成
   `Gather(x, [half..hd-1, 0..half-1], axis=3)` 换序，再 `Mul` 一个
   `[-1]*half + [1]*half` 的符号向量 —— 一步不多，且两个算子都在能力表里。
3. **`Concat` 的输入不能是同一个 port 重复引用**。GQA 复制 KV 头时写 `Concat([e, e])`
   会触发同一条 `merge_into` 断言。第 2 份起用 `Mul(x, 1.0)` 复制出独立 port。

**另**：导出器原先缺 `Sigmoid` / `Tanh` / `ReduceMean`（`ReduceMean` 只有 GlobalPool 那条
硬编码 axes 的分支）。补齐后最小图实测全部 SUPPORTED，`NpuBackend.query_table()` 由 26 扩到 32。

### 2.6 能力探测的层级（别在 UMD 里找 QueryNetwork）

| 位置 | 有什么 |
|---|---|
| `npu_level_zero_umd.dll` | 只有 zet 系列导出，**没有 QueryNetwork**；`ZE_extension_graph` DDI 0~33 槽全非空但 12~17 无签名，盲调崩进程 |
| `openvino_intel_npu_compiler_loader.dll` | 22 个 vcl 导出，含 `vclQueryNetwork` / `vclQueryNetworkCreate` / `vclQueryNetworkDestroy` / `vclGetCompilerSupportedOptions` / `vclAllocatedExecutableCreate4` |
| `openvino_intel_npu_plugin.dll` | 只静态导入 `openvino.dll`，vcl 靠运行时 `GetProcAddress`，导入表看不到 |

- `vclGetCompilerSupportedOptions` 返回的是**编译器选项名**（`NPU_TILES`/`PERFORMANCE_HINT` 等 19 项），不是算子列表。
- **`vclQueryNetworkCreate` 已调通，签名是 3 参数 `(compiler, const vcl_executable_desc_t*, vcl_query_network_handle_t*)`。**
  IR 已在 `desc.modelIRData` 里，再多传一个 modelIR 会返回 `0x7FFFFFFE` + `bad allocation`。
  之前试的 5 参数形态全部失败就是被这个多余参数带偏的。
- `vclQueryNetwork(handle, char* result, size_t* resultSize)` 两阶段：先传 NULL 拿 size，再取内容；
  内容是**层名**列表（形如 `</conv1/Conv></layer1/layer1.0/Add>`），不是算子类型，粒度比算子细。
- 实测：26 个算子逐个构最小子图查询，**26/26 支持**，与 VCL 真编译结论**0 冲突**（`bench/s2_query_network.json`、`bench/s2_check_supports.json`）。
- `NpuBackend.supports()` 判据链 = QueryNetwork → 真编译标定 → False。
- QueryNetwork 比真编译快得多（不跑 vpux 后端、不出 blob），接新算子时先用它筛。

### 2.7 混合段执行（S2）

`Engine.compile()` → `MultiSegCompiled`：按 `ExecPlan` 的段切子图，
- 段输入 = 段内不生产、且不在权重表里的张量
- 段输出 = 被别的段消费、或本身就是图输出的张量

各自 `backend.compile`，`run()` 按段序串行传值。当前段间是 numpy 拷贝，S5 换统一内存池。
实测 5 段图（`npu(4) -> cpu(1) -> npu(4) -> cpu(1) -> npu(4)`）cos 0.99999791。

### 2.8 多格式入口与 shape bucketing（S3）

`nf.load(path)` 是唯一入口，分三层：格式层只读 `{张量名: ndarray}`，构造器给连接关系，
`loader` 负责分派 + 桶 + 编译。

| 格式 | 图从哪来 | 超参从哪来 |
|---|---|---|
| onnx | 文件自带 | 不需要 |
| safetensors / pth | 构造器重建 | 同目录 `config.json` 或显式 `config=` |
| gguf | 构造器重建 | 文件头 `<arch>.*`（`_gguf_cfg` 把 `attention.head_count` 补成短名 `head_count`） |

**Bucketing 的语义约束**（这条不做对就是静默错误）：

- 桶只能**向上取整 + 尾部 pad**，因为 NPU 不支持动态 shape。
- **因果模型**（llama/qwen2）：尾部 pad 安全。query 位置 i 看不到 i 之后的 key（causal 已挡）。
- **双向模型**（bert）：尾部 pad 会被 attend 到，**必须**给图加 `attn_mask` 输入
  （构造器 `mask_input=True`，shape `(batch,1,1,seq)`，scores 上加 0 / -1e9）。
  实测（tiny bert，seq=7 pad 到 16，对比按 seq=7 单独建图）：
  不喂 mask 时 max_abs = **6.827e-01**、cos = 0.979676；喂 mask 后 5.960e-07 / 1.000000000。

`Model.stats` 记 `compiles / runs / bucket_hits / pad_elems / last_bucket`，
用来事后核对「有没有偷偷重编译」。实测 100 次变长输入 compiles = 1。

### 2.9 GPU 后端（S4，先封装 OV GPU plugin）

> **2026-12-18 清理说明**：本节及后续 S4/S7 自研 OpenCL GPU 实现与 OV GPU plugin 封装均已删除；
> 以下保留为历史架构记录。当前自研执行后端只有 NPU/CPU，SDXL 并行 GPU 分支使用 PyTorch XPU。

只借 OV 的三个 Python 入口，不碰它自己的 IR 语义：

```
export_ir(graph) -> (xml_bytes, weights_bytes)
core.read_model(xml_bytes, weights_bytes)     # 不需要落临时文件
core.compile_model(model, "GPU") -> cm
cm([x1, x2]) -> 按 cg.outputs 名字映射回图上的张量名
```

`GpuCompiled.run()` 与 `NpuCompiled.run()` / `CpuCompiled.run()` 完全同构，
所以三者能拼进同一个 `MultiSegCompiled`。S7 换自研 OpenCL kernel 时这个接口不变。

能力判据与 NPU 同构：只认 `bench/s4_gpu_query.json`（`query_model` 实测 32/32），
`GpuBackend.supports()` 不再回落手写白名单。

**三条实测限制**：

1. `INFERENCE_PRECISION_HINT = float16` —— f32 IR 也按 f16 跑，误差在 1e-2 量级。
   想更高精度要显式设置 hint，但那会改变与 OV 基线的可比性，所以默认不动。
2. Arc iGPU 有 DVFS 慢启动：不预热 vs 预热 60 次，qwen 是 45.7 ms vs 35.9 ms。
   任何 GPU 计时脚本都必须预热，否则量到的是频率爬升。
3. `query_model()` 返回 `dict{节点名: 设备}`，不支持的节点不出现在 dict 里（不是返回 Node 列表）。

### 2.10 三端调度（S5）

**Identity 必须最先折掉。** onnx 导出器把权重包一层 Identity 改名（`onnx::MatMul_2050` →
`onnx::MatMul_2501`），bert-base 843 个算子前 135 个全是它。不折会有两个后果：
按算子索引切分会切出一整段空图（实测编译 102 ms、整方案 238 ms）；权重名和算子实际读的名字
对不上，每个后续段会把几十个权重当成段输入重拷。`Graph.fold_identity()` 在 `MultiSegCompiled`
和 `Engine.plan` 入口自动调用。

**代价模型是段级的，不是算子级。** 真实模型除第一个算子外，所有算子的输入都是上游中间张量，
截不出可执行单算子图（第一版 34 个候选只成功 1 个）。所以按拓扑序等分 8 段标定，每段三端各测
30 次取中位数（`bench/s5_cost_model.py`）。段级测量必须用整图实测锚定缩放，否则「切得越碎越慢」
会变成结论——那只是每段固定开销造成的假象（resnet18 GPU 段和 7.08 ms vs 整图 1.26 ms）。

还有一条：**段的整型输入必须固化成常量**。Reshape 的 pattern、Slice 的 axes、Concat 的 axis
一旦当图输入，导出器解析不出静态 axis，OV 报 `Check 'is_axis_valid' failed`。

**切分决策单位是 chunk 不是算子。** `partition_cost()` 在 8 个 chunk 上做
`(chunk, 设备)` 的 DP，跨设备加一次 `transfer_us`。为什么不下到算子：标定只有 chunk 粒度，
再细分没有数据支撑。

**单流切分与多流并行是两回事。** 单流切开要重付每段固定开销（GPU 约 0.72 ms/段、NPU 约
0.86 ms/段），而 GPU 在这 5 个模型上几乎每个 chunk 都最快，所以最优切分退化成「整图给 GPU」。
多流则是真并行：`StreamPool` 让 N 条流各绑一台设备、各持一份编译实例（Level Zero 命令队列
和 OV `CompiledModel` 都不保证跨线程复用安全），实测 4 流 GPU×2+NPU×2 对全 GPU 是
1.82×/2.21×/1.88×（resnet18/mobilenetv2/bert-base）。

## 三、实测性能（NPU3720，1×64×512 @ 512×512 f16）

| 阶段 | 耗时 |
|---|---|
| VCL 编译（IR → blob） | 107 ms |
| zeGraphCreate（加载 blob） | 0.2 ms |
| 首次执行 | 5.0 ms |
| 稳定态单次执行 | **0.85 ms** |
| 数值精度 | max abs err 0.0019，cosine 1.000000 |

## 四、下一步的三个切口

1. **shape bucketing**：官方在 Meteor Lake 上永久不支持动态 shape。
   把动态维度展开成固定变体集合，运行时按实际长度选桶，避免每次都重新编译。
2. **算子级切分**：S2 已用「QueryNetwork + VCL 真编译」双口径拿到 26 算子的硬支持表
   （`bench/s2_query_network.json`、`bench/s2_op_capability.json`，两表 0 冲突），
   切分器按它做混合段（`MultiSegCompiled`）。要吃更细粒度（层级的 device 亲和性），
   直接用 `vcl.query_network()` 查整图，它返回的就是层名级列表。
3. **权重外置**：`vclAllocatedExecutableCreateWSOneShot2` 产 weight-separated blob，
   权重作为运行时 buffer 绑定，换 LoRA / 换模型不用重编译。

## 五、尚未验证

- ~~`vclQueryNetworkCreate` 的真实参数顺序与 `vclQueryNetwork` 返回字符串的格式~~（S2 已解，见 2.6）
- `vclAllocatedExecutableCreate4` / `WSOneShot2` 相比 `vclExecutableCreate` 能省多少编译时间
  （S2 实测我们比 OpenVINO 慢 13%：qwen 31.2 s vs 27.5 s，怀疑与纯 Python 序列化有关，待 profile）
- WSOneShot blob 在 Level Zero 侧的加载方式（是否需要额外的权重绑定接口）
- Meteor Lake 上 transformer 的实际吞吐上限（目前只测了单层 MLP）
- 驱动 32.0.100.5540 的「64 的倍数个 copy command 静默丢数据」bug 在 5600 上是否修复

## 六、跨设备内存共享（S0-2 实测）

三端混合的第一块地基：中间张量到底能不能不搬。实测脚本 `probe/s0_shared_memory.py`，
数据 `bench/s0_shared_memory.json`，本机 2026-12-12。

| 实验 | 做法 | 结果 |
|---|---|---|
| A | GPU 用 copy engine 把 NPU 分配的 4 MB host 内存抄到自己 buffer | **PASS**，2.72 ms，逐字节相等 |
| A2 | GPU 往 NPU 分配的地址写数据，NPU 侧读同一地址 | **PASS**，0.86 ms，逐字节相等 |
| B | 把 GPU 分配的指针交给 `pfnSetArgumentValue` | **FAIL**，`ERROR_INVALID_ARGUMENT` |
| C | 用 GPU 内存里的数据跑 NPU 推理 | 未执行（依赖 B） |

**结论：单向零拷贝。** 地址空间是通的，但 NPU 的 UMD 会校验 buffer 归属，
只接受自己 context 里 `zeMemAllocHost` 出来的指针。

架构上的应对：

1. 混合执行时，**统一内存池由 NPU 的 context 分配**，GPU 与 CPU 都是借用方。
   `npux/memory/UnifiedPool` 的 `owner="npu"` 就是这个语义。
2. 设备集合里没有 NPU 时降级为 GPU/CPU 自管池，跨设备走 `StagingPool` 中转。
3. 这条约束只影响「谁分配」，不影响流水线重叠：NPU 算第 k 段、GPU 算第 k+1 段
   仍然可以靠 event 串起来，中间张量始终在 NPU 池里不被搬动。

**还没测的**：GPU 用 compute（不是 copy engine）访问 NPU 池的开销是否与本地 buffer 相同。
copy engine 能访问只能证明地址可达，S4 接入 GPU 计算时要用真实 kernel 复测一次。

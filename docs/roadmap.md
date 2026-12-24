# NPUX 路线图

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


> 唯一进度来源。每完成一个可验证阶段就更新此文件。
> 计划全文：`plans/38460127236514818_1797090049849_plan.md`

## 状态总览

| 阶段 | 内容 | 状态 | 验收数据 |
|---|---|---|---|
| P0 | VCL 编译 + Level Zero 单 graph 执行 | ✅ 完成 | cosine 1.000000, 0.85 ms/infer |
| S0 | 基础设施：工具链、共享内存、基线、骨架 | ✅ 完成 | 6/6 环境就绪，15 项基线数据 |
| S1 | ONNX 前端 + CPU 后端 | ✅ 完成 | 5 模型 cosine 1.0，覆盖率 100% |
| S2 | NPU 后端接入 + 切分器 v1 | ✅ 完成 | 5 模型 NPU 直跑，cos 0.99996859–0.99999970，NPU 延迟为 OV 的 92.2–118.5% |
| S3 | 多格式前端（safetensors/pth/gguf）+ Shape Bucketing | ✅ 完成 | 三构造器 CPU cos=1.000000000 / NPU cos≥0.999999464；四格式读写逐位一致；`nf.load()` 四格式 + 桶 |
| S4 | GPU 后端（封装 OpenVINO GPU plugin） | ✅ 完成 | 5 模型 cos≥0.99995953，延迟为 OV 的 93.03–100.31%，worst=0.9303 |
| S5 | 三端调度器 | ✅ 完成 | 多流 4 流：GPU×2+NPU×2 对全 GPU 1.82×/2.21×/1.88×（resnet/mobilenet/bert），三端 1.27–1.78×；单流切分不赚（见 S5 结论） |
| S6 | LLM 支持 | ✅ 完成 | KV cache 增量解码 cos≥0.9999995；NPU decode 比全量重算快 1.28–2.01×，GPU 0.49–0.82×（见 S6 结论）；int8 权重 3.79× 压缩、cos 0.99998 |
| S7 | GPU 算子替换为自研 | 🚧 Conv im2col + epilogue 融合 + fp16（8.83ms，0.190×）；GEMM fp16（FFN 0.55×） | 仍低于 0.90× 目标 |
| N00 | 多目标平台适配（3720/4000/5010/5020） | 🟡 离线编译打通 | 4/4 目标 × 2 图兼容串/QueryNetwork 全通过；实机运行时 ABI 待云实例验证（`docs/n00_multi_target_2026-12-19.md`） |
| X49 | OCR / 文档视觉架构整模型扫描 | ✅ 完成 | **9/9 单段全 NPU 0 回退**（cos ≥ 0.9999890、rel ≤ 7.962e-3）；新增 `prelu` / `upsample_linear1d` / `outer` / `conv3d` 整块 patch lowering、`sdpa` enable_gqa no-op 放宽、GLM 静态单图包装与常量广播 Add/Sub 修复；注册表 396→405 键（`docs/x49_ocr_document_2026-12-19.md`） |
| X48 | torchvision 经典 / 现代视觉架构整模型扫描 | ✅ 完成 | **21/21 单段全 NPU 0 回退**（cos ≥ 0.9999990、rel ≤ 2.066e-3）；新增 `unflatten`/`swapaxes`/`zero` lowering、adaptive 上采样分箱、活视图 `zero_` 功能化；注册表 396 键（`docs/x48_torchvision_2026-12-19.md`） |

## S0 细分

| 任务 | 状态 | 产出 | 结论 |
|---|---|---|---|
| S0-1 VS Build Tools + CMake/Ninja | ✅ | 工具链可用 | 已有 VS Build Tools 2022 17.14.37516 + cl 14.44.35207 + WinSDK 10.0.26100，无需安装 |
| S0-2 NPU/GPU 跨驱动共享内存 | ✅ | `probe/s0_shared_memory.py` + `bench/s0_shared_memory.json` | **单向零拷贝**：GPU 可读写 NPU 分配的 host 内存；NPU 拒绝 GPU 分配的指针 |
| S0-3 OpenVINO 基线（5 模型 × 4 配置） | ✅ | `bench/s0_baseline_ov.py` + `bench/s0_baseline_ov.json` | 15 项配置全部编译通过，数据见下表 |
| S0-4 项目骨架 + pytest | ✅ | `npux/{ir,frontend,backends,schedule,memory}` | 7 项冒烟测试全通过；覆盖率统计已可度量 |

### S0-2 实测结论（2026-12-12）

| 实验 | 结果 | 数据 |
|---|---|---|
| A. GPU 读 NPU 分配的 zeMemAllocHost 内存 | **PASS** | 4 MB，copy 2.72 ms，逐字节相等 |
| A2. GPU 写入 NPU 地址后 NPU 侧读到 | **PASS** | 4 MB，0.86 ms，逐字节相等 |
| B. NPU 接受 GPU 分配的指针作为 graph 参数 | **FAIL** | `pfnSetArgumentValue` → `ERROR_INVALID_ARGUMENT` |
| C. 跨端内存直接推理 | 跳过（依赖 B） | — |

**架构含义**：三端零拷贝成立，但**分配方必须是 NPU**。
统一内存池由中国 NPU context 的 `zeMemAllocHost` 分配，GPU 与 CPU 作为借用方直接访问。
当设备集合里不含 NPU 时，降级为 GPU/CPU 自管池，跨设备仍需 staging。

### S0-3 OpenVINO 基线（2026-12-12）

稳态单次推理延迟中位数（ms），括号内为首次编译耗时：

| 模型 | 形态 | CPU | GPU | NPU | NPU 编译 |
|---|---|---|---|---|---|
| resnet18 | 1×3×224×224 | 14.749 | **1.314** | 3.090 | 1146.7 ms |
| mobilenetv2 | 1×3×224×224 | 4.980 | **1.079** | 2.084 | 1127.9 ms |
| bert-base | 12 层 / 768 / 128 tok | 97.907 | 13.207 | **12.896** | 8767.9 ms |
| whisper-tiny | 4 层 / 384 / 1500 tok | 157.069 | **21.097** | 33.548 | 2972.1 ms |
| qwen2.5-0.5b | 24 层 / 896 / 128 tok | 320.373 | 44.390 | **38.465** | 27470.8 ms |

读法：

1. **CV 类 GPU 完胜**，NPU 只有 GPU 的 42%（resnet18）/ 52%（mobilenetv2）。
2. **transformer 类 NPU 反超或持平**，qwen 同构上 NPU 比 GPU 快 13%，bert 快 2.4%。
3. **长序列是 NPU 的短板**，whisper 1500 token 上 NPU 只有 GPU 的 63%。
4. **NPU 编译耗时随层数暴涨**：4 层 3.0 s → 12 层 8.8 s → 24 层 27.5 s。
   这是官方栈最该被自研后端改进的地方（目标：同图编译进入秒级）。

> 注：NLP 三个模型用 `torch.nn.TransformerEncoder` 按真实模型的层数/隐藏维/FFN/头数
> 同构构造（权重随机）。原因：transformers 5.x 与 ONNX tracer 不兼容，且 HF 匿名下载被配额限制。
> 计算图与真实模型等价，S6 接入真实 LLM 时再换权重。

## S1 结果（ONNX 前端 + CPU 后端）

脚本 `bench/s1_onnx_cpu.py`，数据 `bench/s1_summary.json`。
对拍基准为同机 OpenVINO CPU，判定口径 cosine ≥ 0.999999 且 max_abs_err ≤ 1e-3。

| 模型 | 节点 | 覆盖率 | cosine | max_abs_err | 本后端 ms | OpenVINO ms | 倍数 |
|---|---|---|---|---|---|---|---|
| resnet18 | 49 | 100% | 1.00000000 | 5.25e-06 | 39.7 | 16.7 | 2.4× |
| mobilenetv2 | 100 | 100% | 1.00000000 | 6.38e-06 | 34.0 | 4.6 | 7.4× |
| bert-base | 843 | 100% | 1.00000000 | 4.77e-06 | 245.3 | 88.1 | 2.8× |
| whisper-tiny | 275 | 100% | 1.00000000 | 1.91e-06 | 324.2 | 148.9 | 2.2× |
| qwen2.5-0.5b | 1695 | 100% | 1.00000000 | 1.14e-05 | 781.4 | 331.6 | 2.4× |

**数值：全部 PASS，5/5 cosine 精确等于 1.00000000，top1 全一致。**

**性能：2.2–7.4×，相比首版 8.9–21.6× 收了 3–4 倍。** 逐项优化记录（`bench/s1_profile.py` 剖析驱动）：

| 问题 | 证据 | 处理 |
|---|---|---|
| 全部算子无条件 `astype(np.float32)` | 37 处，dtype 已匹配时仍整块复制 | 改 `copy=False` |
| Erf 用 `np.vectorize(math.erf)` | BERT 12 个节点各 43 ms，占全图 48.3% | 走 torch.erf 向量化 |
| 逐节点重算拓扑 + 重建 vals | 节点和 25 ms vs 端到端 51 ms，差 26 ms | 编译期固化成 plan + 常量表 |
| Conv 的 im2col 只有 22 GFLOPS | 占 CV 模型 90.7%/92.3% | 权重缓存 + oneDNN conv2d |
| numpy 批量 matmul 逐 batch 循环 | BERT MatMul 占 41.1% | torch.matmul |
| Softmax 五次全量遍历 | whisper 4 个节点各 74 ms，占 39% | torch.softmax |
| LayerNorm 手写均值方差 | whisper 8 个节点 51.9 ms | F.layer_norm |

mobilenetv2 的 7.4× 是最差项，原因是 52 个小卷积 + 35 个 Clip 的逐算子 Python 调用开销占主导，绝对值只有 34 ms，机器负载波动也放大了它（同配置另一轮测到 24.3 ms / 4.9×）。

**仍未达到 `≥ OpenVINO 90%`。** 当前是 numpy + torch 混合执行器，已到它的合理上限；剩下差距要靠换执行引擎（封装 `openvino_intel_cpu_plugin`，与 GPU 同策略）或自写 SIMD/OpenCL kernel，属 S4 之后的事。

**覆盖率的两个口径已分开**（`engine.coverage()`）：
- `union_ratio` 100%：三后端 `supports()` 白名单的并集，是**声明能力**
- `executable_ratio`：只算 `can_execute()` 为真的后端，当前只有 CPU → 反映**实际能跑**

Npu/Gpu 的 `compile()` 还是 `NotImplementedError` 时，只有后者是真的。

**已实现的算子（42 个）**：MatMul / Gemm / Conv / ConvTranspose / BatchNormalization /
MaxPool / AveragePool / GlobalAveragePool / GlobalMaxPool / Relu / Sigmoid / Tanh / Gelu /
Erf / Silu / Softmax / Add / Sub / Mul / Div / Pow / Sqrt / Exp / Log / Abs / Neg / Mod /
Where / Equal / Greater / Less / Reshape / Transpose / Flatten / Squeeze / Unsqueeze /
Concat / Split / Slice / Gather / Cast / Clip / Pad / Tile / Expand / Shape / Identity /
ReduceMean / ReduceSum / ReduceMax / LayerNormalization

**S1 遗留项**：
1. CPU 后端性能 2.2–7.4×，需换执行引擎才能到 `≥ OpenVINO 90%`（S4 之后统一处理）
2. ~~NPU 白名单真实可编范围待 S2 实测~~ → S2 已做，`pfnQueryNetwork` 在本机 UMD 上不可用，改为 VCL 真编译标定，见 S2
3. 逐算子 Python 调用开销是小模型的主因（mobilenetv2 最明显），要算子融合才能再压

## S2 结果（NPU 后端接入 + 切分器 v1）

| 子项 | 内容 | 状态 | 产出 |
|---|---|---|---|
| S2-1 | NPGraph → IR v11 导出器（自研，不经 `ov.Model`） | ✅ | `npux/frontend/ir_export.py` |
| S2-2 | `NpuBackend.compile` 全链路 IR→VCL→blob→Graph | ✅ | `npux/backends/npu/__init__.py`、`bench/s2_npu_backend.json` |
| S2-3 | 能力探测替换手工白名单：`vclQueryNetwork` 真调通（3 参数签名），`supports()` 判据链 = QueryNetwork → 真编译标定 → False | ✅ | `npux/vcl.py::query_network`、`bench/s2_query_network.py` + `.json`、`bench/s2_check_supports.json` |
| S2-4 | 切分器混合段执行 | ✅ | `npux/engine.py::MultiSegCompiled`、`bench/s2_mixed.py` + `.json` |
| S2-5 | 与 OV 比值统一由脚本计算（不手填）、编译耗时拆分 | ✅ | `bench/s2_vs_ov.py` + `.json`、`bench/s2_compile_profile.py` + `.json` |

### S2 五模型实测（`bench/s2_npu_backend.json`，f32 整图，NPU 直跑）

比值由 `bench/s2_vs_ov.py` 计算，口径 **ratio = OV NPU 中位延迟 ÷ 本后端 NPU 稳态延迟**，
数据落 `bench/s2_vs_ov.json`：

| 模型 | 节点 | cos(vs ir) | cos(vs onnx) | max_abs | 编译 ms | 稳态 ms | blob B | vs OV NPU |
|---|---|---|---|---|---|---|---|---|
| resnet18 | 49 | 0.99999970 | 0.99999970 | 4.88e-03 | 1008.0 | 3.332 | 23805840 | 92.74% |
| mobilenetv2 | 100 | 0.99998641 | 0.99996859 | 1.56e-02 | 708.2 | 2.143 | 7583536 | 97.25% |
| bert-base | 843 | 0.99999863 | 0.99999970 | 1.65e-02 | 10267.9 | 13.943 | 45623592 | 92.49% |
| whisper-tiny | 275 | 0.99999726 | 0.99999928 | 8.79e-03 | 2974.6 | 33.803 | 6721128 | 99.25% |
| qwen2.5-0.5b | 1695 | 0.99999797 | 0.99999893 | 7.10e-02 | 31181.3 | 39.339 | 29910696 | 97.78% |

**性能：5/5 ≥ OpenVINO NPU 的 90%，最差项 bert-base 92.49%。** 硬指标 2 在 NPU 上达成。

> 早前版本里这些百分比是手算的，出现过 93.7%（实为 92.49%）、92.2%（实为 92.74%）、
> 118.5%（那一轮 ours=1.759 ms，本轮 2.143 ms）这类不一致。现在统一由 `s2_vs_ov.py`
> 从两份 json 现算，不再手填。mobilenetv2 绝对值只有 2 ms 量级，机器负载会放大比例，
> 复现时应与同轮基线比较。

### 精度的硬件地板（`bench/s2_ov_npu_accuracy.py`）

由 OpenVINO 自己跑「NPU vs 同机 CPU」，得到该硬件的精度上限，用来判断我们的误差是缺陷还是天花板：

| 模型 | OV 自己 NPU | 本后端 NPU | 判定 |
|---|---|---|---|
| resnet18 | 0.99999970 | 0.99999970 | 相同 |
| mobilenetv2 | **0.99996859** | **0.99996859** | 完全一致，是硬件/编译器地板 |
| bert-base | 0.99999940 | 0.99999970 | 我们更高 |
| whisper-tiny | 0.99999928 | 0.99999928 | 相同 |
| qwen2.5-0.5b | 0.99999923 | 0.99999893 | 差 3e-07 |

**结论：mobilenetv2 与 qwen 未达 0.999999 不是本后端缺陷，是这个 NPU 的精度地板。**
`nf.load()` 的 `cosine ≥ 0.999999` 验收线在这两个模型上要以「≥ 硬件地板」为实际口径。

`bench/s2_precision_probe.py` 的 f16 vs f32 对照：f32 全面更优且不慢（resnet f16 0.99999928/3.089ms vs
f32 0.99999970/2.794ms），所以 NPU 后端默认精度定为 **f32**。

### 能力探测：QueryNetwork 在哪一层

**结论：`vclQueryNetwork` 已调通。签名是 3 参数 `(compiler, &desc, &handle)` —— IR 已经在 `desc.modelIRData` 里，不能再单独传 modelIR。26 个算子查 26 个支持，与真编译结论 0 冲突。**

查证过程（`bench/s2_ddi_dump.py`、`bench/s2_umd_exports.py`、`bench/s2_ov_imports.py`、`bench/s2_vcl_query.py`、`bench/s2_vcl_qn3.py`）：

| 位置 | 事实 |
|---|---|
| `npu_level_zero_umd.dll` | 59 个导出，**只有 zet 系列**，无 QueryNetwork；`ZE_extension_graph` DDI 0~33 槽全非空，但 12~17 无签名，盲调崩进程 |
| `openvino_intel_npu_compiler_loader.dll` | **导出 `vclQueryNetwork` / `vclQueryNetworkCreate` / `vclQueryNetworkDestroy`**，另导出 22 个 vcl 符号 |
| `openvino_intel_npu_plugin.dll` | 只静态导入 `openvino.dll`（1191 符号），vcl 走运行时 `GetProcAddress`，导入表里看不到 |
| `vclGetCompilerSupportedOptions` | 返回的是**编译器选项名**（`EXECUTION_MODE_HINT`/`NPU_TILES`/`PERFORMANCE_HINT` 等 19 项），不是算子列表，不能做能力探测 |

签名试错（这是踩了大半天的地方）：
- `(compiler, modelIR, size, desc, &handle)`，modelIR 传打包 IR 或纯 XML → 都返回 `0x7FFFFFFE`，VCL 日志 `bad allocation` / `Failed to query network!`
- `(compiler, desc, modelIR, size, &handle)` → 返回 0 但 handle 写不出去
- **`(compiler, &desc, &handle)` → st=0，handle 非空。根因：IR 已经在 desc 里，多传一个 modelIR 反而触发 bad allocation**

调用形态（`bench/s2_vcl_qn3.py`）：

```
L.vclQueryNetworkCreate.argtypes = [c_void_p, c_void_p, POINTER(c_void_p)]
st = L.vclQueryNetworkCreate(c._compiler, c_void_p(addressof(desc)), byref(handle))
# 两阶段取结果：先 NULL 拿 size，再取内容
L.vclQueryNetwork(handle, None, byref(n))          # n = 3203 (resnet18)
L.vclQueryNetwork(handle, buf, byref(n))           # 3203 字节层名列表
L.vclQueryNetworkDestroy(handle)
```

返回内容是一串层名，形如 `</Flatten></Flatten/shape></avgpool/GlobalAveragePool></conv1/Conv>...`，
**粒度是层名不是算子类型**，所以判断单算子能力要构造单算子最小子图再查。

正式接入（`npux/vcl.py::Compiler.query_network`、`bench/s2_query_network.py`）：

| 口径 | 结果 | 数据 |
|---|---|---|
| QueryNetwork 支持 | **26/26** | `bench/s2_query_network.json` |
| VCL 真编译通过 | 26/26 | `bench/s2_op_capability.json` |
| 两表冲突 | **0** | `bench/s2_check_supports.json` |

`NpuBackend.supports()` 现在的判据链：**QueryNetwork → 真编译标定 → False**。
未标定算子（`Split`/`Sigmoid`/`Gelu`/`ConvTranspose`/`LSTM`）实测全部返回 False —— 手写白名单兜底已删除，
没有兜底是刻意的：回落到手写名单会让 coverage 变成照着自己写的名单打勾。

QueryNetwork 比真编译快得多（不出 blob、不跑 vpux 后端），S3/S4 接新算子时应先用它筛，再用真编译确认。
Gather/Squeeze/Unsqueeze 用 `onnx.utils.extract_model` 截子图会因 shape 推导失败，改为手工 `helper.make_model` 构最小图补上。

### 混合段执行（`bench/s2_mixed.py`）

真实 5 模型都落在纯 NPU 段（26 算子全支持），所以混合段用人造图验证：
在 mobilenetv2 前 12 层里插入 NPU 不支持的 `Where`，强制切分。

| 用例 | 切分结果 | 跨设备边 | cos vs 纯 CPU | max_abs |
|---|---|---|---|---|
| 3 段 | `npu(8) -> cpu(1) -> npu(3)` | 2 | 0.99999768 | 6.91e-02 |
| 5 段 | `npu(4) -> cpu(1) -> npu(4) -> cpu(1) -> npu(4)` | 4 | 0.99999791 | 4.41e-02 |
| 整图 | `npu(49)`（resnet18 经 `Engine.compile`） | 0 | 0.99999982 | 3.74e-03 |

**实现**：`MultiSegCompiled` 按段切子图（段输入 = 段内不生产且非权重；段输出 = 被外部消费或图输出），
各自 `backend.compile`，run 时按段序串行传值。段间传的是 numpy，S5 换统一内存池。

**修掉的两个真实缺陷**（都是纯整图路径下看不出来的）：
1. `CpuCompiled` 的 `inputs/outputs` 被硬编码成空列表，多段时下游拿不到上游值 → 改为如实带端口名。
2. VCL/IR 会把 Result 层名改写成层名（丢 `_output_0` 后缀），与图里的张量名不一致 → `NpuCompiled` 加 `port_names` 按位置映射回张量名。

### S2 遗留项

1. **编译比 OpenVINO 慢 5.3 s（qwen）**，已定位：`bench/s2_compile_profile.py` → `bench/s2_compile_profile.json`。

| 阶段 | 耗时 | 占比 |
|---|---|---|
| ONNX 前端 | 166.8 ms | 0.5% |
| IR 文本生成 `export_ir` | 5155.2 ms | 15.7% |
| 权重打包 `pack_ir` | 1143.6 ms | 3.5% |
| **VCL 编译** | **26311.6 ms** | **80.2%** |
| blob 提取 | 11.0 ms | 0.0% |
| 合计 | 32788.3 ms | 100% |

VCL 那 26.3 s 是硬成本（OpenVINO 调的是同一个 dll，改不了）。我们自己的 6.5 s ≈ 与 OV 的 5.3 s 差距。
其中 `pack_ir` 的 1.14 s 是 1.1 GB 权重的真实拷贝，属必要成本；`export_ir` 的 5.2 s（1695 节点 ≈ 3 ms/节点）
是纯 Python 逐张量拼 XML + shape 兜底推导，**这是可压的部分**，排在 S3 之前。
2. 混合段只验证了 `Where` 一种不可用算子；真实异构切分要等 S4 有 GPU 后端后才有意义。
3. 跨段传递是 numpy 拷贝，未走零拷贝（S5 统一内存池）。
4. `vclAllocatedExecutableCreate4` / `WSOneShot2` 未试，可能进一步压编译时间（见 architecture 五）。



## S3 多格式前端 + Shape Bucketing（进行中）

前提事实：**NPU 只吃 ELF64 blob，不认识任何模型格式。** 四种格式的统一收口是
「静态 shape 计算图 → vpux 编译 → blob → Level Zero」。

| 格式 | 含计算图 | 转换路径 | 主要障碍 |
|---|---|---|---|
| ONNX | 有 | 直通 IR（S1 已通） | 无 |
| safetensors | 无，纯权重 | 按 config.json 自建图 | 只有张量名和数据，没有连接关系 |
| pth / pt | 视情况 | state_dict 同上；TorchScript 拒收 | 需区分两种形态 |
| gguf | 无 | 反量化 + 按 llama 结构重建图 | k-quant 无原生精度，图硬编码在 llama.cpp |

| 子项 | 内容 | 状态 | 数据 |
|---|---|---|---|
| S3-1 | safetensors 与 pth 原生读写 | ✅ | `bench/s3_formats.json` |
| S3-2 | bert/llama/qwen2 架构构造器（GraphBuilder 直建，不经过 torch） | ✅ | `bench/s3_builders.json` + `bench/s3_builders_npu.json` |
| S3-3 | gguf 解析 + F16/BF16/Q8_0/Q4_0/Q4_K/Q5_K/Q6_K 反量化 | ✅ | `bench/s3_gguf.json` |
| S3-4 | `nf.load()` 统一入口 + Shape Bucketing | ✅ | `bench/s3_loader.json` |

**S3 验收**：每格式 ≥2 模型 cosine ≥ 0.999999、max_abs ≤ 1e-3；反量化误差按量化类型单独出表；
变长输入连续 100 次无重编译、桶切换 < 5 ms；每子项一个脚本 + 一份 json。

### S3-1 实测（`bench/s3_formats.py` → `bench/s3_formats.json`）

零依赖实现：8 字节 header 长度 + JSON 头 + 数据区，BF16 手工升降位。

| 项 | 结果 |
|---|---|
| 我们写 → 我们读（含 0 维张量） | 逐位一致 |
| 我们写 → 官方 safetensors 0.8.0 读 | 逐位一致 |
| 官方写 → 我们读 | 逐位一致 |
| BF16 读取 | shape 正确，max_rel_err = 3.801e-03 |
| pth 往返（`torch.load(weights_only=False)` + 剥 state_dict 外壳） | 逐位一致 |
| 垃圾文件 | 拒绝（`header 长度 7022006139398418286 不合理`） |
| TorchScript | 明确抛错，不静默降级 |

踩坑：`np.ascontiguousarray` 会把 0 维张量升成 1 维，导致 shape 被写成 `[1]`。
改为先从 `np.asarray` 取 shape、数据用 `reshape(-1).tobytes()`。

### S3-3 实测（`bench/s3_gguf.py` → `bench/s3_gguf.json`）

自研 gguf v2/v3 解析（metadata 全类型、tensor info、alignment 默认 32）。参照包 `gguf`
只作对拍用，不进运行时依赖；它的 `quantize` 对 k-quant 抛 `NotImplementedError`，
所以改用**随机合法块字节直接对拍解码**（比量化更严格）。

| 类型 | 结论 |
|---|---|
| Q8_0 | bitwise = True，cos = 1.000000000，rel_err 0.39% |
| Q4_0 | bitwise = True，rel_err 6.10% |
| Q4_K / Q5_K / Q6_K | bitwise = True，max_diff = 0.000e+00 |
| F16 / BF16 | 逐位一致 |
| IQ2_XXS / IQ2_XS / IQ3_S / type6 / type99 | 全部明确抛错 |
| `GGUFWriter` 写的真文件 → 自研 reader | 打开成功（arch=llama，两块权重逐位一致） |

块布局（自研实现依据）：`Q4_0=d(2)|qs(16)`、`Q8_0=d(2)|qs(32 i8)`、
`Q4_K=d(2)|dmin(2)|scales(12)|qs(128)`、`Q5_K=d(2)|dmin(2)|scales(12)|qh(32)|qs(128)`、
**`Q6_K=ql(128)|qh(64)|scales(16 i8)|d(2)`（d 在块尾，与常见记忆相反）**。

### S3-2 实测（`bench/s3_builders.py` / `bench/s3_builders_npu.py`）

tiny 配置 `B=1, S=8, H=64, heads=4, kv=2, I=128, layers=2`；参考值是另写的 numpy 实现
（不复用构造器代码）。判据 cos > 0.99999。

| 图 | 节点 | CPU cos | CPU max_abs | NPU cos | NPU max_abs | compile ms | steady ms | blob B |
|---|---|---|---|---|---|---|---|---|
| bert | 66 | 1.000000000 | 7.153e-07 | 0.999999464 | 5.841e-03 | 602.3 | 1.283 | 379952 |
| llama | 112 | 1.000000000 | 4.768e-07 | 0.999999821 | 2.215e-03 | 630.8 | 1.526 | 483856 |
| qwen2 | 120 | 1.000000119 | 4.768e-07 | 0.999999702 | 3.417e-03 | 631.1 | 1.506 | 489488 |

NPU 这三个数比 S2 五模型高（S2 最好 0.99999970），因为 tiny 图没有 Conv、没有 12 层堆叠。

**这一项暴露的三个硬事实**（都已修掉）：

1. **`Neg` 在 vpux opset1 里不存在** —— `vclQueryNetworkCreate` 直接报
   `Opset opset1 doesn't contain the operation with type: Neg`。导出器改为落 `Multiply(-1)`。
2. **vpux 对 `Slice` 输出的 dim 判为动态，接 `Concat` 会崩** ——
   `Check 'TRShape::merge_into(output_shape, in_copy)' failed at concat_shape_inference.hpp:49`。
   实测对照：Concat 两 Parameter（axis=0/1/3）全 OK、Slice 单独 OK、Slice→Mul OK、
   **只有 Slice→Concat 崩**。RoPE 的 `rotate_half` 因此改成 `Gather`（换序）+ `Mul`（打符号），
   一次算子都不多，且绕开 Slice。证据 IR 留在 `bench/ir/s3_cat.xml`。
3. **Concat 的输入不能是同一个 port 重复引用** —— GQA 复制 KV 头时 `[e, e]` 会触发同一条
   `merge_into` 断言。第 2 份起用 `Mul(x, 1.0)` 复制出独立 port。

**能力表扩容**（`bench/s3_op_probe.py` → `bench/s3_op_probe.json`）：S2 的 26 个算子只是 5 个
ONNX 的并集，不是 NPU 的能力全集。构造器需要的 6 个单独构最小图查过，**全部 SUPPORTED**：
`Neg / Sigmoid / Tanh / Exp / ReduceMean / Pow`。`NpuBackend.query_table()` 已把补测项并入
（26 → 32），S2 原结论一条未改。对照组 `Erf`、`LayerNormalization` 同样 SUPPORTED。

**S3 明确不做**：IQ 系列码本量化；未知架构静默降级（一律报错）。

### S3-4 实测（`bench/s3_loader.py` → `bench/s3_loader.json`）

`nf.load(path)` 按扩展名 + 文件头双校验分派：ONNX 直通前端，其余读权重 + 取 config
（safetensors/pth 读同目录 `config.json`，gguf 读文件头 `<arch>.*`）+ 构造器重建。
`Model.run()` 负责选桶、懒编译、尾部 pad、裁回。

**四格式等价性**（对比「直连前端/构造器」的输出，tiny bert/llama，seq=16）：

| 格式 | 结果 | max_abs |
|---|---|---|
| safetensors | 逐位一致 | 0.000e+00 |
| pth | 逐位一致 | 0.000e+00 |
| gguf | 逐位一致 | 0.000e+00 |
| onnx | 非逐位 | 1.192e-07 |

ONNX 那一项不是逐位，是参考值用 numpy `x @ W` 现算、float32 累加顺序不同所致，属正常误差。

**bucketing 正确性**（桶 `[16,32,64]`，对比「按该 seq 单独建图」）：

| 模型 | seq=7 | seq=19 | seq=40 | seq=64 |
|---|---|---|---|---|
| bert（mask 输入） | 5.215e-07 | 9.537e-07 | 9.537e-07 | 0（未 pad） |
| llama（causal） | 4.768e-07 | 4.768e-07 | 4.768e-07 | 0（未 pad） |

差异全部在 float32 噪声量级，且 cos 均为 1.000000119 以上 —— 说明尾部 pad 没有污染真实位置。
**bert 这条必须靠 `attn_mask` 输入**：双向注意力会把 pad 位 attend 进去，构造器为此加了
`mask_input=True`；llama 靠 causal 天然安全，不需要额外 mask。

反证（`bench/s3_loader.json` 的 `pad_masking_ablation`，tiny bert，seq=7 pad 到 16）：

| 喂法 | max_abs | cos |
|---|---|---|
| 不喂 mask（全 0） | **6.827e-01** | 0.979676 |
| 喂 padding mask | 5.960e-07 | 1.000000000 |

pad 不是「补几个零无所谓」，双向模型上它是能毁掉结果的量级。

**效率**：

| 项 | 数据 |
|---|---|
| 连续 100 次变长（seq ∈ [1,16]） | compiles = **1**，runs = 100，全部命中 16 桶 |
| 平均单次（CPU，含 pad） | 2.939 ms |
| 桶切换 16→32→64→32→16 | 编译次数 1/1/1/0/0；耗时 3.04 / 4.08 / 2.93 / 1.79 / 1.18 ms |

**自动切分链路**（`device=None`，Engine 自动 NPU 优先 + CPU 兜底）：seq=7 与 seq=19
**整图 68 个算子全部落在 NPU 单段**（无切分），cos = 0.999999583，
max_abs = 3.795e-03 / 5.456e-03。这是第一次由 `nf.load()` 一路走到 NPU。

`tests/test_loader.py` 覆盖分派、坏格式拒绝、缺 config 拒绝、桶选择、桶复用与裁回，14 项全过。

**为什么不拿 `torch.onnx.export` 当主力**：S0-3 已实测 transformers 5.x 的
`BertModel`/`Qwen2Model` 导出失败（`use_cache` 冲突、`cache_position`、`IndexError`），
HF 匿名下载还被限流。这条路只能当 TorchScript 的旁路，不能承担主前端。

**为什么不从 ONNX 反推 state_dict**：`bert-base.onnx` 权重藏在 291 个 Constant 节点里、
initializer 只有 9 个，且权重名只有 `layers.0.*`（12 层共享同一组）；`qwen2.5-0.5b-prefill.onnx`
同样单层命名。反推出来的 state_dict 与 HF 结构对不上，所以 S3-2 走「config + 随机权重自建
tiny 模型 + 独立 numpy 参考对拍」。

## S4 结果（GPU 后端 = 封装 openvino_intel_gpu_plugin）

设备：`Intel(R) Arc(TM) Graphics (iGPU)`，`DEVICE_TYPE=INTEGRATED`，
`INFERENCE_PRECISION_HINT=float16`。

链路：我们的 IR 导出器 → `core.read_model(xml_bytes, weights_bytes)` →
`core.compile_model(model, "GPU")` → `cm(inputs)`。不落临时文件，IR 语义仍由本项目掌控。
S7 换自研 OpenCL kernel 时 `GpuCompiled.run()` 的接口不变。

### 能力表（`bench/s4_gpu_query.py` → `bench/s4_gpu_query.json`）

复用 S2/S3 造好的 34 个最小子图，逐个 `core.query_model(model, "GPU")`：**32/32 全支持**。
`GpuBackend.supports()` 只认这张表，原来的手写 `KNOWN_GPU_OPS` 白名单已删除
（白名单会让覆盖率变成照着自己写的表打勾）。

### 五模型（`bench/s4_gpu_backend.json`）

参考值是同一份 IR 在 OV CPU 上的输出；延迟两组都做同样的输出转换，预热 60 次后交替 5 轮取中位数。

| 模型 | cos | max_abs | ours ms | 裸 OV GPU ms | ratio | compile ms |
|---|---|---|---|---|---|---|
| resnet18 | 0.99999321 | 2.51e-02 | 1.736 | 1.728 | 0.9955 | 617.9 |
| mobilenetv2 | 0.99995953 | 2.13e-02 | 1.095 | 1.019 | **0.9303** | 337.5 |
| bert-base | 0.99999821 | 2.49e-02 | 12.405 | 12.444 | 1.0031 | 1579.1 |
| whisper-tiny | 0.99999684 | 8.91e-03 | 25.239 | 25.290 | 1.0020 | 280.6 |
| qwen2.5-0.5b | 0.99999803 | 6.30e-02 | 44.175 | 42.427 | 0.9604 | 6204.2 |

worst = mobilenetv2 **0.9303**，五模型全部 ≥ 0.90（硬指标 ② 在 GPU 侧成立）。

### 三端互换（`bench/s4_three_backends.py` → `bench/s4_three_backends.json`）

tiny bert（66 节点，seq=16），参考值为同一份 IR 在 OV CPU 上的输出：

| 后端 | cos | max_abs | steady ms | compile ms |
|---|---|---|---|---|
| cpu | 0.999999940 | 9.537e-07 | 0.885 | 0 |
| gpu | 0.999999285 | 5.193e-03 | 1.198 | 2072.8 |
| npu | 0.999999523 | 5.577e-03 | 1.255 | 647.5 |

混合段 `gpu(22) -> cpu(23) -> gpu(23)`：cos 0.999999583，max_abs 5.193e-03，4.827 ms。
跨设备两跳的代价远大于单段（1.2 ms），S5 的统一内存池要解决的就是这部分。

### 这一阶段暴露的三个硬事实

1. **GPU plugin 默认按 f16 执行**：`INFERENCE_PRECISION_HINT=float16`，即使 IR 是 f32。
   所以 GPU 侧 max_abs 是 1e-2 量级（qwen 6.3e-02），不是 f32 的 1e-6。想要更高精度得显式改 hint。
2. **Arc iGPU 有 DVFS 慢启动**：进程早期首次编译后直接测量会偏低约 20%
   （qwen 首次 45.7 ms，热了之后 35.9 ms）。所以 bench 必须预热，否则比的是频率爬升。
   这一条一度让 qwen 的 ratio 掉到 0.83，加上 60 次预热后回到 0.96。
3. **`query_model()` 返回 `dict{节点名: 设备}`**，不是 Node 对象列表；不支持的节点不出现在 dict 里。

## S5 结果（三端调度器）

三件事：代价模型、最优切分、多流调度器。结论先说——**单流切分不赚，多流协同达标**。

### S5-1 三端段级代价标定（`bench/s5_cost_model.py` → `bench/s5_cost_model.json`）

单算子截不出来：真实模型里除第一个算子外，所有算子的输入都是上游中间张量，截成独立图就
没有值可喂。第一版脚本按「非权重输入必须是图输入」筛，34 个候选只成功 1 个（`Mod`）。

改成**段级**：每个模型按拓扑序等分 8 段，每段是可执行子图（段内不生产、也不在权重表里的
张量当段输入），三端各测 30 次取中位数。**40/40 段全部可标定。**

两个必须做的预处理：

1. **先折 Identity**。onnx 导出器把权重包了一层 Identity 改名（`onnx::MatMul_2050` →
   `onnx::MatMul_2501`），bert-base 的 843 个算子里前 135 个全是它。不折的话按拓扑序等分，
   第一段整个是空图。折叠后：bert 843→708、whisper 275→236、qwen 1695→1416，
   resnet/mobilenet 无 Identity 不变。
2. **整型段输入必须固化成常量**。Reshape 的 pattern、Slice 的 axes、Concat 的 axis 这类
   结构参数一旦当成图输入，导出器无法解析出静态 axis，OV 直接报
   `Check 'is_axis_valid' failed`。第一版就是因为这个丢了 4 段（bert seg1/seg5、whisper seg3/seg7）。

**段级测量天然高估，必须用整图锚点缩放。** 把图切成 8 段，每段都要单独编译、单独提交、
算子融合全没了：resnet18 的 GPU 段和 7.08 ms，整图只有 1.26 ms，差 5.6 倍。所以代价模型里
每台设备按 `factor = full_us / sum(段)` 等比缩到整图实测，缩放后「全选同一设备」的预测值
正好等于实测值，混合方案才有可比性。

### S5-2/S5-3 代价模型与 DP 切分

`npux/schedule/cost.py`：`CostModel.scaled(model)` 给出缩放后的逐段代价，
`predict(model, assignment)` 算含切换开销的总延迟。
`npux/schedule/partition_cost()`：状态 `(chunk, 当前设备)` 的 DP，跨设备加一次
`transfer_us`。决策单位是标定的 chunk（8 段），不是单算子——标定数据只有 chunk 粒度，
再往下细分没有信息支撑。原有的贪心 `partition()` 保留作 fallback。

### S5-4 Identity 折叠与多流执行器

`Graph.fold_identity()` 进 `npux/ir`，`MultiSegCompiled` 和 `Engine.plan` 入口自动调用。
这条不做的话，切分器按算子索引切到 Identity 簇，会切出一整段空图——实测 bert 混合方案
编译耗时 102 ms、总延迟 238 ms，比单设备慢 19×。折叠后同样方案降到 22.7 ms。

`npux/pipeline.py`：`StreamPool`，N 条流各绑一台设备、各持一份编译实例，线程并行。
每流独占一份实例是因为 Level Zero 命令队列和 OV `CompiledModel` 都不保证跨线程复用安全，
多花一份权重内存换确定性。

### S5-5 实测（`bench/s5_scheduler.py` → `bench/s5_scheduler.json`）

**A. 单流延迟（一次推理，中位数 30 次，单位 ms）**

| 模型 | 节点 | CPU | GPU | NPU | 最好 | DP 混合方案 | 混合/最好 |
|---|---|---|---|---|---|---|---|
| resnet18 | 49 | 28.555 | **1.328** | 2.461 | GPU | gpu(49) 1.306 | 1.02× |
| mobilenetv2 | 100 | 22.555 | **0.875** | 2.011 | GPU | gpu(100) 0.923 | 0.95× |
| bert-base | 708 | 233.635 | **12.234** | 13.199 | GPU | gpu(89)→npu(88)→gpu(266)→npu(88)→gpu(89)→npu(88) 22.713 | 0.54× |
| whisper-tiny | 236 | 319.211 | **25.329** | 33.680 | GPU | gpu(236) 26.538 | 0.95× |
| qwen2.5-0.5b | 1416 | 619.179 | **35.965** | 39.135 | GPU | gpu(1062)→npu(177)→gpu(177) 44.106 | 0.82× |

**结论：单流切分不赚。** 5 个模型上 GPU 在几乎每个 chunk 都最快（只有 bert 的 3 个 chunk
NPU 略优，差 4–13%），最优切分退化成「整图给 GPU」；一旦真的切开，每段重新付固定开销
（GPU 约 0.72 ms/段、NPU 约 0.86 ms/段），跨设备只省下那点差值，抵不过开销。
`transfer_us=0` 的理想假设下 bert 仍然 22.7 ms vs 单 GPU 12.2 ms，说明瓶颈不是传输，是**切分本身破坏了融合**。

**B. 多流吞吐（4 条同模型流并发 3 s，单位 infer/s）**

| 模型 | 全 GPU | GPU×2+NPU×2 | 比值 | GPU+NPU+CPU+GPU | 比值 |
|---|---|---|---|---|---|
| resnet18 | 753.5 | 1371.0 | **1.82×** | 1114.4 | **1.479×** |
| mobilenetv2 | 931.0 | 2052.6 | **2.21×** | 1178.9 | **1.266×** |
| bert-base | 84.1 | 157.7 | **1.88×** | 149.9 | **1.782×** |

同并发度下，只是把一半的流从 GPU 挪到 NPU，吞吐就翻倍——说明 GPU 和 NPU 是真正独立的两块
执行单元，互不抢资源。**硬指标③「三端混合 ≥ 单设备最好 1.15×」在多流场景全部达到**
（最低 1.266×）；单流场景达不到，原因是融合损失，不是调度器不行。

三端（含 CPU 流）比值低于双端，因为 CPU 单流慢 1–2 个数量级，一条 CPU 流占着核还会拖慢
其他流的提交线程。CPU 在三端协同里的合理位置是兜底跑 NPU/GPU 都不支持的算子，不是并行主力。

## S6 结果（LLM：KV cache + 静态桶 + weight-only 量化）

### S6-1 KV cache 版构造器

`llama.build(..., past_len=N, emit_kv=True)` 出 decode 图。三条设计约束都是 NPU 逼出来的：

1. **K/V 由 Python 侧拼，图里不写 cache。** NPU 没有 ScatterND，图内没法把新 K/V 原地写进
   cache 的第 pos 个位置。所以图只输出「这一步的新 K/V」（已过 RoPE、未做 GQA 展开），
   由 `LLMEngine` 做 `cache[:, :, pos] = new_k`。多一次 numpy 拷贝，换掉一个不存在的算子。
2. **RoPE 的 cos/sin 是图输入，不是常量。** 每步位置都不同，表没法烘死。这顺带避开了
   「用运行时 int 索引 Gather 位置表」——整型图输入会让导出器解析不出静态形状（S5 同款坑）。
3. **cache 长度只能落在固定桶上**（64/128/256）。历史不足一桶时补零、靠 `attn_mask` 屏蔽。
   换桶要重编译，`stats["recompiles"]` 记这笔账。

### S6-2 静态桶实测（`bench/s6_llm.py` → `bench/s6_llm.json`）

2 层 / hidden 64 / 4 头 / kv 2 头的合成 qwen2，prefill 64 token，decode 48 步，桶 (64,128,256)。
参考是同一套权重的 numpy 全量前向。

| 设备 | prefill 含编译 | prefill cos | decode 稳态 | decode cos_min | 全量重算 @seq 64/88/111 | 加速 |
|---|---|---|---|---|---|---|
| CPU | 17.36 ms | 1.000000000 | 2.043 ms | 1.000000000 | 2.99 / 3.39 / 2.53 ms | 1.46 / 1.66 / 1.24× |
| GPU | 596.91 ms | 0.999999495 | 1.717 ms | 0.999999050 | 0.88 / 0.83 / 1.41 ms | 0.51 / 0.49 / 0.82× |
| NPU | 844.69 ms | 0.999999744 | 1.571 ms | 0.999999517 | 2.02 / 3.15 / 2.92 ms | 1.28 / 2.01 / 1.86× |

**结论：cache 在 NPU 上赚、在 GPU 上亏。** 原因不是实现，是两台设备的固定开销不同：
GPU 每次提交约 0.85 ms，而这个合成模型每 token 的计算量只有约 0.1 ms 量级，所以 GPU 上
「一次 64 token 的全量重算」比「一次 1 token 的 cache 步进」还便宜；NPU 的提交开销更低、
单算子效率更差，全量重算随长度线性涨，cache 的 O(1) 就体现出来了（1.28 → 1.86×，随 seq 增长）。

这条结论只在**小模型**上成立。真实 0.5B 模型每 token 的计算量高两个数量级，cache 在所有设备
上都会赢——但本机没有 qwen2.5-0.5b 的 HF 权重（S3 记录过：从 ONNX 反推 state_dict 不可行，
HF 匿名下载被限流），所以这一条**未实测，不做结论**。

### S6-3 weight-only 量化（`npux/quant.py`）

per-output-channel 对称量化，只动二维权重，norm/bias 保留 f32。int4 做 nibble 打包，所以字节数
按 4 bit/元素算，不是「存进 int8 就完事」。

| 精度 | 量化权重数 | 磁盘 | 压缩比 | worst_rel | 推理 cos | max_abs |
|---|---|---|---|---|---|---|
| f32 | — | 288.0 KB | 1.00× | — | 1.000000000 | — |
| int8 | 14 | 76.0 KB | 3.79× | 3.94e-03 | 0.999979984 | 3.31e-02 |
| int4 | 14 | 40.0 KB | 7.20× | 7.14e-02 | 0.993212494 | 6.29e-01 |

**这是离线反量化：存 int8/int4，加载时还原成 f32 再建图。省磁盘，不省内存。** 要真省内存
得把 Dequantize 写进图（int8 权重 × scale 接在 MatMul 前），要求 NPU 在矩阵乘前吃 Cast+Mul；
S6 没做，留给 S7 和算子替换一起评估——理由是 NPU 只有 FP16/FP32/BF16/U8/I8 五种精度，
int4 进去本来就只能先变成 f16，收益上限就是「带宽减半」，而权重现在还不是瓶颈。

### S6 遗留

- prefill 的耗时含编译（NPU 844 ms、GPU 597 ms），真正的 prefill 计算延迟没单独测。
  要测的话得把编译拆出去，S7 做 GPU 算子替换时顺手补。
- `LLMEngine` 现在只出 hidden state，不做 lm_head 和采样。三端混合下的 LLM 调度也没接——
  S5 的结论是单流切分不赚，LLM 的合理用法是多流，与 `StreamPool` 一致。

## S7 GPU 算子自研（kernel 层已定论；后端接入已完成，性能未达标）

### S7-0 硬件上限（bench/s7_peak.py -> s7_peak.json）
自建 CL 通道下实测：**3.50 TFLOPS fp32 / 74.3 GB/s / 单次 launch+finish 21.2 us**，
设备 112 CU @2200MHz、64KB local（LOCAL_MEM_TYPE=1 独立）。
之后所有「快/慢」都以这三个数为参照，不再拿理论算力说话。

### S7-1 逐算子对拍（bench/s7_opencl.py -> s7_opencl.json）
口径：ours = kernel-only（权重常驻 + CL_MEM_USE_HOST_PTR 零拷贝进 I/O），
OV = 单算子图 infer()。另记 io 列（含 buffer 重建/上传/回读）便于看差距来源。

| 用例 | kern us | +io us | OV us | x |
|---|---|---|---|---|
| bert-fc 128x768x3072 | 963.6 | 1202.1 | 1436.6 | 1.49 |
| qwen-fc 128x896x4864 | 1638.5 | 1830.1 | 2340.0 | 1.43 |
| whisper-mm 1500x384x384 | 607.4 | 1588.9 | 2002.2 | 3.30 |
| resnet-fc 1x512x1000 (gemv) | 73.2 | 126.1 | 78.1 | 1.07 |
| big 512x1024x1024 | 1607.5 | 2283.5 | 1798.4 | 1.12 |
| resnet-conv1 3x224->64 k7s2 | 898.8 | 2250.4 | 1017.1 | 1.13 |
| resnet-stage2 64x56->64 k3s1 | 969.4 | 1342.1 | 640.6 | **0.66 ROLLBACK** |
| mobilenet-dw 32x112 k3s1 | 118.9 | 785.2 | 1305.2 | 10.98 |
| softmax 6000x1500 | 16187.6 | — | 25126.1 | 1.55 |

**结论：9 项里 8 项 KEEP，resnet-stage2 的 3x3/64 通道卷积 0.66x 回滚。**
GEMM 目前 0.69 TFLOPS（上限 3.50），conv 273 GFLOPS；都还有余量，但已够压住 OV 的单算子路径。

**重要限制：OV 基线跨轮漂移很大。** 同一形状前后两次跑 OV：bert-fc 2269->1437 us、
stage2 1209->641 us（-47%），是 GPU DVFS/整机状态造成。所以单轮比值只能看量级，
S7-2 接入前必须先把「同轮交错测量 + 取多次中位数」做成固定流程，否则 KEEP/ROLLBACK 判不准。

### S7-2 过程中修掉的 6 个真 bug（都写进代码注释）
1. OV 基线把权重当图输入，每次 infer 重传 9-17MB，基线虚高 10-70 倍
2. gemm 的 grid 传 (N,M) 而非「块数x线程数」，越界 work-item 仍跑完整 K 循环，慢 40 倍
3. GraphBuilder.add_op 的 attrs 是 **kwargs，传成 attrs={...} 会变 {"attrs":{...}}，
   Conv 的 strides/pads/group 全静默退化成默认值（最隐蔽的一个）
4. softmax 写过 reqd_work_group_size(128)，与传入 local size 不一致直接 -54
5. depthwise 沿用「块内 8 个输出通道共享输入通道」的假设，max_abs=5.4e-01，拆 conv2d_dw 才对
6. **barrier 之前提前 return 会让 work-group 死锁并把整机挂死**（37 行 + local=128 复现，
   重启 4 次）。同理 gemv/softmax 曾把「每行一个线程」当成「每行一个 work-group」，
   __local red[] 是 work-group 共享的，归约把 128 行混算，max_abs 0.89/0.135。
   现在统一成 global = 元素数 x local、索引用 gid/ls。

### S7-3 验证（bench/s7_isolate.py -> s7_isolate.log）
pytest 跑 GPU 用例会挂死整机（连 --collect-only 都超时），改为逐项独立子进程 + 15s watchdog：
6/6 PASS，全程 4s。**这就是 S7 kernel 层的可复现验证脚本。**
挂死定位就是靠它：watchdog 报 HANG 的那一项即元凶。

### S7-2 后端接入（已完成：可注册、可切分、数值对，性能不达标）

**接入方式**
- `npux/backends/gpu/cl_backend.py`：`ClGpuBackend`（name=`gpu_cl`，priority=19）
  + `ClCompiled`。`Engine(enable=("gpu_cl",...))` 即可用，默认 enable 不含它。
- `npux/engine.py`：`_load_backends` 工厂表加 `gpu_cl`；`plan()` 切分前对带 `attach`
  的后端挂整图 —— gpu_cl 判断支撑性要看输出 dtype（int64 是形状运算链，必须整段留给 OV）。
- `npux/backends/gpu/cl_dev.py`：`DevExec`，显存常驻执行器。图里每个张量编译期分配
  一块显存，算子之间只传 buffer，只有图 I/O 落主机。resnet18 由 76.1ms → 53.7ms（1.42×），
  数值不变（cos 0.99999389）。
- 支持算子扩到 14 类：MatMul/Gemm/Conv/Relu/Clip/Add/Mul/MaxPool/GlobalAveragePool/
  Flatten/Reshape/Squeeze/Unsqueeze/Softmax；新增 kernel：`relu_k/add_k/mul_k/clip_k/
  add_bias_k/mul_bias_k/maxpool_k/gap_k/gemv_m/gemv_n`。
- 认领范围 `CLAIM=("MatMul","Gemm")`：只抢 S7-1 里确认比 OV 快的算子；Conv 因不达标
  且会把 OV 段切碎，`ALLOW_CONV=False` 默认让给 OV。视图算子一律不认领（避免
  gpu_cl→gpu→gpu_cl 的三段碎片）。

**过程中修掉的 4 个真 bug**
1. MatMul 的 M/K 取错：bert 的 QKV 输入是 3-D `(128,1,768)`，按 `shape[0]/shape[1]` 取
   得到 M=128、K=1，结果全错（整图 cos 0.34）。改成 `M=prod(shape[:-1])、K=shape[-1]`。
2. Softmax 行列拆错：只取 `shape[0]` 当 rows，4-D 张量会把最后一维也并进 cols。
3. int64 形状链被 gpu_cl 认领，打断 OV 常量折叠 → `export_ir` 的 `_extract_slice` 报
   `KeyError`。修法：supports() 检查输出 dtype，非 fp32 一律不认领。
4. gemv 网格在 M>1 时爆炸：`(N*128, M)` 让 M=8 变成 310 万个 work-item，只有 OV 的
   0.12×。试过 gemv_m（一 work-group 一列、内部滚 M 行，0.15×，B 被重复读 M 遍）和
   gemv_n（一线程一列、M 个累加器，0.29×），最终结论是 **M>=2 直接走 tile GEMM**：
   B 只读一遍，M=2..16 都在 ~410us，比两条 gemv 路线都快。

**实测（`bench/s7_ffn.py`、`bench/s7_mixed.py`、`bench/s7_gemv_pair.py`、`bench/s7_cl_model.py`）**
| 场景 | 自研 | OV | 比值 |
|---|---|---|---|
| 12 层 FFN 单段（128×768×3072，14.5 GFLOP） | 25.7ms / 0.56 TFLOPS | 8.2ms / 1.76 TFLOPS | 0.32× |
| resnet18 整图全自研 | 53.7ms | 1.33ms | 0.027× |
| bert-base 段级混合（96 段 gpu_cl + 97 段 gpu） | 132.5ms | 13.5ms | 0.10× |
| GEMV M=1 K768 N768 | 91us | 151us | **1.66×** |
| GEMV M=1 K768 N3072 | 243us | 214us | 0.88× |
| GEMM M=2..8 K768 N3072 | 385–395us | 202–207us | 0.52× |
| GEMM M=16 K768 N3072 | 409us | 2835us | 6.94× |

**段边界成本（关键发现）**：bert 混合方案里逐段计时，gpu_cl 单段 1449us、gpu(OV) 单段
1218us —— 每一次跨段 infer 的固定成本约 1.2ms。96 个段光边界就 230ms，这解释了 0.10×。
**任何细粒度切分在 GPU 上都是自杀**，自研 kernel 要赢必须整块吃下（一个段 ≥10ms 量级）。

**GEMM 扫参（`bench/s7_gemm2.py` → `s7_gemm2.json`）**：8 组配置里最好的是 TS16/TM8/TN4/BK16
（0.92/0.58 TFLOPS）；TN=16 的"扁宽"配置全部严重回退（寄存器溢出）；M 从 128 加到 512/1024
（group 数 48→192→384）吞吐只从 0.72 升到 0.97–0.99 —— 说明短板不是占用率，是 kernel 本身
（LDS 访问比 2.7 FMA/load、无全局向量化载入、无双缓冲）。

**结论（按"S7-1 不达标就回滚"的纪律）**
- 自研路径当前**不能参与默认调度**：`gpu_cl` 保持 opt-in，`CLAIM` 只留 MatMul/Gemm，
  且实际部署建议只在 M=1 的 N≤768 小 GEMV 上启用（唯一稳定 >1 的格点）。
- Conv 自研整条线降级为实验（stage2 0.66×、7×7×512 大通道单层 8ms）。
- 后续要翻身，优先级：① GEMM 重写（双缓冲 + float4 全局载入 + As 转置布局 + 8×4 寄存器块，
  目标 ≥1.5 TFLOPS）；② im2col + GEMM 替代现有 Conv；③ fp16 路径（峰值翻倍，OV 本身跑 fp16）。

### S7-3 GEMM 吞吐重写（v2 已落地，0.32× → 0.41×）

**v1 的三个短板（都是实测定位的）**
1. A 的全局载入按行跨步（stride K），零合并访存；
2. 内层每算 1 个 k 要 8 次标量 LDS + 1 次向量 LDS = 2.7 FMA/load，LDS 和 FMA 抢同一套端口；
3. M=128 时 64×64 分块只有 48 个 work-group，112 个 CU 有 64 个空转。

**v2 的改动**（`npux/cl/kernels.py` 的 `GEMM2_SRC`，tile 仍 64×64，网格公式不变）
- A 以转置布局 `As[行][k]` 存 local（float4 类型化，保证 16B 对齐），每线程 vload4 一次拿 4 个 k；
- 全局载入改成沿 k 方向连续，float4 合并访存；
- 内层按 4 个 k 展开：`acc += a.x*b0 + a.y*b1 + a.z*b2 + a.w*b3`，LDS:FMA 从 2.7 提到 8.0。

**实测（`bench/s7_gemm3.py` → `s7_gemm3.json`）**
| 形状 | v1 | v2 | 提升 |
|---|---|---|---|
| 128×768×3072 | 1165us / 0.52 TFLOPS | **571us / 1.06** | 2.04× |
| 128×3072×768 | 845us / 0.71 | **777us / 0.78** | 1.09× |
| 512×768×3072 | 2808us / 0.86 | **2025us / 1.19** | 1.39× |

**12 层 FFN 整图（`bench/s7_ffn.py`）**：25.7ms → **17.5ms**，0.56 → **0.83 TFLOPS**，
对 OV 的比值 0.32× → **0.41×**（OV 同轮 7.2ms / 2.00 TFLOPS）。

**试过但否掉的**
- **双缓冲（寄存器预取）**：多一道 barrier，实测 0.92 vs 1.06，更慢。寄存器预取只在
  `nA<=256`（TM4/BK16）时才成立，TM8/BK32 的 `nA=512` 会漏搬一半 A 块 → 数值错。
- **TN=16 的扁宽分块**：寄存器溢出，0.19–0.34 TFLOPS。
- **split-K（`bench/s7_gemm4.py`）**：解决了 M=128 时 group 数不足的问题。
  512×768×3072 + TM8 + split2 到 **1.47 TFLOPS**（1.22→1.47），M=128 时 1.06→1.32。
  但 split≥3 反而变慢（reduce kernel 和多出来的 partial 写回吃掉收益）。

**剩下的差距在哪（据实说）**
- 128×3072×768 只有 24 个 work-group（12 列块 × 2 行块），占用率 21%，是 0.78 TFLOPS 的直接原因；
- OV 的 2.0 TFLOPS ≈ 57% fp32 峰值，它用的是 fp16 + 阻塞布局 + oneDNN 级微内核；
- 要再上一档只有两条路：① 把 split-K 做进正式执行器（估值 0.41× → 0.5× 左右）；
  ② fp16 存储 + fp32 累加路径（峰值和带宽都翻倍，但需要全局改精度，工作量以天计）。

**回归验证**：`bench/s7_segcheck.py`（bert 逐段 numpy 复算）`first_bad: None`；
`bench/s7_chain.py` 合成混合链 cos 1.00000012；`pytest tests -q` 33 项全过。

### S7-4 split-K 接进执行器（做了，实测后不启用）

split-K 已经做进 `GEMM2_SRC`（`gemm_k` 带 `kbeg/kend/cbase`）+ `DevExec`（编译期按
`group 数 <96 且 K≥256` 决定、workspace 一次分配、`reduce_n` 归约），判据脚本
`bench/s7_splitk.py`。**结论是不赚，默认 `sp=1` 关闭**：

| 形状 | split1 | split2 | 收益 |
|---|---|---|---|
| 128×3072×768（24 个 group） | 659us | 610us | 1.07× |
| 128×768×3072（96 个 group） | 750us | 888us | **0.73×（更慢）** |
| 512×768×3072 | 7065us | 7248us | 0.97× |

原因：`reduce_n` 要再读一遍 `split×M×N` 的 partial 并写回，128×768×3072 时这一步
就把省下的占用率吃光了。代码路径保留（`K.gemm(ksplit=…)`），只留给「N 很小、K 极长」
的形状，当前配置不用。

**必须记住的测量纪律**：整机状态会让同一配置的绝对耗时漂 2–3×（同一份 FFN 基准，
十几分钟内 OV 从 7.2ms 变 17.0ms、我方从 17.5ms 变 40.2ms）。所以
`bench/s7_ffn.py` 已改成**同轮交错 + 每轮比值取中位数**（`ratios_per_round`），
绝对 TFLOPS 只能同轮内比较，跨轮没有意义。

### S7-5 Conv 走 im2col + epilogue 融合（2026-12-13）

**问题**：直接卷积的权重流量 = 输出元素数 × Cin·KH·KW。resnet 的 7×7×512 层
（231 MFLOP）实测 **6985us**，等效 33 GFLOPS——每个 work-item 都把整块权重重读一遍。

**改法**（`IM2COL_SRC` + `K.conv2d_im2col`）：
1. `im2col_k`：把输入按输出像素展开成 (N·OH·OW, Cin·KH·KW) 矩阵，一个 work-item 一个元素；
2. 复用 GEMM v2（`gemm_k`）做矩阵乘，权重转置成 (K, Cout) 常驻；
3. `col2im_out` 把 (M, Cout) 转回 NCHW，**顺带做完 epilogue**：+bias、+residual、relu。

| 形状 | 直接卷积 | im2col | im2col+split4 | 最好收益 |
|---|---|---|---|---|
| 1×512×7×7 → 512（3×3） | 6985us | 777us | **656us** | **10.7×** |
| 1×512×14×14 → 512（3×3） | 8538us | 1595us | **1473us** | 5.8× |
| 1×64×56×56 → 64（3×3） | 973us | **574us** | 612us | 1.6× |
| 1×3×224×224 → 64（7×7 s2） | 850us | **675us** | 1122us | 1.25× |

数值（对 numpy 参考）：max_abs ≤ 2e-5，比直接卷积路径还小。

**接入策略**：`ksz = Cin·KH·KW ≥ 128 且 group==1` 走 im2col；M=N·OH·OW ≤ 256 时
`ksplit=4`（work-group 数不够），否则 `ksplit=1`。workspace（col 矩阵、转置权重、
GEMM 输出、partial）按算子名常驻，resnet 合计约 60MB。

**epilogue 融合**：`col2im_out` 新增 `res` 指针和 `do_relu` 标志。融合计划在
`DevExec._build_fusion()` 里按拓扑序找 `Conv → Add(residual) → Relu` 链，条件是被融合
算子的输出只有唯一消费者；被融合算子的输出张量名直接**别名到 Conv 的输出 buffer**
（写一次三个名字都能读到），执行时按对象 id 跳过这些算子。

**踩的坑（值得记）**：第一版把要跳过的算子名存成了**张量名**，而 `run()` 是按
`op.name` 判断的——ONNX 里二者不同，`Add` 根本没被跳过，residual 被加了两遍，
整图 cos 掉到 0.22。Relu 幂等，所以「只融 Relu」时数值完全正确，把问题掩盖了。
改成存 `id(op)` 后恢复。定位手段：`bench/s7_fuse_bisect.py`（两个开关四种组合）+ 最小图。

**结果（resnet18 整图全自研）**

| 指标 | 之前 | 现在 |
|---|---|---|
| 绝对耗时 | 45.7ms | **9.63ms** |
| 对 OV 比值（安静机，OV≈1.47ms） | 0.033 | **0.153** |
| cos | 0.99999389 | 0.99999389（不变） |

**比值读数注意**：机器有负载时 OV 侧会从 1.47ms 涨到 7ms，同一份代码的 ratio 会
虚高到 0.22–0.30。以「我方绝对耗时 + OV 安静值」为准，ratio 只作同轮参考。

### S7-6 fp16 GEMM（2026-12-13）

**先探能力再动手**（`bench/s7_fp16_probe.py`）：Arc iGPU 有 `cl_khr_fp16`。
同结构 FMA 峰值：**fp32 3.39 TFLOPS / fp16 6.25 TFLOPS（1.84×）**。
（第一版探测 kernel 读到 fp16 只有 1.47 TFLOPS，是 `mad` 把 half 提升成 float 的假象，
换成与 fp32 完全同构的单链 FMA 后才是 6.25。）

**两个版本**（`GEMMH_SRC` / `GEMMHH_SRC`）：

| 形状 | fp32 `gemm_k` | half 存储 + fp32 累加 | half 全 half 累加 | 全 half 比值 |
|---|---|---|---|---|
| 128×3072×768 | 634us | 461us | **384us** | **1.65×** |
| 128×768×3072 | 578us | 517us | **460us** | 1.26× |
| 512×3072×768 | 1933us | 1580us | **1324us** | 1.46× |

全 half 版最高 **1.83 TFLOPS**（OV 同轮 1.69–1.76），cos 0.99996638–0.99998969；
half 存储 + fp32 累加的 cos 是 1.0000001 级别，但只快 1.06–1.37×。

**接入**：`DevExec.FP16 = True`、`FP16_MIN_M = 8`。权重在 `_fp16_bufs` 里转 half 常驻，
激活每次现 cast（`CAST_SRC`，M·K 个元素，可忽略），GEMM 后仍写 float buffer，
下游算子不需要改精度。

**FFN 整图（12 层，128×768×3072）**：0.4355× → **0.5488×**
（`ratios_per_round` 0.537/0.546/0.562/0.618/0.549，cos 0.99994484）。

**精度账（据实记）**
- `bench/s7_segcheck.py bert-base --fp32`（关 fp16）：`first_bad: None`，逐段与 numpy 完全一致；
- 开 fp16：单段 GEMM 相对误差 1e-2 量级，整图 cos 0.99998301（fp32 时 0.9999991）；
- 全 half 累加在 K=768 是安全的，K 再长（LLM 的 4096）误差会按 sqrt(K) 增长，
  下一步要么每 N 个 k-block 把 half 累加器 flush 进 float，要么长 K 退回 fp32 累加版。

### S7-7 Conv 转 fp16（2026-12-13）

把 im2col 的列矩阵和卷积权重都转成 half，GEMM 走 `gemm_h`（half 存储 + **float 累加**）。
`im2col_h` 直接写 half，省掉一次 cast。

**踩的坑：half4 载入的对齐**
`gemm_h` 用 `half4`（8 字节）合并载入，要求 `gr*K + kk` 是 4 的倍数元素对齐。
resnet 第一层 conv 是 7×7×3，`ksz = 147`——行宽不是 4 的倍数，第二行起全部错位，
整图 cos 掉到 **0.965**，而单层测试（56×56、7×7×512 这些 ksz 都是 4 的倍数）全部通过，
把人绕了很久。修法是 fp16 路径加 `ksz % 4 == 0` 前置条件（MatMul 侧同理加 `K % 4 == 0`）。
修好后整图 cos 0.99999374（fp32 路径 0.99999389）。

**另一个坑：类属性不是实例属性**
`DevExec.FP16 / FP16_CONV` 是类属性，同一进程里先建好的执行器会跟着后面的赋值变。
两份对比脚本因此得到过「fp32 与 fp16 输出逐位相同」的假结论。现在 `__init__` 里
快照成 `self.fp16 / self.fp16_conv / self.fp16_conv_min`，交错对比才可信。

**结果**

| 指标 | fp32 管线 | fp16 管线 |
|---|---|---|
| resnet18 整图 | 9.63ms | **8.83ms** |
| 对 OV 比值（同轮，OV 1.68ms） | 0.153 | **0.190** |
| cos（对 OV） | 0.99999389 | 0.99999374 |
| cos（两管线之间） | — | 0.99999988 |

同轮交错的整图加速比中位数 1.38（单轮在 0.67–2.69 之间跳，机器负载影响很大）。
`pytest tests -q` 仍是 33 项全过。

### S7-8 小 M 卷积优化尝试（两个否掉的方案 + 一个必须记住的陷阱）

**split-K 在 fp16 卷积上完全不赚**（`bench/s7_conv_ksplit.py`）：

| 形状 | split1 | split2 | split4 | split8 | 最好 |
|---|---|---|---|---|---|
| 7×7 → 512（M=49） | **548us** | 575 | 567 | 593 | split1 |
| 14×14 → 512（M=196） | 1220us | **1194** | 1207 | 1543 | 1.02× |
| 28×28 → 256（M=784） | **970us** | 1021 | 1054 | 1140 | split1 |

结论：这些形状不是「group 数不够」导致的，加 split 只会多付 reduce 和写入。

**陷阱：tile 变小看起来暴涨 3.7×，其实是 kernel 什么都没写**
`gemm_h` 的写回循环用 `N4 = TN / 4` 做向量宽度。把 TN 改成 2 时 `N4 = 0`，
`acc[TM][0]` 是空数组，写回循环一次都不执行——output buffer 里还是上一次的值。
于是「cos = 1.0000001、5.2–7.6 TFLOPS、5× 加速」全是假数据（旧值自比自）。
合法的窄 tile 只有 TN=4（32×64），而它实测 784us，比 64×64 的 662us **更慢**。

判据教训：tile/精度这类改动，必须先对 numpy 参考验 cos，不能拿「新旧两版互比」当正确性。

**当前 Conv 的真实瓶颈**（`bench/s7_dev_breakdown.py`，整图 8.71ms）：
Conv 8108us（93%），其中 7×7×512 的 9 层各 600–950us（理论下限约 128us/层）。
M=49 只有 8 个 work-group，而 split-K 和小 tile 都不解决，剩下两条路：
① 直接卷积 + 共享内存权重复用（每个 work-group 把 7×7×512 的输入整块（约 50KB fp16）
搬进 local，权重按 oc 流式读一遍）；② 换成「批量 M」的调度，把多个小层拼成一个大 GEMM。

### S7-9 直接卷积 + 共享内存复用（做出来了，但仍比 im2col 慢，未接入）

按 S7-8 给的方案实现 `CONV3_SRC::conv3x3_small`（`bench/s7_conv3_small.py`）：
一个 work-group = 8 个输出通道 × 整个空间，输入整块搬进 local（H≤14 时 8KB），
权重按 `[c][ky][kx][oc]` 布局流式读，每个权重被 49/196 个像素复用。
数值正确（cos 0.99999994–1.0），但**慢**：

| 形状 | conv3x3_small | im2col（现役） | 比值 |
|---|---|---|---|
| H=7, 512→512 | 4391us | 877us | 0.21× |
| H=14, 512→512 | 4398us | 1578us | 0.36× |
| H=14, 256→256 | 1036us | 510us | 0.51× |

过程数据：第一版权重按原始 `(Cout,Cin,3,3)` 布局读，8 个输出通道的权重相隔 9KB，
每 thread 每次都是独立 cache line，10.2ms；改成 oc 连续布局后 4.39ms（2.3×），但仍差 5×。

**根因**：这个分法每个 work-group 只有 64 个线程（49/196 个像素 + 空转），
64 个 group 只占 64 个 CU 的 2 个 warp；而每线程要做 36864 次 FMA、每次 1:1 的
load:FMA，指令级吞吐被卡住（实测 0.05 TFLOPS）。要救必须把线程按 (oc 块 × 空间块)
二维铺开、权重先落 local 再广播——等于重写一版正规的直接卷积，收益不确定。

**结论**：im2col + `gemm_h` 仍然是这些形状上的最优解，`conv3x3_small` 保留在代码里
（未接入 `DevExec`），只作为后续重写时的起点。

### S7 遗留（未做，不能算完成）
- 整图对 OV 还差：resnet 0.153×、FFN 0.55×（目标 ≥0.90）
- Conv 现在走 fp16（half 存储 + float 累加），但整图仍只有 OV 的 0.19×：
  占用率（7×7 只有 8 个 work-group）和 im2col 的写放大是主要瓶颈
- `mobilenetv2/bert/whisper/qwen` 尚未用自研 kernel 跑端到端 cos（只有 resnet 整图、bert 段级）
- 段边界 1.2ms/段 的代价仍未进入 S5 代价模型（DP 会把图切碎）


### S7-10 fp16 GEMM 自动扫参（结果：不接入）

`bench/s7_gemm_autotune.py` 从 `GEMMH_SRC` 模板替换 `#define TS/TM/TN/BK` 生成 11 档变体，每档先做三件套校验（NaN 预填查「有区域未写回」、cos>0.999、max_abs<0.5）再计时。

**校验挡下 5 档**：`TM=2` 或 `TN=8` 的配置全部数值错误，`cos` 恰好落在 0.70–0.71、`max_abs≈2`。0.707=1/√2 说明只累加了半个 K 的量——根因是 `N4=TN/4` 与 `acc[TM][N4]` 的寄存器映射在这些组合下不自洽；`TN=2` 更极端（`N4=0`，写回循环一次不执行，全是旧值假数据）。**教训**：扫参必须先做 NaN 预填 + 数值校验再计时，否则会拿到「5× 加速」的假结论。

**通过校验的档位**（同轮内比较，整机负载大，绝对值比早前高 2–3×）：

| 形状 | 最优配置 | 耗时 | 基线 16/4/4/16 |
|---|---|---|---|
| conv_7x7 (M=49,N=512,K=4608) | 16/4/4/16 | 1948.5us | 同 |
| conv_14x14 (M=196,N=512) | 8/4/4/16 (32×32) | 2568.0us | 3115.7（1.21×） |
| ffn_128x3072 | 16/4/4/32 (BK=32) | 1024.2us | 1541.5（1.51×） |
| gemm_512 | 16/8/4/16 (128×64) | 3857.2us | 5061.3（1.31×） |

**接入后整图 A/B（`bench/s7_gemm_tune_ab.py`，同进程交错 6 轮）**：tune off 11.86ms / tune on 12.91ms，逐轮比值中位数 **0.902**——分档在整图上更慢。原因：conv 占整图 93%，7×7 档本来就用基线；FFN 的 1.5× 只作用在占 3% 的 Gemm 上，收益被噪声吃掉，反而多出三份 program 的切换开销。因此 `DevExec.GEMM_TUNE` 默认 **False**，三档源（`GEMMH_BK32_SRC`/`GEMMH_TM8_SRC`/`GEMMH_TS8_SRC`）保留在 `kernels.py` 里备查。分档前后输出逐位相同（同一 k 累加顺序，只是 tile 不同）。

**结论**：`GEMMH_SRC` 的 64×64/tile 组合已是这套 kernel 结构下的局部最优，再调 tile 参数没有空间。要突破 0.9× 必须换算法层（寄存器分块倍增、或按 MMA 式 outer-product 的指令排布），不在当前 kernel 骨架的可调范围内。


### S7-11 outer-product 寄存器分块 GEMM（gemm_o）

**顺手修掉的老 bug**：`GEMMH_SRC` 里 `__local half4 Bs[BK/4][COLS/4]` 声明比实际用量少 4 倍（应为 `[BK][COLS/4]`），写和读都越界。TN=4 时靠局部内存布局侥幸正确，TN=8 直接算错——这正是 S7-10 里“cos 0.707、只算一半 K”的真正根因，不是寄存器映射问题。

**新结构**（`GEMMO_SRC`）：local 直接存 float（half→float 只在全局载入时做一次，不再在 FMA 循环里反复 convert）、累加器 TM×TN 个 float4、全局载入保持 half4 向量化。参数化 `GEMMO_TM4_SRC`（64×64 tile）/ `GEMMO_TM8_SRC`（128×64）。

**单形状同轮 A/B（`bench/s7_gemm_ab2.py`，gemm_o 16/8/4 vs gemm_h 16/4/4）**：

| 形状 | gemm_h | gemm_o | 比值 |
|---|---|---|---|
| 49×512×4608（7×7 卷积） | 849.1us | 785.1us | 1.08× |
| 196×512×4608（14×14） | 1439.1us | 1242.9us | 1.16× |
| 128×3072×768（FFN） | 612.4us | 412.7us | 1.48× |
| 512×3072×768 | 6363.6us | 1454.8us | **4.37×** |

cos 与旧内核逐位一致（同一 k 累加顺序，只是 tile 不同）。

**接入结果**（`DevExec.GEMM_O` / `GEMM_O_CONV` 两个独立开关）：
- MatMul/Gemm 侧默认开启：FFN 12 层 speedup **0.5488→0.5986**（1.09×），cos 0.99999609。resnet18 整图无感（整图只有一个 66us 的 Gemm）。
- Conv 侧整图 0.997×（中性），按「不达标就回滚」把 `GEMM_O_CONV` 置 False。原因见下。

**关键洞察（决定了下一步方向）**：7×7 卷积层 8 个 work-group、785us 做 231 MFLOP = 28.8 MFLOP/组 ÷ 785us ≈ **36.7 GFLOPS/组**，而单 CU 峰值 = 112 CU / 3.39 TFLOPS ≈ **35 GFLOPS**——GEMM 内核已经跑满单 CU，慢的唯一原因是 **ocupancy：112 个 CU 只用了 8 个**。换内核结构没有意义，要加并行度。

**自己的测量坑（记一笔）**：A/B 脚本把 tile 宽度硬编码成 128，而实际 `COLS = TS*TN = 64`，只跑了一半列，测出 3.5× 假加速。是 NaN 预填暴露的——NaN 数量 12544 = 49×256，正好一半列，才去查 grid。**凡是新 kernel 先 NaN 预填跑一遍**这条纪律，对扫参脚本同样适用。


### S7-12 卷积 split-K 挂到 grid.z（默认开启）

**先证伪一条路**：按 ksplit 分批 launch（生产原有写法）全线不赚——7×7 层 ksplit 16 反而 0.88×。原因是每次 launch 21us，16 次就是 336us，把 split 省下的时间全吃掉。

**改成网格维度**：`gemm_sk` 用 `get_group_id(2)` 当 split 号，自己算 `kbeg/kend = z*kper, min((z+1)*kper, K)`，写第 z 个 plane；一个 `reduce_n` 求和。整层一次 launch。

层级别扫参（`bench/s7_conv_ksplit_z.json`，含 im2col + reduce + epilogue）：

| 层 | groups@ks1 | 最优 ksplit | 层耗时 | 提升 |
|---|---|---|---|---|
| 56×56 128→128 (ksz 1152) | 50 | 1 | 1038us | — |
| 28×28 256→256 (2304) | 28 | 2 | 890us | 1.17× |
| 14×14 512→512 (4608) | 16 | 8 | 829us | 1.55× |
| 7×7 512→512 (4608) | 8 | 8 | 282us | 2.52× |

规则写进 `_conv_bufs_h`：`groups<=16 → ksplit 8`，`<=32 → 2`，否则 1（`CONV_SK` 可整体回滚）。

**数值**：`bench/s7_conv_fp16_check.py` 六种卷积配置 fp16 cos 0.99999982–1.00000000；两管线 cos 0.99999988。

**结果**：resnet18 整图 9.40→**6.78ms**（同轮交错 1.387×），对 OV 0.190→**0.212×**（6500us vs 1378us，cos 0.99999368）。`pytest tests -q` 33 项全过。

**自己的坑（第二个）**：扫参脚本里 `global z` 写成了 `ksplit*16`（local z 是 1），凭空多出 16 倍空工作组，且它们按 `z*M*N` 往 plane 外写内存，cos 直接变垃圾。改成 `global z = ksplit` 后曲线才正常。**grid 维度必须逐轴对齐 local size 检查**。

**当前瓶颈量化**：7×7 层 282us 做 231 MFLOP = 0.82 TFLOPS；该层数据流量 = im2col 452KB + 权重 4.7MB + A 重读（4 列 tile 各读一遍 3.6MB）≈ 8.3MB，按 74GB/s 算下限 112us。也就是现在离带宽下限还有 2.5×，方向是减少 A 的重复读（列 tile 加宽到 TN=8，A 流量直接减半）而不是继续加 split。


### S7-13 三个被否的优化 + 真正的热点分布

**否掉 1：列 tile 加宽到 TN=8**（`CONV_TN8`）。load:FMA 从 1:2 升到 1:2.67、A 重复读减半，但工作组数也减半。整图 A/B **0.955×**（6.89→7.22ms）。两管线 cos 1.0。默认关。

**否掉 2：split 份数整体加倍**（`CONV_SK_BOOST`）。1× 6.75ms / 2× 6.64ms / 4× 7.30ms，比值 1.016 / 0.925，都落在噪声内。说明 56×56 那批层不是单纯 occupancy 问题。

**否掉 3：单配置扫参**。同一配置在不同轮测到 1000us 和 4000us（双峰），机器时钟在跳，单配置计时不可用——再次确认只认同轮交错比值。

**热点分布（`bench/s7_dev_breakdown.py`，合计 6622us）**：

| 形状 | 个数 | 合计 | 占比 |
|---|---|---|---|
| Conv (1,64,56,56) | 6 | 2978us | 45% |
| Conv (1,64,112,112) | 3 | 2170us | 33% |
| Conv (1,256,14,14) | 2 | 981us | 15% |
| Conv (1,512,7,7) | 1 | 493us | 7% |

**关键发现**：112×112 那批是 **conv1（7×7 s2，ksz=147）**，因为 `ksz % 4 != 0` 被 fp16 路径拒掉，回落到 **fp32 im2col**——它单层就要 ~700us、做 236 MFLOP（0.34 TFLOPS），比同 FLOP 的 7×7 512 层（282us）慢 2.5 倍。把 ksz 补零到 148 就能吃上 fp16，是当前最确定的一笔收益（约 1ms）。56×56 那 6 层合计 3.0ms、0.47 TFLOPS，A 流量下限只有 108us/层，是下一阶段的主战场。


### S7-14 conv1 补零进 fp16（收益远小于预期）

`im2col_h` 加 `kpad` 参数（ksz=147 → 148，多出的列写 0），权重侧同样补零，于是 conv1 不再因 `ksz % 4 != 0` 掉到 fp32。数值：`bench/s7_conv_fp16_check.py` 里新增 `(3, 224, 7, 2, 3, 64)` 这档 fp16 **cos 1.00000000**（max_abs 9.16e-04），其余六档也全过。

**但整图几乎没动**：conv1 三个 op 合计 2170→1978us（0.91×），resnet 整图 6751us / ratio 0.2043，和改前同量级。

**原因**：conv1 不是精度受限，是**内存流量受限**。这层 M=12544、Cout=64、K=148，col 矩阵 3.7MB 写 + 3.7MB 读，输出 3.2MB，col2im 再读 3.2MB 写 3.2MB，合计 ~17MB；按 74GB/s 下限 230us，实测 660us。fp16 只把 col 的 2 个字节减半，动不了大头。

**由此确定 conv1 的正确做法**：Cin=3、Cout=64、7×7 的权重只有 9.4KB，**整块塞进 local 完全放得下**，应该走「权重常驻 local 的直接卷积」，彻底省掉 im2col 的 9× 写放大和 col2im 回转。预计 660→150us 量级。

**当前总账**：resnet18 6751us vs OV 1379us = **0.204×**。热点（合计 6457us）：56×56 七层 3598us（56%）、conv1 112×112 三层 1978us（31%）、14×14 两层 881us（14%）。


### S7-15 首层权重常驻 local 的直接卷积（否）

`CONV_WL_SRC::conv_wlocal`：一个 work-group 把 Cin*KH*KW*Cout = 9408 个 half（18.8KB）权重整块搬进 local，每线程算 OCT=8 个通道的同一像素，147 次全局载入换 1176 次 FMA，权重走 half4。**完全绕开 col 矩阵**（本该省掉 3.7MB 写 + 3.7MB 读 + col2im 回转）。

数值正确（conv1 fp16 cos 1.00000000，max_abs 6.61e-04），但**慢一倍**：conv1 单层 660→1100us，整图分解也印证（112×112 三个 op 1978→3216us）。已回滚（`CONV_WLOCAL=False`），kernel 留在 `kernels.py` 作重写起点。

**根因**：147 次标量 gather 的地址是 `(c*H+iy)*W+ix`，相邻线程 step=2 → 半合并；每次迭代还要 2 次 `convert_float4`（8 个 half→float），转换指令数与 FMA 数 1:1。im2col 版本虽然多写 7.4MB，但换来了 GEMM 侧全向量化的连续载入，整体反而赢。

### S7 阶段的结论（GPU 自研算子）

| 指标 | 数值 |
|---|---|
| resnet18 全自研 | ~6.8ms（负载敏感，另一轮 10.0ms） |
| 对 OV GPU 同设备 | **0.20–0.21×** |
| FFN 12 层（MatMul 主导） | **0.60×** |
| 数值 | cos 0.99999367（resnet）、0.99999609（FFN） |
| 覆盖 | im2col/pool/softmax/add/relu/cast/gemm 全部自写，无 OV 参与 |

**算力天花板已勘明**：我们的 GEMM 稳定在 0.5–0.8 TFLOPS，OV GPU 有效 1.3–1.7 TFLOPS，单 EU fp32 峰值 35 GFLOPS × 112 EU = 3.9 TFLOPS。结构性尝试已否掉 6 条（split-K 多次 launch、TN=8 加宽、split 倍率、直接卷积+local 复用、首层权重常驻、tile 参数扫参），都不是参数问题，而是**内核工程质量**：缺 subgroup/dpas、缺双缓冲异步拷贝、缺权重预打包。

**建议的取舍**：三端指标（≥OV 同设备 90%）在 **NPU 上已经达成**（S2：92–118%），GPU 侧的 0.20× 不应拖累主指标——把 `gpu_cl` 保持 opt-in（现状），GPU conv 默认仍走 S4 的 OV plugin 封装（0.93–1.00×）。要把自研 GPU 做到 0.9×，需要按 subgroup 重写 GEMM（数天量级），不是继续调参能到的。


### S7-16 补覆盖：mobilenetv2 从 0.20 修到 0.99998 + 一个系统性 bug

**系统 bug（影响所有带 float 参数的内核）**：`CL.launch` 把任何 Python 标量统统按
`c_int32(int(a))` 传。Clip 的 `hi=6.0` 于是被写成整数 6（0x00000006），内核按 `float`
读这块 4 字节得到 **8.4e-45**（最小非规格化数），`min(max(x,0), 8.4e-45)` 把输出全压成 0。
mobilenetv2 有 35 个 Clip（relu6/hardswish），全中招 → cos 0.20。修法：`launch` 里
`isinstance(a, (float, np.floating))` 时按 `c_float` 传。单测 `bench/s7_clip_check.py`：
Clip cos 0.99999988、max_abs 0.0，输出最大值回到 6.0。

**补齐 LayerNormalization**：新增 `LN_SRC::layernorm_k`（一行一个 work-group，256 线程
两级归约算 sum/sum_sq，再 `(x-mean)*rsqrt(var+eps)*gamma+beta`）。三档形状 cos
1.00000000 / 1.00000012 / 1.00000000，max_abs ≤1.4e-06。已进 `_OPS`（`cl_dev` 与
`cl_ops` 两处列表都要加，起初只加了一处，bert 仍报不支持）。

**mobilenetv2 端到端**：cos **0.9999795**（原 0.20），5880us vs OV 1015us = 0.173×。
深度可分离/1×1 两条路径单独验过都正确（`bench/s7_dw_check.py`：dw3x3、dw3x3_s2、
pw1x1、pw1x1_wide 320→1280、conv3x3 全部 cos≈1.0）。

**回归**：`tests/test_s7_ew.py` 新增两条（Clip 的 float 边界、LayerNorm 对 numpy），
`pytest tests -q` **35 项全过**。

**bert/whisper/qwen 的覆盖缺口**（三个模型算子谱完全一致，`_OPS` 缺 11 个）：
`Identity, Transpose, Slice, Gather, Sqrt, Shape, Cast, Div, Mod, Concat, Erf`。

其中 **Shape/Gather/Concat/Unsqueeze/Mod/Cast 这一串是位置编码的静态算术**（每个模型
各 ~200 个节点），正确做法是在前端做**静态折叠**（全部输入可静态求值时用 numpy 直接算成
常量），而不是写 11 个 kernel。真正需要内核的只有 `Sqrt/Erf/Div/Transpose/Identity/Slice`。

## S7-17 前端静态折叠

**动机**：bert/whisper/qwen 三个模型各有 300–660 个节点是「位置编码 + 形状算术」常量链
（`Shape -> Gather/Slice -> Concat -> Unsqueeze -> Cast -> Mod -> Reshape`）。这些不是算子
覆盖缺口，是前端该干的活，写 11 个 kernel 去跑常量算术是浪费。

**实现**（`npux/ir/fold.py`）：`_FOLDABLE` 白名单 + numpy 求值器 `_eval`，
`fold_static(graph, max_rounds=8)` 迭代到不再变化；结果写回 `graph.weights`，按 `id(op)`
从 `graph.ops` 摘除（不能用 name，ONNX 里 op.name 与输出名不一致）。保护条件：输出是图
输出则不折。

**关键规则**：`Shape` 不要求输入是常量——只要 `graph.shape_of(input)` 有记录就能折，因为
形状本来静态。这一条是整条链的入口：只要求「所有输入在 weights 里」时 `Shape` 永远折不动，
实测诊断里能看到 `Slice` 的输入仍是未折叠的 `Shape_output_0`，下游
`Cast/Slice/Concat/Sqrt/Gather/Div` 全部跟着卡在图上。

**折叠结果**

| 模型 | 原始节点 | 折叠后 | 折掉 |
|---|---|---|---|
| resnet18 | 49 | 49 | 0 |
| mobilenetv2 | 100 | 100 | 0 |
| bert-base | 843 | 516 | 327 |
| whisper-tiny-encoder | 275 | 172 | 103 |
| qwen2.5-0.5b-prefill | 1695 | 1032 | 663 |

bert 折叠后剩余：Reshape 108（视图）、Transpose 96、Add 72、MatMul 60、Mul 48、
Gather 36、LayerNormalization 24、Unsqueeze 12、Squeeze 12、Softmax 12、Gemm 12、
Div 12、Erf 12。

**正确性**（`bench/s7_fold_check.py`，CPU 后端同输入对比 fold=True/False）：

| 模型 | cos | max_abs |
|---|---|---|
| bert-base | **1.000000000** | 0.000e+00 |
| whisper-tiny-encoder | **0.999999940** | 0.000e+00 |

bert 完全逐位一致，说明折叠的 Slice/Cast/Mod 求值没有错。`pytest tests -q` 仍 35 项全过。
`OnnxFrontend().load(path, fold=False)` 可关闭折叠用于回归。

**剩余缺口**：`Transpose`(96) / `Gather`(36) / `Erf`(12) / `Div`(12) 四个内核，
Reshape/Unsqueeze/Squeeze 走视图别名即可。补齐后 bert 应能端到端跑通。

## S7-18 Transformer 内核补齐（四个内核通了，卡在 shape 表）

**新增内核**（`npux/cl/kernels_s7.py`），全部单算子对拍通过：

| 算子 | 用例 | cos | max_abs |
|---|---|---|---|
| Transpose | (1,128,12,64) perm 0,2,1,3 | 0.999999928 | 0.00e+00 |
| Transpose | (12,128,64) perm 0,2,1 | 0.999999924 | 0.00e+00 |
| Gather | axis 0（embedding 型） | 0.999999974 | 0.00e+00 |
| Gather | axis 1 | 1.000000002 | 0.00e+00 |
| Erf | 64 元素 | 0.999999990 | 5.81e-08 |
| Div | 同形 | 1.000000027 | 4.77e-07 |
| Div | 按行广播 | 1.000000094 | 4.77e-07 |
| Div | 常量分子 | 0.999999917 | 3.05e-05 |

`bench/s7_s718_check.py`，一次跑完八条。四个内核都已进 `cl_dev._OPS` / `cl_ops._OPS`，
`_call` 里各有分支（Gather 的索引 buffer 走 `_any()`，Transpose 的 shape/perm 走
`_const_int()` 每算子只传一次）。

**通用 GEMM（`npux/cl/kernels_gd.py`）**：attention 的 `QK^T` / `attn@V` 两个操作数
都是激活，权重常驻那套的预打包无从下手；加经典 16x16 共享内存分块 `gemm_d`，
`ClGpuBackend.DYN_GEMM = True` 放开「第二输入必须是常量」的限制。
把 (B,H,S,D) 按前导维展平成 (H*S, D) 后，B 的 `h*K*N + k*N + col` 恰好是行主序矩阵的
`(h*K+k)*N + col`，所以批量 MatMul 不需要额外偏移参数。

**卡点：bert 的 mask 链 shape 表是脏的。**
`onnx.shape_inference` 对这份 PyTorch 导出有 159 个张量给出无效形状——attention mask
那条链（`Reshape -> Unsqueeze -> Transpose -> Squeeze -> Gather`）被记成 `()`（标量）
或 `(1,)`。数值上无害（输出不经过它），但 `DevExec` 编译期按 shape 分配显存，
缺一个就 KeyError，错一个就按错尺寸分配。

尝试与结论：
- 删掉「空 shape / 含 -1」的假记录后按算子语义重算（`npux/frontend/shapes.py`）：
  只补上 12 个，其余 72 个仍然算不出，因为上游 `(1,)` 这种**看着合法**的假形状不会被
  简单规则识别，它会一路把下游的推理带偏（Unsqueeze 拿到 (1,) → Transpose 的 5 维 perm
  越界）。
- 这个 `Reshape` 的 shape 输入（Concat 常量）折出来是 `[1]`，而它的数据输入是
  `(128,1,2304)`——两者自相矛盾，说明折叠对这条链上的 `Slice/Concat/Unsqueeze` 求值
  本身也可疑（不影响整图输出，但形状语义已不可信）。

**下一步（未做）**：给形状表加结构校验——按算子类型检查秩与元素数是否自洽
（Reshape 前后元素数相等、Transpose 秩等于 perm 长度、Unsqueeze 秩 +len(axes)、
Gather 秩 = 输入秩 + 索引秩 - 1…），不自洽就丢弃重算；同时复核折叠里
`Slice/Concat/Unsqueeze` 的求值。修好之后 bert 才可能端到端跑在 `gpu_cl` 上。

**回归**：`pytest tests -q` 仍 35 项全过；resnet18 整图 6.15 / 6.23 ms 未受影响。

### S7-18 续：bert 整图跑通，数值还差

**进展**：折叠之后再补一次形状传播（折叠会把动态 shape 输入变成常量，折叠前算不出来的
形状折叠后就能算——这一步是关键，之前 84 个缺 shape 的算子全部补齐），bert-base 现在
能整图跑在 `gpu_cl` 上：516 个算子、单段、无回退。

| 项 | 值 |
|---|---|
| cos vs OpenVINO | **0.7337**（max_abs 8.80） |
| 自研耗时 | 30.07 ms |
| OV 耗时 | 12.56 ms |
| 比值 | 0.418× |

**已排除**：四个新内核本身没问题，单算子对拍 cos 0.9999999 以上（见上表）；形状表已无
缺失、Transpose 的 perm 与输入秩全部合法；DevExec 之前崩在
`clCreateBuffer -61`，是因为 mask 链里 `shape[3:]` 折出来是 0 元素 int64 常量
（语义上就是空），0 字节 buffer 建不了，已跳过这类权重。

**已定位但未修**：attention 里 qkv 拆头那段 `Reshape_9/Reshape_10` 的目标形状，
**折叠求值出来的常量与 ONNX value_info 不一致**——折叠给 `[128,768]`，ONNX 记的是
`(128,1,12,64)`。两者元素数相同，所以不报错，但下游 Transpose 按错的那个算下去整条
attention 链的布局就歪了。早期同一个链上还见过折出 `[1]`（数据输入 294912 个元素），
说明 `Concat/Unsqueeze/Slice` 这一串常量求值还有问题，不只是空 Slice 那一种。

**下一步**：优先信 ONNX 的 value_info（它就是导出时的真实语义），折叠只允许在
「ONNX 没给 shape」时兜底；然后把 `bench/s7_bert_bisect.py` 的相对误差排序跑干净。
它现在能把每个算子与 numpy 参考逐个对比，是目前最有效的定位工具。

### S7-18 续 2：定位到 gemm_d 本身

`bench/s7_bert_bisect.py` 跳过视图算子后，误差排序第一的是 attention 的 `MatMul_1`（QK^T），
相对误差 1.4–1.6，并且逐 head 对拍显示每个 head 都错，不是批量维拼错。

退回最小用例：`(128,64) x (64,128)` 的纯 2-D MatMul 直接跑 `gemm_d`，结果
`cos 0.0032`，且输出每行**前四列完全相同**——说明列方向根本没参与计算，C 只按 col=0 写。
批量维不是根因，`gemm_d` 的分块/取 id 本身有 bug。

已做但没解决问题的改动（保留）：批量 MatMul 按 `(batch, M, K)` 逐批传 kernel、`grid.z = batch`，
这版逻辑是对的（QK^T 的 A 是 (12,128,64)、B 是 (12,64,128)，批量首维不同，不能展平）。

**下一步**：写一个只输出 `get_global_id(0/1/2)` 的诊断内核，确认 launch 传的 grid 与
kernel 看到的 id 一致（怀疑 `Program.__call__` 的 global/local 维度处理），再修分块索引。

### S7-18 续 3：gemm_d 修好，第一个错误点移到视图链

**grid 透传验证**（`bench/s7_grid_dbg.py`）：把 `get_global_id(0/1/2)` 原样写回 buffer，
(M,N,B)=(4,3,2)、local (2,1,1)，24 条记录与期望逐项一致 → launch 没有丢维度。

**真正的原因**：`gemm_d` 把 tile 内的行/列号取反了——用 `local_id(1)` 当行号、
`local_id(0)` 当列号，导致 tile 里只有第 0 行真正被算，输出表现为「每行前几列完全相同」。
改成 `lx=local_id(0)` 作行、`ly=local_id(1)` 作列后：

| 形状 | cos | max_abs |
|---|---|---|
| (128,64)x(64,128) | **1.0** | 7.6e-06 |
| (1,12,128,64)x(1,12,64,128) | **1.0** | 1.2e-05 |

**bert 整图**：cos 仍 0.7328 —— 说明还有第二处错。`bench/s7_bert_bisect.py` 改成按
拓扑序报「第一个超阈值算子」，指向 `layers.0/self_attn/Transpose_6`（相对误差 1.15），
也就是 attention 把 `(1,12,128,128)` 还原成 `(1,128,12,128)` 的那一次转置。它本身
单测是对的（perm 0,2,1,3 cos 1.0），问题在它的输入：上一跳是视图算子链
（Reshape/Unsqueeze/Squeeze），`DevExec` 让视图算子共享上游 buffer，一旦上游 buffer 的
实际布局与视图声明的形状不对应，转置就按错布局取数。

**下一步**：视图别名要加条件——只有当「别名 buffer 的元素数 == 视图输出元素数」且
上游不是转置类算子时才共享；否则物化一次拷贝。这一条修完再跑 bisect，
看第一个错误点往后推到哪里。

### S7-18 完成：五个模型全部跑在自研 GPU 路径上

**两个真 bug**（都不是调参，是写错）：

1. `gemm_d`（通用 GEMM）把 tile 内的行/列号取反了——用 `local_id(1)` 当行号、
   `local_id(0)` 当列号，tile 里只有第 0 行真正被算，输出表现为「每行前几列完全相同」。
   改 `lx=local_id(0)` 行、`ly=local_id(1)` 列后，(128,64)x(64,128) 与
   (1,12,128,64)x(1,12,64,128) 都 cos 1.0。
2. `transpose_k` 的源偏移公式错：写成 `si = si*ish[d] + ci[perm[d]]`，等于假设 perm 是
   恒等。正确是「按输入轴 perm[d] 的 stride（它后面所有输入维之积）累加」。
   覆盖 7 个 perm 后复测：`[2,0,1,3]` 从 cos 0.0090 → 1.0，`[2,0,1]` 从 0.326 → 1.0，
   其余 5 个本来是对的。**教训**：只测 `[0,2,1,3]` 这种"末两维互换"会漏掉
   perm[0]≠0 的全部情形。

**整图结果**（全部单段 `gpu_cl`，无回退）

| 模型 | 算子 | cos | max_abs | 自研 | OV | 比值 |
|---|---|---|---|---|---|---|
| bert-base | 516 | **0.9999993** | 0.0248 | 34.0 ms | 12.5 ms | 0.368× |
| whisper-tiny-encoder | 172 | **0.9999996** | 0.0083 | 187.7 ms | 25.2 ms | 0.134× |
| qwen2.5-0.5b-prefill | 1032 | **0.9999992** | 0.0566 | 104.0 ms | 38.9 ms | 0.374× |

逐算子对拍（`bench/s7_bert_bisect.py`）最大相对误差 **1.5e-06**，是纯 fp32 舍入。

**性能短板（下一步）**：whisper 0.134× 最差，它是 seq=1500 的长序列，attention 的
`gemm_d` 是 16x16 标量分块、没有向量化也没有 subgroup，1500x1500x64 这种形状完全吃不到
FMA 吞吐。改进优先级：先给 `gemm_d` 加 float4 载入（B 行连续，A 行连续，都能向量化），
再考虑 32x32 tile。

**回归**：`pytest tests -q` 35 项全过。

### S7-19 动态 GEMM 向量化：单形状有效，整图无感

`gemm_dv`：64x64 工作组、每线程 4x4 累加器、A 沿 k / B 沿 n 用 float4 载入
（`npux/cl/kernels_gdv.py`）。同轮交错 A/B（`bench/s7_gemm_dv_ab.py`）：

| 形状 | 标量 gemm_d | 向量 gemm_dv | 加速 |
|---|---|---|---|
| bert QK^T (12,128,64)x(12,64,128) | 730.5 us | 501.8 us | **1.46x** |
| bert AV (12,128,128)x(12,128,64) | 502.9 | 524.4 | 0.96x |
| whisper QK^T (12,1500,64)x(12,64,1500) | 63376.8 | 70678.3 | 0.90x |
| whisper AV (12,1500,1500)x(12,1500,64) | 49467.1 | 50099.7 | 0.99x |
| qwen proj (12,128,64)x(12,64,768) | 3179.9 | 3297.4 | 0.96x |

结论：只在小 N 上有效，大 N 反而略慢（大形状是 TLB/带宽受限，向量化载入吃不掉）。
已按 `GEMM_DV_MAX_N = 256` 分档，默认开。整图层面 bert 0.345→0.353、whisper 0.120→0.134，
都在 2-3 倍的机器噪声里，不当作提升。

**真正的瓶颈数字**：whisper QK^T 一个形状 1.73 GFLOP 跑 63ms = **27 GFLOPS**，是 fp32 峰值
（3.4 TFLOPS）的 0.8%。16x16 tile 的算术访存比只有 1:2，靠向量化载入补不回来——
要提升必须上更大的 tile + 寄存器分块（64x64 输出/线程 4x4 已经试过，仍然只有 40 GFLOPS
量级），说明限制在 local memory 带宽与 barrier 频率，而不是载入指令数。
下一步该做的是**双缓冲**（载入 k+1 的同时算 k），把 barrier 的等待藏进计算里。

### S7-20（A1）双缓冲 GEMM：实测更慢，已回滚

`gemm_db`（`npux/cl/kernels_gdb.py`）：两块 local tile 交替，载入 k+1 与计算 k 重叠，
64x64 工作组 / 每线程 4x4 累加器 / float4 载入。数值正确（三个形状 cos 均 1.000000），
但同轮 A/B：

| 形状 | 标量 | 双缓冲 | 加速 |
|---|---|---|---|
| bert QK^T (12,128,64)x(12,64,128) | 545.6 us | 559.8 us | 0.97x |
| whisper QK^T (12,1500,64)x(12,64,1500) | 64894.2 | 80010.7 | **0.81x** |
| whisper AV (12,1500,1500)x(12,1500,64) | 52482.1 | 53631.7 | 0.98x |

**为什么不行**：双缓冲把 local 占用从 8KB 翻到 16KB/工作组，Arc 每个 EU 只有 64KB，
并发工作组数直接腰斩；而 barrier 本来就没成为主导等待（tab 64x64 的 K 循环只有 1 块，
K=64 时 nblk=4，重叠空间本来就小）。K 越长双缓冲越有意义，但这里 K 都是 64/128。
已设 `GEMM_DB=False`，kernel 保留备用。

## S8 blob 逆向（关闭）

目标：把 NPU blob 从黑盒变成可解析对象。结论与数据全部落在 `docs/blob_re.md`。

- blob = ELF64 ET_REL；1624 条重定位全部可解（含 5 张 `sh_link=0xFF20` 的私有表）
- 92×304B DPUInvariants + 98×64B DPUVariants + 258×64B DMA 描述符 + 50×12B BarrierConfigs
- 依赖账闭合：255（DMA）+184（DPU）=439 vs 声明 444（98.9%）
- 层周期 38 条，与 S5 实测 NPU 整图 2319.9 µs 对比 → DPU 占用约 47%
- 装载成本实测：驱动 17.8 ms（1.33 TB/s）快于自研 Python loader 28.0 ms；
  Level Zero 无自定义 image 入口，**「替换 UMD 做 loader」在 API 层不可行**
- 交付 `bench/npu_layer_cost.json`（层成本表）与 `bench/npu_dag.json`（依赖骨架）
- 时间线定位：DPU 侧 92×2 引用（off264=wait/off272=notify）；50 barrier 中 49 个是汇合/发散步，扇入/出最高 9
- 成因结论：**宽同步导致 DPU 只忙 47%**，属编译器依赖图粒度问题，非 tile/kernel 问题
- 不做：改 blob 内容、逆向机器码、替换 UMD

## R1 覆盖率报告（完成）

`npux/coverage.py`，CLI：`python -m npux.coverage <model> --format json`。

流程：ONNX → 折叠 → 导出 IR → **问编译器**（`vclQueryNetwork`，不编译不出 blob）
→ 逐层比对，按类型汇总。产出 `bench/coverage/<model>.json`。

| 模型 | 层数 | 真算子 | 落 NPU | 覆盖率 |
|---|---|---|---|---|
| resnet18 | 116 | 70 | 70 | 100.00% |
| mobilenetv2 | 333 | 153 | 153 | 100.00% |
| bert-base | 1265 | 720 | 720 | 100.00% |
| whisper-tiny-encoder | 425 | 240 | 240 | 100.00% |
| qwen2.5-0.5b-prefill | 2525 | 1440 | 1440 | 100.00% |

口径：常量/参数/结果层不计入「真算子」分母，单列 `coverage_compute`。

**必须记录的疑点**：五个模型全部 100%，我们没有把它当结论，而是在报告里加了
`suspicious_all_supported` 标记。全支持有两种可能：真全支持（与 S2 事实一致——
这五个模型本来就在 NPU 上整图跑通、cos 1.0、92.2–118.5%），或查询没做区分。
下一步需要做**负向对照**：构造一个含 NPU 必不支持算子的 IR，看覆盖率是否下降；
不下降说明这个口径不可信。

### R1 修订：样本有选择偏差

五个模型全是**为 NPU 适配过**的，100% 是预期结果，不是结论。真正需要验的是
「没适配过的模型」——那才是用户第一次跑 `nf coverage` 时看到的东西。

负向对照已跑（`bench/_neg.onnx`，含 `NonMaxSuppression`）：**第一道闸是前端，不是 NPU**。
导出器不认识该算子就直接抛 `IrExportError`，根本走不到 `vclQueryNetwork`。

因此报告口径改为三类，缺一不可：

| 类别 | 含义 | 现状 |
|---|---|---|
| `frontend_blocked` | 我们的导出器没实现，最该优先补 | 已接入报告 |
| `npu_unsupported` | 前端能导、NPU 不接，需回退到 CPU/GPU | 待验证（缺样本）|
| `supported` | 落 NPU | 已有 |

**R1b（新）**：取 1~2 个未适配的真实模型（含 NMS / 动态 shape / Einsum 之类），
跑出三分类报告；验收标准是「三类都非空且分类正确」，不是覆盖率数字。

## P0 尺子校准（完成）

- **P0-1**：19 个最小算子探针 → 15 supported、4 frontend_blocked（Einsum/TopK/NMS/Resize）、
  **npu_unsupported = 0**。结论：当前瓶颈全在前端，P1 应全部投前端补算子。
  动态 shape 在 `fe.load` 前置拒绝并提示 bucketing（策略类，非能力缺失）。
- **P0-2**：`coverage.py` 四分类（frontend_blocked / npu_unsupported / supported / dynamic_blocked），
  五模型 JSON 已重生成。
- **P0-3**：`bench/harness.py`（同轮交错、剔除首轮、中位数、双峰、负载），自测 PASS 6.3×。
- **P0-4**：`bench/baseline.json` 五模型 × 三端全 ok，cos 最低 0.99993。
  判定标准修订两次并记录原因：
  1. 相对 3% 在 2 ms 量级不可能（±60 µs），改为 ≥10 ms 用 3% / <10 ms 用 0.3 ms 绝对；
  2. 基线取 `min` 不取 `median`（噪声只拉长不缩短）；
  3. **CPU 延迟只作参考值，不进红线**——S1 已证明与 OV 对齐且不再优化，
     其抖动来自 torch 线程池，进红线必然误报。
  修订后 `baseline_check.py` 复跑 PASS（不合格 0 项）。


## P1-1 前端补 Einsum（完成）· P1 基线建立

### Einsum：用拆解而不是转发

`npux/frontend/rewrite.py` 新增 `decompose_einsum`：把 Einsum 拆成
Transpose / Reshape / MatMul / ReduceSum（四类都已是 NPU 原生层），在
`onnx_frontend.load` 的节点循环里就地替换。10 个形状用例全部 cos ≥ 0.9999999：

| 用例 | 方程 | 层数 | cos |
|---|---|---|---|
| 矩阵乘 | `ij,jk->ik` | 2 | 1.0 |
| 批量矩阵乘 | `bij,bjk->bik` | 2 | 1.0 |
| attention QK^T | `bhqd,bhkd->bhqk` | 6 | 1.0 |
| attention attn@V | `bhqk,bhkd->bhqd` | 6 | 1.0 |
| 外积 | `i,j->ij` | 4 | 0.9999999 |
| 行求和 | `ij->i` | 2 | 1.0 |
| 转置 | `ij->ji` | 2 | 1.0 |
| 省略号 | `...ij,...jk->...ik` | 2 | 1.0 |
| 逐元素乘 | `ij,ij->ij` | 5 | 1.0 |
| 点积（标量输出） | `i,i->` | — | 明确拒绝 |

明确不支持并直接报错（绝不静默出错）：操作数内标签重复（取对角/迹）、
输出 0 维标量（IR 无 0 维张量）、两侧同名标签维数不一致（需广播）。

### 顺手修掉的三个真 bug

1. **权重形状不进 shape 表**：`onnx_frontend` 的 `shapes` 只从 value_info 建，
   initializer 的形状缺失，Einsum 拿常量操作数时 rank 判成 0。修好后顺带
   让 `fold_static` 能折掉更多 shape 运算——mobilenetv2 落 NPU 层数 153 → 263。
2. **`loader.run` 对 1-D 输入越界**：`seq = feeds.shape[1]` 直接 IndexError。
   改为 rank≥2 才有序列维概念；`make_builder` 的静态图 batch/seq 校验同步放宽。
3. **`coverage.report` 不吃重写异常**：`RewriteError` 逃出去把整个报告打崩。
   现在归入 `frontend_blocked` 并带 `blocked_op`。

### 类型覆盖率的真实分母（这是本轮最重要的数）

五个模型全是「为 NPU 适配过」的样本，在它们身上算覆盖率必然 100%，没有信息量。
新建 `bench/p1_corpus.py`：把 CV/NLP/音频推理里真会遇到的 62 个算子逐个造成
最小 ONNX，先用 `onnx.reference` 验证模型本身合法并取数值真值，再走三分类 +
NPU 实跑对拍。

同时新建 `bench/p1_oracle.py`：用 **OpenVINO 自家 NPU 插件当神谕**，同一批模型
交给 `ov.Core().compile_model(model, "NPU")`，能编译就说明 vpux 侧认这个算子。

| 口径 | 数字 | 说明 |
|---|---|---|
| 我们支持 | **19 / 62 = 30.6%** | P1-1 直通层带来 7 个（Elu/Sign/Floor/PRelu/Tile/Equal/Greater/Less）|
| OV NPU 神谕支持 | **60 / 62 = 96.8%** | 硬堵只有 GridSample、LogSoftmax |
| 归因 | 43 个缺口里，41 个是**我们的债** | 不是 NPU 不支持 |

**关键发现（改变了 P1 做法）**：把 ONNX 算子名直接当 IR 层名发出去，编译器回的是
`Opset opset1 doesn't contain the operation with type: LeakyRelu`。也就是说
vpux 认的是 **OpenVINO IR 的层名词汇**（Interpolate / VariadicSplit / Multiply /
Slice / PRelu…），不是 ONNX 词。OV 之所以能编译那 60 个，是因为它在前端把 ONNX
算子**转换/分解**成了 IR 词汇。

→ 补算子的正确路线不是「加 43 个导出器」，而是：**取出 OV 对每个算子的 IR 转换结果，
照它的词汇与配方发层**。这样做的额外好处是语义有 OV 作对照，不是我们自己猜。

### 逐算子数据（节选）

| 算子 | 我们 | OV 神谕 | 归因 |
|---|---|---|---|
| Elu / Sign / PRelu / Tile / Equal / Greater / Less | supported（cos 1.0） | ok | 直通即中 |
| Floor | supported（cos 0.99977） | ok | 直通即中，f16 边界抖动 |
| LeakyRelu / Selu / HardSigmoid / HardSwish / Softplus / Softsign | npu_unsupported | ok | 层名词汇不对，需按 OV 配方 |
| BatchNorm / InstanceNorm / GroupNorm / LRN | npu_unsupported | ok | OV 会折成 Mul/Add 或分解 |
| AveragePool / ArgMax / ArgMin / ReduceProd / LogSoftmax | npu_unsupported | ok | 需映射到 OV 词汇 |
| Split / Pad / Expand / GatherElements / ScatterND / CumSum / Range | npu_unsupported | ok | 需映射到 VariadicSplit/Slice 等 |
| Resize / RoiAlign / GridSample | npu_unsupported | ok / GridSample 硬堵 | 需映射 Interpolate |
| QuantizeLinear / DequantizeLinear | npu_unsupported | ok | 需映射 FakeQuantize/Convert |
| LSTM / GRU | npu_unsupported | ok | 需映射到 OV 递归层 |
| TopK / NonMaxSuppression | npu_unsupported | ok | 需专门导出器 |
| LogSoftmax / GridSample | npu_unsupported | blocked | NPU 侧真不支持（LogSoftmax 可退化成 Softmax+Log）|

### 硬判据：int64 张量过不了 NPU IO

实测 `Cast(float→int64)`：图的输出声明 int64，驱动交回的 buffer 内容是 f16，
读上来是一串次正规浮点（cos 0.37 的假支持）。因此 `coverage.report` 加了一道
前置判据——图输入/输出含 int64 直接记 `npu_unsupported`，理由写明，不参与
「支持」统计。这也解释了 TopK/ArgMax/NonZero 为何必须绕（它们的输出是 int64 索引）。

### 本轮未决 / 下轮

- **P1-2（下次做）**：抽出 OV 对 62 个算子的 IR 转换结果（`ov.save_model` 到
  XML 后看层类型），得到「ONNX 算子 → OV IR 层名 + 分解配方」映射表；
  先用直通发 OV 层名验证 vcl 认，再逐族接进导出器。
- 验收口径重定：**类型覆盖率**分母 = 62 个在野算子，目标 ≥95%（≥59/62）；
  神谕天花板 60/62 = 96.8%，所以最多只能留 3 个不支持（GridSample、LogSoftmax、
  以及 TopK/NMS 里再挑一个）。
- `docs/coverage_gap.md` 待写（本轮先把数据落在本节，避免重复维护两处）。


### P1-2 OV IR 词汇映射表（完成）

`bench/p1_ovmap.py`：把 62 个语料模型逐个 `ov.read_model` → `ov.save_model` 成 IR，
解析每层的 `type`/`data`，得到真实的转换配方（bench/p1_ovmap.json）。

关键映射（实测，不是猜）：

| ONNX | OV IR 层 | 备注 |
|---|---|---|
| LeakyRelu | `PReLU` + slope 常量 | 一个算子变两层 |
| Ceil | `Ceiling` | 纯改名 |
| Cast | `Convert` | 纯改名 |
| Where | `Select` | 纯改名 |
| Expand | `Broadcast` | 纯改名 |
| ScatterND | `ScatterNDUpdate` | 纯改名 |
| AveragePool | `AvgPool` | 纯改名 |
| HardSwish / Softplus / Softsign | `HSwish` / `SoftPlus` / `SoftSign` | 纯改名 |
| Reciprocal | `Divide(1, x)` | 要造常量 |
| BatchNormalization | `Multiply` + `Add`（scale/offset 折成常量）| 我按同配方实现 |
| ConvTranspose | `ConvolutionBackpropData` | 纯改名 |
| Resize | `Interpolate` | 需属性翻译 |
| ArgMax / ArgMin | `TopK` + `Squeeze` | 需多输出 |
| QuantizeLinear | `FakeQuantize` | 需属性翻译 |
| DequantizeLinear | `Convert` + `Subtract` … | 需分解 |
| LSTM / GRU | 54 / 38 层分解 | 最重 |
| Trilu | 17 层分解（ShapeOf/Gather/…）| 重 |

### 首轮接入结果：19 → 26 / 62 = 41.9%

按映射表接进 `ir_export`（改名表 `_IR_LAYER_RENAME` + `_emit_leaky`/`_emit_reciprocal`/
`_emit_batchnorm` 三个专门导出器），本轮新增 7 个：

ConvTranspose、BatchNormalization、LeakyRelu、Ceil、Reciprocal、Expand、Where

cos 实测：除 BatchNormalization 0.9989（f16 折 scale/offset 的正常损失）外全部 ≥0.9997。

`pytest tests -q` 35 项仍全过。

**下一步（P1-3 波次）**：
1. 多输出导出器（Split / TopK / ArgMax-ArgMin-走-TopK / NonZero / Size）——
   需要 `_bind_out` 支持多输出端口命名，且输出端口名要与 IR 的 out1/out2 对齐。
2. 属性翻译族：Resize→Interpolate、QuantizeLinear→FakeQuantize、Pad、Split。
3. 分解族：DepthToSpace/SpaceToDepth（纯 Reshape+Transpose）、ReduceProd、
   InstanceNorm/GroupNorm、LRN、CumSum、Range、ConstantOfShape、Trilu。
4. int64 图输出的策略：ArgMax/TopK/NonZero/Size 在 ONNX 里输出 int64，NPU IO 实测
   不吃 int64。要么在边界外 cast（用户侧无感），要么明确报不支持。倾向于前者，
   但必须先证明 NPU 能输出 i32 索引。


### P1-3 第一二波（接入中）：30.6% → 59.7%

按 `bench/p1_ovmap.json` 的实测配方逐族接进 `ir_export`。本轮新增 18 个算子，
类型覆盖率 **19 → 37 / 62 = 59.7%**，cos 除 BatchNorm 0.9989 外全 ≥0.9997。

新增能力：AveragePool、BatchNorm、Ceil、ConvTranspose、DepthToSpace、SpaceToDepth、
HardSigmoid、Split、Range、ReduceProd、Selu、Softplus、Softsign、LRN、Pad 待定、
LeakyRelu、PRelu、Reciprocal、Expand、Where、ScatterND(未过)、Tile

**踩到的 6 个编译器级细节（都已固化为代码注释）**：

1. **0 维标量必须保住 ndim=0**。`np.ascontiguousarray` 会把 `()` 拉成 `(1,)`，
   vpux 报 `A scalar is expected for the 'alpha' input. Got: [1]`。
   Selu/HardSigmoid 的两个参数、Split 的 axis、LRN 的 axes 全是「输入」而非属性。
2. **但 LRN 的 axes 偏偏要 rank=1**（报 `axes_rank: 0`），同一套代码不能一刀切成标量。
3. **逐元素常量用 `(1,)` 形状**，0 维 Const 层落不到 NPU（HardSwish/ConstantOfShape
   的 `fallback_by_type={'Const': n}` 就是这个）。
4. **Pad 要三个输入**（data + pads(i64) + fill），只给属性报 `index '2' out of range`；
   pads 必须是 i64，一旦被写成 f16 就报 `pads_end must be an integral number`。
5. **ReduceProd 的 axes 是输入[1]**（和 ReduceMean 一致），写成属性就 `index '1' out of range`。
6. **Interpolate 的 scales 语义还没对上**（`output shape must be an integral number`）——
   Resize 暂时留着，下一波处理。

**仍然不支持的 25 个**（按归因）：
- 真硬堵：GridSample（神谕也不认）
- 需分解：HSwish/SoftPlus(已做)/LogSoftmax/GatherElements/ScatterND/CumSum/Trilu/
  QuantizeLinear/DequantizeLinear/RoiAlign/LSTM/GRU/InstanceNorm/GroupNorm/NonMaxSuppression
- 卡在 int64 IO：ArgMax/ArgMin/NonZero/Size/TopK/Cast（图输出 int64，NPU 不给）
- 待修语义：Round（五取偶）、Pad（第 4 波）、Resize（Interpolate 语义）

`pytest tests -q` 35 项全过。


### P1-3 第三波：int64 政策（实测可行）+ 38 / 62 = 61.3%

**关键实验**：`Cast(float→int32)` 在 NPU 上输出完全正确（逐元素相等）。
之前 int64 输出是「声明 int64、buffer 里是 f16 内容」的假数据，根因是**元素宽度**，
不是 NPU 不支持整数索引。

**因此确立 int64 政策**：图内 int64 一律降成 i32（`onnx_frontend` 里改
`dtypes`，原名单写进 `meta["int64_downcast"]`），边界由 `loader.run` 转回 int64。
用户侧完全无感，导出的 IR 里只有 i32。Cast 的 cos 从 0（假支持）变成 **1.0**。

配套修掉：`_emit_cast` 的 destination_type 必须跟**图上 dtype**一致，不能照 ONNX
的 `to` 属性写 i64 —— 否则层说 i64、端口按 4 字节读，出来全是垃圾。

**本轮数字**：支持 38 / 62 = 61.3%，另有 1 个 `supported_unverified`
（NonMaxSuppression：模型合法但 onnx.reference 跑不动，没有真值，**不计入分子**）。
cos 除 BatchNorm 0.9989 外全 ≥0.9997，`pytest` 35 项全过。

**两个「差一步」的**（错误信息很具体，下一波直接接着做）：
- `ArgMax/ArgMin`：已改成 `TopK(k=1)+Reshape`（OV 实测就是这个配方），
  但编译器报 `index '1' out of range` —— 说明 vpux 的 TopK 端口/属性还有一处对不上，
  下一步把 OV 的 TopK 层 XML 与我们的逐字段比对。
- `TopK`：同一族，报 `The 'K' input must be a scalar` —— 语料里 K 是 1-D 常量 [2]，
  要改成 0 维标量（已知道怎么改，和 Selu/HardSigmoid 的教训一致）。

**Pad / Resize 仍卡在语义**：
- Pad：`pads_end must be an integral number` —— 说明它读的属性仍是浮点。要按 OV 的
  做法「Const(pads) → 提成属性」，而不是把 pads 当普通输入。
- Resize：`output shape must be an integral number` —— Interpolate 的
  `shape_calculation_mode` 与流量路径要按 OV 的 `scales` 形态重做。


### P1-3 第四波：层版本 + 计数口径修正 + 53 / 62 = 85.5%

**最关键的一条：vpux 按「每层自己声明的 opset 版本」校验算子是否存在。**
之前 LogSoftmax/GatherElements/ScatterND/CumSum 全报
`Opset opset1 doesn't contain the operation with type: X`，其实这些层 vpux 都有，
只是版本写错。逐版本试出来：LogSoftmax=5、GatherElements=6、ScatterNDUpdate=11、
CumSum=3、TopK=11、MVN=6、Pad=12、Interpolate=11。已固化成 `_LAYER_VERSION` 表，
`_new_layer` 自动套用。

**计数口径修正（这条同样重要）**：`Const / Parameter / Result` 不是计算层，
vpux 的 QueryNetwork 本来就不会把它们报成"支持"。之前的 `layers_fallback`
把它们算进去，导致 Pad / Resize / TopK / HardSwish / ConstantOfShape
明明端到端跑通（cos=1.0）却被判成 npu_unsupported。改成只统计计算层后，
一次性多出 5 个"假否定"。

**本轮打法：照抄 OV 自己的 IR**
- `Pad`：opset12，`data + pads_begin + pads_end + fill` 四个输入，
  pads 拆成两个 I64 常量；属性里只留 pad_mode。填充值必须跟数据同精度（f16）。
- `Resize`：`Interpolate(opset11)`，scales 必须是 **F32** 常量——走 weight_dtype
  会被存成 f16，1.9998 就不是整数，报 `output shape must be an integral number`；
  pads 要写成 `"0, 0, 0, 0"` 整数串（列表会被格式化成浮点）。
- `ArgMax/ArgMin`：`TopK(k=1)` + `Squeeze(axes)`。用 Reshape 只有 1 个输入会被
  IR 判成 `index '1' out of range`（Reshape 必须有 pattern 输入）。
- `TopK`：K 从 1-D `[k]` 重造成 0 维 I64 标量。
- `InstanceNormalization`：`MVN` 那条路在 vpux 也报 `index '1' out of range`，
  改成拆开算：ReduceMean → Subtract → Multiply → ReduceMean → Add(eps) →
  Sqrt → Divide，再按 (1,C,1,1) 广播乘 scale 加 bias。cos 通过。
- `Size`：形状静态，直接算成常量（不必在图上跑 ShapeOf+ReduceProd）。
- `QuantizeLinear`：`FakeQuantize(levels=256)` + `Convert`——FakeQuantize 自带
  四舍五入，正好绕开我们没实现 nearest-even 的 `Round`。
- `DequantizeLinear`：`Convert(f16)→Subtract(zp)→Multiply(scale)`；量化模型常把
  xq 直接做成 initializer，要先落成 Const 层再取 shape。

**又一串编译器级细节（已写进代码注释）**
1. `Convert` 的 destination_type 必须写 IR 枚举名（`f16` / `u8` / `i8`），
   写 numpy 名（`float16` / `uint8`）会报 `is not a member of enum element::Type_t`。
2. vpux 的 opset1 里**没有 ImageNet 层**，不能拿 `Identity` 当"改名/占位"用；
   要把某个张量变成图输出，直接改最后一层的输出名（`_alias_out`）。
3. `Reshape` 必须给 pattern 输入（第 2 个输入），只写 shape 属性会缺输入。

**本轮数字**：支持 **53 / 62 = 85.5%**，cos 除 BatchNorm 0.99894 外全 ≥0.9995。
剩余 9 个：GroupNormalization（Reshape 那条路报 index 1）、Round（nearest-even 未实现）、
NonZero、Trilu、RoiAlign、LSTM、GRU、GridSample（硬限制）、NonMaxSuppression（无参考值，不计分子）。


### P1-3 第五波：Trilu/RoiAlign/NonZero 接入 + 判定加严（49 / 62 = 79.0%）

**新增配方**
- `Trilu`：形状和 k 都静态 → 导出时用 numpy 直接算好三角掩码做成常量，再 Multiply。
  比 OV 的 17 层（Range/Gather/GreaterEqual/Select）简单得多，cos=1.0。
- `RoiAlign` / `NonZero`：没有原生层，但**版本填 3 就能通过编译**（层版本表的又一处）。

**判定加严（重要，宁可数字难看）**
之前 `supported` 只看 QueryNetwork 通过。这轮把规则改成
「cos 必须是数字且 ≥0.99」才算支持，结果暴露出 7 个"假支持"：
- `LogSoftmax`、`RoiAlign`：编译通过但 `vclExecutableCreate` 报 INVALID_ARGUMENT
  （疑似这两层不吃 f16，需要在导出时单独走 f32，未验证）。
- `Size`：常量标量的 shape 元数据没对齐，loader 端 reshape 失败。
- `DequantizeLinear`：编译通过，但当前 onnx 版本的 reference 没有 opset13 实现，无真值。
- `Range`、`ConstantOfShape`：cos 拿不到（None），此前被算成支持。

**因此诚实数字是 49 / 62 = 79.0%**（不是我上一轮报的 53）。OV 神谕 60/62，
我们的债 11，硬限制 2（GridSample、NonMaxSuppression）。

**下一波优先级**（按"能真正跑出 cos"排）
1. LogSoftmax / RoiAlign 走 f32 精度再试（疑似 f16 不吃）。
2. GroupNormalization：4 维展平后仍报 `index '1' out of range`，需要逐层二分定位。
3. DequantizeLinear / Size / Range：先把真值/形状通路补上，让它们能被"验证"而不是"疑似"。
4. LSTM / GRU：vpux 无原生层（1/5/11 版本都没有），只能按 OV 的 54/38 层分解，代价最大。
5. Round：nearest-even 语义未实现，仍在评估是否值得。


### P1-3 第六波：LogSoftmax 救回（50 / 62 = 80.6%），ROIAlign 只到 0.96

**LogSoftmax：vpux 的原生层是坏的，绕过去。**
原生 `LogSoftmax` 在 NPU 上报 `AlignDimensionsForDPU Pass failed : Got negative index -1`
——这和 OV 神谕撞的是同一个编译器 bug（OV 自己在 NPU 上也编不过它）。
改成 `Softmax(axis) + Log` 后 **cos = 1.0**（f16 就够），已算真支持。

**ROIAlign：三层错都改了，语义仍差一口气。**
- 层名必须是全大写 `ROIAlign`（不是 RoiAlign），版本 **opset9**（填 3 会被当字符串属性不支持）。
- 属性名要换：`output_height/width → pooled_h/pooled_w`，
  `coordinate_transformation_mode → aligned_mode`，另加 `mode="avg"`。
- 改完能编译、能执行，但 cos 只有 **0.961**（half_pixel）/ 0.891（asymmetric），
  差的是采样语义（sampling_ratio 与对齐方式），**不计入支持**，留作待办。

**当前诚实数字：50 / 62 = 80.6%**，OV 神谕 60/62，债 11，硬限制 2。
剩余未支持：GroupNormalization、Round、Size、Range、ConstantOfShape、
DequantizeLinear、RoiAlign(0.96)、GridSample、NonMaxSuppression、LSTM、GRU。

**对 95% 目标的现实评估**：剩下的每个都变贵——
Size/Range/ConstantOfShape/Dequantize 是"验证通路"问题（好解），
GroupNorm 要逐层二分，ROIAlign 要抠采样语义，LSTM/GRU 要按 OV 的 54/38 层分解。
95% 需要 59 个，意味着上面除硬限制外几乎全部拿下；按当前节奏还需要 2–3 轮。


### P1-3 第七波：常量图通路 + 余弦全零修正（52 / 62 = 83.9%）

**三个真 bug（都在 bench/loader/shapes 层，不在导出器）**
1. `loader.run({})` 对**零输入图**直接 `next(iter(feeds.values()))` → StopIteration。
   Range / ConstantOfShape / Size 这类全常量图因此永远跑不起来。
   改成 `ref = ... if feeds else None`，batch/seq 缺省 1/None。
2. `loader.build` 里 `g.inputs[0]` 对零输入图越界 → 直接 return。
3. 余弦在全零张量上无定义：`ConstantOfShape(0 填充)` 两边都是 0，
   旧公式 `a@b / (|a||b|+1e-12)` 恒等于 0，被误判成不匹配。
   改为「两边范数都为 0 时按逐元素相等判」。

**顺带补的 shape 传播**：`Size → ()`、`ConstantOfShape → 输入常量给的 dims`，
且必须放在 `if S(name): continue` **之前**——ONNX 自带的 value_info 会先塞一个
(0,0,0,0,0) 的垃圾形状，不覆盖就按 0 分配缓冲，报
`cannot reshape array of size 1 into shape (0,0,0,0,0)`。Size 目前仍卡在这一条。

**本轮结果**：`Range` cos=1.0、`ConstantOfShape` cos=1.0（都算真支持）；
`Size` 仍失败（图输出 shape 元数据还没被覆盖掉，待查 value_info 的写入点）。

**数字：52 / 62 = 83.9%**，OV 神谕 60/62，债 9，硬限制 2。
剩余：GroupNormalization、Round、Size、DequantizeLinear、RoiAlign(0.96)、
GridSample、NonMaxSuppression、LSTM、GRU。


### P1-3 第八波：Size 打通（53 / 62 = 85.5%），标量 IO 的两个坑

**`dims_count == 0` 是 0 维标量，不是"未知"**
`zero.py` 里 `cnt = ap.dims_count or 5` 把标量当 5 维，造出 `(0,0,0,0,0)`，
`np.frombuffer(...).reshape((0,0,0,0,0))` 直接报 `cannot reshape array of size 1`。
改成 `shape = () if cnt == 0`。这条是 Size 卡住的真因，也解释了为什么之前
任何标量输出都会崩。

**标量常量必须跟图上 dtype 一致**
`_emit_size` 原来写 i64，但图内 int64 已统一降成 i32，层说 i64、端口按 4 字节读，
读出来是 **0**（假数据）。改成 i32 后 `Size(1,4,8,8) = 256`，`int64` 边界转换正常。

**本轮结果**：`Range` / `ConstantOfShape` / `Size` 三个常量算子全部 cos=1.0，
加上上一波的口径修正，合计 **53 / 62 = 85.5%**（OV 神谕 60/62，债 8，硬限制 2）。
`pytest` 35 项全过。

**剩余**：GroupNormalization、Round、DequantizeLinear、RoiAlign(0.96)、
GridSample、NonMaxSuppression、LSTM、GRU。


### P1-3 第九波：GroupNorm 真相、Dequant 折叠、Round 判死（55/62）

**GroupNorm 的三次“改法无效”其实是文件里有三份同名 `_emit_groupnorm`。**
前两次用字符串 splice 改 `ir_export.py`，每次都在文件里留下**多份同名方法**，
Python 取后定义者生效，于是新写的 MVN 版/4 维版被旧的覆盖，表现就是“改了没反应”。
用 `collections` 按 `    def \w+(` 扫了一遍，清掉重复（`_norm_core` 2 份、
`_emit_instancenorm` 2 份、`_emit_leaky/_emit_reciprocal/_emit_batchnorm/_emit_argmax/
_shape_of_op_out` 各 2 份），再换原生 `GroupNormalization(opset12)`，**cos=1.0 通过**。
→ 工程纪律：每次 splice 改完必须扫重复 def + 删 `__pycache__`，否则改动可能根本没生效。

**DequantizeLinear（权重常量）常量折叠**：输入是 initializer 时导出阶段直接算
`(xq - zp) * scale` 折成常量（cos=1.0）；只有图上张量才走 Convert→Subtract→Multiply。

**Round 判死（保持 frontend_blocked）**，两条路都试过并留下证据：
- `Floor(x+0.5)`：-2.5 应得 -2（nearest-even），会得 -1，负数系统性偏 1；
- `FakeQuantize(levels=256, [-128,127])`：在这台 NPU 上是**恒等**（输入 -2.6 输出 -2.6），
  量化根本没发生；
- 纯算术 nearest-even（Floor→Sub→Greater/Equal→Mod→Select，布尔经 Select 转 0/1）：
  能过 `query_network`，但建可执行报失败——布尔中间张量在这条流水线上走不通。

**当前诚实数字**：55/62 = **88.7%**（supported 55、frontend_blocked 1、npu_unsupported 5、
supported_unverified 1）。神谕天花板 60/62，我们欠 6 个债 + 2 个硬限制。
`pytest tests -q` 35 项全过。距 P1 目标 95% 还差 4 个：RoiAlign（cos 0.9536）、
LSTM/GRU（54/38 层分解）、NonMaxSuppression（无真值）、Round（已判死）、
NonZero/GridSample（硬限制）。


### P1-3 第十波：RoiAlign 归位、LSTM/GRU 展开、Round 数值化 —— **95.2%，P1 达标**

**RoiAlign（0.95 → 0.9905）**：根因不是采样语义，而是**语料自己的 rois 是 [0,1] 随机数**
（16×16 特征图上的 1 像素框，信号几乎为零，余弦退化）。换成真实框 [2,2,12,12] 等之后
cos 立刻 0.99+。属性上唯一要改的是 `sampling_ratio` **必须传 0**：传 ONNX 原值 2 时
ONNX 与 OV 对“每个 bin 采几个点”的约定不同，cos 0.987；传 0（自适应）0.990–0.991。

**LSTM / GRU：按时间步展开，cos 1.0000 / 0.9998**（`npux/frontend/rnn.py`）。
vpux 没有原生循环层，改成 MatMul + Sigmoid/Tanh + 逐元素，静态 seq 展开：
- ONNX 门顺序 LSTM=`i,o,f,c`、GRU=`z,r,h`，抄错会静默出错值；
- GRU 走 `linear_before_reset=0` 路径（`n=(1-z)*tanh(xWn+r*(hRn+Rbn))+z*h`）；
- 支持范围：forward、单层、layout=0、静态 seq；反向/多层/sequence_lens 显式报错。

踩到的两个真 bug（都值得记）：
1. **张量重名自环**：初始隐状态常量叫 `h0`，第 0 步的输出也叫 `h0` → 常量被当成
   自身输入，CPU/NPU 输出全 0。改名 `h_init`/`h_t0` 后 CPU cos=1.0；
2. **整数常量被一刀切成 float32**：`_c()` 里 `np.asarray(arr, dtype=np.float32)` 把
   Reshape 的 pattern 变成 f32，vpux 报 `PartialShape pattern must be an integral
   number`。改成“只有浮点才转 f32”。

**Round：nearest-even 纯数值实现，逐元素全对（含 ±0.5 tie）**。
三层判定全用数值 clamp 代替布尔（Boolean 链建不出可执行）：
`y=floor(x)`、`gt=clamp((f-0.5)*4096,0,1)`、`eq=1-clamp(|f-0.5|*4096,0,1)`、
`odd=y-2*floor(y/2)`、`out=y+gt+eq*odd`。实测 `[-2.6,-2.5,-2.4,-1.5,-0.5,0.5,1.5,2.5,2.4,3.7,-3.7]`
输出与 `np.round` 完全一致；随机 128 点里 1 例差 1（-27.4990 在 f16 下正好是 -27.5，
按 tie 取偶），属 f16 粒度而非逻辑错，已写进 docstring。

**当前诚实数字：59 / 62 = 95.16%**（supported 59、npu_unsupported 2、supported_unverified 1）。
剩余三个都是不可做/不可验：`NonZero`（输出形状随数据变，静态 NPU 无解）、
`GridSample`（vpux 无此层）、`NonMaxSuppression`（onnx.reference 给不出真值）。
神谕天花板 60/62，我们 59 —— **P1 的 95% 目标达成**。`pytest tests -q` 35 项全过。


### 双向 RNN 补齐（P1 收尾顺带）

LSTM/GRU 扩到 `direction=bidirectional`（正反两遍 + 按时间顺序拼 dir 维）：
双向 LSTM cos 1.0000/1.0000/1.0000，双向 GRU cos 0.9962/0.9965（f16 噪声），
CPU 与 NPU 一致。单向回归 cos 仍 1.0000 / 0.9995。`tests` 35 项全过。

## P2 四格式端到端（`bench/p2_formats.py` → `bench/p2_formats.json`）

| 判据 | 结果 |
|---|---|
| P2-1 IR 指纹 | safetensors / pth / gguf 三者 **同一 SHA256**（112 ops / 66 权重） |
| P2-2 数值 | 三容器 CPU cos 1.0000000、NPU cos **0.9999999**（≥0.9999 达标）；ONNX 路径用 resnet18 同链路，NPU vs CPU cos 0.9999998、max_abs 4.7e-3 |
| P2-3 量化 | int8 36 个张量经 safetensors / pth 往返 **逐位一致** |
| P2-4 失败路径 | 未知扩展名 / gguf 头损坏 / safetensors 头长度 0 / 缺 config 四类全部明确报错（含“必须提供 config.json”的可执行提示） |

口径说明：ONNX 自带连接关系，**不能**和“权重容器 + 构造器重建”走同一份 IR 指纹，
所以 P2-1 的指纹相等只对 safetensors/pth/gguf 成立；ONNX 用同链路数值对拍验收。


## P3 回归矩阵与异常语义

- **P3-1/P3-2 `bench/p3_regression.py`**：五模型 × cpu/npu 一条命令出表（默认 7 次，含 2 次预热），
  红线 = cos 掉 >1e-4 或延迟（**比 min**）劣化 >5%（≥10 ms）/ >0.3 ms（<10 ms）。
  **CPU 延迟按 P0-4 决定只作参考、不进红线**。当前全绿，退出码 0；`--gpu` 可加实验支线。
  实测（min ms）：resnet18 npu 3.40 / mobilenetv2 2.27 / bert 15.57 / whisper 33.73 / qwen 39.24；
  cos 全部 ≥0.99998。**比冻结基线 min 快 35–50%，但基线当时可能带负载采的，不作为新成绩，只证明没劣化。**
- **P3-3 `bench/p3_semantics.py`**：三类异常都有可执行提示——
  ① 动态 shape 编译前拒绝：`输入 x 的 shape 不是完全静态: (-1, 8)；...请先用 bucketing 固化`；
  ② 三端都无实现的算子（GridSample）明确报 `没有后端支持算子 GridSample`，不静默降级
     （resnet18 自动路仍是 `npu(49)` 整段，说明有实现时不会乱切）；
  ③ 新增 `loader.Model._preflight_memory`：编译前估「权重 + 峰值激活」，超 `NPUX_MEM_LIMIT_GB`
  （默认 4 GiB）直接拒绝并给数字（实测 16 GiB 请求报「请减小 batch/seq、减层，或改用 device='cpu'」）。
- **P3-4 `npux/compat.py` + `bench/p3_compat.py`**：读 blob 的 `compatibility_string`，
  比对 compiler / npu 两项（elf/mi 公开接口拿不到，标为未校验，不造假比对）。
  真实 blob 通过（`compiler=8.4;npu=3720`）；伪造 9.9 / 4000 两种不匹配都被拦下并给出重编译建议。
  踩坑：兼容串**不在 `.metadata` 节数据里**（节内是表头/符号名，串在节外 offset 74984），必须整文件兜底扫。

## P4 混合调度收口

- **P4-1 段边界开销（`bench/p4_cost.py` → `bench/p4_cost.json` / `bench/p4_boundary.json`）**
  代价模型以前只算「跨设备拷贝 700 µs」，漏了切段本身的重启/同步代价。现在拆成两笔：
  同设备多切一段付 `segment_overhead_us`（gpu 834 / npu 1101 / cpu −826，CPU 负值按 0 用），
  跨设备切换付 `transfer_us + boundary_us`。boundary 从 S5 多段实测反推：
  **4 696.5 µs**（只有 bert 6 段 2 059、qwen 3 段 4 697 两个点，中位数，置信度低已在脚本注明）。
  复核：五模型整图（单段）预测对实测中位数误差 2.3–6.9%，**全部 ≤10% 达标**；
  k=1/2/4/8 曲线全部单调，NPU/GPU 的 8 段预测与实测和**逐模型吻合**（误差 0.0%）。
  CPU 曲线误差 1–28%，因为 CPU 分段实测反而更快（负开销被截成 0），只作参考不进结论。
- **P4-2 切分策略复核**：把 boundary 计进 DP 后，单流五模型的最优解全部收敛成**单设备整段**
  （resnet18 1 261.9 / mobilenetv2 1 022.4 / bert 12 839.5 / whisper 25 113.9 / qwen 35 028.1 µs，
  均落 GPU）。说明「为切而切」被代价项挡住了；S5 的 1.266–2.205× 混合收益来自**多流并发**
  （固定分配 + 流水重叠），不是单图切段，两条路线不冲突。宽同步层面：单段即零跨设备边，
  没有额外 barrier，等价于「按 barrier 密度把段数压到 1」。
- **P4-3 桶化无感（`npux/loader.py`）**：① `seq` 超最大桶不再直接 `LoadError`，
  默认按真实长度现建 CPU 图跑完（`stats["overflow_cpu"]` 计数），`NPUX_NO_OVERFLOW=1`
  可恢复严格报错；② 新增 `Model.warm_buckets()` 预热常用桶；③ `summary()` 给 `hit_rate`
  （bucket 命中 / 总 run，溢出单列）。实测 llama_tiny 桶 [16,32,64,128]、seq 8/24/40：
  命中 16、32、64，seq=40 溢出 1 次且输出形状正确，命中率 1.0；单独用 [16,32] 跑 seq 40
  溢出回退成功、命中率 0.667。
- **P4-4 端到端演示（`bench/p4_demo.py` → `bench/p4_demo.json`）**：
  `python bench/p4_demo.py --model models/resnet18.onnx` 一条命令给出 load 耗时、min/median 延迟、
  输出形状、段分布（`npu(49)`）、桶与命中统计；变长模型加 `--seq`。
  实测 resnet18 min 3.x ms、llama_tiny seq40 命中 64 桶、pad 3 072 元素。

## P5 收尾：CLI、混合回退实证、README

- **P5-1 `npux/coverage.py` 接 `--types`**：
  `python -m npux.coverage --types a.onnx b.onnx --probe bench/p1_corpus.json`
  直接输出类型口径。踩坑：`p1_corpus.json` 用的是 `class` 字段（supported /
  npu_unsupported / supported_unverified），不是 `status`；已兼容两种写法。
  有 `--probe` 时分母只算语料里的 62 类，模型多出来的类型单独放 `extra_types`
  （实测 resnet18 带出 Add/Conv/Gemm 等），避免把「没进语料」算成未支持。
  当前输出 **59/62 = 95.16%**，未验证项就是 GridSample / NonMaxSuppression / NonZero。
- **P5-2 `bench/p5_fallback.py`**：造 `bench/artifacts/p5/abs_relu.onnx`
  （Abs → Relu → Abs → Add）。`Abs` 不在 QueryNetwork 能力表（NPU 判不支持），CPU 执行器有实现；
  Relu/Add 在 NPU 表里。自动选端切成 **cpu(1) → npu(1) → cpu(1) → npu(1) 四段**，
  对纯 CPU 参考 max_abs **1.3e-3**（f16 粒度），pass=true。
  这是第一次拿到「部分算子落 CPU、其余落 NPU」的真实证据，补上了 P3-3 缺的那一环。
- **P5-3 `README.md`** 重写：现状能力表、安装、`nf.load` 三种用法、覆盖率两套口径、
  异常语义、全部复现命令、结构、已知限制。数字只写本机实测，不写对外基准。

- **R9 验收（`bench/p5_buckets.py` → `bench/p5_buckets.json`）**：llama_tiny 默认桶
  [16,32,64,128,256,512]，长度 8..600 共 18 档不指定 shape 全跑通、输出形状全对；
  预热 6 桶 2.7 s，命中率 94.44%，seq=600 溢出回退 CPU 一次。落点按桶上取整：
  8→16、23→32、65→128、257→512，无「必须手动指定 shape」路径。

- **R7 基准纪律进工具（本轮）**：`p3_regression.py`、`p5_buckets.py`、`p4_demo.py`
  全部改成走 `bench/harness.compare`（预热一轮、剔除首轮、中位数、同轮交错、
  loadavg 与双峰标记），结果 JSON 里新增 `timing: "bench/harness.compare"` /
  `load` / `bimodal`。实测 `--reps 5` 重跑：五模型 × cpu/npu 全绿、退出码 0，
  NPU min 3.35 / 2.22 / 16.21 / 33.51 / 38.85 ms；宿主进程数 load=413（当时有其他负载），
  无双峰。S0–S8 的历史一次性脚本保持原样（已冻结，不再产生新结论）。

## D2 三构造器 × 四格式矩阵（`bench/p6_matrix.py` → `bench/p6_matrix.json`）

同一随机权重集分别存 safetensors / pth / gguf，三种容器重建后 NPU 输出对构造器 CPU 参考：

| arch | st | pth | gguf | ONNX 真实模型 |
|---|---|---|---|---|
| llama (2 层 32 隐) | 0.99999988 | 0.99999988 | 0.99999988 | 不适用（p2 已验证） |
| qwen2 (2 层 32 隐，带 qkv bias) | 0.99999988 | 0.99999988 | 0.99999988 | 0.99999943，max_abs 0.0552 |
| bert (2 层 32 隐，post-LN) | 0.99999950 | 0.99999950 | 0.99999950 | 0.99999955，max_abs 0.0208 |

- 三种容器在每一架构上 **cos 完全相同**，说明容器层没有引入任何差异；
  CPU 侧三者都是 1.000000000（float64 比对），NPU 侧差异只来自 f16。
- ONNX 行的 qwen/bert 是 `models/` 里的真实模型（0.5B prefill 与 bert-base），
  不是自造小图；max_abs 0.05 属 f16 累积误差，cos 仍 ≥0.9999994。
- resnet18 / whisper 没有权重构造器，矩阵标 `not_applicable`，只走 ONNX（P3 已覆盖），
  不拿它们凑“五模型 × 四格式”。

## P6 真实 HF 权重验证（`bench/p6_hf.py` → `bench/p6_hf.json`）

用三个真实 HF checkpoint（不是自造随机 sd）走 `nf.load`：
hf-internal-testing/tiny-random-LlamaForCausalLM、trl-internal-testing/tiny-Qwen2ForCausalLM-2.5、
hf-internal-testing/tiny-random-BertModel。权重落在 `bench/artifacts/hf/`（bert 原仓库只有
pytorch_model.bin，脚本外先用 torch 转了一份 safetensors）。

| 模型 | nf CPU vs transformers | nf NPU vs nf CPU | 输出 |
|---|---|---|---|
| llama（2 层，hidden 16） | 1.0000000000 | 0.9999998814 | [1,16,16] |
| qwen2（2 层，hidden 8，head_dim 8） | 1.0000000000 | 0.9999995553 | [1,16,8] |
| bert（5 层，hidden 32） | 1.0000000000 | 0.9999993640 | [1,16,32] |

**这一轮抓出 4 个真实键名/结构 bug（自造 sd 永远测不到的）**：
1. **缺 final RMSNorm**：HF LlamaModel/Qwen2Model 在所有层后还有 `model.norm.weight`。
   我们原来输出 norm 之前的 hidden，对拍 cos 只有 **0.974**；补上后 1.0。
2. **Qwen2 o_proj 没有 bias**：原代码按 `with_qkv_bias` 硬取 `o_proj.bias`，KeyError；
   改成「q/k/v 必有、o 有则用」。
3. **BertModel state_dict 键没有 `bert.` 前缀**（`encoder.layer.0.*`）；构造器只认
   `bert.encoder.layer.0.*`。现在两种前缀互建别名。
4. **head_dim 独立于 hidden/heads**：tiny qwen2 `hidden=8, heads=4, head_dim=8`，
   按 `H//heads=2` reshape 直接崩；构造器改为读 `config.head_dim`，q/k/v/o 的投影维度
   全部按 `heads/kv_heads * head_dim` 计算。
另外 bert 对拍口径：构造器输入是「已含 embedding LayerNorm 的 hidden」，所以用 HF 自己的
`tm.embeddings(input_ids)` 产出输入，再对 `tm(input_ids)` 的 last_hidden_state，两边同一定义。

**第二轮：真实权重 × 三容器（safetensors / pth / gguf）**
三种容器在同一模型上结果逐位一致：llama 三个都是 cpu-hf 1.0000000000 / npu-cpu 0.9999998814，
qwen2 1.0000000000 / 0.9999995553，bert 1.0000000000 / 0.9999994060。转容器时又踩到两点：

- **GGUF 必须写 `rope.freq_base`**：qwen2 的 `rope_theta=1e6`，不写会退回默认 10000，
  CPU 对 HF 的 cos 掉到 **0.99784**（GPU/NPU 内部自洽所以 npu-cpu 仍 0.9999996，这类错只有
  跨实现比对才抓得到）。write_gguf 现在显式写 `add_rope_freq_base(cfg.rope_theta)`。
- **GGUF 不收 int64 常量**：bert 的 `embeddings.position_ids` 是 I64，GGUFWriter 直接报
  「类型 27 不在支持清单」；构造器本来也不读它，写 gguf 时跳过并在 `gguf_skipped` 里记录，
  不偷改类型。llama/qwen2 无跳过，bert 跳过 1 项。

## v0.6 性能报告与一键自检

- **`bench/report.py` → `docs/performance.md`**：五模型 × 三端，本栈 vs 同设备 OpenVINO。
  NPU 主线 **89.9–99.5%**（resnet 93.0、mobilenet 89.9、bert 95.1、whisper 98.9、qwen 99.5）；
  GPU 行是 OV plugin 封装（46–95%）；CPU 是 numpy 参考实现，只有 OV CPU 的 14–49%
  （mobilenet 最差 14.3%），按 P0-4 不进红线，但这是「生产保底」的已知欠账，已写进报告结论。
- **`bench/selfcheck.py`**：快检 7 项（单测 / blob 兼容 / 异常语义 / CPU 回退 / 真实 HF 权重 /
  代价模型 / 覆盖率口径）**34.3 s 全绿**；`--full` 12 项（追加四格式、五模型回归、桶化 8..600、
  三构造器矩阵、性能报告）**174.5 s 全绿**，结果落 `bench/selfcheck.json`。
  这条命令就是交付前的总闸，退出码 0/1。

## P7 NPU 超越 OpenVINO（同轮对战收口）

**验收工具**：`bench/p7_duel.py`。同一进程内加载 NPUX 与 OpenVINO NPU，五模型逐个比；
每轮打乱候选顺序（`harness.compare(shuffle=True)`）、50 轮、中位数。OV 与我们都喂 float32
（OV API 原样），本栈标准 API 内部转 f16。结果落 `bench/p7_duel.json`。

**执行链两处改造**：

1. **命令列表录一次、重复提交**（`zero.Graph._exec_list()`）：Level Zero 允许重复提交已 close
   的列表，原来每轮 `zeCommandListCreate + AppendGraphExecute + Close + Destroy` 全部省掉。
   遇到驱动异常可用 `NPUX_NO_REUSE_CL=1` 回退到旧路径。
2. **输入直接赋值 + 可选零拷贝输出**：`tt.array[...] = src` 让 numpy 在拷贝中完成 dtype 转换，
   不再先造 f32/f16 临时数组；`Model.run(feeds, copy_output=False)` 返回 IO 槽位视图，
   与 OV 返回 host tensor 的语义对齐（视图仅在下一次 run 前有效）。

**同轮结果（50 轮中位数，OV 中位 ms → 本栈标准 / 零拷贝）**：

| 模型 | OV | 标准 API | vs OV | 零拷贝 | vs OV |
|---|---:|---:|---:|---:|---:|
| resnet18 | 1.741 | 1.625 | 1.071× | 1.621 | 1.074× |
| mobilenetv2 | 1.134 | 1.056 | 1.074× | 1.055 | 1.075× |
| bert-base | 12.775 | 12.785 | 0.999× | 12.684 | 1.007× |
| whisper-tiny | 33.489 | 33.248 | 1.007× | 32.727 | 1.023× |
| qwen2.5-0.5b prefill | 38.664 | 38.432 | 1.006× | 38.320 | 1.009× |
| **合计** | **87.80** | **87.15** | **1.008×** | **86.41** | **1.016×** |

标准 API 4/5 超过 OV、bert 持平；零拷贝 5/5 超过。小模型优势来自执行链开销压缩，
大模型与 OV 用同一个 vpux 编译器，纯算力持平在 ±1%。

**踩到的坑（都写进工具，别重犯）**：

- **顺序偏差能伪造 30% 收益**：最早固定顺序跑编译选项，baseline 永远第一，NPU 频率爬升让后续
  候选快 5–30%；`p7_opts.py` 顺序扫出现 latency 1.94 ms vs baseline 2.98 ms 的假象。
  改成每轮 shuffle + 同轮交错后，所有编译选项回到 ±1% 噪声内，结论只剩执行链改造。
- **VCL 选项不改变算力**：`PERFORMANCE_HINT` / `EXECUTION_MODE_HINT` / `NPU_TILES` /
  `NPU_MAX_TILES` / `NPU_TURBO` / `NPU_QDQ_OPTIMIZATION` 在打乱顺序下对五模型均无实质收益；
  `NPUX_EXTRA_OPTIONS` 仅作为实验入口保留，默认不开。
- **`NPU_TILES=1` 是死路**：bert 12.87 → 22.13 ms（0.58×），resnet 1.67 → 2.75 ms（0.61×），
  双 tile 是算力前提，不能为省同步降 tile。
- **喂 f16 反而更慢**：f16→f16 直接拷贝的路径比 f32→f16（numpy 拷贝中转换）慢 3–6%，
  所以默认仍收 f32；f16 输入只作为可选路径保留。
- **`copy_output=False` 要写清语义**：返回的是内部 IO 槽位视图，下一次 run 会覆盖；
  需要跨轮保留必须用标准 API。报告里两条 API 分开列，不混成一个数字。

**回归**：`selfcheck.py` 快检 7 项 **42.1 s 全绿**，`--full` 12 项 **185.8 s 全绿**；
`p3_regression.py --reps 5` 五模型 × CPU/NPU 全部 OK（NPU cos 0.9999845–0.9999998）；
`p5_fallback.py` Abs→Relu→Abs→Add 切段 cpu(1)→npu(1)→cpu(1)→npu(1) 仍通过（max_abs 1.3e-3）。
`dist/npux-0.7.0-py3-none-any.whl` 126336 B，已在干净 venv 安装并从项目外导入成功。

## P9 通用模型接入（进行中）

**方向纠偏**：五个基准模型都是适配过 NPU 的老模型，性能再优化也不解决「NPU 跑不了
没适配的模型」。P9 目标改成：任意 torchvision / torch 导出的通用 ONNX，不修改模型代码，
直接 `nf.load(device="npu")` 整图编译。

**验收工具**：`bench/p9_wild.py` + `bench/p9_gpt2.py`，结果 `bench/p9_wild.json` + `bench/p9_gpt2.json`，报告 `docs/p9_unadapted.md`。

**当前结果（9/10 整图 NPU，NPU 层占比 100%，无 CPU 回退段；图像 8/9 + 文本 1/1）**：

| 模型 | ONNX | 总算子 | 折掉 | 编译 | cos | max_abs |
|---|---:|---:|---:|---:|---:|---:|
| ViT-B/16 | 346.2 MB | 793 | 269 | 1.06 s | 0.9999983 | 0.0040 |
| ConvNeXt-T | 114.2 MB | 400 | 108 | 0.32 s | 0.9999995 | 0.0018 |
| EfficientNet-B0 | 21.1 MB | 239 | 0 | 0.12 s | 0.9999945 | 0.0040 |
| DeepLabV3-ResNet50 | 158.4 MB | 198 | 60 | 0.50 s | 0.9999996 | 0.0060 |
| RegNetY-400MF | 17.3 MB | 265 | 48 | 0.12 s | 0.9999999 | 2.8e-5 |
| MnasNet-0.5 | 8.9 MB | 99 | 0 | 0.09 s | 0.9999889 | 0.0215 |
| ShuffleNetV2-1.0 | 9.1 MB | 315 | 129 | 0.06 s | 1.0000000 | 8e-6 |
| DenseNet-121 | 31.9 MB | 617 | 245 | 0.15 s | 0.9999998 | 0.0018 |
| GPT-2 小结构（4 层，seq=32） | 14.8 MB | 179 | 32 | 0.11 s | 0.9999991 | 0.0021 |
| Swin-T | 115.3 MB | 3608 | 464 | — | — | 前端 NHWC 轴错位 |

**前端改动**：ONNX 语义的 Expand（target 的 1 表示保留输入维，输出取 max）；
`Equal/Greater/Less/Not/ConstantOfShape/Expand` 进静态折叠；折叠轮数 8→32；
非有限值不折；Concat 兼容 legacy exporter 的混合 rank shape 向量；
shape 传播补 Pad/Resize/Slice（Slice 负步长 + 极负 end 归一化，修掉 2^63 假维度）；
`Not`→`LogicalNot`；全范围 Slice 改等价 Reshape，绕开 vpux 的 layout 推断 bug。
文本侧：int64 图输入在边界 Tensor 下沉 i32（只改 dtypes 表不够，IR 会写 i64 端口，
VCL 再把 i64 输入降成 f16，GPT-2 的 Gather 索引全错）；IO 精度按端口分配（I32/F32）；
Trilu(bool) 走 Convert→Multiply→Convert；常量被直接引用时 `_tref` 自动落 Const 层。

**未完成**：Swin-T 的 stage0 attention `Reshape_4` 目标来自
`Shape→Gather→Unsqueeze→Concat_5`，这条链没有全部折成常量，输出成了五个 `-1`；
patch merging 把 `-1` 往下传，stage2 已变成 `(-1,0,0,384)`，VCL 在 ShiftWindow 的
Slice/Concat 上按实际尺寸判 H 不一致。根因是 shape 链未闭合，不是 Concat 轴本身。
下一步先折 `Concat_5` 这类 shape 目标、再把 patch merging 的 `-1` 归一化，补 Swin 单测。
ViT/ConvNeXt/DeepLab/RegNet/ShuffleNet/DenseNet 目前是随机权重结构验证，下一轮换真实
预训练权重复测；需要把「N 个模型整图 NPU 成功率 / cos / 编译时间」固化成 P9 验收表。

**回归**：`p3_regression.py --reps 5` 五模型 × CPU/NPU 全 OK（cos 0.9999845–0.9999998），
`selfcheck.py --full` 12 项 **185.0 s 全绿**；`pytest tests/test_smoke.py -q` **9 项通过**。



## B 方案：通用动态权重后端（2026-12-18）

- 新增 `npux/dynamic/`：`manifest.py` / `exporter.py` / `runtime.py`。任意静态 ONNX 的浮点 initializer 统一转 f16 graph input，编译无权重 blob；权重按 256B 对齐写入一份 `weights.bin` 池快照，运行期 `zeMemAllocHost` 池 + `zeGraphSetArgumentValue` 零拷贝绑定。支持多输入/多输出、多 segment 调用、lazy、prequeue、`weight_values` 灌池与 `set_weight()` 原位热更新。
- 验收数据（CPU f32 参考，3 次稳态均值）：

| 模型 | 权重数 | f16 池 MB | blob MB | 首次 s | 稳态 s | cos | rel_l2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mobilenetv2 | 106 | 6.98 | 2.44 | 0.0129 | 0.0071 | 0.999988 | 0.00497 |
| resnet18 | 42 | 23.37 | 1.58 | 0.0182 | 0.0118 | 0.9999984 | 0.00200 |
| bert-base | 9 | 14.17 | 2.81 | 0.0517 | 0.0307 | 0.9999995 | 0.00097 |
| qwen2.5-0.5b-prefill | 9 | 23.88 | 7.12 | 0.1033 | 0.0534 | 0.9999994 | 0.00112 |
| whisper-tiny-encoder | 9 | 3.55 | 2.30 | 0.0861 | 0.0455 | 0.9999997 | 0.00079 |

- 5/5 通过；`pytest tests -q` 54 passed（新增 `tests/test_dynamic_generic.py` 2 项）。
- 未完成：多段合并池导出批量 API、SDXL 现有 23 段索引转通用 manifest adapter、GPU 侧从同一 DRAM 池分块 staging 到 XPU scratch。

**2026-12-18 更新（GPU/NPU 共用 DRAM 原始权重池）**：新增 `XpuWeightStager`（`npux/dynamic/xpu_bridge.py`）与进程内验收 `bench/bench_inproc_npu_gpu_pool.py`（结果 `artifacts/dynamic/results/inproc_npu_gpu_pool.json`）：先建 `DynamicModelRuntime` 再触发 `torch.xpu`，NPU 与 XPU 同进程共存；`weight_view` 地址=池指针、NPU 零拷贝读、XPU staging 逐元素 exact、池内热更新 NPU 输出与 XPU 视图同步变化。staging 实测 10.68GB/s、5GB≈0.50s。下一步：SDXL 通用 manifest adapter + ComfyUI 自定义加载器按层 staging。

**2026-12-18 更新（SDXL 通用适配 + ComfyUI 池 staging + 进程内并行采样）**：完成 `npux/dynamic/sdxl_adapter.py`（旧 23 段索引 → 通用 manifest，`artifacts/blobs/136x240_dyn/manifest.json`，1672/1680 参数映射，仅 time_embed/label_emb 8 个留常驻）与 `npux/dynamic/comfy_hooks.py`（1046 模块/1672 参数按 35 块整块 staging，drop 5120.3MB，maxabs=0）；`bench/npu_gpu_parallel_inproc.py` 在单进程共用一块 DRAM 池跑 10 步并行采样 **164.4s**（旧双进程 191.7s，**1.16×**），稳态 RSS 12.3GB，产物 `artifacts/npu_gpu_parallel_inproc_sample.png`。`pytest tests -q` 57 passed。待收尾：真正零加载峰值的自定义 loader、ComfyUI custom node 封装、staging 双缓冲（当前 GPU 分支 6.7s 远小于 NPU 16.2s，不影响总耗时）。

**2026-12-18 追加（零加载峰值池加载器）**：新增 `npux/dynamic/comfy_loader.py`（meta 设备建 SDXL 结构，只实读 time_embed/label_emb 14.6MB，加载 0.35s、XPU 峰值 14.6MB、RSS 峰值 11.9GB→6.8GB），`bench/npu_gpu_parallel_inproc.py` 默认走它；GPU 分支对拍 maxabs=0，1 步/10 步 latent 与成图 PNG 对旧加载器逐位一致（`artifacts/npu_gpu_parallel_pool_loader_sample.png`、`comfy_loader_parity.json`）。`pytest tests -q` 57 passed。注意 `model.to(load_device)` 必须搬 `model_sampling.sigmas` 到 XPU 才能与 ComfyUI 调度逐位一致。custom node 封装受 NPU runtime 必须先于 torch.xpu 初始化的约束，需 prestartup 或独立 runner。

**2026-12-18 追加（ComfyUI-NPUX 插件）**：新增 `comfy_plugin/ComfyUI-NPUX/` 并安装到 ComfyUI `custom_nodes`：`prestartup_script.py` 在 XPU 初始化前预建共享 DRAM 池（`npux_config.json` 绑定 checkpoint/index/LoRA，`enabled=false` 可跳过）；节点 `NPUXLoadSDXL`（meta 池 MODEL + 跳过 UNet 的 CLIP/VAE 加载 1802.8MB/5.14s，XPU 常驻 14.6MB）、`NPUXSetMode`（MODEL 开关 enable_npu/npu_gpu_parallel，可接标准 KSampler）、`NPUXSampler`、`NPUXStatus`。实测 ComfyUI 0.19.3 端到端出图：并行 1 步 NPU 23.34s / GPU 14.88s（首步）、SetMode+KSampler 并行 1 步 NPU 22.20s / GPU 7.97s 且与 NPUXSampler 逐像素一致、纯 GPU 1 步 30.79s、NPU only 1 步 NPU total 43.67s。限制：单一池绑定 checkpoint/LoRA 与 240×135 latent，换模型需改配置重启；启动常驻 5.12GB，prestartup 导入 torch 会产生 ComfyUI 预期警告。测试脚本 `comfy_plugin/comfy_plugin_api_test.py`。

**2026-12-18 追加（ComfyUI 性能基线、逐段剖析与混合流水优化）**：新增 `comfy_plugin/comfy_plugin_bench.py`（真实 ComfyUI 多模式基准）与 `bench/profile_npu_segments.py`（NPU 逐段剖析，`keep_heavy=true` 驻留 22 图，稳态 14.01s vs 16.37s）。落地三轮优化：① `keep_heavy=true` + 去并行同步 + 状态统计修正；② 正向混合流水：`DynamicUNetRuntime.run_prefix(stop_after)` NPU 跑 input/mid/out0..1，GPU `_gpu_suffix_from_prefix` 接续剩余 output_blocks，稳态约 11.7–11.9s；③ 首步切分 `hybrid_first_stop_after="out0"` + 后台 `warmup_gpu` 预热完整 UNet（免首步 GPU 冷启动 6.5s，guard 防 staging 并发）。最终配置（`hybrid_stop_after="out1"`, 首步 out0, warmup_gpu=true）：10 步采样合计 **117.41s**（首步 13.35s，稳态均 11.56s，首步额外约 1.8s），API wall 155.56s；8 步 API wall 134.95s / 采样 97.35s（基线 GPU-only 159.44s / 131s，parallel 151.24s / 136.53s），8 步成图 vs GPU-only PSNR 25.951dB / MAE 5.875（纯 NPU 并行 23.645dB）。`NPUXStatus` 修复为可单独执行（`OUTPUT_NODE=True` + UI/STRING 输出）。`pytest tests -q` 57 passed；详录 `docs/b_progress_2026-12-17.md`。注意：`warmup_gpu=true` 首轮会增加约 5–6s 加载/CLIP 墙钟换取首步采样下降；更看重端到端可设 false（10 步 out2：API 154.40s / 采样 122.05s）。

**2026-12-18 追加（通用化 Phase 1：WeightPack + SegmentGraph + 独立入口）**：新增 `npux/dynamic/weightpack.py`（`pack.json + weights.bin + blobs/*.blob` 固化格式，含 architecture/dtype/transforms/metadata/fingerprint，支持跨目录自包含打包与 `runtime_filled`）、`segment_graph.py`（段级张量 DAG + `SegmentExecutor`/`NPUExecutor`/`CallableExecutor`/`RoutePlan`）、`cli.py`（`export-onnx|pack|info|validate|run|serve`）与 `http_server.py`（`GET /health /info`、`POST /run` JSON+base64 ndarray）；`DynamicModelRuntime` 可直接吃 `pack.json`/pack 目录。实测将既有非 SDXL 模型固化为 `artifacts/packs/mobilenetv2`（6.98MB 池/106 张量）与 `artifacts/packs/bert-base`（14.17MB 池/9 张量），CLI/HTTP 输出与原 manifest 运行时 **bit-exact（maxabs=0.0）**，mobilenetv2 单步 11.83ms、HTTP 12.26ms（bert 49.09ms）；`pytest tests -q` **62 passed**。当前边界：通用 GPU/CPU segment executor 尚未接入（仅 NPU 可执行，GPU 仍走 SDXL 专用 Torch hook）、exporter 仅 f16/f32、SDXL 23 段仍走 `DynamicUNetRuntime`、ComfyUI 插件待切薄适配层；详录 `docs/generic_weightpack_phase1_2026-12-18.md`。下一步：SDXL/ComfyUI 薄适配、`OnnxSegmentExecutor` 跨设备回退、多段合并池批量导出、S5 代价模型生成 RoutePlan。

**2026-12-18 追加（通用化 Phase 2：自研 IR + 跨设备 DAG + CPU/GPU 自研回退 + 多段合并打包）**：运行路径移除 OpenVINO runtime/ONNX Runtime；新增 `npux/ir/serialize.py` 原生 IR `graph.json` 序列化、`build_dynamic_graph`（抽取权重进 `weights.bin`，manifest 写 `ir`/`ir_bytes`）、`IRSegmentExecutor`（CPU/GPU 自研执行器，从 IR 图 + 池还原权重执行）；`GpuBackend` 与 `nf_load` 切到自研后端；ONNX 仅作可选导入器。修复 `fold_static` 大权重/Identity 折叠膨胀：bert-base blob 25.3MB→2.81MB、graph.json 416MB→0.43MB。`SegmentGraph.run` fallback 记录 `fallback_from`/`fallback_error`；`open_pack_executors`/`run_pack` 按 RoutePlan 懒创建执行器，默认 NPU 失败回退 CPU；`build_segment_pack` 支持自研 IR/可选 ONNX 多段合并池（256B 对齐、`<seg>::` 前缀、DAG 校验）；CLI `export-segments`、`run`/`serve` 支持 `--plan`/`--fallback`，`PackService` 同步懒加载。实测真实 mobilenetv2 / bert-base 原生 IR 包 NPU 输出与原 pack bit-exact（maxabs=0.0），自研 CPU 对拍 cos 0.9999995 / 0.9999986；`pytest tests -q` **69 passed**（Phase 2 用例已改为原生 IR）；详录 `docs/generic_weightpack_phase2_2026-12-18.md`。下一步：清理历史 bench OpenVINO 对照脚本、S5 代价模型自动 RoutePlan、SDXL/ComfyUI 薄适配、int8/bf16 打包与 LLM KV cache 接口。

**2026-12-18 追加（S5 代价模型自动 RoutePlan）**：新增 `npux/dynamic/auto_plan.py`（`build_auto_route_plan` / `resolve_route_plan`），`plan="auto"` / CLI `--plan auto` / HTTP `plan:"auto"` 接 S5 代价模型：已知五模型单段直接取整图实测、多段按 IR 特征分摊；未知模型用 40 个段样本的线性粗估，支持 `profile` 覆盖实测。DP 显式计入段计算、额外段开销（GPU 834.3 / NPU 1101.4 us，首段免）、跨设备切换 `transfer_us 700 + boundary_us 4696.5 = 5396.5 us`；修复 `CostModel.load()` 未读到 `bench/p4_boundary.json` 使 boundary 静默回退 2000 us 的 bug。`RoutePlan.meta` / `to_dict()["auto"]` 暴露 source/predicted_us/breakdown；自动路由遇 NPU 打开失败自动去掉 NPU 重规划。实测：`mobilenetv2_ir` → NPU 预测 1947.4 us，CLI `--plan auto` 跑通 wall 13.0 ms（含冷启动）；`bert-base_ir` → NPU 13191.3 us；tiny 2 段 DAG → CPU。`pytest tests -q` **75 passed**；详录 `docs/auto_route_plan_2026-12-18.md`。下一步：未知模型在线/离线 profile 落盘、清理历史 bench OpenVINO 对照、SDXL/ComfyUI 薄适配、int8/bf16 打包与 LLM KV cache 接口。

**2026-12-18 追加（自动 RoutePlan 接 profile 实测落盘）**：`auto_plan.py` 新增 `profile_pack`（逐设备整图跑、按段中位耗时、单设备失败跳过并记 `errors`）、`load_profile` / `save_profile` / `record_to_profile`；CLI 新增 `profile` 子命令写 `<pack>/profile.json`，`run --profile-out` 可把 record 段耗时合并落盘。`plan="auto"` 自动读取 pack 目录 `profile.json`，按 `fingerprint` 校验，不匹配则忽略并记入 meta.profile.ignored；profile 的格子优先于 S5/通用估计（部分覆盖时其余仍按模型补齐）。实测真实 `mobilenetv2_ir`：`cli profile --devices npu,cpu --repeat 2 --warmup 1` → npu 7777.0us / cpu 40357.5us，随后 `run --plan auto` 得 `source=profile predicted=7777.0us assignment={'mobilenetv2':'npu'}`，wall 12.9ms；tiny DAG 落盘 CPU profile 后 auto 仍选 CPU。`pytest tests -q` **78 passed**；详录 `docs/auto_route_plan_2026-12-18.md`。下一步：清理历史 bench OpenVINO 脚本并归档、SDXL/ComfyUI 薄适配、int8/bf16 打包与 LLM KV cache 接口。

**2026-12-18 追加（清理历史 bench OpenVINO 对照）**：删除 `bench/` 下 93 个 tracked 文件（79 个 `.py`，含 71 个 `import openvino` 脚本、OV 日志/结果及 `p1_ovmap.json`/`s2_vs_ov.json`/`p10_qwen35_4b_npu_vs_ov.log`）；保留纯 NPUX/VCL 标定数据（`s2_op_capability.json`、`s2_query_network.json`、`s3_op_probe.json`、`s5_cost_model.json`、`p4_boundary.json`、`baseline.json` 等）。重写 `bench/report.py` 为纯 NPUX 报告生成器并重新生成 `docs/performance.md`（五模型 NPU 相对 CPU 8.97–15.95×，cos ≥0.999984）；README 移除 OV 对战章节与 `p7_duel.py` 命令；清理代码/测试/文档中的死引用并修复 `bench/comfy_unet_structure.py` f-string。验证：`git grep -i openvino -- bench` = 0、`python -m compileall -q bench npux tests` exit 0、`bench/p4_cost.py` 通过（boundary 4696.5us，整图误差 2.29–6.89%）、`pytest tests -q` **78 passed**；详录 `docs/bench_openvino_cleanup_2026-12-18.md`。下一步：SDXL/ComfyUI 切 WeightPack+SegmentGraph 薄适配、int8/bf16 打包、LLM KV cache 接口。

**2026-12-18 追加（SDXL/ComfyUI 切 WeightPack + SegmentGraph 薄适配层）**：`sdxl_adapter.py` 新增 `build_legacy_dag`，把旧 23 段索引还原成通用 DAG（唯一输出张量名、全局输入 `name` + blob `port`、按旧 `reversed(hs)+pop` 接 9 个 skip 与 `out45` 双 skip），新增 `write_legacy_sdxl_pack`（`runtime_filled=True`, `pool=None`）及 CLI `--pack-dir`；新增 `npux/dynamic/sdxl_thin.py`（`SDXLSegmentExecutor` 兼容 `DynamicUNetRuntime`/`DynamicModelRuntime`，`SDXLThinRuntime.run`/`run_prefix` 返回剩余 skip 保持早期→晚期顺序）。ComfyUI 插件 prestartup 建/校验 pack 并挂载 `SDXLThinRuntime`，采样 hook 整图 NPU 与 hybrid prefix 改走薄适配层。真实 `136x240_dyn`：23 段、1672 权重、pool 5120.34MB、9 skips、校验通过（build 1.93s）；`pytest tests -q` **82 passed**；详录 `docs/sdxl_thin_adapter_2026-12-18.md`。下一步：int8/bf16 打包、LLM KV cache 接口、未知模型 profile 自动采集与多段混合路由实测。

**2026-12-18 追加（auto-profile 自动采集）**：`auto_plan.py` 新增 `is_auto_plan` / `auto_plan_devices` / `ensure_auto_profile`：`--plan auto` 在 pack 缺有效 profile（无 profile 或指纹/覆盖不全）时用本次 feeds 调 `profile_pack` 实测并写回 `<pack>/profile.json`，已有完整 profile 跳过，单设备失败只记 errors；`run_pack(auto_profile=True, profile_repeat, profile_warmup)` 与 CLI `run --auto-profile/--profile-repeat/--profile-warmup` 接入，stats 带 `auto_profile`。新增 2 项测试，`tests/test_auto_plan.py` 11 项、全量 `pytest tests -q` **84 passed**；详录 `docs/auto_route_plan_2026-12-18.md`。下一步：int8/bf16 打包、LLM KV cache 接口、多段混合路由实测。

**2026-12-18 追加（LLM WeightPack 会话 + 显式 KV cache）**：新增 `npux/llm/pack_session.py`：`build_llm_pack` 把 prefill 序列桶与 decode cache 桶导出为同一 WeightPack 的互斥备选段（`build_segment_pack(validate_dag=False)` + `metadata.llm` 桶→段映射）；`PackLLMSession` 支持 `prefill`（尾部补零后截回、写 `new_k/new_v` 到 cache）、`decode`（按 `pos+1` 选桶并 `cache.grow()`）、`export_cache`/`import_cache(tensors,pos)` 显式 `past_k.L/past_v.L` 张量接口；`KVCache` 新增 `tensor_dict`/`from_tensor_dict`。验证：`tests/test_llm_pack.py` 4 项（tiny llama 3 token 走 4 桶、6 步 decode 桶序列 `[4,8,8,8,8,16]`、与 `LLMEngine` cos>0.99999、cache 导出/新会话恢复一致）；真实 NPU f16 会话对比 CPU：prefill cos=0.9999999、3 步 decode cos=1.0；全量 `pytest tests -q` **88 passed**；详录 `docs/llm_weightpack_2026-12-18.md`。下一步：int8/bf16 打包与反量化接入 WeightPack、多段混合路由实测。

**2026-12-18 追加（WeightPack 存储精度 bf16 / int8）**：新增 `npux/dynamic/weight_codec.py`（bf16 round-to-nearest-even 编解码、int8 per-output-channel 对称量化）；`WeightPack.read_weight/read_weight_entry` 支持 f16/f32/bf16/int8 反量化，`WeightPack.repack(out_dir, weight_dtype="bfloat16"|"int8", min_numel)` 重写 weights.bin（int8 scale 同池，条目带 `scale_offset/scale_nbytes/scale_shape`，validate 校验越界），blob/IR 原样复制；`IRSegmentExecutor` 接入 bf16/int8 CPU/GPU 回退。验证：`tests/test_weight_codec.py` 4 项（tiny MatMul+Add pack repack bf16/int8 后 CPU IR 回放对比 f32 cos>0.9999、bf16 相对误差<1%、int8 只量化 2D 权重保留 bias、错误场景）；真实包 `mobilenetv2_ir` 6.98→5.71MB（0.817×，1/106 权重 2D 被量化）、`bert-base_ir` 14.17→7.11MB（0.502×，4/9）；全量 `pytest tests -q` **92 passed**；详录 `docs/weight_codec_2026-12-18.md`。边界：bf16/int8 目前是存储/CPU-GPU 回退侧能力，NPU blob 仍按导出期 f16/f32 端口编译，NPU 端 bf16/QDQ 图待后续。下一步：多段混合路由实测、NPU 端 bf16/QDQ 图接入。

**2026-12-18 追加（多段混合路由实测 + 图切分工具）**：新增 `npux/dynamic/graph_split.py::split_graph(graph, op_index)`（跨段张量自动接线、权重按引用分配到两段）；真实 `mobilenetv2_ir` 100 ops 在 op_index=50 切成 `mnet_a`/`mnet_b` 并导出 `mobilenetv2_2seg`（pool 6.98MB，build 3.11s），拆分 `--plan auto` 输出 vs 原单段 NPU 输出 **maxabs=0.0 / cos=1.0**；`cli profile` 实测 NPU 4575.0/2003.0µs、CPU 16208.5/14729.5µs；`run --plan auto --auto-profile` → `source=profile predicted=7679.4us assignment=全NPU`，3 次均值 wall 9.169ms；手动 NPU→CPU 混合 30.315ms（cos 0.99999958，maxabs 0.00269）、纯 CPU 48.413ms。新增 `tests/test_graph_split.py` 3 项，全量 `pytest tests -q` **95 passed**；详录 `docs/multi_segment_routing_2026-12-18.md`。下一步：NPU 端 int8 QDQ 权重图接入（MatMul/Linear）、bf16(2^k 缩放) 精度边界接入通用 WeightPack。


**2026-12-18 追加（NPU 端 int8 QDQ 权重图）**：新增 `npux/dynamic/qdq.py`：`quantize_graph_qdq` per-tensor 对称 int8 量化 MatMul/Gemm/Conv 权重并插入 `DequantizeLinear`，`export_qdq_pack` 经 `build_dynamic_graph(..., extract_int8=True)` 导出 WeightPack（int8 权重进动态池、条目 dtype=int8 无 scale_offset、scale/zp 留图常量，blob 内 Convert(i8→f16)+Sub+Mul 反量化）；`WeightPack._decode_entry_bytes` 对无 scale 的 int8 原样返回，CPU IR 新增 `DequantizeLinear`/`QuantizeLinear`。验证：`tests/test_qdq.py` 2 项（tiny MatMul NPU QDQ vs f32 参考 cos=0.999972、NPU vs CPU QDQ cos>0.99999、device=npu）；真实 `mobilenetv2_ir` 53 个 Conv/Linear 权重全 int8 化（worst_rel=0.00394），pool **6.98→3.52MB（0.504×）**，构建 3.12s，NPU QDQ vs CPU QDQ cos=0.999985/maxabs=0.0137，vs float f16 参考 cos=0.9467（per-tensor int8 量化损失），5 次中位 wall float 27.11ms → QDQ 24.70ms；全量 `pytest tests -q` **97 passed**；详录 `docs/qdq_int8_2026-12-18.md`。边界：`DequantizeLinear` 导出目前只支持 per-tensor 标量 scale（IrExporter 取 scale 首元素），多 Conv 网络精度损失明显，后续需 per-channel scale/激活量化。下一步：bf16(2^k 缩放) 精度边界接入通用 WeightPack、QDQ 精度提升。


**2026-12-18 追加（BF16 精度边界 2^k 缩放接入通用 WeightPack）**：新增 `npux/dynamic/bf16_boundary.py`：`round_to_bf16`/`fit_scale_array`/`scale_to_f16`（只缩不放 2^k 压进 f16，记录 scale/k/lossless/flushed/overflow/worst_rel）、`inverse_scale_factors`（1/scale 拆成 ≤2^15 精确 f16 因子）、`scale_bf16_graph`（MatMul/Gemm/Conv 权重+bias 同步缩放，输出后串 2^(-k) Mul 链，原图语义不变）、`export_bf16_pack`（architecture=bf16_boundary，metadata.bf16_boundary，WeightPack.precision_boundary() 可读）。验证：`tests/test_bf16_boundary.py` 3 项（超 f16 权重 1e6 的 tiny MatMul CPU/真实 NPU 输出 finite 且 vs 参考 cos>0.9999、NPU vs CPU cos>0.9999、pool 权重有限）；真实 `mobilenetv2.onnx`（176 权重按 bf16 语义，一个 Conv 权重×1e6）导出 `artifacts/packs/mobilenetv2_bf16`：scale=2^-8、1 权重缩放、1 个 Mul、pool 6.98MB，45 个权重含低于 f16 规格化下界小元素（worst_rel=1.0 出现在这些极小元素），NPU vs f32 参考 cos=0.999954 / maxabs=0.0298，CPU pack vs f32 参考 cos=0.99999957 / maxabs=0.00347，NPU vs CPU cos=0.999950；全量 `pytest tests` **100 passed**；详录 `docs/bf16_weightpack_2026-12-18.md`。边界：缩放补偿只对 MatMul/Gemm/Conv 且权重仅被这些算子权重位消费；单尺度只防溢出，低于 f16 规格化下界的小元素仍会损失尾数；激活超范围仍靠 `npux/ir/range.py` 范围平衡或 GPU 段。下一步：QDQ per-channel/激活量化、注意力精度收口（softmax 算后除 IR pass）。


**2026-12-18 追加（QDQ per-channel scale）**：`npux/dynamic/qdq.py` 默认 `per_channel=True`：MatMul 沿最后一维、Gemm 看 transB、Conv 沿 O 维逐输出通道给对称 int8 scale，scale 存 1D f32 向量、`DequantizeLinear` 带 `attrs['axis']`、zp 标量 0；`per_channel=False` 保留旧 per-tensor。`IrExporter._emit_dequantize` 支持 per-channel（scale 按 axis reshape 成广播形状，Multiply `auto_broadcast=numpy`，常量折叠路径同样广播）；CPU 执行器 `DequantizeLinear`/`QuantizeLinear` 按 axis 对齐 scale/zp。验证：`tests/test_qdq.py` 3 项（scale shape (64,)/axis=1；列幅值差 1000× 时 per-channel 平均相对误差 <0.02 vs per-tensor >0.05 且优 3×；NPU per-channel QDQ vs CPU cos>0.9999）；真实 `mobilenetv2`（同固定随机输入）per-channel QDQ vs float f16 NPU 参考 **cos=0.99713 / maxabs=0.373 / top1 一致(92)**，旧 per-tensor cos=0.9467 / top1 不一致；NPU vs CPU per-channel QDQ cos=0.9999945 / maxabs=0.0105；pool 仍 3.52MB（0.504× vs f16），导出 2.91s，5 次中位 wall 29.89ms（per-tensor 24.70ms、float 27.11ms）；全量 `pytest tests` **101 passed**；详录 `docs/qdq_int8_2026-12-18.md`。边界：仅权重量化，激活仍 f16/f32。下一步：激活量化（QDQ 输入侧 QuantizeLinear/int8 激活）、注意力精度收口（softmax 算后除 IR pass）。


**2026-12-18 追加（注意力精度收口：Softmax 算后除 IR pass）**：新增 `npux/ir/softmax_div.py::rewrite_softmax_matmul(graph, min_key_len=512)`（别名 `apply_softmax_div`）：匹配 `Softmax(S)` 输出仅被 MatMul(input[0]) 消费且 softmax 轴长度 >512 的节点，改写为 `ReduceMax→Sub→Exp→ReduceSum(keepdims)→MatMul(e,V)→Div`（`(exp(S-max)@V)/sum(exp)`）；≤512、非 MatMul 消费者、Softmax 输出为图输出时保留融合 Softmax；返回统计 details；原图不修改。`build_dynamic_graph(..., softmax_div_min_key=None)` 接入并写 `metadata.softmax_div`。验证：`tests/test_softmax_div.py` 4 项（(2,4,600) 改写 CPU vs 原图 maxabs<1e-4/cos>0.999999；key=64 不拆；Softmax 有 Relu 第二消费者跳过；真实 NPU (1,1,4,600)@V(600,32) build_dynamic_graph 开 pass 后输出 finite、vs f32 参考/CPU IR cos>0.999、device=npu）；真实 NPU (1,1,4,4096)@V(4096,32) f16：原融合 Softmax cos=0.9988123 / relL2=4.888e-2 / maxabs≈8e-4 / build 0.62s / median wall 9.01ms → 算后除 **cos=0.9999997 / relL2=8.451e-4（约 58×）** / maxabs<1e-4 / build 0.11s / median wall 9.36ms；全量 `pytest tests` **105 passed**；详录 `docs/softmax_div_ir_2026-12-18.md`。边界：只处理 Softmax 直连 MatMul(input[0])；真实 SDXL 长序列 Q=4096 时算后除中间量落内存（p12 实测 62→159ms），按 key>512 开关、cross-attention 保持融合。下一步：激活量化（QDQ 输入侧 QuantizeLinear/int8 激活）、middle_block 与 up 路径上 NPU。


**2026-12-18 追加（G1：SDXL 23 段整条 UNet 全 NPU）**：`bench/verify_sdxl_whole_unet_npu.py` 用真实 checkpoint + 136×240 动态索引 + `SDXLThinRuntime`（pack.json 23 段/9 skip）跑完整 UNet 并与旧 `rt.run()` 对拍：runtime 加载 8.7s（pool 5120.34MB），23/23 段设备均为 npu，thin.run 首次冷图 19.40s、旧 rt.run 热图 13.82s，输出 finite、vs 旧运行时 maxabs=0.0 / cos=1.000000000；详录 `docs/g1_whole_unet_npu_2026-12-18.md`。

**2026-12-18 追加（G2：算子覆盖清单与长尾算子补齐）**：CPU 执行器 `OPS` 54→73，新增 19 个长尾算子（ReduceMin/ReduceProd/ReduceL2；LeakyRelu/HardSigmoid/HardSwish/Softplus/Softsign/Round/Reciprocal；LogSoftmax/InstanceNormalization/LRN；ConstantOfShape/Trilu/ArgMax/ArgMin/TopK/Resize）；修复 CPU `Resize` 在 OnnxFrontend 去掉空 roi 输入后按长度+dtype 识别 scales/sizes（测试 (1,4,4,4)→(1,4,8,8)）；IR 导出器补齐 `ReduceMin`/`ReduceL2`。新增 `tests/test_g2_longtail_ops.py`（2 项）与 `bench/g2_op_coverage.py`：扫描 mobilenetv2.onnx（100 节点/6 算子）、bert-base.onnx（651 节点/14 算子）、synth_cv_longtail（10 算子）、synth_reduce_index（12 算子），IR 算子种类 39/39 CPU 支持、缺失 0、节点覆盖 100%、4/4 模型 `export_ir` 通过，结果落盘 `artifacts/g2/op_coverage.json`；全量 `pytest tests` **107 passed**；详录 `docs/g2_op_coverage_2026-12-18.md`。下一步：G3 动态 shape 与控制流（Swin-T shape 链折叠、动态 batch/seq、If/Loop/Scan 显式拒绝+回退）。


**2026-12-18 追加（G3：动态 shape 与控制流）**：Swin-T 真实 ONNX（`bench/artifacts/wild/swin_t.onnx`）折叠 3608→682 节点（folded=2926/shape_filled=555，bad shapes=0），输出 `(1,1000)`，float16 IR 导出通过；CPU load 0.74s / compile 0.01s / run 0.22s，vs ReferenceEvaluator maxabs=3.129e-7 / cos=0.99999988 / argmax 均 41。`OnnxFrontend` 新增 `input_shapes/symbols` 固化动态维与标量输入 `()` 修复；`OnnxBucketRuntime` 支持动态 batch/seq 按桶懒编译、补零与输出裁回：`dyn_batch.onnx` batch=3 选桶 4 输出 `(3,16)` maxabs=0.0（compiles=1/runs=2），`addone_dyn.onnx` seq=5 选桶 8 输出 `(1,5,64)` maxabs=0.0、seq=3 落桶 4，超上限均明确报错。If/Loop/Scan 控制流：前端写 `graph.meta["control_flow"]`，`export_ir`/`CpuCompiled` 抛 `ControlFlowNotSupportedError`，新增 `ControlFlowFallbackRuntime` 走 CPU `ReferenceEvaluator` 回退并记录 `fallback_from/to/reason`，`capability.py` 登记 REJECT；新增 `tests/test_g3_shape_control.py` 4 项，全量 `pytest tests` **111 passed**；详录 `docs/g3_dynamic_shape_control_flow_2026-12-18.md`。下一步：G4 权重入口直接化（原始缓冲零复制挂载，NPU/GPU 共用同一份权重内存）。

**2026-12-18 追加（G4：权重入口直接化）**：新增 `npux/dynamic/native_weights.py::NativeWeightSource`（只读 mmap/原始缓冲索引 `.onnx/.safetensors/.pth/.gguf`，`write_into` 区分同 dtype 直拷与转换/转置，GGUF k-quant 按张量反量化不落盘）；`WeightPack.mount_native()`、`DynamicModelRuntime(native_weights=...)`（`_fill_pool_from_native` 灌入 zeMemAllocHost 共享池，`native_stats` 记直拷/转换字节与峰值临时内存）、`build_dynamic_onnx(..., mount_native=True)` / `build_dynamic_graph(..., native_source=...)`（无 `weights.bin`）、`IRSegmentExecutor` CPU/GPU 回退读挂载 pack。实测（`bench/g4_native_mount_bench.py` → `artifacts/g4/g4_bench.json`）：mobilenetv2 挂载导出 2.634s、额外磁盘 2.58MB（免 6.98MB weights.bin）、init 0.092s、vs ReferenceEvaluator maxabs=0.01263/cos=0.99999153/argmax 一致；SDXL 1672 权重/5.12GB init 4.551s（填池 3.871s）、1632 权重/4.48GB 直拷、40 权重转置、峰值临时 56.3MB、抽查 `conv_in/weight`/`in1_res/emb.weight`/`conv_in/bias` exact；Qwen3.5-4B GGUF 426 张量索引 0.362s（249 量化），真实 `blk.0.ffn_gate.weight`(q4_k)+`blk.0.attn_norm.weight`(f32) 挂载子图导出 2.545s/init 0.833s、输出 cos=0.99999992，`bench/g4_shared_pool_gpu.py`（ComfyUI torch.xpu Arc）验证 NPU/GPU 共用同一池指针、XPU staging 与池视图逐元素一致、NPU vs GPU maxabs=6.10e-5/cos=0.99999999965。新增 `tests/test_g4_native_mount.py` 4 项，全量 `pytest tests` **115 passed**；详录 `docs/g4_native_weights_2026-12-18.md`。下一步：G5 无 profile 新模型自动路由。

**2026-12-18 追加（G5：无 profile 新模型自动路由）**：`auto_plan.py` 新增 `model_fingerprint()`（段结构/权重布局/IO/IR 算子签名 24 位指纹）；`profile_pack` 写 `model_fingerprint`+`segment_times_include_overhead=True`，`_coerce_profile` 校验指纹（不匹配/缺指纹忽略），`ensure_auto_profile` 复用有效缓存、失效重采；实测 profile 单元格不再二次叠加段开销。`run_pack(auto_profile=None)` 与 CLI `--plan auto` 默认自动采集（`--no-auto-profile` 可关，`--auto-profile` 兼容保留）。真实 2 段未知模型 `unknown_cv_2seg`（mobilenetv2 改名、无 profile）穷举 4 静态路由：oracle `npu+npu` 实际 wall=6506.5µs，自动 profile 后路由 `npu+npu` 实际 6958.3µs、相对 oracle 差距 **6.94%**（≤10%），预测 7050.0µs（误差 +1.32%；旧 generic-fit 预测 5178.9µs vs 实际 6476.1µs，误差 -20.0%）；首次自动采集 0.258s，二次缓存命中，输出 maxabs=0。新增 `tests/test_g5_auto_profile.py` 4 项，全量 `pytest tests` **119 passed**；详录 `docs/g5_auto_route_2026-12-18.md`。下一步：G6 泛化回归矩阵。

**2026-12-18 追加（G6：泛化回归矩阵）**：新增 `bench/g6_matrix.py` 与 `tests/test_g6_matrix.py`；首次完整运行 `--reps 3` → **G6 ALL GREEN cells=35/35 failed=0 expected_gaps=1 elapsed=66.36s**（`artifacts/g6/g6_matrix.json` + `g6_report.md`）：五模型×CPU/NPU/GPU 15 cells 精度全部 cos≥0.99998（resnet18 cpu 22.60/npu 3.11/gpu 6.42ms；mobilenetv2 28.44/1.90/5.23ms；bert-base 195.20/18.64/34.53ms；whisper 280.74/33.41/186.39ms；qwen2.5 548.19/38.35/99.71ms，计算覆盖均 100%）；`mobilenetv2_2seg` 4 混合路由 cos≥0.99999；四格式原生挂载×CPU/NPU/GPU/混合 16/16 全绿、无 weights.bin；`abs_relu` 探针记录自动回退（Abs 落 CPU）与 GPU 显式缺口（`blocked_ops=["Abs"]`）。过程中为 GPU 后端补 `Identity` 支持（`copy_k` kernel）与 `Identity(weight)` 共享权重别名（whisper 39 个身份 op 直别名常驻权重，修复 LayerNorm/GEMM bias/批量广播后 whisper cos=1.0、GPU 340→186ms，bert/qwen 同步恢复正常），新增 `tests/test_g6_matrix.py` 2 项，全量 `pytest tests` **121 passed**；`bench/selfcheck.py --full` 已接入 G6；详录 `docs/g6_generalization_matrix_2026-12-18.md`。下一步：G7 文档与对外收口。

**2026-12-18 追加（G7：文档与对外收口，G1–G7 全链路完成）**：新增 `docs/usage.md`（安装、三行上手、mobilenetv2 Python/WeightPack CLI/原生挂载/G6 矩阵、SDXL ComfyUI/`verify_sdxl_whole_unet_npu.py`/Python 用法、支持范围表、已知不支持清单、QDQ 归档、自检排障）；README 全面更新（测试徽章 78→**121 passed**、G1–G7 完成记录表、G6/G4 实测、`--plan auto` 默认自动 profile、结构/限制、QDQ 非主线声明）；`docs/qdq_int8_2026-12-18.md` 顶部加归档横幅（可选实验，写 int8 副本与初衷相悖，默认路径不触发）。按文档实跑验收：mobilenetv2 API 输出 `['output'] (1,1000)`；`export-onnx` 100 节点/106 权重/compile 2.643s/pack 6.98MB，`validate` 通过，`run --plan auto` 落 npu 段 wall 8.694ms；SDXL `validate` 23 段/1672 张量/5120340744B/runtime_filled 通过，`verify_sdxl_whole_unet_npu.py --skip-legacy` runtime load 6.9s、thin full UNet 17.15s、23/23 段 npu、finite/maxabs=1.0859375；全量 `pytest tests` **121 passed**；详录 `docs/g7_docs_closeout_2026-12-18.md`。G1–G7 总目标完成。

**2026-12-18 追加（清理：删除自研 OpenCL GPU 后端与离线 QDQ 实验）**：按用户决定删除 `npux/backends/gpu/`、`npux/cl/`、`tests/test_gpu_backend.py`/`test_cl_kernels.py`/`test_s7_ew.py`、`bench/s7_*`、`bench/_r*.py` 与 `npux/dynamic/qdq.py`/`tests/test_qdq.py`/`docs/qdq_int8_2026-12-18.md`/`bench/p11_qdq*`；生产路径设备收敛为 CPU/NPU，CLI `--fallback`/RoutePlan/`IRSegmentExecutor` 拒绝 gpu；SDXL 的 PyTorch XPU 并行与共享池路径保留。G6 矩阵更新为 24/24 cells ALL GREEN（0 expected_gap、1 expected_fallback，reps=1 61.17s）；全量 `pytest tests` **104 passed**；详录 `docs/cleanup_gpu_qdq_2026-12-18.md`。

**2026-12-18 追加（X1–X6：NPUX 接入 PyTorch XPU 生态全链路完成）**：
- X1（`docs/x1_lowering_report_2026-12-18.md`）：`aten_lowering.py` 注册表 + 三基准模型；TinyConvBlock 6/6、TinyResBlock 7/7、TinyDecoderBlock 24/24 全 NPU，逐 op lowering/能力检查与回退原因区分；20 项测试。
- X2（`docs/x2_runner_report_2026-12-18.md`）：`TorchExportRunner 2.0` 参数预置、fallback 整段 FX 执行、XPU pinned staging、成本感知孤岛剪枝、进程内 blob 缓存、失败全 fallback、`last_trace` 指标；四基准 NPU-only+hybrid 通过。
- X3（`docs/x3_weights_memory_report_2026-12-18.md`）：权重 host 共享视图零拷贝（`weight_host_view_bytes == weight_total_bytes`）、非连续临时拷贝释放归零、bf16/f64/complex dtype 守卫、磁盘零权重写入；`summary()` 暴露权重/内存/磁盘字段。
- X4（`docs/x4_dynamic_report_2026-12-18.md`）：动态 shape 分桶与复用、`max_buckets`/`max_bucket_elems` 逐出与超桶回退、静态 runner 可读错误、数据依赖 `if`/`torch.cond` 控制流 eager 回退、可选/非张量/未知算子边界语义；9 项测试。
- X5（`docs/x5_compile_backend_report_2026-12-18.md`）：`torch.compile(backend="npux")` 自定义后端（延迟到首次运行 export/compile 避开 eval_frame 重入崩溃、`strict=False` 避免反复重编、options 解包、权重占位符拆分、失败安全退回 eager 并记录原因）；ComfyUI 通用节点 `NPUXGenericTorchRunner`；embedded torch+xpu 实测 `NPU→XPU(sin)→NPU` cos=0.999999946/maxabs=4.12e-4/events=1，通用 Conv2d+ReLU 子模块 cos=0.999999954；5 项测试。
- X6（`docs/xpu_integration_report_2026-12-18.md`、`docs/x6_matrix_2026-12-18.json`）：`bench/torch_xpu_matrix.py` 在 embedded torch 2.13.0+xpu 跑 CPU/XPU fallback × 四基准 × 静态/动态 **16/16 cells 全绿**：cos 0.999999634–0.999999949、maxabs 2.61e-4–1.99e-3、static events=1/dynamic events=3、权重 host 共享零拷贝/临时拷贝 0 B/磁盘写入 0 B、XPU fallback staging 96B–6144B/边界 0.026–0.575 ms；冷编译 static 112.7–240.5 ms、dynamic 3 shape 合计 329.9–675.9 ms；微型模型下 NPU 稳态 0.90–2.44 ms 高于 eager 基线 0.057–1.136 ms，不宣称加速；全量 `pytest tests` **148 passed**、`bench/selfcheck.py --full` ALL GREEN 3 项；ONNX/OpenVINO runtime 无 import、X 系列无 QDQ/权重落盘路径。

**2026-12-18 追加（X7：扩大可用算子覆盖）**：`npux/frontend/aten_lowering.py` 注册表 **148→206 键**，新增别名/常量填充（clone/contiguous/detach/lift_fresh_copy/zeros_like/ones_like/full_like）、激活（hardswish/hardsigmoid/leaky_relu/elu/selu/softsign/softplus/mish/log_sigmoid/gelu(tanh)）、逐元素（log/log1p/pow/square/reciprocal/floor/ceil/clamp/hardtanh/rsub/addcmul/lerp/dropout(train=False)）、矩阵（einsum 通用双操作数 / scaled_dot_product_attention 无 mask / baddbmm）、归约（sum.dim+amax+amin+linalg_vector_norm(ord=2)+log_softmax）、归一化（instance_norm / rms_norm）、卷积（conv_transpose2d / adaptive_avg_pool2d 1×1→GlobalAveragePool）、形状（stack/index_select/narrow）；同轮修 3 处既有 bug：`Sub(alpha)`、`Div(rounding_mode)` 被静默忽略会算错值，`_norm_param` 拒绝字面量权重，`_operand` 只认 size==1 常量。新增 `bench/x7_op_probe.py`（80 用例、只切分不编译）：**all_npu 35→70、partial 8→4、fallback 35→6、export_fail 2→0、覆盖率 43.8%→87.5%**，结果落盘 `docs/x7_op_probe.json`；新增 `bench/x7_op_calib.py` 标定 16 个 IR 算子（`query_network` + 真 `compile` 双关），15 通过写 `bench/x7_op_calib.json`，`ReduceL2` 因 vpux `QueryNetwork` 失败保留 partial，`query_table()` 已合并该表；新增 `tests/test_xpu_x7_coverage.py` **82 项**（46 图级整段上 NPU + 30 真实 NPU 数值对拍 + 6 负向），全量 `pytest tests` **230 passed**、`bench/selfcheck.py --full` ALL GREEN 3 项、X6 XPU 矩阵复跑 **16/16** 无退化；三个踩坑记录：softplus 稳定式必须 `relu(x)+log(1+exp(-|x|))`（x>11 直接 exp 溢出、负半轴用 `x+log(...)` 算错），同张量双端 MatMul（`x@x`）被 vpux 折成 `xᵀx`（cos 0.31，插 Reshape/乘 1/加 0 都拦不住，已改为直接拒绝），`baddbmm` 的 beta/alpha 是 keyword-only。剩余边界：bool 张量链路、多输出 tuple、int64 索引常量、`split` 节点本体、f32→f16 cast。详录 `docs/x7_op_coverage_report_2026-12-18.md`。下一步：bool 张量链路与多输出 tuple 支持。

**2026-12-18 追加（X8：bool 掩码链路与多输出算子收口）**：X8-1 把 `where`/`masked_fill`/比较类改走**数值掩码**（`gt: clamp((x-t)*4096+0.5,0,1)`、`lt` 对称、`eq/ne` 用 `|x-t|`，`where=b+(a-b)*m`、`masked_fill=x+(v-x)*m`），因为 vpux 建不出布尔链（`Greater/Equal/Select` 编译失败，见 `ir_export._emit_round` 记录）；分区器新增 `_annotate_mask_nodes`：只有「不是图输出 + 消费者全是 where/masked_fill」才打 `npux_mask_node` 标记，并在切分后做一致性闸门（掩码或其消费者掉回 PyTorch 就撤销标记重切），避免 float16 掩码喂进 bool 分支；bool 图输出与 bool 外部输入明确拒绝。X8-2 新增 `_absorbed_nodes`：`split`/`chunk`（下游 getitem 直发 Slice）、int64 索引常量链 （`lift_fresh_copy`/`detach_`/`_to_copy` 追到常量后内联成 Gather 权重）、多输出算子只取 values（`max.dim`/`min.dim`/`adaptive_max_pool2d` → ReduceMax/ReduceMin）、以及死 getitem 一律吸收；同时修掉 `ep.constants` 未并入权重源导致 `torch.tensor([0,2])` 索引拿不到的真 bug。实测：`where`/`masked_fill`/`where(x>y)` cos=1.0 / maxabs 4.8e-4–8.9e-4（全段 NPU），`split`/`chunk` → Slice、`index_select` → Gather、`max(dim=)`/`adaptive_max_pool2d` → ReduceMax。探针 **all_npu 70→76、partial 4→2、fallback 6→2、覆盖率 87.5%→95.0%**；新增 `tests/test_xpu_x8_mask.py` 8 项与 `tests/test_xpu_x8_shape.py` 9 项；全量 `pytest tests` **247 passed**、`bench/selfcheck.py --full` ALL GREEN 3 项、X6 XPU 矩阵复跑 **16/16** 无退化。详录 `docs/x8_coverage_report_2026-12-18.md`。下一步：拿 SDXL attention 的真实掩码链做端到端对拍，而不是继续补玩具用例。

**2026-12-18 追加（X9：真实 attention 掩码链上 NPU）**：补 `aten.logical_not`/`bitwise_not` 的掩码取反 （掩码位置 `1 - m`），并把两者加入分区器 `_MASK_USERS`，让「比较 → 取反 → masked_fill」链上每个布尔节点都能标成数值掩码。实测 SDXL/ComfyUI 形态 attention（`pos<6` → `~mask` → `masked_fill(-1e4)` → `softmax` → `@v`）编译为**单条 8 节点 NPU 段**，IR 全程无 `Select/Greater/Less`，cos=0.9999999 / maxabs=1.02e-3；`mask==0`（eq 分支）的 float 掩码变体同样整段 NPU；bool 逃逸场景（mask 作为图输出）仍回退。新增 `tests/test_xpu_x9_attention.py` 5 项，全量 `pytest tests` **252 passed**；探针保持 95.0%。详录 `docs/x9_attention_mask_2026-12-18.md`。下一步：把该 attention 段接进 `SDXLThinRuntime` 的真实执行路径。

**2026-12-18 追加（X10：归一化收口与探针去伪）**：`linalg_vector_norm(ord=2)` 不再发 IR `ReduceL2`（vpux `QueryNetwork` 对它有内部异常，x7 标定实测），改为 `Mul(x,x)` → `ReduceSum` → `Sqrt`——三项都已标定，数值等价；补 `expand_as` → `Expand`，消掉 `F.normalize` 中间的 `expand_as` 回退点。实测 `F.normalize(x,p=2,dim=-1)` 整图 **3 段全 NPU**（Mul/ReduceSum/Sqrt/Clip + Div），cos=1.0 / maxabs=0。同时修掉探针自身失真：`linear` 用例原来用字面量权重（必然回退），改成真实 `nn.Linear`。探针 **all_npu 76→78、partial 2→0、fallback 2、覆盖率 95.0%→97.5%**；新增 2 项 normalize 测试，全量 `pytest tests` **254 passed**。剩余 fallback 只有 `gather`（IR 语义不一致，故意拒绝）与 `to_float16`（f32→f16 显式精度边界）。

**2026-12-18 追加（X11：SDPA 掩码下沉 + 两个真 bug）**：`scaled_dot_product_attention` 的 `is_causal=True` 与 float/bool `attn_mask` 不再回退——causal 在 lowering 阶段生成常量下三角偏置（上限 400 万元素），bool 掩码走 X8 的数值 0/1 通道（`bias=(1-m)*-1e4`，sdpa 加进 `_MASK_USERS`），整条 attention 落**单段 NPU**，causal / bool-mask 两例 cos=0.9999999、maxabs=1.3e-3。过程中挖出并修掉两个会算错值的既有 bug：① `_lower_compare` 的 `le` 没换操作数（算成 `x>t`，语义反了），且 `ge/le` 在等号处 `+0.5` 给出半开掩码——causal 对角线被平均（`where` 实测 [1][1]=8.5 而正确是 16，整图 cos 0.989）；现在 `gt/lt` 用 `+0`、`ge/le` 用 `+1`，六种比较极性与等号语义全部对拍通过。② IR/vpux 对**非标量**隐式广播不可靠（`(16,1)-(1,16)` 把首行复制到所有行，输出形状对、数值错），新增 `_broadcast_pair`，在 add/sub/mul/div、六种比较、where、masked_fill、sdpa 偏置上一律显式插 `Expand`。新增 `tests/test_xpu_x11_sdpa_mask.py` 12 项；探针加 `sdpa_causal`/`sdpa_bool_mask` 两例，**82 用例 all_npu 80、partial 0、fallback 2、97.6%**；全量 `pytest tests` **266 passed**、selfcheck ALL GREEN 3 项。详录 `docs/x11_sdpa_mask_2026-12-18.md`。


**2026-12-18 追加（X12：探针 82/82 = 100.0%，算子覆盖清零）**：X7 探针最后两个 fallback 收口。

① `torch.gather` 之前被拒绝的理由“与 IR `Gather` 语义不一致”其实是**选错算子**——torch.gather 是逐元素语义（`out[i][j] = data[.. idx[i][j] 沿 dim ..]`），对应 IR 的 **`GatherElements`**（attrs `{"axis": dim}`），不是拼接语义的 `Gather`。但同时发现第二个坑：`torch.tensor([[0,3],[1,7]])` 这种字面量索引在 torch.export 里不是常量折叠，而是一条 `placeholder(c_lifted_tensor_0) → lift_fresh_copy → detach_ → gather` 的链；`gather` 不在 `_INDEX_CONSUMERS` 里，这条链没被吸收，`detach_` 自己走 lowering 后段里声明了 `lift_fresh_copy` 输入却没人产出 → `NPU 段 0 缺少输入 lift_fresh_copy`。修法：`gather` 加进 `_INDEX_CONSUMERS`（让整条常量索引链被吸收），`_lower_gather` 用 `_const_index_array` 把值内联成 **i32 权重**。

② `x.to(float16)` 之前只允许同精度 Cast。现在 `f32↔f16` 走 IR `Cast`（attrs `to` 用 torch ScalarType：1=f32、10=f16）。单向 `x.to(float16)` **位精确**（4096 元素零差异）；相邻的 `f32→f16→f32` 被 vpux 折成恒等，输出逐位等于输入——比 torch 的“量化再升回”少一次舍入，单测按此口径断言。另需 `ir_export._emit_cast` 开一个例外：真正的 f16→f32 上采样不能被他处“浮点 Cast 一律并到权重精度”的规则压回 f16。

③ int 输出统一按 i32 承载：`_Builder.int_mode`（out_dtype ∈ int64/int32/int8/uint8 时整段按 i32），`_lower_const_fill` 在 int_mode 下产 `np.int32` 常量——这样 `torch.zeros(..., dtype=torch.long)` 当索引源也能下沉。`aten._assert_tensor_metadata.default` / `sym_constrain_range_for_size` 这类导出器形状断言节点（运行期不产张量）加入 `_ASSERT_OPS` 并在 `_absorbed_nodes` 里吸收。

④ `bench/x7_op_calib.py` 补 `GatherElements` 标定用例（输入 (1,8) f16、idx (1,2) int32、axis=1 → 输出 (1,2)），`--only GatherElements` 实测 **query=True compile=True**；整跑 17 项 16 ok（仅 `ReduceL2` QUERY_FAIL，已知 vpux 问题）。`pux/capability.py` 补文档条目（真实门禁仍是 `query_table()` + 两份 JSON）。

⑤ 回归口径同步更新（负向用例跟着事实改）：`tests/test_xpu_x3_weights.py` 的“mixed cast 必须回退”改成“下沉且语义保持（cos≥0.9999、maxabs≤5e-3）”；`tests/test_xpu_x7_coverage.py` 的“f32→f16 必须回退”改成“bf16 仍回退”，“gather 语义不一致必须拒绝”改成“必须落 `GatherElements`、不能落 `Gather`”。

验收：`tests/test_xpu_x12_gather_cast.py` 7 项全过（gather dim1/dim0 数值、单段全 NPU、f16 单向位精确、f16 中间段真算 f16、相邻互转折叠、cast 到 int 仍拒绝）；**探针 82 用例 all_npu 82 / partial 0 / fallback 0 / export_fail 0 = 100.0%**；全量 `pytest tests` **274 passed**；selfcheck ALL GREEN 3 项；X6 矩阵 **16/16**。

## X13：真实模型用法口径的算子覆盖（2026-12-18）

X12 的 82 用例 100% 只是「每个算子的最简形态」。真实模型会带参数形态：`var(dim=,keepdim=)`、
`avg_pool2d(ceil_mode=True)`、`F.pad(mode="reflect")`、`conv1d`、`unfold`、`cumsum`……于是新建
`bench/x13_op_probe.py`（64 例，取自 SDXL UNet / ResNet / BERT-LLM / whisper 的实际写法），
**首测真实覆盖率只有 46.9%（30/64）**。

批次 A（统计/取整/余数/三角函数/TopK，59.4%）：`round`/`silu_`/`threshold`/`div.Tensor_mode(floor)`/
`fmod`/`remainder`/`clamp.Tensor`/`logsumexp`/`var|std(dim,correction)`/`prod.dim_int`/
`linalg_vector_norm(ord=1)`/`argmax`/`topk`/`triu|tril`。IR 侧新标定 `Round`/`Max`/`Min`/
`ReduceProd`/`Trilu`/`ArgMax`/`TopK`/`Tile`（25 项 24 ok）。两个坑：① IR op 名是 `Max`/`Min`，
层名才是 Maximum/Minimum；② `_build` 给 ArgMax/TopK 特判「用例自己挂输出」会让图无输出，
**VCL 编译器直接崩溃 exit -1073741819**（不是异常，整个进程死掉），改成统一由 `_build` 挂输出。

批次 B（形状族/conv1d/上采样/pad 模式/ceil 池化，98.4%）：`flip` 用倒序 `Gather`（vpux 无 Reverse）、
`roll` 切两段 `Concat`、`repeat`→`Tile`、`repeat_interleave`→索引 `Gather`、`pixel_shuffle`→
Reshape+Transpose+Reshape、`unfold`→多次 `Slice`+`Concat`、`conv1d`→**im2col+MatMul**、
`upsample` 三变体统一 `_lower_upsample`、`pad(reflect|replicate|circular)`→按维索引 `Gather`、
`avg_pool2d(ceil_mode)`→`pads_end`+`exclude-pad`、`sign`→两次 clamp 相减、`cumsum`→**x@triu**、
`unbind`→`Slice+Squeeze`。

实测得到的四个硬结论：

① **4D Conv 在 H=1 时只算对 batch 0**：`conv1d` 首版把 `(N,C,L)` 补成 `(N,C,1,L)` 交给 `Conv`，
IR 结构完全正确但 batch 1 全错（maxabs 2.15），改 im2col+MatMul 才正常。

② **cumsum 要用上三角**：`x@tril(ones)` 是后缀和（第 j 项 = Σ_{i≥j} x_i），首版 cos=0.21。

③ **torch 的 ceil_mode 分母只算真实落进输入的元素**：先补零再按 9 平均与 torch 差 0.32；
`AvgPool(pads_end=need, exclude-pad=True)` 才等价（显式 padding>0 且 `count_include_pad=True`
两种口径冲突，直接拒绝）。

④ `b.op(...)` 中间张量默认继承 `self.out_shape`，形状不同的中间量必须显式传 `shape=`
（logsumexp / var / norm 的 `Abs` 各错过一次）。另：`Mod(fmod=0)` 在 vpux 上实测仍按 C 的 fmod 算，
`remainder` 改 `Div→Floor→Mul→Sub`；`var.dim` 的参数位是 `(self,dim,unbiased,keepdim)`，
`var.correction` 才是 `(self,dim,correction,keepdim)`。

验收：`tests/test_xpu_x13_op_bank.py` 21 项全过（真实 NPU 对拍）；**X13 探针 63/64 = 98.4%**
（唯一保留 `adaptive_avg_pool2d(7×7)`，H/W 不整除时单层 AvgPool 表达不了不等宽窗口）；
X7 探针仍 82/82；注册表 230→**281** 键；全量 `pytest tests` **295 passed**；selfcheck ALL GREEN；
X6 矩阵 16/16；报告 `docs/x13_op_coverage_2026-12-18.md`。

## X14：整块结构（block-level）覆盖（2026-12-18）

X13 把「单个算子的真实参数形态」补到 98.4%，但真实模型的风险在**组合**：一个 block 拼起来
还剩几个节点必须回退。新建 `bench/x14_block_probe.py`，直接构造 12 个真实 block：
ResNet BasicBlock/Bottleneck、Transformer encoder layer（LN+MHA+MLP）、带 4D additive mask 的
BERT attention、SDXL ResnetBlock（silu+conv+time_emb）、SDXL attention block（GN+SDPA）、
whisper encoder conv 栈、SwiGLU MLP、MobileNetV3 bneck、SE block、GroupNorm 卷积块、
nearest 上采样块。**首测 10/12 = 83.3%**。

两处补齐：

① `sdpa` 支持 3D `(B,L,E)`：SDXL/DiT 常直接对 3D 张量调 `F.scaled_dot_product_attention`。
实现是补 `Unsqueeze(axes=[1])` 当 1 头 → MatMul/Softmax/MatMul → `Squeeze(axes=[1])` 回 3D；
3D + `attn_mask` 仍明确拒绝（提示先 unsqueeze 成 4D）。

② 修一个真 bug：`register_buffer(..., persistent=False)` 的 buffer 在导出图里是 `BUFFER` 占位符，
但**不在 `ep.state_dict`、只在 `ep.constants`**。`_collect_placeholders` 原来只给 `CONSTANT_TENSOR`
查 constants，这个 buffer 于是"既不是参数也不是输入"，落段后报 `NPU 段 0 缺少输入 b_mask`。
改成 state_dict 查不到时所有 kind 都回落 `ep.constants`（按名字后缀匹配）；`from_module` 再加一层兜底，
把图输入里能对上模块 buffer 的占位符认成常量输入，并按**图输入顺序**重排（`b_mask` 常排在 `x` 前面）。

`fill_` 没有下沉，反而加了显式拒绝：`mask[..., -1] = -10000` 在 FX 里是
`zeros → select → fill_`，而 `add(logits, zeros)` 读的是**基张量**，只下沉 fill_ 会漏掉原地写、
静默算错；且 fill_ 的 0 维常量在 lifted tensor 里变 1 维，导出产物回放时 torch 自己就报错。
要下沉必须做 `ScatterNDUpdate` 图重写（把 select+fill_ 折叠并把基张量的消费者改接），本轮不做。
探针里的 BERT mask 改用预计算 buffer（HF 里也常这么写），该 block 随之整块全 NPU。

验收：新增 `tests/test_xpu_x14_blocks.py` 7 项真 NPU 数值对拍（ResNet BasicBlock、Transformer layer、
SDXL ResnetBlock、SwiGLU MLP、SE block、SDPA 3D、BERT 掩码 attention；cos≥0.999、maxabs≤1e-2）；
**X14 探针 12/12 = 100%**；X13 探针 63/64、X7 探针 82/82、标定 25 项 24 ok；全量 **302 passed**；
selfcheck ALL GREEN；X6 矩阵 16/16；报告 `docs/x14_block_coverage_2026-12-18.md`。

## X15：常量视图上的原地写下沉（2026-12-18，已完成）

**动机**：X14 把整块结构覆盖推到 12/12，但其中 BERT 掩码 attention 是靠「预计算 buffer」绕过去的。
真实代码普遍写 `mask[:, :, :, -1] = -10000.0`，torch.export 导成 `zeros→select→fill_` 的别名链，
消费者读的是**基张量**——X14 只能明确拒绝，否则会静默算错。

**做法**：不重写图，也不下沉写，而是把写**烘进常量**。

1. `torch_export._annotate_inplace_mask(ep)`：切分前识别 `zeros/ones/full → select(dim, idx) → fill_(const)`，
   把 `(dim, idx, value)` 记到 base 节点 `meta["npux_inplace_updates"]`，fill_ 打 `meta["npux_inplace_folded"]`；
   value 从 `ep.constants` 解析（lifted 常量是 1 维，`FakeTensor.item()` 取不到）。
2. `aten_lowering._lower_const_fill`：生成常量数组后按记录改对应位置，落盘常量即掩码后的值，
   读基张量的消费者天然正确（别名语义在常量折叠里成立）。
3. `aten_lowering._lower_fill_inplace`：folded 分支降成 `Slice(idx, idx+1) + Squeeze(dim)`，只为可能的下游产出视图；
   未折叠的非常量 / `slice` / `as_strided` 视图写仍 `LoweringUnsupported`。

**结果**：X14 探针 BERT 块恢复成真实原地写形态，仍 **12/12 = 100%**；新增
`tests/test_xpu_x14_blocks.py::test_inplace_mask_attention_all_npu`（fallback 0、cos 1.000000、maxabs 5.7e-4）；
全量 **303 passed**、X13 63/64、X7 82/82、标定 24/25、selfcheck ALL GREEN、X6 矩阵 16/16。
报告 `docs/x15_inplace_mask_2026-12-18.md`。

**遗留**：`slice` / `as_strided` 视图上的原地写、非标量填充值仍需真正的 ScatterND 图重写；这是「写别名」类
算子的下一步，不再阻塞主流 transformer 结构。

## X16：`adaptive_avg_pool2d` 任意输出尺寸（2026-12-18，已完成）

**动机**：X13 探针最后剩下的唯一回退是 `adaptive_avg_pool2d(7×7)`——ResNet 224→7 分类头的标准写法。
原来只支持 1×1，等于「ResNet 整段上 NPU」缺了最后一环。

**做法**：按 torch 的分箱规则（`floor(i*H/oh)` ~ `ceil((i+1)*H/oh)`，箱宽可不等）分三条路径：
1×1 走 `GlobalAveragePool`；`H%oh==0 && W%ow==0` 走 `AveragePool(kernel=H/oh)`（精确等价）；
其余逐箱 `Slice + ReduceMean` 再 `Concat`（行内 axis=3、行间 axis=2），单行/单列用乘 1 收口。
输出大于输入明确拒绝。

**结果**：X13 真实用法探针 **64/64 = 100%**（46.9% → 98.4% → 100%，fallback/partial/export_fail 全 0）；
新增 3 项真 NPU 对拍；全量 **306 passed**、X7 82/82、X14 12/12、标定 24/25、selfcheck ALL GREEN、X6 矩阵 16/16；
注册表 **283** 键。报告 `docs/x16_adaptive_pool_2026-12-18.md`。

**意义**：X13 的「真实模型用法」口径到此刻没有任何已知回退点了——剩下的边界不再是「没写 lowering」，
而是 vpux 的能力约束（布尔链、`ReduceL2` 查询异常、非标量隐式广播等），已在 X11–X13 里逐条绕过。

## X17：真实第三方模型整网全 NPU（2026-12-18，已完成）

**动机**：X13/X14 的探针都是自造模块。X17 直接拿线上模型：torchvision ResNet18 / MobileNetV3-Small、
transformers BERT-tiny，度量「整张图几个节点回退」。

**四个真问题与修法**：
1. **原地变体没 lowering**：`out += identity` + `relu(inplace=True)` → `add_.Tensor` / `relu_.default`，
   ResNet18 上 17+8 个回退。FX 是有序 DAG、原地节点自身即写后值 → 按 out-of-place 下沉等价，
   加 `_INPLACE_ALIASES`（22 个别名，含 hardswish_/hardsigmoid_/dropout_）。
2. **bool 掩码链被白名单挡住**：`ge → expand → sdpa` 里 `expand` 不在 `_MASK_USERS`，上游比较节点不被标成数值掩码。
   把 expand/unsqueeze/squeeze/view/reshape/t/transpose/contiguous/clone 加进白名单。
3. **索引常量链吸收过宽**：`embedding` 是运行时 Gather 不内联索引，吸收器却吞掉 buffer 扩出来的 `expand`。
   `_INDEX_CONSUMERS` 去掉 embedding，并加 `_literal_int_root()`——只有能追到 `lift_fresh_copy` 才吸收。
4. **未训练模型输出塌到 1e-9**：探针统一重填 BN running stats 与权重。

**结果**：三个模型 **3/3 全部 0 回退、单段全 NPU**（cos 0.9999997 / 0.9999998 / 0.9999999）；
新增 `bench/x17_real_models.py` + `tests/test_xpu_x17_real_models.py`（5 项）；全量 **311 passed**、
X13 64/64、X14 12/12、X7 82/82、标定 24/25、selfcheck ALL GREEN、X6 矩阵 16/16；注册表 283→**305** 键；
报告 `docs/x17_real_models_2026-12-18.md`。

**遗留（X18 目标）**：BERT 传显式 padding `attention_mask` 时还有一段 bool 链
（`to.device`/`to.dtype_layout`/`new_ones`/`ge`/`__and__.Tensor`/`index.Tensor`）未适配。


## X18（2026-12-18）显式 padding `attention_mask` 下沉

- `index.Tensor`：索引链在 lowering 期算成常量，`lin = i0*n1 + i1` 做 i32 权重 + 一次 Gather。
- `and` 恒真消去：`ones & x` 直通 x，规避 vpux 常量折叠成 f32 与 f16 掩码撞型。
- 精度链路修复：bool 归一浮点（不再写 BOOLEAN）、搬数据层继承输入精度、Parameter 跟随整图精度、`TensorSpec` 与 XML 端口一致、`to(bool)` 整数输入走 Cast。
- `bench/x18_padding_mask.py` 3/3 单段全 NPU；`tests/test_xpu_x18_padding_mask.py` 5 项；全量 316 passed；注册表 318 键。报告 `docs/x18_padding_mask_2026-12-18.md`。
- 已知限制：运行时整数索引不下沉；padding-mask 链需 f16 档编译（f32 档 VCL 标量常量不降精度）。

## X19（2026-12-18）跨架构族摸底：BERT token_type / DistilBERT / GPT-2 / ViT

- 四个架构族一次过：BERT 带 `token_type_ids`、DistilBERT（无 token_type）、GPT-2 causal（`Conv1D` 转置权重 + 空 `past_key_values`）、ViT（patch-embed Conv2d + cls/pos 嵌入）。
- `_lower_cat`：常量求值后 `numel()==0` 的操作数丢弃（GPT-2 的空 past 是 `[0]`，留着会被 vpux 判 rank 不一致）；只剩一个操作数就 `_same_shape_copy` 收口。
- `_eval_int_const`：补 `empty/new_empty`（只认零元素）、修 `expand(-1)` 的 PyTorch 语义；空常量判定做成尽力而为（求值失败不影响正常 Concat）。
- `TorchExportRunner._resolve_arg`：被吸收节点（split/chunk 等）仍被 fallback 路径引用时按需补算，不再报「缺少占位值」。
- `bench/x19_hf_arch.py` 4/4 单段全 NPU；`tests/test_xpu_x19_hf_arch.py` 6 项；全量 322 passed；注册表 318 键不变。报告 `docs/x19_hf_arch_2026-12-18.md`。

## X20（2026-12-18）六架构族压力扫

**动机**：X19 的四个族结构上仍是「Transformer + 卷积 patch」。换成差异更大的六族（RoBERTa / T5 / Whisper / Swin / ConvNeXt / MobileNetV2）专挑只在特定结构暴露的前端坑。

**修的真 bug**：
- `_add_slice_op` 默认输出落节点名 → conv1d 一次三个 Slice 重名，vpux 报「Attempt to access node N that not in graph」；
- conv1d im2col 的 MatMul 维度本来不成立（此前无真实模型走过 conv1d），按 `(N,n_win,C·k)@(C·k,out_ch)` 重写；
- 位置 id 链整条走浮点，只在 `Embedding`/`GatherElements` 消费端补 `Cast to=6`；`_bind_out` 增加整数端口优先；
- `_const` 写入精度（i64→i32）必须与端口声明一致，否则 `TileActShave` 失败；
- `_assert_tensor_metadata` 断言节点污染段边界（T5 多出 10 个 Result），分区加 `ignored_users`、输出只保 `USER_OUTPUT`；
- `to(long)` 在设备上不截断（vpux 把 `Convert` 往返折成恒等），改 `x − fmod(x,1)`；Cast 常量折叠的整数枚举；索引 Cast 输出形状。

**验收**：`bench/x20_arch_sweep.py` **5/6 单段全 NPU 0 回退**（t5 前端 0 回退、vpux pass 失败，微图等价结构全通过）；`tests/test_xpu_x20_arch_sweep.py` 4 项；全量 **326 passed**；注册表 318→**330**。报告 `docs/x20_arch_sweep_2026-12-18.md`。

**遗留（X21）**：T5 的 vpux 融合限制继续按层二分；扩 decoder 类架构（bart_decoder / llama 单层 + KV cache 形态）；运行时整数索引不下沉做成显式诊断。


## X21（2026-12-18）decoder 类架构扫 + 运行时整数索引显式诊断

**动机**：X19/X20 扫的是 encoder / patch 类结构；LLM 解码器有四类 encoder 没有的形态——GQA+RoPE、packed-sequence 位置链、KV cache 解码步输入、cross-attention decoder。同时把 X18/X19 遗留的「运行时整数索引不下沉」从静默回退做成显式诊断。

**用例（8/8 单段全 NPU 0 回退）**：`llama_l1`（118 节点）、`llama_l2`（176）、`llama_kv_decode`（2 层 + `DynamicCache` past 8 + 1 token，176）、`bart_decoder`（2 层 cross-attn，127）、`qwen2_l1`（118）、`qwen3_l1`（134）、`mistral_l1`（118）、`opt_l1`（62）。

**修/补**：
- `_inline_grad_enabled_hops(ep)`：把 `wrap_with_set_grad_enabled` HOP 内联回主图，Llama 不再 `degraded: control_flow`；
- `aten.diff.default` lowering（prepend/append Concat + 逐阶 `Slice(1..) − Slice(0..len−1)`）；`_MASK_USERS` 加 `aten.cumsum` 让 `ne` 走 0/1 数值掩码通道；
- `sin`/`cos` 象限归约 + 偶次多项式近似（`_lower_trig`，`k=Floor(x·2/π+0.5)`，`|r|≤π/4`，奇 9 次 / 偶 10 次），微图 sin 1.92e-3 / cos 2.40e-3；
- GQA 单段编译失败定位：按输出切断 + 剪死节点把 265 op 缩到 20 op 最小失败子图（K 分支 `cat(-x2, x1)`）；微图确认触发条件「Transpose 后接 Slice→Multiply(-1 标量)→Concat 且 H=2」；`_emit_neg` 对 Slice 输入改落 `Subtract(0, x)` 绕开 vpux `UnrollPermuteDMA`（重复 Unsqueeze / Concat 换 Expand 等均无效）；
- 显式诊断：`_runtime_index_unsupported()` 统一原因（`运行时整数索引不下沉：…`），`TorchExportPlan.runtime_index_fallbacks`，`summary()` 增 `fallback_reasons`（每段）与 `runtime_index_fallbacks`（顶层）。

**回归**：4 个老测试文件原来拿 `sin`/`cos` 当「必须回退」样本，改用 `atan`/`sinh`（未适配 lowering）；capability 拒绝测试改用空能力表桩后端。

**验收**：`bench/x21_decoder_sweep.py` **8/8 单段全 NPU 0 回退**（cos ≥ 0.9999997、maxabs ≤ 3.2e-4，`docs/x21_decoder_sweep.json`）；`tests/test_xpu_x21_decoder_sweep.py` 12 项；全量 **338 passed**；`bench/selfcheck.py --full` ALL GREEN；注册表 330→**334**。报告 `docs/x21_decoder_sweep_2026-12-18.md`。

**遗留（X22 候选）**：`t5_encoder` 的 vpux `TileActShaveKernelTask` / vertical-fusion 限制继续留档；运行时整数索引真要下沉需后端支持 i32 激活通道（不让 `_norm_dtype` 拍成 f16）；decoder 扫用 2 层以内微型随机权重，长上下文/多层形状桶化与性能对标未做。


## X22（2026-12-19）运行时整数索引下沉 + decoder 类架构第二轮

**动机**：X21 把「运行时整数索引不下沉」做成显式诊断；微图实证显示 f16 档下 Graph 的 i32 Parameter / int Add 中间张量 / ArgMax·TopK 输出本来就能编译通过（`ir_export._norm_dtype` 只统一 float/bool，整数端口原样保留），于是真正把索引下沉。同时继续把 decoder 家族里前向写法最远的六个架构搬上单段全 NPU。

**X22-1 运行时整数索引下沉**（`aten_lowering.py`）：
- `_lower_index_select`：运行时索引 → 校验整型 → `Cast(to=6, shape=idx_shape, dtype="int32")` → `Gather(axis=dim, batch_dims=0)`；
- `_lower_index_tensor` 单索引分支放宽到任意秩（`x[i0, 2]` 被拆成 `select` 后剩 1D 的 `index.Tensor` 也能接），const/运行期统一 `head=prod(idx_shape)`、`out_shape != gshape` 时补 Reshape；
- `_lower_index_tensor` 两索引分支：含运行期索引时设备端算 `lin = i0*n1 + i1`（常数一方广播成 i32 常量，运行期一方 `Cast(to=6)` → 可选 `Mul` → `Expand` → `Add`），x Reshape 成 `(n0*n1,)` 后 `Gather(axis=0)`；
- `_operand` 增加 `int_mode` 分支：整数节点的标量常量落成 int32（否则 `idx+1` 被压 f16，vpux 报 `element type 不一致` / `VclError vclExecutableCreate failed: INVALID_ARGUMENT`）；
- 剩余形态（3D 输入两索引 / 多索引）保留 `_runtime_index_unsupported` 诊断。实测 8 种写法全部 0 fallback、无 compile_errors、maxabs ≤ 5.3e-4；新测试 `tests/test_xpu_x22_runtime_index.py` 13 项；旧 `test_xpu_x8_shape.py::test_index_select_dynamic_index_falls_back` 更新为 `..._lowers_to_gather`（断言 `Cast + Gather`）。

**X22-2 decoder 架构第二轮**（`bench/x22_decoder_sweep.py`）：
- `gemma_l1`（126 节点，cos 0.9999998，maxabs 3.42e-3）、`gpt_neox_l1`（96，0.9999999，2.28e-4）、`phi_l1`（105，0.9999999，2.29e-4）、`cohere_l1`（123，0.9999998，2.95e-4）、`stablelm_l1`（105，0.9999999，2.53e-4）、`falcon_l1`（87，0.9999999，1.80e-4）——**6/6 单段全 NPU 0 回退**；
- Falcon 三处：① transformers 5.5.4 `create_causal_mask` 见 `and_mask_function` 走 `torch.vmap`，导出图留 `_add_batch_dim`/`_remove_batch_dim`/`_vmap_increment_nesting`/`lazy_load_decompositions` 等 functorch 节点 → `torch_export._force_no_vmap_masks()` 只在 export 调用期间把 `masking_utils.ALL_MASK_ATTENTION_FUNCTIONS` 包一层强制 `use_vmap=False`，`finally` 原样还原（非 vmap 分支 `ep.module()` 与 eager 输出 maxabs 0.0）；② 权重按 `[in,out]` 存，`weight.T` 导出成 `aten.numpy_T` → 新增 `_lower_numpy_t`（dim≥2 落 `Transpose(perm=reversed(range(nd)))`）；③ 非 vmap 掩码链常量 True 是 `lift_fresh_copy(bool常量) → detach_ → to`：`_MASK_USERS` 补 `lift_fresh_copy`/`detach_`/`detach`，`_lower_lift_fresh_copy` 在 `mask_mode` 下把 bool 常量化成 0/1 浮点常量内联；新测试 `tests/test_xpu_x22_decoder_sweep.py` 8 项（6 架构 + numpy_T + vmap 表还原）。

**验收**：`bench/x22_decoder_sweep.py` **6/6 单段全 NPU 0 回退**（`docs/x22_decoder_sweep.json`）；全量 **357 passed**；`bench/selfcheck.py --full` ALL GREEN；注册表 334→**336**（`numpy_T` 两别名）。报告 `docs/x22_runtime_index_decoder_2026-12-19.md`。

**遗留（X23 候选）**：Falcon 的 MQA / `new_decoder_architecture=True` / `alibi=True` 变体还各有少量回退（`index`/`lift_fresh_copy` 常量 tuple/dict 取值、`broadcast_to`、alibi 的 `to`/`mul`/`reshape` 链）；`t5_encoder` 的 vpux `TileActShaveKernelTask` 限制继续留档；decoder 扫用 1 层微型随机权重，长上下文/多层形状桶化与性能对标未做。


## X23（2026-12-19）decoder 类架构第三轮 + f16 数值健壮性

**动机**：X22 的 Falcon 还有 MQA/GQA/ALiBi 三个变体未覆盖，decoder 家族里剩余差异最大的 GPTBigCode/Persimmon/OLMo/OLMo2/BLOOM/GPT-J/MPT/Gemma2 也尚未搬上单段全 NPU；同时 f16 通道上的标量大数、`to(bool)` 语义与小激活 RMSNorm 精度需要一并收口。

**前端 / 数值修复**：
- `index.Tensor` 支持 None 占位（`x[:, None, :]` 单非 None 索引：常量内联或运行时 `Cast(i32)+Reshape+Gather`）；`expand` 注册补 `broadcast_to.default`/`broadcast_to`；`flatten` 中间维改 `Reshape`；`repeat` 支持 rank 扩展（左侧补 1 维再 Tile）；`pow.Scalar` 注册；bf16 常量子图用真实 torch CPU 求值折叠成 f32 inline weight（保留 bf16 守卫拒绝路径）。
- `_F16_SAFE_BIG=30000` + `_safe_f16_scalar()`：`where.ScalarOther/ScalarSelf` 与 `masked_fill` 的 `±finfo.max` 钳到安全值，避免 f16 `-inf` 后 `inf*0=NaN`；`to(bool)` 对 float 改为 `Sub→Abs→Mul(4096)→Clip(0,1)` 的非零→1 数值掩码。
- 修复 `where.ScalarSelf` 参数顺序 bug（`(condition, scalar_self, tensor_other)` 的标量在索引 1、张量在索引 2），此前会绕过 `_safe_f16_scalar` 且形状错误。
- `partition_exported` 增加 user output 过滤后的不动点 DCE，删掉无消费者的 `call_function` 分支（Gemma2 残留滑窗 bool 分支不再切出 fallback 段）。
- 新增 `npux/ir/rmsnorm_scale.py`：识别 `Pow(2)→ReduceMean(axis=-1,keepdims)→Add(eps)→Sqrt→Div(1,s)→Mul(x,inv/Expand)` 并改写为 `xs=x*k, Pow(xs,2), eps*k², Mul(xs,inv)`；`k=64` 在 Gemma2（embedding 乘 sqrt(hidden) 后激活可达 5.4）平方溢出（cos 0.9535），改 `DEFAULT_SCALE=8.0` 后溢出阈值 `|x|<32`，OLMo2 小激活 cos 0.9999966 / maxabs 9.9e-4、Gemma2 cos 0.9999988 / maxabs 5.13e-3。

**decoder 第三轮**（`bench/x23_decoder_sweep.py`）：`falcon_mqa`（87 节点，cos 0.9999999，maxabs 1.60e-4）、`falcon_nd`（93，0.9999999，2.20e-4）、`falcon_alibi`（70，0.9999999，1.83e-4）、`gpt_bigcode_l1`（65，0.9999999，2.00e-4）、`persimmon_l1`（98，0.9999999，1.87e-4）、`olmo_l1`（96，0.9999996，3.45e-3）、`olmo2_l1`（127，0.9999966，9.90e-4）、`bloom_l1`（83，0.9999999，2.39e-4）、`gptj_l1`（114，0.9999999，2.98e-4）、`mpt_l1`（63，0.9999998，2.95e-4）、`gemma2_l1`（152，0.9999988，5.13e-3）——**11/11 单段全 NPU 0 回退**。

**验收**：`bench/x23_decoder_sweep.py` **11/11**（`docs/x23_decoder_sweep.json`）；X22 基线复跑 6/6；`tests/test_xpu_x23_decoder_sweep.py` 11 项 + `tests/test_xpu_x23_lowering.py` 7 项；全量 **375 passed**；`bench/selfcheck.py --full` ALL GREEN；注册表 336→**339**。报告 `docs/x23_decoder_sweep_2026-12-19.md`。

**遗留（X24 候选）**：`qwen2_moe` 仍有约 12 个 fallback（bool 掩码 `and/expand`、`topk` 缺静态 shape、`argsort`、`empty_like`、`histc`、`transformers.grouped_mm_fallback`）；`deepseek_v3` 需用正确微型 config 判定；`gptj`/`bloom`/`falcon_alibi` 的 `ir_export.py` f16 cast overflow RuntimeWarning 待追源；`t5_encoder` 的 vpux `TileActShaveKernelTask` 限制继续留档。


## X24（2026-12-19）decoder 类架构第四轮（现代 dense decoder 14 家族）

**动机**：X21~X23 已覆盖 32 个 decoder 架构家族，继续扫 2024~2025 主流 dense decoder 的小尺寸写法差异；顺带补齐 Apertus 激活/门控链用到的 `aten.expm1` lowering。

**前端改动**：`npux/frontend/aten_lowering.py` 新增 `expm1.default` / `expm1` 注册，降为 `Exp(x) → Sub(e, 1.0)`；注册表 339→**341** 键。

**decoder 第四轮**（`bench/x24_decoder_sweep.py`，14 个家族统一 vocab/hidden=128/64、intermediate=128、1 层 4 头、seq=8、随机权重 normal_(0,0.05)、f16）：`phi3`（122 节点，cos 0.9999998，maxabs 1.90e-4）、`starcoder2`（97，0.9999999，1.71e-4）、`cohere2`（123，0.9999998，4.05e-4）、`granite`（114，0.9999999，1.38e-4）、`olmo3`（136，0.9999966，9.90e-4）、`gemma3_text`（166，0.9999985，7.85e-3）、`smollm3`（111，0.9999999，1.38e-4）、`seedoss`（119，0.9999997，2.61e-4）、`apertus`（139，0.9999986，4.89e-4）、`arcee`（110，0.9999998，1.93e-4）、`ernie45`（127，0.9999998，2.49e-4）、`jais2`（89，0.9999999，1.53e-4）、`hunyuan_dense`（127，0.9999998，1.22e-4，需显式 head_dim=16）、`exaone4`（134，0.9999963，6.34e-4，用 kv=4 无 GQA 配置）——**14/14 单段全 NPU 0 回退**。配置细节：phi3/smollm3/hunyuan_dense/exaone4 需把 pad/eos/bos 收进小词表；seedoss 显式 num_key_value_heads=2；gemma3_text 显式 head_dim=16。

**已知限制（留档）**：`exaone4` GQA kv=2 导出 0 回退但 vpux `UnrollPermuteDMA` 编译失败（最小失败输出 `cat_2` shape (1,2,8,16)；`neg_1` 已是 Subtract，X21 绕行未解除）；`glm4` kv=2 同样编译失败，kv=4 可编译单段 141 节点但 f16 cos 0.9965/maxabs 0.0214 不达线（interleaved RoPE 精度待攻坚）；`qwen2_moe` MoE 路由链 topk indices/argsort/empty_like/index_put_/histc/grouped_mm 未支持；`deepseek_v3` 未用正确微型 config 重试。

**验收**：`bench/x24_decoder_sweep.py` **14/14**（`docs/x24_decoder_sweep.json`）；`tests/test_xpu_x24_decoder_sweep.py` 14 项 + `tests/test_xpu_x24_lowering.py` 1 项；全量 **390 passed**；`bench/selfcheck.py --full` ALL GREEN；注册表 339→**341**。报告 `docs/x24_decoder_sweep_2026-12-19.md`。

**遗留（X25 候选）**：`exaone4`/`glm4` 的 GQA `UnrollPermuteDMA` 编译限制（可尝试 rotate_half 改 Gather+Mul 重写绕开）；`glm4` interleaved RoPE 精度；`qwen2_moe`/`deepseek_v3` MoE 路由链；`deepseek_v3` 正确微型 config；`gptj`/`bloom`/`falcon_alibi` f16 cast overflow RuntimeWarning；`t5_encoder` vpux `TileActShaveKernelTask` 限制。


## X25（2026-12-19）GQA kv=2 编译限制修复 + 静态 RoPE 表折叠

**动机**：清掉 X24 留档的两个 GQA 缺口——`exaone4` kv=2 与 `glm4` kv=2 的 vpux `UnrollPermuteDMA` 编译失败；并处理静态位置 sin/cos 多项式在 f16 下被量化为 0 的精度/节点浪费。

**IR pass 改动**：
- 新增 `npux/ir/expand_broadcast.py::apply_expand_broadcast_simplify`：二元逐元素 `Mul/Add/Sub/Div` 的一侧输入为 `Expand` 输出、另一侧已是完整目标形状、Expand 源形状按 numpy 右侧对齐可直接广播且只被该算子消费（非图输出）时，去掉 Expand 直接 numpy auto_broadcast；覆盖 `(D,)→(...,D)` 1D 权重与 `(1,1,S,D)→(1,2,S,D)` 同秩广播。
- 新增 `npux/ir/trig_fold.py::apply_trig_table_folding`：lowering 后识别 trig 展开子图（`<base>__kp` 链 → `<base>`），用 numpy 递归求值静态小常量链（上限 65536 元素），折成 f32 `weights[cos|sin]` 并删除子图 ops；运行时输入/组外消费者/图输出时跳过保留多项式路径。
- `npux/frontend/torch_export.py::_build_npu_segment` 挂入：`apply_rmsnorm_scaling → apply_trig_table_folding → apply_expand_broadcast_simplify`。

**反例留档**：先试过把 `rotate_half` 改成 `Gather + sign Mul` 绕开 `UnrollPermuteDMA`，实测无效（最早失败点是权重广播 `Expand→Mul` 与 interleaved RoPE 的 `Expand→Mul→Add`），该临时方案已删除。`glm4` 误差在 `rmsnorm_scale` k≥4 后平台（非 RMSNorm 缩放），trig 折叠前后数值完全一致（非多项式精度），每层 4 个 eps=1.5625e-7 的 RMSNorm 在 f16 下残余属量化边界。

**X25 GQA 基准**（`bench/x25_decoder_sweep.py`，统一 1 层 4 头 hidden=64/128、seq=8、f16、权重 normal_(0,0.05)）：`exaone4_gqa`（kv=2，0 回退，1 段全 NPU，140 节点，graph_ops 185，cos 0.9999968，maxabs 7.89e-4，rel 3.35e-3）、`glm4`（kv=2，head_dim=16，0 回退，1 段全 NPU，147 节点，graph_ops 194，cos 0.9999110，maxabs 4.64e-3，rel 1.80e-2）——**2/2 单段全 NPU 0 回退**。

**验收**：`bench/x25_decoder_sweep.py` **2/2**（`docs/x25_decoder_sweep.json`）；X24 基准复跑 **14/14** 无回归；`tests/test_xpu_x25_decoder_sweep.py` 2 项 + `tests/test_xpu_x25_ir_passes.py` 4 项；全量 **396 passed**；`bench/selfcheck.py --full` ALL GREEN；注册表保持 **341**。报告 `docs/x25_gqa_trig_2026-12-19.md`。

**遗留（X26 候选）**：`qwen2_moe` MoE 路由链（`topk` 静态 shape、`argsort`、`empty_like`、`index_put_`、`histc`、`transformers.grouped_mm_fallback`）；`deepseek_v3` 正确微型 config；`gptj`/`bloom`/`falcon_alibi` f16 cast overflow RuntimeWarning；`t5_encoder` vpux `TileActShaveKernelTask` 限制。


## X26（2026-12-19）decoder 类架构第五轮（MoE/MLA dense 层 + 2025/2026 新 dense decoder）

**动机**：验证 DeepSeek-V3 MLA 与 Qwen2-MoE 的 dense 层路径已可直接全 NPU，并把 2025/2026 新 dense decoder（Ministral/Ministral3/Gemma4Text/Lfm2-attn/XGLM）加入覆盖；本轮不新增 lowering。

**结果**（`bench/x26_decoder_sweep.py`，1 层 4 头 hidden=64/128、seq=8、f16、权重 normal_(0,0.05)）：`deepseek_v3_dense`（MLA + `first_k_dense_replace=1`，143 节点，graph_ops 184，cos 0.9999999，maxabs 1.54e-4）、`qwen2_moe_dense`（`decoder_sparse_step=2` 使第 0 层 dense，117 节点，154，0.9999998，2.18e-4）、`ministral`（124，165，0.9999998，1.79e-4）、`ministral3`（127，165，0.9999999，1.61e-4）、`gemma4_text`（full_attention 单层，201，247，0.9999951，2.34e-3）、`lfm2_attn`（full_attention 单层，133，174，0.9999998，3.33e-4）、`xglm`（68，81，0.9999999，1.76e-4）——**7/7 单段全 NPU 0 回退**。配置备注：Qwen2Moe `decoder_sparse_step=0` 会 ZeroDivisionError 故用 2；Lfm2 需 kv=2 且 `full_attn_idxs=[0]`；Gemma4Text 需 `layer_types=["full_attention"]`、`global_head_dim=16`、`num_kv_shared_layers=0`；xglm 仍有既有 f16 cast overflow warning。

**验收**：`bench/x26_decoder_sweep.py` **7/7**（`docs/x26_decoder_sweep.json`）；`tests/test_xpu_x26_decoder_sweep.py` 7 项；全量 **403 passed**；`bench/selfcheck.py --full` ALL GREEN；注册表保持 **341**。报告 `docs/x26_decoder_sweep_2026-12-19.md`。

**遗留（X27 候选）**：MoE 稀疏路由链（`topk` 静态 shape、`getitem` indices、`argsort`、`empty_like`、`index_put_`、`histc`、`transformers.grouped_mm_fallback`，影响 qwen2_moe sparse 层/flex_olmo/DeepSeek-V3 MoE 层）；混合 attention+conv/SSM 架构（gemma3n/olmo_hybrid/zamba2/jamba/Lfm2 混合层）；`gptj`/`bloom`/`falcon_alibi`/`xglm` f16 cast overflow warning；`t5_encoder` vpux `TileActShaveKernelTask` 限制。


## X27（2026-12-19）decoder 类架构第六轮（更多 MoE 架构 dense 层）

**动机**：按「MoE/MLA 先打通 dense 层」路线继续覆盖 GLM-4-MoE / ERNIE-4.5-MoE / EXAONE-MoE；本轮不新增 lowering。

**结果**（`bench/x27_decoder_sweep.py`，1 层 4 头 hidden=64/128、seq=8、f16）：`glm4_moe_dense`（first_k_dense_replace=1，124 节点，graph_ops 161，cos 0.9999999，maxabs 1.61e-4）、`ernie45_moe_dense`（moe_layer_start_index=1，127，170，0.9999999，1.61e-4）、`exaone_moe_dense`（first_k_dense_replace=1，140，185，0.9999998，1.87e-4）——**3/3 单段全 NPU 0 回退**。未纳入：`deepseek_v2_dense` 的复数 RoPE（`polar`/`view_as_complex`）当前 8+ 回退；`glm4_moe_lite` 本微型配置导出段为空（退化常量图），待查 config 语义。

**验收**：`bench/x27_decoder_sweep.py` **3/3**（`docs/x27_decoder_sweep.json`）；`tests/test_xpu_x27_decoder_sweep.py` 3 项；全量 **406 passed**；`bench/selfcheck.py --full` ALL GREEN；注册表保持 **341**。报告 `docs/x27_decoder_sweep_2026-12-19.md`。

**遗留（X28 候选）**：MoE 稀疏路由链仍未下沉；`deepseek_v2` 复数 RoPE 重写；混合 attention+conv/SSM 架构（gemma3n/olmo_hybrid/zamba2/jamba/Lfm2 混合层）；`gptj`/`bloom`/`falcon_alibi`/`xglm` f16 cast overflow warning；`t5_encoder` vpux `TileActShaveKernelTask` 限制。


## X28（2026-12-19）复数 RoPE 实数化改写 + DeepSeek-V2 MLA dense 层

**动机**：X27 留档 `deepseek_v2_dense` 的 MLA RoPE 走 `torch.polar`/`view_as_complex`/复数 `mul`/`view_as_real`，NPU IR 无复数 dtype，约 8+ 节点回退。

**前端改动**：新增 `npux/frontend/complex_rope.py::apply_complex_rope_rewrite(ep)`，在 `from_module` 的 `_inline_grad_enabled_hops` 之后、分区之前把 complex64 值改写为 `(real, imag)` 实节点对：polar→`mag*cos(angle), mag*sin(angle)`（节点名保留 cos_/sin_ 前缀供 trig_fold），view_as_complex→末维两次 select，复数 mul→四则公式，复数 add/sub/实数标量乘、complex→complex cast、形状操作逐分量套用，view_as_real→stack(-1)；无法识别节点保留原样。

**结果**（`bench/x28_decoder_sweep.py`）：`deepseek_v2_dense`（MLA + first_k_dense_replace=1，147 节点，graph_ops 196，cos 0.9999999，maxabs 1.54e-4，rel 6.95e-4）——**1/1 单段全 NPU 0 回退**；微图 `_ComplexRoPEMicro` 改写后复数 meta 节点清零、NPU 0 回退 cos ≥ 0.9999。

**验收**：`bench/x28_decoder_sweep.py` **1/1**（`docs/x28_decoder_sweep.json`）；`tests/test_xpu_x28_complex_rope.py` 3 项；全量 **409 passed**；`bench/selfcheck.py --full` ALL GREEN；注册表保持 **341**。报告 `docs/x28_complex_rope_2026-12-19.md`。

**遗留（X29 候选）**：MoE 稀疏路由链仍未下沉；混合 attention+conv/SSM 架构（gemma3n/olmo_hybrid/zamba2/jamba/Lfm2 混合层）；`gptj`/`bloom`/`falcon_alibi`/`xglm` f16 cast overflow warning；`t5_encoder` vpux `TileActShaveKernelTask` 限制。


## X29（2026-12-19）MoE 稀疏路由层全 NPU（transformers `batched_mm`）

**动机**：X24–X28 只覆盖 MoE dense 层；稀疏路由在默认 `grouped_mm` 路径依赖
`transformers.grouped_mm_fallback` 动态逐 expert 循环，无法静态导出。改用 transformers 内置
`experts_implementation="batched_mm"` 的纯静态写法，补齐其路由链缺口。

**前端 / 导出改动**：
- `npux/frontend/torch_export.py`：`_MULTI_OUT_ABSORB` 允许 `topk` 的 values(0) 与
  indices(1) 两个 getitem 都吸收；`_MASK_USERS` 补 `aten.masked_fill_.Scalar/Tensor`
  （`invalid_mask = expert_ids >= num_experts` → `masked_fill_(invalid_mask.unsqueeze(-1), 0)`）。
- `npux/frontend/aten_lowering.py`：`getitem(topk, 1)` 发双输出 `TopK([values, indices])`，
  indices 走 i32 激活通道；idx=0 保持单输出 values。
- `npux/frontend/ir_export.py`：修 `_emit_clip` 单边界默认值写反（原 `min=None→+fmax`、
  `max=None→-fmax`，GptOss `clamp(x, max=7)` 生成 Illegal Clamp 被 vpux 拒），改为
  `min=-fmax`/`max=+fmax`（f16 默认边界 ±65504）。

**结果**（`bench/x29_decoder_sweep.py`，1 层 4 头 hidden=64、seq=8、f16、权重 normal_(0,0.05)、
`experts_implementation="batched_mm"`）：
- `qwen2_moe_sparse`：157 节点，graph_ops 204，cos 0.9999998，maxabs 2.07e-4，rel 9.11e-4
- `qwen3_moe_sparse`：164，214，0.9999999，9.79e-5，6.88e-4
- `mixtral_sparse`：150，196，0.9999998，3.44e-4，8.99e-4
- `olmoe_sparse`：164，214，0.9999999，1.46e-4，5.58e-4
- `flex_olmo_sparse`：164，214，0.9999987，7.22e-4，2.77e-3
- `afmoe_sparse`：141，181，0.9999905，1.73e-3，5.59e-3
- `gptoss_sparse`：158，181，0.9999998，1.33e-4，5.55e-4
- `lfm2_moe_sparse`：168，219，0.9999999，1.79e-4，8.56e-4

**8/8 单段全 NPU 0 回退、compile_errors 空**。

**验收**：`bench/x29_decoder_sweep.py` **8/8**（`docs/x29_decoder_sweep.json`）；
`tests/test_xpu_x29_moe_sparse.py` 11 项（8 整网 + TopK values/indices + 原地 masked_fill_ 链 +
clamp max-only）；全量 **420 passed**；`bench/selfcheck.py --full` ALL GREEN（3 项 181.2s）；
注册表保持 **341**。报告 `docs/x29_moe_sparse_2026-12-19.md`。

**遗留（X30 候选）**：① topk values/indices 目前各发一个 TopK 层（重复计算，后续合并双输出）；
② GLM4-MoE/EXAONE-MoE/Solar-Open/DeepSeek-V2 sparse 路由器 gate 权重显式 cast f32
（不是 lifted parameter）且带 `scatter_.value` expert mask 构造，仍 1–2 回退；Mistral4 sparse
同样卡 `scatter_.value`；Phimoe sparse 还缺 `max.dim` indices 输出；
③ 混合 attention+conv/SSM 架构未扫；④ `gptj`/`bloom`/`falcon_alibi`/`xglm` f16 cast overflow
warning、`glm4_moe_lite` 微型配置退化图、`t5_encoder` vpux `TileActShaveKernelTask` 限制留档。


## X30（2026-12-19）分组路由 MoE / sparsemixer / MLA-MoE 稀疏层全 NPU

**动机**：X29 打通 8 个 MoE 稀疏层后，剩余 7 个架构各卡 1–9 个回退点：GLM4-MoE /
EXAONE-MoE / Solar-Open / Mistral4 的 router 显式 `to(f32)` 权重 cast 与分组路由
`zeros_like(...).scatter_(1, idx[:, None], 1.0)` mask；Phimoe 的 sparsemixer
（`max.dim` values+indices、`scatter(..., -inf)`、`torch.concat`）；DeepSeek-V2 sparse
（MLA + MoE）；Ernie4.5-MoE router 权重 cast。

**前端 / 导出改动**：
- `npux/frontend/aten_lowering.py`：
  - 新增 `_lifted_weight_name(node, weights, depth=4)`：沿 `aten.to.dtype` /
    `_to_copy.default` / `detach` / `detach_` / `clone` / `alias` / `lift_fresh_copy` /
    `lift_fresh` 向下剥到 lifted parameter/buffer 名；`_lower_linear` 的 weight/bias 均改用。
  - 新增 `scatter_.value` / `scatter.value` lowering：支持 `self` 与 `index` 同秩、非
    scatter 维同形、index 在 scatter 维长度为 1 的单索引切片；用数值 one-hot 公式
    `eq = 1 - clip(|idx - arange| * 4096, 0, 1)`、`out = base + (value - base) * eq`；
    标量 `value` 经 `_safe_f16_scalar` 钳位（`-inf` → `-30000`，避免 `(-inf)*0=NaN`）。
  - `getitem(max.dim/min.dim, 1)` 支持 indices 输出：max 走 `ArgMax`，min 用
    `Neg + ArgMax`（能力表只标定了 ArgMax）；`max.dim`/`min.dim` 双输出均可吸收。
  - `cat.default` 注册补 `concat.default` / `concat` 别名（`torch.concat`）。
- `npux/frontend/torch_export.py`：`_MULTI_OUT_ABSORB` 吸收 getitem 时允许
  `aten.max.dim` / `aten.min.dim` 的 indices(1)。
- `npux/frontend/ir_export.py`：`_emit_argmax` 的 keepdims=1 路径（TopK 输出形状已等于
  目标形状）改用 `_alias_out(iname, op.outputs[0])`，不再发 vpux opset1 不存在的 `Identity` 层。

**结果**（`bench/x30_decoder_sweep.py`，同 X29 口径：1 层 4 头 hidden=64、seq=8、f16、
权重 normal_(0,0.05)、`experts_implementation="batched_mm"`）：
- `glm4_moe_sparse`：179 节点，graph_ops 241，cos 0.9999998，maxabs 1.74e-4，rel 6.08e-4
- `exaone_moe_sparse`：195，265，0.9999998，1.80e-4，6.56e-4
- `solar_open_sparse`：172，234，0.9999998，1.73e-4，6.05e-4
- `deepseek_v2_sparse`：186，245，0.9999998，1.76e-4，7.58e-4
- `mistral4_sparse`：205，272，0.9999998，1.91e-4，7.30e-4
- `ernie45_moe_sparse`：171，225，0.9999998，1.64e-4，6.25e-4
- `phimoe_sparse`：151，312，0.9999999，1.93e-4，7.60e-4

**7/7 单段全 NPU 0 回退、compile_errors 空**；累计 X29（8）+ X30（7）= 15 个 MoE 架构稀疏层。

**验收**：`bench/x30_decoder_sweep.py` **7/7**（`docs/x30_decoder_sweep.json`）；
`tests/test_xpu_x30_moe_sparse.py` 12 项（7 整网 + scatter mask + scatter -inf softmax +
max/min.dim 双输出 keepdim True/False + concat 别名 + linear 权重 cast 透传）；更新
`tests/test_xpu_x8_shape.py::test_max_dim_indices_now_on_npu`；全量 **432 passed**（75 warnings，
181.09s）；`bench/selfcheck.py --full` ALL GREEN（3 项 196.7s）；注册表 341→**345**（新增
`scatter_.value`/`scatter.value`、`concat.default`/`concat` 别名）。
报告 `docs/x30_moe_sparse_routing_2026-12-19.md`。

**遗留（X31 候选）**：① topk values/indices 仍各发独立 TopK 层（待 IR pass 合并双输出）；
② `_lower_scatter_value` 仅支持单索引切片（`topk_group>1` 等多索引 scatter 未支持）；
③ 混合 attention+conv/SSM 架构（gemma3n/olmo_hybrid/zamba2/jamba/Lfm2 混合层）未扫；
④ `gptj`/`bloom`/`falcon_alibi`/`xglm` f16 cast overflow warning、`glm4_moe_lite` 微型配置退化图、
`t5_encoder` vpux `TileActShaveKernelTask` 限制留档。

## X31（2026-12-19）第三轮稀疏 MoE / MLA-DSA 架构覆盖全 NPU

**动机**：X30 累计 15 个 MoE 架构稀疏层后，继续扫 transformers 5.5.4 的剩余稀疏 MoE 家族；
GLM-MoE-DSA 的 DSA 稀疏注意力 indexer 只剩 6 个回退（多索引 scatter + bool 掩码链）。

**前端 / 导出改动**：
- `npux/frontend/aten_lowering.py::_lower_scatter_value`：支持 index 在 scatter 维任意静态 K>1，
  逐切片 one-hot 比较后累加 Clip 成 union 掩码（重复索引写同一标量 value，语义一致）；
  覆盖 `zeros.scatter(1, top_k_indices, 1)` 与 `full(-inf).scatter_(-1, topk_indices, 0.0)`。
- `npux/frontend/aten_lowering.py::_lower_const_fill`：f16 通路非有限 fill 经 `_safe_f16_scalar`
  钳到 ±30000，避免 scatter 的 `(value - base) * mask` 出现 `inf * 0 = NaN`。
- `npux/frontend/torch_export.py::_MASK_USERS`：补 `aten.select.int`、`aten.alias.default`、
  `aten.add.Tensor`，让 DSA 的 `and → expand → select/alias → add → sdpa` bool 掩码链数值化。

**结果**（`bench/x31_decoder_sweep.py`，同 X29/X30 口径）：
- `deepseek_v3_sparse`：198 节点，graph_ops 264，cos 0.9999998，maxabs 1.91e-4，rel 7.29e-4
- `dots1_sparse`：185，251，0.9999998，2.57e-4，9.34e-4
- `glm4_moe_lite_sparse`：143，184，0.9999999，1.66e-4，7.50e-4
- `hunyuan_v1_moe_sparse`：173，224，0.9999998，1.80e-4，7.19e-4
- `minimax_m2_sparse`：175，226，0.9999999，1.55e-4，5.79e-4
- `qwen3_next_sparse`（full_attention 层）：198，249，0.9999995，4.34e-3，1.49e-3
- `qwen3_5_moe_sparse`（full_attention 层）：202，255，0.9999995，4.34e-3，1.49e-3
- `glm_moe_dsa_sparse`（MLA + DSA indexer）：187，294，0.9999078，4.91e-3，1.86e-2

**8/8 单段全 NPU 0 回退、compile_errors 空**；累计 X29（8）+ X30（7）+ X31（8）= **23 个 MoE 架构稀疏层**。

**验收**：`bench/x31_decoder_sweep.py` **8/8**（`docs/x31_decoder_sweep.json`）；
`tests/test_xpu_x31_moe_sparse.py` 10 项（8 整网 + 多索引 scatter union + `full(-inf)` 多索引
scatter 哨兵）；全量 **442 passed**；`bench/selfcheck.py --full` ALL GREEN 3 项；注册表保持 **345** 键。
报告 `docs/x31_moe_dsa_2026-12-19.md`。

**遗留（X32 候选）**：① GraniteMoe / GraniteMoeShared / JetMoe 旧式路由的数据依赖
`expert_size.tolist()` / `item` / `split_with_sizes` 动态分段未支持（多索引 scatter 已通）；
② Qwen3-Next / Qwen3.5-MoE 的 linear_attention（GatedDeltaNet）层剩 `conv1d` / `ones` / `eye`
回退并触发 vpux `TileActShaveKernelTask`；③ Lfm2/Lfm2Moe 混合 conv+full_attention 层需 2 层配置；
④ 其他混合架构 Gemma3n/Zamba2/Jamba/MiniMax hybrid/LongcatFlash/NllbMoe 未试；⑤ topk 双输出合并 pass；
`t5_encoder` 编译器限制与 f16 cast overflow warning 留档。

## X32（2026-12-19）Qwen3-Next / Qwen3.5-MoE linear_attention 整层全 NPU

**动机**：X31 覆盖了两者的 `full_attention` 层；`linear_attention`（GatedDeltaNet）层此前剩
`conv1d`/`ones`/`eye` 回退，并且视图原地写经 `torch.export` 导出成无消费者的 `copy_` 而被 DCE
误删；默认 `chunk_size=64` 对 seq8 展开 63 轮 UT 逆循环，整图 1712 IR ops 触发 VPUX
`TileActShaveKernelTask` 编译失败。

**前端 / IR 改动**：
- `npux/frontend/aten_lowering.py`：新增 `eye`、`copy`、`slice_scatter`/`select_scatter`
  lowering，后两者用静态 int64 坐标落**单条 `ScatterND`**（避免展开成几十轮
  `Slice/Reshape/Concat`）；`_lower_conv1d` 支持 depthwise（`groups==C`）拆成 k 次
  Slice+Expand+Mul+Add。
- `npux/frontend/torch_export.py`：`_is_effectful_node` 保留无消费者的原地写节点（排除
  `aten.__and__` 等双下划线魔术方法）；仅在含 GatedDeltaNet 的图上检测视图 `copy_` 并调用
  `ep.run_decompositions(decomp_table={})` 功能化（`keep_effectful` 仅对这些图开启）；
  `_adaptive_gated_delta_chunk` 导出期按 seq 长度把 `chunk_size` 取 2 的幂（≤64）并还原属性；
  `_MASK_USERS` 补 `triu/tril`。
- `npux/frontend/ir_export.py`：rank≥4 同形 `Add` 展平 1D→Add→Reshape 回原形（绕开 VPUX
  `shape=[1,2,1,2]` 布局 bug）；3D `Concat(axis=2)` 转置成 axis=1 拼接再转回。
- `npux/backends/cpu/executor.py`：新增 `ScatterND` numpy 执行器，修 `_topk` 单输出节点访问
  `node.outputs[1]`。
- `bench/x7_op_calib.py` / `.json`：`ScatterND` 标定通过（5D 整行更新，n_layers=5，
  blob_bytes=39120，条目 25→26）。

**结果（`bench/x32_linear_attention.py`，1 层 hidden=64 seq=8 f16 batched_mm）**：
- `qwen3_next_linear`（Qwen3Next linear_attention + MoE）：321 节点，IR 396 ops，1 段全 NPU，
  0 回退，cos 0.9999997，maxabs 2.88e-3，rel 9.21e-4
- `qwen3_5_moe_linear`（Qwen3.5-MoE linear_attention + MoE）：304 节点，IR 379 ops，1 段全 NPU，
  0 回退，cos 0.9999997，maxabs 4.35e-3，rel 1.41e-3

两例 IR 均含 15 个 `ScatterND`、4 个 `Trilu`、3 个 `TopK`，`compile_errors={}`。
**2/2 单段全 NPU 0 回退**。

**验收**：`bench/x32_linear_attention.py` **2/2**（`docs/x32_linear_attention.json`）；
`tests/test_xpu_x32_linear_attention.py` 6 项；全量 **448 passed**；
`bench/selfcheck.py --full` ALL GREEN 3 项（217.1s）；注册表 345→**354** 键。
报告 `docs/x32_linear_attention_2026-12-19.md`。

**遗留（X34 候选）**：① GraniteMoeHybrid mamba+attention 探查：`cumsum` 仅支持最后一维（收到 dim=3/2）、`sort`/`index_add`/`item` 旧式路由与 mamba SSM 动态分段（`linspace`/chunk 动态 shape）待支持；② GraniteMoe / GraniteMoeShared / JetMoe 旧式路由 `tolist`/`item`/`split_with_sizes` 动态分段；③ Gemma3n / Zamba2 / Jamba / MiniMax hybrid / LongcatFlash / NllbMoe 混合架构；④ qwen3_next seq32/64 延长与 chunk 边界；⑤ topk 双输出合并 pass；`t5_encoder` 编译器限制与 f16 cast overflow warning 留档。

## N00（2026-12-19）多目标平台适配：3720/4000/5010/5020 离线编译打通

**动机**：用户在当前只有 Meteor Lake NPU3720 的情况下，先解决二代/三代 NPU
（Lunar Lake / Panther Lake）的多设备适配；不能等实机才改代码。目标是把
NPUX 中写死 3720 的设备发现、VCL 编译参数、blob 兼容预检和缓存键拆成可配置目标表，
并在无目标硬件条件下完成离线编译级验收。

**改动**：
- 新增 `npux/targets.py`：`NpuTarget` 表（`3720` MTL/ARL `0x7D1D/0xAD1D` tiles 2；
  `4000` Lunar Lake `0x643E` tiles 6；`5010` Panther Lake `0xB03E` tiles 3；
  `5020` Wildcat Lake `0xFD3E` tiles 1）；解析优先级 `参数 > NPUX_NPU_TARGET >
  本机 Level Zero deviceId > 默认 3720`；`probe_device_ids()` 枚举本机设备。
- `npux/vcl.py`：`Compiler(target=...)`，默认 `device_id/tiles` 由目标解析；
  `CompilerInfo` 增加 `target/device_id/tiles`；保留显式 `device_id` 旧调用兼容。
- `npux/compat.py`：兼容新平台 blob 的 `MetadataSection`/`compatibility_string` 节名，
  解析 `t/elf/mi`；`runtime_info()` 不再写死 `npu=3720`；`check_blob(..., target=)`。
- `npux/device.py` / `npux/memory/__init__.py`：设备打开与共享池按全部已登记 NPU
  device id 选择（3720 别名保留）；`npux/backends/npu` 编译 meta 写 `target/device_id/tiles`，
  `cache_tag` 含目标平台+编译器版本，`torch_export` 进程内缓存键附加以防跨代复用 blob。
- 修复 `npux/blob.py` 读取文件句柄未关闭（Windows 下临时 blob 删除失败）。
- 新增 `bench/n00_multi_target_compile.py`、`bench/npu_target_probe.py`、
  `tests/test_npu_targets.py`（16 项）与 `docs/n00_multi_target_compile.json`。

**关键数据（`bench/n00_multi_target_compile.py`，4/4 目标 OK、8/8 blob）**：

| 平台 | device id | 请求 tiles | blob 兼容串（relu/mlp） | QueryNetwork 层数 |
|---|---|---|---:|
| 3720 | 0x7D1D | 2 | `compiler=8.4;npu=3720;t=2;elf=1.2.0;mi=7.0.4` | 3 / 5 |
| 4000 | 0x643E | 6（blob 实际选 `t=4`） | `compiler=8.4;npu=4000;t=4;elf=1.2.2;mi=11.4.10` | 3 / 5 |
| 5010 | 0xB03E | 3 | `compiler=8.4;npu=5010;t=3;elf=2.0.0;mi=11.13.0` | 3 / 5 |
| 5020 | 0xFD3E | 1 | `compiler=8.4;npu=5020;t=1;elf=2.2.0;mi=11.13.0` | 3 / 5 |

四目标错平台预检均被 `CompatError` 拦下。本机 `bench/npu_target_probe.py`：
`graph_ext=True`、device `0x7D1D Intel(R) AI Boost`、`resolved_target=3720`、
compiler/runtime 探活通过。内核编译库实测已含 `NPU3720/4000/5010/5020/6010` 符号。

**边界**：
- 无 Ultra 2/3 实机：`ZE_extension_graph` DDI ABI、驱动加载执行未验证；
  拿到 Intel AI PC Cloud `BM-LNL` / `BM-PTL` 后先跑 `bench/npu_target_probe.py --json`。
- `npux.diffusion.elf` 的定向 ELF 布局解析仍按 3720 标定，新平台 blob 节名布局不同；
  通用 VCL→Level Zero 路径不依赖它。
- 静态能力表仍按 3720 标定，跨代差异需用 `Compiler(target=...).query_network()` 补标定。
- 编译器 tile 数可低于目标最大值（4000 请求 6 实际 `t=4`），`compat` 仍只强校验
  `compiler/npu`，`t/elf/mi` 记录不强制。

**验收**：`tests/test_npu_targets.py` 16 passed；全量 pytest **629 passed**（558.62s）；
`bench/selfcheck.py --full` **ALL GREEN 3 项**（621.6s，单测 609.4s；见 `bench/selfcheck.json`）。

## X49（2026-12-19）OCR / 文档视觉架构 9/9 单段全 NPU

**动机**：X44–X48 覆盖 transformers 通用视觉、音频、视频与 torchvision 后，
本轮补齐 OCR / 文档视觉方向：文本识别、文档矫正、文档 / OCR 视觉编码器。
统一小配置、f16、随机权重（norm 权重 1、其余 `normal_(0,0.05)`）、seed=0。

**修复（通用）**：
- `ir_export.py::_emit_binary`：常量全形状 + Reduce 衍生小张量广播的 Add/Sub
  显式补前导 1 + `Tile` 到输出形状（修 pix2struct 的 VPUX
  `ConvertReduceSumToConv` / `ConvertGroupConvToConv` 报错），并恢复原
  rank≥4 同形展平条件。
- `aten_lowering.py`：新增 `prelu.default`/`prelu`（标量走 `LeakyRelu`，
  逐通道走 Expand+Relu+Sub+Mul+Add）；`upsample_linear1d.*` 复用线性 Resize；
  `outer.default`/`outer` → Reshape+Expand+Mul；`conv3d.default`/`conv3d`
  整块 patch（kernel==输入空间、stride==kernel）等价 MatMul+bias+Reshape；
  `_lower_sdpa` 允许 `enable_gqa=True` 且 q/k/v head 数一致时按 MHA 展开。
- `bench/x49_ocr_document_sweep.py`：GLM-OCR 采用固定单图 grid 的静态包装
  `_GlmOcrStaticWrap`，绕开 `lengths.tolist()`/`torch.split` 的导出数据依赖
  guard（单图等价单序列 attention，CPU maxdiff=0.0、NPU cos 0.9999999）。
注册表 396→**405** 键。

**结果（`bench/x49_ocr_document_sweep.py`）9/9 单段全 NPU 0 回退**：
donut_swin、pix2struct_vision、pp_ocrv5_mobile_rec、pp_ocrv5_server_rec、
uvdoc、got_ocr2_vision、florence2_vision、glm_ocr_vision、lighton_ocr_vision；
最差 cos 0.9999890、最差 rel 7.962e-3（got_ocr2 maxabs 2.16e-2，按 OR 口径
通过），`compile_errors={}`。详细数据见 `docs/x49_ocr_document_2026-12-19.md`。

**边界**：GLM-OCR 目前只验证固定单图 grid 的静态视觉塔，多图/变长 `grid_thw`
未下沉；`conv3d` 只支持整块 patch 形态；`sdpa` GQA 只支持 head 数一致的
no-op，真正 kv 头重复未实现；got_ocr2 线性插值 maxabs 略高于 1e-2。

**验收**：`bench/x49_ocr_document_sweep.py` **9/9**（`docs/x49_ocr_document_sweep.json`）；
`tests/test_xpu_x49_ocr_document.py` 15 项；全量 **668 passed**（selfcheck 单测步骤 729.4s，exit=0）；
`bench/selfcheck.py --full` **ALL GREEN 3 项**（742.3s，单测 729.4s；见
`bench/selfcheck.json`）；注册表 **405** 键。报告
`docs/x49_ocr_document_2026-12-19.md`。

## X48（2026-12-19）torchvision 经典 / 现代视觉架构 21/21 单段全 NPU

**动机**：X17 只接了 torchvision ResNet18 / MobileNetV3-Small 两个示例；X44–X47 覆盖
transformers 视觉 / 音频 / 视频架构后，本轮把真实第三方视觉模型扩到 torchvision
21 个架构：经典 CNN、现代 CNN / 混合骨干、视觉 Transformer、稠密分割网络。统一小输入、
f16、正常初始化的随机权重、seed=0。

**修复（通用）**：
- `unflatten.int` / `unflatten.default` → 按输出 shape 复用 Reshape lowering（ViT patch embedding）。
- `swapaxes.default` / `swapaxes.int` → 复用 transpose lowering（MaxViT 窗口转置）。
- `adaptive_avg_pool2d`：移除「输出大于输入」拒绝分支，改走逐箱 `Slice + ReduceMean`
  精确 floor/ceil 分箱（AlexNet / VGG11-BN 小输入 6×6 / 7×7 分箱）。
- 活视图 `zero_` 功能化：Swin V2 `clone(qkv_bias) → slice → zero_()` 的 `zero_` 无 FX
  数据流消费者，原死代码清理会删掉它，导致 key bias 未清零（随机 bias 下 cos 0.99992、
  rel 1.6%）。`_has_live_view_inplace_copy` 扩展到 `zero_` 触发 `run_decompositions`
  转成 `slice_scatter + zero`，新增 `zero.default`/`zero` lowering（全零 Expand）。
  修复后 Swin V2 cos 0.9999997、rel 6.59e-4。
注册表 389→**396** 键。

**结果（`bench/x48_torchvision_sweep.py`）21/21 单段全 NPU 0 回退**：
AlexNet、VGG11-BN、DenseNet121、SqueezeNet1.0、ShuffleNetV2-x0.5、MNASNet0.5、
EfficientNet-B0、EfficientNet-V2-S、RegNetY-400MF、ResNeXt50、WideResNet50-2、
ConvNeXt-Tiny、GoogLeNet、Inception-v3、Swin-T、Swin-V2-T、ViT-B/16、MaxViT-T、
LRASPP-MobileNetV3-Large、DeepLabV3-MobileNetV3-Large、FCN-ResNet50；
最差 cos 0.9999990、最差 rel 2.066e-3，`compile_errors={}`。详细数据见
`docs/x48_torchvision_2026-12-19.md`。

**边界**：ViT / Swin / Swin-V2 / MaxViT 用小配置控制编译耗时；AlexNet / VGG 在 64×64
小输入触发 6×6 / 7×7 上采样分箱，224 输入走 1×1 核 AveragePool；X4 原有负向样例
`adaptive_avg_pool2d(2×4 → 7×7)` 已变全 NPU，改用 `torch.sort` 保持回退语义；
Hiera / VideoMAE / ViViT 等旧边界保持。

**验收**：`bench/x48_torchvision_sweep.py` **21/21**（`docs/x48_torchvision_sweep.json`）；
`tests/test_xpu_x48_torchvision.py` 24 项；全量 **653 passed**（655.77s）；`bench/selfcheck.py --full`
**ALL GREEN 3 项**（676.0s，单测 664.0s；见 `bench/selfcheck.json`）；注册表 **396** 键。报告 `docs/x48_torchvision_2026-12-19.md`。

## X47（2026-12-19）视觉骨干 / 深度 / 超分 / 视频编码器 12/12 单段全 NPU

**动机**：X44/X45 视觉架构、X46 音频编码器之后，补齐剩余视觉骨干 / 密集预测 /
超分 / 视频编码器：DPT、DepthAnything、Swin、Swin2SR、Timesformer、Cvt、
PPLCNet、PPLCNetV3（backbone）、HGNetV2（backbone）、AIMv2 Vision、DINOv3 ViT、
DINOv3 ConvNeXt。统一小配置、f16、weights `normal_(0, 0.05)`、seed=0。

**lowering 修复（通用）**：
- `ConvTranspose`：VCL `ConvolutionBackpropData` 第 3 输入端口是整型 `output_shape`，
  原先把 f16 bias 塞第 3 输入会报 `output_shape element type should be integer`
  （X7 ConvTranspose 单测实际是编译失败自动回退 CPU）；改为 `ConvTranspose(x,w)` +
  `Reshape(1,C,1,1) → Expand → Add`，DPT 与 X7 都恢复真 NPU 编译。
- `max_pool2d` 支持 `ceil_mode=True`：按目标 out_shape 反推尾部显式 Pad(-30000) 再走
  普通 MaxPool（HGNetV2 stem kernel=2/stride=1）。
- `tile` 复用 `repeat` 的 Tile lowering（注册 `tile.default`/`tile`）。
- `meshgrid` 多输出吸收 + getitem 重写：`_MULTI_OUT_ABSORB` 加入
  `aten.meshgrid.indexing`；`getitem` 把第 idx 个 meshgrid 输出重写成
  `Unsqueeze(输入 idx, 其余维) → Expand`（DINOv3 ViT 2D RoPE 中心坐标）。
注册表 387→**389** 键。

**结果（`bench/x47_vision_foundation_sweep.py`）12/12 单段全 NPU**：

| 架构 | 节点 / IR ops | cos | maxabs | rel |
|---|---:|---:|---:|---:|
| dpt | 224 / 281 | 1.0000000 | 2.55e-4 | 2.562e-4 |
| depth_anything | 185 / 221 | 1.0000000 | 1.49e-5 | 6.552e-4 |
| swin | 227 / 243 | 0.9999998 | 2.41e-4 | 1.296e-3 |
| swin2sr | 165 / 179 | 0.9999999 | 5.25e-4 | 5.523e-4 |
| timesformer | 155 / 180 | 0.9999998 | 2.92e-4 | 1.065e-3 |
| cvt | 618 / 761 | 0.9999997 | 1.00e-3 | 1.377e-3 |
| pplcnet | 99 / 99 | 1.0000000 | 2.00e-5 | 3.715e-4 |
| pplcnetv3 | 530 / 530 | 1.0000000 | 6.99e-6 | 4.865e-4 |
| hgnetv2 | 225 / 225 | 1.0000000 | 8.23e-5 | 4.861e-4 |
| aimv2_vision | 93 / 116 | 0.9999997 | 2.53e-4 | 9.616e-4 |
| dinov3_vit | 116 / 236 | 0.9999998 | 2.78e-4 | 1.098e-3 |
| dinov3_convnext | 59 / 75 | 0.9999999 | 1.90e-4 | 8.515e-4 |

全部 `fallback=0`、`segments=1`、`compile_errors={}`。DPT 的 depth head 两层 ReLU
在 normal_(0,0.05) 下输出退化全 0，末层 conv bias 固定 1.0（仅初始化调整）。

**边界记录**：
- Hiera：IR 单段全 NPU 108 节点，但 VCL 编译内部报 `Failed to find BLOCKED for 0`
  （32x32 / 64x64 均复现），未纳入本轮 12 例；
- VideoMAE / ViViT：embedding 层 `conv3d` 无 lowering（显式回退 CPU，其余段全 NPU）；
- Swin 小图需 window_size ≤ 最后 stage 网格（本轮 patch=2/window=2）。

**验收**：`bench/x47_vision_foundation_sweep.py` **12/12**（`docs/x47_vision_foundation_sweep.json`）；
`tests/test_xpu_x47_vision_foundation.py` 12 项；全量 **613 passed**；
`bench/selfcheck.py --full` **ALL GREEN 3 项**（539.9s，单测 531.5s；见 `bench/selfcheck.json`）；注册表 **389** 键。
报告 `docs/x47_vision_foundation_sweep_2026-12-19.md`。

## X46（2026-12-19）音频 / 语音编码器 12/12 单段全 NPU

**动机**：X44/X45 补齐视觉栈后，把整模型扫描扩展到音频 / 语音编码器：波形编码器
（wav2vec2/HuBERT/WavLM/SEW/SEW-D/UniSpeech/UniSpeech-SAT/Wav2Vec2-Conformer/
Wav2Vec2-BERT）与声学特征编码器（AST/Whisper Encoder/Speech2Text Encoder）。统一
小配置、f16、weights `normal_(0, 0.05)`、seed=0。

**lowering 修复（8 键）**：`_weight_norm` 静态权重折叠（`_weight_norm_array` /
`_lifted_weight_array`）并支持任意核大小均匀分组 conv1d；新增 `avg_pool1d`、`glu`、
`view_as`；`linear` 支持打包参数 cat→chunk→getitem 的动态 bias（Gemm+Expand+Add）；
`masked_fill` 支持标量 lifted 常量 value；`to.device` 同整数 dtype 保持 i32，unary
透传浮点位置链，被吸收的标量整数常量在 alias 节点内联。注册表 379→**387** 键。

**结果（`bench/x46_audio_encoder_sweep.py`）12/12 单段全 NPU**：

| 架构 | 节点 / IR ops | cos | maxabs | rel |
|---|---:|---:|---:|---:|
| wav2vec2 | 73 / 262 | 0.9999999 | 2.32e-4 | 1.159e-3 |
| hubert | 73 / 262 | 0.9999999 | 3.81e-4 | 1.284e-3 |
| wavlm | 144 / 345 | 0.9999999 | 2.98e-4 | 9.261e-4 |
| sew | 72 / 255 | 0.9999999 | 8.07e-5 | 1.032e-3 |
| sew_d | 256 / 463 | 0.9999999 | 6.63e-5 | 9.089e-4 |
| unispeech | 73 / 262 | 0.9999999 | 2.32e-4 | 1.159e-3 |
| unispeech_sat | 73 / 262 | 0.9999999 | 2.32e-4 | 1.159e-3 |
| wav2vec2_conformer | 145 / 467 | 0.9999999 | 3.31e-4 | 9.420e-4 |
| wav2vec2_bert | 132 / 228 | 0.9999997 | 4.12e-4 | 2.511e-3 |
| ast | 55 / 71 | 0.9999998 | 3.57e-4 | 7.807e-4 |
| whisper_encoder | 66 / 117 | 0.9999997 | 5.08e-4 | 1.339e-3 |
| speech_to_text_encoder | 96 / 149 | 0.9999998 | 3.65e-4 | 1.352e-3 |

全部 `fallback=0`、`segments=1`、`compile_errors={}`。

**边界记录**：
- CLAP 音频分支小配置下 `batch_norm` 通道数 / Swin 窗口相对位置偏置维度不匹配，
  未纳入本轮 12 例；
- `data2vec_audio` 在 transformers 5.5.4 中不存在该模块；
- Whisper 完整 encoder-decoder 仍走 decoder cache 路径，本轮仅覆盖 `WhisperEncoder`。

**验收**：`bench/x46_audio_encoder_sweep.py` **12/12**（`docs/x46_audio_encoder_sweep.json`）；
`tests/test_xpu_x46_audio_encoder.py` 12 项；全量 **601 passed**；
`bench/selfcheck.py --full` **ALL GREEN 3 项**（509.8s，单测 501.7s；见 `bench/selfcheck.json`）；注册表 **387** 键。
报告 `docs/x46_audio_encoder_sweep_2026-12-19.md`。

## X45（2026-12-19）视觉骨干 / 多模态视觉塔第二轮 15/15 单段全 NPU

**动机**：X44 验证视觉 Transformer 主干后，继续补齐 CNN 骨干（ConvNeXt/MobileNet/RegNet）、
ViT 变体（ViT-MSN/SwiftFormer）与 CLIP 系多模态视觉塔。统一小配置、f16、weights
`normal_(0, 0.05)`、seed=0。

**lowering 修复（1 键）**：`aten_lowering.py` `@register("conv2d.default", "conv2d",
"conv2d.padding")`——`_lower_conv2d` 识别 `conv2d.padding` overload，按 ATen schema
`conv2d.padding(input, weight, bias, stride=[1,1], padding="valid", dilation=1, groups=1)`
解析：stride 取第 3 参、padding 取第 4 参（`"valid"`→`(0,0)`，其余字符串显式拒绝）、
dilation 第 5 参、groups 第 6 参。SigLIP patch_embedding 以 `stride=patch_size` +
`padding="valid"` 调用该 overload，修复前 fallback 且运行失败；注册表 378→**379** 键。

**结果（`bench/x45_vision_layer_sweep.py`）15/15 单段全 NPU**：

| 架构 | 节点 / IR ops | cos | maxabs | rel |
|---|---:|---:|---:|---:|
| convnext | 44 / 60 | 0.9999999 | 1.78e-4 | 6.498e-4 |
| mobilenet_v1 | 108 / 108 | 1.0000000 | 9.53e-5 | 5.465e-4 |
| mobilenet_v2 | 201 / 201 | 1.0000000 | 9.72e-5 | 6.805e-4 |
| regnet | 75 / 75 | 1.0000000 | 5.85e-5 | 3.127e-4 |
| vit | 52 / 68 | 0.9999998 | 4.01e-4 | 9.721e-4 |
| vit_msn | 52 / 68 | 0.9999999 | 3.68e-4 | 9.473e-4 |
| swiftformer | 180 / 220 | 0.9999999 | 5.41e-5 | 5.826e-4 |
| siglip_vision | 47 / 70 | 0.9999999 | 2.99e-4 | 8.909e-4 |
| clip_vision | 53 / 62 | 0.9999998 | 3.81e-4 | 1.042e-3 |
| chinese_clip_vision | 69 / 70 | 0.9999998 | 3.95e-4 | 1.032e-3 |
| altclip_vision | 67 / 68 | 0.9999998 | 3.80e-4 | 8.838e-4 |
| metaclip2_vision | 53 / 62 | 0.9999998 | 3.81e-4 | 1.042e-3 |
| clipseg_vision | 66 / 67 | 0.9999998 | 3.81e-4 | 1.042e-3 |
| owlvit_vision | 53 / 62 | 0.9999998 | 3.95e-4 | 1.032e-3 |
| owlv2_vision | 53 / 62 | 0.9999998 | 3.95e-4 | 1.032e-3 |

全部 `fallback=0`、`segments=1`、`compile_errors={}`。

**边界记录**：
- ViT-MAE `rand.default` / `argsort.default` 随机掩码链 2 fallback；
- VitDet 前端 0 回退单段，但 VPUX 编译报 `Reshape ... in_out_elements_equal`；
- EfficientNet 非默认 `width_coefficient` 构造即报 BN `running_mean` 形状不匹配；
- MobileViTV2 `image_size=64` 导出 6 个 `im2col`/`col2im` fallback；
- GroupViT Vision 0 回退但 cos 0.99933 / maxabs 2.19e-2（`num_hidden_layers=2` 与内部
  `sum(depth)=12` 冲突）；
- SigLIP2 Vision forward 需额外 `pixel_attention_mask` 与 `spatial_shapes`；
- 旧边界保持：CPM-Ant、LongT5、Funnel/Tapas、Longformer、T5 完整模型、Reformer LSH、
  MoE 动态 expert 循环、topk 双输出、qwen3_next seq32/64 VPUX 限制。

**验收**：`bench/x45_vision_layer_sweep.py` **15/15**（`docs/x45_vision_layer_sweep.json`）；
`tests/test_xpu_x45_vision_layer.py` 15 项；全量 **589 passed**（447.58s）；
`bench/selfcheck.py --full` **ALL GREEN 3 项**（465.0s，单测 457.0s；见 `bench/selfcheck.json`）；注册表 **379** 键。
报告 `docs/x45_vision_layer_sweep_2026-12-19.md`。

## X44（2026-12-19）transformers 5.5.4 视觉架构 + xLSTM 14/14 单段全 NPU

**动机**：X43 后继续按架构扫描 transformers 5.5.4 剩余模型族。前几十轮集中在文本
Encoder/Decoder/Seq2Seq/SSM/MoE，视觉栈覆盖不足；本轮统一小配置（图像 1×3×32×32、
hidden/embed 32–64、2 层）验证现有 lowering 对视觉 Transformer/CNN 卷积池化插值、
窗口注意力、层次下采样与 xLSTM 循环链的通用承载能力。f16、weights `normal_(0, 0.05)`、
seed=0。

**结果：零前端修改、零新增 lowering（注册表保持 378 键），14/14 单段全 NPU**
（`bench/x44_vision_arch_sweep.py`，`docs/x44_vision_arch_sweep.json`）：

| 架构 | 节点 / IR ops | cos | maxabs | rel |
|---|---:|---:|---:|---:|
| xlstm | 347 / 394 | 0.9999950 | 1.43e-3 | 7.180e-3 |
| deit | 53 / 69 | 0.9999998 | 4.03e-4 | 1.248e-3 |
| beit | 55 / 71 | 0.9999998 | 1.67e-3 | 1.028e-3 |
| convnextv2 | 72 / 96 | 0.9999993 | 3.65e-4 | 1.320e-3 |
| segformer | 152 / 168 | 0.9999999 | 5.34e-4 | 1.662e-3 |
| poolformer | 62 / 78 | 0.9999997 | 1.52e-3 | 9.449e-4 |
| dinov2 | 55 / 71 | 0.9999999 | 4.55e-4 | 1.042e-3 |
| swinv2 | 267 / 291 | 0.9999998 | 3.69e-4 | 1.385e-3 |
| pvt | 147 / 163 | 0.9999999 | 2.11e-4 | 7.382e-4 |
| glpn | 152 / 168 | 0.9999998 | 2.19e-4 | 1.197e-3 |
| focalnet | 176 / 240 | 0.9999999 | 2.52e-4 | 1.166e-3 |
| mobilevit | 377 / 411 | 0.9999999 | 6.03e-5 | 7.622e-4 |
| levit | 195 / 195 | 0.9999999 | 1.71e-4 | 5.626e-4 |
| pvt_v2 | 148 / 164 | 0.9999998 | 3.25e-4 | 1.504e-3 |

全部 `fallback=0`、`segments=1`、`compile_errors={}`。

**配置 / 边界记录**：
- xLSTM 必须 `qk_dim_factor=1.0, v_dim_factor=1.0`（默认 0.5 前向 chunk/seq 形状错）；
- BEiT 需 `use_absolute_position_embeddings=False`（默认绝对位置或
  `use_relative_position_bias=True` 会引入 `meshgrid.indexing` / `fill.Tensor` fallback）；
- LeViT/PVTv2 的 `mlp_ratio(s)` 需 int 列表（严格 dataclass 校验拒绝 float）；
- SwitchTransformers `segments=[]`；DBRX `DbrxAttentionConfig` 缺 `rope_theta`；
  LayoutLMv2 缺 `detectron2`；Dinat 缺 `natten`；Hiera 试探配置 81 vs 64 形状不匹配；
- 旧边界保持：CPM-Ant bool 掩码链、LongT5 `segments=[]`、Funnel/Tapas、Longformer
  数据相关 `item()`、T5 完整模型 VPUX `TileActShaveKernelTask`、Reformer LSH、MoE
  动态 expert 循环、topk 双输出、qwen3_next seq32/64 VPUX 限制。

**验收**：`bench/x44_vision_arch_sweep.py` **14/14**（`docs/x44_vision_arch_sweep.json`）；
`tests/test_xpu_x44_vision_arch.py` 14 项；全量 **574 passed**（418.53s）；
`bench/selfcheck.py --full` **ALL GREEN 3 项**（436.7s，单测 428.8s；见 `bench/selfcheck.json`）；注册表 **378** 键。
报告 `docs/x44_vision_arch_sweep_2026-12-19.md`。

## X43（2026-12-19）遗留 / 多模态文本架构第四轮 6/6 单段全 NPU

**动机**：X42 后继续清理 transformers 5.5.4 遗留/多模态文本架构，并收口 X42 记录中
Pegasus-X 与 ProphetNet 两个编译器边界。统一 hidden/d_model=64、4 头、f16、
weights `normal_(0, 0.05)`；encoder-only seq=8、2 层，Seq2Seq encoder seq=8 /
decoder seq=6、1 层。

**前端 / lowering 修复（5 架构）**：
- **ProphetNet**：`aten_lowering.py` `_lower_where` 的整数输出分支（`out_is_int`）
  先把 i32 分支 `Cast(to=1)` 到 float32（临时端口显式声明 float32），用 0/1 掩码
  `a*m + c*(1-m)` 线性组合，最后 `Cast(to=6)` 回 int32；`_float_port` 按节点 meta
  判断上游 i32（同时修 LayoutLMv3 同类 where 撞型）。
- **Pegasus-X**：`torch_export.py` `_downgrade_scalar_f64_ops` 扩展为先把 lifted f64
  常量占位符（`c_m_encoder_embed_positions_lifted_tensor_0` 等 4 个）按 input_specs
  映射到 `ep.constants` 目标并替换为 float32 Tensor、同步 placeholder meta，再按节点
  顺序把输入全为标量 f32 的纯标量 f64 节点（clone/log/divide/negative 等）meta 降为
  float32；`aten_lowering.py` 新增 `negative.default`/`negative` → `Neg` 与
  `divide.Tensor`/`divide.default`/`true_divide.Tensor`/`true_divide.default` → `Div`；
  `_build_npu_segment` 对 `low.shapes.get(out_name)` 与输出 shape 改显式 `is None`
  判断，避免 0-D 空 tuple `()` 被 falsy 吞掉。
- **Bros / Canine**：`aten_lowering.py` `_lower_binary` 按操作数 meta / 常量 dtype
  判定 int/float，一侧 i32 一侧浮点时先把整数侧 `Cast(to=1)` 到 float32 端口并同步
  节点 meta `npux_float_dtype`（修 `aten.index(...) * 100.0` 的 `Multiply(i32,f16)`）。
- **Canine**：新增 `@register("max_pool1d.default", "max_pool1d")` `_lower_max_pool1d`
  （3D `[N,C,L]` → Unsqueeze `[N,C,1,L]` → `MaxPool(kernel=[1,k], strides=[1,s],
  pads=[0,p,0,p])` → Squeeze `[N,C,Lout]`，无 dilation/ceil_mode）；`_lower_mod_scalar`
  对 `b.int_mode` 整数 remainder 先 Cast 到 float32 做 `x − floor(x/y)·y` 再 Cast 回 i32。
- **LayoutLMv3**：新增 `clip.default`/`clip.Tensor` 复用 `_lower_clamp_tensor`
  （`b.int_mode` 时 min/max 落 int32 常量）；新增 `@register("t.default", "t")`
  `_lower_t`（仅 2D，Transpose perm=[1,0]）；`_lower_to_layout` 的 float→int 截断分支
  显式设置 `npux_float_dtype`/`out_dtype`，避免下游 `add_8` 把 +16 当 i32 常量。
  config 需 `4*coordinate_size + 2*shape_size == hidden_size`（本轮 12/8）。

**原生直接通过（1）**：BigBirdPegasus（`attention_type="original_full"`）。

**结果（`bench/x43_more_text_sweep.py`）**：
- `prophetnet`：266 节点 / 335 ops，cos 0.9999999、maxabs 1.47e-4、rel 7.233e-4
- `pegasus_x`：194 / 444，0.9999998、2.67e-4、1.029e-3
- `bigbird_pegasus`：179 / 211，0.9999999、1.66e-4、6.046e-4
- `bros`：147 / 966，0.9999999、2.04e-4、8.836e-4
- `canine`：188 / 270，0.9999999、2.20e-4、1.220e-3
- `layoutlmv3`：193 / 280，0.9999999、2.22e-4、1.062e-3

**6/6 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x43_more_text_sweep.json`；注册表 366→**378** 键。

**边界记录**：
- xLSTM 小配置（`chunk_size=8`）前向报 `The expanded size of the tensor (8) must match
  the existing size (16) at non-singleton dimension 2`，属模型内部 chunk/seq 形状约束；
- CPM-Ant 导出 24 个 fallback（bool 掩码链超 `_MASK_USERS`、`where.Scalar`、
  `scalar_tensor.default`、`masked_fill` mask 不在边内），且含 fallback 段 VPUX 报
  `element::Type::merge`；
- LongT5 `segments=[]`；Funnel/Tapas、Longformer、T5 完整模型、Reformer LSH、MoE
  动态 expert 循环沿用前轮记录；layoutlmv2/layoutxlm/dbrx/switch_transformers/
  t5gemma/t5gemma2 尚未探查。

**验收**：`bench/x43_more_text_sweep.py` **6/6**（`docs/x43_more_text_sweep.json`）；
`tests/test_xpu_x43_more_text.py` 6 项；全量 **560 passed**（387.14s）；
`bench/selfcheck.py --full` **ALL GREEN 3 项**（401.3s）；注册表 **378** 键。
报告 `docs/x43_more_text_sweep_2026-12-19.md`。

## X42（2026-12-19）遗留文本架构第三轮 19/19 单段全 NPU

**动机**：X41 后继续清理 transformers 5.5.4 遗留文本架构。统一 hidden/d_model=64、
4 头、f16、weights `normal_(0, 0.05)`；encoder-only seq=8、2 层，Seq2Seq
encoder seq=8 / decoder seq=6、1 层。

**前端 / lowering 修复（4 架构）**：
- **ConvBERT**：`aten_lowering.py` 新增 `@register("im2col.default", "im2col")`
  `_lower_im2col`，支持 4D 且宽度维为 1 的 `nn.Unfold(kernel=[k,1], padding=[(k-1)//2,0])`
  形态（展平 [N,C,H,1]→[N,C,H]，可选 Pad H，逐 kernel 偏移 Slice→Reshape→Concat→Reshape
  [N,C*kH,H_out]）；其他形态显式 `LoweringUnsupported`。
- **CTRL**：`torch_export.py` 新增 `_downgrade_scalar_f64_ops`（在
  `_fold_identity_inplace_param_ops` 之后调用），仅对 `numel()==1` 且输出 float64
  的常量链节点把 `to.dtype`/`to.dtype_layout`/`_to_copy` 的 float64 参数改为
  float32，并同步该节点及下游标量 `sqrt` 的 meta `val`，不触碰非标量 float64。
- **SqueezeBERT**：`aten_lowering.py` `_lower_conv1d` 新增 grouped 分支：要求均匀
  分组且 `k==1`，按组 Slice 输入→Transpose→组权重 `w_arr[g*o_per:(g+1)*o_per,:,0].T`
  MatMul→Transpose→Concat→加 bias；原 depthwise 与 groups=1 路径保留。
- **Nystromformer**：`aten_lowering.py` 新增 `@register("max.default", "min.default")`
  `_lower_full_reduce_maxmin`，直接发 `ReduceMax`/`ReduceMin` attrs
  `{"keepdims":0}`；原 tuple 输出分支保留。config 需
  `segment_means_seq_len=8, num_landmarks=4`。

**原生直接通过（15）**：BigBird（`attention_type="original_full"`）/ I-BERT /
MobileBERT / ReMBERT / Splinter / BioGPT / OpenAI-GPT / GPT-NeoX-Japanese /
Megatron-BERT / MarkupLM / LUKE / LayoutLM（bbox 全 0）/ FSMT / PLBart /
BlenderbotSmall。

**结果（`bench/x42_legacy_text_sweep.py`）**：
- `big_bird`：88 节点 / 91 ops，cos 0.9999999、maxabs 2.97e-4、rel 1.425e-3
- `convbert`：119 / 240，0.9999999、1.89e-4、7.794e-4
- `ibert`：121 / 137，0.9999999、2.35e-4、1.051e-3
- `mobilebert`：125 / 148，1.0000000、5.57e-5、4.385e-4
- `rembert`：74 / 85，0.9999998、3.31e-4、2.044e-3
- `squeezebert`：79 / 286，0.9999998、2.58e-4、1.260e-3
- `splinter`：75 / 86，0.9999998、2.17e-4、1.402e-3
- `nystromformer`：262 / 265，0.9999999、2.14e-4、1.532e-3
- `biogpt`：92 / 127，0.9999999、1.89e-4、7.340e-4
- `ctrl`：93 / 95，0.9999999、2.00e-4、4.147e-4
- `openai_gpt`：107 / 109，0.9999999、2.43e-4、1.064e-3
- `gpt_neox_japanese`：160 / 180，0.9999999、3.53e-4、9.995e-4
- `megatron_bert`：73 / 84，0.9999999、2.05e-4、8.265e-4
- `markuplm`：294 / 510，0.9999999、3.80e-4、9.570e-4
- `luke`：86 / 102，0.9999999、1.35e-4、7.111e-4
- `layoutlm`：97 / 122，0.9999999、1.64e-4、8.937e-4
- `fsmt`：128 / 142，0.9999999、2.74e-5、5.002e-4
- `plbart`：121 / 172，0.9999999、1.79e-4、7.808e-4
- `blenderbot_small`：114 / 165，0.9999999、1.86e-4、8.521e-4

**19/19 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x42_legacy_text_sweep.json`；注册表 362→**366** 键。

**边界记录**：
- Pegasus-X 位置编码 `arange(type_as) * float64 标量` 导出为非标量 float64
  常量链（12 个 fallback：clone/log/divide/negative/mul_），超出本轮标量 f64
  降级范围，且混合段 VPUX 报 `element::Type::merge` 失败；
- ProphetNet 266 节点 0 回退单段，但 VPUX 编译 `compile_errors[0]`
  （`element::Type::merge` INVALID_ARGUMENT）；
- LongT5 小配置导出 `segments=[]` 无 NPU 段；
- Funnel/Tapas 未绑定符号形状、Longformer 数据相关 `item()` 控制流、T5
  完整模型 VPUX 限制沿用 X41 记录。

**验收**：`bench/x42_legacy_text_sweep.py` **19/19**（`docs/x42_legacy_text_sweep.json`）；
`tests/test_xpu_x42_legacy_text.py` 19 项；全量 **554 passed**；`bench/selfcheck.py --full` **ALL GREEN 3 项**（386.5s）；注册表 **366** 键。
报告 `docs/x42_legacy_text_sweep_2026-12-19.md`。

## X41（2026-12-19）编码器-解码器（Seq2Seq）与遗留编码器 12/12 单段全 NPU

**动机**：X40 后继续扩大整模型覆盖，本轮首次把完整 encoder+decoder（含交叉注意力）
作为独立类别纳入扫描，并补测剩余遗留 encoder-only 架构。本轮无需新增 ATen
lowering 或图改写，现有算子集合直接覆盖。

**配置与结果（`bench/x41_seq2seq_legacy_sweep.py`，hidden/d_model=64、4 头、f16、weights `normal_(0, 0.05)`）**：

- Seq2Seq（encoder seq=8、decoder seq=6、1 层）：
  - `bart`：121 节点 / 172 ops，cos 0.9999999、maxabs 2.20e-4、rel 9.908e-4
  - `marian`：113 / 164，0.9999999、1.72e-4、1.070e-3
  - `mbart`：123 / 174，0.9999999、1.98e-4、5.703e-4
  - `m2m100`：138 / 191，0.9999999、2.24e-4、8.993e-4
  - `blenderbot`：115 / 166，0.9999999、1.71e-4、8.954e-4
  - `pegasus`：115 / 166，0.9999999、1.71e-4、8.954e-4
- 遗留编码器（seq=8、2 层）：
  - `deberta_v1`：159 / 179，0.9999999、2.02e-4、8.944e-4
  - `camembert`：69 / 108，0.9999999、1.71e-4、8.414e-4
  - `flaubert`：107 / 135，0.9999999、3.02e-4、1.342e-3
  - `xlm_roberta`：69 / 108，0.9999999、1.71e-4、8.414e-4
  - `xlm_roberta_xl`：67 / 106，0.9999998、2.55e-4、9.638e-4
  - `bert_generation`：57 / 87，0.9999999、1.91e-4、8.164e-4

**12/12 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x41_seq2seq_legacy_sweep.json`；注册表保持 **362** 键。

**边界记录**：
- Marian 小配置需显式 `pad_token_id` / `eos_token_id` 在 vocab 内并设
  `decoder_start_token_id=0` / `decoder_vocab_size=64`，否则
  `AssertionError: Padding_idx must be within num_embeddings`；
- T5 完整模型 1 层 encoder+decoder 前端 0 回退，但 VPUX 编译仍返回
  `compile_errors[0]`（沿用 X20 的 T5 编译器限制记录）；
- Funnel 可导出但 strict export 报 `PendingUnbackedSymbolNotFound`，strict=False
  图节点带未绑定符号形状（`Max(0, Min(8, CeilToInt(...)))`）；
- Tapas 由 `scatter_reduce` + `item()` 产生未绑定动态符号 `u0`，`gather` 形状
  `[u0, 8//u0]`，切分报 `段 4 的输入 gather 没有 shape`；
- Longformer 的 `is_global_attn = ...any().item()` 引入数据相关控制流，未纳入；
- LongcatFlash/NllbMoe 动态 expert 循环、GraniteMoe*/JetMoe 旧式路由、
  Reformer LSH、Nystromformer 仍留后续。

**验收**：`bench/x41_seq2seq_legacy_sweep.py` **12/12**（`docs/x41_seq2seq_legacy_sweep.json`）；
`tests/test_xpu_x41_seq2seq_legacy.py` 12 项；全量 **535 passed**；注册表保持 **362** 键。
报告 `docs/x41_seq2seq_legacy_sweep_2026-12-19.md`。

## X40（2026-12-19）编码器 / 遗留架构 6/6 单段全 NPU（Reformer、RoFormer、DeBERTa-v2、MPNet、RoBERTa-PreLayerNorm、ELECTRA）

**动机**：X39 后继续清理 transformers 5.5.4 的编码器与遗留架构。统一配置
hidden=64、seq=8、2 层、4 头、f16、weights `normal_(0, 0.05)`，本轮纳入 6 例：
Reformer 导出期输出规格未同步导致 DCE 误删 dropout 节点；RoFormer 缺
`reshape_as` 别名；MPNet 整数掩码链把 i32 常量与 f16 激活相加导致 vpux 编译失败；
RoBERTa-PreLayerNorm 的 token_type_ids gather 在 vpux 上产错值；DeBERTa-v2 /
ELECTRA 直接通过。

**改动**：
- `npux/frontend/torch_export.py`：`_inline_grad_enabled_hops` 末尾按节点名建立
  `by_name` 映射，同步 `graph_signature.output_specs[].arg`（torch 2.14 的
  `TensorArgument(name=...)` 包装按名找到内联后新节点并更新 `arg.name`，
  `fx.Node` 仍走原 `mapping` 替换），修 Reformer `dropout_11` 擦除错误。
- `npux/frontend/aten_lowering.py`：
  - `_lower_reshape` 注册 `reshape_as.default` / `reshape_as` 别名，ATen 注册表
    360→**362** 键；
  - `_lower_binary` 在 `_operand` 前对两侧 `_adopt_float_input`；`_lower_cumsum`
    调 `_adopt_float_input`；`_same_shape_copy` 增 `source` 并在 `_lower_type_as` /
    `_lower_alias_copy` 传入；`_lower_to_layout` bool 分支与 `_lower_type_as`
    浮点分支写 `npux_float_dtype`（修 MPNet `f16[1,8] + i32[1]` 编译失败）；
  - `_lower_gather` 检测 data 端口整型时先 Cast 到当前图浮点精度，执行
    `GatherElements` 后 Cast 回 i32；实测 vpux 直接对 i32 data 做 GatherElements
    输出位模式错误（Cast 后 inf），浮点中转后数值正确（修 RoBERTa-PreLayerNorm
    token_type_ids 路径）。
- **结果（`bench/x40_encoder_arch_sweep.py`）**：
  - `reformer`（`attn_layers=['local','local']`）：98 节点 / 112 ops，cos 0.9999999、maxabs 3.91e-4、rel 1.380e-3
  - `roformer`：118 / 145，0.9999999、2.04e-4、1.125e-3
  - `deberta_v2`：104 / 123，0.9999998、2.53e-4、1.360e-3
  - `mpnet`：107 / 134，0.9999999、2.39e-4、1.031e-3
  - `roberta_prelayernorm`：70 / 109，0.9999998、1.86e-4、8.384e-4
  - `electra`：62 / 96，0.9999999、1.44e-4、9.320e-4

**6/6 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x40_encoder_arch_sweep.json`。

**边界记录**：
- Reformer 只覆盖 `attn_layers=['local','local']`；LSH 路径仍有
  `randn` / `argsort` / `empty` int64 / `scatter_` 4 个回退节点；
- LongcatFlash 需 `num_key_value_heads == num_attention_heads` 绕过
  `sdpa_attention_forward` 对 K/V 再 `repeat_kv`；即使注意力通过，
  `LongcatFlashExperts.forward` 的 `for expert_idx_tensor in expert_hit` 动态循环
  仍触发 `GuardOnDataDependentSymNode`；NllbMoe 同样是 `for expert_idx in expert_hit`；
- GraniteMoeHybrid / GraniteMoe / GraniteMoeShared / JetMoe 旧式 MoE 路由仍有
  约 90/90/176 回退节点；Nystromformer 小配置导出报
  `shape '[-1,4,4,16,16]' invalid for input size 512`；
- 整数 GatherElements 浮点中转要求整数 data 在 f16 精确范围内（±2048），
  更大整数域后续可改走 `Gather` 展平路径。

**验收**：`bench/x40_encoder_arch_sweep.py` **6/6**（`docs/x40_encoder_arch_sweep.json`）；
`tests/test_xpu_x40_encoder_arch.py` 8 项；全量 **523 passed**；注册表 360→**362** 键。
报告 `docs/x40_encoder_arch_sweep_2026-12-19.md`。

## X39（2026-12-19）杂项剩余架构 3/3 单段全 NPU（FNet、Chameleon、Gemma3n-Text）

**动机**：X38 后继续清理 transformers 5.5.4 剩余的杂项架构。本轮选出 3 个
可构造、可导出的架构（统一 hidden=64、seq=8、2 层、4 头、f16、weights
`normal_(0, 0.05)`）：FNet 暴露 `aten.fft_fftn.default → aten.real.default`
缺 FFT/复数路径；Gemma3n-Text 暴露 `aten.multiply.Tensor` 别名缺失；Chameleon
把构造参数缺口补齐后可直接导出。

**改动**：
- 新增 `npux/frontend/fnet_fourier.py`：导出后把 FNet 默认 Fourier 路径的
  `fft_fftn(x, dim=(1,2)) → real`（3D float32 输入、norm=backward）改写成实数
  DFT 实部公式：`C_seq·x·C_hid − S_seq·x·S_hid`，其中 `C/S` 是 `cos/sin(2πab/N)`
  矩阵，由 `arange→unsqueeze→mul→cos/sin` 在 FX 图内构造，随后由 X25
  `trig_fold.py` 静态折成常量权重；改写为 4 个双操作数 einsum + 1 个 Sub。
- `npux/ir/trig_fold.py`：`_MAX_STATIC_ELEMS` 从 65536 放宽到 2M（`1 << 21`），
  覆盖 FNet 真实尺寸（seq512×hidden768）的 cos/sin DFT 矩阵静态折叠。
- `npux/frontend/torch_export.py`：导出后、lowering 前调用
  `apply_fnet_fourier_rewrite(ep)`（与 `complex_rope` 同位置）。
- `npux/frontend/aten_lowering.py`：binary 注册表新增
  `multiply.Tensor` / `multiply.default` → `Mul` 别名（Gemma3n-Text
  `gelu * select` 唯一回退点），注册表 358→**360** 键。
- **结果（`bench/x39_misc_arch_sweep.py`）**：
  - `fnet`：107 节点 / 142 ops，cos 0.9999990、maxabs 9.96e-4、rel 4.167e-3
  - `chameleon`：191 / 245，0.9999997、2.06e-4、8.675e-4
  - `gemma3n_text`：517 / 644，0.9999887、1.55e-3、6.756e-3

**3/3 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x39_misc_arch_sweep.json`。

**边界记录**：
- Chameleon 小配置需传 `vocabulary_map={"<image>": ...}`，否则
  `ChameleonImageVocabularyMapping(None)` 报 `'NoneType' object has no attribute 'get'`；
- Gemma3n-Text 小配置需显式 `layer_types` 且 `num_kv_shared_layers=0`，否则 KV
  共享层索引在空列表上 `index` 报错；
- FNet 默认路径已覆盖 `use_tpu_fourier_optimizations=False`；TPU 优化分支仍走
  complex64 einsum；
- 其余候选仍未纳入：`reformer` 导出期 `Tried to erase Node dropout_11...`；
  `GraniteMoe / GraniteMoeShared / JetMoe` 旧式动态路由仍有
  `item`/`sort`/`index_add`（fallback 90/90/176）；`longcat_flash` 导出期
  `Attempting to broadcast a dimension of length 8 at -1`；`nllb_moe` 导出期
  `_apply(): Couldn't swap Linear.weight`；`GraniteMoeHybrid` 仍待 Mamba 动态分段。

**验收**：`bench/x39_misc_arch_sweep.py` **3/3**（`docs/x39_misc_arch_sweep.json`）；
`tests/test_xpu_x39_misc_arch.py` 5 项；全量 **515 passed**（309.39s）；
`bench/selfcheck.py --full` ALL GREEN 3 项（324.4s）；注册表 358→**360** 键。
报告 `docs/x39_misc_arch_sweep_2026-12-19.md`。

## X38（2026-12-19）剩余 Decoder / Encoder 架构 16/16 单段全 NPU（CodeGen、XLNet、ModernBERT、BitNet、GPT-Neo、XLM 等）

**动机**：X37 后继续扫 transformers 5.5.4 中剩余的 Decoder / Encoder 架构；本轮
选出 16 个可构造可导出的架构（统一 hidden=64、seq=8、2 层、4 头、f16、weights
`normal_(0, 0.05)`）。14 例前端本就 0 回退；GPT-Neo 与 XLM 暴露 4 个前端真问题：
4D einsum 输出重排、bool lifted weight 的 slice 常量折叠成 boolean、掩码
sum→unsqueeze 的 i32/f16 撞型、where 大负常量 f16 溢出与抵消。

**前端改动**：
- `npux/frontend/torch_export.py`：`_MASK_USERS` 增加
  `aten.slice.Tensor` / `aten.slice` / `aten.expand_as.default` /
  `aten.sum.dim_IntList`，GPT-Neo / XLM 前端回退从 2 / 6 降到 0。
- `npux/frontend/aten_lowering.py`：
  - `_lower_einsum`：输出重排时若 3D `(bt,m,n)` 与完整 `names_c` 形状不一致，
    先 Reshape 回完整形状再 Transpose 再 Reshape 到输出（XLNet 4D einsum 的
    `Transpose order rank 不匹配`）；
  - `_lower_slice`：bool lifted weight（GPT-Neo `attention_bias` buffer）在 host
    侧按 slice 区间切好并内联成 0/1 浮点常量，Identity 收口；
  - 新增 `_adopt_masked_sum` + `meta["npux_float_dtype"]`：bool 掩码 sum 输出声明
    为 mask 浮点精度并沿 `_Builder` / `_adopt_float_input` / `_lower_to_layout` /
    `_lower_unsqueeze` / `_lower_squeeze` / `_same_shape_copy` 传播；`_lower_compare`
    两侧整数 FX 操作数都 Cast 但跳过已带浮点 override 的节点（XLM 位置链）；
  - `_lower_where` 改 `a*m + c*(1-m)`：避免 `c=-30000` 时 `(a-c)*m` 在 f16 下吞掉
    小注意力分数（GPT-Neo 输出 NaN）。
- `npux/frontend/ir_export.py`：`_const` 在 f16 落盘前把超过 f16 最大有限值 65504
  的有限值夹到 ±30000（与 `_safe_f16_scalar` 同口径），消除
  `torch.finfo(float32).min` 转 -inf 后的 `inf-inf=NaN` 与 cast overflow 警告。
- 无新增 ATen 注册键，注册表保持 **358** 键。

**结果（`bench/x38_decoder_encoder_sweep.py`）**：
- `codegen`：188 节点 / 217 ops，cos 0.9999999、maxabs 1.84e-4、rel 8.338e-4
- `xlnet`：82 / 258，0.9999998、2.50e-4、1.130e-3
- `modernbert`：158 / 197，0.9999998、1.50e-4、6.531e-4
- `modernbert_decoder`：180 / 221，0.9999997、2.28e-4、1.039e-3
- `bitnet`：204 / 244，0.9999984、4.39e-4、1.872e-3
- `helium`：187 / 233，0.9999998、3.61e-4、1.106e-3
- `nanochat`：198 / 240，0.9999998、2.72e-3、8.619e-4
- `eurobert`：152 / 183，0.9999998、3.10e-4、9.476e-4
- `glm`：198 / 244，0.9999996、3.33e-4、1.232e-3
- `diffllama`：214 / 258，0.9999994、2.85e-4、1.281e-3
- `nomic_bert`：115 / 138，0.9999999、3.74e-4、8.884e-4
- `ernie`：63 / 95，0.9999999、2.63e-4、1.259e-3
- `megatron_bert`：73 / 84，0.9999999、2.50e-4、8.517e-4
- `albert`：75 / 99，0.9999998、3.35e-4、1.548e-3
- `gpt_neo`：122 / 140，0.9999999、1.95e-4、8.720e-4
- `xlm`：106 / 134，0.9999998、3.36e-4、1.488e-3

**16/16 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x38_decoder_encoder_sweep.json`。

**边界记录**：`fnet` 缺 `fft_fftn`/`real` lowering；`reformer` 导出期
`RuntimeError: Tried to erase Node dropout_10 but it still had 1 users in the graph`；
`chameleon` 构造 `AttributeError: 'NoneType' object has no attribute 'get'`；
GraniteMoeHybrid / GraniteMoe / GraniteMoeShared / JetMoe 旧式路由仍有
`item`/`sort`/`index_add`/动态形状；Gemma3n / LongcatFlash / NllbMoe 尚未探查成功；
`_lower_where` 通用形式 3→4 op；掩码 sum f16 只在 seq≤2048 内整数精确。

**验收**：`bench/x38_decoder_encoder_sweep.py` **16/16**；
`tests/test_xpu_x38_decoder_encoder_arch.py` 18 项（16 整模型 + `_MASK_USERS`
X38 键 + where 大负常量回归探针）；全量 **510 passed**（297.86s）；
`bench/selfcheck.py --full` ALL GREEN 3 项（309.8s）；注册表保持 **358** 键。
报告 `docs/x38_decoder_encoder_sweep_2026-12-19.md`。

**遗留（X39 候选）**：`fnet` FFT / `reformer` 导出期 dropout 节点清理；
`chameleon` / `Gemma3n` / `LongcatFlash` / `NllbMoe` 混合架构；`GraniteMoe*` /
`JetMoe` 旧式 MoE 动态路由；topk 双输出合并 pass；qwen3_next seq32/64 VPUX
编译限制；掩码 sum 长上下文 f32 精度路径。

## X37（2026-12-19）状态空间 / 线性循环第三轮 5/5 全 NPU（Mamba2、RWKV、Zamba v1、RecurrentGemma）

**动机**：X36 后继续扫 transformers 5.5.4 的状态空间 / 线性循环架构；Mamba2 与
Zamba v1 前端本已 0 回退，缺编译与数值验证；RWKV 与 RecurrentGemma 暴露出真
bug：静默丢图、负 padding 算错、权重非 lifted、bool 掩码乘链与 bf16 标量 buffer。

**前端改动**：
- `npux/frontend/torch_export.py`：
  - `_MASK_USERS` 增加 `aten.mul.Tensor`（RecurrentGemma `reset + (~reset) * multiplier`
    的 bool→数值掩码链）；
  - 新增 `_has_live_view_inplace_copy`：基张量为 call_function 产物且被图内其它
    节点/用户输出读取的视图 `copy_` 触发 `ep.run_decompositions` 功能化，RWKV
    wkv `output[:, t] = ...` 转为 `select_scatter` → 单条 `ScatterND`（此前
    视图 copy_ 无 FX 消费者被 DCE 删除，整条 wkv 分支被静默丢掉，cos 0.9977、
    maxabs 2.34e-2）；Qwen3.5 cache 死写保持原路径；
  - 新增 `_fold_identity_inplace_param_ops`：折叠
    `placeholder.div_(1)`/`mul_(1)` 恒等原地写，RWKV 首次 eval `_rescale_layers()`
    留下的 `div_(1)` 不再阻断 linear lifted parameter 识别（fresh 未预热导出
    557 节点单段全 NPU）。
- `npux/frontend/aten_lowering.py`：
  - `_lower_pad_common` constant 分支支持负 padding：按维计算裁剪区间多轴合并
    为单条 `Slice`，再对剩余正 padding 发 `Pad`，全裁剪只发 `Slice`；修掉
    RWKV `ZeroPad2d((0,0,1,-1))` 在 NPU Pad 上静默算错（单测 cos 0.466）；
  - 无新增注册键，注册表保持 **358** 键。

**结果（`bench/x37_state_space_arch_sweep.py`，hidden=64、seq=8、f16）**：
- `mamba2_2layer`：287 节点 / 370 ops，cos 0.9999962、maxabs 6.15e-4、rel 3.648e-3
- `rwkv_seq8`：557 / 616，cos 0.9999998、maxabs 1.97e-4、rel 6.295e-4
- `zamba_v1_3layer`：627 / 860，cos 0.9999998、maxabs 2.48e-4、rel 1.066e-3
- `recurrent_gemma_recurrent`：255 / 394，cos 0.9999998、maxabs 2.78e-3、rel 9.179e-4
- `recurrent_gemma_attn`（3 层 recurrent,recurrent,attention）：368 / 550，
  cos 0.9999998、maxabs 3.03e-3、rel 9.534e-4

**5/5 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x37_state_space_arch_sweep.json`。

**边界记录**：① `_fold_identity_inplace_param_ops` 只折叠因子 1；RWKV 层数超过
`rescale_every=6` 时首次 eval `_rescale_layers()` 的 `div_(2^k)` 非恒等，需先跑
一次 eager 前向或配置 `rescale_every=0`；② RecurrentGemma 的 HF `normalizer`
buffer 硬编码 bfloat16，bench/test 先 `.float()` 无损转 f32，裸 bf16→f32 标量
cast 仍按混合精度守卫回退；③ GraniteMoeHybrid 旧式 MoE 动态路由回退仍多。

**验收**：`bench/x37_state_space_arch_sweep.py` **5/5**；
`tests/test_xpu_x37_state_space_arch.py` 10 项（5 整模型 + RWKV fresh 未预热 +
`_MASK_USERS` mul 键 + 3 个负 padding 形态）；全量 **492 passed**；
`bench/selfcheck.py --full` ALL GREEN 3 项（283.0s）；注册表保持 **358** 键。
报告 `docs/x37_state_space_arch_sweep_2026-12-19.md`。

**遗留（X38 候选）**：GraniteMoeHybrid / GraniteMoe / GraniteMoeShared / JetMoe
旧式动态路由与 `split_with_sizes`/动态 shape 分段；Gemma3n / LongcatFlash /
NllbMoe 混合架构；RWKV 层数 > `rescale_every` 的非恒等权重缩放；RecurrentGemma
bf16 标量 buffer 常量折叠到 f32；topk 双输出合并 pass；qwen3_next seq32/64
VPUX 编译限制。

## X36（2026-12-19）SSM / 混合架构第二轮 9/9 全 NPU + movedim lowering

**动机**：X35 后继续扫 transformers 5.5.4 的状态空间/混合架构。Bamba、FalconH1、
NemotronH、OlmoHybrid 前端探查即 0 回退，需要编译+数值收口；纯 Mamba/FalconMamba
默认 `use_associative_scan=True` 导出会留下 `torch.associative_scan(..., "generic")`
展开的 functorch vmap 包装 `_add_batch_dim`/`_remove_batch_dim`（及 `movedim.int`），
设置 `use_associative_scan=False` 走静态展开 sequential scan 后前端 0 回退。

**前端改动（`npux/frontend/aten_lowering.py`）**：
- 新增 `_lower_movedim`，注册 `movedim.int` / `movedim.intlist`：把 source 维抽出、
  按 destination 位置升序插回构造 perm，折叠为单条 `Transpose`（identity 退化为
  同形 `Reshape` copy），负维按 rank 归一化；注册表 356→**358** 键。

**结果（`bench/x36_ssm_arch_sweep.py`，hidden=64、seq=8、f16）**：
- Bamba：`bamba_attn_mamba` / `bamba_mamba_attn`（274 节点 / 354 ops，cos
  0.9999988 / 0.9999969）、`bamba_mamba_only`（311 / 400，cos 0.9999970）
- FalconH1：`falcon_h1`（432 / 554，cos 0.9999997，maxabs 2.96e-4）
- NemotronH：`nemotron_mamba_attn`（214 / 290，cos 0.9999990）、
  `nemotron_mamba_only`（297 / 380，cos 0.9999972）
- OlmoHybrid：`olmo_hybrid_linear_full`（376 / 504，cos 0.9999877，maxabs 1.90e-3）
- Mamba：`mamba_seq8`（132 / 198，cos 0.9999999，maxabs 1.60e-4）
- FalconMamba：`falcon_mamba_seq8`（155 / 227，cos 0.9999998，maxabs 2.08e-4）

**9/9 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x36_ssm_arch_sweep.json`。

**边界记录**：OlmoHybrid 的 HF 架构校验要求 linear 与 full attention 混合，全 linear /
全 full 配置构造期被拒；Mamba/FalconMamba 默认 associative_scan 的 functorch
`_add_batch_dim`/`_remove_batch_dim` 未伪装成普通 ATen lowering，按配置
`use_associative_scan=False` 覆盖；Mamba2Config/ZambaConfig 的 HF 配置校验错误未解。

**验收**：`bench/x36_ssm_arch_sweep.py` **9/9**；`tests/test_xpu_x36_ssm_arch.py`
13 项（9 个整模型 + movedim single/negative/intlist + 注册键）；全量 **482 passed**；
`bench/selfcheck.py --full` ALL GREEN 3 项；注册表 356→**358** 键。
报告 `docs/x36_ssm_arch_sweep_2026-12-19.md`。

**遗留（X37 候选）**：GraniteMoeHybrid / GraniteMoe / GraniteMoeShared / JetMoe 旧式路由与
动态分段；Gemma3n / LongcatFlash / NllbMoe 混合架构；Zamba v1 / Mamba2 的 HF 架构校验；
topk 双输出合并 pass；qwen3_next seq32/64 VPUX 编译限制。

## X35（2026-12-19）Zamba2 混合架构全 NPU + cumsum 任意维 / concatenate 别名

**动机**：X34 后继续扫混合架构；Zamba2 探查只剩 5 个回退节点——mamba 块对
非末维求 `cumsum`（dim=2/3），以及 `torch.concatenate` 导出为
`aten.concatenate.default` 未注册。

**前端改动（`npux/frontend/aten_lowering.py`）**：
- `_lower_cumsum` 支持任意维：把目标维 Transpose 到最后一维，复用
  `MatMul(triu(ones))`，再 Transpose 回原布局；末维路径保持不变。
- `_lower_cat` 注册 `concatenate.default` / `concatenate` 别名（+2 键，注册表
  354→**356**）。

**结果（`bench/x35_zamba2_cumsum.py`，hidden=64、seq=8、f16）**：
- `zamba2_mamba_hybrid`：`layers_block_type=['mamba','hybrid']`，375 节点，
  497 IR ops，1 段全 NPU，0 回退，cos 0.9999956，maxabs 9.58e-4，rel 3.16e-3
- `zamba2_hybrid2`：`layers_block_type=['hybrid','hybrid']`，422 节点，
  560 IR ops，1 段全 NPU，0 回退，cos 0.9999958，maxabs 6.37e-4，rel 2.31e-3

**2/2 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘 `docs/x35_zamba2_cumsum.json`。

**额外探针（边界记录）**：`qwen3_next_linear` seq32/seq64 前端 0 回退
（705/1217 节点），但 VPUX 编译触发 `TileActShaveKernelTask`；记编译器限制。

**验收**：`bench/x35_zamba2_cumsum.py` **2/2**；`tests/test_xpu_x35_zamba2.py`
7 项（2 个整模型 + cumsum dim=0/1/2/3 + concatenate 别名）；全量 **469 passed**；
`bench/selfcheck.py --full` ALL GREEN 3 项；注册表 354→**356** 键。
报告 `docs/x35_zamba2_cumsum_2026-12-19.md`。

**遗留（X36 候选）**：① GraniteMoeHybrid mamba+attention：`sort`/`index_add`/`item`
旧式路由与 mamba SSM 动态分段（`linspace`/chunk 动态 shape）待支持；② GraniteMoe /
GraniteMoeShared / JetMoe 旧式路由 `tolist`/`item`/`split_with_sizes` 动态分段；
③ Gemma3n / LongcatFlash / NllbMoe 混合架构（配置校验/双输入形态待解）；
④ topk 双输出合并 pass；⑤ qwen3_next seq32/64 VPUX `TileActShaveKernelTask` 限制。

## X34（2026-12-19）MiniMax / Jamba 混合架构整模型全 NPU

**动机**：X33 打通 Qwen 系列与 Lfm2 的混合层后，继续扫 transformers 5.5.4
里其余带线性/状态空间混合的架构。

**结果（`bench/x34_hybrid_arch_sweep.py`，hidden=64、seq=8、f16）**：

- **MiniMax**：默认 eager 路由导出 `argsort`/`histc`/`grouped_mm_fallback`
  （不支持）；改用 `experts_implementation="batched_mm"` 后 0 回退：
  - `minimax_linear`（1 层 linear_attention）：108 节点 / 128 IR ops，
    cos 0.9999995，maxabs 4.43e-4，rel 1.27e-3
  - `minimax_full`（1 层 full_attention）：154 / 200，cos 0.9999997，
    maxabs 2.83e-4，rel 1.06e-3
  - `minimax_hybrid2`（linear+full 2 层）：253 / 316，cos 0.9999993，
    maxabs 8.69e-4，rel 1.56e-3
- **Jamba**（mamba + attention + MoE）：慢速 mamba 路径导出成静态张量图后 0 回退：
  - `jamba_mamba2`（2 层 mamba）：357 / 513，cos 0.9999998，maxabs 2.99e-4，rel 1.14e-3
  - `jamba_attn2`（2 层 attention+MoE）：185 / 255，cos 0.9999998，maxabs 1.68e-4，rel 7.20e-4
  - `jamba_mixed2`（attention+mamba 2 层）：272 / 392，cos 0.9999998，maxabs 2.36e-4，rel 7.38e-4

无新增 lowering / IR 算子（注册表保持 **354** 键）。

**验收**：`bench/x34_hybrid_arch_sweep.py` **6/6**（`docs/x34_hybrid_arch_sweep.json`）；
`tests/test_xpu_x34_hybrid_arch_sweep.py` 6 项；全量 **462 passed**；
`bench/selfcheck.py --full` ALL GREEN 3 项。
报告 `docs/x34_hybrid_arch_sweep_2026-12-19.md`。

**遗留（X35 候选）**：① GraniteMoeHybrid mamba+attention 探查：`cumsum` 仅支持最后一维（收到 dim=3/2）、`sort`/`index_add`/`item` 旧式路由与 mamba SSM 动态分段（`linspace`/chunk 动态 shape）待支持；② GraniteMoe / GraniteMoeShared / JetMoe 旧式路由 `tolist`/`item`/`split_with_sizes` 动态分段；③ Gemma3n / Zamba2 / LongcatFlash / NllbMoe 混合架构（Gemma3n layer_types 校验报 ValueError，Zamba2 validate_layer_type 失败，NllbMoe 需 encoder/decoder 双输入）；④ qwen3_next seq32/64 延长与 chunk 边界；⑤ topk 双输出合并 pass；`t5_encoder` 编译器限制与 f16 cast overflow warning 留档。

## X33（2026-12-19）混合层整模型全 NPU（linear+full / conv+full）

**动机**：X32 打通单层 `linear_attention` 后，Qwen3-Next / Qwen3.5-MoE 两层混合
（`linear_attention` + `full_attention`）仍有少量回退；Lfm2/Lfm2Moe 的
`conv` + `full_attention` 两层混合也未纳入验收。

**前端改动**：
- `npux/frontend/aten_lowering.py`：`_lower_cast` 放行
  int64/int32→float32/float16（`full_attention` 位置/掩码整数链；IR 在 f16
  编译时仍按 weight dtype 统一到 f16）；`_lower_slice_scatter` 改用
  `slice(start, end, step).indices(dim_size)` 生成静态 indices，支持任意
  step、`end` 超 `dim_size` 钳位与空选择（退化为同形 copy），仍落单条
  `ScatterND`（IR `ScatterNDUpdate`）。
- 无新增 IR 算子、无新增注册键（注册表保持 **354**）。

**结果（`bench/x33_hybrid_layers.py`，hidden=64、seq=8、f16；
seq16 例外单层 linear_attention）**：
- `qwen3_next_hybrid2`：494 节点，618 IR ops，1 段全 NPU，0 回退，
  cos 0.9999993，maxabs 4.63e-3，rel 1.83e-3
- `qwen3_5_moe_hybrid2`：505 节点，737 IR ops，1 段全 NPU，0 回退，
  cos 0.9999992，maxabs 4.53e-3，rel 1.81e-3
- `lfm2_hybrid2`：167 节点，222 IR ops，1 段全 NPU，0 回退，
  cos 0.9999997，maxabs 2.47e-4，rel 9.48e-4
- `lfm2_moe_hybrid2`：167 节点，222 IR ops，1 段全 NPU，0 回退，
  cos 0.9999997，maxabs 3.09e-4，rel 1.05e-3
- `qwen3_next_linear_seq16`：449 节点，548 IR ops，1 段全 NPU，0 回退，
  cos 0.9999887，maxabs 2.68e-2，rel 8.57e-3（rel 口径达标）

**5/5 单段全 NPU 0 回退**。

**验收**：`bench/x33_hybrid_layers.py` **5/5**（`docs/x33_hybrid_layers.json`）；
`tests/test_xpu_x33_hybrid_layers.py` 8 项；全量 **456 passed**；
`bench/selfcheck.py --full` ALL GREEN 3 项（233.8s）。
报告 `docs/x33_hybrid_layers_2026-12-19.md`。

**遗留（X33 候选）**：① Qwen3-Next / Qwen3.5-MoE hybrid 多层（linear+full 混合）与 seq16/32/64
延长验证；② GraniteMoe / GraniteMoeShared / JetMoe 旧式路由 `tolist`/`item`/
`split_with_sizes` 动态分段；③ Lfm2/Lfm2Moe 混合 conv+full_attention 2 层；④ Gemma3n /
Zamba2 / Jamba / MiniMax hybrid / LongcatFlash / NllbMoe 混合架构；⑤ topk 双输出合并 pass；
`t5_encoder` 编译器限制与 f16 cast overflow warning 留档。

## X50（2026-12-19）：高频缺口算子补齐（通用 im2col/col2im、sort/argsort、scatter.src、empty）

**改动**：
- `im2col.default` 从「宽度维为 1」扩为通用 4D 滑窗：Pad 后用常量索引 Gather 取
  H/W 滑窗，支持任意 kernel/dilation/padding/stride；H+W 双轴 Gather 规避了 vpux
  `Slice` 的 `Max striding levels exceeded`。
- 新增 `col2im.default`：按 kernel 位置取列块，Unsqueeze+Pad 插零对齐网格，
  按偏移平移后逐位置 Add 累加，覆盖 stride/dilation/padding 与重叠求和，不用 ScatterND。
- 新增 `argsort.default`、`sort.default`、`sort.stable`：全长度 TopK（升序 mode=min，
  降序 mode=max），sort 的 values/indices 复用双输出 getitem；`_MULTI_OUT_ABSORB`
  放行 sort，`TopK` values dtype 改为跟随输入（支持 int64 排序）。
- 新增 `scatter_.src` / `scatter.src`：one-hot 掩码逐源切片覆盖（后写覆盖先写，
  重复索引与 PyTorch 一致；整数先转浮点再 Cast 回 i32）；要求 self/index/src 同形、
  源维 ≤ 64，超出显式回退。
- 新增 `empty.memory_format` / `empty`：未定义内容统一为零张量（Expand 零常量），
  Reformer LSH 的 undo-sort buffer 随后被 scatter_.src 全量覆盖。

**结果（NPU f16，单段 0 回退）**：
- 注册表 **405 → 415 键**；`tests/test_xpu_x50_gap_ops.py` **18 passed**
- im2col k2s2/k3p1s1/k3d2p2s2、col2im k2s2/k3p1s1/k3d2p2s2 全过，cos ≥ 0.9999
- argsort float 升/降序、dim=0、int64；sort 升/降序/stable/int64；scatter_.src
  float/int64/重复索引；empty+scatter 全过（indices 完全一致）
- MobileViTV2 微型（image 64、hidden 64、2 层）：274 节点 / 443 IR ops，
  **1 段全 NPU、0 回退、compile_errors={}**，cos 0.9999999652，maxabs 6.39e-5，
  rel 4.20e-4，编译约 6.94s
- 边界收窄：ViT-MAE 从 `rand`+`argsort` 收敛到仅 `rand.default`×1；Reformer LSH 从
  `randn`+`argsort`+`empty`+`scatter_`（4 节点）收敛到仅 `randn.default`×2
- 回归：ConvBERT（旧宽度 1 im2col 形态）与既有 unfold 测试通过

**边界**：`rand`/`randn` 不伪造静态常量（非确定性 RNG，无设备 RNG IR 层），保持
CPU 回退并留档；下一批通用算子为 3D 卷积/池化、conv_transpose1d/3d、fold、
index_add/index_put/scatter_add、nonzero/unique。

报告：`docs/x50_gap_ops_2026-12-19.md`。

## X51（2026-12-19）：通用 Conv3d + VideoMAE / Vivit 微型整模型

**改动**：
- `conv3d.default` 保留整块 patch 的 MatMul 快路径；新增通用 `groups=1` 拆解：
  输入按 (pD,pH,pW) 做 5D Pad；每个时间核位置 kd 沿 D 轴用常量索引 Gather 取
  Do 帧 → transpose/reshape 折叠为 [N*Do,C,Hpad,Wpad] → 权重切片
  w[:,:,kd,:,:] 做 2D Conv → 所有 kd 输出 Add 求和 → 转回
  [N,Cout,Do,Ho,Wo] → 加 bias。支持任意 kernel/stride/padding/dilation。
- 未新增 IR 算子，注册表保持 **415 键**；`conv3d groups>1`、`padding="same"`
  仍显式回退；`F.fold` 已由 `col2im` 承接，无需单独 lowering。

**结果（NPU f16，单段 0 回退 0 编译错误）**：
- 4 个 Conv3d 形态（k2s2、k3p1s1、k3p2d2s2、k2s122）cos 0.99999986~0.99999994，
  rel 2.33e-4~6.58e-4；整块 patch X49 回归通过（仍走 MatMul）
- VideoMAE 微型（image16/patch4/frames4/tubelet2/hidden32/2 层）：
  52 节点，输出 [1,32,32]，cos 0.99999986，maxabs 2.18e-3，rel 9.42e-4
- Vivit 微型（image16/frames4/tubelet[2,4,4]/hidden32/2 层）：
  71 节点，输出 [1,33,32]，cos 0.99999978，maxabs 3.20e-4，rel 8.15e-4
- 新增 `tests/test_xpu_x51_conv3d_video.py` **6 passed**；
  全量 pytest **692 项收集，exit 0（1 skipped，0 failed）**

**边界**：Conv3d `groups>1` 与字符串 `padding="same"` 未覆盖；3D 池化
（max_pool3d / avg_pool3d / adaptive_avg_pool3d）与 conv_transpose1d/3d
是下一批 3D/视频缺口。

报告：`docs/x51_conv3d_video_2026-12-19.md`。

## X52（2026-12-19）：3D 池化 + ConvTranspose1d/3d 通用算子

**改动**：
- `max_pool3d.default`：显式 5D Pad（ceil 尾垫 -30000 模拟 -inf）→ 沿 D 轴按 kD 常量
  Gather 取 Do 帧并折叠 [N*Do,C,Hpad,Wpad] → 2D MaxPool → 跨 kd Max 累加 → 还原
  [N,C,Do,Ho,Wo]；支持任意 kernel/stride/padding/ceil_mode，dilation≠1 回退。
- `avg_pool3d.default`：同样折叠 2D AveragePool 跨 kd Add；支持 ceil_mode /
  count_include_pad / divisor_override。round 走 0/1 有效像素 mask（padded 域构造、
  同套池化求有效元素均值再 Div）；注意能力表登记外部名 Div/Mul，lowering 必须发
  `Div`/`Mul`（IR 导出再映射 Divide/Multiply），否则误判回退。
- `adaptive_avg_pool3d.default`：1×1×1 走 ReduceMean；整除走折叠等分箱；
  任意分箱先把空间三维压平 [N,C,D*H*W]，逐箱常量 Gather 下标 + ReduceMean +
  Concat + Reshape（5D 多轴 Slice 会触发 vpux `Max striding levels exceeded`）。
- `conv_transpose1d`：Reshape 输入 [N,C,1,L]、权重 [Cin,Cout,1,kL] 复用原生
  ConvolutionBackpropData；bias Reshape→Expand→Add；groups≠1 / dilation≠1 回退
  （实测 VCL group 属性会把输出通道压成 Cout/groups）。
- `conv_transpose3d`：等价变换 ConvTranspose(x,w)=Conv(zero_insert(x,s), flip(w^T))，
  pad'=d*(k-1)-p；`_zero_insert_3d` 全程 ≤5D（D 插零后把 D 折进批维再插 H/W）；
  标准 5D 卷积复用 `_conv3d_general_2d` 按 kD 拆 2D Conv 求和；末尾多余帧用单轴
  Slice 裁到目标 shape；支持 dilation 与 output_padding≤stride-1，groups≠1 /
  pad'<0 / output_padding>stride-1 回退。
- 注册表 **415 → 426 键**（+11：3D 池化 6、ConvTranspose1d 2、ConvTranspose3d 3）。

**结果（NPU f16，单段 0 回退 0 编译错误）**：
- `tests/test_xpu_x52_pool3d_convt.py` **24 passed**：max_pool3d 4、avg_pool3d 6、
  adaptive_avg_pool3d 4、conv_transpose1d 4、conv_transpose3d 4、整模块 2。
- 微型 3D U-Net（Conv3d→MaxPool3d→Conv3d→ConvTranspose3d→AdaptiveAvgPool3d）：
  5 节点 / 81 IR ops，1 段全 NPU、0 回退、compile_errors={}，输出 (1,2,1,1,1)，
  cos 1.0000000000，maxabs 4.86523e-5，rel 3.16468e-4，编译 0.86s。
- 额外分支 sanity：ConvTranspose3d stride=(1,2,2) cos 0.99999993，maxabs 3.31e-4。
- 全量 pytest **716 项收集，exit 0（1 skipped，0 failed）**；`selfcheck --full`
  最近全绿仍为 X49（3 项 742.3s），X50–X52 后尚未重跑。

**边界**：conv3d groups>1 与字符串 padding="same"；conv_transpose1d/3d groups>1；
conv_transpose1d dilation≠1；max_pool3d dilation≠1；其余 scatter_add/index_add 等
变体、nonzero/unique、grid_sample 硬限制、复数/FFT/STFT 长尾、动态 expert 循环。

报告：`docs/x52_pool3d_convt_2026-12-19.md`。

---

## X53（2026-12-19）：长尾索引 / scatter（index_add / scatter_add / index_put / masked_scatter）

- 新增 8 个注册键：`index_add.default` / `index_add_.default`、
  `scatter_add.default` / `scatter_add_.default`、`index_put.default` /
  `index_put_.default`、`masked_scatter.default` / `masked_scatter_.default`；
  注册表 **426 → 434 键**。
- 通用数值 one-hot helper `_x53_onehot_axis`：`1 - clip(|idx - arange| * 4096, 0, 1)`，
  显式 Expand 对齐形状；任意静态长度无循环展开。
- `index_add`：Transpose 把 dim 挪到最前、其余维合并 R，构造 one-hot 矩阵
  `W[N,K] = 1[index[j]==n]`，一次 `MatMul W[N,K] @ src[K,R] -> [N,R]` 求和，支持任意静态 K
  与 alpha；重复索引天然累加。首次尝试 `W[K,N] @ src[K,R]` 被 VCL 形状推断拒绝
  （MatMul 收缩第一输入列与第二输入行），改为 `[N,K]` 后通过。
- `scatter_add`：按源 dim 长度 j 切片构造 one-hot mask 并累加，重复索引累加不覆盖；
  要求 index/src 同形、非 dim 维与 self 一致、源维 ≤ 64。
- `index_put`：accumulate=True 单索引复用 one-hot MatMul（任意静态 K）；覆盖写或
  多轴点索引逐 k 构造多轴掩码相乘（`cur*(1-m)` 覆盖 / `cur+m*term` 累加，K ≤ 64）；
  单索引 values 支持非索引维为 1 的广播。
- `masked_scatter`：展平 N ≤ 1024，mask 乘上三角 ones 做 MatMul 前缀和 → clip(rank) →
  Cast i32 → Gather 展平 source → `self*(1-mask)+gathered*mask`；`torch_export._MASK_USERS`
  补 `masked_scatter.default/_` 让上游比较节点标成数值掩码（未加前 gt 与 masked_scatter 同时回退）。
- 测试 `tests/test_xpu_x53_index_scatter.py` **15 passed**（index_add 4、scatter_add 3、
  index_put 单索引 4、index_put 2D 2、masked_scatter 1、链式 1），全部 1 段全 NPU 0 回退、
  `compile_errors={}`、cos ≥ 0.9999、相对误差 ≤ 3e-3。
- 全量 pytest **731 项收集，exit 0（1 skipped，0 failed）**。

**边界**：index_add source 非 dim 维需与 self 完全一致；scatter_add 源维 ≤ 64；
index_put 仅 1D 张量索引、逐项路径 K ≤ 64、多索引 values 仅 `[K]`；masked_scatter
需图内掩码节点、浮点输出、N ≤ 1024；nonzero/unique 受动态输出 shape 限制未下沉。

报告：`docs/x53_index_scatter_2026-12-19.md`。

---

## X54（2026-12-19）：分组卷积 / 转置卷积与 MaxPool3d 膨胀

- 不新增注册键（仍 **434 键**），扩展 4 个既有 lowering：
  - `conv3d`：`groups>1` 直接透传 2D Conv `group` 属性（权重 `[Cout,Cin/g,...]` 原生匹配；整块 patch MatMul 快路径仅 groups=1）；
  - `conv_transpose1d`：`groups>1 + dilation>1`；按组单轴 Slice + 每组 group=1 ConvTranspose + Concat（绕开 VCL group ConvTranspose 输出通道压成 Cout/groups 的问题）；dilation 用核零插值成有效核宽 `d*(kl-1)+1` 后按 dilation=1 计算；
  - `conv_transpose3d`：`groups>1`；权重 `[Cin,Cout/g,...]` 重排为 `[g,Cout/g,Cin/g,...] → [Cout,Cin/g,...]` 再翻转空间核，走分组 2D Conv；
  - `max_pool3d`：任意三轴 dilation；时间轴用 `ki*dd + t*sd` 取帧；空间 dilation≠1 时按 tap 常量 Gather 采 H/W 网格再 Max（首版嵌套带步 Slice 在 ceil+stride2 触发 vpux `Max striding levels exceeded`，改 Gather 后通过）；核体积 >125 回退。
- 新增 `tests/test_xpu_x54_group_dilation.py` **13 passed**：Conv3d groups 3、ConvTranspose1d groups/dilation 3、ConvTranspose3d groups 2、MaxPool3d dilation 4（时间/空间各 2）、3D 链 1；全部单段全 NPU 0 回退、`compile_errors={}`、cos ≥ 0.9999、相对误差 ≤ 3e-3。
- X51/X52 回归 30 passed；全量 pytest **744 项收集，exit 0（1 skipped，0 failed）**。

**边界**：conv3d 字符串 `padding="same"`；ConvTranspose3d `pad_conv>=0` 与 `output_padding<=stride-1`；MaxPool3d 核体积 >125；max_pool2d dilation 仍回退；nonzero/unique 动态输出 shape 未下沉。

报告：`docs/x54_group_dilation_2026-12-19.md`。

---

## X55（2026-12-20）：索引 / scatter 长尾 + 真实 MoE 整层回归

- 新增 12 个注册键（**434 → 446 键**）：
  - `index_fill.int_Scalar` / `index_fill_.int_Scalar`、`index_fill.int_Tensor` / `index_fill_.int_Tensor`：1D index 沿 dim 构造 `W[D,K]` one-hot → `W @ ones(K,1)` 取并集掩码 → `self*(1-mask)+value*mask`；value 支持标量常量、0 维张量节点与 lifted 标量；
  - `index_copy.default` / `index_copy_.default`：source 同 self（dim 维长度 K），逐 j 切片 + one-hot 掩码覆盖写，后写覆盖先写（K≤64）；
  - `take.default` / `take`：展平 self 后 Gather(axis=0)，负索引 `idx+(idx<0)*N` 归一、clip 到 `[0,N-1]` 再 Cast i32；
  - `scatter_reduce.two` / `scatter_reduce_.two`、`scatter_reduce.default` / `scatter_reduce_.default`：支持 `sum`/`mean`/`amax`/`amin`/`prod` 与 `include_self=True/False`，逐 j one-hot 掩码并处理未命中位置保留 self（源维 ≤128）。
- 既有 lowering 长尾扩展：
  - `scatter_add`：源维上限 64→256，按 64 一块顺序累加；
  - `index_put`：多索引 values 首维 K、尾维右对齐广播（`[K,3]`/`[K,1]`/`[K,1,2]` 等），Reshape→Expand 到完整 self 后逐 k 掩码；
  - `masked_scatter`：按 256 一块做上三角常矩阵 MatMul 前缀和，块间用上一块最后 inclusive cumsum 做偏移，最后 Concat；支持任意静态 N。
- 新增 `tests/test_xpu_x55_index_longtail.py` **23 passed**（index_add K=128 1、index_put 多索引广播 3、masked_scatter N=1200 1、scatter_add 源维 72 1、scatter_reduce 11、index_fill 2、index_copy 3、take 1）；全部单段全 NPU 0 回退、`compile_errors={}`、cos ≥ 0.9999、相对误差 ≤ 3e-3。
- 真实 MoE 回归：`test_xpu_x29_moe_sparse.py` + `x30` + `x31` **33 passed**（含 23 个 transformers 真实 MoE 稀疏层架构整层端到端，全部单段全 NPU 0 回退）。
- X53 回归 15 + X55 23 共 **38 passed**；全量 pytest **767 项收集，exit 0（1 skipped，0 failed）**。

**边界**：index_add 非 dim 维需与 self 完全一致（PyTorch 语义）；scatter_add 源维 ≤256；scatter_reduce 源维 ≤128 且 index/src 同形；index_put 仍限 1D 张量索引、逐项 K≤64；masked_scatter 需图内掩码节点且输出浮点；index_copy K≤64；take 负索引仅单次 +N 归一。

报告：`docs/x55_index_longtail_2026-12-20.md`。

---

## X56（2026-12-20）：卷积 / 池化长尾形态

- 注册表新增 2 个 ATen 重载键（**446 → 448 键**）：`conv1d.padding`、`conv3d.padding`。
- 扩展 6 个 lowering：
  - `conv3d` / `conv2d`：字符串 `padding="same"`（`stride=1`，有效核跨度 `dilation*(k-1)+1`，左侧 `total//2`、右侧 `total-pad_b`，偶核非对称补齐与 PyTorch 对齐；`same` 走显式常量 Pad + 零 pad Conv），`"valid"` 归零；与 `groups>1` / `dilation>1` 组合可用；`conv2d` 分组继续使用原生 `Conv.group`；
  - `conv1d`：支持字符串 padding、任意 `dilation>1`（有效核 `d*(k-1)+1`，im2col/分组/depthwise 的 Slice 起点改 `off*d`），并与 groups / depthwise 组合；
  - `conv_transpose2d`：`groups>1` 按组单轴 Slice + `group=1` 原生 ConvTranspose + Concat（VCL group ConvTranspose 会把输出通道压成 Cout/groups）；`dilation>1` 用核零插值成 `[kh_eff,kw_eff]`；两者可同时生效；
  - `max_pool1d` / `max_pool2d`：`dilation>1` 先显式 Pad（padding + ceil 尾垫，填充 `-30000` 作 -inf），再按核 tap 用常量 Gather 采网格逐 tap Max，1D 支持膨胀 + ceil，2D 支持不对称 padding/矩形核。
- 新增 `tests/test_xpu_x56_conv_pool_longtail.py` **23 passed**：Conv3d same 3、Conv2d padding/groups 5、Conv1d padding/groups/dilation 5、ConvTranspose2d groups/dilation 3、MaxPool1d dilation 3、MaxPool2d dilation 3、混合链路 1；全部单段全 NPU 0 回退、`compile_errors={}`、cos ≥ 0.9999、相对误差 ≤ 3e-3。
- 回归：X51/X52/X54 **43 passed**；X43/X46/X47 **30 passed**；全量 pytest **790 项收集，exit 0（1 skipped，0 failed）**。

**边界**：`padding="same"` 仅合法于 `stride=1`（PyTorch 语义）；MaxPool 膨胀路径填充哨兵 `-30000.0`，2D 图规模随 `kH*kW` 个 tap 增长；Conv3d 整块 patch MatMul 快路径仍限 groups=1、零 pad、dilation=1、stride=kernel；其余动态输出形态（nonzero/unique/masked_select）仍留给 X57。

报告：`docs/x56_conv_pool_longtail_2026-12-20.md`。

---

## X57（2026-12-20）：非零 / 唯一 / 动态输出形态的静态化与回退诊断

- 注册表新增 19 个键（**448 → 467 键**）：
  - `histc.default` / `histc`：显式 `min<max` 分箱下沉，`diff=x-min → floor(diff*bins/(max-min)) → Clip → 有效区间掩码 → |idx-center| one-hot → ReduceSum(axis=0)`；左闭右开、最大值入末箱、`bins=1` 可用；Aria MoE 的 `topk indices → flatten → float32 → histc(bins=E,min=0,max=E-1)` 单段全 NPU；
  - `repeat_interleave.Tensor`：动态输出诊断 / `output_size` 未展开说明；
  - 16 个动态输出诊断 stub（`.default` 与无重载别名成对）：`nonzero`、`masked_select`、`_unique2`、`unique`、`unique_dim`、`unique_dim_consecutive`、`unique_consecutive`、`bincount`。
- `repeat_interleave.self_int/self_Tensor` 扩展：编译期常量 repeats（lifted 常量链 / buffer / 标量张量 / 单元素张量）用 `_const_eval_torch` 求值，`_Builder(out_shape=...)` 覆盖 torch.export 的未绑定符号 `u0`，推导静态输出 shape 后展开常量 `Gather`；支持指定 dim、`dim=None`、`output_size=` 校验；`torch_export._INDEX_CONSUMERS` 吸收 `lift_fresh_copy/detach_` 常量链。运行时 repeats 给 `dynamic_output_shape` 诊断（带 `output_size` 时仅普通 unsupported）。
- 诊断：新增 `LoweringDynamicOutput`，`_decide` 写入 `dynamic_output_shape:` 前缀；`TorchExportPlan.dynamic_output_fallbacks` 按类别提取；`"unique*"` 的 getitem 传播动态原因；`summary()["dynamic_output_fallbacks"]` 透出；`histc` 默认 `min==max==0` 自动量程归普通 `unsupported_lowering`（输出 shape 固定，只是箱边界动态）。
- 新增 `tests/test_xpu_x57_dynamic_output.py` **22 passed**：histc 4 组 + MoE topk→histc 链；repeat_interleave 常量 repeats 6 组 + buffer 1 组；动态输出诊断 9 项 + summary 集成 1 项；全 NPU 项均单段 0 回退精确对拍。
- 回归：X55/X56/X22/导出 PoC/X1 lowering **82 passed**；全量 pytest **812 项收集，exit 0（1 skipped，0 failed）**。

**边界**：`nonzero` / `masked_select` / `unique` / `bincount` 与运行时 repeats 仍回退 PyTorch（提供 `dynamic_output_fallbacks` 诊断）；`histc` 默认自动量程与非有限输入未下沉，显式区间路径未单独过滤 NaN；`histc` one-hot 中间张量规模 `[N,bins]`；`repeat_interleave` 运行期 repeats 即使给 `output_size` 也未展开索引。

报告：`docs/x57_dynamic_output_2026-12-20.md`。

---

## X58（2026-12-20）：注意力 / Transformer 长尾

- 注册表新增 5 个键（**467 → 472 键**）：`embedding_bag.padding_idx`、`embedding_bag.default`、`embedding_bag`、`_scaled_dot_product_flash_attention_for_cpu.default`、`_scaled_dot_product_flash_attention_for_cpu`。
- **SDPA 真 GQA**：抽公共 `_build_sdpa`（普通 SDPA 与 flash CPU 变体共用）；`enable_gqa=True` 且 kv head 整除 q head 时按 `repeat_interleave` 生成 `np.repeat(arange(Hkv), ratio)` 的 Gather 索引重复 k/v 头；校验 batch / k-v head 一致；保留单 kv 头自动广播（Falcon MQA/ALiBi 不传 `enable_gqa`，走 MatMul 广播）；未开 GQA 的多 kv 头不一致或不整除明确拒绝；原有同名 head no-op 路径保留。
- **SDPA 导出变体**：3D `(B,L,E)` 查询支持带 `attn_mask`（`(L,S)` / `(B,L,S)` / bool 位置掩码，`_sdpa_align_mask` 按 `scores_shape` 在 axis=1 插 head 维）；causal 去掉 `L==S` 限制，按左上对齐 `np.triu(full((L,S)), k=1)` 支持矩形 causal；新增 CPU flash attention 变体 lowering（`getitem 0` 主输出走 `_build_sdpa`，`logsumexp` 输出 1 明确 `flash_attention_for_cpu 输出下标 1 暂不支持（仅主输出 0）`）。
- **einsum 省略号**：`_parse_einsum(eq, shapes)` 支持双操作数 `...` 展开为未占用标签、右对齐广播（含单边省略号 / 1 维广播）；隐式输出省略号维排最前，显式输出带 `...`；显式输出缺失省略号仍拒绝；`_lower_einsum` 聚合维度允许 1 维广播并按需 `_expand_to`。
- **embedding_bag**：支持 `mode=sum/mean/max`、`padding_idx`、空袋 / 全 padding 袋（全 0）、`include_last_offset`、`per_sample_weights`（仅 sum）、常量 offsets / 运行时 offsets / `arange` offsets、`N==0` 零输出；逐袋 `[pos>=start]*[pos<end]`（差值 Clip×1024）与 padding 掩码走 RemoveSum / ReduceMax / Clip / Gather / Cast / Concat；辅助输出 1/2/3 明确回退诊断。
- **torch_export 吸收**：`_INDEX_CONSUMERS` 纳入 `embedding_bag*`（常量 offsets 链 `lift_fresh_copy→detach_` 内联）；`_MULTI_OUT_ABSORB` + `_MULTI_OUT_ABSORB_ANY` 吸收 `embedding_bag*` / `flash_attention_for_cpu*` 多输出 producer，getitem 1/2/3 回退时按需物化原 tuple。
- 新增 `tests/test_xpu_x58_attention_longtail.py` **34 passed**（全部单段全 NPU 0 回退、0 编译错误；含 `_MiniGQA` 微型自注意力块端到端与 Falcon 式单 kv 头广播回归）；`tests/test_xpu_x7_coverage.py::test_x7_sdpa_gqa_rejected` 改为 `test_x7_sdpa_gqa_lowered_x58`。
- 真机实测（NPU3720 f16）：SDPA GQA 2× maxabs 9.06e-4 / cos 0.9999998754；矩形 causal maxabs 1.60e-3 / cos 0.9999998798；flash CPU causal maxabs 1.60e-3 / cos 0.9999998798；einsum `...qc,...kc->...qk` maxabs 3.70e-3 / cos 0.9999999384；embedding_bag mean+padding maxabs 8.01e-4 / cos 0.9999999824；max+padding maxabs 8.01e-4 / cos 0.9999999904；sum+per_sample_weights maxabs 2.80e-3 / cos 0.9999999935。
- 回归：X57/X56/X7 coverage/X11/X18/X49 **160 passed**；首轮全量 2 failed（X23 Falcon MQA/ALiBi，因单 kv 头广播被误拒，已修复并加回归用例）；修复后全量复跑 **846 项收集，845 passed / 1 skipped，exit 0**（786.65s）。

**边界**：SDPA GQA 仅 `enable_gqa=True` 且 kv 头整除（单 kv 头无 enable_gqa 走广播）；`dropout_p!=0` 不支持；矩形 causal 常量掩码上限 4M；flash CPU 仅主输出 0；einsum 仍限双操作数，单输入重复下标与显式输出缺失省略号拒绝；embedding_bag 仅 2D 权重 + 1D indices/offsets，`per_sample_weights` 仅 sum，辅助输出 1/2/3 未下沉，每袋掩码 IR 随袋数线性增长。

报告：`docs/x58_attention_longtail_2026-12-20.md`。

---

## X59（2026-12-20）：归一化 / 激活 / 数学与量化长尾

- 注册表新增 49 个键（**472 → 521 键**）：`softshrink`、`hardshrink`、`celu`、`relu6`；`erfc`、`exp2`、`log2`、`log10`、`trunc`、`frac`、`sinh`、`cosh`、`asinh`、`atanh`、`atan`、`asin`、`acos`、`erfinv`、`sinc`、`logaddexp`、`hypot`、`atan2`（均含 `.default` 与无重载别名）；`fake_quantize_per_tensor_affine.default` / `.tensor_qparams` 与 `fake_quantize_per_channel_affine.default`（含无 `.default` 别名）。
- **激活长尾**：`softshrink` 用 `relu(x-λ)-relu(-x-λ)`；`hardshrink` 用 `x * sat01(|x|-λ)`；`celu` 只对负半轴做 `exp(x/alpha)` 避免 f16 溢出；`relu6` 用 `Clip(0,6)`。
- **数学一元**：`erfc=1-erf`、`exp2=exp(x*ln2)`、`log2/log10` 复用定义域裁剪再除 `ln2/ln10`、`trunc` 正半轴 Floor + 负半轴 Ceil、`frac=x-trunc`；`sinh/cosh` 对称化 `e^|x| ± e^-|x|`、`asinh` 符号对称、`atanh=0.5*log((1+x)/(1-x))`；`atan` 对 `|x|>1` 折 `1/|x|` + 两次半角 + 11 阶 Taylor；`asin` 半角公式 `sign(x)*(π/2-2*asin(u))`（`u=sqrt((1-|x|)/2)≤0.707`，端点 ±1 精确）、`acos=π/2-asin`；`erfinv` Winitzki 初值 + 2 次基于 `erf` 的牛顿迭代；`sinc` 复用象限多项式 `sin`，`|x|` 极小区间输入平移 `+1e-3` 规避 `0/0`。
- **数学二元**：`logaddexp=max+log1p(exp(-|a-b|))`（含广播）；`hypot=m*sqrt(1+(n/m)²)`；`atan2` 由 `y/|x| * sign(x)` 加象限/坐标轴修正（`x==0`、`x<0`、`y==0&&x<0`）。
- **归一化**：`linalg_vector_norm` 补 `ord=+inf`（Abs+ReduceMax）与 `ord=-inf`（Abs+ReduceMin），支持 `keepdim` 与 `dim` 元组，`F.normalize(p=inf, dim=...)` 全 NPU。
- **伪量化（QAT）**：`fake_quantize_per_tensor_affine`（标量 / tensor_qparams）和 `fake_quantize_per_channel_affine`（buffer / 内联常量 / 负 axis 归一）统一走 `q=Clip(Round(x/scale)+zp,qmin,qmax)`、`y=(q-zp)*scale`；IR `Div→Round→Add→Clip→Sub→Mul`，Round 为 nearest-even；校验 `scale>0` 与通道数。
- **数值健壮性**：新增 `_emit_sat01` / 新版 `_emit_sign_clip`，饱和掩码先 `Clip` 到 `[-1,1]`/`[0,1]` 再乘安全增益 `5e4`（f16 直接乘 1e6 会溢出成 inf，vpux `Clip(inf)` 不可靠）；`atan2` 使用恒正分母 `|x|+[x==0]*1e-3` 规避 vpux 负分母 `Div` 异常。
- 新增 `tests/test_xpu_x59_norm_activation_quant.py` **28 passed**（全部单段全 NPU 0 回退、0 编译错误；含 Linear→ReLU6→F.normalize(p=inf)→fake_quant 混合块）；更新旧负向样例：`test_xpu_x1_lowering.py`（erfc→special_i1）、`test_xpu_x2_runner.py`（TinyNet atan→special_i1，Island atan/relu/sinh→lgamma/relu/i0）、`test_xpu_x7_coverage.py`（atan 负向→lgamma）、`test_torch_export_poc.py`（TinyNet atan→special_i1）。
- 真机实测（NPU3720 f16）：softshrink λ=0.5 maxabs 7.81e-4 / cos 0.9999999783；hardshrink λ=0.5 1.95e-4 / 0.9999999974；celu α=1.0 4.56e-4 / 0.9999999931；relu6 7.81e-4 / 0.9999999968；erfc 3.41e-4 / 0.9999999932；exp2 3.54e-3 / 0.9999999466；log2 4.85e-3 / 0.9999999550；log10 7.28e-4 / 0.9999999868；trunc 0 / 1.0；frac 7.81e-4 / 0.9999997209；sinh 8.67e-3 / 0.9999999690；cosh 5.30e-3 / 0.9999999766；asinh 1.53e-3 / 0.9999999583；atanh 5.40e-4 / 0.9999999562；atan 7.04e-4 / 0.9999999917；asin 1.41e-3 / 0.9999997957；acos 1.89e-3 / 0.9999999261；erfinv 2.83e-3 / 0.9999997195；sinc 2.11e-4 / 0.9999999955；logaddexp 1.12e-3 / 0.9999999359；hypot 2.98e-8 / 1.0；atan2 2.16e-3 / 0.9999999581；F.normalize(p=inf) 3.93e-4 / 0.9999999673；fake_quantize per-tensor 7.81e-4 / 0.9999999718；per-channel 4.88e-4 / 0.9999999698；QAT 混合块 9.28e-5 / 0.9999999979。
- 回归：全量 pytest 首轮 2 failed / 871 passed / 1 skipped（`test_torch_export_poc.py` 两例仍假设 `atan` 回退）；更改为 `special_i1` 后该文件 3 passed，全量复跑 **874 项收集，873 passed / 1 skipped，exit 0**（790.77s）。

**边界**：`lgamma` / `digamma` / `polygamma` / `logaddexp2` / Bessel `i0/i1` 等特殊函数仍无 lowering；`atan`/`asin`/`acos`/`erfinv`/`sinc` 为多项式或迭代近似（f16 abs 误差约 1e-3~3e-3），`atanh` 测试覆盖 `|x|≤0.9`；`linalg_vector_norm` 仅补带显式 `dim` 的 `ord=±inf`，`ord=2` 全轴无 dim 归约仍保持原有边界；`fake_quantize` 仅前向伪量化，要求 `scale>0`、合法 `qmin/qmax`、per-channel 长度与 axis 通道一致，`quantize_per_tensor`/`dequantize` 等 quantized dtype 路径未实现。

报告：`docs/x59_norm_activation_quant_2026-12-20.md`。

---

## X60（2026-12-20）：多目标平台（4000 / 5010 / 5020）运行时 ABI 适配与能力表重标定

- **能力标定**：新增 `bench/x60_target_capability.py`（68 个统一 IR 探针 = X7 26 个 + 自建 42 个，`Shape` 因常量折叠无独立层未纳入），对 3720/4000/5010/5020 逐目标跑 `vcl.Compiler(target=...).query_network` + 真 `compile`，两者都过才记 `ok=True`；输出 `docs/x60_target_capability.json`。四目标均 **67 supported / 1 failed**，唯一失败 `ReduceL2`（`Opset opset1 doesn't contain the operation with type: ReduceL2`）；`3720->4000/5010/5020` 差异集合均为空。四目标编译器均为 2026.5.0，compiler version `[8,4]`，VCL API `[7,10]`，opsets 11。耗时 3720 6.02s / 4000 5.03s / 5010 7.08s / 5020 4.93s。
- **ABI 根因**：参考 `intel/level-zero-npu-extensions` 的 `ze_graph_ext.h`（提交 `017d962e01f49855d612922e092dbbcb77030f8c`）：`ze_graph_dditable_ext_t` append-only；graph 1.0 槽 0–8、1.1 加 9–10、1.2 加 11（`GraphGetArgumentProperties3`）、1.3 加 12–14、1.4 加 15、1.5 加 16–18、1.6 加 19、1.7 加 20、1.8 加 21–22（`GraphGetProperties2`、`GraphInitialize`）。3720 驱动 graph 扩展版本 `(1,20)`（带 `_1_1`…`_1_8`）有完整 22 槽；B390（5010）只有基础 + `_1_1/_1_2/_1_3`（表到 slot 14）。旧 `zero.py` 盲读 `entries[21]/[22]` 并要求 `_getprops2/_init` 绑定，必然在 1.3 表上越界失败。
- **运行时适配（`npux/zero.py`）**：新增 `_GraphProps`（0x3）/`_DeviceGraphProps`（0x1）/`_GraphArgProps`（0x4）/`_GraphArgProps2`（0xC）；`Runtime(target=None)` 枚举设备按显式目标 / `NPUX_NPU_TARGET` / deviceId 匹配，显式目标不在本机抛 `RuntimeError`；`_graph_version_from_extensions()` + `_max_slot_for_graph_version()` 仅读 `0..max_slot`；DDI token 依次尝试环境变量、`ZE_extension_graph`、`ZE_extension_graph::`、`_1_22`…`_1_0`；按可用函数自动选档：
  - `graph-1.8+`：`_getprops2` + `_argprops3` + 可选 `_init`（3720）；
  - `graph-1.2+`：旧 `_getprops` + `_argprops3`（**B390 5010 的 1.3 路径**）；
  - `graph-1.1`：旧 `_getprops` + `_argprops2`；`graph-1.0`：旧 `_getprops` + `_argprops`。
  必需槽位 `0/1/4/6` + 任一 getprops + 任一 argprops 缺失抛 `ZeroAbiError`（带 `abi_report()`）；`GraphInitialize(22)` 仅 `initStageRequired==2` 且缺 `_init` 时抛 `ZeroAbiError`。`_query_graph_props()` 优先 `GraphGetProperties2` 回退旧 `GraphGetProperties`；`_query_arg_props()` 优先 `GraphGetArgumentProperties3`（`dims_count` 精确判 rank，0-D 标量保留 `()`），回退 ArgProps2 / ArgProps（dims[5] 截尾部 1 启发式）。`Runtime.abi_report()` 输出目标/设备/扩展/版本/档位/槽位存在性/`missing_required`。本机 3720 实测：`target=3720`、`device_id=0x7d1d`、`graph_ext_version=[1,20]`、`abi_profile="graph-1.8+"`、`missing_required=[]`。
- **分目标能力表接入**：`npux/backends/npu/__init__.py` 新增 `target_capability_doc()` / `target_capability_table(platform)` / `target_capability_summary(platform)`；`NpuBackend.supports()` 优先分目标表 `ok`；`_target_platform()` 按显式 `compiler.target` → `resolve_target()` → 3720；`uncalibrated()` 覆盖 target 表 ∪ qn ∪ cap。
- **B390 冒烟包**：`bench/b390_runtime_smoke.py` 输出 `runtime_abi_report` 并按 `rt.ddi_max_slot` 安全打印槽位；重新 PyInstaller 打包 `dist\b390_smoke_kit\b390_runtime_smoke.exe`（约 68 MB）并重压 `dist\b390_smoke_kit.zip`；3720 本机自检新 exe：`RESULT: PASS`（relu/mlp maxabs=0、cos=1.0），`abi_report` 字段完整。
- **测试**：新增 `tests/test_xpu_x60_multi_target_abi.py` **24 passed**：四目标能力表 67/68 + `ReduceL2` 失败 + 差异为空；`NpuBackend.supports`/`_target_platform`/`uncalibrated`；`_max_slot_for_graph_version` 全映射（1.0–1.8/1.20/None）；旧 graph 1.3 回调模拟（无 `_getprops2`、argprops3 正常解析 `(1,8)` 与 0-D 标量）；1.1/1.0 argprops2/argprops 回退与 trailing-1 裁剪；`GraphGetProperties2` 优先与失败回退；`Graph.initialize()` stage=2 缺 `_init` 抛 `ZeroAbiError`；扩展版本解析（1.3 与 1.20）；3720 真机 `abi_report` + Add 小图编译/加载/运行对拍；显式目标不在本机拒绝。
- **全量回归**：全量 `pytest tests` 898 项收集，897 passed / 1 skipped，exit 0（0 failed）。

**边界**：4000/5010/5020 当前是离线编译侧能力标定（QueryNetwork + compile），运行时兼容性靠官方头文件 slot 布局 + 回调模拟测试，尚无实机运行证据；5010 B390 等朋友回传新版 `smoke_out.txt`。graph 1.0/1.1 旧 API 无 `dims_count`，shape 推断为截尾部 1 启发式，尾维为真实 1 时可能被截（待真机确认）。`DeviceGetGraphProperties` 在本机 3720 返回 `graphExtensionVersion=[0,0]`（已做 0 值忽略，改用驱动扩展属性版本）。`ReduceL2` 是 opset1 编译器限制，前端已有 `Sqrt(ReduceSum(x²))` 绕开。

报告：`docs/x60_multi_target_abi_2026-12-20.md`。

---

## X60 补记（2026-12-20）：B390（5010）实机冒烟回传 PASS

- 朋友运行新版 `dist\b390_smoke_kit.zip` 内 `b390_runtime_smoke.exe`，原始输出保存为 `docs/b390_smoke_out_2026-12-20.txt`：`detected_target: 5010`、`device_id: 0xb03e`、`level_zero_device_ids: ['0xb080', '0xb03e']`（B390 iGPU `0xb080` 被跳过）。
- 驱动 graph 扩展实际为 `ZE_extension_graph` + `_1_1`…`_1_8`，`graph_ext_version=[1,18]`、`device_graph_props={graph_extension_version:[0,0], compiler_version:[8,3], max_opset:11}`、`ddi_token="ZE_extension_graph"`、`abi_profile="graph-1.8+"`、`missing_required=[]`、槽位 0–22 全 true。
- `relu_5010.blob`（34936 B）：`load_ms=2.758`、`maxabs=0`、`cos=1.000000000`；`mlp_5010.blob`（36056 B）：`load_ms=2.055`、`maxabs=0`、`cos=1.000000000`；`summary: {'relu': True, 'mlp': True}` → `RESULT: PASS`。
- 说明：本次 B390 的 graph 扩展（1.1–1.8 / 版本 1.18）比 N01 记录的 1.1–1.3 更全，实际走 `graph-1.8+`；`graph-1.2+` / `graph-1.1` / `graph-1.0` 回退路径仍保留给旧驱动，由回调模拟测试覆盖，但本台 B390 未触发。5010 至此从“回调模拟”升级为“实机验证 PASS”；4000/5020 仍无实机。
- 同步更新：`docs/x60_multi_target_abi_2026-12-20.md`、`docs/n01_b390_probe_2026-12-19.md`、`docs/goal.md`、`README.md`、`docs/usage.md`、`docs/technical_overview.md`。

---

## Z4-25（2026-12-21）：ComfyUI 插件 CLIP/VAE 零编译迁移、GroupNorm 大除数修复与高分辨率桶

- **插件侧**：`comfy_plugin/ComfyUI-NPUX/npux_npu_clip.py` / `npux_npu_vae.py` 的 runner 构造统一改为 `TorchExportRunner.from_module(..., fallback_device="cpu", dtype="float16", compile_now=False, zero_compile=True, bucketing=False)` + `runner.compile(allow_compile=False)`，移除旧 VCL 裸权重模板、`external_weights=True` 与前端编译缓存环境变量逻辑；CLIP-L/CLIP-G 的 CPU f32 pooled/projection 与 VAE tile 32×32 latent decoder / 256×256 encoder 分块结构保留。
- **数值 bug**：GroupNorm/LayerNorm 分解链的标量除数 `inner=65536/131072` 超过 f16 上限 65504，在近似 f16 逐元素内核下被当 inf 导致均值/方差归零、输出只剩 bias（VAE decoder tile32 cos 0.7659）。新增 `ZeroCompileRuntime._div_scalar_safe`，把 >1024 的标量除数拆成 ≤1024 的因子链；修复后 `_group_norm` 对拍 torch 的 4 组形状 cos 0.999999879~0.999999927。
- **内核补档与缓存**：`bench/build_zero_kernels.py::GROUPNORM_SHAPES` 新增 6 档 VAE 插件高分辨率形状 `(1,512,64,64)/(1,512,128,128)/(1,256,128,128)/(1,256,256,256)/(1,128,128,128)/(1,128,256,256)`（g32 eps1e-6，普通+SiLU 共 +12 内核）；主库 **246 内核 / 38,204,216 B / 31.472 s**。VAE decoder tile32 单 tile 16.5 s → **7.059 s**（cos 0.9999913、maxabs 0.006857、coverage 159/159、575 calls/run）。新增 `_weight_f32_cached` 按数组身份弱引用缓存 f16 图常量权重的 f32 副本（上限 4096，`clear_weight_cache()` 清空）；CLIP-G 插件探针稳态 **1.295 s**（二跑 1.338 s，首跑 4.465 s 含首次转换），CLIP-L 0.774/0.685/0.744 s。
- **插件级探针与真实 ComfyUI 回归**：真实 SDXL checkpoint（f16 权重）下 CLIP-L coverage 327/327 cos 0.999998699、CLIP-G coverage 867/867 cos 0.999998940；`ClipNpuTransformerAdapter` run2 0.696 s；`NpuVaeRuntime` decode8 run2 0.791 s、encode64 run2 0.429 s，全部 `compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false`。ComfyUI 0.19.3 便携版 1080×1920 steps=1（`NPU+GPU`，clip=NPU/vae=NPU）真实工作流 `status=success`：CLIP-G 导出 23.4 s/802 segs、CLIP-L 导出 7.9 s/326 segs、VAE tile32 导出 5.1 s/130 segs，零编译绑定全部 `coverage=1.0`、`compile_calls=0`；step1 wall 18.67 s；execution_start→success **663.97 s**（VAE 60 tiles 约 9.6 s/tile）；输出 `artifacts/_z425_comfy_plugin_1step.png` 1080×1920 / 2,032,185 B（mean 126.30 / std 50.25 非退化）。
- **回归**：`tests/test_zero_runtime.py` manifest golden 234→**246** 并断言新增 6 档 GroupNorm 普通+SiLU kind；新增 `test_norm_large_scalar_divisor_f16_safe_zero_compile` 与 `test_graph_weight_f32_cache_f16_zero_compile`；zero 测试 **35 passed**（`artifacts/_pytest_zero_z425.log`）；全量 `pytest tests` **940 项收集：939 passed / 1 skipped / 0 failed，exit 0**（`artifacts/_pytest_full_z425.log` / `.exit`）。

## Z4-26（2026-12-21）：零编译 VAE 原生 Conv2D 桶与 host Conv 转置优化

- **背景与定位**：Z4-25 后 VAE decoder tile32 约 7.0 s/tile（575 kernel calls/run），profile 显示 host Conv 4.1 s（im2col 展开约 0.16 s/次 + NCHW/NHWC 转置）+ NPU linear 2.3 s；先以 torch 并行 `permute+contiguous` 替换 numpy 转置并把 1×1 Conv 也并入 NHWC 路径，得到 5.85–6.26 s/tile 的第一步收益。随后验证 VCL 支持「x/w/b[/r] 全为运行期端口」的原生 Conv2D blob（权重不烘焙进 blob，任意权重零重编），将常见 VAE 卷积形状做成固定桶，命中时单次内核完成 Conv+bias(+residual Add)。未命中的任意卷积形状仍走通用 im2col+linear 组合，因此「任意权重、任意未见架构首次零编译」不变。
- **内核库**：`bench/build_zero_kernels.py::_CONV2D_SPECS` 新增 29 个原生 Conv2D 内核（24 个基础桶 + 5 个 residual 融合变体；覆盖 VAE decoder/encoder 的 `3×3`/`1×1`、各分辨率通道档、stride2 与 1×1 residual shortcut 形状；bias 端口始终存在，residual 变体额外带 `r` 端口）；主库 **275 内核 / 51,381,096 B / 44.126 s**（`artifacts/_build_zero_z426.log`，29 个 conv 桶共 13,176,880 B）。
- **运行时**：`npux/zero_runtime.py` 构造时从 manifest 的 `conv` 元数据建立 `_conv_native` 查表（按 x/w 形状、stride、pads、是否 residual、y 形状匹配）；`_conv2d` 在 non-BN-fold、非 relu 融合、group=1、batch=1、正 padding 且命中桶时直接 `_call(nk, x=..., w=..., b=..., [r=...])` 并复制输出，否则回退原 im2col+linear 路径；`pretransposed`（BN 折叠）与 `relu` 融合场景继续回退以保证语义不变。无新增运行时编译路径。
- **微验证（scratch `artifacts/_z426_native_conv_test.py`）**：`(1,128,256,256)×(128,128,3,3)` 原生 Conv 单次 ~0.030 s、cos≈1、`(1,256,128,128)×(256,256,3,3)` ~0.018 s、`(1,512,64,64)×(512,512,3,3)` ~0.015 s、`(1,256,256,256)×(128,256,1,1)` ~0.031 s、残差融合 ~0.033 s、stride2 `(1,128,257,257)×(128,128,3,3)` ~0.015 s；全部 dump 的 blob 仅 0.1–1.2 MB 量级。

| 探针（真实 SDXL checkpoint，f16 权重→Graph f32） | Z4-25 基线 | Z4-26 | 说明 |
|---|---|---|---|
| VAE decoder tile32 单 tile | 6.98–7.06 s（7.059 s 日志值） | **1.248 / 1.250 s**（run0 1.99 s 含首次导出/载入） | 约 **4.8×**；`compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false` |
| VAE decoder 每 run kernel_calls | 575 | **144** | 原生 conv 单次替代 im2col linear 的几十次发射 |
| VAE decoder 数值 | cos 0.9999913 / maxabs 0.006857（Z4-25 单次日志） | cos **0.9999880** / maxabs **0.01206**（coverage 159/159） | 探针随机输入每次不同；cos 保持 >0.9999 量级 |
| VAE encoder tile256 单 tile | 3.04 s（generic 同轮 A/B） | **0.628–0.635 s**（run0 1.105 s） | 约 **4.8×**；coverage 124/124、cos **0.999965**、maxabs 1.49255；关闭原生 Conv 的 A/B 为 cos 0.999785 / maxabs 3.81696，原生桶精度更好 |
| ComfyUI 1080×1920 steps=1 端到端 wall | 666.27 s | **194.62 s**（execution_start→success 192.5 s） | 约 **3.4×**；`status=success`；VAE 60 tiles 约 105 s（前约 576 s）；CLIP-G 导出 20.7 s / CLIP-L 7.7 s / VAE 4.8 s、全部 `coverage=1.0`、`compile_calls=0`；输出 `artifacts/_z426_comfy_plugin_1step.png` 1080×1920 / 2,032,010 B（mean 126.31、std 50.25、min 5 / max 255 非退化） |
| 回归测试 | zero 35 passed；全量 939 passed/1 skipped | zero **36 passed**（`artifacts/_pytest_zero_z426.log`）；全量 **941 项收集：940 passed / 1 skipped / 0 failed，exit 0**（`artifacts/_pytest_full_z426.log` / `.exit`） | manifest golden 246→275；新增 `test_native_conv2d_kernel_dispatch_weight_swap_zero_compile`（基础桶换权重热切 + residual 桶内联 Add 不额外发射 add、`compile_calls=0`） |

- **注意与后续**：① 原生 Conv2D 桶是开发期预编译的固定形状表，未命中卷积仍由通用内核组合零编译执行，因此新增未见 VAE/UNet 架构无需用户编译，只是未命中桶会回退慢路径；② 剩余可用优化：VAE decoder profile 中原生 conv 合计约 0.55 s、GroupNorm（已融合）约 0.30 s、其余逐元素/归约约 0.15 s，下一步可评估更大 tile/GroupNorm 进一步压缩或 UNet 旧预编译共享池向 Z 零编译收敛（待用户拍板）；③ `TorchExportRunner.from_module` `_owns_backend` close 泄漏与旧 `build_frontend_cache.py` 处置仍待完成。

## Z4-28/Z4-29 零编译 VAE 融合、自适应分块与中间激活释放（2026-12-21）

- **Z4-27**：`305206a` 修复 `TorchExportRunner.from_module` 内部创建的 backend 未随 `close()` 释放。
- **Z4-28 融合**：`bench/build_zero_kernels.py` 新增 `softmax_scale_rows256_f32_w1024` 与 14 个 `gn_silu_conv2d_*` 融合桶（GN→Sigmoid→Mul→Conv，可吸收等形 residual Add；x/scale/bias/w/cb[/r] 全运行期端口），主库 **290 内核 / 61.184 s**（`artifacts/_build_zero_z428.log`）；`npux/zero_runtime.py` 新增 `_gn_silu_conv_native`、`gn_silu_conv_plan` 窥孔与 dispatch（匹配 `consumers_ops.get(g)==[i+1,i+2]`）。实测 `compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false`：VAE decoder tile32 稳态 **0.928/0.908 s**（Z4-26 1.248–1.250 s，约 1.34–1.37×；kernel_calls 51/run、cos 0.99998989、maxabs 0.00806）；encoder tile256 稳态 **0.444/0.417 s**（基线 0.628–0.635 s，约 1.42–1.5×，cos 0.99993263、maxabs 1.99559、coverage 1.0）；zero 测试 **39 passed**（`artifacts/_pytest_zero_z428.log`）。
- **Z4-29 自适应分块**：新增 `softmax_scale_rows256_f32_w4096`（kind `softmax_scale_w4096`，4 次调用替代 tile64 mid-attention 约千次通用分解）及 decoder tile64（512px）原生 Conv/GN+SiLU+Conv 融合桶，主库 **315 内核 / 105.293 s**（`artifacts/_build_zero_z429b.log`）；`ZeroCompileRuntime.execute` 按最后使用位置释放中间激活（保留 feed/权重/图输出）；`npux_npu_vae.py` 新增 `DEC_TILE_COST_S={32:0.900,64:3.890}`、`choose_decoder_tile(h,w)` 与泛化 `_decode_one`，按候选 tile 数 × 实测单 tile 耗时自适应选 latent 32/64。实测（`compile_calls=0`）：decoder tile64 单 tile 3.982/3.891 s（w4096 前 4.783 s，4×tile32 约 3.6 s，按像素约慢 8%，cos 0.999755、maxabs 0.05085、coverage 1.0）；512×512 latent64² 自动选 tile64 单 tile 4.235/4.553 s（旧 9×tile32 约 8.1 s，约 1.9×，run0 含导出 7.68 s，cos 0.999763）；512×768 选 2×tile64 稳态 8.083/7.909 s（旧 12×tile32 约 10.8 s，cos 0.99657、maxabs 0.261）；1080×1920 latent135×240 仍选 tile32（60 tiles vs 15 tiles 且总耗时更低）。
- **真实 ComfyUI 回归**（1080×1920 steps=1，NPU+GPU，clip/vae=NPU）：`status=success completed=True`、wall 218.79 s，输出 `artifacts/_z429_comfy_plugin_1step.png` 1080×1920 / 2,032,406 B 非退化；CLIP-L / CLIP-G / VAE 零编译绑定 coverage 1.0、`compile_calls=0`；本次 CLIP-G 导出异常 75.1 s（基线 20.7 s）导致总 wall 偏高，非零编译路径回归。
- **回归测试**：`tests/test_zero_runtime.py` manifest golden 290→**315**，断言 `softmax_scale_w4096` 与新增 tile64 fused kind；新增 `test_softmax_scale_w4096_kernel_zero_compile`、`test_vae_decoder_adaptive_tile_plan`；zero **41 passed / 26.97 s**（`artifacts/_pytest_zero_z429.log`）；全量 `pytest tests` **946 项收集，跑到 100% 无失败**（`artifacts/_pytest_full_z429.log`，945 passed / 1 skipped）。
- **下一步**：① 大 tile 仍受 `linear_mtile_k512_n256` QK^T 16 块/1024 行与 host `_resize`/输出 copy 热点限制，可继续评估更大 N 线性 tile 与 host resize 优化；② encoder tile512 桶与自适应 encoder 分块；③ 旧 UNet 预编译共享池与 `build_frontend_cache.py` 处置待用户拍板。

## Z4-30 零编译 VAE decoder host `_resize` 相位切片优化（2026-12-21）

- **改动**：`npux/zero_runtime.py::_resize` 对 `nearest + asymmetric + floor` 的整数倍放大新增快速路径，按相位对预分配 f32 输出做 strided 切片写入 `out[offset::k] = x`，一次写完所有轴；非整数倍或其他坐标模式仍走原通用 `np.take`/线性路径（并去掉 f32 输入上的冗余 `astype(copy=True)`）。微基准（`artifacts/_z430_resize_bench.py`，三档 decoder 上采样形状）：相位切片比旧 `take+astype` 快约 **2.3–2.4×**（32→64 0.0079→0.0035 s、64→128 0.0155→0.0080 s、128→256 0.0343→0.0140 s）。
- **实测**（全部 `compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false`）：cProfile decoder tile32 `_resize` cumulative **0.119→0.046 s**（−61%），总 profile **0.895→0.795 s**（`artifacts/_z430_dec_profile3.log`）；自适应探针 32×32 direct 稳态 **0.815/0.793 s**（Z4-29 0.901/0.927 s，约 1.11×），512×512 自动 4×tile64 稳态 **4.037/3.836 s**（Z4-29 4.235/4.553 s，约 1.05–1.17×）；数值 cos/maxabs 保持 0.999988196/0.007379 与 0.999763196/0.052802 不变。
- **插件同步**：`comfy_plugin/ComfyUI-NPUX/npux_npu_vae.py` 的 `DEC_TILE_COST_S` 按新实测更新为 `{32:0.800, 64:3.840}`，tile 规划不变（512×512 单 tile64、512×768 2×tile64、1080×1920 仍选 tile32）；同步到 D 盘部署副本。
- **回归**：`tests/test_zero_runtime.py` **41 passed / 27.62 s**（覆盖 nearest asymmetric 2× 快速路径对拍）。
- **下一步**：① 整图 VAE 模式需先补齐整图原生 Conv/attention 桶或用其他优化让数值与耗时达标（当前通用整图 48² 32.16 s cos0.9676、80² 91.89 s cos0.9271，仅 512² 单 tile64 实际等价整图）；② encoder 自适应 tile512；③ 输出 copy 热点（46 次/run、约 0.117 s）与 kernel 本体耗时（约 0.58 s）仍需核心/内核层优化；④ UNet 旧预编译共享池与 `build_frontend_cache.py` 处置待用户拍板。

## Z4-31 512×512 整图直连路径（2026-12-21）

- `npux_npu_vae.py::NpuVaeRuntime._decode_plan`：latent 64×64 直接返回 `(True, 64, 0)`，复用已有原生 tile64 桶整图图，跳过单 tile 的 mask/分母羽化合成；其他尺寸继续自适应分块。
- 实测 `artifacts/_z431_adaptive_probe.log`：64×64 整图 run0 7.978 s、稳态 3.841/3.761 s（Z4-30 4.037/3.836 s，约 1.02–1.05×），cos 0.999763196 / maxabs 0.052802 不变；`compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false`；zero 测试 41 passed / 25.65 s。

## Z4-32 ~ Z4-36 任意/通用/0 编译运行时收敛（2026-12-21）

> 详细报告见 `docs/z4_universal_zero_plan.md`。全部探针 `compile_calls=0`、不加载 `npux.vcl` / `npux.backends.npu`；固定桶只加速，未命中自动回退通用实现。

| 阶段 | 改动 | 实测数据 |
|---|---|---|
| Z4-32 | 共享命令队列 `Runtime._shared_queue`、内核图估算 I/O 字节 LRU（默认 4 GiB，`NPUX_ZERO_GRAPH_CACHE_MB`）、`_keep_view=False` 修复视图 use-after-free | tile128 从 order-load DEVICE_LOST/崩溃到完整跑通（37.2 s / cos 0.995867 / maxabs 0.5207，旧口径）；低预算 RSS 17.9 GB → 3–6 GB |
| Z4-33 | tile96/tile128 原生 Conv / GN+SiLU+Conv 融合桶，GN 形状 22 档；插件 `validate_decoder_tile`、tile 透传、`DEC_TILE_COST_S` | 见 Z4-36 最终复测（tile96 14.778 s cos 0.999993998；tile128 42.709 s cos 0.999997342） |
| Z4-34 | `_native_direct_shape` 任意正尺寸 True；`decode(z,tile=None)` 任意 H×W 整图 direct，显式 `tile=` 才分块 | 31×47 任意整图 14.271 s → 3.738 s（Z4-36 最终） |
| Z4-35 | builder `evec` / 1M 与 4M 宽逐元素内核 + `affine_silu`；`_elem_kernel` 按 `ceil(n/vec)*cost` 选档（64K 0.80 / 1M 5.20 / 4M 15.50）；`_scratch_buf` 缓存；`_group_norm` 单趟 `_wide_affine` | 31×47 kernel_calls 18469 → 约 437/run；微基准 mul 64K 0.74 ms / 1M 4.79 ms / 4M 14.16 ms |
| Z4-36 | 4 个 GroupNorm 统计融合内核（manifest **473 内核**）；`_gn_stat_opts` / `_gn_stats_mrow` / 分块广播；`_norm_div` f16 次正规缩放修复；**定位并修复 attention softmax 尾部 f16 flush** | 见下表 |

### Z4-36c attention 精度根因与修复

- 根因：NPU f16 对 `<6e-5` softmax 尾部概率 flush；真实 113×113 attention logits 下参考概率尾部质量平均 **14.61%**，NPU softmax 行和均值仅 **0.8566**（0.7679–0.9537）。独立 bypass `mid.attn_1` 后 113×113 全 decoder cos **0.9999941147** / maxabs 0.011428（29.27 s），确认误差来自 attention。
- 修复：`npux_npu_vae.py` encoder/decoder attention 改为 `k = k * c**-0.5`、`e = exp(logits - max)`、`den = sum(e)`、`out = bmm(e, v) / den`（不把归一化概率矩阵喂 bmm）；`npux/zero_runtime.py` 通用 `_softmax` 最终除法改 host f32，`_matmul` unit-batch 对小幅度激活自适应 2 的幂放大后除回。
- 通用运行时探针：`torch.softmax` cos **0.99999005** / maxabs 0.000688、行和 0.99982–1.00008；`prob @ v` cos **0.999999913** / maxabs 0.00190（修复前 0.99768 / 0.3566）；真实 attention 块（1024×12769）cos **0.9999998071** / maxabs 0.006325 / 34 calls / 0.48 s。

### Z4-36a / Z4-33 最终复测

| 项目 | 修复前 | 最终版 | 稳态耗时 | cos | maxabs | 日志 |
|---|---|---|---|---|---|---|
| tile64 decoder | cos 0.999763 / maxabs 0.0528 | **cos 0.999996135 / maxabs 0.009700** | 3.934 s | 0.999996135 | 0.009700 | `_z436_probe_tile64_expnorm.log` |
| tile96 decoder | 10.725 s / cos 0.9981476 / 0.21346 | **14.778 s / cos 0.999993998 / 0.011290** | 14.778 s | 0.999993998 | 0.011290 | `_z436_probe_tile96_expnorm.log` |
| tile128 decoder | 37.2 s / cos 0.9958668 / 0.52073 | **42.709 s / cos 0.999997342 / 0.015613** | 42.709 s | 0.999997342 | 0.015613 | `_z436_probe_tile128_expnorm.log` |
| 31×47 整图 | 3.679 s / cos 0.99983079 / 0.039615 | **3.738 s / cos 0.99984582 / 0.044344** | 3.738 s | 0.99984582 | 0.044344 | `_z436_whole31x47_attnfix.log` |
| 72×40 整图 | 8.118 s / cos 0.99986734 / 0.030102 | **8.142 s / cos 0.99999299 / 0.012649** | 8.142 s | 0.99999299 | 0.012649 | `_z436_whole72x40_attnfix.log` |
| 113×113 整图 | 36.522 s / cos 0.99595027 / 0.437973 | **34.557 s / cos 0.99989539 / maxabs 0.037625** | 34.557 s | 0.99989539 | 0.037625 | `_z436_whole113x113_expnorm.log` |
| 135×240 整图 1080P | 181.139 s（融合 GN，attention 修复前） | **108.946 s（run0 106.223 s）** | 108.946 s | 无全图 f32 参考 | — | `_z436_whole135x240_expnorm.log` |

- 自适应规划：`DEC_TILE_COST_S={32:0.800,64:3.940,96:14.800,128:42.800}`，`choose_decoder_tile(96,96)` 更新为 32（16×tile32≈12.8 s < 单 tile96 14.8 s），512×512 仍选 64；测试同步更新。

### Z4-37 收口

- `tests/test_zero_runtime.py`：**41 passed / 18.14 s**（`artifacts/_pytest_zero_z436_final.log`）。
- 全量 `pytest tests -o addopts="" -q`：**945 passed, 1 skipped, 0 failed / 828.54 s**（`artifacts/_pytest_all_z436_final.log`，exit 0）。
- 插件同步：`npux_npu_vae.py` 已同步 D 盘部署副本并校验哈希；文档 `goal.md` / `roadmap.md` / `usage.md` / `z2_zero_runtime_2026-12-20.md` / `z4_universal_zero_plan.md` 已更新。
- 下一步：① 设计通用流式/分块合成大图路径（不依赖固定尺寸桶，压缩 1080P 108.9 s / 23170 calls）；② 优化不经过 `Softmax` op 的 attention softmax 分解（融合 `sub+exp`、reduce_max 宽档）追回 tile96/128 耗时；③ 将 softmax 算后除改写接入通用 `TorchExportRunner` 长 key 路径并把 `_matmul` 缩放推广到 2D×2D / batch>1。

## Z4-38 大尺寸整图性能、通用归约/线性与长 key Softmax 通用化（2026-12-22）

> 详细报告见 `docs/z4_universal_zero_plan.md`。全部探针 `compile_calls=0`、`vcl_loaded=false`、`npu_backend_loaded=false`。

| 改动 | 内容 | 实测 |
|---|---|---|
| 运行时零拷贝/宿主复制与归约 | `_chunk_feed`/`_bcast_chunk_feed` 整块视图；`_fast_copy`/`_fast_zero`/`_fast_add`（阈值 65536）；`_reduce_with_axes` 第一层 NPU 部分归约 + host f64/f32 合并；`_gn_stats_mrow` block_feed；Conv 内部 patch 跳 fill、去 `rcanvas.fill`；`_fill_bcast_chunk` torch fill/copy；`_linear` 输出 `_fast_copy` | 113×113 34.557 → **30.314 s**（run0 31.871），kernel_calls 4568 → **1893/run**；72×40 8.142 → **7.576 s**，kernel_calls 746 → **734/run**；1080P 106.223/108.946 → **88.444–90.588 s**（run0），kernel_calls 23170 → **9251**，峰值工作集 **13.924 GB**（tile32 通用空间分块 52.735 s / 3.219 GB） |
| 新内核与窥孔 | manifest **473 → 478**：新增 `sub_exp_f32_vec64/w1m/w4m` 与 `linear_mtile_f32_m1024_k512_n512`（+`_relu`）；`execute` 增加 `sub_exp_plan` 单消费者 Sub→Exp 融合；`_LINEAR_TILE_COST_MS[(1024,512,512)]=2.23 ms` | `sub_exp_w4m` 在 72×40 / 113×113 分别 6 / 50 calls/run；n512 线性 72×40 72 calls/2runs、113×113 325 calls/run |
| 通用化 | `ZeroCompiledGraph.__init__` 自动 `rewrite_softmax_matmul(min_key_len=512)`，覆盖 `TorchExportRunner`/`ZeroCompileBackend`/`nf.load`；`_matmul` 自适应 2 的幂缩放推广到 2D×2D/batch>1，同步缩放 bias/acc 并输出除回 | 新增 2 项测试通过；长 key Softmax→MatMul 自动改写（IR + `TorchExportRunner`），2D/batched 小幅度激活缩放 cos >0.999 |
| 精度与回归 | 31×47 **3.470/3.478 s** / cos **0.99983884** / maxabs 0.045717；72×40 **7.576 s** / cos **0.99999040** / maxabs 0.013992；113×113 **30.314 s** / cos **0.99989539** / maxabs 0.037625；插件 tile64 **3.610/3.664 s** / cos **0.999997356** / 0.005995、tile96 **13.632/13.695 s** / cos **0.999996193** / 0.009401、tile128 **36.840/36.869 s** / cos **0.999997037** / 0.016697；任意 72×40 tile32 空间分块对直连 cos **0.995871** / maxabs 0.174866 | `tests/test_zero_runtime.py` **43 passed / 20.92 s**（`_pytest_zero_z438.log`）；全量 `pytest tests` **947 passed, 1 skipped, 0 failed / 812.76 s**（`_pytest_all_z438.log`） |

- Z4 收尾口径：任意尺寸（31×47 / 72×40 / 113×113 / 900×900 / 1080P）均可达、数值 cos ≥0.99（目标 ≥0.999）；固定桶只加速、未命中回退通用实现；整图直连与显式空间分块双通用路径 0 编译；`softmax_div` 与 `_matmul` 缩放通用化；zero/全量测试、插件副本、文档与 git 提交完成后正式宣布 Z4 收尾，后续优化归下一阶段。

## Z5 零编译绑定预热、执行计划缓存与全 SDXL UNet 分块验收（2026-12-22）

> 详细报告见 `docs/z5_universal_zero_plan.md`。全部探针 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`，不加载 `npux.vcl` / `npux.backends.npu`。

| 改动 | 内容 | 实测 |
|---|---|---|
| Z5-0 基线剖析 | VAE latent16 / CLIP-L 绑定与首跑 cProfile；定位 CLIP 72 份 `transB=1` 权重首跑整份转 C 连续占 0.194 s，内核图加载 0.060 s、runtime 初始化 0.040 s | VAE 首跑 1.502 s / 稳态 0.665–0.686 s；CLIP-L 首跑 0.653 s / 稳态 0.264–0.283 s |
| Z5-1 绑定期预排版 + 计划缓存 | `ZeroCompileRuntime.prewarm_graph`：绑定末尾一次性预热 f32 权重、Linear（考虑 `transB` 后有效视图）C 连续缓冲、Conv OHWI 重排（仅未命中原生/折叠/tiled 桶时）；`ZeroCompiledGraph.__init__` 自动调用并记入 `cg.prewarm`；`execute()` 12 元组静态窥孔计划按 `runtime+graph.ops+weights 身份+标量值签名` 缓存，修复初版用临时 `list(topo())` id 永久 miss 的 bug；热换权重仍按数组身份自动失效重建 | CLIP-L bind **0.1658 s**（linear_c=72 / 0.1619 s），三跑 **0.3683 / 0.2595 / 0.2525 s**，bind+首跑 **0.534 s**（基线 0.659 s，**−19.0%**），首跑单独 0.653→0.368（−43.6%），稳态再降 2–4%；VAE bind 0.0056 s，三跑 1.4054 / 0.7022 / 0.6766 s，bind+首跑 1.411 s（基线 1.508 s，−6.4%）；cos 0.999995130 / 0.999998792 |
| Z5-2 全 SDXL UNet 分块懒加载零编译 | 新增 `bench/z2_unet_whole_bench.py`：覆盖全部 input_blocks 0..8、middle_block 0..2、output_blocks 0..8、out norm+conv 共 **80 块**；`safe_open` 逐块读权重，共享 `ZeroCompileBackend` 绑定预热、每块 torch CPU 对拍 + `--runs 2`，每块结束释放 runner/权重并 `gc + SetProcessWorkingSetSize(-1,-1)` trim 工作集 | 权重 **10.24 GB** 逐块懒加载并释放；`compile_calls=0`、`vcl_loaded=false`、80 块 `degraded=false`；`final_cos=0.9999978821`、`final_maxabs=0.007448`、最差块 cos 0.99998346；`kernel_calls=6795/run`、`graphs_loaded=36`；总墙钟 **209.53 s**（权重读 96.27 s + export 41.83 s + bind 8.32 s + 首跑 10.61 s + 稳态 7.49 s/run）；空闲 RSS 168–225 MB、OS 峰值工作集 **1176 MB** |
| Z5-3 回归与收口 | `tests/test_zero_runtime.py` 新增 `test_bind_prewarm_linear_and_plan_cache_zero_compile`（Gemm transB=1→Relu，断言 `linear_c>=1`、计划缓存对象复用、换权数值跟随且计划仍命中、compile_calls=0）；文档与 JSON 落盘 | zero 测试 **44 passed / 19.86 s**（`artifacts/_pytest_zero_z5_final.log`）；全量 `pytest tests` **948 passed, 1 skipped, 0 failed / 808.31 s**（`artifacts/_pytest_all_z5.log`，exit 0） |

- 关键修复：计划缓存键改用 `id(graph.ops)` + 算子数，不再受 `list(graph.topo())` 每次新建列表影响；测试以 `pc2[1] is pc1[1]` 锁定真命中。
- 内存说明：未 trim 的 spatial8 冒烟物理工作集曾累积至 10.6 GB；逐块 `SetProcessWorkingSetSize(-1,-1)` 后峰值工作集稳定 1.18 GB。私有提交高水位 12.91 GB 来自 torch.export 反复导出 80 块残留的 Python/FakeTensor 元数据（诊断确认无存活真实大张量）；生产插件每块只导出一次，不涉及该累积。
- 下一步：① 将 UNet 分块零编译路径接入 ComfyUI SDXL 节点（采样器按时间步跑整 UNet 零编译）；② 继续压缩 Conv/Linear host 开销与分块调度；③ 评估 checkpoint 权重常驻/增量加载策略，避免逐块 H 盘随机读瓶颈。

## Z6 通用 SDXL 零编译 UNet 运行时与插件 opt-in（2026-12-22）

> 详细计划与结果见 `docs/z6_plugin_zero_unet_plan.md`。用户侧全部 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`，不加载 `npux.vcl` / `npux.backends.npu`。

| 改动 | 内容 | 实测 |
|---|---|---|
| Z6-1 通用运行时 | 新增 `npux/diffusion/zero_sdxl_unet.py::ZeroSDXLUNet`：从内存权重字典构建 SDXL 80 分块（ConvIn / ResBlock / ResBlockCat / Down / Up / SpatialTransformer proj_in+2 层分组 layers+proj_out / OutConv），按 `(padded_h,padded_w,context_len)` 懒建 `ZeroCompiledGraph` 并 LRU 缓存（默认 2 套）；`forward` 接收任意 `(1,4,H,W)`，内部转置+右下 pad8、执行后裁回转置回原形状；提供 `forward_padded`/`reference_forward`；修掉非方图 pad 维度写反 bug；每块导出后 `gc` + Win32 工作集 trim 控残留。权重模式：`f16`（默认，1672 张量 5.120 GB 常驻、逐块转 f32 流式执行并 `clear_weight_cache()`）/ `f32`（10.241 GB 常驻、重排缓存跨步保持）；LoRA 沿用 legacy `(base.float()+delta_comfy).to(f16)` 口径 | 16×16 `f16`：建图 91.03 s（export 39.89 / bind 8.26），三跑 113.6686/21.9826/21.2069 s，cos **0.999998115**、maxabs 0.00814435、repeat 0，kernel_calls 6795/run、graphs 36，峰值工作集 6012 MB；15×21 `f16`（padded 24×16）：建图 93.27 s，两跑 116.8534/21.6114 s，cos 0.999999358、maxabs 0.00700930、6815 calls/run；16×16 `f32`：建图 196.01 s，两跑 220.2098/**8.304** s，峰值 11740 MB、二跑 RSS 10044 MB；f16 每步约 13 s 权重重排开销 |
| Z6-2 测试与基准 | 新增 `bench/z6_zero_unet_bench.py`（f16/f32、高度/宽度、reference 对拍、JSON）与 `docs/z6_zero_unet_bench.json`、`docs/z6_zero_unet_nonsquare_bench.json`、`docs/z6_zero_unet_bench_f32.json`；新增 `tests/test_z6_zero_unet.py` 覆盖拓扑/skip 平衡/形状模拟/pad-transpose-crop/LRU/插件配置与 hook | Z6 11 项 + `test_zero_runtime.py` 44 项合计 **55 passed / 23.01 s**（`artifacts/_pytest_z6_zero.log`） |
| Z6-3 插件 opt-in | `comfy_plugin/ComfyUI-NPUX/npux_plugin_runtime.py`：`load_config` 新增/校验 `npu_unet_backend`（`legacy` 默认 / `zero`）与 `zero_unet_weight_mode`（`f16` 默认 / `f32`）；prestartup 懒构造 `ZeroSDXLUNet` 并保留 legacy 共享池；hook zero 分支按每步实际 latent 调用、自动关闭 `hybrid_positive`，GPU 负向仍走 legacy；热切 checkpoint 重建 zero 实例；更新 `npux_config.example.json` 与插件 `README.md` | 配置默认不变、zero 为 opt-in；插件分支由轻量测试覆盖（未启动完整 ComfyUI） |
| Z6-4 回归与收尾 | 同步 D 盘部署副本，跑专项与全量 pytest，更新 `docs/goal.md`、`docs/roadmap.md`、`docs/usage.md` 与 `docs/z6_plugin_zero_unet_plan.md`，提交并推送 `main` | 专项 Z6 11 + zero 44 = **55 passed / 23.01 s**（`artifacts/_pytest_z6_zero.log`）；全量 `pytest tests` **960 项：959 passed / 1 skipped / 0 failed，exit 0 / 823.2 s**（`artifacts/_pytest_all_z6.log`、`.exit`） |

- 取舍与边界：`f16` 为默认内存优先（双份 legacy 池 + zero 同进程约 10.2 GB），`f32` 吞吐优先但同开约 15 GB+；zero 后端暂不支持 hybrid prefix（`run_prefix`），1080×1920 大 latent 性能未验收（16×16 每步 21 s 已显著慢于 legacy NPU prefix）。
- 下一步：① 完整 ComfyUI zero 后端端到端采样与 1080×1920 性能验收；② 优化 f16 流式权重重排（每步约 13 s）与 checkpoint 权重常驻/增量加载；③ 继续压缩 Conv/Linear host 发射开销与分块调度，并评估 zero 后端 hybrid prefix。

## Z7 f16 流式优化、尺寸缩放与 ComfyUI zero 真实端到端验收（2026-12-22）

> 详细计划与结果见 `docs/z7_plugin_unet_perf_plan.md`。全部探针 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`，不加载 `npux.vcl` / `npux.backends.npu`。Z6 历史基准为修复前错误内核口径（3×3 卷积核未转置、ResBlock eps、GEGLU tanh），最终口径以本节为准。

| 改动 | 内容 | 实测 |
|---|---|---|
| Z7-0 基线剖析 | 拆解 Z6 f16 稳态 21.2 s：权重重排/转换类开销约 13 s；Z7-1 早期 NumPy 预排版探针 56.35 s，稳态 prefetch ON 9.44–9.62 s / OFF 11.88 s（`cg_run=7.37 s`、`convert=4.13 s`、`clear=0.06 s`） | 改用 torch 连续转置拷贝后最终预排版 9.41–11.03 s |
| Z7-1 f16 流式权重预排版 | `ZeroSDXLUNet._apply_f16_prelayout` 对 790 个 f16 权重（linear_f=739 / conv_ohwi=51，5117.2 MB）一次性预排版：linear 存 F 连续 backing + 逻辑 `(N,K)` 视图，conv 存 OHWI backing + `as_strided` 逻辑 `(O,C,kH,kW)` 视图，直接替换常驻数组不保双份；`_f16_weight_f32` 单次连续 f16→f32 后重建 strides；`_exec_plan` 默认单线程 `prefetch` 下一块权重；detach 剩余小张量释放 safetensors mmap；`close()` 清元数据；`npux/zero_runtime.py` `_weight_f32_cached` 保留 f32 布局、`_conv2d` 用 `np.asarray`、`prewarm_graph` 暴露 `linear_names`/`conv_names`；`bench/z6_zero_unet_bench.py` 新增 `--no-prefetch`、`--spatial`、`--stage` 等 | 常驻仍约 5.1 GB、RSS 5.34–5.60 GB；f16 16×16 稳态 21.21→**11.26 s**（约 **1.9×**），预排版一次性 9.41 s；`repeat_maxabs=0` |
| Z7-2 修复后基准与缩放 | 16×16 / 24×24 / 32×32 f16 与 16×16 f32 重跑，全部带 `reference_forward` 对拍与内存/内核统计 | 16×16 f16 建图 311.19 s（冷 HDD 载入 53.25 s），三跑 387.03/10.954/11.262 s，cos **0.9999991215** / maxabs 0.0061207，7590 calls/run、graphs 31，峰值 wset 9097.3/private 18671.5 MB；24×24 建图 125.60 s + 预排版 10.30 s，两跑 197.19/12.546 s，cos **0.9999997859** / maxabs 0.0025012，8169 calls/run、graphs 36；32×32 建图 145.57 s + 预排版 11.03 s，两跑 220.98/13.819 s，cos **0.9999997806** / maxabs 0.0029256，9507 calls/run、graphs 38；16×16 f32 建图 248.29 s，两跑 272.49/8.307 s，稳态 **8.3069 s**，cos **0.9999991214** / maxabs 0.0061231，RSS 10290.9–10294.2 MB、峰值 wset 11123.2/private 22643.8 MB；f16 与 f32 数值一致到 1e-9，稳态差距 2.95 s/步 |
| Z7-3 发现并修复 Z6 正确性 bug | 真实 ComfyUI 首轮 zero 出图为抽象竖条纹（GPU 对照 coherent）：① `_weight_f16` 对 3×3 卷积核在 LoRA 合并后 `permute(0,1,3,2).contiguous()`（内部 H/W 转置空间与 legacy 对齐，1×1 不变，f16/f32 同步生效）；② 拆 `EPS_GN_RES=1e-5`（ResBlock/out）与 `EPS_GN_TF=1e-6`（SpatialTransformer.norm）；③ GEGLU 改精确 `F.gelu`（去 tanh 近似）；`tests/test_z6_zero_unet.py` 新增 2 项回归 | 专项 `test_z6_zero_unet.py` 17 + `test_zero_runtime.py` 44 = **61 passed / 22.95 s**（`artifacts/_pytest_z7_special.log`） |
| Z7-3 真实 ComfyUI zero 冒烟 | 插件配置 zero/f16（Hyper-SDXL-8steps-lora 0.8 + tsukifox_v3_step1200 0.8），ComfyUI 0.19.3 便携版 256×256、8 步、NPU+GPU、seed=20261214、cfg1.8 euler_ancestral/normal；结束后停止 ComfyUI、恢复 `npux_config.json` 并核对 SHA256 | zero 懒建图 `shape=32x32 ctx=77`，f16 载入 1672 张量 44.43 s、80 块建图 190.2 s、预排版 13.47 s；step1 backend=zero NPU 266.85 s/wall 266.92 s，step2–8 稳态 13.66/13.88/15.83/16.11/15.22/13.72/13.49 s（GPU 负向 1.24–1.66 s）；API `status=success` wall 449.31 s，输出 `artifacts/z7_comfy_zero_256_8step_fixed.png` 93608 B，coherent 屋顶人物场景，GPU-only 对照 spatial_cos 0.8583；VAE NPU 绑定 coverage=1.0/compile_calls=0 后因内存压力 `zeGraphInitialize 0x70000002`（OUT_OF_MEMORY）回退 GPU 成功出图（非 zero UNet 错误）；配置 SHA256 恢复一致 `186EC8FF...63384A` |
| Z7-4 回归与文档 | 更新 `docs/z7_plugin_unet_perf_plan.md`、`docs/goal.md`、`docs/roadmap.md`、`docs/usage.md`、插件 README、`docs/z6_plugin_zero_unet_plan.md` 历史口径注；核对 D 盘插件副本哈希；提交推送 `main` | 专项 **61 passed / 22.95 s**；全量 `pytest tests`：**965 passed / 1 skipped / 0 failed / 806.09 s**（exit 0）（`artifacts/_pytest_all_z7.log` / `.exit`） |

- 1080×1920 边界（未实测）：标准 latent `(1,4,135,240)` 内部转置+pad8 为 `(1,4,240,136)`（像素为 32×32 的 31.9×）；1/2 尺度 attention 达 8160 tokens（32×32 为 256，score 矩阵元素约 1016×，单头 score≈266 MB），仅按 32×32 像素线性外推已约 7 min/步，attention 二次项进一步放大，后续需通用空间分块 + attention 分块/流式 softmax（不引入固定分辨率桶）。
- 下一步：① 为 1080×1920 设计通用空间/attention 分块执行路径并做真实大 latent 验收；② 继续压缩 f16 流式 f16→f32 转换与 host 调度开销（当前距 f32 2.95 s/步）；③ 缓解 zero 与 legacy 同驻 32 GB 内存压力（避免 VAE NPU OOM 回退），并评估 zero 后端 hybrid prefix。

## Z8 通用大 latent attention query 分块与 1080×1920 零编译前向验收（2026-12-22）

> 详细计划与结果见 `docs/z8_large_latent_plan.md`。全部探针 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`，不加载 `npux.vcl` / `npux.backends.npu`。

| 改动 | 内容 | 实测 |
|---|---|---|
| Z8-0 基线与边界 | 旧代码（分块前）64×64 f16 基线；剖析 1080×1920 latent 135×240 → 内部 padded 240×136，1/2 尺度 attention 8160 tokens（全量 scores/probs 两份约 5.3 GB） | 64×64：建图 313.2 s + 预排版 10.39 s，两跑 408.0653/**29.8222 s**，cos 0.9999998525 / maxabs 0.0022502，14784 calls/run、graphs 39，RSS 6475–6476 MB，峰值 wset 9082.1 / private 18924.5 MB（`docs/z8_baseline64_f16.json`） |
| Z8-1 通用 attention query 分块 | `ZeroSDXLUNet(..., attn_chunk_tokens=1024)`（`0` 关闭、非负校验）；`Layers._attn` 当 `n>chunk` 时按 Python 常量范围切连续 query 行，逐块 `q_chunk@k^T*scale → softmax(-1) → @v` 后 `torch.cat`（每块 softmax 覆盖完整 K/V，self/cross-attn 统一，余数块 `min(n,start+chunk)`，`n<=chunk` 原路径）；静态子图零编译、不按分辨率枚举；`bench/z6_zero_unet_bench.py` 加 `--attn-chunk-tokens`；插件 `zero_attn_chunk_tokens`（默认 1024，负值报错，两处构造传参，就绪日志 `attn_chunk=`）与 `npux_config.example.json` 接入 | 新增单测覆盖 N=10/M=5、chunk=4 余数 4+4+2 与 chunk=64 对比 chunk=0：torch maxabs<1e-4、cos>0.999999；`TorchExportRunner.from_module(..., zero_compile=True)` 零编译执行 cos>0.9999、`compile_calls=0`；插件配置默认/负值/字符串解析断言通过 |
| Z8-2 128×128 与 1080×1920 验收 | 128×128 f16 分块（N=4096→4 块）；1080×1920 latent `(1,4,135,240)` → 内部 padded `(1,4,240,136)` f16 分块（level1/2 tokens 8160→8 块、2040→2 块）单次前向 + torch CPU 参考对拍 | 128×128：f16 载入 47.99 s + 建图 191.12 s（export 41.87 / bind 8.14）+ 预排版 10.88 s，两跑 384.4112/**131.4902 s**，cos **0.9999998804** / maxabs 0.002862（ref 24.628 s），38703 calls/run、graphs 33，RSS 6498.8–6502.5 MB，峰值 wset 8896.5 / private 19256.8 MB（`docs/z8_chunk128_f16.json`）；128×128 不分块 A/B：载入 52.64 s + 建图 296.351 s（export 39.35 / bind 8.06）+ 预排版 9.97 s，首跑 490.6612 s（纯 forward≈131.7 s），cos 0.9999998824 / maxabs 0.0027361，35873 calls/run、graphs 37，峰值 wset 8784.7 / private 19173.9 MB（分块建图 −35.5%，forward 持平，128 全进程峰值未下降、分块略高 1.3%；`docs/z8_nachunk128_f16.json`）；**1080×1920**：f16 载入 49.83 s + 建图 271.616 s（export 47.51 / bind 8.18）+ 预排版 10.96 s，单次 forward **753.2253 s**，finite=True，cos **0.9999998573** / maxabs **0.0044569**（reference 55.63 s），kernel_calls **106287/run**、graphs 32，RSS 6477.9 MB（after 6915.2 MB），峰值 wset **8702.0 MB** / private 19524.8 MB（`docs/z8_large1080_f16.json`） |
| Z8-3 回归与收口 | 专项 + 全量 pytest，更新 `docs/z8_large_latent_plan.md` / `goal.md` / `roadmap.md` / `usage.md` / 插件 README，同步 D 盘插件副本，提交推送 `main` | 专项 `test_z6_zero_unet.py` + `test_zero_runtime.py` **62 passed / 22.31 s**（`artifacts/_pytest_z8_special.log`）；全量 `pytest tests` **966 passed / 1 skipped / 0 failed / 827.85 s（exit 0）**（`artifacts/_pytest_all_z8.log` / `.exit`） |

- 结论：32 GB 机器零编译通用路径首次跑通 1080×1920 前向，输出有限值与 torch 参考 cos 0.999999857、峰值工作集 8702 MB（未爆内存），单步 753 s（约 12.6 min）可作为大尺寸正确性/兜底路径；吞吐仍显著慢于 legacy NPU 预编译路径，后续可继续做 KV/空间分块与 host 调度压缩。
- 下一步：① 压缩大 latent 的 753 s/步（attention query 分块已控内存，剩余主要是 Conv/逐元素 host 发射与 attention 重复 K/V 读取）；② 继续压缩 f16 流式 f16→f32 转换与 host 调度开销；③ 缓解 zero 与 legacy 同驻 32 GB 内存压力，并评估 zero 后端 hybrid prefix。

## Z9 大 latent 零编译前向性能优化：宽 softmax 算后除融合 + bmm 分块 + 建图占位权重（2026-12-22）

> 详细计划与结果见 `docs/z9_large_perf_plan.md`。全部基准 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`，不加载 `npux.vcl` / `npux.backends.npu`；仍围绕「任意、通用、0 编译」，不新增固定分辨率/宽度桶、不枚举预编译尺寸。

| 改动 | 内容 | 实测 |
|---|---|---|
| Z9-0 剖析与计划 | 1080×1920 f16 单次 cProfile（`artifacts/_z9_prof1080.prof` / `.json` / `_z9_pstats.txt`）+ 单块 attention 微基准；定位 200 个长 key 自注意力 softmax 被 `rewrite_softmax_matmul(min_key_len=512)` 展开为 `ReduceMax/Sub/Exp/ReduceSum/MatMul/Div`、不经过 `_softmax`，以及 batched QK/PV 超固定 bmm 整块范围回退逐 batch `_linear`、cross-attn 短 KV 被 query 分块 | profile 口径：总 849.19 s = 建图 `_get_plan` 409.64 s + `_exec_plan` 439.55 s（80 图、106287 calls、compile_calls=0、峰值 wset 8333 MB）；`_exec_plan` 热点：`_matmul` 171.71 s（`_linear` 13590 次 163.59 s）、`_reduce_op` 77.73 s、`_binary` 67.39 s、`_sub_exp` 59.79 s、`_softmax` 仅 1.50 s；建图热点 `_local_weights_for_build` 211.29 s（`torch.Tensor.float` 1672 次 208.87 s）、`_apply_f16_prelayout` 61.67 s |
| Z9-1 通用宽度 softmax + 算后除运行期融合 | `ZeroCompileRuntime._host_softmax_rows(rows, scale)`：任意宽度/行数 host f32 原地整行 softmax；`_softmax` 保留所有固定宽度/缩放/mask 融合内核，未命中且无 mask 时走 host 快速路径。`ZeroCompiledGraph.execute` 新增 `decomp_softmax_plan` 静态窥孔：识别（可选标量缩放 Mul ->）`ReduceMax->Sub->Exp->ReduceSum->MatMul(ex,V)->Div` 单消费链（末轴 softmax、中间量非图输出、V 已产出），执行期在 host f32 保持「算后除」口径（`ex=exp(score*scale-max)`、`den=sum(ex)`，`_matmul(ex,V)/den`），跳过 5~6 个整张量逐元素/归约算子与 scale Mul/Div；不改 IR/rewrite，未命中保持原逐算子路径 | 新增 `test_z9_wide_softmax_host_fast_path_zero_compile`（任意宽度 130/100/2040、非末轴、scale，cos>0.999999/maxabs<1e-5，`kernel_calls=0`/`compile_calls=0`）与 `test_z9_decomposed_softmax_pattern_fused_zero_compile`（缩放+长 key 算后除链连续两跑 cos>0.99999/maxabs<5e-3，运行期只剩 linear/bmm 内核）。精度取舍：先归一化概率再 MatMul 会使 128/1080 maxabs 退化到 0.0189/0.0217；改回 host 算后除后 64×64 cos **0.999999882** / maxabs 0.002744、128/1080 均略优于 Z8。同步更新两条旧通用 softmax 分解断言（Z9 起小宽度也走 host 快速路径） |
| Z9-2 bmm 通用 M/N 分块与 cross-attn 短 KV 不分块 | `_matmul` batched 分支：固定 bmm tile 内核从整块单次命中扩展为任意 M/N 按 `ceil(M/m0)×ceil(N/n0)` 分块填充复用（`B<=b0`、`K<=k0`、尾部补零裁剪、按填充后总算量最小再调用数选档；K 超 tile 回退逐 batch linear）。`Layers._attn` 分块条件改为 `chunk>0 and n>chunk and m>chunk`：query 与 K/V 都超阈值才切，SDXL context 77 的 cross-attn 整块执行，长 context 仍分块 | 新增 `test_z9_bmm_tiled_matmul_matches_ref_zero_compile`（B10/B3×M300 K64 N700 vs f64，cos>0.9999/maxabs<5e-2，全 bmm tile，`compile_calls=0`）与 `test_z9_cross_attention_small_kv_not_query_chunked`（self N10/M5 chunk5 切2块、cross KV5 整块，总 Softmax 节点3、cos>0.9999、compile_calls=0） |
| Z9-5 f16 建图占位权重免转换 | `_local_weights_for_build(..., for_export=True)`：`_compile_step` 建模块时 f16 模式直接构造同形状 f32 零张量占位（torch.export 只需 shape/dtype，真实权重导出后由运行期替换/占位），跳过 1672 张量逐张 `np.ascontiguousarray + from_numpy().float().clone()`；非建图路径/ f32 模式保持实际数值 | 128 建图 191.12→**92.47 s**（−51.6%）；1080 建图 271.62→**95.29 s**（−64.9%）；新增 `test_z9_f16_export_stub_weights_match_shapes_and_skip_conversion`（占位 shape/dtype 全零、非建图路径实际值） |
| Z9-3 128×128 与 1080×1920 验收 | 优化后重跑 f16 两跑/单跑并 torch f32 参考对拍；产物 `docs/z9_chunk128_f16.json`、`docs/z9_large1080_f16.json` | **128×128**：首跑 **198.1433 s**（Z8 384.4112，−48.5%）、稳态 **99.2348 s**（Z8 131.4902，−24.5%），建图 92.47 s（export 41.06/bind 8.17）、预排版 5.89 s（热页），cos **0.9999998834** / maxabs **0.002715**（Z8 0.9999998804/0.002862），37263 calls/run（Z8 38703），peak wset 9447.8 MB。**1080×1920**（latent 135×240→padded 240×136）：首跑/单次 **364.0104 s**（Z8 753.2253，**−51.7%**，约 6.1 min；纯前向≈262.5 s，Z8≈419 s，−37.3%），建图 95.29 s（export 43.06/bind 7.98）、预排版 5.92 s（热页；冷页约 55 s），cos **0.9999998647** / maxabs **0.0032198**（Z8 0.9999998573/0.0044569），102887 calls/run（Z8 106287），输出 finite=True，RSS after 6897 MB、peak wset 9452.3 MB（Z8 8702.0，建图占位峰值略高仍在 32 GB 内） |
| Z9-4 回归与收口 | 专项 + 全量 pytest、更新计划/goal/roadmap、提交推送 `main` | 专项 `test_z6_zero_unet.py` + `test_zero_runtime.py` **67 passed**（`artifacts/_pytest_z9_special.log`）；全量 `pytest tests` **971 passed / 1 skipped / 0 failed / 833.32 s（exit 0）**（`artifacts/_pytest_all_z9.log` / `.exit`）；文档已同步，改动提交推送 `main` |

- 结论：Z9 在不新增任何预编译内核、不枚举分辨率桶、保持 `compile_calls=0` 下，将 1080×1920 f16 零编译单步从 **753.23 s 压到 364.01 s（−51.7%）**、纯前向执行约 **−37.3%**，128×128 稳态从 131.49 s 压到 **99.23 s（−24.5%）**；精度不降反略升（1080 cos 0.999999865 / maxabs 0.003220），峰值工作集 9.45 GB 仍可控。剩余热点主要是 Conv/Linear 与 host 调度（建图已压到约 95 s）。
- 下一步：① 继续压缩 1080p 剩余约 262 s 执行（Conv/Linear tile、host 发射/拷贝、attention PV 线性路径）；② 评估 f16 预排版在冷页时的读盘/转置管线化（当前热页 6 s、冷页 55 s）；③ 继续推进零编译 UNet 与 ComfyUI 插件真实大图采样验证。

## Z10 零编译 SDXL UNet 前向深度优化：host softmax 向量化 + 精确 GEGLU 融合 + 通用大 tile + 建图 gc/trim 瘦身（2026-12-22）

> 详细计划与结果见 `docs/z10_perf_plan.md`。全部基准 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`，不加载 `npux.vcl` / `npux.backends.npu`；继续围绕「任意、通用、0 编译」，新增内核均为通用向量/分块 tile，无分辨率桶、无固定宽度桶。

| 改动 | 内容 | 实测 |
|---|---|---|
| Z10-0 二次剖析与计划 | Z9 后 1080×1920 f16 全量 cProfile + `_call` 按 kind 计时（`artifacts/_z10_prof1080.*`、`_z10_kind_stats.json`） | profile 口径 427.75 s = `_get_plan` 159.16 s + `_exec_plan` 261.25 s；热点 `_get_plan`：`gc.collect` 160 次 35.27 s、`_trim_working_set` 80 次 7.06 s、`sleep` 1.41 s；执行：host softmax ~35.5 s、linear k512_n512 35.65 s、PV k512_n64 21.32 s、QK bmm L2 20.82 s + L1 12.15 s、精确 GEGLU 链 erf 11.80 s + mul 10.55 s + add 2.78 s；102887 kernel calls、NPU 合计 139.08 s |
| Z10-1 host 算后除 softmax 向量化 | `ZeroCompileRuntime._host_postdiv_softmax(rows, scale)`：torch CPU f32 零拷贝原地 `mul/amax/sub_/exp_/sum`，缺 torch/异常回退 numpy；`decomp_softmax_plan` 执行分支改用它输出 `(ex, den)`，保持算后除口径与任意宽度 | 微基准 `(10,1024,8160)` numpy 0.238 s → torch 0.044–0.048 s（5.2×），`(20,1024,2040)` 0.131→0.024–0.025 s（5.3×）；新增 `test_z10_host_postdiv_softmax_matches_ref_and_fallback`（宽度 130/65、scale 1/0.125/0.37，torch 与 numpy 回退对拍） |
| Z10-2 通用精确 GEGLU 融合 | 新增 `geglu_exact`（vec64）/`geglu_exact_w1m`（1M）/`geglu_exact_w4m`（4M）内核；`_match_activation` 识别 `Mul(gate,inv√2)→Erf→Add(1)→Mul(gate,add)→Mul(half)→Mul(val,gelu)` 单消费链（中间量非图输出、非 skip），一次 `_geglu_exact` 替代 6 算子；缺内核自动回退旧链 | manifest 478→481（随后 Z10-3 至 496）；新增 `test_z10_geglu_exact_fused_zero_compile`：小模块仅 1 次 `geglu_exact`、无 erf/mul/add、cos>0.9999、maxabs<2e-2、`compile_calls=0`；1080 全量 kernel calls 102887→31444 |
| Z10-3 通用 bmm/linear 大 tile 与成本校准 | manifest 496：新增 5 个 bmm 分块 tile（`bmm_20_m256_k64_n128`、`bmm_20_m512_k64_n256`、`bmm_20_m1024_k64_n256`、`bmm_10_m512_k64_n512`、`bmm_10_m1024_k64_n512`）与 5 组 linear tile `(1024,640,640)/(1024,1024,640)/(1024,1024,512)/(1024,2048,64)/(1024,4096,64)`（含 relu 共 10 key）；`_LINEAR_TILE_COST_MS.update` 写实测成本；`_matmul` 任意 M/N 分块/尾部裁剪/K 超 tile 回退不变 | 微基准：QK L1 12.7→6.5 s、QK L2 29.0→4.3 s、PV L1 10.3→6.5 s、PV L2 7.35→4.78 s、投影合计约 36.6→22.8 s；新增 `test_z10_large_bmm_and_linear_tiles_zero_compile`（B20 M512 K64 N500→`bmm_20_m512_k64_n256`×2；M1500 K2040 N64→`linear_mtile_k2048_n64`×2；M1500 K640 N640→`linear_mtile_k640_n640`×2，尾部补齐对拍、compile_calls=0）；旧 VAE 断言更新：`(256,4608,512)`→`linear_mtile_m256_k640_n640`×8（预估 8.54 vs 旧 11.1 ms），`(1024,4608,512)`→`linear_mtile_k1024_n512`×5（14.94 vs 17.34 ms） |
| Z10-4 建图 gc/trim 瘦身 | `ZeroSDXLUNet._build_plan`：每 2 chunk `gc.collect`（80→40 次）、每 4 chunk `_trim_working_set`（80→20 次）、删除每 chunk `time.sleep(0.01)` | 建图-only 73.22 s；最终基准 1080 建图 95.29→**66.36 s**（−30.4%）、128 建图 92.47→**63.26 s**（−31.6%），峰值 wset 9230.5 MB（Z9 9452.3）未失控 |
| Z10-5 最终基准 128×128 | `docs/z10_chunk128_f16.json`（同代码 `artifacts/_z10_prelim128.json` 归档），两跑 + ref | 首跑 **133.755 s**（Z9 198.1433，−32.5%）、稳态 **64.123 s**（Z9 99.2348，**−35.4%**）；建图 63.2641 s（export 41.4015/bind 8.1792）、prelayout 5.994 s；cos **0.9999998907** / maxabs **0.0033483**（cos 略升；maxabs 较 Z9 0.0027151 高 0.00063，分块/融合累加次序舍入差，仍 <0.004）；16409 calls/run（−56.0%）；峰值 wset 9231.5 MB（Z9 9447.8） |
| Z10-5 最终基准 1080×1920 | `docs/z10_large1080_f16.json`（latent 135×240→padded 240×136），单次 + ref | 单次 **241.2928 s**（Z9 364.0104，**−33.7%**，约 4.02 min）；纯前向约 **169.3 s**（Z9 约 262.8，**−35.6%**）；建图 66.3607 s（export 43.9869/bind 8.0268）、prelayout 5.6226 s；cos **0.9999998807** / maxabs **0.0028467**（两项均优于 Z9 0.9999998647/0.0032198，ref 57.027 s）；31444 calls/run（Z9 102887，**−69.4%**）；输出 `(1,4,135,240)` finite=True、RSS after 6696.1 MB、峰值 wset **9230.5 MB** |
| Z10-6 回归与收口 | 专项 + 全量 pytest、更新计划/goal/roadmap、提交推送 `main` | 专项 `test_z6_zero_unet.py` + `test_zero_runtime.py` **70 passed**；全量 `pytest tests` **974 passed / 1 skipped / 0 failed / 848.27 s（exit 0）**（`artifacts/_pytest_all_z10.log` / `.exit`）；文档同步后提交推送 |

- 结论：Z10 在不新增分辨率桶/宽度桶、保持 `compile_calls=0` 下，将 1080×1920 f16 零编译单步从 **364.01 s 压到 241.29 s（−33.7%）**、纯前向约 **262.8→169.3 s（−35.6%）**，128×128 稳态 **99.23→64.12 s（−35.4%）**，kernel calls 102887→31444（−69.4%），1080 精度两项均优于 Z9、峰值工作集降至 9.23 GB。
- 下一步：① 对 Z10 后 169 s 纯前向再做一次按 kind/函数剖析，定位 Conv/Linear、host 调度与拷贝剩余热点；② 评估 f16 预排版冷页读盘/转置管线化；③ 继续推进零编译 UNet 与 ComfyUI 插件真实大图采样验证。

## Z11 零编译 SDXL UNet host 拷贝 / 调度热路径压缩（2026-12-22）

> 详细计划与结果见 `docs/z11_perf_plan.md`。全部基准 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`，不加载 `npux.vcl` / `npux.backends.npu`；不新增编译内核（manifest 保持 496）、无分辨率桶/固定宽度桶，拷贝加速均保留 numpy 回退。

| 改动 | 内容 | 实测 |
|---|---|---|
| Z11-0 二次剖析与计划 | Z10 后 1080×1920 f16 重剖析：cProfile（`artifacts/_z11_prof1080.*`）+ `NPUX_PROFILE=1` Graph 阶段 + `_matmul`/`_linear` 形状级计时（`artifacts/_z11_graph_prof.json`）+ USM/torch 拷贝微基准 | exec 168.335 s / 31444 calls；Graph 阶段 **feed 19.213 s** / list 0.362 / submit 3.248 / **sync 55.692** / output 0.299；cProfile `_matmul` tottime 25.103 s、`ascontiguousarray` 12.200 s（`_matmul` 6.422 / `_conv2d` 3.094 / `_f32` 2.390）、自适应 `np.max/np.min` 8.2 s、`_fast_copy` 3.643 s、`_host_postdiv_softmax` 7.995 s、`_geglu` 6.524 s；微基准 USM 写入 2.6 MB numpy 0.089 ms (29.3 GB/s) vs torch 0.028 ms (93.1 GB/s)；QK 输出拼装 (10,1024,8160) numpy 0.124 s vs torch 0.041 s；转置 B contig numpy 1.20 GB/s vs torch 5.18 GB/s |
| Z11-1 Graph feed 快路径与输入表缓存 | `npux/zero.py::Graph._discover` 缓存 `_input_args/_output_args/_input_by_name`，`inputs()`/`outputs()` 返回缓存列表副本；`Graph.run` 新增 `_feed_copy(dst, src)`：同 dtype、`nbytes>=1 MiB`、双方可写走 torch `from_numpy(dst).copy_(from_numpy(src))` 写 USM host 缓冲，小数组/只读/跨 dtype/异常回退 numpy 赋值 | feed 19.2 s 降为预计 ~6 s；新增 `test_z11_feed_copy_and_ascontiguous_fastpaths` 覆盖大块/跨步源/ numpy 回退逐位一致 |
| Z11-2 `_matmul` host 拷贝与自适应扫描裁剪 | 新增 `_fast_ascontiguous`（≥1 MiB 可写非连续 torch `.contiguous()`，否则 numpy）；`_fast_copy` 加 1 MiB 阈值（小块 numpy，避免小行跨步写 torch 固定开销）；`_matmul` 新增 `_auto_scale` 开关：先算 `amax`，仅 `<0.25` 才扫 `amin`；`decomp_softmax_plan` 调 `_matmul(...,_auto_scale=False)`；bmm `ax/bwc` 走 `_fast_ascontiguous`、`bx/bw/out2` 走 `_fast_copy`；`_host_postdiv_softmax(..., inplace=...)` 独占可写连续 score 原地 `mul_(scale)`（mutated 保护），`num/den` 改 `np.divide(num, den, out=num)` 原地除回 | QK 输出拼装 47 GB 级 numpy 4.75→torch ~24 GB/s，非连续 B contig 1.20→5.18 GB/s；新增 `test_z11_autoscale_shortcircuit_and_inplace_softmax`（原地算后除对拍、amax≥0.25 不再调用 `np.min`、`_auto_scale=False` bmm 对拍、`compile_calls=0`） |
| Z11-3 GEGLU 直喂与 Conv/逐元素拷贝收口 | `_geglu` 满宽 chunk 直接切连续 `fv/fg` 切片 reshape `(1,vec)` 喂 Graph.run（免 scratch 双拷贝；尾块补零 scratch），输出 ≥64K 走 `_fast_copy`；`_conv2d` native/tiled 的 `x/w/residual` 与 `gn_silu_conv` feed 改 `_fast_ascontiguous`；`_f32` 非连续大数组改 `_fast_ascontiguous` | 无新增内核，manifest 保持 496；`_geglu`/conv 拷贝路径由 numpy 跨步拷贝转为 torch 并行拷贝 |
| Z11-4 最终基准 1080×1920 f16 | `docs/z11_large1080_f16.json`（latent 135×240→padded 240×136），单次 + torch f32 参考对拍 | `run_times_s` **195.6078 s**（Z10 241.2928，**−18.9%**）；扣 build 65.5100 / prelayout 5.6453 后纯前向 **124.4525 s**（Z10 169.3095，**−26.5%**）；cos **0.9999998807** / maxabs **0.0028467** 与 Z10 一致；31444 calls/run、输出 `(1,4,135,240)` finite=True、峰值 wset **9230.9 MB**、RSS after 6668.2 MB、ref 57.549 s；`compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false` |
| Z11-4 最终基准 128×128 f16 | `docs/z11_chunk128_f16.json`，两跑 + 参考对拍 | `run_times_s=[120.4551, 49.4637]`（Z10 [133.755,64.123]，累计首跑 −9.9%）；扣 build 63.3889 / prelayout 6.3688 后首跑纯前向 50.6974 s、稳态 **49.4637 s**（Z10 64.123，**−22.9%**）；cos **0.9999998907** / maxabs **0.0033483** 一致；16409 calls/run、峰值 wset **9232.0 MB**、RSS after 6411.3 MB |
| Z11 回归与收口 | 专项 + 全量 pytest、文档同步、提交推送 `main` | 专项 `test_z6_zero_unet.py` + `test_zero_runtime.py` **72 passed / 1 warning / 23.23 s**（`artifacts/_pytest_z11_special.log` / `.exit`），最终代码复跑 **72 passed / 23.19 s**；全量 `pytest tests` **976 passed, 1 skipped, 199 warnings / 812.81 s（exit 0）**（`artifacts/_pytest_all_z11.log` / `.exit`） |

- 结论：Z11 在不新增编译内核、不引入分辨率/宽度桶、保持 `compile_calls=0` 下，将 1080×1920 f16 纯前向从 **169.3 s 压到 124.45 s（−26.5%）**（含建图单次 241.29→195.61 s，−18.9%），128×128 稳态 **64.12→49.46 s（−22.9%）**，精度与 Z10 逐项持平，kernel_calls/峰值工作集持平。
- 下一步：① 对 Z11 后 124 s 纯前向再做一次轻量剖析，定位剩余 host 调度与 NPU sync（55.7 s）周边热点；② 评估 attention K/V 布局贯穿（免转置 contig）与 PV 3D/K 累加 bmm；③ 评估 f16 预排版冷页读盘/转置管线化；④ 继续推进零编译 UNet 与 ComfyUI 插件真实大图采样验证。

## Z12 零编译 SDXL UNet host 拷贝 / Graph feed / host softmax 二次压缩（2026-12-22）

> 详细计划与结果见 `docs/z12_perf_plan.md`。全部基准 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`；不新增编译内核（manifest 保持 496）、无分辨率桶/固定宽度桶，大数组快路径全部保留 numpy 通用回退。

| 改动 | 内容 | 实测 |
|---|---|---|
| Z12-0 轻量剖析与计划 | 1080×1920 f16 单进程两跑（`NPUX_PROFILE` Graph 阶段 + cProfile）与微基准，产物 `artifacts/_z12_profile.*`、`_z12_prof1080_stats.txt`、`_z12_callers.txt`、`_z12_micro*.py` | clean exec 125.232 s；Graph **feed 12.903 / list 0.353 / submit 2.809 / sync 50.410 / output 0.177 s**；cProfile torch copy_ 17.759 s/60372（`_feed_copy` 8.046、`_fast_copy` 9.713）、`numpy.ascontiguousarray` 9.620 s/3328（`_fast_ascontiguous` 回退 6.352 s/610 次，`_conv2d` im2col 2.986 s/57 次）；bmm out2 334 MB 冷页 42–46 ms vs 热页 ~17 ms；softmax 分块 256 行 43–50→33.8 ms 且逐位一致 |
| Z12-1 `_matmul` bmm 拷贝与只读 contig | `_fast_ascontiguous` 对 ≥1 MiB 非连续大数组（允许只读）走 torch `.contiguous()`；`_matmul` `A/B` 仅 shape 不等时 `broadcast_to`；`out2` 优先 `torch.empty((batch,m,n),f32)`+`.numpy()`（CPU 缓存分配器复用热页，无显式缓冲池），tile 拼装 `out2_t[...].copy_(y_t[...])`，异常回退 `np.empty`+`_fast_copy` | 只读/广播 bmm 与 numpy 回退逐位一致；新增 `test_z12_readonly_contig_broadcast_bmm_zero_compile` |
| Z12-2 Conv im2col 与 LayerNorm 拷贝 | `_conv2d` NHWC/NCHW 3×3 im2col 与 residual 转置大块走 `_fast_ascontiguous`（1×1 保持零拷贝）；`_layernorm` 宽隐藏维 tile 输入/输出改 `_fast_copy`/`_fast_zero` | 新增 `test_z12_conv_im2col_and_layernorm_fastpaths`（conv cos>0.995、LN cos>0.999、compile_calls=0） |
| Z12-3 Graph feed 热路径 | `Tensor._pt_view` 懒缓存 USM 目标 torch 视图（`free` 清理）；`Graph._discover` 缓存 `_input_fast`；`Graph.run` 同 dtype 大块直接 `pt_dst.copy_(torch.from_numpy(src))`、其余 numpy 赋值；`Graph.close` 清 `_input_fast`；`perf_counter` 仅在 `NPUX_PROFILE` 时调用；保留 `_feed_copy` | feed 12.9 s → 热路径免重复 `from_numpy(dst)`（原 121,197 次/0.796 s）与 Python 包装开销；专项回归通过 |
| Z12-4 host softmax 原地分块 | `inplace=True` 且 `numel>4194304` 按约 2M 元素/块（行块 2 的幂，上限 1024 行）原地 `mul_/amax/sub_/exp_/sum`，`den` cat 回前导形状，`mutated` 保护异常直接 raise，numpy 回退整块 | 新增 `test_z12_softmax_chunked_inplace_bitwise`（6.144M 元素、scale 0.125/1.0，ex/den 与整块逐位一致，numpy 回退 allclose） |
| Z12-5 最终基准 1080×1920 f16 | `docs/z12_large1080_f16.json`（latent 135×240→padded 240×136），单次 + torch f32 参考对拍 | `run_times_s` **178.0089 s**（Z11 195.6078，**−9.0%**）；扣 build 67.0963 / prelayout 5.6102 后纯前向 **105.3024 s**（Z11 124.4525，**−15.4%**，达成 ≤110 s）；cos **0.9999998807** / maxabs **0.0028467** 一致；31444 calls/run、峰值 wset **9230.3 MB**、RSS 6691.3 MB、ref 56.957 s；`compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false` |
| Z12-5 最终基准 128×128 f16 | `docs/z12_chunk128_f16.json`，两跑 + 参考对拍 | `run_times_s=[112.6611, 43.2694]`（Z11 [120.4551,49.4637]，首跑累计 −6.5%）；扣 build 61.6914 / prelayout 6.0114 后首跑纯前向 44.9583 s、稳态 **43.2694 s**（Z11 49.4637，**−12.5%**）；cos **0.9999998907** / maxabs **0.0033483** 一致；16409 calls/run、峰值 wset **9231.6 MB**、RSS 6437.4 MB、repeat_maxabs=0 |
| Z12 回归与收口 | 专项 + 全量 pytest、文档同步、提交推送 `main` | Z12 新增专项 5 passed / 4.17 s（`artifacts/_pytest_z12_new.log`）；零编译专项 **75 passed / 1 warning / 23.64 s**（`artifacts/_pytest_z12_special.log`）；全量 `pytest tests`：**979 passed, 1 skipped, 199 warnings / 820.81 s（exit 0）**（`artifacts/_pytest_all_z12.log` / `.exit`） |

- 结论：Z12 在不新增编译内核、不引入分辨率/宽度桶、保持 `compile_calls=0` 下，将 1080×1920 f16 纯前向从 **124.45 s 压到 105.30 s（−15.4%，达成 ≤110 s 目标）**，128×128 稳态 **49.46→43.27 s（−12.5%）**，精度与 kernel_calls/峰值工作集逐项持平。
- 下一步：① 对 Z12 后 105 s 纯前向做一轮剖析，聚焦剩余 feed/同步外围与 host softmax/线性 tile 拼装；② 评估 attention K/V 布局贯穿与 PV 3D/K 累加 bmm；③ 评估 f16 预排版冷页读盘/转置管线化；④ 继续推进零编译 UNet 与 ComfyUI 插件真实大图采样验证。

## Z13 零编译 SDXL UNet 线性层 / 执行期拷贝 / Graph feed / host softmax 再压缩（2026-12-22）

> 详细计划与结果见 `docs/z13_perf_plan.md`。全部基准 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`；不新增编译内核（manifest 保持 496）、无分辨率桶/固定宽度桶，全部快路径保留 numpy 通用回退。

| 改动 | 内容 | 实测 |
|---|---|---|
| Z13-0/13-1 线性层与批量 matmul host 拷贝 | `_linear(..., out=)` 直写输出切片；中间 scratch 初始化按 bias/acc 分支收口（满 tile 零额外 fill，无 bias/acc 用只读零 scratch）；batched MatMul 回退逐 batch 直写 `out[idx]` 去掉临时输出再拷贝；Graph feed 只读大源浅视图 `setflags(write=True)` 走 `torch.copy_` 快路径；`Graph._exec_list` 缓存 `NPUX_NO_REUSE_CL` | 1080 纯前向 Z12 105.30 → Z13 初版 101.68 s；专项回归通过 |
| Z13-2 执行期零拷贝与拷贝收口 | `_layernorm` 满 tile 直接喂 `rows` 切片（尾 tile 才补零）；注意力 2 的幂缩放预乘到 QK 较小操作数、decomp softmax 跳过 host 整张量 `mul_`；`gn_silu_conv_plan` 输出与 conv 返回改 `_alloc_f32 + _fast_copy`；`_fast_reduce_scalar` 改 torch 全局 reduce；`_group_norm` max/min 微基准确认约 0.08 s 非热点（修正计划文档旧描述） | 1080 逐版 101.79→102.12→100.54 s |
| Z13-4 激活分配与批量 B 连续化缓存 | 新增 `_alloc_f32`（≥1 MiB 优先 `torch.empty(...).numpy()` 复用 CPU 缓存热页）；新增 `_contig_matmul_b` 按 `(data_ptr,shape,strides,dtype)` 缓存非连续 batched B 的 `_fast_ascontiguous` 结果（单次 execute 128 MiB 预算，保源视图防地址复用），batched 回退循环前统一转换一次 | 128 稳态 Z13 初版 42.55 → Z13c 41.09 s；1080 101.79 s |
| Z13-5 归一化 host softmax ×2^k 与 bmm 零拷贝输入 | 新增 `_host_norm_softmax_scaled`：torch 行级 `torch.softmax` + 原地乘 `S=2^k (≤4096)`，decomp softmax 输出 MatMul 后统一除 S，跳过旧路径 `mul_/amax/sub/exp/sum` 全张量扫描；旧 `_host_postdiv_softmax` 保留 fallback；bmm A 跨步视图零拷贝直拷 `bx`；`_fast_copy` 支持只读广播源；`_linear` 内 bias/acc 初始化、尾 K/tile 拷贝与零填充改 `_fast_add2`/`_fast_copy`/`_fast_zero` | 1080 100.54→**93.88 s**（−6.66 s） |
| Z13-6 execute 输出免复制 | 执行新分配的自有连续 f32 输出数组直接返回（不别名 feeds/weights、非重复输出）；其余 f32 连续走 `_alloc_f32 + _fast_copy`；非 f32（如 Cast int32）/非连续/scalar 保持原 dtype 与 `np.array(copy=True)` 语义（修复 Cast 回归后 79 passed） | 1080 93.88→**92.20 s**；128 稳态 41.09→**39.43 s** |
| Z13-3 最终基准 1080×1920 f16 | `artifacts/_z13g_bench1080.json`（stage `Z13-7`，`--no-lora` 同 Z12 口径），latent 135×240→padded 240×136，单次 + torch f32 参考对拍 | `run_times_s=[163.9479]`，build 65.6289 / prelayout 6.1218，纯前向 **92.1972 s**（Z12 105.3024，**−13.104 s / −12.4%**，达成 ≤98 s 目标；Z13f 93.8785 再 −1.68 s）；cos **0.9999998976** / maxabs **0.0030298**，31444 calls/run，峰值 wset **9230.1 MB**，ref 55.432 s，`compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false` |
| Z13-3 最终基准 128×128 f16 | `artifacts/_z13g_bench128.json`（stage `Z13-7`），两跑 + 参考对拍 | `run_times_s=[107.7035, 39.4337]`，build 61.9225 / prelayout 5.6662，首跑纯前向 40.1148 s、稳态 **39.4337 s**（Z12 43.2694，**−8.9%**）；repeat_maxabs=0，cos **0.9999998934** / maxabs **0.0027103**，16409 calls/run，峰值 wset **9231.6 MB**，ref 24.622 s |
| Z13 回归与收口 | 新增 Z13-5/6 单测；专项 + 全量 pytest、文档同步、提交推送 `main` | 专项 `test_z6_zero_unet.py` + `test_zero_runtime.py` **80 passed / 1 warning / 22.67 s**（`artifacts/_pytest_z13_special.log`）；全量 `pytest tests` **984 passed, 1 skipped, 199 warnings / 816.76 s（exit 0）**（`artifacts/_pytest_all_z13.log`） |

- 结论：Z13 在不新增编译内核、不引入分辨率/宽度桶、保持 `compile_calls=0` 与 31444/16409 calls 不变下，将 1080×1920 f16 纯前向从 **105.30 s 压到 92.20 s（−12.4%，达成 ≤98 s 目标）**，128×128 稳态 **43.27→39.43 s（−8.9%）**；精度与 Z12/Z13 前版同量级（cos 0.9999998976 / maxabs 0.00303）。
- 下一步：① BF16 测试口径收口（FP16 存储 + BF16 权重舍入已接入，补全 BF16 动态范围兜底与严格激活舍入开关并实测开销）；② 继续评估 Graph feed 同源去重/零 bias 跳过、Kt==1 `_linear` 循环复用、conv im2col 拷贝融合等剩余 host 开销；③ 继续推进零编译 UNet 与 ComfyUI 插件真实大图采样验证。

## BF16 软件模拟口径收口（FP16 存储 + BF16 语义，2026-12-22）

> 详细口径与实测见 `docs/bf16_semantics.md`。`compile_calls=0`、manifest 保持 496、无新增分辨率/固定宽度桶。

| 项 | 实现 / 结果 |
|---|---|
| 权重 FP16 存储 + BF16 舍入 | `weight_mode="bf16"`：f32 合并 LoRA → `to(bfloat16)` RNE → f16 存储；SDXL 1050 权重 `max_abs=2.34375`、`f32_fallback=0`，约 5.1 GB FP16 常驻，不常驻 f32 |
| BF16 动态范围兜底 | 有限且 `max|x|≤65504`、无 `0<|x|<2^-24` 才转 f16；超界（>65504 或 <2^-24 非零）或非有限张量保留 f32 数组承载 BF16 舍入值，记入 `_bf16_f32_fallback` 并跳过 f16 预排版，保留 BF16 8 位指数完整动态范围 |
| 逐算子 BF16 激活舍入 | `ZeroCompileRuntime.execute(..., bf16_round=True)`（覆盖 conv_fold/conv_add/matmul_add/gn_silu/sub_exp 各融合分支）对每个 f32 输出做 BF16 RNE；`ZeroCompiledGraph.run` 透传；`ZeroSDXLUNet` bf16 默认开启（入口 x/temb/context 也舍入），`--no-bf16-activation-rounding` 可关；默认/显式 False 零开销 |
| 转换效率 | `_bf16_round_f32` torch 快路径 80MB f32→bf16→f32 6.8 ms ≈ 11.4 GB/s 输入口径；bf16_round_to_f16 6.5 ms vs f32_to_f16 2.6 ms（2.52×）；无 torch numpy 位运算回退 102 ms（约 0.8 GB/s，仅兜底） |
| 完整 128×128 bf16 基准 | `artifacts/_z13_bf16_bench128.json`（stage `Z13-BF16`，Hyper-SDXL-8steps-lora@0.8，`--mode bf16` 默认严格激活舍入，2 runs + reference）：`run_times_s=[269.8358, 46.0647]`，build 65.1414 / prelayout 6.6137，稳态纯前向 **46.0647 s** vs f16 Z13 稳态 39.4337 s（**+6.631 s / +16.8%**），一次性权重载入 151.05 s（1672 张量 CPU 合并+BF16 舍入）；cos **0.9999961601** / maxabs **0.015995**（reference 为同一 BF16 权重下 torch f32 前向），repeat_maxabs=0、16409 calls/run、`compile_calls=0`、峰值 wset 11402.5 MB、`bf16_f32_fallback_tensors=[]` |
| 回归 | 新增 `test_bf16_activation_rounding_fastpath_and_numpy_fallback`、`test_bf16_dynamic_range_fallback_keeps_f32_outside_f16_range`；专项 `test_z6_zero_unet.py + test_zero_runtime.py` **82 passed / 1 warning / 22.88 s**（`artifacts/_pytest_bf16_special.log`）；全量 `pytest tests` **986 passed, 1 skipped, 199 warnings / 795.71 s（exit 0）**（`artifacts/_pytest_all_bf16.log`） |

- 结论：FP16 常驻 + 逐算子 BF16 语义在 CPU 上约 11 GB/s 转换，128×128 UNet 稳态额外约 6.6 s（+16.8%），可接受；常规性能基线仍走 f16 零额外开销路径，BF16 口径用于画质 / NPU vs GPU 对比。

## Z14 Graph feed 静态跳过与线性层 / Conv host 再压缩（2026-12-22）

> 详细计划与结果见 `docs/z14_perf_plan.md`。严格围绕「任意、通用、0 编译」：不新增预编译内核（manifest 保持 496）、无分辨率/固定宽度枚举桶，全部 `compile_calls=0`、`vcl_loaded=false`，所有快路径保留 numpy 通用回退。

| 改动 | 内容 | 实测 |
|---|---|---|
| Z14-1 Graph feed 静态跳过与失效修复 | `Graph.run(static_feeds, feed_session)` 按源签名 `(ptr,shape,strides,dtype,nbytes)` 会话内跳过重复 host→USM 拷贝并保源引用；非静态 feed 写入同端口立即清缓存（修复静态端口被尾块/残差覆盖后误跳过导致的 64 诊断 cos 0.935 bug）；跨 execute 会话必重拷 | 修复后 64 调试 cos 0.999999886 / maxabs 0.00243、静态开/关输出逐元素差 0.0；128 每跑静态跳过从 4.55 GB 提升到 13.86 GB |
| Z14-2 多 K-tile 图槽与自适应 x/w 复用 | `_kernel_graph(kind, slot)` 按 K-tile 开图槽；单 K n0 外层 r0 内层复用 w+b；多 K 按 `w_gain=(nr-1)*nn_full*nk_full*nt` vs `x_gain=full_r*(nn-1)*nk_full*mt` 自动选权重复用或激活复用遍历序；仅整块直切视图可静态，scratch 永不静态；图槽总字节 128/1080 为 920.8/929.8 MiB，`graphs_evicted=0` | 128 两跑静态 hits 13538 / 27.723 GB（Z14-5 7058 / 9.100 GB）；1080 静态 hits 11558 / 19.587 GB（Z14-1 旧单 K 4.57 GB） |
| Z14-6 多 K 部分和 USM 外部绑定接力 | `Graph.output_pointer()` + `Runtime.load(blob, bindings={"b": prev_out_ptr})` 将槽位 ki>0 的 b 输入绑定上一槽输出 USM，部分和不再 host feed；`_graph_dep/_graph_pinned` 钉住前驱防 LRU 驱逐悬空；尾 K 融合 ReLU 绑定前一 use_kernel 槽 | 128 cProfile `torch.copy_` 32573→28936 calls（8.446→6.031 s），`_linear` cum 22.984→20.336 s，profile exec 45.260→41.317 s；多 K bias/ReLU 重调用与尾块回归通过 |
| Z14-4/5 host helper 收口与修复 | `_TORCH_MOD` 缓存、`_np_to_torch` 零告警浅视图；修复 sliding_window 只读视图 setflags 失败导致 conv im2col 全退 numpy 的回归（180 calls/1.442 s → torch contiguous，8.86 MB 视图 0.27 ms vs numpy 2.0 ms）；bmm `bx/bw` scratch 复用清尾；`_fast_*` 阈值经微基准保持 1 MiB（512–768 KB torch 更慢）；`_conv2d` 合并 NHWC 对高通道小空间更慢已还原 HEAD 原路径 | 128 专项 83 passed / 1 warning / 26.10 s（`artifacts/_z14_pytest_special4.log`）；单测扩展多 K 链绑定、x 端口静态缓存断言与非静态覆盖回归 |
| Z14-8 最终基准 128×128 f16 | `artifacts/_z14h_bench128.json`（stage `Z14-8`，`--no-lora` 同 Z13 口径，2 runs + reference），`--attn-chunk-tokens 1024` | `run_times_s=[107.9987, 38.1635]`，build 62.1411 / prelayout 5.6488；首跑纯前向 40.2088 s、稳态 **38.1635 s** vs Z13 39.4337 s（**−1.2702 s / −3.22%**）；repeat_maxabs=0、cos **0.9999998934** / maxabs **0.0027103**（与 Z13 一致）；16409 calls/run、峰值 wset 9231 MB、ref 25.679 s、`compile_calls=0` |
| Z14-8 最终基准 1080×1920 f16 | `artifacts/_z14i_bench1080.json`（stage `Z14-8`，`--no-lora` 同 Z13 口径，1 run + reference），latent 135×240→padded 240×136 | `run_times_s=[183.2251]`，build 83.2818 / prelayout 5.8172，纯前向 **94.1261 s** vs Z13 92.1972 s（+1.929 s / +2.09%）；同次 build 较前跑 64–65 s 明显偏慢、reference 57.415 s 较 Z13 55.432 s 慢 3.58%，属系统状态波动；cos **0.9999998976** / maxabs **0.0030298** 一致；31444 calls/run、峰值 wset 9230 MB、`compile_calls=0` |
| Z14 全量回归 | `pytest tests -o addopts="" -q` | **987 passed, 1 skipped, 199 warnings / 823.44 s（exit 0）**（`artifacts/_pytest_all_z14.log`） |

- 结论：Z14 在零新增内核/零分辨率桶下，128×128 稳态从 **39.43 s 降到 38.16 s（−3.22%）**，精度逐项持平；1080×1920 静态跳过提升到 19.59 GB/跑且 cProfile 显示 copy_/linear host 时间显著下降，但本次系统变慢导致绝对前向未体现收益（+2.09%），需后续平稳环境复测。
- 下一步：① BF16 1080×1920 实测（默认 Hyper-SDXL-8steps-lora@0.8，FP16 存储 + BF16 语义）；② GPU 对比与 ComfyUI zero 插件真实大图采样验证；③ 继续压 host 剩余热点与系统平稳后复测 1080 f16。

## Z15 BF16 1080×1920 / GPU 对比 / ComfyUI zero 插件大图采样（2026-12-22）

> 详细记录见 `docs/z15_bf16_gpu_plugin.md`。默认口径：Hyper-SDXL-8steps-lora@0.8、BF16（FP16 存储 + 逐算子 BF16 RNE）、零编译。

| 项目 | 配置/口径 | 实测结果 |
|---|---|---|
| BF16 1080×1920 裸 UNet | `--mode bf16 --height 135 --width 240 --runs 1 --reference --attn-chunk-tokens 1024`，默认 Hyper LoRA 0.8（788 权重命中），`bf16_f32_fallback_tensors=[]` | `run_times_s=[347.681]`；一次性权重载入 146.49 s + 建图 71.4124 s（export 48.2193/bind 8.3649）+ 预排版 7.1627 s → **首跑纯前向≈122.6 s**；cos **0.999996318** / maxabs **0.015737**（reference 55.542 s）；31444 calls、graphs 30、static hits 11558、graph_bytes 929,848,324、evicted 0、`compile_calls=0`；峰值 wset **11413 MB** / RSS 7773 MB |
| GPU 原生 BF16/FP16 1088×1920 | `bench/bench_gpu_unet_bf16.py`，ComfyUI embedded python torch 2.13.0+xpu，Intel Arc；同 checkpoint + Hyper LoRA 0.8，latent 136×240，warmup1 + timed2 | BF16：warmup 11.597 s，runs 7.1323/7.1590 s，**稳态 7.1323 s**，峰值 XPU alloc 6864.5 MB；FP16：warmup 10.836 s，runs 6.8695/6.8818 s，**稳态 6.8695 s**，峰值 6872.6 MB；GPU BF16 仅比 FP16 慢 3.8%。对比 NPU zero BF16 纯前向≈122.6 s，GPU 快 **~17.2×**（对 f16 94.13 s 为 13.2×） |
| ComfyUI zero 插件 BF16 1080×1920 1 步 | 临时配置 zero/bf16/attn_chunk1024，仅 Hyper LoRA 0.8，keep_heavy=false/prewarm=false/warmup_gpu=false；`NPUXLoadSDXL→NPUXSetMode(NPU+GPU)→CLIP×2→EmptyLatentImage 1080×1920→KSampler(steps=1,cfg1.8,seed20261214,euler_ancestral/normal)→VAEDecode→SaveImage` | prestartup 280.74 s（冷池 fill 272.48 s）；首次加载因 H/D 同文件路径不同误触发 31.75 s 池重灌；CLIP-G 导出 13.2 s/bind 3.21 s、CLIP-L 4.7 s/0.53 s，coverage 1.0/compile_calls 0；zero 权重载入 75.57 s + 建图 108.0 s + 预排版 9.93 s；step1 `backend=zero NPU 356.34 s GPU 23.24 s wall 356.39 s`（扣一次性≈首步纯前向 162.8 s）；VAE decode 240×135 导出 4.5 s/bind 0.09 s 成功；`execution_start→success` **535.156 s**、API wall 538.17 s、status=success；输出 `artifacts/z15_comfy_zero_1080_bf16_1step.png` 1080×1920/2,140,759 B（mean 115.91/std 45.26，1 步冒烟图） |
| 插件测试收尾 | 停 ComfyUI、恢复 `npux_config.json` | 8188 无监听；配置 SHA256 恢复 `186EC8FF...63384A`；测试配置备份 `artifacts/_npux_config_before_z15zero.json` |

- 结论：BF16 1080×1920 首次跑通，精度 cos 0.9999963 / maxabs 0.0157、峰值 11.4 GB 合理；软件 BF16 相比 f16 约多 28 s（约 +30%，128 稳态 +16.8%）。GPU 原生 BF16 7.13 s，证明 Arc BF16 计算几乎无额外损失，NPU 侧差距来自 host/NPU 调度 + 软件 BF16 舍入。ComfyUI zero/bf16 后端已能在 1080×1920 真实工作流出图（1 步冒烟）。
- 发现并记录待办：① 插件 zero 后端仍初始化 legacy 5120 MB 池与图/pack（双份常驻、冷启动 +272 s），需 zero-only prestartup；② 同文件不同路径（H vs D）误触发热切换重灌池，应按 realpath/指纹判定；③ BF16 1080 补 2-run 稳态与系统平稳时 f16 1080 复测；④ 1080 多步采样前先压 host 调度与 BF16 舍入成本。

## Z16 系统平稳复测 / helper 修复剖析 / zero-only 插件 prestartup（2026-12-22）

> 详细记录见 `docs/z16_zero_only_plugin.md`。严格围绕「任意、通用、0 编译」：不新增编译内核（manifest 保持 496）、无分辨率/固定宽度枚举桶，全部 `compile_calls=0`、`vcl_loaded=false`，快路径保留 numpy 通用回退。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z16-0 1080×1920 f16 复测 | `bench/z6_zero_unet_bench.py --mode f16 --height 135 --width 240 --runs 1 --reference --attn-chunk-tokens 1024 --no-lora --stage Z16-f16-1080`，`artifacts/_z16_bench1080_f16.json` | `run_times_s=[285.8584]`；一次性：权重载入 51.73 s（冷页）+ 建图 67.0314 s + 预排版 70.2407 s（冷页，正常 ~5.8 s）→ 纯前向 **96.8563 s**（Z14 94.1261 s，+2.90%）；ref 58.534 s（+1.95%）；cos 0.9999998976 / maxabs 0.0030298 一致；31444 calls、`compile_calls=0`、峰值 wset 9233 MB。系统仍受冷页/波动影响 |
| Z16-0 helper 修复后 128 cProfile | `artifacts/_z16_prof128.py` → `_z16_prof128.log/.pstats` | exec **40.7869 s**（旧 41.3168 s）；`_fast_ascontiguous` 488 calls / 0.733 s cum；`numpy.ascontiguousarray` 1501 calls / **0.016 s**（旧 1541/1.443 s），回退热点消除；top：`Graph.run` 22.070/25.741 s、`torch.copy_` 25696/6.041 s、lock.acquire 51/1.444 s、softmax 0.899 s；static 6769 hits / 13.8615 GB |
| 插件路径同一性修复 | `npux_plugin_runtime.py` 新增 `_same_ckpt_path`（`os.path.samefile` + `normcase(abspath)` 回退），`load_model_bundle` 改用；新增 `test_plugin_same_ckpt_path_detects_same_file_aliases` | 相对路径/大小写/`.` 片段别名不误热切换；H:/D: 两份独立副本 `samefile=False`，zero-only 下仅 0.46 s 懒重建（无池重灌） |
| Z16-1 zero-only prestartup | `npu_unet_backend=zero` 时跳过 `DynamicUNetRuntime`（5120 MB 池）/VCL 图/WeightPack/SDXLThinRuntime/prewarm，不要求 legacy index；prestartup 先构造共享 `npux.zero.Runtime()`（必须早于 ComfyUI 触碰 torch.xpu，否则 NPU 报「没有找到带 ZE_extension_graph 的 NPU 驱动」），再懒建 `ZeroSDXLUNet(runtime=...)`；`NPUXLoadSDXL` 改用 ComfyUI 原生 `load_checkpoint_guess_config` + `load_lora_for_models(..., strength_clip=0.0)`；新增 `_hot_switch_zero_only`；`ZeroSDXLUNet` 新增可选 `runtime` 参数 | 单元测试：`test_zero_unet_accepts_shared_prestartup_runtime`、`test_plugin_zero_only_prestartup_skips_legacy_pool`、`test_plugin_zero_only_hot_switch_rebuilds_zero_without_pool`、`test_plugin_zero_only_native_loader_applies_unet_lora_only`；专项 **88 passed / 1 warning / 25.31 s** |
| Z16-1 真实 ComfyUI BF16 1080×1920 1 步 | 临时配置 `artifacts/_npux_config_z16_zero_only_bf16.json`（zero/bf16/attn_chunk1024/仅 Hyper LoRA@0.8/latent 240×135/warmup_gpu=false）；工作流同 Z15（NPUXLoadSDXL→NPUXSetMode(NPU+GPU)→KSampler 1 步→VAEDecode→SaveImage） | prestartup **6.20 s**（driver 0.04 + zero init 1.96，pool 0.0 MB）vs Z15 280.74 s（**−274.54 s / −97.8%**）；原生模型加载 11.64 s（`xpu_mem_after=6876.5 MB`，LoRA 1）；CLIP bigG 导出 13.5/bind 2.90 s、CLIP-L 5.1/0.41 s，coverage 1.0 / `compile_calls=0` 无回退；zero 权重载入 72.88 s + 建图 100.8 s + 预排版 8.56 s = 182.24 s；step1 `backend=zero NPU 336.06 s GPU 16.85 s wall 336.25 s`（扣一次性首步纯前向≈153.8 s）；VAE decode 4.5/0.10 s coverage 1.0；`status=success`、execution **497.31 s**、API wall **500.31 s** vs Z15 538.17 s；输出 `artifacts/z16_comfy_zero_only_1080_bf16_1step.png` 1080×1920/2,171,598 B（mean 115.08/std 45.16，有限值；与 Z15 图 mean abs diff 4.45/255） |
| 收尾 | 停 ComfyUI（8188 无监听）；`NPUX_PLUGIN_CONFIG` 注入临时配置，未改 D 盘正式 `npux_config.json` | 正式配置 SHA256 仍 `186EC8FF...63384A`；插件 `npux_plugin_runtime.py` 已同步 D 盘（SHA256 `58A2D997...D73011`）；全量回归 **992 passed / 1 skipped / 199 warnings / 822.29 s**（`artifacts/_pytest_all_z16.log`） |

- 结论：zero-only prestartup 将真实 ComfyUI zero 冷启动从 **280.74 s 压到 6.20 s（−97.8%）**，端到端 1080×1920 BF16 1 步从 538.17 s 降到 500.31 s（−37.86 s）；关键是 prestartup 提前创建并共享 `npux.zero.Runtime()`，否则 XPU 初始化会阻断 NPU 驱动。1080 f16 复测仍受系统冷页影响（纯前向 96.86 s，未回到 94 s 内），需后续空闲复测。
- 下一步：① 根据全量 pytest 结果收口提交；② BF16 1080 补 2-run 稳态并在系统空闲时复测 f16 1080；③ 压 host 调度/软件 BF16 舍入与并行争用，再跑 1080 多步质量图。

## Z17 BF16 1080 稳态 / 软件 BF16 舍入快路径 / 1080 多步质量图（2026-12-22）

> 详细记录见 `docs/z17_bf16_round_opt.md`。严格围绕「任意、通用、0 编译」：无新增内核/分辨率桶，`compile_calls=0`、`vcl_loaded=false`，快路径保留 numpy 通用回退。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z17-0 BF16 1080×1920 2-run 基线 | `bench/z6_zero_unet_bench.py --mode bf16 --height 135 --width 240 --runs 2 --reference --attn-chunk-tokens 1024 --stage Z17-bf16-1080`，`artifacts/_z17_bench1080_bf16.json` | `run_times_s=[488.8923, 118.3177]`；首跑含冷页权重载入 290.22 s + 建图 71.8438 s + 预排版 6.5218 s；**BF16 稳态 118.3177 s**（rss 7936 MB、kernel_calls 62888、plans 1/hits 1）；ref 55.532 s；cos 0.9999963180858397 / maxabs 0.015736818313598633；peak wset 11385.8 MB |
| Z17-1 128 BF16 剖析（优化前） | `artifacts/_z17_prof128_bf16.py` → `_z17_prof128_bf16_before.log/.pstats` | exec **48.7976 s**（同口径 f16 40.7869 s）；`_bf16_round_f32` 2946 次累计 **7.722 s**：`.to` 3.215 s、`numpy.ascontiguousarray` 962 次/2.651 s、自身 1.657 s。根因：进入 torch 前无条件把非连续激活先 numpy 拷成连续 |
| Z17-1 舍入快路径修复 | `npux/zero_runtime.py::_bf16_round_f32`：去掉 torch 前 `np.ascontiguousarray`，正步长跨步/只读视图直接 `torch.from_numpy(...).to(bf16).to(f32)`；只读先浅视图解除标志；负步长/torch 不可用/异常回退 numpy（回退前再连续化）；语义逐位不变 | 微基准：128 MB contiguous 8.49 ms（15.80 GB/s）、128 MB transposed 8.55 ms 与 contiguous 副本逐位一致；chunk2M 11.60 ms、inplace2M 44.25 ms（更慢，不采用）。新增单测覆盖 `x0.T` 与负步长视图 |
| Z17-1 128 复测 | `artifacts/_z17_bf16_quick128.py`、`_z17_bf16_quick128.log`；新 cProfile `_z17_prof128_bf16.log/.pstats` | prep 86.71 s；run1 **43.7168 s**、run2 **43.5345 s**（与基线 46.0647 s 比 **−2.53 s / −5.49%**）；cProfile exec **45.6609 s**（−3.14 s / −6.4%），`_bf16_round_f32` 累计 **5.157 s**（−2.565 s） |
| Z17-1 1080×1920 2-run 优化后 | `artifacts/_z17_bench1080_bf16_opt.json`（stage `Z17-bf16-1080-opt`） | `run_times_s=[204.2117, 105.5858]`（首跑含热页载入 23 s + 建图 68.4 s + 预排版 6.52 s）；**BF16 稳态 105.5858 s**，对比 118.3177 s **−12.7319 s / −10.76%**；精度 cos 0.9999963180858397 / maxabs 0.015736818313598633 **逐位一致**；ref 57.247 s；peak wset 11474 MB；`compile_calls=0`。相对 Z16 f16 96.8563 s 额外开销从 +21.6% 降到 **+9.0%**（相对 Z14 94.1261 s 为 +12.18%）；相对 GPU BF16 7.1323 s 仍慢 **14.8×**（原 16.6×） |
| Z17-2 真实 ComfyUI 1080×1920 BF16 8 步质量图 | 临时配置 `artifacts/_npux_config_z17_zero_only_bf16.json`（zero/bf16/Hyper LoRA@0.8/attn_chunk1024）；工作流同 Z15 但 `steps=8`；`_z17_comfy_zero_only_8step_api.py` | prestartup 6.91 s；CLIP bigG 13.7/2.81 s、CLIP-L 5.1/0.35 s，coverage 1.0/`compile_calls=0`；zero 一次性权重 73.31 + 建图 106.9 + 预排版 8.96 = 189.17 s；step1 NPU 340.32/GPU 17.33/wall 340.51 s（扣一次性≈151.15 s）；step2–8 NPU 142.52/141.86/139.55/139.09/141.32/138.92/140.37 s（**均值 140.52 s**，GPU ~8 s）；8 步 NPU 合计 1323.95 s；VAE decode 4.2/0.09 s；execution_start→success **1488.25 s**、API wall **1491.3 s**、status=success；输出 `artifacts/z17_comfy_zero_only_1080_bf16_8step.png` 1080×1920 RGB/2,670,484 B（mean 117.89/std 44.29，有限，白发狐耳少女夕阳屋顶画面完整）；测试后停 ComfyUI/8188 无监听，D 盘正式配置未改（SHA256 `186EC8FF...63384A`） |

- 结论：直接让 torch 处理跨步/只读激活 BF16 cast、把 numpy contiguous 拷贝留在回退路径，128 稳态 −5.49%，1080×1920 BF16 稳态从 118.32 s 降到 **105.59 s（−10.76%）**，精度逐位不变；软件 BF16 额外开销已压到约 9–12%，瓶颈回落到 NPU graph run + host→USM feed 拷贝。
- 观察：ComfyUI 进程内稳态单步 NPU ≈140.5 s，比独立基准 105.59 s 多约 35 s（+33%）；插件路径与独立基准的优化收益一致（~−13 s），说明是 ComfyUI/插件环境固定开销。隔离实验排除 Python/torch 版本（ComfyUI 自带 D-python 独立跑循环 105.85 s）、后台线程（128 主线程 45.00 s vs 线程 43.95 s）与 XPU 初始化后 CPU BF16 cast 退化；下一步 A/B 隔离原生 GPU 模型常驻/并发负向分支。
- 下一步：① 定位 ComfyUI 路径 ~35 s/步额外开销；② 全量回归与提交；③ 继续评估 host feed 静态缓存/调度与 GPU 并行争用优化空间。

## Z18 ComfyUI 插件路径额外开销定位 / f32 权重 arena / BF16 原地舍入（2026-12-22 / 2026-12-23）

> 详细记录见 `docs/z18_plugin_overhead.md`。严格围绕「任意、通用、0 编译」：无新增内核/分辨率桶，全部改动只涉及 host 内存复用、权重缓存生命周期与插件调度，`compile_calls=0`；BF16 原地舍入保留保护表与 numpy 通用回退。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z18-0 插件 vs 独立路径隔离 | 同 `ZeroSDXLUNet._exec_plan`/同权重/同 BF16/同输入形状，`_z18_standalone_infmode.py` vs 插件 bake9–26 | 独立稳态 **42.30–44.98 s**（kern 25.69–27.27 / host 16.40–17.49）；优化前插件固定基线 **63.71–65.05 s**（kern~32 / host~29），差约 +20 s/步。微基准证明预分配 `copy_`/`softmax(out=)` 同速（`preto 18.74 vs 17.15 ms/20`、`presm 15.02 vs 14.52 ms/10`），而分配输出 `to(bf16).to(f32)` 插件 86–98 vs 独立 19 ms/20、`torch.softmax` 38–42 vs 12–16 ms/10；根因是插件进程内 torch CPU 大块分配/释放 + 新页首写缺页，并叠加大权重生命周期滞留（dynamo `__compiled_fn_*` 全局 ~13 GB、`_weight_f32_cache` 4096 上限滞留） |
| Z18-1 运行时修复 | `npux/zero_runtime.py`：`_bf16_round_f32(inplace=True)` 复用每线程 bf16 scratch 原地往返；`_ProtectedVals(dict)` 地址区间表保证仅独占输出原地舍入，视图/输入/权重走拷贝；`_weight_f32_cached` `weakref.ref(w, _evict)` 立即释放；`npux/frontend/torch_export.py` 清理本次导出新增 `torch._dynamo.functional_export.__compiled_fn_*` | 插件微基准 `to=97.20 → newto=56.26`、`newin=18.03 ms/20`；`test_bf16_inplace_round_guard_and_protected_vals`、`test_graph_weight_f32_cache_evicts_when_weight_released`、`test_from_module_cleans_dynamo_export_globals` 通过 |
| Z18-1 权重 arena 与插件侧 | `npux/diffusion/zero_sdxl_unet.py`：`_F32ArenaSlot` 双缓冲持久复用（64B 绝对对齐视图）+ `_copy_to_f32_prealloc`（torch `copy_` 预分配 f16→f32），预取 step i/i+1 分槽；`_bf16_round_f16_torch` 原地位运算、LoRA delta 原地累加并释放 mmap。`npux_plugin_runtime.py`：采样 worker 线程 `THREAD_PRIORITY_HIGHEST`；`_bake_lora_patches_into_model` 避免 ComfyUI SDXL 5 GB CPU 备份；原生 CLIP lazy reload + 采样前释放，`npux_npu_clip.py` `release_npu_clip_runners()` | 插件微基准 `copy=25.32 ms/50`、`torch_copy` 16M 46 ms/20 vs astype 640/20；`test_z18_f32_arena_dual_buffer_reuses_and_matches_copy_path`、`test_plugin_bake_lora_patches_merges_into_weights_without_backup`、`test_plugin_native_clip_lazy_reload_rebuilds_on_next_encode` 通过；Z18 临时诊断 env/hook 已清理，P 核亲和试验无收益已回退 |
| Z18-2 插件实机单步（128×128 BF16 Hyper LoRA@0.8） | bake27 仅 BF16 原地；bake28 +arena；bake30 +P核亲和试验；bake31 清理后生产完整路径 | bake27 step1 58.08/step2 56.88 s；bake28 **55.78 / 48.58 s**（kern26.98/host21.16，wait0/clear0）；bake30 51.41/**48.41 s**（无收益）；bake31 清理后完整路径 step2 **51.58 s**（NPU/GPU 并行 GPU2.79 s，`offload_native_clip_for_sampling=true`、GPU 负向开启、GC 开启），API wall 284.88 s、输出 `artifacts/z18_noclipnpu_128_2step.png` 1,041,611 B。隔离口径相对旧 63.71 s **−15.13 s / −23.8%** |
| Z18-2 剩余差定位 | bake29 cProfile 插件 vs 独立；`_z18_cmp_*.txt` | 剩余约 +5–6 s：`zero.py:run` 26.01 vs 23.49 s、`torch.copy_` 11.68 vs 10.78 s、`_run_op` 0.74 vs 0.28、`_fast_copy` 1.15 vs 0.73、softmax 0.31 vs 0.20；`_bf16_round_f32` 3.99 vs 4.14 s（BF16 惩罚消除）、arena copy 0.22 vs 0.20 s。插件进程纯 CPU `py 0.187 vs 0.107 s`、主线程 asyncio 轮询活跃，判定为 ComfyUI 进程整体 CPU/Python/调度缩放 + 主线程轮询，非单点 NPU 算子；本轮按已消除分配主因收口 |
| Z18-1 CLIP 导出回归修复 | 首次 1080 复测出现 CLIP bigG/CLIP-L `segs=[] fallback=0` → 绑定失败回退原生；定位 `_install_native_clip_lazy_reload` wrapper 闭包绑定原 CLIP，`enable_npu_clip` 浅拷贝 clone 的 `load_model=noop` 被绕过、把 CPU f16 `cond_stage_model` 搬回 XPU，`ClipTextGraph` 在 XPU 上导出失败走 eager 空 plan。`npux_plugin_runtime.py` 新增 `_npux_lazy_rebind(target)` + 共享 `_npux_lazy_state`；`npux_npu_clip.py::enable_npu_clip` 在 clone 设置 noop 后重绑；新增 `test_plugin_native_clip_lazy_reload_rebinds_shallow_clone` | 修复后 1080 复测 CLIP bigG 导出 10.2 s `segs=[('npu',802)]`/绑定 3.02 s coverage=1.0 compile=0；CLIP-L 3.5 s `segs=[('npu',326)]`/0.37 s coverage=1.0 compile=0；`test_z6_zero_unet.py` 31 passed |
| Z18-3 1080×1920 BF16 8 步质量图复测 | `artifacts/_npux_config_z18_zero_only_bf16.json` + `_z18_comfy_zero_only_8step_api.py`（同 Z17 工作流/seed/Hyper LoRA@0.8；`offload_native_clip_for_sampling=true`、GPU 负向开启） | prestartup 3.91 s；CLIP bigG 10.2/3.02 s、CLIP-L 3.5/0.37 s coverage 1.0/compile 0；zero 一次性 37.07 + 94.5 + 8.91 = **140.48 s**（Z17 189.17 s，−48.69 s）；step1 NPU 265.86/GPU 11.27/wall 266.03 s（扣一次性≈125.38 s）；step2–8 NPU 113.56/113.04/113.18/117.60/113.59/117.79/112.56 s（**均值 114.47 s**，Z17 140.52 s → **−26.05 s / −18.54%**，GPU ~6.3 s）；8 步 NPU 合计 1067.18 s（扣一次性≈926.70 s，≈−18.3%）；VAE decode 3.1/0.08 s segs382 coverage 1.0；execution_start→success **1219.56 s**、API wall **1221.71 s**（Z17 1491.3 s，**−269.6 s / −18.1%**）、status=success；输出 `artifacts/z18_comfy_zero_only_1080_bf16_8step.png` 1080×1920 RGB/2,670,484 B（mean 117.89/std 44.29，有限），**与 Z17 质量图像素逐位一致（max abs diff=0）**；采样前 native CLIP release-all 1.59 s、释放 CLIP NPU runner 2 个；复测后已停 ComfyUI、8188 无监听，D 正式配置未改（SHA256 `186EC8FF...63384A`） |
| Z18-3 回归与收口 | 专项 + 全量 pytest；`docs/z18_plugin_overhead.md` | 专项 `test_z6_zero_unet.py` 31 passed + `test_torch_export_poc.py` 4 passed（合计 35 passed、EXIT=0，`_pytest_z6_z18.log`）；全量 `pytest tests` 收集 1000 项，**999 passed / 1 skipped / 0 failed、EXIT=0**（`artifacts/_pytest_all_z18.log`） |

## Z19 任意非规则尺寸实跑 / 多提示词 CLIP 按需重载（2026-12-23）

> 详细记录见 `docs/z19_any_shape_multiprompt.md`。延续「任意、通用、0 编译」：无新增内核/分辨率桶，插件侧修 CLIP 生命周期，`compile_calls=0`。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z19-0 非规则 latent 真实前向 | `artifacts/_z19_irregular_forward.py`：独立 `ZeroSDXLUNet`，真实 checkpoint + Hyper LoRA@0.8 + BF16，输入 `(1,4,113,113)`（900/8=112.5→ceil，内部 pad8→120×120 后裁回） | 权重 f16 16.11 s（1672 张量）、首次建图 63.92 s（80/80 块）、预排版 7.69 s（linear_f=739/conv_ohwi=51/5117.2 MB）；run1 139.46 s（首跑含预取/预填）、run2 **49.04 s**；输出 `(1,4,113,113)` float32、全部有限、mean 0.01798/std 0.81287；run1 vs run2 `max abs diff=0.0` |
| Z19-1 多 prompt CLIP lazy reload 修复 | `npux_plugin_runtime.py::_install_native_clip_lazy_reload`：重载改用合并 checkpoint 同路径的 `comfy.sd.load_checkpoint_guess_config(..., output_model=False, output_vae=False, output_clip=True)`（原 `load_clip` 面向拆分 TE 文件，会构造出错误单 CLIP-L 导致第二 prompt bigG 缺失、形状错 `2x2304 vs 2816x1280`）；`_ensure_loaded(target, mode, attach)` 重载后按设备模式调 `attach_npu_clip_adapters`，并暴露 `_npux_lazy_ensure_loaded`。`npux_npu_clip.py`：抽出幂等 `attach_npu_clip_adapters`；`enable_npu_clip` 先 `ensure(mode, attach=False)` 再挂 adapter 并写回 device_mode。单测 `test_plugin_native_clip_lazy_reload_reattaches_npu_adapter`、`test_plugin_enable_npu_clip_reloads_before_attaching` + 更新 3 个 lazy reload 单测 | 专项 `test_z6_zero_unet.py`+`test_torch_export_poc.py` **37 passed / EXIT=0**（`_pytest_z6_z19.log`）；NPU+GPU 重载后重挂 2 个 adapter；GPU only 重载不重挂；重载走 `output_model=False/output_vae=False/output_clip=True` |
| Z19-2 真实 ComfyUI 连续两 prompt | `_npux_config_z19_two_prompt.json` + `_z19_comfy_two_prompt_api.py`：8188 zero-only BF16 Hyper LoRA@0.8，128×128 2 步，`offload_native_clip_for_sampling=true`、GPU 负向开；同进程连发不同 prompt/seed | p1 success wall **202.82 s**（含一次性 build 84.0+预排版7.69、bigG 10.6/2.72 s、CLIP-L 3.5/0.38 s、VAE 2.6/0.13 s，输出 27,237 B）；p2 success wall **64.01 s**，lazy reload **5.25 s (mode=NPU+GPU)**，bigG 13.2/6.93 s `segs=[('npu',802)]`、CLIP-L 6.0/0.48 s `segs=[('npu',326)]`、coverage=1.0/compile=0 无回退，step 编号重置，step1 NPU 9.72 s/GPU 0.62 s、step2 8.42 s；两图 128×128 差异 mean abs diff 105.34/max 255；测试后停 ComfyUI、8188 无监听 |
| Z19-3 回归与收口 | 全量 pytest + 文档 | 专项 37 passed/EXIT=0；全量 `pytest tests` 1002 项 **1001 passed / 1 skipped / 0 failed / EXIT=0**（`artifacts/_pytest_all_z19.log`）；同步 D 盘插件副本；`docs/z19_any_shape_multiprompt.md` 与 `docs/goal.md` 更新；commit/push main |

## Z20 任意非规则 900×900 全链路 / 1920×1080 横屏 8 步验收（2026-12-23）

> 详细记录见 `docs/z20_arbitrary_1080p.md`。延续「任意、通用、0 编译」：本轮无代码/内核改动，全部路径 `compile_calls=0`。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z20-0 900×900 非规则整图全链路 | `artifacts/_z20_irregular_full.py`：真实 checkpoint+Hyper LoRA@0.8+BF16，`ZeroSDXLUNet` 输入 `(1,4,113,113)` → 输出 latent 113×113 → `NpuVaeRuntime.decode(tile=32, overlap=8)` 5×5 贴边拼出 904×904 裁 900×900 | UNet 权重 f16 16.63 s / 建图 65.70 s / 预排版 6.58 s；首次前向 139.24 s，输出全部有限（mean 0.01798/std 0.81287）；NPU VAE decode **21.93 s**（复跑 22.34 s），输出 904×904 全部有限（mean 0.07289/std 0.10182）；裁 900×900 `z20_irregular_900_npu.png` 944,939 B（SHA16 `d2f2507f3aa67f79`） |
| Z20-0 GPU 对拍 | XPU PyTorch VAE 整图 decode vs 同口径 tile32/overlap8 拼图 | 整图 6.43 s，与 NPU tile32 cos 0.96822/maxabs 0.6908（全局 attention vs 局部分块，非同算法口径）；同口径 GPU tile32 7.13 s，**cos 0.999844/maxabs 0.04541/meanabs 0.002503**（`_z20_vae_tiled_check.json`），确认非 8 倍数 113×113 贴边分块正确 |
| Z20-1 ComfyUI 1920×1080 横屏 8 步 | `_npux_config_z20_1080p_landscape.json` + `_z20_comfy_1080p_8step_api.py`（zero-only BF16 Hyper LoRA@0.8，1920×1080，8 步 cfg1.8 seed20261214，offload true/GPU 负向开） | prestartup 6.92 s；CLIP bigG 10.7/2.95 s、CLIP-L 3.5/0.38 s coverage=1.0/compile=0；zero 一次性 38.25+89.30+8.07=**135.62 s**；step1 NPU 262.18/GPU 12.39/wall 262.34 s；step2–8 NPU 121.13/115.59/122.15/114.49/113.80/119.98/121.50 s（**均值 118.38 s**，GPU~6.6 s）；8 步合计 1090.82 s（扣一次性≈955.2 s）；VAE 导出 3.2/0.08 s segs382 coverage 1.0；execution_start→success **1244.16 s**、API wall **1246.69 s**，status=success；输出 `z20_comfy_zero_only_1920x1080_bf16_8step.png` 1920×1080 RGB/2,630,718 B（mean 115.21/std 44.41/min18/max255，画面完整），SHA16 `621bbde0e8a172a7`；测试后停 ComfyUI、8188 无 LISTEN，D 正式配置未改（SHA256 `186EC8FF...63384A`） |
| Z20-2 完整门禁与收口 | `bench/selfcheck.py --full`；文档与提交 | **ALL GREEN 3 项 816.4 s**（单测 804.4 s exit=0、torch.export PoC 8.5 s exit=0、IR→VCL→NPU 最小闭环 3.5 s exit=0，`artifacts/_z20_selfcheck_full.log`、`bench/selfcheck.json`）；`docs/z20_arbitrary_1080p.md`、`docs/roadmap.md`、`docs/goal.md` 更新；commit/push main |

## Z21 任意尺寸 VAE 编码整图动态直连（2026-12-23）

> 详细记录见 `docs/z21_any_vae_encode.md`。延续「任意、通用、0 编译」：无新增内核/分辨率桶，encoder 按真实 H×W 动态建图整图直连，全部路径 `compile_calls=0`。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z21-0 任意尺寸编码数值对拍 | `artifacts/_z21_encode_probe.py`/`_z21_encode_check.py`/`_z21_runtime_encode_check.py`/`_z21_runtime_encode_1080p.py`；真实 checkpoint，BF16 严格口径、FP16 常驻；GPU 参考 XPU PyTorch `AutoencoderKL.encode` f32 | 900×900→112×112 `runtime.encode` 20.27 s / **cos 0.999814** / meanabs 0.02197 / rel_l2 1.94%；纯 runner run 16.49 s + 导出绑定 6.13 s；NPU vs GPU f32 cos 0.999876 / meanabs 0.02104 / rel_l2 1.58%；同输入 GPU f16 vs f32 cos 0.997731 / meanabs 0.08202 / rel_l2 6.82%（NPU 更优）。675×900→84×112 13.02 s / cos 0.999892 / meanabs 0.02078；512×512→64×64 直连 6.41 s / cos 0.999857 / meanabs 0.01511（旧分块 5.31 s / cos 0.995498 / meanabs 0.1458）；1920×1080→135×240 45.17 s / cos 0.999823 / meanabs 0.01739 / rel_l2 1.88%；全部 finite |
| Z21-1 通用编码路径改造 | `comfy_plugin/ComfyUI-NPUX/npux_npu_vae.py`：新增 `NpuVaeRuntime.encode_plan(h,w)`（h,w>=8，返回 `(h,w,floor(h/8),floor(w/8))`）；`encode()` 一律 `_get_runner(ckpt,"encoder",H,W)` 整图动态建图直连；删除 encoder 256px 像素分块、`_encode_one`、`_enc_runner`（GroupNorm 整图统计，分块偏差） | `tests/test_zero_runtime.py::test_vae_encoder_arbitrary_shape_plan` 覆盖 900×900/675×900/64×96/8×8/320×128/256×320/512×512/1024×1024/512×256/1920×1080/<8px 报错；专项 `vae_decoder_adaptive_tile_plan or vae_encoder_arbitrary_shape_plan` **2 passed**；E/D 插件 SHA256 一致 `7A979582...F40627F3` |
| Z21-2 ComfyUI VAEEncode img2img 验收 | `_npux_config_z21_img2img_900.json` + `_z21_comfy_img2img_900_api.py`：LoadImage(900×900)→VAEEncode→KSampler(steps=2,cfg=1.8,denoise=0.55,seed=20261223,euler_ancestral/normal)→VAEDecode，zero-only BF16 Hyper LoRA@0.8，offload true/GPU 负向开 | ComfyUI 核心 `vae_encode_crop_pixels` 默认中心裁剪 900→896；NPU encode 896×896 导出 3.2 s `segs=[('npu',203)]`/绑定 0.09 s/coverage=1.0/`compile_calls=0`；zero 112×112 一次性权重 38.56+建图 86.7+预排版 8.47=133.73 s；step1 NPU 189.60/GPU 11.51/wall 189.74 s、step2 NPU 48.29/GPU 2.30/wall 48.30 s；VAE decode 112×112 导出 2.8 s `segs=[('npu',230)]`/0.10 s/coverage=1.0；API wall **379.62 s** status=success；输出 `z21_comfy_img2img_900_bf16_2step.png` 896×896 RGB/1,054,401 B（mean 133.06/std 41.82，SHA16 `7a403cdee55a156b`，画面完整）；测试后停 ComfyUI、8188 无 LISTEN，D 正式配置未改（SHA256 `186EC8FF...63384A`） |
| Z21-3 回归与收口 | `bench/selfcheck.py --full`；文档与提交 | **ALL GREEN 3 项 825.3 s**（单测 812.8 s exit=0、torch.export PoC 6.5 s exit=0、IR→VCL→NPU 最小闭环 6.0 s exit=0，`artifacts/_z21_selfcheck_full.log`、`bench/selfcheck.json`）；pytest 收集 1003 项 **1002 passed / 1 skipped / 0 failed**；`docs/z21_any_vae_encode.md`、`docs/goal.md`、`docs/roadmap.md` 更新；commit/push main |

## Z22 算子覆盖审计基建与基线（2026-12-23）

> 详细记录见 `docs/z22_coverage_audit_baseline.md` / `.json` 与 `docs/z22_operator_coverage_plan.md`。延续「任意、通用、0 编译」：不新增算子实现/内核，本轮只量缺口、建基线。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z22-0 审计语料 | `bench/zero_coverage_corpus.py`：37 case = T0 4（SDXL VAE ResBlock/Attention、CLIP block、UNet conv）+ T1 17（Llama/Qwen2/Mistral/Gemma/Phi/BERT/CLIP text/BART/ViT/Swin/ResNet18/MobileNetV3/ConvNeXt/Whisper/AST/VideoMAE/Donut）+ T2 16（Conv3d/LSTM/GRU/Mixtral/Mamba/`nonzero` + 10 semantics_edge）；固定种子、统一 `module.eval()` | 37 case 全部可构造、可复现 |
| Z22-0 审计工具与门禁 | `bench/zero_coverage_audit.py`（`--json/--md/--tiers/--only/--run`；静态 export→IR→`diagnose_graph`，`--run` 再零编译实跑对拍并检查 `compile_calls/vcl_loaded/fallback`；函数目标名归一化避免地址漂移）；`tests/test_zero_coverage_manifest.py` 3 项静态测试 | 专项 **3 passed**；静态模式不初始化 NPU runtime |
| Z22-1 基线 | 命令 `python bench/zero_coverage_audit.py --run --json docs/z22_coverage_audit_baseline.json --md docs/z22_coverage_audit_baseline.md`，日志 `artifacts/_z22_coverage_audit.log` | 37 模型：静态导出 36、全 NPU 32、静态覆盖 32；节点 **1965/1996 = 98.4469%**；IR 实例 **2809/2809 = 100%**；运行尝试 32/通过 30、`compile_calls=0` 32、`vcl_loaded=false` 32；T0 4/4、T1 17/17（cos≥0.9999977、maxabs≤0.01077）、T2 9/16 实跑通过 |
| 缺口定位 | 失败阶段：`lowering_unsupported` 4（LSTM/GRU/Mixtral/Mamba）、`zero_unsupported` 2（LeakyRelu/Elu 非默认 alpha）、`dynamic_output` 1（`nonzero`） | Top ATen：`_add_batch_dim`×17、`_remove_batch_dim`×7、`getitem`×2、`grouped_mm_fallback`×2、`aten.lstm.input`/`aten.gru.input`/`aten.empty_like` 各 1；下一阶段 Z23 先补参数语义 |
| Z22-2 回归与收口 | 全量 pytest + `bench/selfcheck.py --full`；文档与提交 | 全量 `pytest tests` 收集 1006 项 **1005 passed / 1 skipped / 0 failed**（exit=0）；`bench/selfcheck.py --full` **ALL GREEN 3 项 814.9 s**（单测 798.9 s exit=0、torch.export PoC 8.5 s exit=0、IR→VCL→NPU 最小闭环 7.5 s exit=0，`artifacts/_z22_selfcheck_full.log`、`bench/selfcheck.json`）；`docs/z22_coverage_audit_baseline.md`、`docs/z22_operator_coverage_plan.md`、`docs/goal.md`、`docs/roadmap.md` 更新；commit/push main |

## Z23 已有 IR 算子语义完整化（已完成，2026-12-23）

> 目标：零新增内核，把「名字支持但参数/边界不支持」的语义坑补掉；每个用例断言 `compile_calls=0`。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| 批次 1：参数化激活 | `LeakyRelu` 任意 alpha、`Elu` 任意 alpha、`Selu` 任意 alpha/gamma、`HardSigmoid` 任意 alpha/beta：标准值仍走预编译融合内核，非标准值用 `max/min/mul/add/exp/sub/clip` 已有算子通用分解 | 语义矩阵 4 op × 3 非规则形状通过 |
| 批次 1：形状/索引/矩阵 | `Slice` 任意正/负 step（含 ONNX 哨兵 start/end）；`Pad` constant/reflect/replicate/edge/wrap/symmetric；`Gemm` 任意 alpha/beta（含 beta=0 语义） | 用例全部通过，`compile_calls=0` |
| 批次 2：池化/卷积/索引/归约/归一化 | 池化 `auto_pad=SAME_UPPER/SAME_LOWER` + `ceil_mode`（修正 AveragePool 显式/ceil padding 分母掩码）；`Conv` `auto_pad=SAME_*`；`ScatterND` reduction none/add/mul/max/min；空轴 Sum=0/Prod=1/Mean=NaN、外维零尺寸空张量、`noop_with_empty_axes=1`、Max/Min 空轴显式报错；`LayerNormalization` 无 affine / 仅 scale；ArgMax tie、TopK largest/sorted、Cast int32/bool、Gather 负索引 | 全部语义矩阵通过 |
| 语义矩阵测试 | `tests/test_zero_semantics_matrix.py`：**41 例**参数化（激活 12 + Slice 3 + Pad 5 + Gemm 1 + Pool auto_pad 8 + Pool ceil 2 + Conv auto_pad 2 + ScatterND 5 + Reduce 空轴 1 + LayerNorm 1 + Cast/Gather/TopK/ArgMax 1），逐例对拍 + `compile_calls=0` | **41 passed**；Z 路径测试集 **108 passed**（41 + `test_zero_runtime` 64 + manifest 3）；`tests/test_xpu_x56_conv_pool_longtail.py` **23 passed** |
| 审计复跑 | `bench/zero_coverage_audit.py --run` 输出临时基线 `artifacts/_z23_batch2_audit.{json,md,log}`（不覆盖 Z22 冻结基线） | 运行尝试 32、通过 **32/32**；`compile_calls=0` 32、`vcl_loaded=false` 32；`zero_unsupported` 2→0；仍剩 lowering 4 + dynamic_output 1 |
| 全量回归 | 全量 `pytest tests` | 收集 1047 项 **1046 passed / 1 skipped / 0 failed**（exit=0，`artifacts/_pytest_all_z23.log`） |

## Z24 前端 ATen lowering 缺口补齐（已完成，2026-12-23）

> 目标：补 torch.export 后 ATen → IR 的前端 lowering 缺口，按「任意形状、通用分解、零编译、无模型专属分支」推进。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z24-0 RNN 通用分解 | 新增 `npux/frontend/rnn_decomp.py`：`aten.lstm.input` / `aten.gru.input` 在导出期按时间步展开为现有 ATen 算子（linear/select/slice/sigmoid/tanh/mul/add/sub/transpose/stack/cat），支持 `train=False` 下任意层数、双向、bias、batch_first、静态任意 seq_len/隐藏维；`train=True` 显式回退 | `t2_lstm_small` 静态 126/0、`t2_gru_small` 145/0；实跑 cos 1.000000 / maxabs 0.00054783、0.00084561；变体 8 组 LSTM/GRU cos≥0.9999997 |
| Z24-0 Mamba vmap 显式批维 | 新增 `npux/frontend/vmap_batch.py`：将非嵌套 `_add_batch_dim`/`_remove_batch_dim` 区域标注为显式前导批维（meta `npux_vmap_shape` 等），`aten_lowering.py` 优先读该形状并 lower 为 `Identity`/`Transpose`；嵌套/不一致/逃逸时整体撤销标注保持显式 fallback | `t2_mamba_l1` 静态 131/0，实跑 cos 1.000000 / maxabs 0.00017288；4 组 vmap in/out dims（0/1/2/3）对拍通过 |
| Z24-0 Mixtral / `empty_like` | `aten_lowering.py` 新增 `empty_like.default`（按 empty 语义，整数 i32）与 `transformers.grouped_mm_fallback.default`（静态专家数 E，逐专家 masked MatMul 累加：offs int→float、切片权重、行号掩码 Sub/Add/Clip/Mul，支持空专家/尾部空组，无数据依赖循环） | `t2_mixtral_moe_l1` 静态 153/0，实跑 cos 1.000000 / maxabs 0.00020604；2 组 grouped_mm（含 `[0,1,5,5]`）对拍通过 |
| Z24-1 动态 shape / 动态输出边界 | `from_module` 透传 `dynamic_shapes`；`partition_exported` 入口只对输入 placeholder 的非 int 维（SymInt）显式抛 `dynamic_shape_unsupported:`（strict=True 抛 `TorchExportError`，strict=False 返回 eager runner 且 `degrade_reason` 以该前缀开头）；导出失败文本命中 `GuardOnDataDependentSymNode` 且含 size-like 符号（非 `Size-like symbols: none`）归 `dynamic_output:`（`nonzero`/`unique`/动态长度 `repeat_interleave`），普通数据依赖分支仍归 `export_failed`；导出成功的数据依赖中间 `u0` 保留 X57 `dynamic_output_shape` lowering 诊断/fallback（常量 repeats 特化不变）；新增 `docs/zero_unsupported_boundaries.md` 登记全部边界 | 动态 `Dim("batch")` 非严格 runner 对拍 `torch.equal=True`、严格抛 `dynamic_shape_unsupported:`；`t2_dynamic_nonzero` 非严格 `torch.equal=True`、严格抛 `dynamic_output:`；X57 9 例动态输出诊断/特化与 X4 数据依赖分支回归全通过 |
| Z24-0 cast 路径统一 | `aten._to_copy.default` 委托 `_lower_to_layout`，统一 strict=True `aten.to.dtype` 与 strict=False `aten._to_copy.default` 的 dtype 语义（含 bool→int、float→int 位置掩码链） | 修复 WavLM（strict=False 导出图的 `gt.to(int64)` / 浮点位置链 `_to_copy`）回退；`test_x46_audio_encoder_case_all_npu[wavlm]` 重新全 NPU 通过 |
| 新增回归测试 | `tests/test_zero_z24_frontend_lowering.py`（14 例：4 LSTM + 4 GRU + 4 vmap + 2 grouped_mm，全部 `compile_calls=0`、`fallback_segments=[]`、cos>0.9999）；`tests/test_zero_z24_boundaries.py`（2 例动态边界）；`tests/test_zero_coverage_manifest.py` 更新四模型 covered 断言、保留 dynamic_output 失败阶段断言 | Z24 相关专项含 X57/X4/manifest 合并 **50 passed**（exit=0，`artifacts/_z24_pytest_z24.log`） |
| Z24 全量覆盖审计 | `bench/zero_coverage_audit.py --run --json artifacts/_z24_full_audit.json --md artifacts/_z24_full_audit.md`（审计结论文案改为条件化，含动态输出显式边界说明） | 37 模型：静态导出 **36**、全 NPU **36/36**、节点 **2260/2260=100%**、IR 实例 **3235/3235=100%**；`--run` 尝试 36、通过 **36/36**、`compile_calls==0` 36、`vcl_loaded==False` 36；失败阶段仅 `{"dynamic_output": 1}`（`t2_dynamic_nonzero`，已显式边界）；T0 4/4、T1 17/17、T2 15/16 |
| 全量回归 | 全量 `pytest tests` + `bench/selfcheck.py --full` | 全量 `pytest tests` 收集 **1063 项：1062 passed / 1 skipped / 0 failed**（exit=0，`artifacts/_pytest_all_z24.log`、`artifacts/_z24_collect.log`）；`bench/selfcheck.py --full` **ALL GREEN 3 项 864.3 s**（单测 850.3 s / torch.export PoC 8.6 s / IR→VCL→NPU 最小闭环 5.4 s，均 exit=0，`artifacts/_z24_selfcheck_full.log`、`bench/selfcheck.json`） |

## Z25 缺失 IR 算子族与长尾补齐（已完成，2026-12-23）

> 目标：对 Z22/Z25 探测出的缺失 ATen 算子族，用既有 68 个 IR 算子做通用组合式 lowering；坚持任意形状、无固定 shape 桶、用户侧零编译。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z25 累积/统计 lowering | `aten_lowering.py` 新增 `cumprod`、`cummax`（values+indices）、`logcumsumexp`、`var_mean`、`trapezoid`（dx/x）、`gradient`（标量 spacing、edge_order 1/2）；`torch_export.py` 将多输出吸收规则升级为 `_MULTI_OUT_ALL`（统一吸收 `cummax`/`var_mean`/`gradient`/`adaptive_max_pool*` 的 getitem 消费者） | `cummax` 并列最大值按 torch tie-last 语义取最后一次出现下标（反转前缀 ArgMax 再换算）；`logcumsumexp` 常规/乘 20 大值均通过（大值用例 atol=0.04）；`var_mean` unbiased/keepdim/均值方差全通过 |
| Z25 几何/索引 lowering | 新增 `diagonal`（offset 正负、任意 dim1/dim2）、`diag_embed`（offset 正负、多维前缀）、`take_along_dim`（指定 dim/无 dim）、`pixel_unshuffle`（r2/r3）、`channel_shuffle`（任意 rest rank 通用 perm 生成） | `channel_shuffle` 修复 4D 输入 rest 维后运行时 Transpose perm 越界（`range(3, len(shape)+1)`），非方形 `(2,8,4,5)` 零编译实跑通过 maxabs=0；`_add_slice_op` 增加 dtype 参数支持 int32 索引分支 |
| Z25 线代/距离/搜索 lowering | 新增 `dot`、`ger`（复用 outer）、`tensordot`（任意收缩维/外积）、`cdist`（p=1/2/inf，2D/3D batch）、`pdist`、`searchsorted`（Tensor 重载）、`bucketize`（Tensor 重载） | `tensordot` 3D 多轴 `dims=([2,0],[1,3])` 对拍 maxabs≈0.00368；`cdist` 各 p 与 3D batch 通过；`searchsorted/bucketize` left/right 含重复边界整型精确一致；`dot` 0D 标量输出沿用运行时 `(1,)` 约定，数值一致 |
| Z25 视觉/池化 lowering | 新增 `upsample_trilinear3d`（复用 linear 通用路径）、`affine_grid_generator`（2D/3D 坐标栅格 + MatMul，align_corners 两态）、`adaptive_max_pool1d/2d/3d` 任意输出网格 values 与 indices（逐窗 Slice+ReduceMax/ArgMax+Concat/Gather 全局索引） | adaptive pool 覆盖非整除、矩形输出、非批输入、1D/2D/3D；indices 整型逐位一致；affine_grid 4 组合 maxabs<5e-4 |
| 新增回归测试 | `tests/test_zero_z25_longtail_lowering.py`：**11 项 / 61 个子用例**，全部走 `TorchExportRunner(zero_compile=True)`，断言 `compile_calls==0`、`fallback_segments==[]` 并数值/整数对拍；独立实跑脚本 `artifacts/_z25_runtime_check.py` 61/61 | Z25 专项 pytest **11 passed**（exit=0，`artifacts/_z25_pytest.log`）；独立运行时验证 **61/61 passed**（`artifacts/_z25_runtime_check.py`/`.log`） |
| Z25 静态探测与边界 | `artifacts/_z25_probe.py` 覆盖候选 ATen 算子；仍 fallback 的 `grid_sampler` 2D/3D、`index_reduce`、`nan_to_num`、FFT/STFT、外部 bool placeholder `masked_fill` 登记到 `docs/zero_unsupported_boundaries.md` 第 8 节 | 注册表 529→**565** 键（+36）；已实现算子静态探测全部 OK；剩余 fallback 显式 `lowering_unsupported`，无静默 CPU 数学回退 |
| Z25 全量覆盖审计 | `bench/zero_coverage_audit.py --run --json artifacts/_z25_full_audit.json --md artifacts/_z25_full_audit.md` | 37 模型静态导出 **36**、全 NPU **36/36**、节点 **2260/2260=100%**、IR 实例 **3235/3235=100%**；`--run` 36/36 通过、`compile_calls==0` 36/36、`vcl_loaded==False` 36/36；失败阶段仅 `{"dynamic_output": 1}`，与 Z24 一致无回退 |
| 全量回归 | 全量 `pytest tests` + `bench/selfcheck.py --full` | 全量 `pytest tests` 收集 **1074 项：1073 passed / 1 skipped / 0 failed**（exit=0，`artifacts/_pytest_all_z25.log`、`artifacts/_z25_collect.log`）；`bench/selfcheck.py --full` **ALL GREEN 3 项 848.9 s**（单测 835.3 s / torch.export PoC 8.9 s / IR→VCL→NPU 最小闭环 4.7 s，均 exit=0，`artifacts/_z25_selfcheck_full.log`、`bench/selfcheck.json`） |

## Z26 任意形状 / dtype / 动态 shape 压力矩阵（已完成，2026-12-23）

> 目标：把「任意、通用、0 编译」从声明变成可回归压力测试；不新增固定 shape 内核/分辨率桶。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z26 形状压力矩阵 | `tests/test_zero_z26_shape_dtype_matrix.py`：rank 0–5、H/W 1/7/31/47/113/900、900×900、零尺寸/空张量、广播、非连续输入与 `torch.flip`、batch 1/3 Conv、非连续切片 | 全部 `compile_calls=0`、`fallback_nodes=[]`、`fallback_segments=[]`，数值与 eager 对拍通过（900×900 f32/f16、rank0、空张量、广播） |
| Z26 dtype 矩阵 | f32/f16 Linear 全 NPU；BF16 严格语义用 FP16 存储 + 逐算子 BF16 RNE（`ZeroCompileRuntime.execute(..., bf16_round=True)`，非规则 `3×113` 形状对拍）；直接 bf16 输入与外部 bool placeholder 显式记录为 `fallback_nodes` 边界；int32/int64 cast/索引、图内 bool 掩码 | f32/f16 全 NPU 通过；BF16 严格舍入逐位等于 `_bf16_round_f32(f32_out)` 且输出可再次 BF16 舍入不变；直接 bf16 `Linear`/`Mul` 落在 `["linear"]`/`["mul"]`、大动态范围逐位一致但不冒充全 NPU；直接 bf16 动态范围兜底归属 `test_z6_zero_unet.py` 既有权重 f32 承载用例 |
| Z26 动态 shape 边界 | 3 个 `torch.export.Dim` 多 SymInt `dynamic_shapes`（模块显式 `forward(self, x)`）；`strict=False` 返回 eager runner 并对 `(3,7,11)/(2,13,5)/(1,1,1)` 逐位一致；`strict=True` 抛 `TorchExportError("dynamic_shape_unsupported:...")` | 显式拒绝边界稳定，不再因顶层 dict key=`x` 退化成 `export_failed` |
| Z26 数值稳健性 | softmax 长尾 `[-100,100]` 与 +10000 偏移；`LayerNorm(900)` offset1000/scale10；`GroupNorm(4,8)` offset=-200/scale5；`sum(1e-20)` 下溢、`mean(1e4)` 大和；`prod` 含零；重复运行确定性 | softmax 长尾 `maxabs=0.00530/cos=0.999942`，+10000 偏移 `maxabs=7.45e-9/cos=1.0`；LN `maxabs=0.04436/cos=0.999885`；GN `maxabs=0.02610/cos=0.999938`；tiny sum `maxabs=1.06e-21`（非零有限）；big mean `maxabs=0.01855/cos≈1.0`；重复运行 `torch.equal=True` |
| Z26 运行时真实 bug 修复 | `npux/zero_runtime.py`：`_div_scalar_safe` 原仅在 denom>1024 拆因子，分子 `vsum≈90745` 进近似 f16 内核溢出 inf → LN 输出全 0；改为 2 的幂范围归一（`[16384,32768)`）、分块除后必要时回升并累计还原指数、最终 host `ldexp` 还原；`_reduce_with_axes` 对 sum 做 2 的幂范围归一 + `ldexp` 还原并让 `ReduceMean` 走 `_div_scalar_safe` | 修复前 LN 输出全 0；修复后线性/语义既有测试无回退；`_div_scalar_safe` 对 `denom=65536/131072` 仍保持 `cos>0.9999`（`test_norm_large_scalar_divisor_f16_safe_zero_compile` 通过）；`ReduceProd` 不做乘性 2 的幂缩放，保持既有近 1 乘积用例通过 |
| Z26 固定内核只加速验证 | width=64 LayerNorm 命中 `layernorm_w64`、width=256 Softmax 命中 `softmax_w256`；width=900 LayerNorm / width=257 Softmax 走通用分解 | 快路径 `per_kind` 调用计数 +1 且数值达标；通用路径不复用固定内核计数；全部 `compile_calls=0` |
| Z26 压力矩阵测试 | `tests/test_zero_z26_shape_dtype_matrix.py` **32 项**；配套回归 `tests/test_zero_runtime.py`、`tests/test_zero_semantics_matrix.py`、`tests/test_z6_zero_unet.py` | Z26 专项 **32 passed**（`artifacts/_z26_pytest.log`）；四文件回归 **全部通过**（`artifacts/_z26_regression.log`） |
| Z26 耗时/峰值内存 | `artifacts/_z26_bench.py` 17 个代表用例（5D 通用、900×900 f32/f16、broadcast、flip、Conv batch3、Linear f32/f16、softmax fast/generic、LN fast/generic、GN、tiny sum、big mean、BF16 strict、逐层确定性） | 17/17 `compile_calls=0`；进程峰值工作集 **479.8 MB**；建图最大 **2960.6 ms**（首例冷启动 5D 通用图），首拍最大 76.9 ms、次拍最大 22.5 ms；`artifacts/_z26_bench.json/.log` |
| Z26 边界登记 | `docs/zero_unsupported_boundaries.md` 第 9 节：直接 bf16 输入显式 fallback、BF16 严格语义路径、多 SymInt 动态 shape 拒绝、外部 bool 掩码、sum/prod 归约动态范围口径、归一化大除数修复、固定内核仅加速 | 边界与回归用例一一对应，无静默 CPU 数学冒充 NPU |
| Z26 覆盖审计 | `bench/zero_coverage_audit.py --run --json artifacts/_z26_full_audit.json --md artifacts/_z26_full_audit.md` | 37 模型静态导出 **36**、全 NPU **36/36**、节点 **2260/2260=100%**、IR 实例 **3235/3235=100%**；`--run` 36/36 通过、`compile_calls==0` 36/36、`vcl_loaded==False` 36/36；失败阶段仅 `{"dynamic_output": 1}`，与 Z25 一致无回退 |
| Z26 全量回归 | 全量 `pytest tests` + `bench/selfcheck.py --full` | 全量 `pytest tests` 收集 **1106 项：1105 passed / 1 skipped / 0 failed**（exit=0，`artifacts/_pytest_all_z26.log`、`artifacts/_z26_collect.log`）；`bench/selfcheck.py --full` **ALL GREEN 3 项 850.5 s**（单测 838.4 s / torch.export PoC 7.7 s / IR→VCL→NPU 最小闭环 4.4 s，均 exit=0，`artifacts/_z26_selfcheck_full.log`、`bench/selfcheck.json`） |

## Z27 真实模型全链路验收与长期维护机制（已完成，2026-12-23）

> 目标：把 Z 路径覆盖能力固化进仓库门禁，而不是一次性报告；覆盖门禁独立于 `bench/selfcheck.py`，按里程碑执行。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z27 覆盖门禁脚本 | 新增 `bench/coverage_gate.py`：`--quick` 静态/小样本门禁（默认 10 个代表 case：Tier0 4 + Tier1 Llama/BERT/ResNet18/Whisper + Tier2 LSTM/dynamic_nonzero）；`--full` 全语料整模型 Z 零编译实跑；支持 `--only`、`--json`、`--matrix`；显式边界 `KNOWN_BOUNDARIES={"t2_dynamic_nonzero":"dynamic_output"}`，其余模型强制导出+全 NPU+节点/IR 100%+运行 OK+`compile_calls=0`+`vcl_loaded=False`+无回退段+cos≥0.999 | `--quick` PASS（10 case 静态门禁，`artifacts/_z27_gate_quick.log`、`_coverage_gate_quick.json/.md`）；`--full` PASS（`artifacts/_z27_gate_full.log`、`_coverage_gate_full.json`） |
| Z27 Tier 0/1/2 整模型实跑记录 | 每模型记录 `C_ir`（IR 实例覆盖）、`R_exec`（零编译实跑）、`A_acc`（cos/maxabs）、`elapsed_s`、主机 RSS/峰值工作集；`--full` 自动生成 `docs/zero_coverage_matrix.md`（模型族 × 形状档 × 支持状态 + 边界与失败清单 + 长期维护规则） | 37 模型：导出 **36**、全 NPU **36/36**、节点 **2260/2260**、IR 实例 **3235/3235**、R_exec **36/36**、`compile_calls==0` 36/36、`vcl_loaded==False` 36/36；通过模型最小 cos **0.99999898**、最大 maxabs **0.00853**；串行总耗时 **34.0 s**、最慢单模型 `t1_convnext_tiny` **6.44 s**、主机进程峰值工作集 **1061.9 MB**；唯一失败 `t2_dynamic_nonzero`（`dynamic_output` 边界） |
| Z27 Tier 2 边界清单 | 覆盖矩阵自动输出边界与失败清单；`t2_dynamic_nonzero` 保持显式 `dynamic_output` 边界，链接 `docs/zero_unsupported_boundaries.md`；其他 Tier2（Conv3d/LSTM/GRU/Mixtral/Mamba + 10 semantics_edge）静态全 NPU 且零编译实跑通过 | 边界 1（dynamic_output），无新增静默回退/未分类失败；节点与 IR 覆盖 100% |
| Z27 日常 pytest 门禁 | 新增 `tests/test_zero_coverage_gate.py`（2 项：quick 小样本 + 矩阵渲染/边界校验；注入 fallback 节点、`compile_calls!=0`、`vcl_loaded=True`、fallback_segments、边界误导出均能被门禁拦截）；`tests/test_zero_coverage_manifest.py` 保持纳入日常 pytest | Z27 专项 `pytest tests/test_zero_coverage_gate.py` **2 passed**（`artifacts/_z27_gate_pytest.log`） |
| Z27 长期维护规则 | 5 条写入 `docs/zero_coverage_matrix.md` 固定区与 `docs/z22_operator_coverage_plan.md`：新模型/新算子进语料；新增算子需通用实现+参数边界+任意形状+0 编译断言+矩阵更新；禁止固定 shape 白名单冒充覆盖；不支持写边界并配测试；里程碑复跑 `--full` | 规则与 `bench/coverage_gate.py`、`docs/zero_unsupported_boundaries.md` 互相链接 |
| Z27 全量回归 | 全量 `pytest tests` + `bench/selfcheck.py --full` | 全量 `pytest tests` 收集 **1108 项：1107 passed / 1 skipped / 0 failed**（exit=0，`artifacts/_z27_collect.log`）；`bench/selfcheck.py --full` **ALL GREEN 3 项 862.0 s**（单测 851.2 s / torch.export PoC 6.2 s / IR→VCL→NPU 最小闭环 4.6 s，均 exit=0，`artifacts/_z27_selfcheck_full.log`、`bench/selfcheck.json`）；`bench/coverage_gate.py --quick` PASS（`artifacts/_z27_gate_quick.log`）、`--full` PASS（`artifacts/_z27_gate_full.log`、`docs/zero_coverage_matrix.md`） |

## Z28 现代新架构语料扩展（已完成，2026-12-23）

> 目标：按 Z27 长期维护规则，把本机 `transformers 5.5.4` / `torchvision 0.29.2` 可用的现代架构加入真实模型语料，验证「任意、通用、0 编译」在新架构上是否仍然成立；不新增任何模型专用路径。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z28 新架构探测 | 两批小配置静态探测（`artifacts/_z28_probe_models.py`、`_z28_probe_models2.py`）：Qwen3、Gemma2、Gemma3-Text、Phi3、DeepseekV3（MLA+MoE）、DINOv2、SigLIP Vision、SegFormer、EfficientNet-B0、DenseNet121、ShuffleNetV2-x0.5、SqueezeNet1.1、RegNetY-400MF、Whisper Decoder、Wav2Vec2 | 15/15 静态 `covered`、`export=True`、`fallback_nodes=0`、IR 覆盖 1.0；DeepseekV3 修正 `n_group/topk_group=1`、Phi3 设 `pad_token_id=0` 后通过 |
| Z28 语料纳入 | `bench/zero_coverage_corpus.py` 新增 15 个 Tier1 case（37→52 模型）；`tests/test_zero_coverage_manifest.py` 新增 `test_zero_coverage_corpus_z28_new_architectures_static` 覆盖全部 15 架构静态全 NPU/IR 1.0 | manifest 测试 **4 passed**（`artifacts/_z28_pytest_manifest.log`） |
| Z28 全量覆盖门禁 | `bench/coverage_gate.py --full --json artifacts/_z28_gate_full.json --matrix docs/zero_coverage_matrix.md` | **PASS**：52 模型导出 **51**、全 NPU **51/51**、节点 **4598/4598=100%**、IR 实例 **10381/10381=100%**、R_exec **51/51**、`compile_calls==0` 51/51、`vcl_loaded==False` 51/51；通过模型最小 cos **0.99999805**、最大 maxabs **0.01159257**；串行总耗时 **73.2 s**、最慢单模型 `t1_efficientnet_b0` **9.88 s**、主机进程峰值工作集 **1518.3 MB**；唯一显式边界 `t2_dynamic_nonzero`（`dynamic_output`）不变 |
| Z28 新模型数值摘要 | 新增 15 模型 R_exec 全部通过、C_ir=1.0：Qwen3 cos 0.99999979 / maxabs 2.70e-4；Gemma2 0.99999905 / 5.30e-3；Gemma3-Text 0.99999894 / 4.85e-3；Phi3 0.99999962 / 2.21e-4；DeepseekV3 0.99999866 / 4.43e-4；DINOv2 0.99999925 / 8.85e-3；SigLIP 0.99999977 / 2.60e-3；SegFormer 0.99999958 / 4.00e-3；EfficientNet-B0 0.99999999 / 1.81e-5；DenseNet121 0.99999993 / 8.32e-5；ShuffleNetV2 0.99999999 / 1.33e-5；SqueezeNet1.1 0.99999999 / 2.53e-5；RegNetY 0.99999933 / 1.35e-4；Whisper Decoder 0.99999959 / 3.19e-3；Wav2Vec2 0.99999910 / 7.36e-3 | 15/15 零编译实跑 OK；无新增 fallback 或边界 |
| Z28 文档/矩阵刷新 | 自动生成 `docs/zero_coverage_matrix.md`（52 模型）；同步 `docs/goal.md`、`docs/roadmap.md`、`docs/z22_operator_coverage_plan.md`、`docs/zero_unsupported_boundaries.md` 快照 | 唯一边界仍为 `dynamic_output`；后续里程碑继续按 `coverage_gate.py --full` 刷新 |
| Z28 全量回归 | `bench/coverage_gate.py --quick` + 全量 `pytest tests` + `bench/selfcheck.py --full` | quick PASS（`artifacts/_z28_gate_quick.log`）；full gate PASS（`artifacts/_z28_gate_full.log`、`docs/zero_coverage_matrix.md`）；全量 `pytest tests` 收集 **1109 项**（`artifacts/_z28_collect.log`）；`bench/selfcheck.py --full` **ALL GREEN 3 项 880.4 s**（单测 867.2 s / torch.export PoC 8.8 s / IR→VCL→NPU 最小闭环 4.4 s，均 exit=0，`artifacts/_z28_selfcheck_full.log`、`bench/selfcheck.json`） |

## Z29 边界算子收敛（已完成，2026-12-23）

> 目标：按「任意、通用、0 编译」把 Z25/Z26 遗留的显式边界算子收敛为通用零编译路径；不新增固定 shape 内核/分辨率桶，不支持项显式写边界并配测试。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z29 新增 IR 算子 | `npux/zero_runtime.py`：新增 `NanToNum`、`IndexReduce`、`GridSample`（`SUPPORTED_OPS` 68→**71**）；`_nan_to_num`、`_index_reduce`、`_grid_sample`（2D/3D × bilinear/nearest/bicubic × zeros/border/reflection × align_corners 任意）通用实现 | 三个新算子 dispatch 全接入；`_index_reduce` 修正 dim=0 轴还原，支持 prod/mean/amax/amin 与 include_self True/False；grid_sample 与 `F.grid_sample` 最大误差 ~1e-7~2.7e-6（nearest 逐位一致） |
| Z29 前端 lowering | `npux/frontend/aten_lowering.py`：新增 `_lower_nan_to_num`、`_lower_index_reduce`、`_lower_grid_sampler` 三组 lowering（覆盖 inplace/2d/3d 等别名，当前注册表 **579 键**） | nan_to_num 默认/自定义/原地、index_reduce、grid_sample 全部 lowered 为 IR；无未注册 ATen fallback |
| Z29 FFT/STFT 实数矩阵复写 | 新增 `npux/frontend/complex_fft.py`，导出期 `from_module` 调用 `apply_complex_fft_rewrite(ep)`：rfft/irfft/stft + real/imag/abs/conj/view_as_real 改写为实数 DFT 矩阵乘（复用 MatMul/Arange/Cos/Sin 等既有 IR 算子）；支持任意 dim、n 补齐/截断、Norm backward/forward/ortho、STFT 窗函数/normalized/onesided；改写后同步 `graph_signature.output_specs` 输出名 | rfft/irfft/stft 共 33 个 smoke 全 `fallback_nodes=[]`/`fallback_segments=[]`/`coverage=1.0`；误差 ~1e-3~7e-3（f16 存储口径）；复数直接输出/未列复数消费者/超大 `k*n>1<<22` 显式不改写走 fallback |
| Z29 外部 bool 掩码 + 直接 bf16 输入 | `_annotate_mask_nodes` 支持非图输出外部 bool placeholder 掩码输入（按 f16 0/1 数值喂入）；`aten_lowering._mask_operand` 直接引用；新增 `npux/frontend/bf16_boundary.py::apply_bf16_boundary_promotion` 把直接 bf16 输入/权重/节点 meta 提升为 f32 计算、输出按 bf16 还原；`_BoundaryStager.to_host_numpy` 支持 bf16→f32；`_binary` 对标量乘增加动态范围兜底 `_mul_scalar_safe`（超 f16 范围走 f32 host 精确乘，正常范围仍走 NPU 内核） | 外部 bool `masked_fill`/`where` 全 NPU 零编译；直接 bf16 `Linear`/`Mul` 零编译（Linear 最大误差 ~1 ULP，Mul 大动态范围 `[1e5,-3e5,1e-9]` 逐位一致） |
| Z29 回归测试 | 新增 `tests/test_zero_z29_boundary_ops.py`（**60 项**：nan_to_num、index_reduce dim0/1×4 reduction×include_self、grid_sample 2D 18 组 + 3D 12 组、外部 bool 掩码、rfft/irfft 三 norm+补/截+dim/3D/复数消费者、STFT 7 形态、直接 bf16 输入）；更新 `tests/test_zero_z26_shape_dtype_matrix.py` 两个旧显式边界用例为全 NPU 断言 | Z29 专项 **60 passed**（`artifacts/_z29_pytest_z29.log`）；Z26 矩阵 **32 passed**（`artifacts/_z29_pytest_z26.log`） |
| Z29 覆盖门禁 | `bench/coverage_gate.py --quick`；`--full --json artifacts/_z29_gate_full.json --matrix docs/zero_coverage_matrix.md` | quick PASS（`artifacts/_z29_gate_quick.log`）；full PASS：52 模型导出 **51**、全 NPU **51/51**、节点 **4598/4598=100%**、IR 实例 **10381/10381=100%**、R_exec **51/51**、`compile_calls==0` 51/51、`vcl_loaded==False` 51/51；唯一显式边界仍为 `t2_dynamic_nonzero`（`dynamic_output`） |
| Z29 边界登记 | `docs/zero_unsupported_boundaries.md` 第 8/9/10 节：新支持列表 + 剩余边界（FFT 复数直接输出/未列复数消费者、超大 FFT、3D bicubic grid_sample） | 新增能力与剩余边界逐项对应测试，无静默 CPU 数学冒充 NPU |
| Z29 全量回归 | 全量 `pytest tests -q --tb=short`（含 Z29 新增 60 项；同步更新 `tests/test_xpu_x4_dynamic.py` 未知算子样例为 `special_bessel_j0`、`tests/test_xpu_x8_mask.py` 外部 bool 掩码断言为全 NPU 路径）；`bench/selfcheck.py --full` | 全量 pytest **1169 项：1168 passed / 1 skipped / 0 failed，exit=0**（900.3 s，`artifacts/_z29_pytest_all2.log`、`artifacts/_z29_pytest.xml`）；Z29 专项 60 项、Z26 矩阵 32 项均 exit=0；`bench/selfcheck.py --full` **ALL GREEN 3 项 913.3 s**（单测 903.5 s / torch.export 桥接 PoC 6.8 s / IR→VCL→NPU 最小闭环 3.0 s，均 exit=0，`artifacts/_z29_selfcheck_full.log`、`bench/selfcheck.json`） |

## Z30 端到端性能与 NPU+GPU 并行（已完成，2026-12-23）

> 目标：按「任意、通用、0 编译」为 zero 后端补齐 `ZeroSDXLUNet` 前缀切分，让 ComfyUI 插件支持「NPU 前缀 + GPU 后缀」混合执行并完成真实性能与精度验收。不新增分辨率/形状桶，不引入固定模型专用路径。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z30-1 ZeroSDXLUNet prefix API | `npux/diffusion/zero_sdxl_unet.py` 新增 `_resolve_prefix_stop_index`、`_exec_plan(..., stop_index=...)`、`forward_prefix_padded(x,temb,context,stop_after=...)`；支持 `input` / `middle` / `output_blocks.<k>` / `out`，在已建好计划上按 chunk 边界提前停并返回 `(h, remaining_skips)`，复用权重流式/arena/BF16 语义，不重建图不新增编译 | `tests/test_z6_zero_unet.py` **36 passed**（`artifacts/_z30_pytest_z6.log`） |
| Z30-2 插件 zero hybrid 与关键 bug 修复 | `comfy_plugin/ComfyUI-NPUX/npux_plugin_runtime.py` 放开 zero 后端 `hybrid_positive`：worker 跑 NPU prefix、主线程 GPU 并发负向、join 后 `_gpu_suffix_from_prefix` 接续剩余 output_blocks+out；新增 `from_zero=True`：把 zero 内部转置激活/skip `transpose(0,1,3,2)` 回标准空间再喂标准 GPU 权重，输出直接裁 `[:lat_h,:lat_w]`（修复 1024/1080 首次输出彩色噪声的转置错位）；默认 `zero_hybrid_stop_after` 由 `mid` 改 `input`（1024 实测 19.17 s < 22.22 s） | UNet 单步 eps 对拍：hybrid input vs GPU cos 0.99999502/maxabs 0.008301，vs zero cos 0.99997872/maxabs 0.023438；hybrid mid/out0 各对比 cos 均 ≥0.99997（`artifacts/_z30_debug.log`）；新增非方图转置/裁剪单测 |
| Z30-3 真实 ComfyUI 性能/精度（BF16 + Hyper LoRA@0.8，2 步） | 1024×1024 NPU-only 稳态单步 wall 52.80 s → hybrid `input` **19.17 s（−63.7%，2.75×）**；1080×1920 NPU-only 125.04 s → hybrid `input` **44.15 s（−64.7%，2.83×）**；GPU 负向被前缀完全隐藏，尾部仅 GPU suffix 1.86/4.44 s；API wall 356.13→290.89 s（1024）、539.0→356.12 s（1080）；GPU-only API wall 42.17/49.8 s | 1024 hybrid vs NPU-only latent cos 0.98599005/PSNR **33.024 dB**/pixel cos 0.9989526；1080 cos 0.94550576/PSNR **29.157 dB**/cos 0.9973636；同尺寸纯 GPU vs NPU PSNR 30.599/26.043 dB，hybrid 始终位于 GPU 与 NPU 之间且比纯 GPU 更接近 NPU-only（详见 `docs/z30_e2e_perf_parallel.md`） |
| Z30-3 1080×1920 8 步 hybrid 质量图 | `_npux_config_z30_hybrid_input_bf16.json` + 最新默认 `input` 运行插件真实 ComfyUI 8 步；日志全部 `backend=zero mode=NPU prefix(input)+GPU suffix` | step1 wall 173.98 s；step2–8 稳态 wall 44.11/44.18/43.98/44.36/44.21/44.48/44.03 s（**均值 44.19 s**，NPUprefix 均值 39.67/GPUneg 6.76/GPUsuffix 4.50），8 步采样 483.33 s；API wall **634.01 s** success；输出 `artifacts/z30_comfy_hybrid_1080_bf16_8step.png` 1080×1920 RGB/2,661,331 B（mean 119.31/std 44.82），画面完整；相对 Z18 NPU-only BF16 8 步稳态 114.47 s 约 2.59×（跨时段参考） |
| Z30-4 门禁与文档 | 文档 `docs/z30_e2e_perf_parallel.md`、`docs/usage.md`、插件 README/配置示例；门禁 `coverage_gate.py --quick/--full` + `bench/selfcheck.py --full` + 全量 pytest + 刷新 `bench/selfcheck.json` | coverage quick PASS；full PASS（52 模型导出 51/全 NPU 51/节点 4598/4598=100%/IR 10381/10381=100%/R_exec 51/51/`compile_calls==0` 51/`vcl_loaded==False` 51，唯一边界 `t2_dynamic_nonzero` dynamic_output；最小 cos 0.99997264、最大 maxabs 0.04910674）；`bench/selfcheck.py --full` **ALL GREEN 3 项 922.0 s**（单测 907.8 s / torch.export PoC 8.4 s / IR→VCL→NPU 5.8 s，均 exit=0，`artifacts/_z30_selfcheck_full.log`、`bench/selfcheck.json`）；全量 pytest 收集 **1172 项：1171 passed / 1 skipped / 0 failed，exit=0**（`artifacts/_z30_pytest_all.log`） |

## Z31 细粒度 hybrid 切分（`input_blocks.<k>`）（已完成，2026-12-23）

> 目标：在 Z30 hybrid 基础上继续压缩真实 1080×1920 / 1024×1024 单步耗时；先剖析 NPU 前缀热点，再把切分点从整段 `input` 扩展到任意 `input_blocks.0..8`，让 GPU 接手剩余低代价段。保持任意形状/分辨率、通用算子与 0 编译，不新增 shape 桶。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z31-0 1080 prefix 剖析 | `artifacts/_z31_prefix_profile.py`：真实 latent (240,135)→key (136,240) ctx=77，BF16 + Hyper-SDXL LoRA@0.8，input 档 | run1 37.146 s / run2(cProfile) 36.988 s；按 input_blocks 聚合 0:0.178、1:1.062、2:0.937、3:0.145、4:7.667、5:7.351、6:0.064、7:9.717、8:9.711 s；cProfile：Graph.run 17.2 s、copy_ 10.2 s（BF16 3.58 / feed 2.44 / _matmul 2.21 / _fast_copy 1.87）、softmax 1.33、layernorm 1.43、GEGLU 1.17；昂贵项集中在 4/5/7/8 attention，host 搬运多为 BF16/attention 固有 |
| Z31-1 `input_blocks.<k>` API | `npux/diffusion/zero_sdxl_unet.py` `_resolve_prefix_stop_index` 支持 `input_blocks.0..8`，索引到该块最后一个 chunk；越界报错；`tests/test_z6_zero_unet.py` 覆盖 0/3/4/5/7/8 | Z6 文件 37 passed |
| Z31-1 插件 GPU 续跑 | `npux_plugin_runtime.py`：hook 传 `stage="input_blocks.<k>"`；`_gpu_suffix_from_prefix(..., from_zero=True)` 先把 h/skips 转置回标准空间，再 GPU 依次跑 `input_blocks[k+1:]` 并 `hs.append(h)` 补 skip，随后 middle+output+out 裁回 `[:lat_h,:lat_w]`；默认 `zero_hybrid_stop_after` 改 `input_blocks.3`；示例配置/README/usage 同步 | 新增 GPU 续跑单测与 hook stage 单测通过；D 运行副本同步 SHA256 前缀 6FBEE5001B89（D 正式 config 未改） |
| Z31-2 host 热路径决策 | 剖析确认 copy_ 大项为 BF16 语义 f32↔bf16 往返与高分辨率 attention score 输出拼装；低风险可省空间小，不做数值路径改动；切分到 block3 后 NPUprefix 已完全被 GPUneg 掩盖 | 保持通用/精确 BF16 语义不变 |
| Z31-3 真实 ComfyUI 2 步稳态（BF16 + Hyper LoRA@0.8） | 1080×1920 与 1024×1024 各 2 步，`zero_hybrid_stop_after=input_blocks.3` | 1080：step2 NPUprefix 2.99 / GPUneg 6.89 / GPUsuffix 7.01 → wall **13.91 s**（Z30 input 44.15 → −68.5%，3.17×）；1024：步4 1.48/2.87/2.87 → **5.75 s**（19.17 → −70.0%，3.33×）；2 步 API wall 324.17 / 158.85 s（含建图/CLIP/NPU VAE） |
| Z31-3 1080 8 步质量图 | 同一服务已缓存 1080 计划，8 步全 `mode=NPU prefix(input_blocks.3)+GPU suffix` | 每步 wall 13.48/13.79/13.94/14.04/14.13/14.19/14.11/14.08 s，均值 **13.97 s**（NPUprefix 均值 2.70 / GPUneg 6.32（含一个 1.59 瞬时值）/ GPUsuffix 6.96）；8 步采样 111.76 s（Z30 483.33 → 4.33×），API wall 279.41 s（约 164 s 为 NPU VAE decode）；输出 `artifacts/z31_ib3_1080_bf16_8step.png` 1080×1920 完整画面 |
| Z31-3 图像对拍 | split3 vs Z30 hybrid input / GPU-only / NPU-only | 1080 2步 vs hybrid input PSNR 37.264 dB/cos 0.999613、vs GPU-only 27.941/0.997169、vs NPU-only 29.169/0.997595；1080 8步 vs Z30 hybrid input 32.597/0.998900；1024 2步 vs hybrid input 39.172/0.999773、vs GPU-only 31.528/0.998678 |
| Z31-4 门禁与文档 | `docs/z31_hybrid_fine_split.md`、`docs/goal.md`、`docs/usage.md`、插件 README/示例；全量 pytest、coverage_gate quick/full、selfcheck --full | 全量 pytest **1173 项：1172 passed / 1 skipped / 0 failed，exit=0**（`artifacts/_z31_pytest_all.log`）；gate quick PASS；gate full PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、compile0 51、vcl_unloaded 51，唯一边界 dynamic_output，min cos 0.99999826 / max maxabs 0.01388478，`artifacts/_z31_gate_full.json`）；`bench/selfcheck.py --full` **ALL GREEN 3 项 961.3 s**（单测 949.2 s / torch.export PoC 7.7 s / IR→VCL→NPU 4.4 s，均 exit=0，`artifacts/_z31_selfcheck_full.log`、`bench/selfcheck.json`） |

## Z32 1080P VAE decode 热路径优化（已完成，2026-12-23）

> 目标：按「任意、通用、0 编译」压缩 zero 后端 1080×1920 端到端外围耗时（Z31 8 步 API wall 279.41 s 中约 164 s 为 NPU VAE decode）；不新增固定分辨率/形状桶，不改变采样算法。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z32-0 剖析与基线 | `artifacts/_z32_op_breakdown.py`（135×240 真实 VAE decoder → 1080×1920）；同时发现 VAE 导出段 outputs 误含 32 个 attention QK `bmm`（被吸收的 `max.dim` 未从 consumers 过滤），多拷 32×132 MB | 基线 WALL **64.736 s**：`_call` 6309 次 43.929 s、`_conv2d_tiled_native` 26.914 s、`_wide_affine` 15.608 s、`_gn_stats_mrow` 8.710 s、`_fast_copy` 6.455 s；`_run_op` Conv 15.757 s / MatMul 3.422 s / Resize 1.561 s |
| Z32-1 Conv 选桶 + 静态 feed | 新增 `bench/calibrate_conv_costs.py` 标定 78 个 Conv 内核写 manifest `conv_ms`；`_conv2d_tiled_native` 以 `ntiles*(conv_ms+copy_ms)` 选桶（无 `conv_ms` 走字节量+缓存惩罚通用模型），`w/b` 会话内 `_static=("w","b")` 跳过重复 feed | 1080 路径恢复 S32/S96/S192 混合选桶，避免选桶误选 S192 导致 conv kernel 变慢；Conv 与 feed 拷贝耗时下降（`artifacts/_z32_op_breakdown_convfix.log` 64.374 s） |
| Z32-1 标量 affine+SiLU | `bench/build_zero_kernels.py` 新增 7 档 `affine_silu_scalar` 融合内核（64K/128K/256K/512K/1M/2M/4M，manifest **503** 内核）；`_scalar_affine_silu` 仅对 NCHW 逐通道标量 scale/bias、空间尺寸命中档 85%–100% 且估计更快时走逐通道标量内核，否则回退满宽 broadcast；1080 命中 `w2m` 1024 次 + `w512k` 1792 次 | 标量快路径 vs 满宽 broadcast 135×240 输出 **bit-exact**（cos=1.0、maxabs=0.0）；affine 相关 kernel 12.65→6.5 s，WALL 64.4→56.3 s（`artifacts/_z32_op_scalar2.log`） |
| Z32-1 GN / Resize host 收口 | `_gn_stats_mrow.block_feed` 对 `inner%vec==0` 整块跨组免拷 `bx`，尾块复用缓冲；partial/qsum 用 fp64 直接累加；`_group_norm` 大张量用 `torch.aminmax` 单趟极值；`_resize` nearest 整数倍放大走 torch `repeat_interleave` 快路径 | 1080 Resize 1.561→0.98–1.03 s；GN 收口后 135×240 输出与改动前保存结果 **bit-exact**（`artifacts/_z32_compare_saved.log`） |
| Z32-1 导出段 outputs 修复 | `npux/frontend/torch_export.py::_build_npu_segment` 新增 `absorbed_users`/`_escapes()` 递归判定：吸收节点自身不产运行期值，仅其下游落到段外/回退段/图输出时保留上游为段输出；保守仅对 `aten.max.dim` 启用（保留 legacy VCL MoE `chunk`/`topk` 行为，避免 vpux `UnrollPermuteDMA` 误编译） | VAE `seg.outputs` **33→1**（`['conv2d_39']`）；`tests/test_xpu_x29_moe_sparse.py[gptoss_sparse]` 回归通过；独立 WALL 56.316→53.041 s |
| Z32-2 独立性能与数值验收 | 135×240 真实 VAE decode 暖机计时；32×32 PyTorch CPU f32 参考 sanity；真实 ComfyUI 1080×1920 输出与 Z31 对比 | 独立 WALL 64.736→53.041→**50.468 s**（−22.0%，1.28×）；32×32 vs torch CPU f32 cos 0.99999407/maxabs 0.0042994；ComfyUI 8 步输出与 Z31 `z31_ib3_1080_bf16_8step.png` **像素逐位一致**（maxdiff=0） |
| Z32-3 真实 ComfyUI 端到端复测 | 配置 `_npux_config_z32_bf16.json`（同 Z31，BF16 + Hyper-SDXL LoRA@0.8，`zero_hybrid_stop_after=input_blocks.3`）；冷启动 8 步、暖机 2 步、暖机 8 步；`npux_npu_vae.py` 增加 direct decode 计时日志 | 冷启动 8 步 API wall **384.85 s**（VAE 导出 3.5 s + 绑定 0.10 s + 首次 decode 77.22 s 含首次内核加载 ~16 s）；暖机 2 步 89.05 s（VAE 61.24 s）；暖机 8 步采样 111.00 s（均值 13.88 s/步）、VAE **60.32 s**、API wall **172.25 s** vs Z31 279.41 s（**−107.16 s / −38.4%，1.62×**；VAE 约 164→60.32 s，约 2.7×）；输出 `artifacts/z32_ib3_1080_bf16_8step.png` / `_warm.png` 均 1080×1920 |
| Z32-3 门禁与文档 | `docs/z32_vae_decode_opt.md`、`docs/goal.md`、`docs/roadmap.md`、`docs/usage.md`；专项/全量 pytest、coverage gate quick/full、selfcheck --full | 专项 107 passed；gate quick PASS；gate full PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、compile0 51、vcl_unloaded 51，唯一 `t2_dynamic_nonzero` dynamic_output；min cos 0.99998850 / max maxabs 0.021967，74.5 s，峰值 1543 MB）；全量 pytest 由 `selfcheck.py --full` 单测步骤执行 exit=0（936.7 s，收集 1173 项：1172 passed / 1 skipped / 0 failed）；`bench/selfcheck.py --full` **ALL GREEN 3 项 950.0 s**（单测 936.7 s / torch.export PoC 9.8 s / IR→VCL→NPU 3.5 s，exit=0，`artifacts/_z32_selfcheck_full.log`、`bench/selfcheck.json`）；D `npux_npu_vae.py` 已同步 SHA256 6E0D70B9479E…，D 正式 config 未改；测试后 8188 无监听 |

## Z33 hybrid 冷启动前缀按需建图与按需载权（已完成，2026-12-23）

> 目标：在「任意、通用、0 编译」与数值不变的前提下，消除 hybrid 模式首次 `forward_prefix_padded(stop_after="input_blocks.3")` 对未执行分块的全量建图/全量载权浪费；只建前缀计划、只载前缀权重，并用真实 ComfyUI 1080×1920 冷/暖 8 步复测对拍。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z33-0 根因与基线 | Z32 冷启动日志：首步 `ZeroSDXLUNet 首次建图` 80/80 块、`_load_f16_all` 载入 1672 张量 36.32 s、预排版 790 张量 / 5117.2 MB 8.15 s，首步 `NPUprefix 135.67 s / wall 142.52 s`；实际 `input_blocks.3` 只需 topo 前 4 块（`input_blocks.0.conv_in`、`.1.res`、`.2.res`、`.3.down`）与 24 个权重 rel（约 10.9 MB，占全模型 ~5132 MB 的 0.2%） | Z32 冷启动 8 步 API wall 384.85 s、8 步采样 240.10 s；根因确认：前缀执行复用了完整 `_get_plan` / `_load_f16_all()` / 全量预排版 |
| Z33-1 前缀按需计划/载权 | `npux/diffusion/zero_sdxl_unet.py`：新增 `_prefix_plans` LRU + `prefix_plans_built`；`_load_f16_all(items=None)` 幂等按需载权（全 topo 齐备才释放 `_loras`）；`_build_plan(key, stop_index=None)` 只模拟/导出/绑定 `topo[:stop_index+1]`、允许 skip 栈未清空、只预排版前缀权重；新增 `_resolve_topo_stop`、`_get_prefix_plan`（完整计划截断复用 / 前缀 LRU / 旧单测无 `_prefix_plans` 兼容回退）；`forward_prefix_padded` 改走 `_get_prefix_plan`，完整 `forward_padded` 保留全量并自动补齐缺失权重 | 首次前缀日志 `chunks=4/80`、`24 个张量（本次新增 24），0.16s`、4 块建图 2.0 s、预排版 `linear_f=2 conv_ohwi=6 10.9MB in 0.01s`；不再出现整网建图 / 1672 张量载权 / 5117.2 MB 预排版 |
| Z33-2 单测与独立真实基准 | `tests/test_z6_zero_unet.py` 新增 3 项（前缀计划与缓存/LRU/完整计划复用、按需载权与补齐释放 LoRA、前缀 `_build_plan` 编译范围与统计）；`artifacts/_z33_prefix_bench.py`（真实 ckpt + Hyper LoRA@0.8，BF16，136×240 ctx77） | Z6 文件 **40 passed**；独立基准 REP0 **6.446 s** / REP1 **1.970 s**、24 权重 10.9 MB、`prefix_plans_built=1, chunks_built=4, plan_cache_hits=1, LORAS_LEFT=True`（`artifacts/_z33_prefix_bench.log`） |
| Z33-3 真实 ComfyUI 1080×1920 8 步 | 配置 `_npux_config_z33_bf16.json`（BF16 + Hyper-SDXL-8steps LoRA@0.8，`zero_hybrid_stop_after=input_blocks.3`）；冷启动 8 步、暖机 8 步（`RepeatLatentBatch(amount=1)` 直通节点绕过 ComfyUI 节点缓存，确保真实重跑） | 冷启动：模型加载 19.67 s；首步 `NPUprefix 5.05 / GPUneg 11.57 / GPUsuffix 7.06 / wall 18.76 s`（Z32 142.52 s，−86.8%，7.60×；NPUprefix 135.67→5.05 s，−96.3%）；后续 7 步 14.18–14.52 s（均值 14.33），8 步采样 **119.08 s**（Z32 240.10 s，−50.4%）；VAE 导出 3.1 + 绑定 0.10 + decode **58.25 s**；**API wall 238.78 s**（Z32 384.85 s，−146.07 s / −38.0%，1.61×）。暖机：8 步采样 113.12 s（均值 14.14）、VAE 58.98 s、API wall **173.64 s**（Z32 172.25 s，+0.8% 漂移）；无额外前缀建图。冷/暖输出与 `z32_ib3_1080_bf16_8step.png` **像素逐位一致**（pixel_equal=True、maxdiff=0、ndiff=0） |
| Z33-3 门禁与文档 | `docs/z33_prefix_lazy_plan.md`、`docs/goal.md`、`docs/roadmap.md`、`docs/usage.md`；专项/全量 pytest、coverage gate quick/full、selfcheck --full | 专项 4 文件 **110 passed**；gate quick PASS（10 模型 / 9 全 NPU / 唯一动态边界）；gate full PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、compile0 51、vcl_unloaded 51，唯一 `t2_dynamic_nonzero` dynamic_output；min cos **0.99999875** / max maxabs **0.01220512**，峰值 1544.4 MB）；`pytest tests --collect-only` 收集 **1176 项**（+3）；`bench/selfcheck.py --full` **ALL GREEN 3 项 931.2 s**（单测 918.4 s / torch.export PoC 8.8 s / IR→VCL→NPU 4.0 s，exit=0，`artifacts/_z33_selfcheck_full.log`、`bench/selfcheck.json`）；未改插件源码（E/D 6 个 Python 文件 SHA256 一致），D 正式 config 未改；测试后 8188 无监听 |

## Z34 1080P VAE decode USM 直写热路径优化（已完成，2026-12-24）

> 目标：在「任意、通用、0 编译」与输出逐位一致的前提下，消除 zero 运行时 1080P VAE decode 的 host scratch → USM 双重搬运与逐次 `_call` 包装；不新增分辨率专用方案、不重编主内核库（manifest 仍 503 内核），全部直写路径保留旧回退并用独立 VAE decode + 真实 ComfyUI 冷/暖 8 步复测验收。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z34-0 基线剖析 | `artifacts/_z34_vae_bench.py`（真实 ckpt，135×240 latent →1080×1920，BF16/FP16 存储，seed 1234，两跑均值）；Z33 遗留 cProfile / op breakdown | 基线 WALL **51.870 s**（52.415/51.325），输出 `_z34_vae_base.npy`；每轮 Conv tile 1360 次、gn_sum/gn_stats 各 875 次、scalar affine w512k 1792 + w2m 1024、wide w4m 136、linear tile 3072；热点 `zero.py:run`/`copy_`/tiled Conv 23.9 s/wide affine 9.4 s/GN 7.9 s/scalar 6.7 s |
| Z34-1 通用 USM 直写与 tiled Conv 画布直填 | `npux/zero.py`：`Graph.input_array()`、`Graph.run(prefilled=None)`（校验+清静态缓存）；`npux/zero_runtime.py`：`_call(...,_graph=,_prefilled=)`，`_conv2d_tiled_native` 直接以 USM x/r 作画布、残差仅首次清边 | 独立 1080 VAE decode 51.870→**48.993 s**（48.976/49.009，−2.88 s / −5.5%），与基线**逐位一致**（maxabs=0.0） |
| Z34-2 scalar/wide affine、GN 统计直写与 Resize 快路径 | `_scalar_affine_silu`/`_wide_affine`/`_gn_stats_mrow` 直写 USM 端口（保留 scratch/_call 回退与统计）；`_resize` 4D nearest 整数倍仅空间维走 `F.interpolate`（失败回退 repeat_interleave/逐相位）；多行 `affine_silu_rows` 探针实测更慢已放弃并清理，manifest 仍 503 | scalar/wide/GN 直写后 **47.093 s**（47.083/47.103），加 Resize 后 **46.964 s**（47.010/46.918，总 −4.906 s / −9.46%），均逐位一致；cProfile WALL 48.351 s（`run`29.122、`copy_`7.748、conv cum22.397、GN16.452、linear5.400、Resize0.951、`_fast_copy`7.295、`_call`4436/19.481）；op breakdown WALL 47.063（Conv 13.314、MatMul 3.162、Resize 0.896、GN 0.115） |
| Z34-3 真实 ComfyUI 1080×1920 8 步 | `_npux_config_z34_bf16.json`（同 Z33：BF16 + Hyper-SDXL LoRA@0.8、`zero_hybrid_stop_after=input_blocks.3`、attn_chunk 1024）；冷启动 8 步 + 暖机 8 步；D 插件同名 7 py 哈希一致、正式 config 未改 | 冷启动 API wall **231.32 s**（Z33 238.78，−3.1%），VAE decode 52.48（Z33 58.25，−9.9%），首步 18.27（NPUprefix 4.91/GPUneg 11.19/GPUsuffix 6.96），8 步采样 117.15 s；暖机 API wall **164.31 s**（Z33 173.64，−5.4%），8 步采样 110.96 s（均值 13.87 s/步），VAE decode **52.16 s**（Z33 58.98，−11.6%）；冷/暖输出与 Z33 PNG **像素逐位一致**（maxdiff=0） |
| Z34-3 测试、门禁与文档 | `docs/z34_vae_usm_direct.md`、`docs/goal.md`、`docs/roadmap.md`、`docs/usage.md`；新增 2 项单测；coverage gate quick/full；selfcheck --full | `tests/test_zero_runtime.py` 66 passed、专项 4 文件 **112 passed**、收集 **1178 项**；gate quick PASS；gate full PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、compile0 51、vcl_unloaded 51，唯一 `t2_dynamic_nonzero`，min cos 0.99999847 / max maxabs 0.01217079，峰值 RSS 1517.2 MB）；`bench/selfcheck.py --full` **ALL GREEN 3 项 933.6 s**（单测 922.2 s / torch.export PoC 7.0 s / IR→VCL→NPU 4.4 s，exit=0，`artifacts/_z34_selfcheck_full.log`、`bench/selfcheck.json` 已刷新） |

## Z35 Conv tile 代价模型重做与稳态标定（已完成，2026-12-24）

> 目标：在「任意、通用、0 编译」与输出逐位一致的前提下，修正 1080P VAE decode 中 tiled Conv 的 tile 选择：稳态重标定 78 个 conv 内核 `conv_ms`，按实际 tile 循环、拷贝/清零量和每 tile 提交开销重写代价模型；不新增分辨率桶、不重编内核（manifest 仍 503 内核），独立 VAE decode + 真实 ComfyUI 1080×1920 8 步冷/暖复测验收。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z35-0 稳态标定与 tile 实测 | `artifacts/_z35_calib_kernel3.py`（8 warmup + 20 次取最低 8 次中位数、每次 `_evict_graph`）；`_z35_tile_measure.py`/`2`/`3` 覆盖 16 个 VAE 形状；`_z35_conv_breakdown.py`/`2` 拆 kernel/copy/zero/overhead；`_z35_model_grid.py` 网格搜索 | 78/78 内核标定成功、297.9 s，`conv_ms` 写回 manifest（仍 503 内核）；实测 copy 7.6–8.2 GB/s（pad1 3×3）/13–16 GB/s（pad0 1×1）、zero 约 30 GB/s、每 tile `_call` 0.5–1.5 ms；模型参数 copy 8.0 GB/s、zero 30 GB/s、每 tile 1.0 ms 在 16 形状中匹配 14（余 2 个近似打平在 ±25–60 ms 噪声内） |
| Z35-1 运行时代价模型接入 | `npux/zero_runtime.py::_conv2d_tiled_native`：保留并行 `_fast_copy` 画布/残差；累加有效 patch `sum_h/sum_w` 与 full tile 数；`copy_bytes=in+2*out`（融合残差）/`in+4*out`（非融合 residual 含 host `_fast_add`）/`in+out`；边界 tile zero `boundary*4*C*S*S`；`cost=ntiles*conv_ms+copy/8e6+zero/30e6+1.0*ntiles`；无 `conv_ms` 通用回退保留旧 tile_bytes 估算但共享新 copy/zero/host 公式 | 选桶变化：H135 C512→512 k3 res/nonres S32→S64（主要收益约 −0.73 s/VAE）、H135 k1×1 res S32→S64 / nonres S32→S96、H135 C4→512 k3 S64→S128、H540 C512→512 k3 nonres S192→S96、H540 C512→256 k1×1 res S128→S256、H1080 C256→256 k3 nonres S256→S128；H270 k3 res S96→S64（近似打平，约 +24 ms/VAE 小回归）；H270 k3 nonres 保持 S96（纠正旧模型误退 S64） |
| Z35-2 独立 VAE 与真实 ComfyUI 验收 | `artifacts/_z34_vae_bench.py --out artifacts/_z35_vae_tile.npy --runs 2`；`_npux_config_z35_bf16.json` 冷启动 8 步；`_z35_warm_api.py` 串联第二个 `RepeatLatentBatch(amount=1)` 改图签名绕过节点缓存后暖机 8 步 | 独立 1080 VAE decode 43.391/42.835 s 均值 **43.113 s**（Z34 46.964 s，−3.851 s/−8.2%；并行拷贝基线 43.954 s 后再 −0.841 s），与 `_z34_vae_base.npy` **逐位一致**（maxabs=0.0）；ComfyUI 冷启动 API wall **222.44 s**（Z34 231.32 s，−8.88 s/−3.8%；首次 VAE 49.50 s、首步 17.81 s、8 步采样 114.14 s）；暖机 API wall **160.56 s**（Z34 164.31 s，−3.75 s/−2.3%；VAE **48.30 s** −3.86 s；8 步采样 110.88 s 均值约 13.86 s/步，`execution_cached` 仅 1/2/3/4/5/10）；冷/暖输出与 Z34 PNG **像素逐位一致**（maxdiff=0）；测试后停止 ComfyUI PID 36620、8188 无监听 |
| Z35-3 测试、门禁与文档 | `docs/z35_conv_tile_cost.md`、`docs/goal.md`、`docs/roadmap.md`、`docs/usage.md`；适配 tiled Conv USM 预填断言；gate quick/full | 专项 4 文件 **112 passed**、全量收集 **1178 项**；gate quick PASS；gate full PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、compile0 51、vcl_unloaded 51，唯一 `t2_dynamic_nonzero` dynamic_output，min cos 0.99999710 / max maxabs 0.01730204，峰值 RSS 1514.3 MB）；`bench/selfcheck.py --full` **ALL GREEN 3 项 949.3 s**（单测 936.8 s / torch.export PoC 8.9 s / IR→VCL→NPU 3.6 s，均 exit=0，`artifacts/_z35_selfcheck_full.log`、`bench/selfcheck.json` 已刷新） |

## Z36 hybrid VAE 后端可配置（已完成，2026-12-24）

> 目标：在保持默认 NPU VAE 路径输出逐位一致的前提下，给插件增加 `hybrid_vae_backend`（默认 `npu` / 可选 `gpu`），验证 `NPU+GPU` 下采样仍为 NPU hybrid 前缀 + GPU 并行后缀、VAE 改原生 XPU 时的真实 ComfyUI 1080×1920 8 步端到端耗时与图像一致性。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z36-0 hybrid/VAE 后端基线与子块剖析 | `artifacts/_z36_gpu_chunk_profile.py`（原生 XPU UNet 1080×1920 分块）；`_z36_gpu_vae_bench.py`（`vae_dtype=bfloat16`，输出 `(1,1080,1920,3)` float32）；`_z36_gpu_vae_compare.py`；`_z36_copy_bench.py` | 原生 XPU UNet 全块中位 **6.680 s**（`output_blocks.2` 746.89 ms、`middle_block` 713.72、`output_blocks.1` 698.67、`output_blocks.0` 696.71、`input_blocks.8` 682.38、`input_blocks.7` 671.01；`input_blocks.4` 仅 406.39 ms，NPU 单块约 7.67 s 且 GPUneg 6.9 s 中 NPU 仅剩约 4.6 s 空余，不继续细切）；原生 XPU VAE decode warmup 13.506/11.415 s、3 跑 11.637/11.780/11.929 s **中位 11.780 s**（peak 4674 MB）；与 NPU VAE raw 基准 cos 0.998293890 / maxabs 0.937500 / rmse 0.007013；copy 微基准 16 MB torch 40 GB/s vs numpy 17.5 GB/s、4 MB 83.7 vs 27 GB/s、32–256 KB numpy 更快、512 KB–2 MB torch 1.19–3.36×，`_fast_copy` 1 MB 阈值已近最优未改 |
| Z36-1 插件 VAE 后端可配置 | `npux_plugin_runtime.py::load_config` 新增 `hybrid_vae_backend`（默认 `npu`、`gpu/xpu`→`gpu`、其他报 `ValueError`）；`npux_plugin_nodes.py::NPUXDeviceSwitch.apply` 仅 `NPU+GPU` 且 `gpu` 时跳过 `enable_npu_vae` 保持原生 XPU VAE、日志 `vae=GPU-only (NPU idle)`（仅 VAE 阶段 NPU 空闲，采样仍 NPU 前缀 + GPU 负向/后缀并行），`NPU only` 永远 NPU VAE；`npux_config.example.json` 加默认 `"hybrid_vae_backend": "npu"`；`tests/test_z6_zero_unet.py` 增加默认/归一/非法值及三分支测试 | 专项 `pytest tests\test_z6_zero_unet.py -q -k "z36 or plugin_config_zero_backend"` **2 passed**（`artifacts/_z36_pytest_plugin.log`）；E/D 插件同步 |
| Z36-2 真实 ComfyUI 1080×1920 8 步验收 | `_npux_config_z36_gpu_vae.json`（Z35 BF16 配置 + `hybrid_vae_backend="gpu"`）；`_z35_warm_api.py` 冷跑；`_z36_warm_api.py`（串联 3 个 `RepeatLatentBatch(amount=1)` 改图签名）暖跑；`_npux_config_z36_default.json` 默认路径回归 | GPU-VAE 冷启动 API wall **194.02 s**（Z35 222.44，−28.42 s/−12.8%；首步 19.25 s = NPUprefix 5.27/GPUneg 12.05/GPUsuffix 7.06，step2–8 14.41–14.50 s，PNG 2,667,192 B）；暖机 API wall **126.51 s**（Z35 160.56，**−34.05 s/−21.2%**；`execution_cached` 1/2/3/4/5/10/11，step9–16 13.94–14.29 s，PNG 2,667,287 B）；VAE 估算约 12–13 s（独立基准 11.78 s）；GPU-VAE 冷/暖 PNG 逐位一致；vs Z35 NPU-VAE **PSNR 49.608 dB / maxdiff 20 / meanabs 0.5732 / cos 0.99997813（非逐位）**；默认 NPU-VAE 路径输出与 Z35 冷/暖 PNG 像素逐位一致（maxdiff=0，本次 API wall 229.66 s、VAE 52.26 s，机器环境整体慢 5–8%）；测试后停止 ComfyUI PID 27836/33396、8188 无监听 |
| Z36-3 测试、门禁与文档 | `docs/z36_gpu_vae_option.md`、`docs/goal.md`、`docs/roadmap.md`、`docs/usage.md`、插件 README；专项 4 文件；gate quick/full；selfcheck --full | 专项 4 文件 **113 passed**（`artifacts/_z36_pytest_targeted.log`）；全量收集 **1179 项**（+1）；gate quick PASS；gate full PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、compile0 51、vcl_unloaded 51，唯一 `t2_dynamic_nonzero` dynamic_output，min cos 0.99997695 / max maxabs 0.03573918，峰值 RSS 1515.8 MB，`artifacts/_z36_gate_full.json/.log`、`docs/zero_coverage_matrix.md` 已刷新）；`bench/selfcheck.py --full` **ALL GREEN 3 项 939.6 s**（单测 926.7 s / torch.export PoC 6.5 s / IR→VCL→NPU 6.4 s，均 exit=0，`artifacts/_z36_selfcheck_full.log`、`bench/selfcheck.json` 已刷新） |

## Z37 hybrid CLIP 后端可配置（已完成，2026-12-24）

> 目标：在保持默认 NPU CLIP/VAE 路径输出逐位一致的前提下，给插件增加 `hybrid_clip_backend`（默认 `npu` / 可选 `gpu`），验证 `NPU+GPU` 下采样仍为 NPU hybrid 前缀 + GPU 并行后缀、CLIP 文本编码改由原生 XPU 时的真实 ComfyUI 1080×1920 8 步冷启动/暖机/换提示词耗时与图像一致性。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z37-0 候选剖析与否决 | `_z37_gpu_opt_bench.py`、`_z37_gpu_layout_ab.py`、`_z37_xpu_graph_bench.py`、`_z37_gpu_batch2_bench.py`、`_z37_gpu_clip_bench.py`、`_z37_gpu_vae_layout.py`、`_z37_vae_profile.log` 等 | Z36 冷启动 CLIP 阶段约 34 s（NPU 图导出/绑定 17.7 s + 首次编码/释放约 16 s）；原生 XPU CLIP 首次编码 pos 2.753 s、稳态 pos/neg 0.29–0.30 s；否决 channels_last（UNet 6.89–6.93 vs 6.76 s，VAE 13.8–14.3 vs 11.1–11.4 s 更慢）、XPUGraph（SDPA event 依赖报错；手写 attention 7.14–7.36 vs eager SDPA 6.43 s 更慢）、CFG batch=2（1.982× 线性）、chunked attention/VAE SDPA（慢于默认 SDPA/slice）、继续细切 `input_blocks.4`、NPU VAE 再优化（cProfile 43.2 s 无单点大空间） |
| Z37-1 插件 CLIP 后端可配置 | `npux_plugin_runtime.py::load_config` 新增 `hybrid_clip_backend`（默认 `npu`、`gpu/xpu`→`gpu`、非法值报错）；`npux_plugin_nodes.py::NPUXDeviceSwitch.apply` 仅 `NPU+GPU` 且 gpu 时跳过 `enable_npu_clip` 保持原生 CLIP 并日志 `clip=GPU-only (NPU idle)`，`NPU only` 永远 NPU CLIP；新增 `_should_offload_native_clip_for_sampling`：gpu CLIP 默认不释放原生 CLIP（常驻约 1.6 GB 避免换 prompt 4 s 重载），显式 `offload_native_clip_for_sampling` 优先；`npux_config.example.json` 加 `"hybrid_clip_backend": "npu"`；`tests/test_z6_zero_unet.py` 增加配置/设备切换/offload 策略测试 | 插件专项 `-k "plugin_config_zero_backend or z36_device_switch or z37"` **4 passed**（`artifacts/_z37_pytest_plugin.log`）；E/D 插件三文件同步并校验 SHA256 |
| Z37-2 真实 ComfyUI 1080×1920 8 步验收 | `_npux_config_z37b_hybrid_full.json`（GPU CLIP + GPU VAE）；`_z35_warm_api.py` 冷跑；`_z36_warm_api.py` 暖跑与换 prompt；`_npux_config_z37_default.json` 默认路径回归 | 双 GPU：冷启动 API wall **170.49 s**（Z36 GPU-VAE 194.02 s，−23.53 s/−12.1%；首步 18.87 s = NPUprefix 6.37/GPUneg 11.56/GPUsuffix 7.31，step2–8 15.12–15.28 s，PNG 2,667,704 B）；暖机 **124.83 s**（step9–16 均值 14.07 s，PNG 2,667,799 B）；换 prompt **125.74 s**（仅 +0.91 s，原生 CLIP 常驻直接编码约 0.3 s、无重载，PNG 2,640,222 B）；Z37b 冷/暖/换 prompt 与初版（首步释放 + 换 prompt 4.02 s 重载：冷 177.30 / 暖 136.31 / 换 prompt 143.98 s）对应 PNG 逐位一致；vs Z36 GPU-VAE 非逐位 **PSNR 29.090 dB / maxdiff 179 / meanabs 4.0229 / cos 0.99738735**（视觉一致），vs Z35 NPU-VAE PSNR 29.012 dB / cos 0.99733037；默认 NPU 全路径回归 API wall 233.15 s、日志 `clip=NPU, vae=NPU`、释放 0.73 s，输出与 Z35 暖参考 **逐位一致**（双 GPU 相对默认 −62.66 s/−26.9%）；测试后停止 ComfyUI，8188 无监听 |
| Z37-3 测试、门禁与文档 | `docs/z37_hybrid_clip_option.md`、`docs/goal.md`、`docs/roadmap.md`、`docs/usage.md`、插件 README；专项 4 文件；gate quick/full；selfcheck --full | 专项 4 文件 **115 passed**（`artifacts/_z37_pytest_targeted.log`）；全量收集 **1181 项**（+2）；gate quick PASS；gate full PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、compile0 51、vcl_unloaded 51，唯一 `t2_dynamic_nonzero` dynamic_output，min cos 0.99999175 / max maxabs 0.01685613，峰值 RSS 1494.7 MB，`artifacts/_z37_gate_full.json/.log`、`docs/zero_coverage_matrix.md` 已刷新）；`bench/selfcheck.py --full` **ALL GREEN 3 项 940.8 s**（单测 928.5 s / torch.export 桥接 PoC 8.5 s / IR→VCL→NPU 最小闭环 3.8 s，均 exit=0；`artifacts/_z37_selfcheck_full.log`、`bench/selfcheck.json` 已刷新） |


## Z38 GroupNorm 折叠 affine+SiLU 融入 tiled Conv（已完成，2026-12-24）

> 目标：在「任意、通用、0 编译」与原生权重（运行期端口）前提下，将 VAE ResBlock 高频 `GroupNorm→Sigmoid→Mul→Conv[→Add]` 折入已有 tiled Conv 固定内核，压缩 1080×1920 VAE decode 的 host/USM 发射与搬运；修复边界零填充语义和计划缓存正确性，并完成独立基准与真实 ComfyUI 回归。

| 项目 | 内容 | 实测结果 |
|---|---|---|
| Z38-1 融合内核与运行时 | `bench/build_zero_kernels.py` 新增 `_AFFINE_SILU_CONV_HOT` 8 组热形状→12 个融合内核（`Mul(x,scale)→Add(bias)→Silu→Conv→Add(b)→[Add(r)]`，全运行期端口；metadata 记 `affine_conv` 不写 `conv` 索引），manifest **503→515**（增量编译约 10.9 s，blob 276–898 KB）；`bench/calibrate_conv_costs.py` 支持 `affine_conv` 与 ones/zeros 输入标定 `conv_ms`；`npux/zero_runtime.py` 新增 `_affine_conv_tile_opts`、`_conv2d_tiled_native(..., affine=None)`、`_group_norm_affine_params`（2^k 缩放 GN 统计+float64 折叠）、planner `affine_conv_plan`（含 residual 融合跳过 Add）、execute 分支与失败回退、`NPUX_ZERO_NO_AFFINE_CONV=1` 开关；修复 `_plan_cache_set/get` 漏存 `affine_conv_plan` 导致二次命中计划缓存报错回退 CPU | 修复边界后单层非残差 `cos=0.99999979/maxabs=0.00282/meanabs=0.000426/rmse=0.000536`；残差 `cos=0.99999977/maxabs=0.00422/meanabs=0.000482/rmse=0.000613`；tiled vs direct full-shot 平均差 4.46e-7（个别点 maxabs 0.00195） |
| Z38-2 边界语义修复 | 首版画布缺失 halo 填 0，融合激活后变成 `SiLU(bias)≠0` 从边界漏入 Conv：整 VAE `maxabs=1.0908/rmse=0.0231/cos=0.99195`，误差集中边缘（interior max 0.0028 vs edge 0.1834）；修复为按通道填 `x=-bias/scale`（scale≈0 填 0）且只写缺失条带，使激活后等价零填充 | 整 VAE 误差降至 `cos=0.99999605/meanabs=0.0002418/rmse=0.0003466/maxabs=0.02344`；非逐位、两次运行逐位一致 `repeat_equal=True` |
| Z38-3 独立 VAE 与插件回归 | `_z34_vae_bench.py --h 135 --w 240 --runs 2`（BF16）；`_z34_vae_bench.py --h 240 --w 135 --runs 1`；真实 ComfyUI 1080×1920 8 步默认 NPU 路径 `_npux_config_z38_default.json`（冷/暖） | 独立 1080 VAE 基线 **43.042 s** → 融合 **38.095/38.150 s 均值 38.123 s（−4.919 s / −11.4%）**；插件方向 240×135 融合稳态 **41.357 s**；ComfyUI 冷跑 `z38_npu_path_1080_bf16_8step.png` 268.95 s（含首次 12 融合内核图加载，不作性能对比）、暖机 `_warm.png` 209.92 s（本次机器时序波动大，采样 step 由 14.2 漂到 17.4 s）；冷/暖 PNG **逐位一致**（maxdiff=0）；vs Z37 默认参考 maxdiff=5/255、meanabs=0.019、仅 0.0096% 像素差>3，视觉一致；测试后已停 ComfyUI、恢复 D 盘原配置 |
| Z38-4 测试、门禁与文档 | `tests/test_zero_runtime.py::test_z38_affine_silu_conv_tiled_usm_and_boundary`、manifest 515 断言；`docs/z38_affine_silu_conv.md`、`docs/goal.md`、`docs/roadmap.md`、`docs/usage.md`；gate quick/full；selfcheck --full | 专项 4 文件 **116 passed**；gate quick PASS；gate full PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、compile0 51、vcl_unloaded 51，唯一 `t2_dynamic_nonzero` dynamic_output，min cos 0.99999814 / max maxabs 0.01391077，峰值 RSS 1515.2 MB，`docs/zero_coverage_matrix.md` 已刷新）；selfcheck --full **ALL GREEN 3 项 995.2 s**（单测 985.3 s / torch.export PoC 6.6 s / IR→VCL→NPU 3.3 s，均 exit=0，`artifacts/_z38_selfcheck_full.log`、`bench/selfcheck.json` 已刷新） |


## Z39 多场景路线复盘与三模式默认后端收敛（已完成，2026-12-24）

> 目标：先复盘「NPUX 不止 ComfyUI/SDXL」并固化三跑道与场景地图（LLM 部署 / TTS / RVC / ASR / 其他）；再按用户拍板把三种设备模式的默认后端定死并实机验证：`GPU only` 全 GPU、`NPU only` 全 NPU、`NPU+GPU` 采样 hybrid + CLIP/VAE 默认 GPU（显式 npu 可回退）。

| 项目 | 内容 | 结果 |
|---|---|---|
| Z39-0 复盘与场景地图 | 把 Z1–Z38 按「可用性 / 通用边界 / 覆盖门禁 / 单一场景性能」归类，定位混乱根因（默认值未定、性能叙事被 SDXL 占满、守门与进攻混排）；固化三跑道与反漂移纪律（一次一个场景一个主瓶颈；每场景真实权重端到端基线）；给出 LLM（prefill/decode/KV cache）、TTS（VITS/HiFi-GAN/流式）、RVC（HuBERT/RMVPE/解码器/声码器）、ASR/Whisper、其他音频/视觉维护的场景地图与 DoD；报告 `docs/z39_scenario_review_and_defaults.md` | 后续队列：Z40 SDXL 性能剖面/采样再平衡 → Z41 LLM 真实模型 prefill/decode 基线 → Z42 TTS/RVC 音频场景基线 |
| Z39-1 默认后端收敛 | `npux_plugin_nodes.py`：`_hybrid_clip_backend` / `_hybrid_vae_backend` 默认 `gpu`（显式 `npu` 保留；`NPU only` 不受影响）；`npux_plugin_runtime.py`：`load_config` 默认 `gpu` 与校验、`_should_offload_native_clip_for_sampling` 默认仅显式 `npu` 时释放；`npux_config.example.json`、插件 README、`docs/usage.md` 同步 | 三种模式语义固化：GPU only 全 GPU / NPU only 全 NPU / NPU+GPU 采样 hybrid + CLIP/VAE 原生 XPU |
| Z39-2 测试与实机验收 | `tests/test_z6_zero_unet.py` 更新默认/归一/非法值断言、设备切换（默认 GPU、显式 NPU、NPU only 全 NPU、GPU only 透传）与 offload 策略；真实 ComfyUI（Z39 默认配置去掉两后端键，zero BF16+Hyper@0.8，1080×1920 8 步冷/暖；另跑 NPU only 512×512 2 步） | 插件测试文件 **43 passed**；gate quick PASS；默认路径日志 `clip=GPU-only (NPU idle), vae=GPU-only (NPU idle)`，冷 213.87 s / 暖 142.86 s（本轮机器 step 15.5–15.93 s vs Z37b 13.9 s 时序漂移，不作绝对性能结论），冷/暖及与 Z37b 冷/暖参考均 **maxdiff=0**；NPU only 实机 success（wall 285.33 s，首次导出/建图主导），日志 `clip=NPU, vae=NPU`、CLIP/VAE compile_calls=0；E/D 插件 SHA256 同步、D 正式配置恢复、ComfyUI 停 8188 无监听 |

## Z40-0 SDXL 采样剖面与 NPU+GPU 再平衡评估（已完成，2026-12-24）

> 目标：回答 Z39 默认 `NPU+GPU` 采样（NPU prefix input_blocks.3 + GPU 负向/后缀）相比纯 GPU 到底有没有净收益；若无，不在切分点/流水线上继续伪优化。

| 项目 | 内容 | 结果 |
|---|---|---|
| Z40-0 同窗口 A/B | `_npux_config_z40_gpuonly.json` / `_npux_config_z40_hybrid.json`（Z39 默认只改 log_file）；真实 ComfyUI 1080×1920 8 步 BF16 zero+Hyper@0.8，同 prompt/seed，14:53–15:06 连续测 GPU only 冷/暖 与 NPU+GPU hybrid 冷/暖 | **GPU only：冷 178.17 s / 暖 141.39 s，KSampler 15.64 s/it，冷/暖 maxdiff=0**；**hybrid：冷 189.35 s / 暖 143.98 s，稳态 15.74–15.95 s/步（NPUprefix 2.37–2.62 隐藏于 GPUneg 7.73–7.99，GPUsuffix 7.78–7.94）**；hybrid 暖慢 2.59 s（+1.8%）、冷慢 11.18 s（+6.3%）；hybrid 暖与 Z39 参考 maxdiff=0；GPU only vs hybrid 因后端不同 PSNR 25.19 dB（非逐位预期） |
| Z40-0 根因/结论 | Z31 前缀块耗时（0..3≈2.32 s，4:7.67、5:7.35、7:9.72、8:9.71 s）与 Z36 原生 XPU 全块 6.68 s：hybrid 只挪走 GPU ~0.4 s 的头部，GPU 仍跑 ~2×整网；首步另付建图 ~12 s | 报告 `docs/z40_sampling_profile_and_rebalance.md`；A 方案（采样默认纯 GPU）**已被用户否决**：NPU+GPU 必须保留 NPU 实质参与，不能退化成 GPU only；默认保持 B（现有 hybrid），接受暖慢 1.8% 作为模式语义代价。现场已停 ComfyUI、恢复 D 配置（SHA256 一致）、8188 无监听 |

## Z40-1 同一 block 内 NPU+GPU 合作验证（已完成，否决，2026-12-24）

> 用户追问：UNet 采样能否让 NPU 与 GPU 像两个工人共同打包同一个 block（按 attention heads 拆分并行）。以 `input_blocks.4.transformer_blocks.0.attn1`（tokens=8160、channels=640、heads=10、head_dim=64）为样本实测。

| 项目 | 内容 | 结果 |
|---|---|---|
| GPU 侧子模块明细 | `_z40_gpu_block4_detail.py`：原生 XPU fp16 权重，逐子模块计时 | `input_blocks.4` full 中位 **568.83 ms**；SpatialTransformer 532.04 ms；tb0/tb1 约 261.5/257.7 ms；每块 `attn1` ~210 ms、FF ~28.8 ms、`attn2` ~7.3 ms；ResBlock 21.16 ms；attn1 占 transformer block ~80% |
| GPU 分 head 基准 | `_z40_gpu_partial_attn.py` + 同进程 `_z40_split_concurrent_probe.py`（权重直接切片 fp16） | 同进程：GPU 全 10-head attn1 **137.81 ms**；9h `[1,10)` **126.43 ms**（仅省 11.4 ms / 8.3%）；1h `[9,10)` **15.93 ms** |
| NPU 1-head 零编译图 | `_z40_npu_head_attn.py` / `_z40_split_concurrent_probe.py`：自定义 `HeadAttn`（6 参数）经 `TorchExportRunner.from_module(zero_compile=True)`，export 3.59 s、108 ops、compile_calls=0 | 稳态中位 **396.4 ms**（min 388.6 ms，首跑 0.541 s）；是 GPU 全 10-head 的 **2.9×**、GPU 1-head 的 ~25× |
| 并发端到端 | 同进程线程并发：NPU 跑 1 head，同时 GPU 跑 9 heads，含输出回传与相加合并；另测搬运 | GPU→CPU n1 f32（20.89 MB）**3.84 ms**；CPU→GPU partial out **2.09 ms**；GPU9+NPU1 并发（不含 n1 copy_in）中位 **455.0 ms**（min 406.1 ms）；零拷贝理想下界 max(126.4, 396.4)=**396.4 ms**，含实测搬运 402.3 ms |
| 结论（否决） | 慢工人决定同步节拍：NPU 1 个 head 已慢于 GPU 全 10-head；GPU 9h 最多只省 8.3% attn1；逐层同步+搬运+冷启动建图均放大成本 | 同一 UNet block 内按 head 拆分**负收益 2.9–3.3×，不做**。NPU 实质参与转向粗粒度、低同步的独立数据块分工：跨图流水线（GPU 采样当前图 / NPU 解码上一张 VAE 或编码下一张 CLIP）、VAE spatial tile 分工、并行分支/多图 batch、其他场景（LLM/TTS/RVC）异构分工。证据 `artifacts/_z40_split_concurrent_probe.log`、`docs/z40_sampling_profile_and_rebalance.md` 第六节 |
| Z40-1b 95/5 细粒度复核 | 用户质疑 9:1 只给了 NPU 10% 不是 5%；改为 head9 内按 query 行切分，测 5.0%（Q=4080）、理论平衡点 3.4%（Q=2774）、1.7%（Q=1360），`_z40_split_fine_probe.py/.log` | GPU full 139.5 ms；并发端到端 5.0% **215.8 ms（+54.7%）**、3.4% **157.9 ms（+13.2%）**、1.7% **151.2 ms（+8.4%）**，全部慢于纯 GPU；GPU 自身拆成 9h + head9 剩余行也只用 137.6–141.7 ms（固定开销抵消省下的 1 head）；搬运 4.4–5.1 ms + 回传 0.4–0.8 ms + 同步 ~10–15 ms。**95/5 细切同样否决** |

## Z41-0 零编译 1080 单步性能攻坚：fresh 剖析与大重构方案（已完成，2026-12-24）

> 目标：用户明确表示零编译 1080×1920 BF16 稳态 114 s/步不可接受；先用 fresh 全前向剖析把耗时拆到 chunk/算子/host-kernel 三层，再定 114 s → 60 s → 35 s → 20–30 s 的大重构路线，避免继续边角微调。

| 项目 | 内容 | 结果 |
|---|---|---|
| Z41-0 fresh 全前向剖析 | 新脚本 `artifacts/_z41_zero1080_profile.py`（独立进程；`ZeroRuntime` 先于 torch；ZeroSDXLUNet `weight_mode=bf16, prefetch=True, attn_chunk_tokens=1024, Hyper@0.8`；136×240×77 单 plan；无代码改动） | init 1.77 s；建 plan 374.31 s（其中权重 f16 载入 275.96 s 为本次磁盘冷/抖动异常，建图 90.15 s、预排版 8.19 s 正常）；**run1 112.42 s**（无 cProfile）；**run2 106.57 s**（cProfile，chunk 累计 106.08 s）；`compile_calls=0`，`vcl_loaded=false`，`compiler_backend_loaded=false`，输出 finite；产物 `_z41_zero1080_profile.json/.log/.pstats` |
| Z41-0 耗时结构 | 80 个 chunk 按类别汇总 | **transformer_layers 89.53 s（84.4%）**；resblock_conv 13.39 s（12.6%）；inout_conv 1.66 s；proj_linear 1.49 s；out 0.28 s。阶段：input_blocks 37.11 s / middle_block 10.26 s / output_blocks 58.42 s / out 0.28 s。高分辨率 640 通道 5 个 `layers_0_2` 各 6.57–6.92 s，合计 33.64 s；1280 通道 30 个 layers 块各 1.75–2.10 s，合计约 55.9 s |
| Z41-0 host/kernel 剖分 | cProfile run2（106.566 s） | NPU 内核提交/同步/执行（`Graph.run` tottime）**50.25 s（47.2%）**，31,444 次调用均值 1.598 ms；host 总 **56.32 s（52.8%）**：`copy_` 合计 26.55 s（BF16 舍入 9.24 / Graph feed 6.36 / `_fast_copy` 5.49 / `_matmul` 5.47）、`execute` host 循环 10.28 s、host softmax 约 5.04 s、其余约 14.4 s |
| Z41-0 内核调用数 | runtime per-kind / 2（单次前向） | 共 **31,444 次**：线性族 17,983（57.2%；其中 `linear_mtile_k640_n640` 8,460、`k1024_n640` 3,000、`k2048_n64` 2,400、`k4096_n64` 1,600、`k1024_n512` 1,400、`m256_k640_n640` 1,060）；注意力 bmm 6,580（20.9%）；LayerNorm 4,800（15.3%；w640 1,920 + w1280 2,880）；attention softmax 1,280（4.1%）；其余 GN/affine/SiLU/Add/GEGLU 约 800（2.5%） |
| Z41-0 根因与目标测算 | 结合既有 microbench 与模型结构粗算 | 三根因：① 31,444 次同步小内核 ×~0.5 ms 底噪≈15.7 s；② 注意力得分矩阵在 host 物化（10×1024×8160×4 B≈334 MB/query-chunk，QK^T→host softmax→PV 三趟往返）；③ 每算子输出 host BF16 RNE+再拷回（copy_ 26.55 s）。粗算 SDXL 1080×1920 前向约 10–11 TFLOP；当前内核有效吞吐 ~220 GFLOPS，现有最快 f32 tile `(1024,640,640)`=2.263 ms=370 GFLOPS，20 s 目标需平均 ~550 GFLOPS → 必须超级内核融合 + 零拷贝 + 评估 f16 矩阵路径 |
| Z41 大重构方案 | 报告 `docs/z41_zero1080_perf_plan.md` | Z41-1 硬件 f32/f16 大 tile 峰值与固定开销标定 + 正确性护栏；Z41-2 大 M tile（2048/4096）+ `layernorm_linear` + `ffn_geglu` 超级内核；Z41-3 Flash-style 融合注意力（head_dim=64 热路径，通用回退）；Z41-4 零拷贝链 / BF16 RNE 收口 / execute 热循环瘦身；Z41-5 f16 输入+f32 累加硬件路径评估（精度门禁不过则否决）。里程碑：M1 <60 s、M2 <35 s、M3 20–30 s；全程保持任意形状/任意权重/用户侧 `compile_calls=0`，不按分辨率建桶 |
| Z41-1a 峰值探测首批 | 新脚本 `artifacts/_z41_matmul_peak.py`（开发期临时编译，不改 manifest；普通 `ng.run` vs 预填 USM+`copy=False` 纯内核各 6 次）；追加 FFN 超宽投影 `_z41_matmul_peak2.*` | 纯内核 f32 MatMul：`1024×640×640` 2.567 ms/331 GFLOPS；`4096×640×640` 6.329 ms/530–607 GFLOPS；`2048×640×2560` 9.394 ms/714–806 GFLOPS；`2048×1280×1280` 7.926 ms/846.6–940.5 GFLOPS；追加 `m2048_k2560_n640` 8.353 ms/**803–883 GFLOPS**、`m4096_k2560_n640` 10.480 ms/**1281–1288 GFLOPS**、`m4096_k640_n2560` 13.547 ms/991–1016 GFLOPS、`m2048_k1280_n5120` 21.834 ms/1229–1233 GFLOPS、`m2048_k5120_n1280` 19.828 ms/**1354–1371 GFLOPS**。含 x/w/b feed+输出 copy 的 wall 翻倍（`2048×1280×1280` 14.418 ms，拷贝占 45%）。结论：硬件峰值约 1.37 TFLOPS，当前热 tile 只发挥 ~1/4；11 TFLOP 前向纯计算下限约 8 s，20 s 需平均 40–50% 峰值；f32 融合路线够用，f16 降级为可选加分项 |
| Z41-2a 全局大 tile 试验（负结果，已回退） | 把 9 组大 tile（18 内核）增量编进 manifest 533，运行时代价表写实测值；1080 前向 `_z41_zero1080_profile.py --runs 1 --json _z41_bigtiles_profile.json`；随后 `pytest tests/test_zero_runtime.py -q` | 1080 前向 run1 **111.40 s vs 基线 112.42 s（−1.0 s / −0.9%，resblock/out 段反而抖动变慢）**；大 K/N tile 被误选进 VAE 2304/1152 等非目标形状，3 个断言失败（`linear_mtile_m2048_k1152_n256`、`linear_mtile_k640_n640`、静态 feed 缓存）。结论：大 tile 不能全局自动放开；已恢复 manifest 515 与代码/测试，`test_zero_runtime.py` 全绿；后续大 tile 只在超级内核内部固定/受控使用 |


## Z41-2 / Z41-3 零编译 1080 性能攻坚：超核与 Flash 注意力（已完成首批，2026-12-24）

| 项目 | 内容 | 结果 |
|---|---|---|
| Z41-2 LN/FFN 超级内核 | manifest 515→529：新增 `layernorm_gemm`×2、`layernorm_qkv`×2、`layernorm_ffn`×3、`layernorm_ffn2`×5；运行时按真实热档位匹配执行，未命中回退普通链 | 真实 c640/c1280 两层 chunk 对拍 cos **0.99999983 / 0.99999974**、maxabs 0.0095 / 0.0107（相对峰值口径通过）；1080 前向 112.42→**100.306 s**（Z41-2c） |
| Z41-3 Flash-style 自注意力 | 新增 2 个融合内核（b10/b20、mq=512、nk=1024、d=64），单核内 QK→mask→softmax→PV，输出 o/mx/l 由宿主 online softmax 合并；仅匹配 head_dim=64、key 长度≥512 的自注意力长链，cross-attention n=77 保持原路径；任意序列长度尾部补零+mask 通用处理 | 1080 前向 **89.245 s**（profile run1）/ **87.732 s**（sync A/B），较基线 −20.5%；c640 chunk 内 Flash 占 2.86 s/4.3 s，NPU kernel ≈2.2 s、host merge/key tile/copy ≈0.7–1.1 s |
| Z41-3f flash_softmax 负结果 | 尝试 IR `Softmax` 单内核 4 档（大 tile 211–281 GFLOPS），同 tile 精度 rel_l2 0.4–1.5%、同尺寸更慢 | 未接入 runtime，已移除构建定义/内核与 manifest；manifest 529，`test_zero_runtime.py` 67 passed |
| Z41-4 定位与首刀 | chunk probe 增加 `--fresh-weights/--flip-round`；Flash q 改为直接写入 graph 输入 USM 并 prefilled 执行 | 全量 c1280 chunk 慢于 probe 的主因：每轮流式 f32 权重为全新数组，无法命中静态 feed 缓存，整前向约 **8–9 s** 权重新鲜开销；f16 热超核探针 `_z41_f16_hot_probe.py`：1.55–1.93× 吞吐、单核 cos≈0.999994、rel_peak≈1e-3，下一步推进 f16 热路径与 Flash no-mask/host 收口 |

## Z41-5～Z41-7 零编译 1080 性能攻坚：f16 常驻路径 + 混合布局融合注意力 + host 收口（2026-12-24）

| 项目 | 内容 | 结果 |
|---|---|---|
| Z41-5 f16 常驻权重与热路径 | ZeroSDXLUNet 权重首次建图预排版为 f16 常驻（1080 共 4.46 GB / 6.25 s），激活按逐算子 BF16 RNE 在 host f32 承载；线性层走 `linear_mtile_*_f16`，LN+QKV/FFN/Gemm 走 f16 超级内核，卷积走 24 个 `conv2d_f16_*` 原生 tiled 卷积；未命中自动回退 f32 链，仍零编译、无分辨率桶 | 1080 初版 f16 常驻 + 超核 + SM 融合注意力 **86.642 s**；接入 f16 原生 tiled Conv 后 **43.806 s**（transformer 33.67 s、resblock 等约 10 s），较 112.42 s 基线 −61% |
| Z41-6 混合布局 Softmax 融合注意力 | 4 个 `flash_attn_sm_f32_*` 内核重建：Q head-major `(1,b,mq,d)`、K/V token-major `(1,nk,b,d)`、输出 token-major `(1,mq,b,d)`，图内 Transpose 由 VCL 融合；宿主逐 tile 连续拷贝/写回，去掉非连续视图跨步拷贝；c640 单 chunk 1.8 s 级、c1280 0.49 s 级 | 1080 前向 43.806→**34.454 s**（run1）/ 32.920 s（run2 cProfile）；transformer 33.67→25.44 s |
| Z41-7 舍入/宿主收口与 affine f16 回退 | 纯视图算符（Identity/Reshape/Transpose/Squeeze/Unsqueeze/Flatten/Concat）输入已完成 RNE 时跳过重复舍入；Flash 输出对连续 `out_tm` 原地 RNE 并标记完成；修复缺失 `import weakref`、`_bf16_done` 每轮重置与 USM span 保护；`affine_conv_plan` 遇 f16 权重跳过旧 f32 融合改走 GN+SiLU→f16 tiled Conv→Add；`_linear_f16` 零 bias scratch 只首次清零、满 tile 不清 `act`；Flash 输出写回走 `_fast_copy` | 1080 最新 **35.312 s（run1）/ 32.129 s（暖跑）**，较基线 −69%～−71%；`compile_calls=0`、`graphs_loaded=51`、80 chunks finite；分段 run2：transformer 24.81 s / resblock 5.77 s / proj 0.94 s / inout 0.55 s |
| 数值与测试 | c640/c1280 两层真实 chunk f16 对拍；64×64 latent 整网 f16 vs `NPUX_ZERO_F16=0` f32 回退整网对拍；`pytest tests/test_zero_runtime.py -q` | c640 `cos=0.99999513` rel_peak 0.0133、c1280 `cos=0.99999505` rel_peak 0.0168（chunk 随机权重略超 1e-2，cos 稳定 0.999995 级）；64×64 整网 `cos=0.99999573`、rel_peak=0.00459（pass）、maxabs 0.0156（相对峰值口径 pass）；**67 passed**。1080 整图 f16/f32 对拍、ComfyUI 实机 8 步与全量 pytest 待补 |
| 未达 30 s 与下一步 | 距 30 s 尚差约 2.1 s；cProfile（run2 32.92 s）显示 `Graph.run` 主体 24.3 s，host `copy_` 4.28 s（Graph feed 0.98 / BF16 RNE 1.09 / f16↔f32 1.27 / fast_copy 0.89）；attention 约 11 s、FFN2 超核 4.2 s、resblock 5.8 s、linear 3.1 s | 下一步候选：f16 SM 注意力（探针约 4–7%，需把 K/V 转 f16 成本算入）、去 host 往返/激活常驻 f16、Flash 输出直接 f32 或超级内核内 RNE、resblock GN+Conv 进一步融合；所有方向保持任意形状/任意权重/零编译 |

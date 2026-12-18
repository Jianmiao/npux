# Intel NPU 自建推理后端 — 调研结论

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


> 采集时间：2026-12-12
> 机器：REDMIBOOKPRO14（Intel Core Ultra 5 125H / Meteor Lake）

## 1. 硬件与软件基线

| 项目 | 值 |
|---|---|
| CPU | Intel Core Ultra 5 125H，14C/18T，32 GB RAM |
| NPU | Intel(R) AI Boost，NPU3720，PCI `8086:7D1D` |
| NPU 内核驱动 | `npu_kmd.sys` 3.9 MB，服务名 `npu`，手动启动，已在运行 |
| NPU 用户态驱动 | `npu_level_zero_umd.dll` 2.75 MB，59 个导出（Level Zero DDI 表） |
| NPU 编译器 | `openvino_intel_npu_compiler.dll` **100 MB** |
| 编译器加载器 | `openvino_intel_npu_compiler_loader.dll`，22 个 `vcl*` 导出 |
| blob 解析器 | `npu_blob_parser.dll`，11 个 `bpParser*` 导出 |
| 驱动版本 | 32.0.100.5600（2026-11-19 发布，官方声明支持 OpenVINO 2026.4.1） |
| OpenVINO | 2026.4.1，`available_devices = ['CPU','GPU','NPU']` |

驱动包位置：
`C:\Windows\System32\DriverStore\FileRepository\npu.inf_amd64_b3a09e583a479e60\`

## 2. 官方栈的真实分层

```
应用
 └─ OpenVINO Core
     └─ openvino_intel_npu_plugin.dll
         ├─ Compiler Adapter  ── 把 ov::Model 序列化成 in-memory IR
         │    └─ VCL (openvino_intel_npu_compiler.dll, 100 MB)  ── IR → blob
         └─ Zero Backend      ── Level Zero + ze_graph extension
              └─ npu_level_zero_umd.dll ── npu_kmd.sys ── NPU 硬件
```

**结论：编译器与运行时是解耦的。** UMD 只接受 blob（ELF64），不关心这个 blob 是谁生成的。
这就是自建后端可行的根本原因。

### 2.1 VCL 是一套公开签名的 C API

`openvino_intel_npu_compiler_loader.dll` 导出（`vcl.h`，VCL 7.10）：

```c
vclGetVersion
vclCompilerCreate / vclCompilerDestroy / vclCompilerGetProperties
vclExecutableCreate / vclExecutableDestroy
vclExecutableGetSerializableBlob          // 取 blob
vclExecutableGetCompatibilityString
vclAllocatedExecutableCreate2 / Create4   // 自定义 allocator，直接产出 blob
vclAllocatedExecutableCreateWSOneShot2    // ★ 权重分离（weight-separated）blob
vclQueryNetworkCreate / vclQueryNetwork   // ★ 算子级可行性查询
vclProfilingCreate / vclGetDecodedProfilingBuffer
vclGetCompilerSupportedOptions / vclGetCompilerIsOptionSupported
```

`vclQueryNetwork` 是官方留给“哪些层能上 NPU”的正式接口，但 OpenVINO runtime 只拿它做整图 yes/no。
**逐层查询 + 自动切分**是官方没有做、而我们能做的事。

### 2.2 IR 传给编译器的字节布局（已确认）

```
[vcl_version_info_t: u16 major, u16 minor]   4 B
[uint32 numOfElements = 2]                   4 B
[uint64 xmlSize]
[xml bytes]
[uint64 weightsSize]
[weights bytes]
```

即：标准 OpenVINO IR 的 XML + 权重 bin，加一个 20 字节头。这意味着**我们不需要链接 OpenVINO 的 Core**，
只要按这个格式拼包，就能调用 100 MB 的编译器产出 blob。

### 2.3 blob 是 ELF64

实测导出 blob 头部：`7f 45 4c 46 02 01 00 00` → `\x7fELF`，64 位、小端。
对应 Intel 的 `vpux_elf` 格式，该格式的加载器在 `intel/linux-npu-driver` 中以 MIT 许可开源，
`npu_blob_parser.dll` 的 `bpParser*` 也提供了现成的解析入口。

## 3. 官方“什么模型都用不了”的真正原因

用 OpenVINO 手工搭典型子图，在 NPU 上实测编译：

| 子图（静态 shape） | 结果 |
|---|---|
| MLP 1×256×1024 f16 | ✅ 520 ms |
| MLP 1×256×1024 f32 | ✅ 595 ms |
| Causal Attention 8 heads f16 | ✅ 553 ms |
| GQA 8 heads / 2 kv heads（含 broadcast） | ✅ 639 ms |
| RMSNorm + RoPE + SiLU | ✅ 133 ms |
| **动态 batch（`[-1,256,1024]`）** | ❌ vpux 编译器 pass 崩溃 |

失败信息：

```
[vpux-compiler] PopulateDynamicDimensionsHW Pass failed :
    Expected to get BoundedTensorType at loc ... "MatMul_288"
```

对照官方文档：**动态 shape 只从 NPU40XX（Lunar Lake）开始支持，且仅限视觉模型；Meteor Lake 永久不支持。**

### 所以官方的短板不是“算子少”，而是：

1. **零动态 shape** —— 输入长度一变就得重新编译，LLM 直接被判死刑。
2. **整图刚性编译** —— 一层不支持，整图回退 CPU，没有细粒度切分。
3. **编译产物与模型强绑定** —— 权重进 blob，换个 LoRA 就要重编译几分钟。
4. **运行时黑盒** —— 内存、IO 绑定、多模型并发全被 plugin 藏着。

这四点，恰好都是“自己写一层”能解决的。

## 4. 由此确定的架构方向

```
┌─ 前端 ────────────────────────────────────────────┐
│ ONNX / PyTorch / GGUF → 自有图 IR（带 shape 约束）  │
├─ 编译层 ──────────────────────────────────────────┤
│ 1. vclQueryNetwork 逐层探测可行性                  │
│ 2. 自动切分：NPU 段 / 回退段                        │
│ 3. shape bucketing：把动态维度展开成一组静态变体     │
│ 4. 每段 → VCL → blob（内容寻址缓存，权重外置）      │
├─ 运行时 ──────────────────────────────────────────┤
│ 自有 Level Zero 运行时：                            │
│   ze_graph extension 加载 blob、自管 IO/CMX 内存池  │
│   多 blob 流水线，中间张量不落 host                 │
│   回退段走 CPU(oneDNN) / iGPU，与 NPU 重叠执行      │
└───────────────────────────────────────────────────┘
```

**差异化就在这四条：shape bucketing、算子级切分、权重外置、自有调度。**

## 5. 关键不确定项（需要实测）

1. `vclQueryNetwork` 返回的粒度：是算子名列表还是整图布尔？需要实测解析。
2. `ze_graph` extension 在 UMD 里的具体入口名与版本（`ze_graph_dditable_ext_1_*`），需要抓取。
3. `WSOneShot` 权重分离 blob 的加载路径是否同样走 `ze_graph`，以及权重 buffer 的绑定方式。
4. Meteor Lake 的实际算力上限：11 TOPS INT8 的标称值在 transformer 上能兑现多少。
5. 驱动 32.0.100.5540 存在「64 的倍数个 copy command 静默丢数据」的已知 bug；
   本机 5600 是否修复未知，自建运行时需要规避（每张 command list ≤ 63 次 copy）。

## 6. 参考资料

- `vcl.h`（VCL 7.10 完整 C 头）：OpenVINO `src/plugins/intel_npu/src/utils/include/intel_npu/utils/vcl/vcl.h`
- `model_serializer.cpp`：IR 打包格式
- `ze_graph_ext_wrappers.cpp`：Level Zero graph extension 用法
- `intel/linux-npu-driver`（MIT）：KMD / UMD / vpux_elf / 固件
- `hsfzxjy/npunlock`（Apache 2.0）：把自定义 C kernel 编到 NPU3720 的 ACT-SHAVE 核上

# G4：权重入口直接化（原生权重原地挂载，不重打包、不额外复制）

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


日期：2026-12-18 ｜ 环境：REDMIBOOKPRO14（Windows，Meteor Lake NPU + Arc XPU）

## 目标

运行路径不引入 OpenVINO，权重默认直接读取原始缓冲、与 GPU 共用，不再强制由导出器
重写成 `weights.bin`：

- 支持 `.onnx / .safetensors / .pth|.pt|.ckpt / .gguf` 四类原生文件原地挂载；
- 挂载型导出只产出 `blob + graph.json + manifest.json`（无 `weights.bin`）；
- 运行时把原生张量直接灌进 `zeMemAllocHost` 共享 DRAM 池，NPU 与 GPU 读同一份池；
- 同 dtype 且无布局变换时走原始字节直拷；需要转换/转置时按张量逐个处理，峰值额外内存只有一个张量。

## 代码改动

| 文件 | 内容 |
|---|---|
| `npux/dynamic/native_weights.py`（新增） | `NativeWeightSource(path)`：只读 mmap/原始缓冲索引 `.onnx` / `.safetensors` / `.pth` / `.gguf`；`view(name, dtype)` 语义视图；`write_into(name, dst, transform)` 写入目标视图并统计 `direct/converted`；支持 `spatial_transpose_3x3` 与通用 `{"type":"transpose","axes":[...]}`（`transformed_shape` 做布局变换后的目标 shape 校验）；`source_name_for_weight` 按 `native_name > ckpt > name` 解析。GGUF k-quant 张量按张量反量化（不落盘、不展开整份模型）。 |
| `npux/dynamic/weightpack.py` | `WeightPack` 新增 `mount_native(path)` / `native_mounted` / `native_source` / `native_transform_for` / `view_weight_entry` / `read_weight_entry` / `close_native`；`validate()` 允许无 pool 但有 `native_source` 并校验原生文件存在；`build_weightpack` 对挂载型 manifest 不复制 `weights.bin`、保留绝对 native 路径；指纹纳入 native 路径/格式。 |
| `npux/dynamic/runtime.py` | `DynamicModelRuntime(..., native_weights=None)`：优先级 显式 `native_weights` > `pack.native_source` > `manifest.native_source`；新增 `_fill_pool_from_native()` 把原生张量写入共享池，`native_stats` 记录 `pool_source/native_fill_s/native_weights/native_direct_weights/native_converted_weights/native_direct_bytes/native_converted_bytes/native_peak_temp_bytes`。`weight_view()` 返回池内指针视图。 |
| `npux/dynamic/exporter.py` | `build_dynamic_graph(..., native_source/native_names/native_transform/native_format)`：挂载模式不写 `weights.bin`，只计算 offset 布局；源文件没有的折叠常量留在 IR 常量表；`manifest.pool=None` + `native_source={path,format,tensor_count,transform}`。`build_dynamic_onnx(..., mount_native=True)` 自动取 ONNX initializer 集合走挂载。 |
| `npux/dynamic/ir_executor.py` | `_attach_pool_weights` 在 `pack.native_mounted` 时走 `read_weight_entry` 从原生文件读取权重，CPU/GPU IR 回退不再要求 `weights.bin`。 |
| `tests/test_g4_native_mount.py`（新增） | 4 项：四格式视图与直拷/3×3 空间转置/通用 transpose；挂载型 ONNX 无 `weights.bin` + NPU/CPU 输出对拍 + 共享池指针一致 + GPU stager 读同一池 + 固化 WeightPack 校验；f32 全直拷与 `WeightPack.mount_native` 覆盖；缺失原生张量明确报错。 |
| `bench/g4_native_mount_bench.py`（新增） | 真实 mobilenetv2 / SDXL / Qwen3.5-4B GGUF 三类权重实测，输出 `artifacts/g4/g4_bench.json`。 |
| `bench/g4_shared_pool_gpu.py`（新增） | ComfyUI `torch.xpu` 环境实测：NPU 与 GPU(XPU) 共用同一共享池，输出 `artifacts/g4/shared_pool_gpu.json`。 |

## 实测数据

### 1. mobilenetv2（ONNX 原地挂载）

| 项目 | 数值 |
|---|---|
| 挂载导出耗时 | 2.634s |
| 额外磁盘（blob + graph.json + manifest.json） | 2.58 MB（无 `weights.bin`） |
| 避免的 `weights.bin` | 6.98 MB（6,983,936 B，106 权重） |
| 运行时 init | 0.092s（填池 0.028s） |
| 峰值转换临时内存 | 2.56 MB（单个最大张量） |
| 输出 vs ReferenceEvaluator | maxabs=0.01263 / cos=0.99999153 / argmax 一致 |
| 共享池指针校验 | `weight_view` 地址 == `pool_address + offset` ✓ |
| 整图 RSS 增量 | +37.9 MB（含 NPU 图/驱动开销，池本身 6.98 MB） |

### 2. SDXL（真实 safetensors checkpoint 原地挂载）

manifest：`artifacts/blobs/136x240_dyn/manifest.json`（23 段、1672 权重、池 5,120,340,744 B）；  
checkpoint：`D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors`。

| 项目 | 数值 |
|---|---|
| 运行时 init | 4.551s（其中原生填池 3.871s） |
| 权重总数 / 池 | 1672 个 / 5.12 GB |
| 直拷路径 | 1632 个 / 4,480,698,888 B（同 dtype 原始字节 memcpy） |
| 转换路径 | 40 个 / 639,636,480 B（3×3 卷积空间转置） |
| 峰值转换临时内存 | 58,982,400 B（约 56.3 MB，单个最大张量） |
| 抽查权重 | `conv_in/weight`（3×3）、`in1_res/emb.weight`（2D）、`conv_in/bias` 与 checkpoint 逐元素 exact ✓ |
| RSS 增量 | +4889.7 MB（单份共享池 5120.3 MB，无整份额外权重副本） |
| `weights.bin` | 未生成、未复制 |

注：`136x240_dyn` 旧版 manifest 与局部重编 blob 的端口数存在历史不一致（`out6` manifest 4 输入 vs blob 3 输入），
本次挂载验收只测权重原地灌池与逐元素一致（`load_graphs=False`）；整条 UNet NPU 执行见 G1 的 `SDXLThinRuntime` 路径。

### 3. LLM（真实 Qwen3.5-4B GGUF 原地挂载 + NPU 执行）

GGUF：`E:\AI\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf`（2.74 GB）。

| 项目 | 数值 |
|---|---|
| 索引全部张量 | 0.362s / 426 张量 / 249 个量化张量 |
| 原始字节 vs 反量化 f32 逻辑字节 | 2,729,969,664 B vs 16,823,005,184 B（不展开落盘） |
| 挂载子图 | 2 张真实张量：`blk.0.ffn_gate.weight`（q4_k，原生 `(9216,2560)`→转置 `(2560,9216)`）+ `blk.0.attn_norm.weight`（f32），`Mul + MatMul` |
| 子图挂载导出 | 2.545s，额外磁盘 0.32 MB（无 `weights.bin`，避免 47.19 MB） |
| 运行时 init | 0.833s（原生填池 0.794s，反量化+转置，峰值临时 47,185,920 B） |
| 输出 vs f16 参考 | maxabs=8.19e-5 / cos=0.99999992，输出 `(1,9216)` |
| NPU vs GPU 共用池 | ComfyUI `torch.xpu` Arc Graphics：两权重视图指针均等于 `pool+offset`；XPU staging 与池视图逐元素一致；NPU 输出 vs GPU 输出 maxabs=6.10e-5 / cos=0.99999999965 |

### 4. 测试

- 新增 `tests/test_g4_native_mount.py` 4 项；
- 全量 `pytest tests`：**115 passed**（G3 基线 111 + 新增 4）。

## 结论与边界

- 通过：mobilenetv2（ONNX）、SDXL（safetensors）、LLM（GGUF 量化+f32 张量）三类真实权重均可原地挂载并跑通；
  挂载型 WeightPack / 运行时 / CPU IR 回退均不需要 `weights.bin`；NPU 与 GPU 共用同一块 DRAM 池。
- ONNX 原生读取需要 Python `onnx` 包（仅导入期需要；`.gguf/.safetensors/.pth` 不依赖 onnx）；
  ComfyUI 嵌入 Python 未装 `onnx`，因此共享池 GPU 验收使用 GGUF 挂载 manifest 完成。
- `build_llm_pack` / `build_segment_pack` 仍主要服务传统 pack 产物；原生挂载入口统一为
  `build_dynamic_onnx(..., mount_native=True)`、`build_dynamic_graph(..., native_source=...)` 与 `WeightPack.mount_native()`，
  后续 G6 若需要可把 LLM pack 构造也切到挂载模式。
- 本项不涉及 QDQ 离线副本（按用户口径不进主线）。
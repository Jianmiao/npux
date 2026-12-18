# XPU 生态接入收口报告（X1–X6，2026-12-18）

## 1. 总览

目标：把 NPU 接入 PyTorch XPU 生态（`torch.export` / `TorchExportRunner` / `torch.compile(backend="npux")` / ComfyUI 通用节点），保持 NPU 初衷：直接使用任意原始权重、权重 host 共享零副本、不写 `weights.bin`/QDQ、不依赖 ONNX/OpenVINO runtime。

| 项 | 状态 | 验收结论 | 报告 |
|---|---|---|---|
| X1 | 完成 | ATen lowering 注册表 + 三基准（6/6、7/7、24/24 全 NPU），逐 op 能力检查/回退原因区分 | `docs/x1_lowering_report_2026-12-18.md` |
| X2 | 完成 | `TorchExportRunner 2.0`：参数预置、fallback 整段 FX、边界 staging、`last_trace`、进程内 blob 缓存、失败全 fallback | `docs/x2_runner_report_2026-12-18.md` |
| X3 | 完成 | 权重 host 共享视图零拷贝、非连续临时拷贝释后归零、bf16/f64/complex 拒绝、磁盘零权重写入 | `docs/x3_weights_memory_report_2026-12-18.md` |
| X4 | 完成 | 动态 shape 分桶缓存、超桶回退、控制流 eager 回退、静态 runner 可读错误、边界语义 | `docs/x4_dynamic_report_2026-12-18.md` |
| X5 | 完成 | `torch.compile(backend="npux")` 自动接入 + 失败回退；ComfyUI `NPUXGenericTorchRunner`；embedded XPU `NPU→XPU→NPU` | `docs/x5_compile_backend_report_2026-12-18.md` |
| X6 | 完成 | 回归矩阵 CPU/XPU × 四基准 × 静态/动态 **16/16** 全绿；收口门禁通过 | 本报告 + `docs/x6_matrix_2026-12-18.json` |

最终门禁：

- 全量单测：`.\.venv\Scripts\python.exe -m pytest tests -o addopts="" -q --disable-warnings` → **148 passed**；
- 自检：`.\.venv\Scripts\python.exe bench\selfcheck.py --full` → **ALL GREEN 3 项**；
- X6 矩阵（ComfyUI embedded torch 2.13.0+xpu）：`bench/torch_xpu_matrix.py --fallbacks cpu,xpu --iters 5 --json docs/x6_matrix_2026-12-18.json` → **16/16 OK**，退出码 0；
- X5 embedded 演示：`bench/x5_comfyui_npux_demo.py` → `X5 COMFYUI EMBEDDED DEMO OK`。

## 2. 版本与环境矩阵

| 环境 | 用途 | 版本/结果 |
|---|---|---|
| 仓库 `.venv` | 单测、CPU fallback 矩阵 | `torch 2.14.1+cpu`，`xpu=False`；CPU fallback 8/8 OK |
| ComfyUI embedded（`D:\ComfyUI_windows_portable_intel\python_embeded\python.exe`） | XPU fallback、`NPU→XPU→NPU` 实测、完整 16 格矩阵 | `torch 2.13.0+xpu`，`xpu=True`；`NPU→XPU(sin)→NPU` OK |
| 设备/驱动 | Intel Meteor Lake NPU（`ZE_extension_graph`）+ Intel Arc XPU | NPU `available()` True；XPU `is_available()` True |

注意（已在 X5 踩坑并固化）：embedded 环境要先调用 `NpuBackend.available()` 完成 NPU runtime 初始化（zeInit），再触碰 `torch.xpu`，否则 ze_loader 可能以 GPU-only 模式落地导致 NPU 不可用。

## 3. X6 回归矩阵（16/16）

脚本：`bench/torch_xpu_matrix.py`；完整数据：`docs/x6_matrix_2026-12-18.json`。
每格用公开入口 `torch.compile(model.eval(), backend="npux", options={"fallback_device": fallback})`；
static = batch 2 重复执行；dynamic = batch 2 预热后依次执行 batch 1 / batch 3（3 个 shape 均对拍 CPU eager）。
每格开始清 process 编译缓存 + Dynamo 缓存，compile 为冷编译口径。

| fallback | 模型 | 模式 | NPU/fallback 节点 | cos | maxabs | events | 编译总 ms | 首次调用 ms | 稳态 ms | eager 基线 ms | 边界 ms | staging 峰值 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | TinyNet | static | 5/1 | 0.999999928 | 2.61e-4 | 1 | 188.0 | 391.9 | 1.481 | 0.059 (cpu) | 0.060 | 0 B |
| cpu | TinyNet | dynamic | 5/1 | 0.999999818 | 2.61e-4 | 3 | 401.0 | 202.5 | 1.621 | 0.057 (cpu) | 0.063 | 0 B |
| cpu | TinyConvBlock | static | 6/0 | 0.999999882 | 6.15e-4 | 1 | 112.7 | 253.9 | 0.903 | 0.209 (cpu) | 0.042 | 0 B |
| cpu | TinyConvBlock | dynamic | 6/0 | 0.999999634 | 1.09e-3 | 3 | 329.9 | 198.7 | 1.058 | 0.204 (cpu) | 0.055 | 0 B |
| cpu | TinyResBlock | static | 7/0 | 0.999999927 | 1.99e-3 | 1 | 124.4 | 219.4 | 1.085 | 0.333 (cpu) | 0.036 | 0 B |
| cpu | TinyResBlock | dynamic | 7/0 | 0.999999927 | 1.99e-3 | 3 | 371.4 | 229.1 | 1.111 | 0.362 (cpu) | 0.026 | 0 B |
| cpu | TinyDecoderBlock | static | 24/0 | 0.999999949 | 1.17e-3 | 1 | 218.7 | 472.6 | 1.220 | 0.247 (cpu) | 0.037 | 0 B |
| cpu | TinyDecoderBlock | dynamic | 24/0 | 0.999999934 | 1.96e-3 | 3 | 642.1 | 401.0 | 1.195 | 0.268 (cpu) | 0.032 | 0 B |
| xpu | TinyNet | static | 5/1 | 0.999999928 | 2.61e-4 | 1 | 156.6 | 270.6 | 2.441 | 0.269 (xpu) | 0.575 | 96 B |
| xpu | TinyNet | dynamic | 5/1 | 0.999999818 | 2.61e-4 | 3 | 404.7 | 373.1 | 2.224 | 0.325 (xpu) | 0.468 | 144 B |
| xpu | TinyConvBlock | static | 6/0 | 0.999999882 | 6.15e-4 | 1 | 132.1 | 216.8 | 1.203 | 0.512 (xpu) | 0.196 | 128 B |
| xpu | TinyConvBlock | dynamic | 6/0 | 0.999999634 | 1.09e-3 | 3 | 338.5 | 214.8 | 2.429 | 0.571 (xpu) | 0.471 | 192 B |
| xpu | TinyResBlock | static | 7/0 | 0.999999927 | 1.99e-3 | 1 | 113.5 | 234.6 | 1.336 | 0.471 (xpu) | 0.337 | 4096 B |
| xpu | TinyResBlock | dynamic | 7/0 | 0.999999927 | 1.99e-3 | 3 | 353.8 | 208.4 | 1.623 | 0.564 (xpu) | 0.418 | 6144 B |
| xpu | TinyDecoderBlock | static | 24/0 | 0.999999949 | 1.17e-3 | 1 | 240.5 | 420.9 | 1.566 | 0.932 (xpu) | 0.308 | 2048 B |
| xpu | TinyDecoderBlock | dynamic | 24/0 | 0.999999934 | 1.96e-3 | 3 | 675.9 | 399.8 | 1.709 | 1.136 (xpu) | 0.317 | 3072 B |

汇总与口径：

- **数值**：全部 16 格 cos ≥ 0.9999（实际 0.999999634–0.999999949），maxabs ≤ 5e-3（实际 2.61e-4–1.99e-3）。
- **节点覆盖**：TinyNet 5/6（`sin` 为 fallback，其余 NPU，npu_ratio=0.8333）；TinyConvBlock 6/6；TinyResBlock 7/7；TinyDecoderBlock 24/24。
- **编译/缓存**：static 每格 backend events=1，重复同 shape 不重编；dynamic 每格 events=3（batch 2→1→3 各自静态 shape specialization），三个 shape 结果均对拍通过；cold NPU 编译总量 static 112.7–240.5 ms、dynamic 3 shape 合计 329.9–675.9 ms。
- **边界/内存**：CPU fallback staging 峰值 0 B；XPU fallback staging 峰值 96 B–6144 B；边界开销 0.026–0.575 ms（含 stage_in/stage_out 与 fallback 切换）；`weight_host_view_bytes == weight_total_bytes`（848–34176 B），`weight_host_copy_bytes_peak=0`，`disk_weight_bytes_written=0`，`weight_files_written=0`。
- **性能结论**：四基准是毫秒级微型模型，NPU 段稳态 0.90–2.44 ms，高于纯 CPU/XPU eager 基线 0.057–1.136 ms；该量级下延迟受 NPU 调度/同步固定开销支配，不能据此宣称加速。矩阵门禁关注正确性、回退稳定性、权重零副本/零磁盘写入与编译/边界开销可观测；真实大模型上的收益由既有 SDXL 整条 UNet 与五模型 NPU 实测另行记录。

## 4. 收口门禁

| 门禁 | 检查方式 | 结果 |
|---|---|---|
| 无 ONNX/OpenVINO runtime 依赖 | `git grep -n -E "^(import\|from)[[:space:]]+(onnx\|openvino\|onnxruntime)" -- npux tests bench examples` | 无匹配（exit 1）；NPU 编译仅调用独立 `openvino_intel_npu_compiler_loader.dll` 的 VCL 编译器组件，不经 `ov::Core`/NPU plugin（既有口径未变） |
| X1–X6 链路无 QDQ/权重文件路径 | `tests/test_xpu_x3_weights.py::test_x_series_frontend_has_no_weight_file_or_qdq_paths`；`torch_compile_backend.py` 仅注释提及禁止项；矩阵 16 格 `disk_weight_bytes_written=0`/`weight_files_written=0` | 通过；仓库其他历史模块（如既有多量化/旧 bench 结果）不属于 X1–X6 新链路 |
| 无新增权重文件 | 矩阵每格记录 `weight_host_copy_bytes_peak=0`、`disk_weight_bytes_written=0`、`weight_files_written=0`；`weights.bin` 在新链路仅出现在注释/禁止断言中 | 通过 |
| 无 QDQ | X 系列新文件无 QDQ 代码路径；torch_compile_backend 声明不生成 QDQ | 通过 |
| 文档三行示例可复跑 | `README.md` / `docs/usage.md` 3.2.1–3.2.2 + `bench/x5_comfyui_npux_demo.py` + `bench/torch_xpu_matrix.py` | 通过 |

## 5. 已知限制与使用边界

1. `torch.compile` 捕获遵循 PyTorch 设备规则：模型权重留在 CPU 而输入为 XPU 张量时会先报 `Tensor device mismatch ... xpu:0 and cpu`。当前验证路径为 CPU 输入 + `options={"fallback_device": "xpu"}`，或把模型和输入放到同一 XPU 设备后再编译（未纳入本次验收）。
2. 只能自动接管经由 `torch.export`/ATen 图表达的算子；手写 XPU kernel 或框架外调用不会被自动拦截，需通过 `TorchExportRunner.from_module` / `torch.compile(backend="npux")` / ComfyUI 通用节点显式接入。
3. ComfyUI 通用节点 `NPUXGenericTorchRunner` 面向 4 维 NCHW 图像子模块（节点负责 BHWC↔NCHW）；SDXL `SDXLThinRuntime` 路径保持完全独立，不受本次通用节点影响。
4. 动态 shape 在 `torch.compile` 路径下由 Dynamo 按 shape 重新捕获/编译（本次 dynamic 格 events=3）；`TorchExportRunner` 自身的 shape 分桶缓存复用见 X4 报告。超桶/控制流/导出失败会回退 eager 或 fallback 设备，记录原因。
5. 当前矩阵只覆盖四个微型基准模型与一个小型 ComfyUI 图像子模块；更大模型（SDXL、LLM）走 X1–X6 同一套 lowering/执行器，但性能收益需单独按模型实测。

## 6. 复跑命令

```powershell
.\.venv\Scripts\python.exe -m pytest tests -o addopts="" -q --disable-warnings
.\.venv\Scripts\python.exe bench\selfcheck.py --full
.\.venv\Scripts\python.exe bench\torch_xpu_matrix.py --fallbacks cpu --iters 5
D:\ComfyUI_windows_portable_intel\python_embeded\python.exe bench\torch_xpu_matrix.py --fallbacks cpu,xpu --iters 5 --json docs\x6_matrix_2026-12-18.json
D:\ComfyUI_windows_portable_intel\python_embeded\python.exe bench\x5_comfyui_npux_demo.py
```
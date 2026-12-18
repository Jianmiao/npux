# X5 报告：torch.compile backend="npux" 与 ComfyUI 工具适配（2026-12-18）

## 1. 目标与验收

目标：把「已有 PyTorch/XPU 代码自动用上 NPU」做成可复制接入方式，同时保持 NPU 初衷——任意权重原始张量共享、不写 `weights.bin`/QDQ、不依赖 ONNX/OpenVINO runtime。

验收门与结果：

| 验收门 | 结果 |
|---|---|
| 同一份 Tiny/Decoder 模型 eager 与 `backend="npux"` 输出一致（cos ≥ 0.9999） | 通过：TinyNet cos=0.99999983、maxabs=2.44e-4；TinyDecoderBlock cos=0.99999994、maxabs=1.44e-3 |
| 重复调用只编译一次 | 通过：`compile_history()` events=1（第二次调用命中 Dynamo 编译缓存） |
| `torch.compile` 失败场景能退回 eager | 通过：运行期构建异常注入 → `status=fallback`、`reason=compile_failed: RuntimeError: injected build failure`，输出与 eager 逐位相等；NPU 不可用 → `npu_unavailable:`；`torch.cond` → `control_flow: cond`；数据依赖 `if` graph break → 结果与 eager `allclose` |
| 真实 ComfyUI embedded python（torch+xpu）跑通 NPU → XPU → NPU | 通过：`bench/x5_comfyui_npux_demo.py`，fallback=xpu，trace=`[('npu','npu'),('fallback','xpu'),('npu','npu')]`，out device=`xpu:0`，cos=0.999999946，maxabs=4.12e-4，events=1 |
| ComfyUI 通用子模块节点/说明，SDXL 路径不动 | 通过：`npux_generic_torch.py` + `NPUXGenericTorchRunner`，节点映射已加入 `npux_plugin_nodes.py`；`SDXLThinRuntime` 未改动 |
| 文档给出 3 行可复制接入示例，不要求 ONNX/OpenVINO runtime | 通过：`README.md` 与 `docs/usage.md` 3.2.1；全程无 ONNX/OpenVINO runtime |
| 权重约束 | 通过：`weight_host_view_bytes == weight_total_bytes`、`weight_host_copy_bytes_peak=0`、`disk_weight_bytes_written=0`、`weight_files_written=0` |
| 全量回归 | `pytest tests -o addopts="" -q --disable-warnings` → **148 passed**；`bench/selfcheck.py --full` → **ALL GREEN 3 项** |

## 2. 实现

新增/修改：

- `npux/frontend/torch_compile_backend.py`（新增，导入即注册 `backend="npux"`）
  - 兼容 torch 2.13/2.14：`torch._dynamo.register_backend(npux_backend, name="npux", tags=("npux",))`，幂等。
  - 统一入口先调用 `NpuBackend().available()` 初始化 NPU runtime（zeInit），再触碰 Dynamo/export 图，避免 XPU 先初始化 ze_loader 导致 NPU 驱动以 GPU-only 模式落地。
  - `_split_weight_placeholders(gm, example_inputs)`：不修改原 gm（`deepcopy`），按 `grapharg.source` 链识别参数/缓冲占位符，把权重注册成共享底层存储的 buffer + `get_attr`，返回 `(g2, weight_positions, user_positions)`；`g2.eval()` 后作为导出载体。
  - `_build_runtime_runner(g2, user_args, backend, fallback_device)`：首次真实运行时只走 `torch.export.export(g2, args, strict=False)`；导出失败或检测到控制流（`_find_control_flow_target`）时用 `TorchExportRunner._make_eager_runner(..., reason=...)`；正常路径构造 `TorchExportRunner(ep, backend=..., fallback_device=..., strict=False, module=g2, module_inputs=args)` 并 `compile()`。
  - `compiled(*args, **kwargs)`：按 `user_positions` 取用户输入，权重参数忽略；kwargs/参数个数不符直接 `gm.forward`；运行期构建异常标记 `state["failed"]=True` 并记录 `compile_failed:`，后续直接 `gm.forward`；挂载 `_npux_runner()` / `_npux_summary` / `_npux_close()`。
  - `_infer_fallback_device(options, user_examples)`：显式 `options={"fallback_device":"xpu"}` 优先（解包 Dynamo 传入的 `options["options"]`），否则从运行期非 CPU 输入推断，默认 CPU。
  - 摘要字段：`status`（pending/compiled/fallback）、`reason`、`npu_ready`、`npu_nodes`、`fallback_nodes`、`npu_ratio`、`degraded`/`eager_fallback`、`compile_ms`/`compile_total_ms`、`compile_cache_hits/misses`、权重 host view/copy/disk 指标、`weight_placeholders`、`user_placeholders`、`device`、分桶计数。
  - 进程内 `compile_history()` 最多 64 条；`last_compile_summary()` / `last_runner()` / `clear_compile_history()`。

  **关键实现经验（踩坑记录）**：
  1. 在 Dynamo 调用 backend 的编译阶段内直接 `torch.export.export` / `TorchExportRunner.compile` 会重入 `eval_frame` 上下文，导致进程访问违例（exit -1073741819 / C++ abort）。因此 backend 阶段只做 runtime 初始化、占位符拆分、记录 pending 摘要；export/compile 延迟到返回的 `compiled(*args)` 第一次真实运行时执行。
  2. 运行期若用 `TorchExportRunner.from_module`，其首先尝试的 `strict=True` 导出会在 torch.compile 生成函数上下文内再次进入 Dynamo，导致外层 guard 每次失效、每次调用重编 backend（实测 events 1→2→3）。改为只走 `strict=False` 后 events=1。
  3. `torch.compile(..., options={"fallback_device":"xpu"})` 被 Dynamo 包在 `options["options"]`；已显式解包，否则 fallback_device 不生效。
  4. 修复 `NpuBackend.available()` 返回 False 但 `_err is None` 时未触发早期 fallback 的边界：`getattr(backend, "_err", None) or "NPU 不可用"`。

- `comfy_plugin/ComfyUI-NPUX/npux_generic_torch.py`（新增）
  - `register_torch_submodule(name, module, example_inputs)` / `unregister_torch_submodule` / `list_torch_submodules`
  - `wrap_torch_submodule(module, example_inputs, method="export_runner" | "torch_compile", fallback_device="auto"|"cpu"|"xpu")`
  - `NPUXGenericTorchRunner` 节点：输入 `IMAGE`(BHWC) → 内部 NCHW → 已注册子模块 → BHWC 输出 + `STATUS` JSON；延迟导入 npux/torch，不依赖 prestartup 共享池；节点映射加入 `NODE_CLASS_MAPPINGS`/`NODE_DISPLAY_NAME_MAPPINGS`。
- `comfy_plugin/ComfyUI-NPUX/npux_plugin_nodes.py`：注册通用节点（原有 SDXL 节点与 runtime 路径保持不动）。
- `comfy_plugin/ComfyUI-NPUX/README.md`：新增通用节点说明与注册示例。
- `README.md` / `docs/usage.md`：新增 `torch.compile(backend="npux")` 三行接入示例、两种形态说明、ComfyUI 通用节点说明与实测数字。
- `bench/x5_comfyui_npux_demo.py`（新增）：ComfyUI embedded python 演示脚本。
- `tests/test_xpu_x5_compile_backend.py`（新增，5 项）。

## 3. 测试与实测

全量测试：`148 passed, 3 warnings in 41.75s`（新增 5 项后从 143 增至 148）。
自检：`bench/selfcheck.py --full` → `ALL GREEN 3 项 51.0s`。

X5 单元测试（`tests/test_xpu_x5_compile_backend.py`，5 项）：

1. `test_backend_registration_and_tiny_models`：注册幂等、`npux` 在 `list_backends()`；TinyNet/TinyDecoderBlock eager vs npux cos≥0.9999、maxabs≤5e-3；两次调用一致、events=1；摘要 npu_nodes/占位符/权重 host view/零拷贝/磁盘零写入；`last_runner()` trace 含 NPU 段。
2. `test_backend_runtime_build_failure_falls_back_to_eager`：monkeypatch `_build_runtime_runner` 抛错 → 输出与 eager 逐位相等、summary fallback + `compile_failed:`、重复调用仍正确且不重编。
3. `test_backend_npu_unavailable_falls_back_to_eager`：`NpuBackend.available` 返回 False → 输出逐位相等、`status=fallback`、`reason` 以 `npu_unavailable:` 开头。
4. `test_backend_control_flow_and_graph_break`：`torch.cond` → fallback `control_flow: cond` 且输出逐位相等、events=1；数据依赖 `if` graph break → 正负分支与 eager `allclose`。
5. `test_generic_submodule_wrapper_and_comfy_node`：`Conv2d+ReLU` 图像子模块 export_runner → cos≥0.9999、npu_nodes≥1、weights host view/disk 0；ComfyUI 节点 BHWC→NCHW→BHWC 输出正确且 `STATUS` 含 `module/npu_nodes/disk_weight_bytes_written`；`torch_compile` 形态同口径通过。

ComfyUI embedded 实测（`D:\ComfyUI_windows_portable_intel\python_embeded\python.exe`，torch 2.13.0+xpu，脚本 `bench/x5_comfyui_npux_demo.py`）：

```text
[X5 compile] fallback=xpu out_device=xpu:0 trace=[('npu', 'npu'), ('fallback', 'xpu'), ('npu', 'npu')] cos=0.999999946 maxabs=0.000412107 npu_nodes=4 fallback_nodes=1 events=1
[X5 generic] trace=[('npu', 'npu')] cos=0.999999954 maxabs=0.000523895 npu_nodes=2 fallback_nodes=0 disk_weight_bytes_written=0
X5 COMFYUI EMBEDDED DEMO OK
```

说明：模型 `relu(fc1(x)) → sin → relu(fc2(x))` 中前后两段下沉 NPU，`sin` 由 PyTorch XPU fallback 执行，输出驻留 `xpu:0`；权重保持 host 共享视图（`weight_total_bytes=576 == weight_host_view_bytes=576`），无任何磁盘权重写入、无 QDQ、无 ONNX/OpenVINO runtime。

## 4. 已知限制

- `torch.compile` 捕获阶段遵循 PyTorch 设备规则：若模型权重留在 CPU 而输入是 `xpu` 张量，Dynamo 捕获会先报 `Tensor device mismatch ... xpu:0 and cpu`。当前推荐用法为 CPU 输入 + `options={"fallback_device": "xpu"}`（本次实测路径），或把模型与输入放到同一 XPU 设备后再编译（未纳入本次验收）。
- 只能自动接管经由 PyTorch `torch.export`/ATen 图表达的算子；自定义手写 XPU kernel 或框架外调用不会被自动接管，需要通过 `TorchExportRunner` / `torch.compile` 入口或 ComfyUI 通用节点显式接入。
- 当前摘要/性能数据仅覆盖 Tiny/TinyDecoder 与小型图像子模块；完整四基准 × CPU/XPU fallback × 静态/动态矩阵与性能记录放在 X6。
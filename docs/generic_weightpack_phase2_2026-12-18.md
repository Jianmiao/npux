# 通用化 Phase 2：自研 IR、跨设备 DAG、CPU/GPU 自研执行与多段合并打包（2026-12-18）

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


> 修订：初版 Phase 2 曾用 `OnnxSegmentExecutor` + OpenVINO/onnxruntime 做 CPU/GPU 回退；随后明确移除
> OpenVINO 与 ONNX Runtime 运行依赖，分段载体改为 NPUX 自研 IR，CPU/GPU 执行全部走自研后端。
> ONNX 仅保留为可选的外部模型导入器，不再出现在运行路径。

## 本轮落地内容

1. **原生 IR 序列化与动态权重导出**（`npux/ir/serialize.py`、`exporter.py`、`weightpack.py`）
   - `graph_to_dict` / `graph_from_dict` / `save_graph` / `load_graph` 保存自研 IR 图（JSON，含小型编译期常量）。
   - `build_dynamic_graph(graph, out_dir)` 把大浮点权重抽进 `weights.bin`（256B 对齐），编译无权重 VCL blob，
     图结构落 `graph.json`；manifest segment 写 `ir` / `ir_bytes`。
   - `build_dynamic_onnx` 仅作为 `.onnx` 可选导入适配器（`OnnxFrontend` → `build_dynamic_graph`）。
   - `build_weightpack` 复制 `ir/<safe>.json`，`validate()` 校验 IR 文件与字节数，`info()` 返回 `ir_segments`。
   - 修复 `fold_static`：大张量（>65536 元素）不折叠，`Identity` 不折叠（导出器直接别名），避免把数据权重
     复制成常量；bert-base 的 blob 25.3MB→2.81MB、graph.json 416MB→0.43MB。

2. **IRSegmentExecutor**（`npux/dynamic/ir_executor.py`）
   - 从 pack 的 `ir/*.json` 加载图，按 manifest 的 offset/nbytes/shape/dtype 从权重池还原权重，
     在 `cpu`（自研 numpy/torch CPU 执行器）/`gpu`（自研 OpenCL 后端）上执行。
   - 输入输出语义名与 `SegmentGraph` 元数据对齐；惰性编译；明确拒绝 `openvino` / `onnxruntime` 后端参数。
   - 旧 `OnnxSegmentExecutor` 已删除。

3. **自研后端接入运行路径**（`backends/gpu/__init__.py`、`nf_load.py`）
   - `GpuBackend` 改为继承自研 OpenCL 后端 `ClGpuBackend`（`GpuCompiled = ClCompiled`），不再加载 OpenVINO GPU plugin。
   - `nf_load` 编译缓存改用 `OnnxFrontend`（仅 .onnx 导入）+ 自研 NPU/GPU/CPU 后端，删除 OpenVINO 编译缓存路径。
   - `examples/mlp_e2e.py` 与 `probe/vcl_compile.py` 改用 `GraphBuilder + export_ir`；删除 OV 能力探测脚本
     `probe/npu_matrix.py`。运行时目录 `npux/`、`tests/` 不再 import OpenVINO。

4. **SegmentGraph 跨设备路由与自动回退**（`npux/dynamic/segment_graph.py`）
   - `RoutePlan` 支持默认设备 + 逐段覆盖；`open_pack_executors` / `run_pack` 按 plan 懒创建 NPU runtime /
     CPU / GPU 执行器，纯 CPU/GPU plan 不打开 NPU runtime，默认 NPU 失败回退 CPU。
   - `SegmentGraph.run(..., fallback=...)` 支持单 executor 或 `{段名/设备名: executor}`；失败时 record 写
     `fallback_from` / `fallback_error`。

5. **多段合并打包**（`npux/dynamic/multi_export.py`）
   - `build_segment_pack(segments, out_dir, ...)` 接受 `{"graph": Graph}` / `{"graph_path": path}` / 可选 `{"onnx": path}`；
     权重池按 256B 对齐合并成一份 `weights.bin`，权重名加 `<seg>::` 前缀，blob 端口仍用原名（`input` 字段记录），
     每段保存原生 IR 到 `ir/`；导出末尾用 `SegmentGraph.from_manifest` 校验 DAG。

6. **CLI / HTTP 接入**（`cli.py`、`http_server.py`）
   - `export-segments` 按后缀接受 `.json`（原生 IR）或 `.onnx`（可选导入）。
   - `run` 支持 `--plan` 与 `--fallback cpu|gpu|none`；`serve` / `PackService` 同步支持，`/info` 不触发 NPU 初始化。

## 实测证据

- `pytest tests -q`：**69 passed**；`tests/test_phase2_dynamic.py` 全部使用 `GraphBuilder` 原生 IR。
- 真实 WeightPack 原生 IR 重打包（`artifacts/packs/mobilenetv2_ir`、`bert-base_ir`，ONNX 仅作导入源）：

| 模型 | 池大小 | 抽取权重 | blob | graph.json | NPU vs 旧 pack maxabs | 自研 CPU vs NPU maxabs | cos |
|---|---:|---:|---:|---:|---:|---:|---:|
| mobilenetv2 | 6,983,936 B | 106 | 2.44 MB | 99 KB | **0.0** | 4.127e-3 | 0.99999952 |
| bert-base | 14,171,136 B | 9 | 2.81 MB | 432 KB | **0.0** | 1.803e-2 | 0.99999857 |

- 单次冷启动 wall（含 runtime 加载，仅验证链路/数值，不代表稳态性能）：bert 新 NPU 68 ms、自研 CPU 707 ms；
  mobilenetv2 新 NPU/CPU 均在百毫秒级。
- `examples/mlp_e2e.py`：自研 IR → VCL blob → NPU 执行，cos=1.000000，稳态 0.54 ms/infer（1×64×512 MatMul）。
- 多段 tiny DAG：CPU、GPU、`{seg_a: cpu, seg_b: gpu}` 混合路由全通过；`FailExec` 模拟 NPU 异常时自动回退 CPU
  并在 record 记录 `fallback_from="npu"`。

## 当前边界

- 通用路径的 **自动** RoutePlan 还没接 S5 代价模型；目前 plan 由用户显式给出（设备名或逐段 JSON）。
- CPU/GPU 段执行依赖 pack 内保存的自研 IR `ir/*.json`；旧 Phase 1 pack 没有 IR，只能走 NPU。
- NPU 编译仍使用 Intel VCL 编译器独立 DLL `openvino_intel_npu_compiler_loader.dll`（通过 `vcl*` C API 直调，
  不加载 `openvino.dll` / `ov::Core` / NPU plugin）；`bench/` 的历史对照脚本可能仍引用 OpenVINO 作离线基线。
- SDXL 23 段旧路径仍走 `DynamicUNetRuntime` / ComfyUI 专用插件，尚未切成 SegmentGraph + 薄适配器。
- exporter 仍只抽 f16/f32 浮点权重；bf16/int8/int4 权重格式需在 exporter/Graph 层扩展。

## 下一步建议（Phase 2B / Phase 3）

1. 清理/归档 `bench/` 里历史 OpenVINO 对照脚本，确保仓库运行路径无 OpenVINO 依赖。
2. **S5 代价模型自动切分**：测量各设备段级延迟/拷贝/同步代价，自动生成 `RoutePlan`。
3. **SDXL / ComfyUI 薄适配层**：把 SDXL 23 段转成唯一张量名的 manifest，接入 WeightPack + SegmentGraph + RoutePlan。
4. **更多权重格式**：int8/bf16 打包与反量化接入 WeightPack；LLM prefill/decode 分桶与 KV cache 显式张量接口。

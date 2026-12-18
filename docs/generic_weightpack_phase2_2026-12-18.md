# 通用化 Phase 2：跨设备 DAG、CPU/GPU 执行与回退、多段合并打包（2026-12-18）

## 本轮落地内容

1. **WeightPack 保留源 ONNX**（`exporter.py`、`weightpack.py`）
   - 动态 manifest 的 segment 增加 `onnx`（源 ONNX 绝对路径）与 `onnx_bytes`。
   - `build_weightpack(..., include_onnx=True)` 把源 ONNX 复制进 `onnx/<safe>.onnx` 并写回相对路径；
     `validate()` 校验源 ONNX 存在且字节数匹配；`info()` 增加 `onnx_segments`。
   - CLI `export-onnx` / `pack` / `export-segments` 支持 `--no-onnx` 关闭保留。

2. **OnnxSegmentExecutor**（`npux/dynamic/onnx_executor.py`）
   - 用 **OpenVINO（优先）** 或 **ONNX Runtime** 在 `cpu` / `gpu` 上执行 pack 内保留的源 ONNX segment。
   - 输入/输出语义名与 `SegmentGraph` 元数据一致；OpenVINO 编译后输出名被融合改写时按端口位置映射。
   - 惰性编译、按段统计加载耗时/调用次数；缺源 ONNX 或后端不可用时抛 `OnnxSegmentError`。
   - 依赖可选：没有 OpenVINO 时尝试 onnxruntime；都没有时只有真正调用 CPU/GPU 段才报错。

3. **SegmentGraph 跨设备路由与自动回退**（`npux/dynamic/segment_graph.py`）
   - `RoutePlan` 支持默认设备 + 逐段覆盖；`run_pack` 按 plan 按需创建 NPU runtime / CPU / GPU executor，
     只有 plan 确实用到 NPU 时才打开 NPU runtime，纯 CPU/GPU 计划不需要 NPU 设备。
   - `SegmentGraph.run(..., fallback=...)` 支持单 executor 或 `{段名/设备名: executor}`；
     主执行器抛异常时自动改走 fallback，并在 record 记录 `fallback_from` / `fallback_error`。
   - `run_pack(..., fallback="cpu")` 默认 NPU 失败回退 CPU；`--fallback none` 可关闭。

4. **多段 ONNX 合并打包**（`npux/dynamic/multi_export.py`）
   - `build_segment_pack(segments, out_dir, ...)` 一次把多个 ONNX segment 导出为一个自包含 WeightPack：
     权重池按 256B 对齐合并成一份 `weights.bin`，权重名自动加 `<seg>::` 前缀避免跨段重名，blob 端口
     仍用原 initializer 名（由 `input` 记录），可选保留每段源 ONNX 到 `onnx/`。
   - 段间按张量名自动连线；导出末尾用 `SegmentGraph.from_manifest` 校验连通性/环/输出唯一性。
   - CLI 新命令：`export-segments --out-dir ... --segment seg_a=a.onnx --segment seg_b=b.onnx ...`。

5. **CLI / HTTP 接入**（`cli.py`、`http_server.py`）
   - `run` 新增 `--plan`（设备名 / JSON / JSON 文件）、`--fallback cpu|gpu|none`；summary 增加 plan/devices/fallback。
   - `serve` 新增 `--plan`、`--fallback`；`PackService` 不传 executors 时按 plan 懒创建所需 executor，
     默认 CPU 回退，`/info` 保持不触发 NPU 初始化。
   - 新增单测 `tests/test_phase2_dynamic.py`（7 项）：多段打包、CPU/GPU/混合 plan、fallback record、
     无 ONNX 报错、CLI `export-segments` + `run --plan cpu`、HTTP `PackService` CPU 懒加载、单段导出保留 ONNX。

## 实测证据

- `pytest tests -q`：**69 passed**（Phase 1 基线 62 + Phase 2 新增 7）。
- 真实 WeightPack 重新导出（含源 ONNX，`artifacts/packs/mobilenetv2_p2`、`bert-base_p2`）：
  权重池大小与 fingerprint 与原 pack 完全一致，新 pack NPU 输出与原 pack NPU 输出 **bit-exact（maxabs=0.0）**。
  CPU（OpenVINO）执行同一源 ONNX 与 NPU 输出对拍：

| 模型 | 原 pack NPU | 新 pack NPU | 新 pack CPU(OV) | CPU vs NPU maxabs | CPU vs NPU cos |
|---|---:|---:|---:|---:|---:|
| mobilenetv2 | 95.9 ms* | 531.3 ms* | 469.8 ms* | 1.225e-2 | 0.99998957 |
| bert-base | 93.2 ms* | 374.0 ms* | 599.1 ms* | 1.807e-2 | 0.99999857 |

  \* 单次冷启动 wall（含 runtime / OpenVINO 模型加载），只用于确认执行链路与数值对拍，不代表稳态性能。

- 多段 tiny DAG（MatMul+Add+Relu → MatMul+Add）实测：CPU/GPU 单端、`{seg_a: cpu, seg_b: gpu}` 混合路由
  全部通过；`FailExec` 模拟 NPU 异常时两段均自动回退 CPU 并在 record 记录 `fallback_from="npu"`。
- 产物：`artifacts/packs/phase2_verify/summary.json`（本地验证产物，不入库）。

## 当前边界（尚未做）

- 通用路径的 **自动** RoutePlan 还没接 S5 代价模型；目前 plan 由用户显式给出（设备名或逐段 JSON）。
- `OnnxSegmentExecutor` 依赖 pack 内保留的源 ONNX；用 `--no-onnx` 或 Phase 1 旧 pack 的段只能走 NPU，
  CPU/GPU 段会明确报 `OnnxSegmentError`。
- OpenVINO GPU 对极小算子可能按 f16 精度执行（tiny DAG 实测 maxabs ~5.7e-4），与 NPU f16 权重池存在
  正常数值差异；需要 bit-exact 时两端需使用同一精度/同一权重表示。
- SDXL 23 段旧路径（大量重名 `out`）仍走 `DynamicUNetRuntime` / ComfyUI 专用插件，尚未切成
  SegmentGraph + 薄适配器；ComfyUI 插件也尚未接入通用 WeightPack。
- exporter 仍只抽 f16/f32 浮点 initializer；bf16/int8/int4 权重格式需在 exporter/Graph 层扩展。

## 下一步建议（Phase 2B / Phase 3）

1. **S5 代价模型自动切分**：测量各设备段级延迟/拷贝/同步代价，自动生成 `RoutePlan`（含 NPU+GPU 并行与
   CPU 回退阈值），而不是手写逐段计划。
2. **SDXL / ComfyUI 薄适配层**：把 SDXL 23 段索引转成唯一张量名的 manifest，插件切到
   WeightPack + SegmentGraph + RoutePlan，复用已有共享 DRAM 池与 NPU+GPU 并行能力。
3. **多段导出体验补齐**：支持按节点/子图切分 ONNX 的辅助工具、自动识别段间张量名、多输入/多输出 DAG
   与 `onnxruntime` 后端实测（当前机器仅安装 OpenVINO）。
4. **更多权重格式**：int8/bf16 打包与反量化接入 WeightPack；为 LLM prefill/decode 提供分桶与 KV cache 显式张量接口。
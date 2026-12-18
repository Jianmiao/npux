# 通用化 Phase 1：WeightPack + SegmentGraph + 独立运行入口（2026-12-18）

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


## 本轮落地内容

1. **通用权重包 WeightPack**（`npux/dynamic/weightpack.py`）
   - 固化格式：`pack.json + weights.bin + blobs/*.blob`，与模型架构解耦。
   - `pack.json` 兼容 manifest_version=1，并记录 `format=npupack`、`pack_version=1`、`architecture`、`weight_dtype`、`transforms`、`metadata`、`fingerprint`、`runtime_filled`。
   - `build_weightpack(manifest, out_dir, name=..., architecture=..., transforms=..., metadata=...)`：就地或跨目录固化；跨目录自动复制权重池/blob 成自包含包；保留 256B 对齐偏移布局，不重排权重。
   - `WeightPack.load/validate/info/tensors/to_manifest/open_runtime`；校验 pool 大小、blob 存在性、权重 offset 越界、segment 重名。
   - 支持 SDXL 式运行时灌池模型（`pool=null, pool_bytes>0`），需显式 `allow_missing_pool=True`，包标记 `runtime_filled=true`。
   - `DynamicModelRuntime` 可直接接收 `pack.json` 或其目录；`DynamicModelRuntime.from_pack()` 为显式入口。

2. **通用分段执行器**（`npux/dynamic/segment_graph.py`）
   - `SegmentGraph`：从 manifest/WeightPack 自动构建段级张量 DAG，支持拓扑排序、断线/环/重复输出校验。
   - `SegmentExecutor` 接口 + `NPUExecutor`（包装 `DynamicModelRuntime.call`）+ `CallableExecutor`（GPU/CPU/自定义后端适配器）。
   - `RoutePlan`：默认设备 + 逐段覆盖（`{"default":"npu","segments":{"seg_b":"gpu"}}`），为后续代价模型/DP 自动切分留出口。
   - `run_pack()`：加载 pack → 开 NPU 运行时 → 执行全图 → 关闭。

3. **独立 CLI / HTTP 服务**（`npux/dynamic/cli.py`、`http_server.py`）
   - CLI：`python -m npux.dynamic.cli export-onnx|pack|info|validate|run|serve ...`
   - HTTP：`GET /health`、`GET /info`、`POST /run`（JSON + base64 ndarray），单线程 `HTTPServer` 避免 NPU 图并发访问。
   - `PackService` 可脱离 HTTP 被其他 Python 服务/测试复用；executor 可注入。
   - `pyproject.toml` 的 `packages` 补列 `npux.dynamic`。

4. **测试**（`tests/test_weightpack.py`，5 项）
   - WeightPack 跨目录固化 + 偏移不变 + 运行时/独立执行 bit 对拍；
   - 就地打包、runtime_filled、池大小/越界/blob 丢失校验；
   - 段 DAG 拓扑、设备路由、逐段直派、缺输入/环/未知段/重复输出报错；
   - HTTP 服务协议（注入 fake executor）；
   - CLI `export-onnx` + `run`。

## 实测证据

- `pytest tests -q`：**62 passed**。
- 真实非 SDXL 权重包（便携目录 `artifacts/packs/`）：

| 权重包 | 架构 | 段/张量 | 池 MB | CLI 单步 wall | 与原 manifest 运行时对拍 |
|---|---|---:|---:|---:|---|
| `mobilenetv2` | `mobilenet-v2-imagenet` | 1 / 106 | 6.98 | 11.83 ms | bit-exact，maxabs=0.0 |
| `bert-base` | `bert-encoder` | 1 / 9 | 14.17 | 49.09 ms | bit-exact，maxabs=0.0 |

- HTTP 真实 NPU 冒烟（mobilenetv2 pack）：`/health`、`/info`、`POST /run` 正常；HTTP 输出与原 manifest 运行时逐位一致（maxabs=0.0），单段 wall 12.26 ms。
- 产物：`artifacts/packs/mobilenetv2/`、`artifacts/packs/bert-base/`（含 `pack.json`、`weights.bin`、`blobs/`、`cli_run_summary.json`）。

## 当前边界（尚未做）

- 通用 ONNX 段的 GPU/CPU 执行后端还没接：`SegmentGraph` 已有 `RoutePlan`/`SegmentExecutor` 插槽，但独立场景目前只有 `NPUExecutor`；GPU 路径仍走 SDXL 专用的 PyTorch hook。
- `exporter.py` 仍只抽 f16/f32 浮点 initializer；WeightPack 字段本身不限 dtype，但 bf16/int8/int4 打包/反量化需在 exporter/Graph 层补。
- 多段 DAG 要求张量名唯一且跨段按名连线；SDXL 旧 23 段（大量重名 `out`）仍走 `DynamicUNetRuntime`/ComfyUI 专用路径，尚未改为 SegmentGraph + 薄适配器。
- ComfyUI 插件尚未切换为薄适配层（仍直接绑 SDXL index/UNet 结构）。
- HTTP 服务为单请求串行、无鉴权/队列，定位本机或内网调用原型。

## 下一步建议（Phase 2）

1. 把 SDXL 23 段 manifest 改成节点级张量 DAG 或桥接器，ComfyUI 插件改为 WeightPack + RoutePlan 薄适配。
2. 增加 `IRSegmentExecutor`（保留每段原生 IR 图，GPU/CPU 用自研执行器执行），实现真正跨设备 DAG 执行与自动回退。
3. 多段合并池导出批量 API（一次把多段 ONNX/子图打成一个 WeightPack）。
4. 接 S5 代价模型生成 RoutePlan（含拷贝/同步代价），LLM prefill/decode 分桶、KV cache 作为显式输入输出张量。
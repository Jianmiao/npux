# 清理记录：彻底移除 ONNX 链路（2026-12-18）

## 决策

按用户明确要求：项目主线改为「原生 IR + `torch.export` 桥接 + 原生权重」，
不保留 ONNX 前端、`.onnx` 加载分支、ONNX 版模型图生成链路及相关资产/实验脚本。
外部 PyTorch 模型统一由 `npux.frontend.torch_export`（`torch.export` ATen 图 →
NPU 子图 + PyTorch XPU/CPU 回退）接入；手写/自定义图走 `npux.ir.GraphBuilder`
与 `.graph.json`。

## 删除内容

### 核心代码
- `npux/frontend/onnx_frontend.py`、`onnx_dynamic.py`、`control_flow.py`
- `npux/decoders/`（整个 `qwen35` 图解码包，含 `embed/full/graphs/norm_init/quantize/recur`）
- `npux/gguf_weights.py`、`npux/coldstart.py`、`npux/nf_load.py`
- `npux/loader.py` 移除 `.onnx` 检测与加载分支，`FORMATS=("safetensors","pth","gguf")`
- `npux/dynamic/` 移除 `build_dynamic_onnx`、`export-onnx` CLI、`.onnx` 多段/原生权重分支；
  `export-graph <graph.json>` 取代 `export-onnx`；`native_weights` 仅支持 safetensors/pth/gguf
- `npux/coverage.py` 重写为原生 IR JSON 口径（`load_graph` + `op.type`），不再 import `onnx`
- `npux/capability.py`、`npux/nfir.py`、`npux/frontend/ir_export.py` 去掉 ONNX 入口依赖与字样
- `npux/diffusion/segments.py` / `seg_compile.py` 改用 `npux.frontend.torch_export.export_module_graph`
- `pyproject.toml` 的 dev 依赖移除 `onnx`
- `npux/`、`tests/`、`examples/`、`comfy_plugin/` 中不再含任何 `onnx` 字样（区分大小写/不区分大小写均为 0）

### 测试与 bench
- 删除 `tests/test_g3_shape_control.py`（纯 ONNX 控制流测试）、`tests/test_g6_matrix.py`
- 迁移 `tests/test_dynamic_generic.py`、`test_g2_longtail_ops.py`、`test_g4_native_mount.py`、
  `test_weightpack.py`、`test_smoke.py` 到原生 IR / 原生权重
- 删除 bench 下 109 个依赖 ONNX 或已删模块的脚本（`g6_matrix.py`、`p2_formats.py`、
  `p3_regression.py`、`p10_*/p11_*` Qwen ONNX 链路、各类 `probe_*`/`build_*decode*` 等）
  及 89 个含 ONNX 数据的日志/JSON 报表
- 重写 `bench/selfcheck.py`：快检 = pytest + `bench/poc_torch_export_npu.py`，
  `--full` 追加 `examples/mlp_e2e.py`
- 保留并清洗运行时能力表 `bench/s2_op_capability.json`、`bench/s2_query_network.json`：
  去掉 `.onnx` 扩展名并把 `onnx::` 层名前缀改为 `graph::`，数值结论不变

### 模型资产
- 删除 92 个 tracked `.onnx`（约 30 KB 语料/探针）
- 删除本地 482 个 `.onnx` 运行产物（约 35.8 GB，含 `models/` 下五个大模型与
  `artifacts/packs/*/onnx/`、Qwen3.5 4B 图集等）；仓库内外不再有任何 `.onnx` 文件

### 文档
- `README.md`、`docs/usage.md`、`docs/architecture.md` 更新为无 ONNX 口径
  （入口：原生 IR、`torch.export`、safetensors/pth/gguf 原生权重）
- 其余含 ONNX 的历史实验/里程碑文档顶部加「ONNX 清理历史记录」横幅，保留为归档证据

## 清理后验证

- `pytest tests -o addopts="" -q --disable-warnings`：**102 passed, 3 warnings**
- 关键回归：`test_torch_export_poc.py` 中 NPU 切分 `Gemm/Relu/Gemm → fallback(sin) → ReduceMean/Add`
  与 `torch.export` XPU/CPU 回退路径正常（能力表恢复后 `supports()` 恢复判定）
- `npux` 导入冒烟：`npux`、`npux.loader`、`npux.dynamic`、`npux.coverage`、`npux.capability`、
  `npux.diffusion.segments`、`npux.frontend.torch_export` 均可导入
- `git grep -i onnx -- npux tests examples comfy_plugin bench pyproject.toml` 无命中
- `Get-ChildItem -Recurse -Filter *.onnx`（排除 `.venv`）为 0 个

## 后续接入方式

1. 手写/导出图：`npux.ir.GraphBuilder` 构图或保存 `.graph.json`，走
   `npux.dynamic.cli export-graph` / `build_dynamic_graph`；
2. PyTorch 模型：`npux.frontend.torch_export.TorchExportRunner`，
   自动把能力表支持的子图切给 NPU（经 VCL 编译 + Level Zero 执行），
   不支持的算子留在 PyTorch XPU/CPU 回退；
3. 权重始终直读原始文件（safetensors/pth/gguf）或共享内存池，不生成 `weights.bin` / 量化副本。
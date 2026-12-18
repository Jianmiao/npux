# SDXL / ComfyUI 切换 WeightPack + SegmentGraph 薄适配层（2026-12-18）

## 目标

把旧版 SDXL 23 段专用路径的「拓扑/调度」抽到通用 `WeightPack + SegmentGraph`，同时不重写
已经调好的 NPU 图、重图预取、共享拓扑组和 5.12GB DRAM 池实现。

## 实现

- `npux/dynamic/sdxl_adapter.py`
  - 新增 `build_legacy_dag()`：从旧索引的 `conv_in/res/tr/down → mid → up/up3 → out` 顺序
    生成带全局张量名的 DAG；res 后紧跟 tr 时由 tr 产出 skip（有 ckpt scan 时优先用
    `seg_compile.scan` 的 emit 标记）。
  - skip 按旧 `DynamicUNetRuntime.run()` 的 `reversed(hs)+pop` 语义接线，`out45` 的
    `skip0/skip1` 分别接最新/次新的两个 skip（真实索引为 in4_tr / in3_down）。
  - 段输入条目同时记录全局张量 `name` 与 blob 局部端口 `port`；输出张量除最终 `out`
    外均用 `<segment>_out`，避免 `SegmentGraph` 重复生产者报错。
  - 新增 `write_legacy_sdxl_pack()` / CLI `--pack-dir`：固化成 `runtime_filled=True` 的
    `WeightPack`（`pool=None`，池继续由 `DynamicUNetRuntime` 从 checkpoint+LoRA 灌入）。
- `npux/dynamic/sdxl_thin.py`
  - `SDXLSegmentExecutor`：把 `SegmentGraph` 传入的全局张量 feeds 映射回旧运行时端口；
    兼容 `DynamicUNetRuntime`（返回 ndarray）与 `DynamicModelRuntime`（返回语义 dict）。
  - `SDXLThinRuntime`：`run()` 走 `SegmentGraph.run()`；`run_prefix()` 执行到指定段并返回
    `(h, remaining_skips)`，`remaining_skips` 按早期→晚期排列，GPU 后缀 `pop()` 语义不变。
- `comfy_plugin/ComfyUI-NPUX/npux_plugin_runtime.py`
  - prestartup 在 `DynamicUNetRuntime` 灌池/建图后构建并校验 SDXL pack，创建
    `SDXLThinRuntime` 存入共享状态；日志输出 `thin adapter ready`（段数/skip 数/指纹）。
  - 采样 hook 的整图 NPU 分支和 hybrid 前缀切分改用 `thin.run()` / `thin.run_prefix()`；
    旧 `rt.run()` 路径保留为兜底。

## 验证

- 真实索引 `artifacts/blobs/136x240_dyn/index.json` + 配置 checkpoint：
  - `WeightPack`：23 段、1672 权重、`pool_bytes=5120.34MB`、`runtime_filled=True`、
    `validate()` 通过；构建耗时 1.93s。
  - `SegmentGraph`：inputs `['x','emb','ctx']`，outputs `['out']`，9 个 skip，
    `out0..out8` 与 `out45` 接线核对正确。
- 测试：`tests/test_sdxl_adapter.py` 由 2 项增至 6 项；全量 `pytest tests -q` **82 passed**。
  - 覆盖最小 DAG（含 up3）、pack 固化与 blob 复制、`run`/`run_prefix` 数值与剩余 skip
    顺序、`DynamicModelRuntime` 语义输入映射。
- `python -m compileall -q npux tests` 与插件三文件 `py_compile` 通过。
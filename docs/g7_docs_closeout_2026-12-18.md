# G7：文档与对外收口

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


> **后续清理说明（2026-12-18）**：本文保留 G7 当时的收口记录。随后按用户决定删除了自研 OpenCL GPU 后端
> 与 QDQ 实验（含 `docs/qdq_int8_2026-12-18.md`），当前以 README / `docs/usage.md` 与
> `docs/cleanup_gpu_qdq_2026-12-18.md` 为准：测试 **104 passed**，G6 **24/24 cells**。

日期：2026-12-18 ｜ 环境：REDMIBOOKPRO14（Windows）

## 目标

更新 README / 使用文档，写清支持范围与已知不支持清单、三行上手示例（加载原始权重 → 选设备/路由 → 运行）；
归档可选 QDQ 实验说明，避免被误解为主线格式；验收标准：文档与代码能力一致，新用户按文档可跑通
mobilenetv2 与 SDXL 两个示例。

## 改动

| 文件 | 内容 |
|---|---|
| `docs/usage.md`（新增） | 新用户指南：安装、三行上手、mobilenetv2（Python API / WeightPack CLI / 原生挂载 / G6 矩阵）、SDXL（ComfyUI 插件 / `verify_sdxl_whole_unet_npu.py` / 最小 Python 用法）、支持范围表、已知不支持清单、可选 QDQ 实验归档、自检排障。 |
| `README.md` | 测试徽章与数量 78→**121 passed**；顶部补三行上手；能力表更新原生挂载、自动 profile、G6 矩阵、SDXL 整条 UNet NPU；新增 G1–G7 完成记录表；实测结果补 G6/G4 数据；用法更新 `--plan auto` 默认自动采集与 `--no-auto-profile`；结构补 `g6_matrix.py`/`docs/usage.md`；已知限制按当前代码能力重写；明确 QDQ 已归档非主线。 |
| `docs/qdq_int8_2026-12-18.md` | 顶部加归档横幅：可选实验、非主线，离线 QDQ 写 int8 副本与「不重打包、不额外复制」初衷相悖，默认路径与 G1–G7 均不触发。 |
| `docs/generalization_plan.md` / `docs/goal.md` / `docs/roadmap.md` | 标记 G7 完成，更新进度锚点与当前未达标项只剩 GPU 自研支线的指标/算子缺口。 |

## 验收实测

以下均按 `docs/usage.md` 的命令在 REDMIBOOKPRO14 上实际执行：

1. **mobilenetv2 — Python 三行示例**
   - `nf.load("models/mobilenetv2.onnx", device="npu")` 加载并运行 `(1,3,224,224)` 输入，
     输出 key=`['output']`、shape `(1,1000)`。
2. **mobilenetv2 — WeightPack CLI 示例**
   - `export-onnx models\mobilenetv2.onnx --out-dir artifacts\g7_demo\mobilenetv2_pack ...`
     成功：100 节点 / 106 权重 / compile 2.643s / pack 6.98MB；
   - `validate` 通过；
   - `run --plan auto --repeat 2` 成功，段 `mobilenetv2` 落 `npu`，单段 wall 8.694ms，输出写入 `y.npy`。
3. **mobilenetv2 — G6 矩阵**
   - `bench/g6_matrix.py --reps 3`：**35/35 cells ALL GREEN**，failed=0，expected_gaps=1，66.36s。
4. **SDXL — 独立整条 UNet 示例**
   - `python -m npux.dynamic.cli validate artifacts\blobs\136x240_dyn\pack.json`：
     `segments=23`、`tensors=1672`、`pool_bytes=5120340744`、`runtime_filled=true`、fingerprint 校验通过。
   - `python bench\verify_sdxl_whole_unet_npu.py --skip-legacy --ckpt <本地 SDXL> --index <index.json> --pack <pack.json>`：
     runtime load 6.9s，thin full UNet 17.15s，`segs=23`，`devices=['npu']`，输出 finite，maxabs=1.0859375，
     23/23 段全 NPU（G1 另已记录 thin vs 旧 `rt.run` maxabs=0 / cos=1.0）。
   - ComfyUI 插件安装/配置/节点与工作流、8/10 步性能数据见 `comfy_plugin/ComfyUI-NPUX/README.md`，
     `docs/usage.md` 第 4.1 节给出完整入口步骤。
5. **全量测试**
   - `.\.venv\Scripts\python.exe -m pytest tests` → **121 passed, 3 warnings in 30.14s**。

## 结论

- 文档与当前代码能力一致：支持范围、已知不支持项、三行上手、mobilenetv2 与 SDXL 双示例均可复跑；
- QDQ 实验说明已归档并明确非主线；
- G7 验收完成，`docs/generalization_plan.md` G1–G7 全链路收口。
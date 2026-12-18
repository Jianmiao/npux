# G6：泛化回归矩阵

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


> **后续清理说明（2026-12-18）**：本文保留 G6 当时的验收记录（含当时仍存在的自研 OpenCL GPU 列）。
> 随后按用户决定删除了自研 OpenCL GPU 后端与 QDQ 实验，当前 `bench/g6_matrix.py` 为 CPU/NPU 两设备矩阵
> **24/24 cells ALL GREEN**（0 expected_gap、1 expected_fallback）；当前状态见 `docs/cleanup_gpu_qdq_2026-12-18.md`。

日期：2026-12-18 ｜ 环境：REDMIBOOKPRO14（Windows / Intel Arc iGPU + Meteor Lake NPU）

## 目标

把「基准模型 × 权重格式 × 设备组合（CPU / NPU / GPU / 混合）」固化成一条可复跑命令，
同时输出机器可读 JSON 与人读 Markdown 报表；矩阵全绿的同时，对已知缺口（回退或未实现算子）
给出可定位的算子名，而不是把问题埋在报错里。

## 代码改动

| 文件 | 内容 |
|---|---|
| `bench/g6_matrix.py`（新增） | 三层真执行矩阵：① 五基准模型（resnet18 / mobilenetv2 / bert-base / whisper-tiny-encoder / qwen2.5-0.5b-prefill）× CPU/NPU/GPU；② `mobilenetv2_2seg` 的 4 种混合路由（npu+cpu / npu+gpu / gpu+cpu / cpu+gpu）；③ mobilenetv2 两段 pack 经 G4 原生挂载为 ONNX/safetensors/pth/gguf（去 `weights.bin`）× CPU/NPU/GPU/混合；外加 `abs_relu.onnx` 自动回退与 GPU 缺口探针。判据：失败/形状不一致/非有限/cos<0.999 为红；`expected_fallback`/`expected_gap` 单独记录、不计红线但保留在缺口汇总。支持 `--models`、`--reps`、`--out`、`--no-formats`、`--no-mixed`、`--no-probes`。 |
| `npux/backends/gpu/cl_dev.py` | 为 GPU 后端补齐 `Identity` 算子；`Identity(weight)` 直接别名到常驻权重 buffer（whisper 有 39 个共享权重 Identity），避免走慢速动态 GEMM；权重数值/形状读取兼容别名；修复动态 MatMul 在 B 无批量维时的批量维合并与 Gemm bias 处理；LayerNorm/Clip/Conv 常量参数兼容 Identity 常量 buffer。 |
| `npux/cl/kernels.py` | `EW_SRC` 新增 `copy_k`，供 `Identity` 非权重张量拷贝使用。 |
| `tests/test_g6_matrix.py`（新增） | 2 项：矩阵判据/汇总/报表（含 expected_gap 与红线隔离）；GPU 上 `Identity(weight)` 经 MatMul、Gemm transB=1 与 bias 的数值对拍及别名断言。 |
| `bench/selfcheck.py` | `--full` 追加「G6 泛化矩阵」步骤（`--reps 1`）。 |

## 实测结果（`artifacts/g6/g6_matrix.json` / `artifacts/g6/g6_report.md`）

运行：`.\.venv\Scripts\python.exe bench\g6_matrix.py --reps 3`
结论：**G6 ALL GREEN cells=35/35 failed=0 expected_gaps=1 elapsed=66.36s**（完整日志 `artifacts/g6_run.log`）。

### 1. 基准模型 × 设备（ONNX 原生权重，cos vs CPU 参考）

| 模型 | 计算覆盖 | CPU | NPU | GPU |
|---|---:|---|---|---|
| resnet18 | 100% | cos=1.000000 22.60 ms | cos=1.000000 3.11 ms | cos=1.000000 6.42 ms |
| mobilenetv2 | 100% | cos=1.000000 28.44 ms | cos=0.999982 1.90 ms | cos=0.999993 5.23 ms |
| bert-base | 100% | cos=1.000000 195.20 ms | cos=1.000000 18.64 ms | cos=1.000000 34.53 ms |
| whisper-tiny-encoder | 100% | cos=1.000000 280.74 ms | cos=1.000000 33.41 ms | cos=1.000000 186.39 ms |
| qwen2.5-0.5b-prefill | 100% | cos=1.000000 548.19 ms | cos=0.999999 38.35 ms | cos=1.000000 99.71 ms |

GPU 后三个模型的时延与 S7 自研 OpenCL 内核的既知水平一致（whisper 受动态注意力 GEMM 带宽限制，
GPU 自研仍为实验支线、不阻塞 NPU 主线）；精度修复前后 whisper GPU 曾因 `Identity` 走动态 GEMM 慢到
340 ms 且早期报 `DevUnsupported`，本轮修复后 39 个共享权重 Identity 全部走别名、cos 达 1.000000。

### 2. 混合设备执行（mobilenetv2_2seg）

| 路由 | cos | max_abs | median |
|---|---:|---:|---:|
| npu + cpu | 0.999990 | 0.010931 | 24.20 ms |
| npu + gpu | 0.999990 | 0.010952 | 11.04 ms |
| gpu + cpu | 0.999992 | 0.010202 | 21.94 ms |
| cpu + gpu | 0.999993 | 0.010102 | 22.16 ms |

### 3. 权重格式 × 设备（mobilenetv2_2seg 原生挂载，无 weights.bin）

| 格式 | 原生文件 | CPU | NPU | GPU | 混合(NPU+CPU) |
|---|---:|---|---|---|---|
| onnx | 13.99 MB | cos=0.999993 32.37 ms | cos=0.999991 6.68 ms | cos=0.999992 7.91 ms | cos=0.999990 21.50 ms |
| safetensors | 13.96 MB | cos=0.999993 30.31 ms | cos=0.999991 6.76 ms | cos=0.999992 7.46 ms | cos=0.999990 29.92 ms |
| pth | 13.98 MB | cos=0.999993 31.16 ms | cos=0.999991 6.53 ms | cos=0.999992 8.01 ms | cos=0.999990 21.90 ms |
| gguf | 13.96 MB | cos=0.999993 43.02 ms | cos=0.999991 7.07 ms | cos=0.999992 8.10 ms | cos=0.999990 23.64 ms |

四种格式均为 16/16 通过，`native_mount=True` 且 `weights.bin` 不存在。

### 4. 回退与缺口探针

| 探针 | 状态 | 路由/算子 | 说明 |
|---|---|---|---|
| abs_relu/auto | EXPECTED_FALLBACK | cpu:Abs → npu:Relu → cpu:Abs → npu:Add | NPU 不支持 Abs 自动切 CPU，其余段落 NPU，max_abs=0.001318 |
| abs_relu/gpu | EXPECTED_GAP | blocked_ops=["Abs"] | `ClUnsupported: gpu_cl 不支持这些算子：['Abs']`，作为缺口定位样例保留 |

## 测试

- `tests/test_g6_matrix.py`：2 项通过。
- 全量 `pytest tests -q`：**121 passed**（G5 119 + G6 2）。
- `bench/selfcheck.py --full` 已接入 G6 矩阵步骤。

## 边界

- G6 时延只记录不设硬红线；判据为执行成功、输出形状一致、数值有限、cos ≥ 0.999。
- GPU 自研（`gpu_cl`）仍是实验支线：Abs 等部分算子未实现会明确报 `ClUnsupported` 并在矩阵里以
  `expected_gap` 点名；NPU 主线五模型计算覆盖均为 100%。
- `artifacts/g6/` 为运行产物（已被 `.gitignore` 忽略），可随时用脚本重建。
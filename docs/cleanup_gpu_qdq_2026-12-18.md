# 清理记录：删除自研 OpenCL GPU 后端与离线 QDQ 实验（2026-12-18）

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


## 决策

按用户明确要求：

1. 自研 OpenCL GPU 后端不是当前项目需要的能力，直接删除；
2. 离线 QDQ 实验（写一份 int8 权重副本）违背「直接读原始权重、不额外复制」的初衷，也删除；
3. SDXL ComfyUI 并行中的 GPU 分支仍是 PyTorch XPU，属于独立路径，保留；
4. 通用 ONNX `QuantizeLinear` / `DequantizeLinear` 算子与通用 Qwen 量化权重解码属于模型支持能力，
   不是离线 QDQ 实验，保留。

## 删除内容

### 自研 OpenCL GPU 后端
- `npux/backends/gpu/`（`__init__.py`、`cl_backend.py`、`cl_dev.py`、`cl_ops.py`）
- `npux/cl/`（OpenCL 内核与运行时：`kernels.py`、`kernels_gd.py`、`kernels_gdb.py`、
  `kernels_gdv.py`、`kernels_s7.py`）
- 专项测试：`tests/test_gpu_backend.py`、`tests/test_cl_kernels.py`、`tests/test_s7_ew.py`
- GPU 专用 bench：`bench/s7_*`（全部 S7 OpenCL 内核脚本与结果）
- 生产/矩阵路径：`Engine`、`loader`、`nf_load`、`nfir`、`IRSegmentExecutor`、
  `SegmentGraph`、`auto_plan`、`schedule/cost`、CLI、HTTP、`bench/g6_matrix.py` 中的
  `gpu`/`gpu_cl` 分支与单元格

### 离线 QDQ 实验
- `npux/dynamic/qdq.py`
- `tests/test_qdq.py`
- `docs/qdq_int8_2026-12-18.md`
- `bench/p11_qdq.py`、`bench/p11_qdq_probe.py`、`bench/p11_qdq_probe.log`、`bench/dbg_qdq_pct.py`
- `bench/p11_qwen35_9b_stream.py` 中的 QDQ 分支改为提示实验已删除

## 清理后行为

- `nf.load(..., device=...)` 仅接受 `cpu` / `npu` / `auto`；`device="gpu"` 明确抛 `LoadError`。
- `--plan` / `--fallback` 仅支持 `cpu`、`npu`（混合 plan 中段设备也只能是 `cpu`/`npu`）、`none`；
  `IRSegmentExecutor` 仅支持 CPU。
- G6 回归矩阵改为 CPU/NPU 两设备口径：
  - 五模型 × CPU/NPU：10 cells
  - mobilenetv2_2seg 混合路由（npu+cpu、cpu+npu）：2 cells
  - 四格式原生挂载（ONNX/safetensors/pth/gguf）× CPU/NPU/混合：12 cells
  - `abs_relu` 自动回退探针：`expected_fallback`（不计红线，expected_gaps=0）
  - 合计 **24 cells**
- SDXL ComfyUI 插件、`SDXLThinRuntime`、共享 DRAM 权重源与 PyTorch XPU 并行路径未改动。

## 验证结果（REDMIBOOKPRO14）

- `pytest tests -q`：**104 passed**（3 warnings，30s 级）
- `bench/g6_matrix.py --reps 3`：**G6 ALL GREEN cells=24/24 failed=0 expected_gaps=0 elapsed=62.47s**
  （快速 `--reps 1` 为 61.17s）
  - 五模型 CPU/NPU 精度 cos ≥ 0.99998（mobilenetv2 cos=0.999982，其余 ≥0.999999）
  - 四格式 × CPU/NPU/混合 12/12 全绿，混合 cos ≥0.999990
  - `abs_relu` 自动切分 `cpu(Abs) → npu(Relu) → cpu(Abs) → npu(Add)` 记录为 expected_fallback
- 产物：`artifacts/g6/g6_matrix.json`、`artifacts/g6/g6_report.md`（本地不入库）
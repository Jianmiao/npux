# NPUX — Intel NPU × XPU 自建推理后端

[![tests](https://img.shields.io/badge/tests-78%20passed-brightgreen)](https://github.com/Jianmiao/npux)
[![python](https://img.shields.io/badge/python-%3E%3D3.10-blue)](https://github.com/Jianmiao/npux)

NPUX 是一个面向 Intel Meteor Lake 平台的自研推理后端：核心路径绕开 OpenVINO runtime，
直接使用编译器 C 接口（VCL）与 Level Zero 扩展（`ZE_extension_graph`）在 NPU3720 上执行；
同时支持 Intel Arc GPU（XPU）参与计算，让 NPU 与 GPU 共用同一份 DRAM 原始权重池并行推理。

仓库：<https://github.com/Jianmiao/npux>

```
ONNX / safetensors / pth / gguf
        │  前端 / IR / NFIR / 通用 WeightPack
        ▼
   VCL 编译 ──> blob(ELF64) ──Level Zero──> Intel NPU3720
        │
        └── 共享 DRAM 权重池（zeMemAllocHost）──> NPU + XPU 并行
```

## 现在能做什么

| 能力 | 状态 |
|---|---|
| ONNX → IR → blob → NPU 执行 | 通；resnet18 / mobilenetv2 / bert / whisper / qwen2.5-0.5b 五模型回归全绿 |
| 算子类型覆盖 | **59/62 = 95.16%**（口径见 `docs/coverage_gap.md`） |
| 四格式加载 | `.onnx` / `.safetensors` / `.pth` / `.gguf`；同一权重重建出同一 SHA256 IR 指纹 |
| 三端执行 | `device="cpu" / "npu" / "gpu"`；`"auto"` 按能力 + 代价模型切分 |
| 通用权重包 | **WeightPack**：`pack.json + weights.bin + blobs/*.blob + ir/*.json`，与模型架构解耦；运行时不依赖 OpenVINO/ONNX Runtime |
| 通用图与路由 | **SegmentGraph / RoutePlan / IRSegmentExecutor**：NPU/CPU/GPU 跨设备 DAG、自研 IR 执行、自动回退、多段合并打包、CLI 与 HTTP 服务 |
| SDXL + ComfyUI | 共享 5.12GB DRAM 池；界面可切换纯 GPU / NPU only / NPU+GPU 并行 |
| 变长输入 | shape bucketing；超最大桶默认回退 CPU（可关） |
| KV cache / 量化 | llama/qwen 构造器支持增量解码；int8 读取与反量化往返逐位一致 |
| blob 兼容预检 | `npux.compat.check_blob()`，编译前拦版本不匹配 |

### 实测结果（本机，非对外基准）

- 五模型 NPU 延迟（min of 7）：resnet18 3.40 ms、mobilenetv2 2.27 ms、bert 15.57 ms、
  whisper-tiny 33.73 ms、qwen2.5-0.5b prefill 39.24 ms，cos 全部 ≥0.99998。
- SDXL 1080×1920，8 步（ComfyUI 0.19.3）：纯 GPU API wall 159.44 s、采样约 131 s；
  NPU+GPU 并行 API wall **134.95 s**、采样合计 **97.35 s**（稳态约 11.9 s/步），
  成图对纯 GPU PSNR 25.95 dB；10 步并行 API wall **155.56 s**、采样 117.41 s。
- 通用 WeightPack（独立 CLI / HTTP）与原子图运行时逐位一致（maxabs=0.0）：
  mobilenetv2 池 6.98 MB / 106 张量 / 11.83 ms；bert-base 池 14.17 MB / 9 张量 / 49.09 ms。
- Phase 2 跨设备 DAG：真实 mobilenetv2 / bert-base 重打包为原生 IR 包后，新 pack NPU 输出与原 pack
  **bit-exact（maxabs=0.0）**；自研 CPU 后端与 NPU 对拍 cos 0.9999995 / 0.9999986
  （maxabs 4.1e-3 / 1.8e-2，来自 f16 权重与 CPU 浮点路径差异）。ONNX 仅作为可选外部模型导入器，不进入运行路径。
- 测试：`.\.venv\Scripts\python.exe -m pytest tests -q` → **78 passed**。

## 安装与跑通

环境要求：Windows + Intel Meteor Lake NPU（已安装 NPU 驱动）；Python ≥ 3.10。

```powershell
git clone https://github.com/Jianmiao/npux.git
cd npux
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,formats,hf]"
.\.venv\Scripts\python.exe examples\mlp_e2e.py          # 最小端到端 + numpy 对拍
.\.venv\Scripts\python.exe -m pytest tests -q            # 78 passed
```

运行时（`npux/`、`examples/`、`tests/`）不 import、不加载 OpenVINO runtime 或 ONNX Runtime。
NPU 编译仅借 Intel VCL 编译器独立组件 `openvino_intel_npu_compiler_loader.dll`（不经过 `ov::Core`/NPU plugin；
可用 `OV_NPU_LIBS` 指向系统或独立安装目录）。`bench/` 里的历史对照脚本可能使用 OpenVINO 作为离线尺子，
不属于推理链路。`models/` 与 `bench/artifacts/` 下的测试模型、中间张量和生成的 blob 属于本地运行产物，不入库。

真实 HF 权重验证（`bench/p6_hf.py`）会读取 `bench/artifacts/hf/` 下三个 tiny checkpoint：
`tiny-random-LlamaForCausalLM`、`tiny-Qwen2ForCausalLM-2.5`、`tiny-random-BertModel`。
目录不存在时先用 `huggingface_hub.snapshot_download` 拉取（bert 仓库需额外拉 `pytorch_model.bin`
再转 safetensors，脚本头注释有说明）。

## 用法

### Python API

```python
import numpy as np
import npux as nf

# ONNX
m = nf.load("models/resnet18.onnx", device="npu")
y = m.run({"input": np.random.randn(1, 3, 224, 224).astype(np.float32)})

# 权重容器 + 架构构造器（safetensors / pth / gguf）
m = nf.load(
    "bench/artifacts/p2/llama_tiny.safetensors",
    config=dict(model_type="llama", hidden_size=32, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2,
                intermediate_size=64, rms_norm_eps=1e-6),
    device="npu", buckets=[16, 32, 64, 128],
)
m.warm_buckets()
out = m.run({"hidden": np.random.randn(1, 40, 32).astype(np.float32)})
print(m.summary())
```

- `device="auto"`：按能力表逐算子选端；一段能整体落 NPU 就不切。
- `m.run(feeds, copy_output=False)`：返回 NPU IO 槽位视图，省一次输出拷贝；视图只在下一次
  run 前有效，跨轮保留请用默认 `copy_output=True`。
- 超最大桶：默认按真实长度现建 CPU 图跑完（`stats["overflow_cpu"]` 计数）；
  `NPUX_NO_OVERFLOW=1` 恢复严格报错。
- 显存/内存预检：`NPUX_MEM_LIMIT_GB`（默认 4 GiB），超限在编译前拒绝并给数字。

### 通用 WeightPack + CLI / HTTP

```powershell
# ONNX（可选导入源）→ 原生 IR graph.json + 动态 blob/pool → WeightPack
.\.venv\Scripts\python.exe -m npux.dynamic.cli export-onnx model.onnx --out-dir out\pack_my `
    --name my_model --architecture my-arch --weight-dtype float16

# 多段自研 IR graph.json（或可选 ONNX 导入）→ 单个 WeightPack（段间按张量名连线）
.\.venv\Scripts\python.exe -m npux.dynamic.cli export-segments --out-dir out\pack_dag `
    --segment seg_a=seg_a.json --segment seg_b=seg_b.json --name my_dag

# 查看 / 校验
.\.venv\Scripts\python.exe -m npux.dynamic.cli info out\pack_my\pack.json
.\.venv\Scripts\python.exe -m npux.dynamic.cli validate out\pack_my\pack.json

# 独立推理：默认 NPU，可指定 CPU/GPU 或逐段混合 plan，失败自动回退 CPU
.\.venv\Scripts\python.exe -m npux.dynamic.cli run out\pack_my\pack.json `
    --input x=in\x.npy --out out\y.npy --repeat 3
.\.venv\Scripts\python.exe -m npux.dynamic.cli run out\pack_dag\pack.json `
    --plan '{"default":"npu","segments":{"seg_b":"cpu"}}' --fallback cpu `
    --input x=in\x.npy --out out\y.npy

# 自动路由：按 S5 代价模型（拷贝/同步/段边界开销）自动选设备
.\.venv\Scripts\python.exe -m npux.dynamic.cli run out\pack_dag\pack.json `
    --plan auto --fallback cpu --input x=in\x.npy --out out\y.npy

# 未知模型先分设备实测段耗时，写 out\pack_dag\profile.json；之后再 --plan auto 会自动读取
.\.venv\Scripts\python.exe -m npux.dynamic.cli profile out\pack_dag\pack.json `
    --input x=in\x.npy --devices npu,cpu --repeat 3 --warmup 1

# 本机 HTTP 服务（GET /health、GET /info、POST /run；同样支持 --plan / --fallback）
.\.venv\Scripts\python.exe -m npux.dynamic.cli serve out\pack_my\pack.json --port 8765 --plan cpu
```

Python 侧可直接用 `WeightPack`、`SegmentGraph`、`IRSegmentExecutor`、`build_segment_pack` 和
`run_pack` 组合跨设备 DAG；打包格式、SegmentGraph / RoutePlan 与 Phase 1 边界见
[docs/generic_weightpack_phase1_2026-12-18.md](docs/generic_weightpack_phase1_2026-12-18.md)，
Phase 2 跨设备执行/回退/多段合并见
[docs/generic_weightpack_phase2_2026-12-18.md](docs/generic_weightpack_phase2_2026-12-18.md)，
代价模型自动 RoutePlan 见
[docs/auto_route_plan_2026-12-18.md](docs/auto_route_plan_2026-12-18.md)。

### ComfyUI 插件（SDXL，NPU + GPU 并行）

插件位于 `comfy_plugin/ComfyUI-NPUX/`：把整个目录复制到 ComfyUI 的 `custom_nodes/` 下，
复制 `npux_config.example.json` 为 `npux_config.json` 并填写本机路径后重启 ComfyUI。

- `NPUXLoadSDXL`：从共享 DRAM 池加载 SDXL UNet，输出 `MODEL / CLIP / VAE`。
- `NPUXSetMode` / `NPUXSampler`：在界面中控制 `enable_npu` 与 `npu_gpu_parallel`。
- `NPUXStatus`：查看共享池、驻留图与混合切分状态。

详细安装、配置项、节点说明与性能记录见
[comfy_plugin/ComfyUI-NPUX/README.md](comfy_plugin/ComfyUI-NPUX/README.md)。

## 性能：NPUX 五模型实测

`bench/p3_regression.py` 在本机跑五模型 CPU/NPU 回归（同进程中位，完整表见
[docs/performance.md](docs/performance.md)）：NPU 相对 CPU 参考实现快 **8.97–15.95×**。
resnet18 2.999 ms（CPU 29.968）、mobilenetv2 1.915 ms（30.537）、bert-base 14.616 ms（202.580）、
whisper-tiny-encoder 33.161 ms（297.506）、qwen2.5-0.5b-prefill 38.495 ms（589.207）；
NPU 输出余弦均 ≥0.999984。历史外部 runtime 对照脚本与结果已移出当前仓库，只保留在 git 历史。

## 覆盖率与异常语义

```powershell
.\.venv\Scripts\python.exe -m npux.coverage models\resnet18.onnx
.\.venv\Scripts\python.exe -m npux.coverage --types models\resnet18.onnx models\bert-base.onnx --probe bench\p1_corpus.json
```

- `GridSample` / `NonZero` / `NonMaxSuppression` 是本机 NPU 的硬限制（vpux 无层或真值不可得），
  已在 `docs/coverage_gap.md` 标清，不计入分母造假。
- 三端都不支持的算子直接报 `没有后端支持算子 X`，不静默降级。
- 部分算子缺实现时会真实混合：Abs→Relu→Abs→Add 切成 `cpu(1) → npu(1) → cpu(1) → npu(1)`。

## 复现与基准

```powershell
.\.venv\Scripts\python.exe bench\p3_regression.py         # 五模型 × cpu/npu，退出码 0 为绿
.\.venv\Scripts\python.exe bench\p2_formats.py            # 四格式端到端
.\.venv\Scripts\python.exe bench\selfcheck.py             # 快检 7 项
.\.venv\Scripts\python.exe bench\selfcheck.py --full      # 全量 12 项（发布闸）
.\.venv\Scripts\python.exe -m pytest tests -q             # 78 项
```

每个基准脚本会落一份同名 `.json`，数字以文件为准；进度与取舍记录在
[docs/roadmap.md](docs/roadmap.md)。

## 结构

```
npux/
  vcl.py            IR → blob，直调 openvino_intel_npu_compiler_loader.dll
  zero.py           blob → NPU，走 ZE_extension_graph DDI
  loader.py         nf.load 统一入口、桶化、内存预检、溢出回退
  frontend/         ONNX 前端、IR 导出、图重写、RNN 分解、架构构造器
  backends/         npu / cpu / gpu
  schedule/         代价模型与 DP 切分
  diffusion/        SDXL 动态 UNet、共享权重池、分段/布局/LoRA
  dynamic/          WeightPack、SegmentGraph、RoutePlan、IRSegmentExecutor、多段打包、CLI、HTTP、ComfyUI hooks
comfy_plugin/
  ComfyUI-NPUX/     ComfyUI 插件：prestartup、节点、配置模板
bench/              可复现脚本与结果
docs/               roadmap（进度权威）、goal、coverage_gap、blob_re、generic_weightpack_phase1/2、auto_route_plan、bench_openvino_cleanup
tests/              78 项单测
```

## 已知限制

- 通用路径的自动 RoutePlan 已接入 S5 代价模型（`--plan auto`，含拷贝/同步/段边界开销），
  并支持 `cli profile` 分设备实测落盘 `profile.json`（或 `run --profile-out` 在线补充，
  指纹不匹配自动忽略）；没有 profile 的未知新模型仍用 S5 40 段样本的线性粗估（中位误差约
  17–39%）；CPU/GPU 段执行依赖 pack 内保留的自研 IR `ir/*.json`（旧 Phase 1 pack
  没有 IR，只能走 NPU）；当前 DP 按拓扑序串行决策，尚未建模并行分支并发。
- SDXL ComfyUI 插件仍走专用路径，尚未切到通用 WeightPack + SegmentGraph 薄适配层。
- SDXL ComfyUI 插件绑定单一 SDXL checkpoint、单一池与 240×135 latent（1080×1920 竖图）；
  换 checkpoint/LoRA 需要重新建池并重启 ComfyUI。
- Meteor Lake NPU **不支持动态 shape**，必须 bucketing；桶外默认回 CPU。
- blob 只能用同一代编译器产（compatibility_string `compiler=8.4;npu=3720`）。
- NPU IO 不吃 int64，边界统一转 int32 再转回。
- 自研 OpenCL GPU 内核只覆盖部分算子，默认关闭；SDXL 并行中的 GPU 分支走 PyTorch XPU。
- 单个 `Model` 不是线程安全的：命令列表与 IO 槽位复用，多线程请各自 `nf.load` 一份。
- 不重写 vpux 编译器、不改驱动/固件；blob 逆向结论见 `docs/blob_re.md`。
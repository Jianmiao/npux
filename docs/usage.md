# NPUX 使用指南与支持范围

> 面向第一次接触 NPUX 的用户：按本文从安装走到 mobilenetv2 / SDXL 两个可复跑示例。
> 设计边界始终是：**运行路径不引入 OpenVINO runtime / ONNX Runtime；权重默认直接读取原始缓冲、
> 与 GPU 共用，不重打包、不额外复制**。ONNX 只作为可选外部导入器，VCL 仅用独立的编译器 C 接口。

## 1. 安装与环境

要求：Windows + Intel Meteor Lake NPU（装好 NPU 驱动）；Python ≥ 3.10。
GPU 自研后端需要可用的 OpenCL 设备（Intel Arc 已适配），没有 GPU 时相关测试自动跳过。

```powershell
git clone https://github.com/Jianmiao/npux.git
cd npux
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,formats,hf]"
.\.venv\Scripts\python.exe examples\mlp_e2e.py     # 最小闭环：自研 IR → VCL blob → NPU → 对拍
```

`models/` 与 `artifacts/` 下的模型、索引、pack 和运行产物不入库；下文示例假设对应文件已在本地
（可用自己的模型导出，命令只依赖本地路径）。

## 2. 三行上手：原始权重 → 选设备 → 运行

Python API 直接吃原始 ONNX 权重，不生成额外权重副本：

```python
import numpy as np, npux as nf
m = nf.load("models/mobilenetv2.onnx", device="npu")
y = m.run({"input": np.zeros((1, 3, 224, 224), np.float32)})["output"]
```

- `device` 可选 `"npu"`（主线）/ `"cpu"`（保底）/ `"gpu"`（实验支线，自研 OpenCL）/ `"auto"`（按能力表选端）。
- 多段 pack 用 CLI 自动选路：`--plan auto`（缺 profile 的未知模型会自动采集并缓存 `profile.json`，
  `--no-auto-profile` 可关闭）。手动指定：`--plan npu`、`--plan gpu`、`--plan cpu` 或
  `--plan '{"default":"cpu","segments":{"mnet_a":"npu","mnet_b":"cpu"}}'`。
- 四格式权重容器（`.onnx` / `.safetensors` / `.pth` / `.gguf`）统一由 `nf.load()` 加载；
  带架构的容器传 `config=...`（见 README 的 Python API 示例）。

## 3. 示例一：mobilenetv2（Python / CLI / 回归矩阵）

### 3.1 Python 最短路

```python
import numpy as np, npux as nf
m = nf.load("models/mobilenetv2.onnx", device="npu")
y = m.run({"input": np.random.randn(1, 3, 224, 224).astype(np.float32)})["output"]
print(y.shape, m.summary())
m.close()
```

### 3.2 通用 WeightPack CLI（导出 → 校验 → 自动路由运行）

```powershell
.\.venv\Scripts\python.exe -m npux.dynamic.cli export-onnx models\mobilenetv2.onnx `
    --out-dir artifacts\demo\mobilenetv2_pack --name mobilenetv2 --architecture mobilenetv2 --weight-dtype float16
.\.venv\Scripts\python.exe -m npux.dynamic.cli validate artifacts\demo\mobilenetv2_pack\pack.json
.\.venv\Scripts\python.exe -c "import numpy as np; np.save(r'artifacts\demo\mobilenetv2_pack\x.npy', np.zeros((1,3,224,224),np.float32))"
.\.venv\Scripts\python.exe -m npux.dynamic.cli run artifacts\demo\mobilenetv2_pack\pack.json `
    --input input=artifacts\demo\mobilenetv2_pack\x.npy --out artifacts\demo\mobilenetv2_pack\y.npy `
    --plan auto --repeat 3
```

实测（REDMIBOOKPRO14）：导出约 2.7s，pack 6.98MB / 106 张量；`validate` 通过；`run --plan auto`
首次 8.7ms NPU 段耗时、输出 `(1, 1000)`。`pack` 里同目录放 `ir/*.json` 时 CPU/GPU 段也能直接执行；
未知多段模型首次 `--plan auto` 会自动 profile 并写回 `profile.json`（模型指纹变化会自动重采）。

### 3.3 原生挂载（无 `weights.bin`，NPU/GPU 共用同一份池）

```python
from npux.dynamic import build_dynamic_onnx
man = build_dynamic_onnx(
    "models/mobilenetv2.onnx", "artifacts/demo/mobilenetv2_mount",
    mount_native=True, weight_dtype="float16",
)
assert man["native_source"]["format"] == "onnx" and man["pool"] is None
```

详见 `docs/g4_native_weights_2026-12-18.md`：mobilenetv2 挂载导出 2.63s、无 6.98MB `weights.bin`，
输出 vs ONNX ReferenceEvaluator cos=0.99999153。

### 3.4 一键回归矩阵

```powershell
.\.venv\Scripts\python.exe bench\g6_matrix.py --reps 3
```

判据：执行成功、形状一致、数值有限、cos ≥ 0.999。实测 **35/35 cells ALL GREEN**
（五模型×CPU/NPU/GPU、4 种混合路由、四格式原生挂载×四设备组合 16/16、回退/缺口探针），
报表写到 `artifacts/g6/g6_matrix.json` 与 `artifacts/g6/g6_report.md`。

## 4. 示例二：SDXL（ComfyUI 插件 / 整条 UNet 脚本）

SDXL 权重约 5.12GB，**仓库不携带 checkpoint、136×240 动态索引与 pack**；本机需先用匹配的
SDXL checkpoint/LoRA 生成 `artifacts/blobs/136x240_dyn/index.json`（及 `pack.json`）。
下面前置文件已就绪时直接可跑。

### 4.1 ComfyUI 插件（日常出图）

1. 把 `comfy_plugin/ComfyUI-NPUX/` 整个目录复制到 ComfyUI 的 `custom_nodes/`。
2. 复制 `npux_config.example.json` 为 `npux_config.json`，填写：
   `project_root`（NPUX 工程根）、`checkpoint`、`index`、`loras`（必须与生成池时一致）、
   `latent_height=240` / `latent_width=135`（对应 1080×1920 竖图）。
3. 重启 ComfyUI（prestartup 会在 torch.xpu 初始化前建好共享池并走 `SDXLThinRuntime` 薄适配层）。
4. 工作流：`NPUX SDXL 共享池加载器` → CLIP 文本编码×2 → 空 Latent (1080×1920) →
   `NPUX KSampler`（或 `NPUX 推理模式切换` + 标准 `KSampler`）→ VAE 解码 → 保存图像。

插件节点、配置项与 8/10 步实测见 `comfy_plugin/ComfyUI-NPUX/README.md`：
1080×1920 8 步 NPU+GPU 并行 API wall 134.95s（纯 GPU 基线 159.44s），采样 97.35s；
支持界面切换纯 GPU / NPU only / NPU+GPU 并行。

### 4.2 独立整条 UNet 验收（不启动 ComfyUI）

```powershell
.\.venv\Scripts\python.exe -m npux.dynamic.cli validate artifacts\blobs\136x240_dyn\pack.json
.\.venv\Scripts\python.exe bench\verify_sdxl_whole_unet_npu.py `
    --ckpt "D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\你的SDXL.safetensors" `
    --index artifacts\blobs\136x240_dyn\index.json `
    --pack artifacts\blobs\136x240_dyn\pack.json --skip-legacy
```

- `validate`：23 段 / 1672 张量 / `runtime_filled=true`。
- 脚本用 `DynamicUNetRuntime` 灌共享池，套 `SDXLThinRuntime` 跑完整 23 段（含 middle_block + up/output）；
  实测（REDMIBOOKPRO14）加载 6.9s、首次整条 UNet 17.15s、23/23 段设备为 `npu`、输出 finite、
  maxabs=1.0859。去掉 `--skip-legacy` 会额外跑旧 `rt.run()` 对拍（G1 实测 maxabs=0 / cos=1.0）。
- 最小 Python 用法：

```python
from npux.diffusion.dyn_runtime import DynamicUNetRuntime
from npux.dynamic.sdxl_thin import SDXLThinRuntime
rt = DynamicUNetRuntime(ckpt, index, keep_heavy=True, prefetch=False)
thin = SDXLThinRuntime.from_pack(pack, runtime=rt)
out = thin.run(x, 0.0, ctx=ctx, emb=emb)   # x:(1,4,136,240) ctx:(1,77,2048) emb:(1,1280)
```

## 5. 支持范围

| 维度 | 支持情况 |
|---|---|
| 运行路径 | 自研 NPU 执行（VCL 编译 + Level Zero `ZE_extension_graph`）；CPU 自研执行器；GPU 自研 OpenCL；全程不 import/不加载 OpenVINO runtime 或 ONNX Runtime |
| 权重格式 | `.onnx` / `.safetensors` / `.pth` / `.gguf` 统一 `nf.load()`；WeightPack 自包含包（`pack.json + weights.bin + blobs + ir`）；`NativeWeightSource` 原生挂载（无 `weights.bin`，NPU/GPU 共用 `zeMemAllocHost` 池） |
| 已验证模型 | resnet18 / mobilenetv2 / bert-base / whisper-tiny-encoder / qwen2.5-0.5b-prefill 五模型整图 CPU/NPU/GPU 精度全绿，NPU 计算覆盖均 100%；SDXL 23 段整条 UNet 全 NPU；LLM WeightPack + KV cache；Swin-T 整图 |
| 路由 | 手选 `cpu`/`npu`/`gpu`/混合 plan；`--plan auto` 走 S5 代价模型；未知模型自动 profile + `model_fingerprint` 指纹校验缓存；失败自动回退（默认 cpu，`--fallback none` 关闭） |
| 算子与异常 | CPU 执行器 73 个算子（含 19 个长尾：Reduce*/激活*/InstanceNorm/LRN/ConstantOfShape/Trilu/ArgMax/ArgMin/TopK/Resize 等）；IR 导出 39 类；显式回退/拒绝记录；`abs_relu` 探针实测自动切成 cpu(Abs)→npu(Relu)→cpu(Abs)→npu(Add) |
| 动态 shape / 控制流 | 动态 batch/seq 按桶编译复用（`OnnxBucketRuntime`）；Swin-T shape 链静态折叠；If/Loop/Scan 显式拒绝并走 CPU ReferenceEvaluator 回退 |
| SDXL / ComfyUI | `SDXLThinRuntime` + WeightPack + SegmentGraph 薄适配；插件 prestartup、共享 5.12GB 池、纯 GPU / NPU / NPU+GPU 并行切换；1080×1920 240×135 latent |
| 回归与自检 | `bench/g6_matrix.py` 35 cells 全绿；`bench/selfcheck.py --full` 集成 G6；`pytest tests` 121 项 |

## 6. 已知不支持 / 严格边界

- **Meteor Lake NPU 不支持动态 shape**：必须 shape bucketing；超过最大桶默认按真实长度建 CPU 图
  完成（`stats["overflow_cpu"]` 计数，`NPUX_NO_OVERFLOW=1` 恢复严格报错）。
- **NPU 硬限制算子**：`GridSample` / `NonZero` / `NonMaxSuppression`（vpux 无层或真值不可得，
  详见 `docs/coverage_gap.md`）；不支持的算子会显式切段回退或报「没有后端支持算子 X」，不静默降级。
- **控制流 If / Loop / Scan**：前端识别并写 `control_flow` meta；`export_ir`/`CpuCompiled` 抛
  `ControlFlowNotSupportedError`，由 `ControlFlowFallbackRuntime` 走 CPU ReferenceEvaluator 并记录回退。
- **自研 GPU（`gpu_cl`）是实验支线**：只覆盖部分算子，例如 `Abs` 会明确报
  `ClUnsupported: gpu_cl 不支持这些算子：['Abs']`（G6 矩阵以 `expected_gap` 点名）；GPU 性能
  0.13–0.37× 也未作为主线验收，默认不依赖它。
- **NPU IO 不吃 int64**：边界统一转 int32 再转回；单次编译的 blob 绑定编译器版本
  `compiler=8.4;npu=3720`，用 `npux.compat.check_blob()` 可在编译前预检。
- **单设备预检与线程**：`NPUX_MEM_LIMIT_GB`（默认 4 GiB）在编译前拒绝超限图；单个 `Model`
  不是线程安全的，多线程需各自 `nf.load()`。
- **旧 pack 兼容**：CPU/GPU 段执行依赖 pack 内自研 IR `ir/*.json`（旧 Phase 1 pack 没有 IR，
  只能走 NPU）；当前自动路由 DP 按拓扑序串行决策，尚未建模并行分支并发。
- **SDXL 插件边界**：单 checkpoint / 单池 / 240×135 latent（1080×1920）；切换 checkpoint 或 LoRA
  需重新建池并重启；NPU 分支只接受 batch=1、单条、无 area/mask 的文本条件，否则回退 GPU。
  共享 5.12GB 池在 prestartup 常驻，即使界面选纯 GPU 也不会自动释放。
- **本地资产不入库**：`models/`、`artifacts/`（checkpoint 索引、pack、blob、测试产物）都在
  `.gitignore`，克隆后需按示例准备或生成。

## 7. 可选 QDQ 实验（已归档，非主线）

权重离线 QDQ（量化感知到 int8 并**写出一份新的 int8 权重副本**）与 NPUX「直接读取原始权重、
不重打包、不额外复制」的初衷相悖，已降级为**可选实验**，不在默认加载、G1–G7 主线或回归矩阵里：

- 默认路径永远不会自动触发 QDQ；不调用 `export_qdq_pack` 就不会生成 int8 副本。
- 实验能力仍保留于 `npux/dynamic/qdq.py` 与 `docs/qdq_int8_2026-12-18.md`（归档说明）：
  per-channel int8 权重量化 mobilenetv2 池 6.98→3.52MB、cos vs float f16 0.99713，
  但 wall 29.89ms 反而慢于 float 27.11ms，且多占一份磁盘/内存，故不作为主线格式。
- 需要压缩存储时可作为独立研究分支评估，不要把它当成 NPUX 的推荐用法或默认产物。

## 8. 自检与排障

```powershell
.\.venv\Scripts\python.exe -m pytest tests                  # 121 passed
.\.venv\Scripts\python.exe bench\selfcheck.py --full        # 全量自检（含 G6 矩阵）
.\.venv\Scripts\python.exe bench\g6_matrix.py --reps 1      # 快速回归矩阵
```

- NPU 不可用：确认 NPU 驱动已装；VCL 独立编译器加载失败时用 `OV_NPU_LIBS` 指向
  `openvino_intel_npu_compiler_loader.dll` 所在目录（仅借编译器，不加载 OV runtime）。
- 未知模型 `--plan auto` 首次会采集 profile（约 0.26s/2 段），之后缓存命中；模型/权重/IR 变化
  使指纹失效会自动重采，不需要手动删 `profile.json`。
- GPU 自研不可用或算子缺失：先跑 `bench/g6_matrix.py` 看矩阵里点名的是哪个设备/算子；
  NPU 主线仍走 `device="npu"` 或自动回退 CPU。
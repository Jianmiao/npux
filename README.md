# NPUForge — Intel NPU 自建推理后端

一个绕开 OpenVINO runtime 的 Intel NPU 推理栈：不加载 `openvino.dll` 的 Core、不创建
NPU plugin，只用编译器的 C 接口（VCL）和 Level Zero 扩展（`ZE_extension_graph`）。

```
IR(xml+weights) ──VCL──> blob(ELF64) ──Level Zero──> NPU3720
```

主线是 NPU；CPU 是保底参考实现；GPU（OpenVINO GPU plugin / 自研 OpenCL）只作实验支线，
默认不参与交付路径（`gpu_cl` 需显式开启）。

## 现在能做什么

| 能力 | 状态 |
|---|---|
| ONNX → IR → blob → NPU 执行 | 通，五模型（resnet18 / mobilenetv2 / bert / whisper / qwen2.5-0.5b）全绿 |
| 算子类型覆盖 | **59/62 = 95.16%**（口径见 `docs/coverage_gap.md`） |
| 四格式加载 | `.onnx` / `.safetensors` / `.pth` / `.gguf`，同一权重重建出同一 SHA256 IR 指纹 |
| 三端执行 | `device="cpu" / "npu" / "gpu"`，`"auto"` 按能力 + 代价模型切分 |
| 变长输入 | shape bucketing；超最大桶默认回退 CPU（可关） |
| KV cache | llama/qwen 构造器支持增量解码 |
| 量化权重 | int8 读取与反量化，往返逐位一致 |
| blob 兼容预检 | `npuforge.compat.check_blob()`，编译前拦版本不匹配 |

实测（同机、min of 7）：resnet18 NPU 3.40 ms、mobilenetv2 2.27 ms、bert 15.57 ms、
whisper-tiny 33.73 ms、qwen2.5-0.5b prefill 39.24 ms，cos 全部 ≥0.99998。
这是本机当前数字，不是对外基准；复现命令见下。

## 安装与跑通

```powershell
# Python 依赖（Windows + Meteor Lake NPU + 已装 NPU 驱动）
pip install -e ".[dev,formats,hf]"    # numpy/onnx/safetensors/torch/gguf/transformers/pytest
# 可选：openvino（只用于基线/神谕对照，不参与运行路径）
.\.venv\Scripts\python.exe examples\mlp_e2e.py          # 最小端到端 + numpy 对拍
```

真实 HF 权重验证（`bench/p6_hf.py`）会读取 `bench/artifacts/hf/` 下三个 tiny checkpoint：
`tiny-random-LlamaForCausalLM`、`tiny-Qwen2ForCausalLM-2.5`、`tiny-random-BertModel`。
目录不存在时先用 `huggingface_hub.snapshot_download` 拉取（bert 仓库需额外拉 `pytorch_model.bin`
再转 safetensors，脚本头注释有说明）。这些是验证用的小模型，不随包发布。

## 用法

```python
import numpy as np
import npuforge as nf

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
m.warm_buckets()                 # 预热常用桶
out = m.run({"hidden": np.random.randn(1, 40, 32).astype(np.float32)})
print(m.summary())               # hit_rate / overflow_cpu / compiles
```

- `device="auto"`：按 `bench/s2_query_network.json` 能力表逐算子选端；一段能整体落 NPU 就不切。
- `m.run(feeds, copy_output=False)`：返回 NPU IO 槽位视图，省一次输出拷贝；视图只在下一次
  run 前有效，跨轮保留请用默认 `copy_output=True`。
- 超最大桶：默认按真实长度现建 CPU 图跑完（`stats["overflow_cpu"]` 计数）；
  `NPUFORGE_NO_OVERFLOW=1` 恢复严格报错。
- 显存/内存预检：`NPUFORGE_MEM_LIMIT_GB`（默认 4 GiB），超限在编译前拒绝并给数字。

## 性能：NPU 同轮对战 OpenVINO

`bench/p7_duel.py` 在同一进程内交错跑本栈与 OpenVINO NPU，每轮打乱顺序、50 轮取中位数：
标准 API 五模型中 4 个快于 OV（1.006–1.074×）、bert 持平（0.999×）；零拷贝 API 五个全部
快于 OV（1.007–1.075×），套件合计 1.008×（标准）/1.016×（零拷贝）。完整表与口径见
`docs/performance.md`。小模型收益来自命令列表复用与输入直写，大模型与 OV 共用 vpux 编译器，
纯算力持平。

## 覆盖率与异常语义

```powershell
# 层数口径（单模型）
.\.venv\Scripts\python.exe -m npuforge.coverage models\resnet18.onnx
# 类型口径（多模型 + 语料探针）
.\.venv\Scripts\python.exe -m npuforge.coverage --types models\resnet18.onnx models\bert-base.onnx --probe bench\p1_corpus.json
```

- `GridSample` / `NonZero` / `NonMaxSuppression` 是本机 NPU 的硬限制（vpux 无层或真值不可得），
  已在 `docs/coverage_gap.md` 标清，不计入分母造假。
- 三端都不支持的算子直接报 `没有后端支持算子 X`，不静默降级。
- 部分算子缺实现时会真实混合：Abs→Relu→Abs→Add 切成 `cpu(1) → npu(1) → cpu(1) → npu(1)`，
  对纯 CPU 参考 max_abs 1.3e-3（f16 粒度）。

## 复现与基准

```powershell
.\.venv\Scripts\python.exe bench\p3_regression.py         # 五模型 × cpu/npu，退出码 0 为绿
.\.venv\Scripts\python.exe bench\p1_corpus.py             # 62 算子语料 → p1_corpus.json
.\.venv\Scripts\python.exe bench\p2_formats.py            # 四格式端到端
.\.venv\Scripts\python.exe bench\p3_semantics.py          # 动态 shape / 内存 / 无实现算子
.\.venv\Scripts\python.exe bench\p3_compat.py             # blob 兼容串预检
.\.venv\Scripts\python.exe bench\p5_fallback.py           # 部分算子回退 CPU
.\.venv\Scripts\python.exe bench\p6_matrix.py             # 三构造器 × 四格式矩阵
.\.venv\Scripts\python.exe bench\p6_hf.py                 # 真实 HF checkpoint 对拍（llama/qwen2/bert）
.\.venv\Scripts\python.exe bench\p5_buckets.py            # 变长 8..600 无感验收
.\.venv\Scripts\python.exe bench\p4_demo.py --model models\resnet18.onnx
.\.venv\Scripts\python.exe bench\p7_duel.py --reps 50    # vs OpenVINO NPU，同轮打乱顺序
.\.venv\Scripts\python.exe bench\p7_opts_ab.py --model resnet18  # 编译选项 A/B
.\.venv\Scripts\python.exe bench\selfcheck.py            # 快检 7 项，约 35 s
.\.venv\Scripts\python.exe bench\selfcheck.py --full     # 全量 12 项，约 3 分钟（发布闸：退出码 0/1）
.\.venv\Scripts\python.exe bench\report.py               # 生成 docs/performance.md
.\.venv\Scripts\python.exe -m pytest tests -q             # 35 项
```

每个脚本都落一份同名 `.json`，数字以文件为准；进度与取舍记录在
[docs/roadmap.md](docs/roadmap.md)。

## 结构

```
npuforge/
  vcl.py            IR → blob，直调 openvino_intel_npu_compiler_loader.dll
  zero.py           blob → NPU，走 ZE_extension_graph DDI
  loader.py         nf.load 统一入口、桶化、内存预检、溢出回退
  coverage.py       覆盖率（层数 / 类型两套口径）
  compat.py         blob compatibility_string 预检
  frontend/         ONNX 前端、IR 导出、图重写、RNN 分解
  backends/         npu / cpu / gpu
  schedule/         代价模型与 DP 切分
bench/              可复现脚本与 json 结果
docs/               roadmap（进度权威）、goal、coverage_gap、blob_re、painpoints
tests/              35 项单测
```

## 已知限制

- Meteor Lake NPU **不支持动态 shape**，必须 bucketing；桶外默认回 CPU。
- blob 只能用同一代编译器产（compatibility_string `compiler=8.4;npu=3720`）。
- NPU IO 不吃 int64，边界统一转 int32 再转回。
- 自研 OpenCL GPU 内核只覆盖部分算子，性能未达交付线，默认关闭。
- 单个 `Model` 不是线程安全的：命令列表与 IO 槽位复用，多线程请各自 `nf.load` 一份。
- `copy_output=False` 返回内部槽位视图，只在下一次 `run` 前有效；跨轮保留用默认值。
- 不重写 vpux 编译器、不改驱动/固件；blob 逆向已收尾，结论在 `docs/blob_re.md`。

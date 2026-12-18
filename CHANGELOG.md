# CHANGELOG

## Unreleased — 通用化 Phase 2（跨设备 DAG / CPU/GPU 执行回退 / 多段合并打包）

- WeightPack 默认保留每段源 ONNX 到 `onnx/<safe>.onnx`（`include_onnx`，CLI `--no-onnx` 可关闭），
  `validate()` 校验源 ONNX 存在与字节数，`info()` 增加 `onnx_segments`。
- 新增 `OnnxSegmentExecutor`（OpenVINO 优先 / ONNX Runtime 备选）在 CPU/GPU 上执行 pack 内 ONNX segment；
  输入输出语义名与 `SegmentGraph` 对齐，OpenVINO 融合改名时按端口位置映射。
- `SegmentGraph.run(..., fallback=...)` 支持单 executor 或按段/设备映射的 fallback，失败时在 record 写入
  `fallback_from` / `fallback_error`；`open_pack_executors` / `run_pack` 按 RoutePlan 按需创建执行器，
  仅 plan 用到 NPU 时才打开 NPU runtime，默认 NPU 失败回退 CPU。
- 新增 `build_segment_pack()`：多段 ONNX → 单个自包含 WeightPack（256B 对齐合并权重池、`<seg>::`
  权重前缀、保留 blob/源 ONNX、自动校验 SegmentGraph DAG）；CLI 新增 `export-segments` 子命令。
- CLI `run` 支持 `--plan`（设备名/JSON/JSON 文件）与 `--fallback cpu|gpu|none`；`serve` 与 `PackService`
  同步支持多设备 plan、懒创建执行器与默认 CPU 回退。
- 回归：新增 `tests/test_phase2_dynamic.py` 7 项，`pytest tests -q` **69 passed**；真实 mobilenetv2 /
  bert-base 重导出 pack NPU 输出与原 pack bit-exact（maxabs=0.0），CPU(OpenVINO) 对拍 cos ≥0.99999。

## Unreleased — 更名 NPUX

- 项目/品牌统一更名为 **NPUX**（NPU × XPU）；Python 包名统一为 `npux`，所有 import、CLI `python -m npux...`、环境变量 `NPUX_*`、缓存目录 `.npux` 同步更新。
- ComfyUI 插件目录改为 `ComfyUI-NPUX`，配置文件改为 `npux_config.json` / `npux_config.example.json`，模块改为 `npux_plugin_runtime.py` / `npux_plugin_nodes.py`。
- ComfyUI 节点类与显示名改为 `NPUXLoadSDXL` / `NPUXSetMode` / `NPUXSampler` / `NPUXStatus`；旧节点名不再保留。
- 回归：`pytest tests -q` **62 passed**；ComfyUI 0.19.3 prestartup + `NPUXStatus` 冒烟成功（pool 5120.3MB，resident 22）。已有旧工作流需要重新选择 NPUX 节点。

## Unreleased — P9 通用模型接入

目标从「五个适配过的模型更快」转向「没适配过的模型也能整图上 NPU」。

### Added

- `bench/p9_wild.py`：torchvision 通用 ONNX 接入诊断，9 个图像模型，记录编译耗时、cos、max_abs。
  `bench/p9_wild.json` + `docs/p9_unadapted.md`。
- `bench/p9_gpt2.py`：transformers 原生 GPT-2 结构（4 层、seq=32）整图接入，结果 `bench/p9_gpt2.json`。
- 静态折叠新增 `Equal/Greater/Less/Not/ConstantOfShape/Expand`，折叠轮数 8 → 32。
- shape 传播补 `Pad/Resize/Slice`；Slice 负步长和极负 end 先归一化再夹紧。
- 全范围 Slice 导出为等价 Reshape，绕开 vpux 把 `Slice(0:56)` 推成 28 的 layout bug。
- `Not` → `LogicalNot` 直通。
- int64 图输入在边界 Tensor 上下沉 i32（只改 dtypes 表不够，IR 会写 i64 端口）。
- NPU IO 精度按端口分配：i32 输入写 I32，不再统一套 f32/f16；coverage 同步。
- `Trilu(bool)` → Convert→Multiply→Convert，修 transformers causal mask 的 bool 乘法。
- 常量被直接当输入引用时 `_tref` 自动落 Const 层，修 Trilu 的 Constant input0。
- 新增单测 `test_onnx_int64_input_downcast_to_i32`。

### Results

9/10 个通用模型整图 NPU 编译成功，NPU 层占比 100%，cos 0.9999889–1.0，编译 0.06–1.06 s：
ViT-B/16、ConvNeXt-T、EfficientNet-B0、DeepLabV3-R50、RegNetY-400MF、MnasNet-0.5、
ShuffleNetV2-1.0、DenseNet-121（图像 8/9），以及 GPT-2 小结构（文本 1/1，cos 0.9999991）。
Swin-T 仍卡在 NHWC ShiftWindow 的 Slice/Concat 轴语义。

### Regression

`p3_regression.py --reps 5` 五模型 CPU/NPU 全 OK；`selfcheck.py --full` 12 项 185.0 s 全绿；
`pytest tests/test_smoke.py -q` 9 项通过。

## 0.7.0 — 2026-12-13

主线里程碑：**NPU 同轮对战超越 OpenVINO**。不换编译器、不改驱动，只压执行链开销。

### Added

- `bench/p7_duel.py`：同进程、同轮打乱顺序、50 轮中位数，NPUX vs OpenVINO NPU 五模型对战，
  输出 `bench/p7_duel.json`，报告里同时列标准 API 与零拷贝 API。
- `bench/p7_opts.py` / `bench/p7_opts_ab.py`：VCL 编译选项扫描与打乱顺序 A/B，结论落 json。
- `NPUX_EXTRA_OPTIONS`：给 VCL 传额外编译选项的实验入口（默认空）。
- `NPUX_TILES`：覆盖编译器的 tile 数（默认 2；实测 1 会让大模型慢 1.7×）。
- `Model.run(feeds, copy_output=False)`：返回 NPU IO 槽位视图，省一次输出拷贝。
- `Graph.profile()` + `NPUX_PROFILE=1`：按阶段累计 feed/list/submit/sync/output 毫秒。
- `harness.compare(..., shuffle=True)`：每轮打乱候选顺序，消除 NPU 频率爬升带来的顺序偏差。

### Changed

- `zero.Graph.run()`：命令列表录一次、之后重复提交同一 closed list；每轮不再
  create/append/close/destroy。异常时 `NPUX_NO_REUSE_CL=1` 回退旧路径。
- 输入写入改为 `tt.array[...] = src`，numpy 在拷贝中完成 dtype 转换，省掉 f32 临时数组。

### Performance（同轮 50 轮中位数）

| 模型 | OV NPU | 标准 API | vs OV | 零拷贝 | vs OV |
|---|---:|---:|---:|---:|---:|
| resnet18 | 1.741 | 1.625 | 1.071× | 1.621 | 1.074× |
| mobilenetv2 | 1.134 | 1.056 | 1.074× | 1.055 | 1.075× |
| bert-base | 12.775 | 12.785 | 0.999× | 12.684 | 1.007× |
| whisper-tiny | 33.489 | 33.248 | 1.007× | 32.727 | 1.023× |
| qwen2.5-0.5b prefill | 38.664 | 38.432 | 1.006× | 38.320 | 1.009× |
| **合计** | **87.80** | **87.15** | **1.008×** | **86.41** | **1.016×** |

标准 API 4/5 超过 OV、bert 持平；零拷贝 5/5 超过。编译选项（PERFORMANCE_HINT /
EXECUTION_MODE_HINT / TILES / TURBO / QDQ）在打乱顺序后均为 ±1% 噪声，不改变算力。

### Verification

- `bench/selfcheck.py` 快检 7 项 42.1 s 全绿；`--full` 12 项 **185.8 s 全绿**。
- `bench/p3_regression.py --reps 5` 五模型 × CPU/NPU 全 OK，NPU cos 0.9999845–0.9999998。
- `bench/p5_fallback.py` Abs→Relu→Abs→Add 混合段仍通过（max_abs 1.3e-3）。
- `dist/npux-0.7.0-py3-none-any.whl` 126336 B，sha256 `399567835fca6606…`；
  已在干净 venv `--no-deps` 安装并从项目外导入成功，`npux.frontend.builders` 已打进包。

### Known limitations

- `copy_output=False` 的视图仅在下一次 run 前有效，跨轮保留要复制。
- CPU 仍是 numpy/torch 参考实现（OV CPU 的 14–49%），生产保底需接 OV CPU plugin。

## 0.6.0 — 2026-12-13

首个可交付版本。主线：Intel Meteor Lake NPU，绕开 OpenVINO runtime（VCL 编译 + Level Zero
`ZE_extension_graph` 执行），CPU 为参考/保底，GPU 自研为冻结实验支线。

### Added

- **NPU 执行链**：IR → blob（ELF64）→ NPU3720，五模型直跑，不经 `ov::Core`。
- **统一入口 `nf.load()`**：ONNX / safetensors / pth / gguf 四格式；bert / llama / qwen2 构造器。
- **shape bucketing**：按桶预编译、`warm_buckets()` 预热、超最大桶默认回退 CPU
  （`NPUX_NO_OVERFLOW=1` 恢复严格报错），命中率进 `summary()`。
- **KV cache 构造器**：llama/qwen 增量解码，`emit_kv` / `past_len`。
- **覆盖率两套口径**：层数（`npux.coverage`）与算子类型（`--types`），语料 62 类。
- **blob 兼容预检** `npux.compat`：比对 `compatibility_string` 的 compiler/npu 两项。
- **三端调度**：段级代价模型（含 `segment_overhead_us` 与 `boundary_us` 4.70 ms）、DP 切分、
  多流混合；单流五模型收敛单设备整段。
- **基准与闸门**：`bench/harness.py`（同轮交错/中位数/loadavg/双峰）、
  `bench/selfcheck.py` 快检 7 项 34 s / 全量 12 项 175 s。
- **真实 HF 权重验证**：llama / qwen2 / bert tiny checkpoint × 三容器，CPU 对 transformers cos=1.0。

### Fixed（真实权重才暴露的）

- Llama/Qwen2 缺 final RMSNorm（`model.norm.weight`），对拍 cos 0.974 → 1.0。
- Qwen2 `o_proj.bias` 并非必有，按开关硬取导致 KeyError。
- BertModel state_dict 键无 `bert.` 前缀（`encoder.layer.N.*`），构造器现兼容两种。
- `head_dim` 独立于 `hidden/heads`（tiny qwen2 8/4/8），投影维度按 `heads*head_dim` 计算。
- GGUF 转换漏写 `rope.freq_base`（qwen2 theta=1e6 时 cos 掉到 0.99784）。
- GGUF 不收 int64 常量（bert `position_ids`），跳过并记录 `gguf_skipped`，不改类型。
- 同名 def 重复定义（`ir_export.py` 多次 splice 累积）与常量 dtype 一刀切，已清理。

### Performance（本机 min，详见 `docs/performance.md`）

- NPU vs 同设备 OpenVINO：resnet18 93.0% / mobilenetv2 89.9% / bert 95.1% /
  whisper 98.9% / qwen prefill 99.5%。
- 数值：NPU cos ≥0.99998（五模型）；真实 HF 权重 NPU vs CPU ≥0.9999992。

### Known limitations

- **CPU 是 numpy/torch 参考实现，仅 OV CPU 的 14–49%**；生产保底需接 OV CPU plugin 或换执行器。
- Meteor Lake NPU 永久不支持动态 shape，只能 bucketing。
- `GridSample` / `NonZero` / `NonMaxSuppression` 为本机硬限制（vpux 无层或真值不可得）。
- NPU IO 不吃 int64，边界转 int32；f16 带来 ~1e-3 量级绝对误差。
- 自研 `gpu_cl` 0.13–0.37×，opt-in 默认关闭，不用于交付。
- 不重写 vpux 编译器、不改驱动/固件；blob 逆向已收尾（`docs/blob_re.md`）。

### Verification

```powershell
python bench\selfcheck.py          # 快检 7 项
python bench\selfcheck.py --full   # 全量 12 项（发布闸，退出码 0/1）
python bench\report.py             # 重新生成 docs/performance.md
```

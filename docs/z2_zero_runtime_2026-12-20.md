# Z2 零编译运行时扩展报告（2026-12-20）

## 结论

`npux.zero_runtime.ZeroCompileRuntime` 已在 Z2-1/2 算子扩展基础上完成性能优化（Z2 性能）、项目入口接入（Z2-3）与未见真实模型首次零编译验收（Z2-4）：

- **37 个开发期预编译通用内核**（`artifacts/zero_kernels/`，合计 3,429,320 B，开发期重编 4.88 s；tile `vec64/k64/n64/m1024/elem_vec1024`）
- **69 个盘点 IR 算子中覆盖 68 个**；剩余 1 个 `Softplus` 在 `aten_lowering.py` 中没有任何发射点（`emit_sites=0`，lowering 直接展开为 `Abs/Neg/Exp/Add/Log/Relu/Add`），即**所有会被 lowering 实际发射的 IR 算子均已零编译支持**。
- 用户侧仍保持硬口径：**不 import `npux.vcl` / `npux.backends.npu`、不调用编译器、`compile_calls == 0`**；任意权重、任意未见拓扑首次执行均只加载预编译内核 blob。
- Z2-3 入口：`nf.load(zero_compile=True)`、`TorchExportRunner(zero_compile=True)`、`Engine(enable=("zero","cpu"))` 与 `ZeroCompileBackend`/`diagnose_graph` 全部走零编译执行器并有覆盖诊断。
- Z2-4 验收：预训练 ResNet18 224×224 首次零编译 **5.75 s**、cos **0.9999975**、maxabs **0.0128**、top1/top5 与 torch 一致、`compile_calls=0`、`vcl_loaded=false`。

## Z2-0 算子盘点（`bench/z2_op_inventory.py` → `docs/z2_op_inventory.json`）

- ATen 注册键 **521** → lowering 函数 **238** → 最终 IR 算子 **69**。
- 分类：elementwise 32、norm_reduce 13、shape_layout 11、indexing 5、linear 4、pool 3、other 1。
- 支持状态（本轮更新后）：`z2_supported_now_count = 68`，唯一未列入 `SUPPORTED_OPS` 的是无发射点的 `Softplus`。

## Z2-1b / Z2-2 本轮新增算子与实现方式

| 类别 | 算子 | 实现方式（全部走预编译内核） |
|---|---|---|
| 逐元素 | `Abs/Neg/Sqrt/Log/Erf/Reciprocal/Ceil/Floor/Round/Softsign/HardSwish/HardSigmoid/Elu/Selu/LeakyRelu`、`Max/Min/Pow/Mod`、`Clip` | 64 宽一元/二元内核；`Mod fmod=1` 用 `mod` 内核，`fmod=0` 用 `div+floor+mul+sub` 组合 |
| 任意轴归约 | `ReduceSum/ReduceMean/ReduceMax/ReduceMin/ReduceProd/ReduceL2`、`Softmax`、`LogSoftmax` | `reduce_sum/max/min/prod` + `div/exp/log/sub` 内核组合；支持任意 axis、keepdims、宽度≠64、全负输入 |
| 归一化 | 任意宽度 `LayerNormalization`、`BatchNormalization`、`GroupNormalization`、`InstanceNormalization` | `reduce_*`/`div`/`sub`/`mul`/`add`/`sqrt` 内核组合；BN 推理态，GN/IN 支持任意分组与按通道仿射 |
| 形状/索引 | `Reshape/Transpose/Squeeze/Unsqueeze/Flatten/Concat/Slice/Expand/Tile/Pad/Gather/GatherElements/Cast/Trilu/ScatterND`、`ArgMax/TopK` | 视图/搬运在 host，数学计算走内核；`TopK` 支持双输出（values/indices）与单输出 |
| 卷积/池化 | `Conv`（普通/分组/深度/stride/dilation/非对称 pad）、`ConvTranspose`（含分组/stride/output_padding）、`AveragePool/MaxPool/GlobalAveragePool/GlobalMaxPool`（任意 kernel/stride/pad/dilation；Avg 支持 `count_include_pad`） | `Conv`：host im2col + 预编译 `linear` 分块；`ConvTranspose`：`linear` 逐像素投影 + 按 kernel tap 用 `add` 内核累加；池化：窗口展开 + `reduce_sum/max` + `div` |
| 上采样 | `Resize`（nearest / nearest-exact / linear 双线性，含 `half_pixel`/`align_corners`/`asymmetric`） | 坐标计算在 host，线性权重组合走 `mul/add` 内核；cubic 显式拒绝 |

## Z2 性能优化（大 tile / 宽向量 / 归约折叠 / 数值修复）

- **多行 linear 内核 `linear_mtile`**：NPU 单次命令开销约 0.5 ms，原 `linear` 每行调用一次。新增 `M_TILE=1024` 与 `_linear_mtile` builder（`linear_mtile_f32_m1024`，kind=`linear_mtile`，blob 122,560 B，编译约 0.07 s/首次进程含初始化约 1.9 s）；`zero_runtime._linear` 在 `m_rows >= 4` 且有 `linear_mtile` 时走 `(1024,64)` 多行分块，权重/偏置仍是运行期端口、不编进 blob；`m_rows < 4` 仍走单行 `linear`。Attention 基准 kernel_calls 477→387、first 0.1633→0.1531 s、second 0.0635→0.0563 s。
- **宽逐元素内核 `EVEC=1024` + 归约折叠**：所有一元/二元逐元素内核构建为 `(1,1024)` 宽向量（manifest `elem_vec:1024`，内核 key 名仍沿用历史 `*_f32_vec64`）；`_unary/_binary` 按 `elem_vec` 分块；`_softmax_comb`/`_layernorm` 内 5 处 64 宽直接 `_call` 改为 `_binary/_unary`。`_reduce_with_axes` 在“逐行 reduce kernel 调用数”与“沿宽度用 add/max/min/mul 宽向量折叠”之间自动选更少者，MaxPool 3×3 padding 与 GlobalAveragePool 从数万次 reduce 降到千级/几十级。Attention 基准（最新 `docs/z2_attention_bench.json`）per-run kernel_calls 477→104、`erf` 调用 12→3、二跑 0.0635→0.0532 s（首次 0.2926 s，含本轮内核库加载 0.37 s 波动）。
- **BN/GN 小方差 NaN 修复**：ResNet18 首次验收暴露预训练模型输出 NaN。定位到 NPU f32 内核近似 f16：`sqrt(1e-5)` 被冲成 0、`0 + 1e-5` 也被冲成 0，导致 8 个 `running_var < 1e-10` 通道整通道 `0/0`。新增 `_norm_div(centered,var,eps)`：按 var 的 vmin/vmax 选 factor（1024/64/4/1），先在 NPU 上算 `var*factor + eps*factor`，开方后按 `centered*sqrt(factor)/root` 还原；`_batchnorm`/`_group_norm`/InstanceNorm 全部改用 `_norm_div`。

## Z2-3 项目入口接入（`ZeroCompileBackend` / `Engine` / `nf.load` / `TorchExportRunner`）

- `npux/zero_runtime.py`：新增 `SUPPORTED_SET`、`diagnose_graph(graph)`（`total_ops/supported_count/unsupported_ops/unsupported_op_counts/coverage/all_supported/op_counts`）、`ZeroCompiledGraph`（`backend="zero"`、`inputs/outputs/meta/diagnostics/run/stats/close`）、`ZeroCompileBackend`（`name="zero"`、`priority=5` 低于 npu 10/cpu 90、`available()` 只查 manifest、`compile()` 直接返回 `ZeroCompiledGraph` 不编译、`get_runtime()` 懒建 runtime）。
- `npux/frontend/torch_export.py`：`TorchExportRunner.from_module(..., zero_compile=True, zero_kernel_dir=None)`；`_compile_zero` 对每个 npu 段做 `diagnose_graph`，strict 下未覆盖/异常抛 `TorchExportError`，否则 `_degrade(msg)`；运行期 `ZeroRuntimeError` 非 strict 显式回退 CPU 并把该段加入 `_zero_fallback_segments`、trace 记 `zero_runtime_error: ...`；trace 的 npu 段带 `"backend":"zero"`；新增 `zero_diagnostics()`；从 `from_module`/`_make_eager_runner` 入口不再无条件 import `NpuBackend`，bucket 子 runner 透传 zero 参数。
- `npux/engine.py`：`_load_backends` 按 enable 名称条件 import（zero/cpu/npu），`Engine(enable=("zero","cpu"))` 不加载 npu/vcl；单段 zero 时 `Engine.compile` 直接返回 `ZeroCompiledGraph`。
- `npux/loader.py`：`nf.load(..., zero_compile=True)`（`device="zero"` 等价）在 zero 路径做覆盖诊断、写 `_zero_coverage`、未覆盖抛 `LoadError`、不调用 `_preflight_memory`（权重留 host）、不增加 `stats["compiles"]`、`zero_loads += 1`；`summary()` 附 `zero_compile` 与 `zero_runtime`（含每桶覆盖诊断）。

## Z2-4 未见真实模型首次零编译验收（预训练 ResNet18 224×224）

- 权重：`torchvision.resnet18(weights=IMAGENET1K_V1)` → `artifacts/weights/resnet18-f37072fd.pth`（46,830,571 B，sha256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`，`download.pytorch.org` 直连）。
- 拓扑：69 个 IR 算子（20 Conv、20 BatchNormalization、17 Relu、1 MaxPool、8 Add、1 GlobalAveragePool、1 Flatten、1 Gemm），首次运行无编译、无回退。
- 实机结果（`bench/z2_real_model_bench.py` → `docs/z2_real_model_bench.json`）：输入 `(1,3,224,224)`，导出/建 runner 2.85 s，NPU 首跑 **5.7512 s**、二跑 5.8344 s、三跑 5.4751 s，重复运行 maxabs 0；对 torch CPU 输出 cos **0.999997509**、maxabs **0.0127993**、top1 均 107、top5 overlap 5；`coverage 1.0 (69/69)`、`covered_segments=1`、`fallback_segments=[]`；`graphs_loaded=9`、`kernel_calls=54435`（3 次合计，约 18k/run，其中 `linear_mtile` 2871/run、`linear` 128/run）、`compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`。修复前 64×64 首跑 9.7 s 且 NaN、224×224 约 102 s；加入 mtile+evec+fold 后 64×64 首跑 1.83 s、cos 0.99999505。
- 实机基准（3720，已刷新至最新 `docs/z2_attention_bench.json` / `docs/z2_zero_runtime_bench.json` / `docs/z1_zero_runtime_bench.json`）：Tiny Attention 首次 0.2926 s（含加载波动）、二次 0.0532 s、换权 0.0417 s、`kernel_calls_after_first=104`、`erf` 3 次/run、cos 0.999999663、maxabs 0.00273；拓扑 C 首次 0.0987 s、二次 0.0367 s、换权 0.0308 s、cos 0.999999952、maxabs 8.96e-6；Z1 拓扑 A 首次 0.0509 s / 二次 0.0044 s（13 calls）、拓扑 B 首次 0.016 s；三个基准均 `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`。
- 入口实测：`TorchExportRunner zero_compile` 与 `nf.load(zero_compile=True)` 探针均 `compiles=0`/`compile_calls=0`/`vcl=false`；新增隔离进程测试确认 Engine/nf.load/TorchExportRunner 三入口都不 import `npux.vcl` 与 `npux.backends.npu`。

## 测试与门禁

- `tests/test_zero_runtime.py`：**15 passed**（覆盖 manifest 37 内核 / tile `m:1024,elem_vec:1024`、未见拓扑 A/B + 换权、任意宽度 Norm/Softmax、基础逐元素/二元/任意轴归约/形状索引/Cast/参数拒绝、Conv2D、Pooling、Batch/Group/InstanceNorm/Mod/LogSoftmax/ArgMax/TopK/Trilu/ScatterND、ConvTranspose/Resize、batched attention、`ZeroCompileBackend`/`diagnose_graph`/Engine zero/nf.load zero/TorchExportRunner zero，以及独立子进程入口全链路不加载 VCL/NPU 后端）。
- 全量 `pytest tests -q`：exit 0，**920 项收集，919 passed / 1 skipped / 0 failed**（日志 `artifacts/_pytest_full_z23.txt`；本轮首次全量暴露一处测试断言问题——同进程前序用例已加载 `npux.vcl` 使 `vcl_loaded` 为 true，已改为仅由独立子进程断言隔离性，重跑全绿）。

## 已知边界与下一步

1. **性能仍待继续优化**：ResNet18 224 单跑约 5.5 s（torch CPU 约 40 ms），单次约 18k kernel calls；线性层 K/N 仍按 64 分块（layer4 K=4608/N=512 需要 kt72×nt8 次 `linear_mtile`），权重未做常驻/缓存，Conv2D 的 im2col 在 host 侧开销未优化；逐元素与归约仍有融合空间。
2. **SDXL UNet/VAE 级大模型尚未在 zero runtime 压测**；Z2-4 已用 ResNet18 224 完成“未见真实模型首次零编译”验收，下一步需推进更大规模真实模型与 K/N 大 tile 内核（如 kt256/nt256）。
3. **内核 key 命名**：逐元素内核 key 仍为 `*_f32_vec64`，实际输入形状已是 `(1,1024)`；运行期按 kind 查找不影响功能，后续可按需统一命名。
4. **X 路径**：VCL 整图模板路径保持可用但不再扩建；后续新算子能力以 Z 路径为准。
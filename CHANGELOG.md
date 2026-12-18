# CHANGELOG


## Unreleased — 清理：移除自研 OpenCL GPU 后端与离线 QDQ 实验

- 删除自研 OpenCL GPU 后端：`npux/backends/gpu/`、`npux/cl/`、对应专项测试 `test_gpu_backend.py` / `test_cl_kernels.py` / `test_s7_ew.py`、`bench/s7_*` 及自研 GPU 探针；`Engine` / `loader` / `nf_load` / `nfir` / `IRSegmentExecutor` / `SegmentGraph` / CLI / HTTP / S5 代价模型中的 `gpu`/`gpu_cl` 路径全部收敛为 CPU/NPU。`device="gpu"` 现显式报不支持。
- 删除离线 QDQ 实验：`npux/dynamic/qdq.py`、`tests/test_qdq.py`、`docs/qdq_int8_2026-12-18.md`、`bench/p11_qdq*` / `bench/dbg_qdq_pct.py`；通用 ONNX QDQ 算子执行与 Qwen 量化解码路径不受影响。
- 保留 SDXL ComfyUI 的 PyTorch XPU 并行路径与原生共享权重源；`docs/usage.md`、README、`docs/goal.md`、`docs/generalization_plan.md` 同步为 CPU/NPU 口径。
- 验证：`pytest tests` **104 passed**；`bench/g6_matrix.py --reps 1` → **G6 ALL GREEN cells=24/24 failed=0 expected_gaps=0 elapsed=61.17s**（五模型 CPU/NPU 10 + 2 混合路由 + 四格式×CPU/NPU/混合 12；`abs_relu` 自动回退为 expected_fallback）。详录 `docs/cleanup_gpu_qdq_2026-12-18.md`。

## Unreleased — 注意力精度收口：Softmax 算后除 IR pass

- 新增 `npux/ir/softmax_div.py::rewrite_softmax_matmul(graph, min_key_len=512)`：把长 key 的 `Softmax→MatMul` 改写为 `ReduceMax→Sub→Exp→ReduceSum→MatMul→Div`（`(exp(S-max)@V)/sum(exp)`）；短 key/非 MatMul 消费/图输出保留原样。
- `build_dynamic_graph(..., softmax_div_min_key=None)` 接入该 pass 并写入 `metadata.softmax_div`。
- 验证：新增 `tests/test_softmax_div.py` 4 项（CPU 等价 maxabs<1e-4；短 key 不拆；非 MatMul 消费跳过；真实 NPU 改写后 cos>0.999）；真实 NPU (1,1,4,4096)@V(4096,32) f16：原融合 Softmax cos=0.9988123 / relL2=4.888e-2 → 算后除 **cos=0.9999997 / relL2=8.451e-4（约 58× 改善）**；全量 `pytest tests` **105 passed**。详录 `docs/softmax_div_ir_2026-12-18.md`。


## Unreleased — QDQ per-channel scale 提升 int8 精度

- `npux/dynamic/qdq.py`：`quantize_graph_qdq(..., per_channel=True)` 默认按输出通道量化（MatMul 最后一维 / Gemm 看 transB / Conv O 维），scale 为 1D f32 向量，`DequantizeLinear` 带 `axis` attr；`per_channel=False` 保留 per-tensor。
- `IrExporter._emit_dequantize` 与 CPU `DequantizeLinear`/`QuantizeLinear` 支持 per-channel scale 按 axis 广播（Multiply auto_broadcast=numpy）。
- 验证：`tests/test_qdq.py` 3 项（列幅值差 1000× 时 per-channel 相对误差 <0.02 vs per-tensor >0.05；NPU per-channel QDQ vs CPU cos>0.9999）；真实 mobilenetv2 QDQ：per-channel vs float f16 参考 **cos=0.99713 / maxabs=0.373 / top1 一致**（per-tensor cos 0.9467、top1 不一致），NPU vs CPU cos=0.9999945，pool 3.52MB，5 次中位 wall 29.89ms；全量 `pytest tests` **101 passed**。详录 `docs/qdq_int8_2026-12-18.md`。


## Unreleased — BF16 精度边界（2^k 缩放）接入通用 WeightPack

- 新增 `npux/dynamic/bf16_boundary.py`：`scale_to_f16` 把 bf16 语义权重按 2^k 只缩不放压进 f16，记录 scale/k/lossless/flushed/worst_rel；`scale_bf16_graph` 对 MatMul/Gemm/Conv 权重（含 bias）缩放并插 2^(-k) Mul 链恢复尺度；`export_bf16_pack` 导出 architecture=bf16_boundary 的 WeightPack；`WeightPack.precision_boundary()` 读取元数据。
- 验证：`tests/test_bf16_boundary.py` 3 项（超 f16 权重 1e6 的 tiny MatMul CPU/真实 NPU cos>0.9999）；真实 mobilenetv2（一个 Conv 权重×1e6，bf16 语义）导出 pool 6.98MB、scale=2^-8，NPU vs f32 参考 cos=0.999954 / maxabs=0.0298，NPU vs CPU pack cos=0.999950；全量 `pytest tests` **100 passed**。详录 `docs/bf16_weightpack_2026-12-18.md`。


## Unreleased — NPU 端 int8 QDQ 权重图

- 新增 `npux/dynamic/qdq.py`：`quantize_graph_qdq` 对 MatMul/Gemm/Conv 权重做 per-tensor 对称 int8 量化并插入 `DequantizeLinear` 节点；`export_qdq_pack` 走 `build_dynamic_graph(..., extract_int8=True)` 导出 WeightPack，int8 权重进动态池（条目 dtype=int8、无 scale_offset），scale/zp 留图常量。
- `build_dynamic_graph` 支持抽取 int8 动态权重（blob 端口 i8 零拷贝绑池）；`WeightPack._decode_entry_bytes` 对无 scale 的 int8 原样返回；CPU IR 执行器新增 `DequantizeLinear` / `QuantizeLinear`。
- 验证：`tests/test_qdq.py` 2 项（tiny MatMul NPU QDQ vs f32 参考 cos=0.999972，NPU vs CPU QDQ cos>0.99999）；真实 `mobilenetv2_ir` 53 个权重 int8 化，pool **6.98→3.52MB（0.504×）**，NPU QDQ vs CPU QDQ cos=0.999985/maxabs=0.0137，vs float f16 参考 cos=0.9467（per-tensor 量化损失）；5 次中位 wall float 27.11ms → QDQ 24.70ms。全量 `pytest tests -q` **97 passed**。详录 `docs/qdq_int8_2026-12-18.md`。

## Unreleased — 多段混合路由实测与图切分工具

- 新增 `npux/dynamic/graph_split.py::split_graph(graph, op_index)`：按拓扑序号把自研 IR
  图切成两段（跨段张量自动接线、权重按引用分配）。
- 真实 `mobilenetv2_ir` 切成 2 段 `mnet_a/mnet_b` 打包并实测：拆分输出 vs 原单段 NPU
  **bit-exact（maxabs=0.0, cos=1.0）**；profile 实测 NPU 4575/2003µs、CPU 16208.5/14729.5µs；
  `--plan auto` 选全 NPU（predicted 7679.4us，3 次均值 wall 9.169ms）；手动 NPU→CPU
  混合 30.315ms（cos 0.99999958），纯 CPU 48.413ms。自动路由因 CPU 段远慢于 5.4ms
  跨设备代价正确收敛到全 NPU。
- 回归：新增 `tests/test_graph_split.py` 3 项；全量 `pytest tests -q` **95 passed**。

## Unreleased — WeightPack 存储精度 bfloat16 / int8

- 新增 `npux/dynamic/weight_codec.py`（bf16 位模式编解码、int8 per-channel 量化/反量化）；
  `WeightPack` 新增 `read_weight()` / `read_weight_entry()` 与 `repack(out_dir, weight_dtype=...)`，
  支持把 pack 重打包为 `bfloat16` 或 `int8`（scale 存同池并在条目记录 `scale_offset` 等）；
  `IRSegmentExecutor` 可在 CPU/GPU 回退读取 bf16/int8 并反量化执行。
- 实测：tiny pack repack 后 CPU IR 输出对比 f32：bf16/int8 均 cos > 0.9999；真实
  `bert-base_ir` 14.17MB → int8 7.11MB（0.502×，4/9 权重被量化），`mobilenetv2_ir`
  6.98MB → 5.71MB（0.817×，1/106 权重为 2D 被量化）。
- 回归：新增 `tests/test_weight_codec.py` 4 项；全量 `pytest tests -q` **92 passed**。

## Unreleased — LLM WeightPack 会话与显式 KV cache 张量接口

- 新增 `npux/llm/pack_session.py`：`build_llm_pack()` 把 prefill 序列桶与 decode cache
  桶导出成同一 WeightPack 的互斥备选段（`metadata.llm` 记录桶→段映射与规格）；
  `PackLLMSession` 按桶执行 prefill/decode，支持 `export_cache()` /
  `import_cache(tensors, pos=...)` 显式 KV cache 张量接口（`past_k.L`/`past_v.L`）。
- `KVCache` 新增 `tensor_dict()` / `from_tensor_dict()`；`build_segment_pack` 新增
  `validate_dag=False` 支持备选段包（`pack_layout="alternatives"`）。
- 回归：新增 `tests/test_llm_pack.py` 4 项；真实 NPU 对 CPU：prefill cos=0.9999999，
  decode 3 步 cos=1.0；全量 `pytest tests -q` **88 passed**。

## Unreleased — 自动路由缺 profile 时自动采集（auto-profile）

- `auto_plan.py` 新增 `is_auto_plan()` / `auto_plan_devices()` /
  `ensure_auto_profile()`：`--plan auto` 在 pack 没有有效/完整 `profile.json` 时用本次
  feeds 调 `profile_pack()` 逐设备实测，并写回 `<pack>/profile.json`（已有完整 profile
  则跳过；单设备失败记入 errors 不阻断其他设备；旧指纹 profile 会被新结果覆盖）。
- `run_pack(..., auto_profile=True, profile_repeat=2, profile_warmup=1)` 在打开执行器前
  自动采集，stats 增加 `auto_profile`；CLI `run` 新增 `--auto-profile`、
  `--profile-repeat`、`--profile-warmup`（仅对 `--plan auto` 生效）。
- 回归：新增 2 项测试（采集/跳过与 `run_pack`/CLI 自动采集再路由），
  `tests/test_auto_plan.py` 11 项通过，全量 `pytest tests -q` **84 passed**。

## Unreleased — SDXL/ComfyUI 切 WeightPack + SegmentGraph 薄适配层

- `sdxl_adapter.py`：`legacy_index_to_manifest()` 现在把旧 SDXL 动态索引的 23 段还原成
  通用 DAG：段输出使用唯一全局张量名（最终 `out` 段仍为 `out`），段输入同时记录全局
  `name` 与 blob 局部 `port`，按旧运行时 `reversed(hs)+pop` 规则接好 9 个 skip 与
  `out45=up3(skip0/skip1)`，并在 `source.graph` 保存 `skip_order`/`order`；支持
  `ckpt_path` 用 `seg_compile.scan` 的 emit 标记校正拓扑。
- 新增 `write_legacy_sdxl_pack()`（CLI `--pack-dir`）：旧索引 → runtime_filled=True 的
  通用 WeightPack；同目录就地写 `manifest.json/pack.json`，其他目录复制 blob 到
  `blobs/`，保持 `pool=None`（池仍由 `DynamicUNetRuntime` 从 checkpoint+LoRA 灌入）。
- 新增 `npux/dynamic/sdxl_thin.py`：`SDXLSegmentExecutor` 把通用 `SegmentGraph` 的全局
  张量 feeds 映射回旧运行时 blob 端口，兼容 `DynamicUNetRuntime`（ndarray）与
  `DynamicModelRuntime`（dict）；`SDXLThinRuntime` 提供 `run()` 与 `run_prefix()`
  （返回 `(h, remaining_skips)`，剩余 skip 按早期→晚期排列，GPU `pop()` 语义不变）。
- ComfyUI 插件 prestartup 构建/校验 SDXL WeightPack 并创建 `SDXLThinRuntime`；采样 hook
  的整图 NPU 分支与混合模式前缀切分改走薄适配层（未就绪时保留旧运行时兜底）。
- 回归：新增 4 项测试（DAG 接线、pack 固化与校验、`run/run_prefix` skip 语义、
  `DynamicModelRuntime` 语义输入）；全量 `pytest tests -q` **82 passed**。真实
  `136x240_dyn` 索引转换结果：23 段、1672 权重、pool 5120.34MB、9 skips、校验通过；
  详录 `docs/sdxl_thin_adapter_2026-12-18.md`。

## Unreleased — 清理历史 bench OpenVINO 对照

- 删除 `bench/` 下 93 个 tracked 文件（79 个 `.py`，含 71 个 `import openvino` 脚本、OV
  对照结果/日志及 3 个 OV 数据文件）；保留纯 NPUX/VCL 标定数据（`s2_op_capability.json`、
  `s5_cost_model.json`、`p4_boundary.json`、`baseline.json` 等）。
- `bench/report.py` 改为纯 NPUX 报告生成器并重新生成 `docs/performance.md`；README 移除
  OV 对战章节与 `p7_duel.py` 命令，改为五模型纯 NPUX 实测摘要（NPU vs CPU 8.97–15.95×，
  cos ≥0.999984）。
- 清理代码/测试/文档中指向已删除 bench 脚本的引用；修复 `bench/comfy_unet_structure.py`
  f-string 语法。验证：`git grep -i openvino -- bench` 为 0、`compileall` 通过、
  `bench/p4_cost.py` 通过、`pytest tests -q` **78 passed**；详录
  `docs/bench_openvino_cleanup_2026-12-18.md`。

## Unreleased — S5 代价模型自动 RoutePlan

- 新增 `npux/dynamic/auto_plan.py`：`build_auto_route_plan()` / `resolve_route_plan()`，
  支持 `plan="auto"`（CLI `--plan auto`、HTTP `{"plan":"auto"}`）。按 S5 代价模型自动选
  NPU/CPU/GPU，DP 计入段计算、额外段边界开销与跨设备 `transfer_us + boundary_us`；
  已知五模型复用整图实测，未知模型用 S5 40 段线性粗估，支持 `profile` 覆盖。
- 修复 `CostModel.load()` 查找 `bench/p4_boundary.json` 路径错误导致 boundary 静默
  回退 2000 µs；现按 4696.5 µs 计。
- `RoutePlan` 新增 `meta`，`to_dict()` 自动路由时带 `auto`（predicted_us/breakdown/
  assignment 等）；`run_pack` 统计新增 `predicted_us`；自动路由遇 NPU 打开失败自动
  去掉 NPU 重规划。
- 新增 `profile_pack()` / `load_profile()` / `save_profile()` / `record_to_profile()` 与
  CLI `profile` 子命令：分设备实测每段耗时写 `<pack>/profile.json`；`plan="auto"` 自动读取
  并按 `fingerprint` 校验（不匹配忽略旧 profile）；`run --profile-out` 支持把本次 record
  段耗时合并落盘。
- 回归：新增 `tests/test_auto_plan.py`；全量 `pytest tests -q` **78 passed**；
  真实 `mobilenetv2_ir` profile 实测 npu 7777.0 µs / cpu 40357.5 µs，`--plan auto` 读
  profile 后选择 NPU 且预测 7777.0 µs 与实测一致（CLI wall 12.9 ms 含冷启动）。

## Unreleased — 通用化 Phase 2（自研 IR、跨设备 DAG / CPU/GPU 自研执行回退 / 多段合并打包）

- **运行路径彻底移除 OpenVINO runtime 与 ONNX Runtime**：`GpuBackend` 改为自研 OpenCL 后端，
  `nf_load` 编译缓存改为自研 NPU/GPU/CPU 后端；`npux/dynamic/onnx_executor.py` 删除，新增原生 IR 执行器
  `IRSegmentExecutor`。ONNX 只保留为可选外部模型导入器（`OnnxFrontend` / `build_dynamic_onnx`），
  不再作为 Phase 2 分段载体/fallback。
- 新增 `npux/ir/serialize.py`：自研 IR 图 JSON 序列化/反序列化（`graph.json`）。`build_dynamic_graph`
  把浮点权重抽进 `weights.bin`，保留图结构与小型编译期常量；manifest segment 写 `ir` / `ir_bytes`。
  WeightPack 改为复制 `ir/<safe>.json`、校验 `ir_bytes`、`info()` 返回 `ir_segments`。
- 修复 `fold_static` 大权重折叠：禁止折叠大张量（>65536 元素）及 `Identity` 权重别名，避免把权重
  复制成常量导致 IR/ blob 膨胀；bert-base 的 blob 从 25.3MB / graph.json 416MB 收敛回 2.81MB / 0.43MB。
- 新增 `build_segment_pack()`：多段自研 IR（或可选 `.onnx` 导入）→ 单个自包含 WeightPack（256B 对齐
  合并权重池、`<seg>::` 权重前缀、保留 blob/IR、自动校验 SegmentGraph DAG）；CLI 新增 `export-segments`。
- `SegmentGraph.run(..., fallback=...)` 支持单 executor 或按段/设备映射的 fallback，失败时在 record 写入
  `fallback_from` / `fallback_error`；`open_pack_executors` / `run_pack` 按 RoutePlan 按需创建执行器，
  仅 plan 用到 NPU 时才打开 NPU runtime，默认 NPU 失败回退 CPU。
- CLI `run` 支持 `--plan` 与 `--fallback cpu|gpu|none`；`serve` 与 `PackService` 同步支持多设备 plan、
  懒创建执行器与默认 CPU 回退。
- 回归：`tests/test_phase2_dynamic.py` 重写为原生 IR 用例；全量 `pytest tests -q` **69 passed**；
  真实 mobilenetv2 / bert-base 重打包 NPU 输出与原 pack bit-exact（maxabs=0.0），自研 CPU 后端对拍
  cos 0.9999995 / 0.9999986；`examples/mlp_e2e.py` 与 `probe/vcl_compile.py` 改用自研 IR 构图。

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

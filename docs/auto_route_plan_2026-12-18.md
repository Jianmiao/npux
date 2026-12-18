# S5 代价模型自动 RoutePlan（2026-12-18）

通用 WeightPack / SegmentGraph 现在支持 `plan="auto"`：不用手写每段设备映射，按代价模型自动选 NPU/CPU/GPU 并给出预测延迟与代价拆分。

## 实现

- 新增 `npux/dynamic/auto_plan.py`：
  - `build_auto_route_plan(pack_or_manifest, devices=("npu","cpu"), ...)` → `AutoPlanResult`（`plan`、`predicted_us`、`assignment`、`per_segment_us`、`breakdown`）。
  - `resolve_route_plan("auto" | "auto:npu,cpu,gpu" | {"mode":"auto",...}, graph, pack)`：CLI / `run_pack` / `PackService` 共用入口。
  - 已知模型匹配 `bench/s5_cost_model.json` 的五个标定模型（`resnet18` / `mobilenetv2` / `bert-base` / `whisper-tiny-encoder` / `qwen2.5-0.5b-prefill`）：单段包直接取整图实测，多段包按 IR 算子数/输入元素占比分摊整图实测。
  - 未知模型：用 S5 的 40 个段样本拟合的线性估计（特征 = IR 算子数 + 段输入元素总数），并允许用 `profile={段名: {设备: us}}` 覆盖为实测值。
- DP 代价（拓扑序，与 `SegmentGraph.run` 一致）：
  - 段计算时间；
  - 首段之外每多一段付 `segment_overhead_us[dev]`（取 S5 拟合：GPU 834.3 / NPU 1101.4 / CPU 负值按 0）；
  - 跨设备切换付 `transfer_us + boundary_us`（700 + 4696.5 µs；`CostModel.load()` 修正为读取 `bench/p4_boundary.json`，之前误找仓库根目录，回退成 2000）。
- `RoutePlan` 新增 `meta`，`to_dict()` 在自动路由时带 `auto`（source、predicted_us、breakdown、per_segment_us、assignment、features）；`run_pack` 统计新增 `predicted_us`。
- 自动路由若需要 NPU 但 `open_runtime()` 失败，会自动去掉 NPU 重新规划到其余候选设备（不会在 `executors` 显式传入时生效）；普通手动 plan 行为不变。
- CLI `run --plan auto`、HTTP `POST /run {"plan":"auto"}` 均可直接用。

## 离线 / 在线 profile（未知模型实测收口）

- 新增 `profile_pack()` / `load_profile()` / `save_profile()` / `record_to_profile()`（均在 `npux/dynamic/auto_plan.py`）：
  - `python -m npux.dynamic.cli profile <pack> --input ... --devices npu,cpu --repeat 3 --warmup 1`
    逐设备整图运行，按段取中位耗时，写 `<pack>/profile.json`；
  - `profile.json` 字段：`version / pack / fingerprint / repeat / warmup / created_at / devices / segments{seg:{dev:us}} / errors`；
  - `--plan auto` 优先读显式 `profile`，否则自动读取 pack 目录下 `profile.json`；
  - `fingerprint` 与 pack 不一致时自动忽略旧 profile（meta.profile.ignored 记录原因），避免换权重后误用旧耗时；
  - `run --plan auto --profile-out profile.json` 可把本次 record 的段耗时合并落盘，作为在线补充。
- 实测（2026-12-18，`artifacts/packs/mobilenetv2_ir`）：
  - `profile` 实测：`npu=7777.0 µs`、`cpu=40357.5 µs`（repeat=2, warmup=1）；
  - 随后 `run --plan auto`：`source=profile predicted=7777.0us assignment={'mobilenetv2':'npu'}`，与实测一致；CLI wall 12.9 ms（含冷启动）。
- 回归：`tests/test_auto_plan.py` 9 项（含 profile 自动检测、指纹失效忽略、CPU profile 落盘后 auto 复用、CLI profile→auto 全链路）；全量 `pytest tests -q` **78 passed**。

## 验证

- `pytest tests/test_auto_plan.py tests/test_phase2_dynamic.py -q`：16 passed。
- 自动规划：`mobilenetv2_ir` → `npu`（1 segment，2026-12-18 实测预测 1947.4 µs）；`bert-base_ir` → `npu`（13191.3 µs）。
- 真实 CLI 跑 `mobilenetv2_ir --plan auto --fallback cpu --verbose`：`[auto-plan] source=s5:mobilenetv2 predicted=1947.4us assignment={'mobilenetv2': 'npu'}`，输出正常，wall 13.0 ms（含 NPU runtime 冷启动）。
- tiny 2 段 DAG 自动规划选 CPU（未知小模型用通用粗估，避免为几十微秒的段付 NPU 1.1 ms 段开销 + 5.4 ms 切换代价）。
- DP 单测覆盖：切换开销高时收敛到单设备；切换收益大于 `transfer+boundary` 时允许混合；额外段开销只在首段后计；已知模型单段直接套 S5 整图实测。

## 边界

- 未知模型的线性估计中位误差约 17–39%（S5 40 段样本，CPU 最差），只作第一版路由决策；精确路由请传 `profile` 或后续接在线标定/profile 落盘。
- 当前 DP 按 `SegmentGraph.topo_order` 串行决策，尚未对并行分支的并发占用建模；多流调度仍属后续。
- `plan="auto"` 默认只考虑 `npu,cpu`；需要把自研 GPU 纳入候选时传 `plan="auto:npu,cpu,gpu"` 或 `{"mode":"auto","devices":["npu","gpu","cpu"]}`。
## 自动 profile 采集（2026-12-18 追加）

- 新增 `is_auto_plan()` / `auto_plan_devices()` / `ensure_auto_profile()`：
  - 当 `--plan auto` 且 pack 目录下 profile 缺失或与当前 `fingerprint`/段集合不完整时，
    用本次输入 feeds 调 `profile_pack()` 自动采集并写回 `<pack>/profile.json`；
  - 已有完整 profile（覆盖候选设备 × 全部段）则跳过，不重复执行；
  - 单设备失败（如 NPU 不可用）只记在 profile.errors，不阻断 CPU 等其他设备采集；
  - 覆盖指纹不匹配的旧 profile（重新采集后按新 fingerprint 落盘）。
- `run_pack(..., auto_profile=True, profile_repeat=2, profile_warmup=1)` 在打开执行器前采集，
  stats 增加 `auto_profile`；CLI `run` 新增 `--auto-profile`、`--profile-repeat`、
  `--profile-warmup`（仅 `--plan auto` 生效）。
- 回归：新增 2 项测试（`ensure_auto_profile` 采集/跳过，`run_pack` 与 CLI 自动采集后再路由），
  `tests/test_auto_plan.py` 11 项通过。

# X60（2026-12-20）：多目标平台（4000 / 5010 / 5020）运行时 ABI 适配与能力表重标定

## 1. 本阶段目标

X59 已完成算子长尾（注册表 521 键，全量 874 项）。
按 `docs/goal.md` 队列进入 **X60：多目标平台（4000 / 5010 / 5020）运行时 ABI 适配与能力表重标定**：

1. 用统一探针集对 3720（MTA/ARL）、4000（Lunar Lake）、5010（Panther Lake）、5020（Wildcat Lake）做**编译侧能力标定**，形成分目标能力表；
2. 解决自研 Level Zero 运行时 `npux/zero.py` 只在 3720（graph 扩展 1.8+）上工作的 ABI 硬依赖，让 4000/5010/5020 能按驱动真实 graph 扩展版本自动选择 DDI 槽位与旧属性 API；
3. 把分目标能力表接入 `NpuBackend.supports()`，并更新 B390（5010）免 Python 冒烟包。

> 说明：4000/5020 没有实机，能力标定是 **VCL 离线编译侧** 证据（QueryNetwork + 真 compile 都通过才记 ok）；运行时 ABI 的 graph 1.0–1.7 回退路径用回调模拟测试覆盖，**5010（B390）已由朋友实机回传新版冒烟结果 PASS**（原始输出 `docs/b390_smoke_out_2026-12-20.txt`）：当前该机驱动暴露 graph 1.1–1.8（版本 1.18，22 槽齐全），实机走 `graph-1.8+` 路径完成 relu/mlp 加载与执行，数值 maxabs=0 / cos=1.0。

## 2. 问题定位：跨代 graph DDI 差异

参考官方头文件 `intel/level-zero-npu-extensions` 的 `ze_graph_ext.h`（临时克隆提交 `017d962e01f49855d612922e092dbbcb77030f8c`）：

- `ze_graph_dditable_ext_t` 是 **append-only** 的函数指针表：

| graph 扩展版本 | 新增 DDI 槽位 | 运行时需要的关键函数 |
|---|---|---|
| 1.0 | 0–8 | `GraphCreate(0)` / `GraphDestroy(1)` / `GraphGetProperties(2)` / `GraphGetArgumentProperties(3)` / `GraphSetArgumentValue(4)` / `CommandListAppendGraphExecute(6)` / `DeviceGetGraphProperties(8)` |
| 1.1 | 9–10 | `GraphGetArgumentProperties2(10)` |
| 1.2 | 11 | `GraphGetArgumentProperties3(11)`（带 `dims_count`） |
| 1.3 | 12–14 | QueryNetwork 等 |
| 1.4 | 15 | — |
| 1.5 | 16–18 | — |
| 1.6 | 19 | — |
| 1.7 | 20 | — |
| 1.8 | 21–22 | `GraphGetProperties2(21)`、`GraphInitialize(22)` |

- 本机 3720 驱动（32.0.100.5600）暴露 `ZE_extension_graph` + `_1_1`…`_1_8`，基础扩展属性版本解码为 `(1,20)`，表完整到 slot 22；
- N01 当时的 B390（5010）探针记录只有 `ZE_extension_graph` + `_1_1/_1_2/_1_3`（最多 1.3，表只到 slot 14），据此判断旧代码在 1.3 表上会越界失败，这是本阶段设计 `graph-1.2+` 回退的直接动机；
- **本次 B390 实机回传**显示该机当前驱动实际暴露 `ZE_extension_graph` + `_1_1`…`_1_8`，graph 版本 `(1,18)`，22 个槽位全为 true，走的是 `graph-1.8+` 而非 1.3 回退；说明两次探针之间驱动/UMD 状态发生了变化。`graph-1.2+` / `graph-1.1` / `graph-1.0` 回退路径仍保留，用于覆盖旧驱动或其它代设备，但**本次 B390 没有实际触发 1.3 路径**。

## 3. 实现内容

### 3.1 能力标定脚本与结果（`bench/x60_target_capability.py` → `docs/x60_target_capability.json`）

- 探针集：复用 `bench/x7_op_calib.py` 的 26 个算子，加自建 S2/S3/激活等 42 个，共 **68 个 IR 算子**（`Shape` 因常量折叠无独立层，未纳入）；
- 判定：对 `3720, 4000, 5010, 5020` 逐个目标，`vcl.Compiler(target=...).query_network` 和真 `compile` 都成功才 `ok=True`；
- 结果：四个目标均为 **67 supported / 1 failed**，唯一失败是 `ReduceL2`（`Opset opset1 doesn't contain the operation with type: ReduceL2`，前端本就走 `Sqrt(ReduceSum(x²))` 绕开）；`3720→4000/5010/5020` 差异集合均为空；
- 四目标编译器均为 `2026.5.0-1-a4b1ef7632b-0922.132427-DCI-f45de310cbf.7.10`，compiler version `[8,4]`，VCL API `[7,10]`，supported opsets 11。

| 目标 | 设备号 | tiles | 耗时（s） | supported / failed |
|---|---|---|---|---|
| 3720 | `0x7d1d` | 2 | 6.02 | 67 / 1（`ReduceL2`） |
| 4000 | `0x643e` | 6 | 5.03 | 67 / 1（`ReduceL2`） |
| 5010 | `0xb03e` | 3 | 7.08 | 67 / 1（`ReduceL2`） |
| 5020 | `0xfd3e` | 1 | 4.93 | 67 / 1（`ReduceL2`） |

### 3.2 运行时跨代 ABI 适配（`npux/zero.py`）

- **结构体补充**：`_GraphProps`（stype=0x3）、`_DeviceGraphProps`（stype=0x1）、`_GraphArgProps`（stype=0x4）、`_GraphArgProps2`（stype=0xC）并入原有 `_GraphProps2`（0x10）、`_GraphArgProps3`（0xD）；
- **设备选择**：`Runtime(target=None)` 绑定 `zeDeviceGetProperties`，枚举所有 NPU 设备读 deviceId/name；按显式 `target` / `NPUX_NPU_TARGET` / 本机 device id 自动匹配 3720/4000/5010/5020；显式目标不在本机时抛 `RuntimeError` 列出本机设备号；
- **DDI 版本探测**：
  - `_graph_version_from_extensions()` 从 `ZE_extension_graph*` 扩展名与属性版本取最大版本；
  - `_max_slot_for_graph_version()` 按上表映射：1.0→8、1.1→10、1.2→11、1.3→14、1.4→15、1.5→18、1.6→19、1.7→20、≥1.8→22；
  - 只读取 `0..max_slot` 的槽位，越界槽位不再读；
  - 用槽位 8 `DeviceGetGraphProperties` 读设备图属性（本机 3720 返回 graphExtensionVersion `[0,0]`、compiler `[8,5]`、max_opset 11；0 值忽略，仍用扩展属性版本 `(1,20)`）；
- **DDI token 查找**：依次尝试 `NPUX_GRAPH_DDI_TOKEN`（如设）、`ZE_extension_graph`、`ZE_extension_graph::`、`ZE_extension_graph_1_22`…`_1_0`；
- **ABI 档位自动选择**：

| 档位 | 绑定到的函数 | 适用 |
|---|---|---|
| `graph-1.8+` | `_getprops2` + `_argprops3` + 可选 `_init` | 3720 等新驱动 |
| `graph-1.2+` | 旧 `_getprops` + `_argprops3` | 旧 1.2–1.7 驱动回退（B390 本次实测走 graph-1.8+，未触发） |
| `graph-1.1` | 旧 `_getprops` + `_argprops2` | 更老 1.1 驱动 |
| `graph-1.0` | 旧 `_getprops` + `_argprops` | 最老 1.0 驱动 |

- **必需槽位校验**：`create(0)` / `destroy(1)` / `setarg(4)` / `append_exec(6)` / 任一 getprops(2 或 21) / 任一 argprops(3/10/11) 缺失抛 `ZeroAbiError`（带 `.report` = `abi_report()`）；`GraphInitialize(22)` 为可选，仅当图属性 `initStageRequired==2` 且缺 `_init` 时抛 `ZeroAbiError`；
- **旧属性 API 回退**：
  - `Runtime._query_graph_props()` 优先 `GraphGetProperties2`（返回 `numGraphArgs, initStageRequired`），不可用/失败回退旧 `GraphGetProperties`（返回 `numGraphArgs, 0`）；
  - `Runtime._query_arg_props()` 优先 `GraphGetArgumentProperties3`（用 `dims_count` 精确判 rank，0-D 标量保持 `()`）；回退 `GraphGetArgumentProperties2` / `GraphGetArgumentProperties`（5 维 `dims` 截掉尾部 1 推断 shape）；
  - `Graph._discover()` 改为调用上述 Runtime 方法；
- **诊断**：`Runtime.abi_report()` 输出目标、设备号/名、驱动 graph 扩展列表、graph 版本、设备图属性、DDI token、abi 档位、各槽位是否存在、`missing_required`。

本机 3720 实测 `Runtime().abi_report()`：`target=3720`、`device_id=0x7d1d`、`device_name="Intel(R) AI Boost"`、`graph_ext_version=[1,20]`、`abi_profile="graph-1.8+"`、`missing_required=[]`、槽位 0–22 全 True。

### 3.3 分目标能力表接入后端（`npux/backends/npu/__init__.py`）

- 加载 `docs/x60_target_capability.json`（带缓存）；
- 新增 `target_capability_doc()` / `target_capability_table(platform)` / `target_capability_summary(platform)`；
- `NpuBackend.supports(op)` 优先查分目标 X60 表的 `ok`，缺失再回落旧 `query_table()` / `capability_table()`；
- `NpuBackend._target_platform()`：显式 `compiler.target` 优先，否则 `resolve_target()`，失败默认 3720；
- `uncalibrated(graph)` 覆盖集合改为 target 表 ∪ query 表 ∪ capability 表（`ReduceL2` 在分目标表内结论为失败，不再算“未标定”）。

### 3.4 B390 冒烟包更新

- `bench/b390_runtime_smoke.py` 现在打印 `runtime_abi_report`、按 `rt.ddi_max_slot` 安全打印槽位，不再盲读 0–25；
- 重新用 PyInstaller 打包 `dist\b390_smoke_kit\b390_runtime_smoke.exe` 并重压 `dist\b390_smoke_kit.zip`（约 68MB 单文件 exe；包内说明同步写入 X60 适配信息）；
- 本机 3720 自检新 exe：`RESULT: PASS`，relu/mlp `maxabs=0`、`cos=1.0`，`abi_report` 正常输出；
- **B390（5010）实机回传 `RESULT: PASS`**（`docs/b390_smoke_out_2026-12-20.txt`）：
  - `detected_target: 5010`、`device_id: 0xb03e`、`level_zero_device_ids: ['0xb080', '0xb03e']`（0xb080 是 Arc B390 iGPU，被正确跳过）；
  - 驱动 graph 扩展 `ZE_extension_graph` + `_1_1`…`_1_8`，`graph_ext_version=[1,18]`，`device_graph_props={graph_extension_version:[0,0], compiler_version:[8,3], max_opset:11}`；
  - `abi_profile="graph-1.8+"`、`missing_required=[]`、槽位 0–22 全 true；
  - `relu_5010.blob` 34936 B：`load_ms=2.758`、`maxabs=0`、`cos=1.000000000`；
  - `mlp_5010.blob` 36056 B：`load_ms=2.055`、`maxabs=0`、`cos=1.000000000`；
  - `summary: {'relu': True, 'mlp': True}` → `RESULT: PASS`。

## 4. 测试与回归

- 新增 `tests/test_xpu_x60_multi_target_abi.py`：**24 passed**，覆盖：
  - 四目标能力表 68 项 / 67 ok / `ReduceL2` 失败、跨目标差异为空；
  - `NpuBackend.supports` 分目标表查询、`_target_platform()` 优先级、`uncalibrated()` 集合；
  - `_max_slot_for_graph_version` 全映射（1.0–1.8/1.20/None）与槽位名覆盖；
  - **旧 `graph 1.3` 回调模拟**：无 `_getprops2` 时走 `GraphGetProperties`，`GraphGetArgumentProperties3` 正确解析 `(1,8)`、0-D 标量 `dims_count=0`；
  - `1.1` / `1.0` argprops2 / argprops 回退与 trailing-1 裁剪；
  - `GraphGetProperties2` 优先与失败回退旧 API；
  - `Graph.initialize()` 在 `initStageRequired=2` 缺 `_init` 时抛 `ZeroAbiError`，stage=0 不调用；
  - Runtime graph 扩展版本解析（1.3 与 1.20 两种形态）；
  - 真机 3720：`abi_report` 检查 + `NpuBackend` 编译/加载/运行 Add 小图数值对拍；
  - 显式目标不在本机时 `Runtime(target=...)` 抛 `RuntimeError`。
- 全量 pytest：见下节“最终回归结果”（X59 基线 874 项收集 873 passed / 1 skipped；X60 新增 24 项后应为 898 项收集）。

## 5. 已知边界

- **5010 已实机验证通过，4000/5020 仍无实机**：B390 实机验证了 `graph-1.8+` 路径（relu/mlp 数值 maxabs=0、cos=1.0）；4000/5020 目前仍是离线编译器 QueryNetwork + compile 标定；
- **1.0–1.7 回退路径未在真机触发**：B390 当前驱动已带 graph 1.8，`graph-1.2+`（旧 props + argprops3）及 1.1/1.0 回退仅通过回调模拟测试；旧 API 无 `dims_count`，shape 推断采用“截掉尾部 1”启发式，待旧驱动设备确认；
- **两次 B390 探针差异**：N01 记录 graph 1.1–1.3，本次回传为 1.1–1.8（graph 1.18）；以本次实机回传为准，后续若再遇 1.3 驱动需实测回退路径；
- **`DeviceGetGraphProperties` 本机与 B390 均返回 graphExtensionVersion `[0,0]`**：已改为忽略 0 值，从驱动扩展名/属性版本取版本（3720 取到 1.20，B390 取到 1.18）；若某代驱动返回非零但与命名扩展不一致，取两者 max；
- **能力表只有编译侧（4000/5020）**：`ReduceL2` 在 opset1 不存在是编译器 opset 限制；分目标能力表 `supported_count=67` 不代表所有 real-world 模型整网可直接 4 目标全 NPU，模型级仍需按现有 lowering 与运行时验证；
- **B390 设备图属性 compiler 版本为 [8,3]**：与离线 VCL 2026.5.0 的 [8,4] 不同，但 8.4 编译的 5010 blob 在该驱动上加载执行 PASS；blob 兼容串以 `compiler=8.4;npu=5010` 为准；
- **B390 包体积**：PyInstaller onefile exe 约 68MB，解压启动有数秒延迟，属打包工具本身特性。

## 6. 下一步

按 `docs/goal.md` 推进队列进入 **X61：特殊函数（`lgamma`/`digamma`/`logaddexp2` 等）与 quantized dtype 长尾**；5010（B390）实机冒烟已 PASS，无需再回传同类数据；4000（Lunar Lake）与 5020（Wildcat Lake）仍无实机样本，若后续拿到设备，按同样方式各跑一次免 Python 冒烟即可。
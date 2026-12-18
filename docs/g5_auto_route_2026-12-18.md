# G5：无 profile 新模型的自动路由

日期：2026-12-18 ｜ 环境：REDMIBOOKPRO14（Windows）

## 目标

未提供 `profile.json` 的未知新模型上，`plan=auto` 自动采集段耗时（无手写配置），
用实测 profile 替代 S5 的 40 段通用线性粗估；缓存 profile 并做模型指纹校验；
路由结果与穷举最优静态路由的差距 ≤10%。

## 代码改动

| 文件 | 内容 |
|---|---|
| `npux/dynamic/auto_plan.py` | 新增 `model_fingerprint()`：由段结构、权重布局（name/offset/nbytes/shape/dtype）、IO shape/dtype 与 IR 算子签名生成稳定 24 位指纹，不读取大权重池。`profile_pack()` 写入 `model_fingerprint` 与 `segment_times_include_overhead=True`；`_coerce_profile()` 校验指纹（不匹配/文件 profile 缺指纹则忽略并记录 `ignored`）；`ensure_auto_profile()` 对有效 profile（含已记录设备 errors 的部分覆盖）直接复用缓存，失效时重新采集并覆盖；已知单段模型仍优先用 S5 整图标定。`build_auto_route_plan()` 对实测 profile 单元格不再二次叠加段边界开销（避免 predicted 虚高），并在 meta.profile 输出指纹/errors。 |
| `npux/dynamic/segment_graph.py` | `run_pack(..., auto_profile=None)`：默认在 `plan` 为 auto 时自动调用 `ensure_auto_profile`；传 `False` 可关闭。 |
| `npux/dynamic/cli.py` | `run --plan auto` 默认自动采集（无需 `--auto-profile`），新增 `--no-auto-profile` 显式关闭；`--auto-profile` 兼容保留。 |
| `tests/test_g5_auto_profile.py`（新增） | 4 项：指纹稳定性/敏感性；profile 生成指纹与失效重采；`run_pack` 默认自动采集/缓存命中/可关闭；CLI 无 flag 自动采集与 `--no-auto-profile`。 |
| `bench/g5_auto_route_bench.py`（新增） | 真实 2 段 pack 改名为未知模型（`unknown_cv_2seg`，无 profile），穷举 4 种静态路由实测，对比自动路由。 |

## 实测数据（`artifacts/g5/g5_bench.json`）

模型：`mobilenetv2` 切 2 段（`mnet_a`/`mnet_b`）复制并改名为未知模型 `unknown_cv_2seg`，
删除 `profile.json`；输入 `(1,3,224,224)`，候选设备 `npu,cpu`；实测 5 次取中位。

穷举全部静态路由实际 wall：

| 路由 | wall 中位 (µs) |
|---|---:|
| npu + npu（oracle） | 6,506.5 |
| npu + cpu | 23,591.2 |
| cpu + npu | 19,808.8 |
| cpu + cpu | 28,485.5 |

| 方案 | 路由 | 预测 (µs) | 实际 wall (µs) | 相对 oracle 差距 |
|---|---|---:|---:|---:|
| 无 profile 通用粗估 | npu+npu | 5,178.9 | 6,476.1 | -0.47%（预测误差 -20.0%） |
| 自动 profile 后 `plan=auto` | npu+npu | 7,050.0 | 6,958.3 | **+6.94%**（预测误差 +1.32%） |

- 自动采集 profile（`profile_repeat=3, warmup=1`）：首次 `run_pack(plan="auto")` 总耗时 0.258s，
  生成 `profile.json`：`mnet_a npu=4932µs/cpu=15192µs`，`mnet_b npu=2118µs/cpu=14873µs`，`errors={}`，
  `model_fingerprint=de10426aa77f530dfffa15f1`；二次运行命中缓存（`auto_profile` 不触发），两次输出 maxabs=0.0。
- 验收差距 6.94% ≤ 10%；预测误差从通用粗估的 -20.0% 降到 +1.32%。
- 全量 `pytest tests`：**119 passed**（G4 115 + G5 4）。

## 边界

- profile 缓存通过 `model_fingerprint` 校验；权重布局/段切分/IO/IR 算子变化会使旧 profile 忽略并重采。
- 某设备在 profile 采集时失败（如不支持某算子）会写入 `profile.errors`，不阻断其他设备；
  已记录 errors 的有效部分 profile 会被复用，不会每次运行反复采集。
- 单段已知 S5 标定模型（resnet18/mobilenetv2/bert-base/whisper-tiny-encoder/qwen2.5-0.5b-prefill）
  继续优先使用整图标定值；多段或未知名称模型走自动采集。
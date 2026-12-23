# Z33 hybrid 冷启动前缀按需建图与按需载权

日期：2026-12-23

> 目标：在不改变 hybrid 切分点、数值与「任意、通用、0 编译」原则的前提下，消除 zero 后端 1080P 冷启动里「只跑 `input_blocks.3` 前缀，却建完整 80 块图并载入全部 5.1 GB 权重」的浪费。Z32 冷启动 8 步 API wall 384.85 s 中，首步 NPU prefix 135.67 s 是最大单点；Z33 让前缀执行只建前缀计划、只载前缀权重，并验证真实 ComfyUI 冷/暖输出与 Z32 参考像素逐位一致。

## 1. Z33-0 根因与基线

Z32 冷启动日志 `artifacts/_z32_plugin.log`：

| 时间点 | 日志 | 耗时 |
|---|---|---:|
| 首次计划 | `ZeroSDXLUNet 首次建图 shape=136x240 ctx=77 mode=bf16` | 整网 80/80 块建图 |
| 权重载入 | `载入权重 f16 完成: 1672 个张量` | 36.32 s |
| 权重预排版 | `f16 预排版完成: linear_f=739 conv_ohwi=51 5117.2MB` | 8.15 s |
| 首步 NPU prefix | `step 1 ... NPUprefix 135.67s GPUneg 12.26s GPUsuffix 6.70s wall 142.52s` | 135.67 s |
| 首步整体 | `step 1 ... wall 142.52s` | 142.52 s |

根因：`forward_prefix_padded(stop_after="input_blocks.3")` 复用完整 `_get_plan`，首次调用走完整 80 块建图、`_load_f16_all()` 载入全部 1672 个张量并预排版 790 个张量（5117.2 MB）。实际 `input_blocks.3` 前缀只需要 topo 前 4 块：

| topo idx | chunk | 说明 |
|---:|---|---|
| 0 | `input_blocks.0.conv_in` | stem conv |
| 1 | `input_blocks.1.res` | ResBlock |
| 2 | `input_blocks.2.res` | ResBlock |
| 3 | `input_blocks.3.down` | Downsample |

这 4 块只涉及 **24 个权重 rel 键（约 10.9 MB）**，是全模型约 5132 MB 的 0.2%。

## 2. Z33-1 实现（`npux/diffusion/zero_sdxl_unet.py`）

- `__init__` 新增 `self._prefix_plans: OrderedDict[tuple, _ShapePlan]`（前缀计划 LRU，上限同 `max_plans`）；`_stats` 新增 `prefix_plans_built`。
- `_load_f16_all(items=None)` 改为幂等按需载权：只遍历给定 `items`（默认全 topo），跳过 `_weights_f16` 中已存在的 rel，日志输出本次新增数；仅当全 topo 权重齐备后才释放 `self._loras`，否则保留 LoRA 以便后续补齐。
- `_build_plan(key, stop_index=None)`：给定 `stop_index` 时只取 `self._topo[:stop_index + 1]`，先 `_load_f16_all(items)`，仅模拟/导出/绑定这些前缀分块；前缀模式允许 skip 栈未清空，并校验 `len(steps) == stop_index + 1`；`_apply_f16_prelayout(steps)` 只排版前缀实际用到的权重；递增 `prefix_plans_built` 与 `chunks_built += len(steps)`。完整计划路径保持原逻辑。
- 新增 `_resolve_topo_stop(stop_after)`：用 topo 块名 shim 调 `_resolve_prefix_stop_index`，不建图直接解析 `(stop_index, canonical)`（如 `input_blocks.3 → (3, "input_blocks.3")`）。
- 新增 `_get_prefix_plan(key, stop_after)`：优先复用已有完整计划（截断），再查 `_prefix_plans[(key, canonical)]`，否则打日志 `首次前缀建图 ... stop=... chunks=4/80` 并调用 `_build_plan(key, stop_index=...)`；前缀计划按 LRU 淘汰；对手工 `__new__` 构造、未挂 `_prefix_plans` 的旧单测对象回退旧 `_get_plan` 路径以保持兼容。
- `forward_prefix_padded` 改用 `_get_prefix_plan`，保留 `plan_cache_hits`/`prefix_calls`/`last_prefix_s`/`last_prefix_stage` 统计口径；完整 `forward_padded`/`_get_plan` 仍走全量计划，后续若先跑完整计划会自动补齐缺失权重（`_apply_f16_prelayout` 按 `_f16_layouts` 跳过已排版权重）。

## 3. Z33-2 单测与独立真实权重基准

`tests/test_z6_zero_unet.py` 新增 3 项：

| 测试 | 覆盖点 |
|---|---|
| `test_z33_prefix_plan_only_builds_prefix_and_reuses_cache` | 前缀 stop 解析、仅建前缀计划、缓存命中、不同边界 LRU、完整计划复用截断 |
| `test_z33_load_f16_all_loads_prefix_subset_then_fills_missing` | 只载前缀权重、保留 LoRA、完整计划补齐缺失权重后释放 LoRA |
| `test_z33_build_plan_prefix_stop_compiles_only_prefix_items` | 只编译前 4 块、skip 栈未清空不报错、`prefix_plans_built`/`chunks_built` 统计正确 |

- `pytest tests/test_z6_zero_unet.py -q`：**40 passed**（`artifacts/_z33_pytest_z6.log`）。
- 独立真实权重基准 `artifacts/_z33_prefix_bench.py`（真实 checkpoint `🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors` + Hyper-SDXL-8steps LoRA@0.8，BF16，136×240 ctx77 随机输入，日志 `artifacts/_z33_prefix_bench.log`）：
  - 首次前缀建图：`stop=input_blocks.3 chunks=4/80`，载入 **24 个张量 0.07 s**，建图 4/4 `build=3.9 s`，f16 预排版 `linear_f=2 conv_ohwi=6 10.9MB in 0.01s`；
  - `REP0 prefix wall 6.446 s`，`REP1` 暖跑 **1.970 s**；输出 `h=(1,320,68,120) f32`，`skips=[(1,320,136,240)×3, (1,320,68,120)]`，全有限；
  - `STATS: plans_built=1, chunks_built=4, prefix_plans_built=1, last_build_s=4.0547, prefix_calls=2, plan_cache_hits=1`；`WEIGHTS=24, PREFIX_PLANS=1, FULL_PLANS=0, LORAS_LEFT=True`。

## 4. 真实 ComfyUI 1080×1920 端到端复测

口径与 Z32 一致：BF16（FP16 存储 + BF16 语义）+ Hyper-SDXL-8steps LoRA@0.8、euler_ancestral/normal/cfg 1.8、seed 20261214、`zero_hybrid_stop_after=input_blocks.3`、`zero_attn_chunk_tokens=1024`；配置 `artifacts/_npux_config_z33_bf16.json`（仅 log 指向 `_z33_plugin.log`），服务器 `artifacts/_z33_comfy_server.out.log/.err.log`，插件日志 `artifacts/_z33_plugin.log`。

### 4.1 冷启动 1080×1920 8 步

- 模型加载：`NPUXLoadSDXL total=19.67s`（Z32 为 21.01 s）；CLIP 导出/绑定与既有流程不变。
- 首次前缀计划：`首次前缀建图 stop=input_blocks.3 chunks=4/80`；`载入权重 f16 完成: 24 个张量（本次新增 24），0.16s`；4 块建图 2.0 s；`f16 预排版完成: linear_f=2 conv_ohwi=6 10.9MB in 0.01s (累计 8 个张量)`。**不再出现整网 80/80 建图、1672 张量 36.32 s 载权、5117.2 MB 8.15 s 预排版**。
- 首步采样：`NPUprefix 5.05 s / GPUneg 11.57 s / GPUsuffix 7.06 s / wall 18.76 s`（Z32：`135.67 / 12.26(隐藏) / 6.70 / 142.52 s`）；首步整体 **−123.76 s（−86.8%，7.60×）**。
- 后续 7 步：14.30 / 14.45 / 14.52 / 14.36 / 14.26 / 14.25 / 14.18 s，均值 14.33 s；8 步采样合计 **119.08 s**（Z32 240.10 s，**−121.02 s / −50.4%**）。
- VAE decode：导出 3.1 s + 绑定 0.10 s + direct run **58.25 s**（`coverage=1.0`、`compile_calls=0`）。
- **API wall 238.78 s**（Z32 384.85 s）：**−146.07 s / −38.0%，1.61×**。

### 4.2 暖机 1080×1920 8 步

ComfyUI 会对同输入节点做执行缓存；本次通过一个 `RepeatLatentBatch(amount=1)` 直通节点改变图签名（不改变 latent 数值），确保 8 步 KSampler 与 VAE decode 真实重跑（`artifacts/_z33_warm_api.py`，`execution_cached` 仅模型/CLIP 等前置节点）。

- 8 步 wall：13.45 / 13.88 / 14.22 / 14.29 / 14.30 / 14.28 / 14.32 / 14.38 s，合计 **113.12 s**（均值 14.14 s/步；NPUprefix 2.38–2.79 s、GPUneg 6.73–7.22 s、GPUsuffix 6.72–7.15 s）；VAE direct run **58.98 s**；**API wall 173.64 s**。
- 对比 Z32 暖机 172.25 s：**+1.39 s（+0.8%）**，处于同环境多次运行的正常漂移范围；Z33 改动只影响首次建图/载权，暖机稳态路径与 Z32 一致（无额外前缀建图日志）。

### 4.3 输出像素对拍

| 输出 | 尺寸 / 字节 | vs Z32 参考 `z32_ib3_1080_bf16_8step.png` |
|---|---|---:|
| `artifacts/z33_ib3_1080_bf16_8step.png`（冷） | 1080×1920 RGB / 2,665,500 B | **pixel_equal=True, maxdiff=0, ndiff=0** |
| `artifacts/z33_ib3_1080_bf16_8step_warm.png`（暖） | 1080×1920 RGB / 2,665,473 B | **pixel_equal=True, maxdiff=0, ndiff=0** |

## 5. 验收清单

- [x] 前缀按需建图/按需载权实现（`npux/diffusion/zero_sdxl_unet.py`），完整计划/后续补齐路径保持兼容。
- [x] `tests/test_z6_zero_unet.py` 40 passed；专项 4 文件 110 passed（`artifacts/_z33_pytest_targeted.log`）。
- [x] 独立真实权重前缀基准 6.446 s / 暖跑 1.970 s、24 权重 10.9 MB（`artifacts/_z33_prefix_bench.log`）。
- [x] 真实 ComfyUI 1080×1920 8 步冷启动 API wall 384.85→**238.78 s**（−38.0%）、首步 142.52→**18.76 s**；冷/暖 PNG 与 Z32 参考像素逐位一致（maxdiff=0）。
- [x] `bench/coverage_gate.py --quick` PASS（10 模型 / 9 全 NPU / 唯一 `t2_dynamic_nonzero` dynamic_output，`artifacts/_z33_gate_quick.log`）；`--full` PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、`compile_calls==0` 51/51、`vcl_loaded==False` 51/51，唯一 `t2_dynamic_nonzero` dynamic_output；通过模型最小 cos **0.99999875**、最大 maxabs **0.01220512**、最慢 `t1_efficientnet_b0`，峰值 1544.4 MB；`artifacts/_z33_gate_full.json/.log`、`docs/zero_coverage_matrix.md` 已刷新）。
- [x] 全量 `pytest tests` 与 `bench/selfcheck.py --full`：`--collect-only` 收集 **1176 项**（Z32 1173 + 新增 3 项；1175 passed / 1 skipped / 0 failed），`selfcheck.py --full` 的单测步骤 exit=0；`bench/selfcheck.py --full` **ALL GREEN 3 项 931.2 s**（单测 918.4 s / torch.export 桥接 PoC 8.8 s / IR→VCL→NPU 最小闭环 4.0 s，均 exit=0，`artifacts/_z33_selfcheck_full.log`、`bench/selfcheck.json` 已刷新、`artifacts/_z33_collect.log`）。
- [x] D 运行副本检查：`comfy_plugin/ComfyUI-NPUX` 与 D 目录 6 个 Python 文件 SHA256 全部一致（未改动插件文件；D 正式 `npux_config.json` 未改）；测试后已停 ComfyUI，8188 无监听。
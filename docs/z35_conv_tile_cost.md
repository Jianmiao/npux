# Z35 Conv tile 代价模型重做与稳态标定（2026-12-24）

> 目标：在「任意、通用、0 编译」与输出逐位一致的前提下，修正 1080P VAE decode 中 tiled Conv 的 tile 选择：重新稳态标定 78 个 conv 内核 `conv_ms`，按实际 tile 循环、拷贝/清零量和每 tile 提交开销重写代价模型；不新增分辨率桶、不重编译内核（manifest 仍 **503** 内核），独立 VAE decode 与真实 ComfyUI 1080×1920 8 步冷/暖复测验收。

## 1. 基线问题与根因

Z34 后独立 1080 VAE decode 均值 **46.964 s**，真实 ComfyUI 1080×1920 8 步暖机 API wall **164.31 s**（暖机 VAE decode 52.16 s、8 步采样 110.96 s），冷启动 **231.32 s**。继续剖析发现 tiled Conv 的 tile 选择有两类问题：

1. **`conv_ms` 标定受瞬态污染**：旧 `_z35_calib_kernel*.py` 受 graph 缓存累积和 NPU 预热瞬态影响，同一 kernel 多次测量波动大（如 10.78 ms vs 8.4 ms、15.55 ms vs 11.6 ms），导致 manifest 内 `conv_ms` 不稳定。
2. **旧代价模型高估拷贝、偏向过小 tile**：旧模型 `copy_bytes = 4*S*S*(C + O*(2 if res else 1))` 把整个 S×S 画布按 1.5 GB/s 计费；实际只拷贝有效 patch（含 halo），且 torch `_fast_copy` 跨步切片实测 pad1 3×3 约 7.6–8.2 GB/s、pad0 1×1 约 13–16 GB/s，`_fast_zero` 约 30 GB/s，每 tile `_call` 提交/同步/输出取回约 0.5–1.5 ms。旧模型因此在 135 档 VAE 误选 S32。

## 2. 稳态标定与 tile 实测

- **稳态标定** `artifacts/_z35_calib_kernel3.py`：每个 kernel 加载后 8 次 warmup，再测 20 次，取最低 8 次的中位数作为稳态 `conv_ms`，每次测完 `rt._evict_graph(kind)` 释放图缓存；**78/78** 成功，耗时 **297.9 s**，写回 `artifacts/zero_kernels/manifest.json`（仍 503 内核，未改 blob；标定前备份 `_z35_manifest_kernelcal_v2.json`）。
- **整 call tile 实测**：`artifacts/_z35_tile_measure.py`、`_z35_tile_measure2.py`、`_z35_tile_measure3.py` 覆盖 16 个 VAE 形状的各 S 选项实际整 call 耗时；`_z35_conv_breakdown.py`/`_z35_conv_breakdown2.py` 拆出 kernel / copy / zero / call overhead；`_z35_model_grid.py` 网格搜索模型参数。
- 典型稳态 `conv_ms`（S=256/512/768/1024，单位 ms）：
  - C128→128 k3×3 nonres：11.583 / 45.781 / 105.412 / 253.854
  - C128→128 k3×3 res：13.157 / 108.579 / 151.206 / 342.536
  - C256→256 k3×3 nonres：S128=8.383、S256=33.712、S384=89.570、S512=154.201
  - C256→256 k3×3 res：S128=11.841、S256=42.770、S384=111.493、S512=184.680
  - C512→512 k3×3 nonres：S32=3.646、S64=7.311、S96=16.350、S128=33.779、S256=201.384、S512=873.058
  - C512→512 k3×3 res：S32=3.691、S64=8.666、S96=20.420、S128=42.358、S256=220.938
  - C512→512 k1×1 nonres：S32=0.876、S64=2.579、S96=5.545、S128=9.486
  - C512→512 k1×1 res：S32=1.332、S64=3.286、S96=9.093、S128=18.024
  - C256→128 k1×1 res：S256=14.330、S512=63.310、S768=175.798、S1024=358.245
- 关键整 call 实测最优/近似最优：
  - 1080 C128→128 k3 nonres：S256 **782.1 ms** vs S512 809.6 ms；res：S256 **939.7 ms** vs S512 1650.2 ms
  - 1080 C256→256 k3 nonres：S128 **2225.8 ms** vs S256 2268.2 ms
  - 540 C256→256 k3 nonres：S128 528.1 ms vs S256 529.0 ms（近乎打平）；res：S128 **692.8 ms** vs S256 763.4 ms
  - 135 C512→512 k3 res：S32 248.6 / S64 **148.5** / S96 171.8 ms；nonres：S32 166.8 / S64 **120.6** / S96 125.5 ms
  - 540 C512→512 k3 nonres：S64 1380.9 / S96 1443.4 / S192 1562.9 / S256 2718.2 ms（拆解另一次 S64/S96 约 1448 vs 1449 ms，基本打平）
  - 270 C512→512 k3 nonres：S64 401.7 / S96 **369.2** / S128 494.2 ms；res：S64 512.4 / S96 **504.5** / S128 631.9 ms
  - 540 C512→256 k1×1 res：S128 626.2 ms vs S256 **582.4 ms**（拆解 S128 686.3 vs S256 558.7 ms）
  - 135 C512→512 k1×1 nonres：S32/S64/S96 约 50.5/50.1/49.8 ms 打平；res：S32 76.8 / S64 **59.6** / S96 92.4 ms
  - 135 C4→512 k3：S32 37.9 / S64 25.9 / S96 24.7 / S128 **19.5 ms**
- 模型网格搜索（copy 8.0 GB/s、zero 30 GB/s、每 tile 固定 1.0 ms）在 16 个观测形状中匹配 14 个；仅 540 C512→512 k3 nonres 等两个实测近似打平形状排序不匹配，属 ±25–60 ms 级噪声范围。

## 3. 运行时实现

`npux/zero_runtime.py::_conv2d_tiled_native`（Z35 改动，与 Z35 并行画布 `_fast_copy` 优化一同保留）：

- 输入/残差画布统一走 `_fast_copy`（按字节数自动选 torch/numpy），移除旧 `patch_area` 分支。
- 对每个候选 tile S（`T = S - 2*pad`），按实际 tile 循环范围累加有效 patch 高宽 `sum_h`/`sum_w`，统计完整覆盖 tile 行/列数 `full_h`/`full_w`：
  - `in_bytes = 4*C*sum_h*sum_w`
  - `out_bytes = 4*H*W*O`
  - `use_res=True`：`copy_bytes = in_bytes + 2*out_bytes`（残差拷贝 + 输出写回）
  - `residual is not None` 且 `use_res=False`：`copy_bytes = in_bytes + 4*out_bytes`（输出写回 + host `_fast_add` 按 3 倍写回量估）
  - 否则：`copy_bytes = in_bytes + out_bytes`
  - `boundary_tiles = ntiles - full_h*full_w`；`zero_bytes = boundary_tiles * 4*C*S*S`
  - `cost = ntiles*conv_ms + copy_bytes/8.0e6 + zero_bytes/30.0e6 + 1.0*ntiles`（ms）
- 缺少 `conv_ms` 的通用回退分支保留旧的 tile_bytes 估算（含 S>128 缓存压力惩罚），但 copy/zero/host 部分使用同一新公式。
- 无分辨率/形状白名单；所有形状仍从同一候选 tile 集合按公式选择。

## 4. 运行时选桶变化

通过 VAE `per_kind` 统计与 Z34 基线对比确认：

| 形状（H，C→O，kernel） | Z34 选桶 | Z35 选桶 | 说明 |
|---|---|---|---|
| 1080 C256→256 k3 nonres | S256 | S128 | 实测 S128 略优 |
| 540 C512→512 k3 nonres | S192 | S96 | 实测 S64/S96 打平，S192 明显更慢 |
| 270 C512→512 k3 nonres | S96 | S96 | 旧模型会误退 S64，新模型纠正回 S96 |
| 270 C512→512 k3 res | S96 | S64 | 实测约慢 8 ms/call，合计约 +24 ms 小回归（近似打平） |
| 135 C512→512 k3 res/nonres | S32 | S64 | 主要收益，约 −0.73 s/VAE |
| 540 C512→256 k1×1 res | S128 | S256 | 实测 S256 明显优 |
| 135 C512→512 k1×1 nonres | S32 | S96 | 三者实测打平 |
| 135 C512→512 k1×1 res | S32 | S64 | 实测 S64 最优 |
| 135 C4→512 k3 | S64 | S128 | 实测 S128 最优 |

## 5. 验收结果

### 5.1 独立 1080 VAE decode

`artifacts/_z34_vae_bench.py --out artifacts/_z35_vae_tile.npy --runs 2`（真实 135×240 VAE decoder →1080×1920，BF16 语义/FP16 存储）：

- run1 **43.391 s**、run2 **42.835 s**，均值 **43.113 s**（Z34 46.964 s，**−3.851 s / −8.2%**；Z35 仅并行拷贝无新模型时 43.954 s，再降 0.841 s / 1.9%）。
- 与 Z34 参考输出 `_z34_vae_base.npy` 对比：`equal=True`、`maxabs=0.0`、`meanabs=0.0`、`rmse=0.0`，**逐位一致**；重复两跑 `repeat_equal=True`。
- 日志：`artifacts/_z35_vae_tile.log`。

### 5.2 真实 ComfyUI 1080×1920 8 步

配置 `artifacts/_npux_config_z35_bf16.json`（同 Z34：SDXL + Hyper-SDXL-8steps LoRA@0.8、BF16/FP16 存储、`zero_attn_chunk_tokens=1024`、`zero_hybrid_stop_after=input_blocks.3`、seed 20261214、euler_ancestral/normal/cfg 1.8）：

- **冷启动**（`artifacts/_z35_1080_8step_api.log`）：API wall **222.44 s**（Z34 231.32 s，**−8.88 s / −3.8%**），保存 2,665,468 B；插件日志首次 VAE decode **49.50 s**（Z34 52.48 s，−2.98 s），首步 17.81 s（NPUprefix 4.90 / GPUneg 10.95 / GPUsuffix 6.74），后续 7 步 13.63–13.84 s，8 步采样合计 **114.14 s**（Z34 117.15 s）。
- **暖机**（`artifacts/_z35_warm_api.py`，在 workflow 串联第二个 `RepeatLatentBatch(amount=1)` 改图签名绕过 ComfyUI 节点缓存；本次 `execution_cached=["1","2","3","4","5","10"]`，KSampler/VAEDecode 真实重跑；`artifacts/_z35_1080_8step_warm_api.log`）：API wall **160.56 s**（Z34 164.31 s，**−3.75 s / −2.3%**），VAE decode **48.30 s**（Z34 52.16 s，**−3.86 s**）；8 步采样 **110.88 s**（均值约 13.86 s/步，Z34 110.96 s，采样阶段基本不变，收益集中在 VAE decode）。
- **图像校验**：`artifacts/z35_ib3_1080_bf16_8step.png` 与 `artifacts/z34_ib3_1080_bf16_8step.png` 像素逐位一致；`z35_ib3_1080_bf16_8step_warm.png`（2,665,563 B）与 Z34 warm、Z35 cold 均像素逐位一致（`pixel_equal=True, maxdiff=0`）。
- 测试后已停止 ComfyUI PID 36620，确认 8188 端口无监听。

## 6. 回归、门禁与文档

- `tests/test_zero_runtime.py` 中 `test_z34_usm_direct_hot_paths_and_resize` 的 tiled Conv 断言按新模型更新：32×33 小图现在按代价模型选单桶覆盖整图，USM 预填次数从 `>=2` 改为 `>=1`（数值校验保持）。
- 专项 4 文件（`test_zero_runtime.py`、`test_z6_zero_unet.py`、`test_zero_coverage_gate.py`、`test_zero_coverage_manifest.py`）：**112 passed**（`artifacts/_z35_pytest_targeted.log`）——未改测试量，全量收集仍 **1178 项**（`artifacts/_z35_collect.log`）。
- `bench/coverage_gate.py --quick`：**PASS**（10 模型 / 9 静态覆盖 / 唯一 `t2_dynamic_nonzero` dynamic_output；`artifacts/_z35_gate_quick.log`）。
- `bench/coverage_gate.py --full --json artifacts/_z35_gate_full.json`：**PASS**——52 模型导出 51、全 NPU 51/51、节点 **4598/4598**、IR **10381/10381**、R_exec **51/51**、compile0 **51**、vcl_unloaded **51**，唯一 `t2_dynamic_nonzero` dynamic_output；min cos **0.99999710**（`t1_convnext_tiny`）/ max maxabs **0.01730204**（`t1_dinov2_small`），峰值 RSS **1514.3 MB**（`artifacts/_z35_gate_full.log`）。
- `bench/selfcheck.py --full`：**ALL GREEN 3 项 949.3 s**（单测 936.8 s exit=0 / torch.export 桥接 PoC 8.9 s exit=0 / IR→VCL→NPU 最小闭环 3.6 s exit=0；`artifacts/_z35_selfcheck_full.log`，`bench/selfcheck.json` 已刷新）。
- 文档：`docs/z35_conv_tile_cost.md`、`docs/goal.md`、`docs/roadmap.md`、`docs/usage.md`；manifest 保持 503 内核（仅本地重标定 `conv_ms`，未改 blob）。
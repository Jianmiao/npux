# Z38：GroupNorm 折叠 affine+SiLU 融入 tiled Conv（1080P VAE decode 提速）

> 目标：在「任意、通用、0 编译」与原生权重（权重仍为运行期端口、不重编译主权重）前提下，把 VAE ResBlock 中高频的 `GroupNorm → SiLU → Conv2D` 融合进已有的固定画布 tiled Conv 内核，继续压缩 1080×1920 VAE decode 的 host/USM 发射与搬运开销；重点修复边界零填充语义与计划缓存正确性，并验证数值与真实 ComfyUI 端到端行为。

## 背景与基线

- Z35/Z37 后，独立 1080×1920 VAE decode（latent 135×240，BF16 语义/FP16 存储）稳态基线 **42.99–43.04 s**；热点中 tiled Conv 约 18.4 s，GN 统计约 7.7 s，scalar/wide affine 约 13.5 s。
- 之前否决的方向（保留记录，不再重复）：XPU 双流并发无收益；SDPA 默认最快；GN 统计共享 USM 图对错块回退；强制 scalar 覆盖小空间层无收益；多行 mrow affine 无效；单趟行中心化 GN 统计融合更慢；更大 conv tile 边界浪费增大；GPU channels_last / XPUGraph / CFG batch=2 / 手写 chunked attention / XPU 双流均否决。
- 关键候选：**affine+SiLU 融合进 tiled Conv**。ResBlock 的 `GroupNorm → Sigmoid → Mul → Conv`（其中 Sigmoid+Mul 在权重上等价于 Swish/SiLU，再由执行器折入 affine）在 VAE 中出现频率极高，将逐通道 affine + SiLU 直接并入 Conv 图内，可省掉每层 GN 折后 affine/SiLU 的整张量读写与一次 kernel 发射。

## Z38-1 内核与运行时实现

- `bench/build_zero_kernels.py`：新增 `_AFFINE_SILU_CONV_HOT` 8 组热形状 → 12 个含/不含 residual 的融合内核，图结构 `Mul(x,scale) → Add(bias) → Silu → Conv → Add(b) → [Add(r)]`；端口 `x/scale(1,C,1,1)/bias(1,C,1,1)/w/b[/r]` 全部为运行期输入，任何权重零重编；记录 `affine_conv` 元数据而不写入 `conv` 索引，避免污染普通 conv 表。manifest 从 **503 → 515 内核**（12 个新 `affine_silu_conv2d_*`，`--only ... --merge` 增量编译约 10.9 s，blob 276–898 KB）。
- `bench/calibrate_conv_costs.py`：识别 `rec.get("conv") or rec.get("affine_conv")`，为带 `scale/bias` 输入的融合记录喂 ones/zeros，`--only-missing` 完成 12 个融合内核稳态标定并写回 `conv_ms`。
- `npux/zero_runtime.py`：
  - `__init__` 按 `(C,O,kH,kW,pad,res)` 聚合 manifest 中 `affine_conv` 到 `_affine_conv_tile_opts`。
  - `_conv2d_tiled_native(..., affine=None)` 支持 affine 元组；优先在 USM 输入端口直填 `scale/bias` 并 `_prefilled=("x","scale","bias"[,"r"])`，host 画布路径同样填参。
  - 新增 `_group_norm_affine_params`：按组 2^k 缩放 + `_gn_stats_mrow` + float64 归并折叠出逐通道 `eff/bias_adj`，不物化整张量；条件不满足返回 None。
  - planner 新增 `affine_conv_plan`（匹配 `GroupNormalization→Sigmoid→Mul→Conv[→Add]`，要求 stride/dil=1、四 pad 相同、`C*H*W≥elem_vec`、存在 `_gn_stat_opts` 与融合桶；其后若为合法 residual Add 且存在 res 桶则一起跳过并写 `add_out`）。
  - execute 对 `affine_conv_plan` 调用融合 tiled Conv，失败时回退原 `_group_norm(activate_silu=True)` + Conv + 残差加；环境变量 `NPUX_ZERO_NO_AFFINE_CONV=1` 可关闭全部融合优化。
  - 修复计划缓存 bug：`_plan_cache_set/get` 原先漏存 `affine_conv_plan`，导致第二次命中计划缓存时跳层执行但计划为空、触发 `ZeroRuntimeError` 并整段回退 CPU；已把 `affine_conv_plan` 加入缓存元组。

## 关键正确性修复：激活前的边界画布零填充

- 首版融合路径在 1080 VAE 上数值失真（vs 基线 `maxabs=1.0908`、`rmse=0.0231`、`cos=0.99195`，输出分布收窄）。单层隔离显示误差集中在空间边界/瓦片接缝：`interior maxabs=0.0028`，`edge maxabs=0.1834`。
- 根因：tiled Conv 用显式 S×S 画布承接原图 patch，图像边界缺失的 halo 原先填 0；普通 Conv 中 0 是卷积零填充，但融合图会先做 `SiLU(x*eff+bias)`，0 输入被激活为 `SiLU(bias)≠0`，从边界漏入卷积结果。直接整图调用因 Conv 算子隐式零填充不经过激活，数值正常，进一步确认根因。
- 修复：融合路径边界画布不再填 0，而是按通道填 `x = -bias/scale`（`scale≈0` 时填 0），使激活后精确约为 0；只填充未被 patch 覆盖的上下左右条带，不整块重写画布；非融合路径保持原 `_fast_zero` 不变。
- 修复后单层：非残差 `maxabs=0.00282 / meanabs=0.000426 / rmse=0.000536 / cos=0.99999979`；残差 `maxabs=0.00422 / meanabs=0.000482 / rmse=0.000613 / cos=0.99999977`；`tiled vs direct full-shot` 平均差 `4.46e-7`（仅极少数点 `maxabs≈0.00195`）。

## Z38-2 数值与性能验收

独立 VAE decode 基准（`artifacts/_z34_vae_bench.py --h 135 --w 240 --runs 2`，BF16 语义/FP16 存储，输出 `(1,3,1080,1920)`）：

| 路径 | WALL | vs 基线 | 输出 `cos` / `rmse` / `maxabs` |
|---|---:|---:|---|
| 基线（`NPUX_ZERO_NO_AFFINE_CONV=1`） | **43.042 s** | — | 参考 |
| Z38 融合（修复后，两跑 38.095/38.150 s） | **38.123 s** | **−4.919 s（−11.4%）** | `cos=0.99999605` / `rmse=0.0003466` / `maxabs=0.02344` / `meanabs=0.0002418` |

- 融合输出有限、`repeat_equal=True`（两次运行逐位一致，`repeat_maxabs=0.0`），非逐位一致：与基线相比 `allclose(atol=1e-3)=False`，但误差集中在极少数像素（float 输出 maxabs 0.023，对应 8-bit 最大约 3–5 级，平均像素差很小）。
- 插件实际 latent 方向 240×135（`--h 240 --w 135`）单独复测融合稳态 **41.357 s**（关掉 ComfyUI 服务后干净环境；首跑含 fused 内核首次加载会额外增加约十几秒）。
- 真实 ComfyUI 1080×1920 8 步（BF16 + Hyper-SDXL-8steps LoRA@0.8、`zero_hybrid_stop_after=input_blocks.3`、seed 20261214，默认 NPU VAE 路径）：
  - 冷跑 `z38_npu_path_1080_bf16_8step.png`（2,665,621 B）status=success，API wall 268.95 s（**本次机器背景负载/首次加载 fused 12 个内核，冷启动墙钟不作性能对比**；插件日志 `VAE decode 240x135 direct run=63.30s` 含首次融合内核图加载）；暖机（新图签名防缓存）`z38_npu_path_1080_bf16_8step_warm.png`（2,665,716 B），API wall 209.92 s。
  - 冷/暖 PNG **逐位一致**（equal=True、maxdiff=0）；与 Z37 默认 NPU 路径参考 `z37_default_npu_path_1080_bf16_8step.png` 像素级对比：**maxdiff=5/255、meanabs=0.019、5.48% 像素有差异、仅 0.0096% 像素差 >3**，视觉一致，属非逐位加速路径（默认开启、可用 `NPUX_ZERO_NO_AFFINE_CONV=1` 回退到 Z37 逐位路径）。
  - 说明：本次插件测试期间机器时序波动明显（同进程后段采样 step 由 14.2 s 漂到 17.4 s），因此插件 API wall 绝对值不稳定；稳态收益以独立 VAE 两跑 38.095/38.150 s 为准。

## Z38-3 测试、门禁与文档

- 新增 `tests/test_zero_runtime.py::test_z38_affine_silu_conv_tiled_usm_and_boundary`，覆盖融合 tiled Conv 非残差/残差、USM 预填端口、边界像素与残差精度；同步 manifest 元数据断言（503→515 内核并登记 3 个 `affine_silu_conv2d_*` 代表 kind）。
- 专项 4 文件（`test_zero_runtime/test_z6_zero_unet/test_torch_export_poc/test_zero_coverage_gate`）**116 passed**（`artifacts/_z38_pytest_targeted.log`）。
- `bench/coverage_gate.py --quick` PASS（10 模型 / 9 全 NPU / 唯一 `t2_dynamic_nonzero` dynamic_output）；`--full` PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598、IR 10381/10381、R_exec 51/51、compile0 51、vcl_unloaded 51；`artifacts/_z38_gate_quick.log` / `_z38_gate_full.log`、`docs/zero_coverage_matrix.md` 已刷新）。
- `bench/selfcheck.py --full` **ALL GREEN 3 项 995.2 s**（单测 985.3 s / torch.export 桥接 PoC 6.6 s / IR→VCL→NPU 最小闭环 3.3 s，均 exit=0，`artifacts/_z38_selfcheck_full.log`、`bench/selfcheck.json` 已刷新）。
- 同步文档：`docs/z38_affine_silu_conv.md`、`docs/goal.md`、`docs/roadmap.md`、`docs/usage.md`。

## 结论与边界

- 融合 affine+SiLU 进 tiled Conv 在独立 1080×1920 VAE decode 稳态把耗时从 **43.042 s → 38.123 s（−4.919 s / −11.4%）**，保持零编译、原生权重运行期端口、通用 fallback 与开关；输出非逐位但 `cos=0.99999605 / rmse=0.00035`，建议作为默认加速路径，并保留 `NPUX_ZERO_NO_AFFINE_CONV=1` 可切回逐位路径。
- 边界语义：融合激活必须在卷积零填充之前完成，因此 tiled 画布缺 halo 处填 `-bias/scale` 而非 0；新增单测已锁定该行为。
- 已知代价：融合使用 12 个新内核，首次在冷进程加载这些内核图约增加十几秒（与 `_z32` 首次内核加载同类）；热态每次生成省约 5 s。后续如要压低冷启动，可考虑按需只加载当前 shape/层实际用到的融合桶或合并内核数量，不改变当前稳态方案。

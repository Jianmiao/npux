# Z31 细粒度 hybrid 切分（`input_blocks.<k>`）与 1080/1024 实测

日期：2026-12-23

> 目标：按「任意、通用、0 编译」继续压缩 zero 后端 `NPU+GPU` hybrid 单步耗时。Z30 的 `input` 档把整个 `input_blocks`（1080 下约 36.8 s）放在 NPU 上，而 GPU 只承担 middle+output（约 4.5 s）；Z31 先剖析前缀热点，再把切分点扩展到 `input_blocks.0..8`，让 GPU 接手剩余中低代价段，同时不新增任何 shape/分辨率桶或编译步骤。

## 1. Z31-0 1080 prefix 剖析基线

脚本：`artifacts/_z31_prefix_profile.py`（真实 1080×1920 latent `(240,135)` → 内部转置 pad8 key `(136,240)`、ctx=77，BF16 + Hyper-SDXL LoRA@0.8，`attn_chunk_tokens=1024`，仅跑 `forward_prefix_padded(..., stop_after="input")`）。

| 指标 | 实测 |
|---|---|
| 建图 / 预排版 | build 90.76 s（含 13.01 s 权重载入 + 7.45–8.80 s f16 预排版 5117.2 MB），80 steps |
| prefix run1 / run2(cProfile) | 37.146 s / 36.988 s；chunk 总计 36.832 s |
| 按 input_blocks 聚合 | 0: 0.178 s，1: 1.062 s，2: 0.937 s，3: 0.145 s，**4: 7.667 s**，**5: 7.351 s**，6: 0.064 s，**7: 9.717 s**，**8: 9.711 s** |

cProfile 热点（36.987 s，618,136 calls）：

- `npux/zero.py:run`（单内核 Graph.run）tottime 17.198 s / 10,725 calls（NPU 执行本身）；`zero_runtime.py:execute` cum 30.042 s；`_matmul` cum 20.257 s；`_linear` cum 15.017 s；`_conv2d` 2.713 s。
- `torch._C.TensorBase.copy_` **tottime 10.188 s**（24,547 calls）：`_bf16_round_f32` 3.578 s、`Graph.run` feed 2.443 s、`_matmul` 2.207 s、`_fast_copy` 1.868 s。
- `_bf16_round_value` 3.813 s（1237 calls）；`torch.softmax` 1.330 s；`_host_norm_softmax_scaled` 1.902 s；`_layernorm` 1.427 s；`_geglu_exact` 1.169 s。
- 结论：NPU 侧最贵的是 `input_blocks.4/5` 与 `7/8` 的 attention transformer；host copy/BF16 舍入主要随 attention score 大张量（1080 高分辨率 8160 tokens，QK 分数 10×1024×8160 f32/块）产生，属于当前精确 BF16/attention 口径的固有搬运，低风险可省空间有限。真正更大的收益来自**更细的 NPU/GPU 切分点**：Z30 `input` 档 NPU 36.8 s 全暴露在关键路径上，而 GPU 侧只有约 4.5–7 s。

## 2. Z31-1 `input_blocks.<k>` 切分与 GPU 续跑

### 2.1 `ZeroSDXLUNet`（`npux/diffusion/zero_sdxl_unet.py`）

`_resolve_prefix_stop_index` 新增 `input_blocks.<k>`（k=0..8，按 `.` 前缀取该块最后一个 chunk）：

- 返回 `(last_with("input_blocks.<k>."), "input_blocks.<k>")`；`input_blocks.8` 与 `input` 停在同一 chunk；
- 仍支持 `input` / `middle` / `out0..out8` / `output_blocks.<k>`；越界/非数字抛 `ValueError`；
- 任意 latent 尺寸/context 通用，不重建图、不新增编译，复用既有 f16/bf16 权重流式与 BF16 舍入路径。

### 2.2 ComfyUI 插件（`comfy_plugin/ComfyUI-NPUX/npux_plugin_runtime.py`）

- hook 对 zero 后端把 `zero_hybrid_stop_after` 的 `input_blocks.<k>` 规范成 `stage="input_blocks.<k>"` 传给 `_gpu_suffix_from_prefix`；legacy 行为不变。
- `_gpu_suffix_from_prefix(..., from_zero=True)`：
  1. `h` 与已有 `skips` 全部 `transpose(0,1,3,2)` 回标准 `(H,W)` 空间；
  2. `stage="input_blocks.<k>"` 时 GPU 先依次跑 `unet.input_blocks[k+1:]`，每块 `forward_timestep_embed` 后 `hs.append(h)` 补回 skip 栈（与 ComfyUI 原生 `UNetModel._forward` 一致）；
  3. 再跑 `middle_block`、剩余 `output_blocks`（`hs.pop()` 配对）与 `out`，裁回 `[:lat_h,:lat_w]`；
  4. `stage="input"`（NPU 跑完整个 input_blocks）路径保持原逻辑：只补 middle+output。
- 默认 `zero_hybrid_stop_after` 从 `input` 改为 `input_blocks.3`（`load_config` 与 hook 缺省均一致）；`npux_config.example.json` 同步；用户仍可显式设 `input` 回到 Z30 档或设其它 `<k>`。

### 2.3 单元测试

`tests/test_z6_zero_unet.py`：

- `_resolve_prefix_stop_index` 覆盖 `input_blocks.0/3/4/5/7/8` 与越界/非数字报错，且 `input_blocks.8` 与 `input` 下标一致。
- hook 测试新增 `zero_hybrid_stop_after="input_blocks.5"` → `_gpu_suffix_from_prefix` 收到 `stage="input_blocks.5"`。
- 新增 `test_z31_gpu_suffix_from_input_blocks_k_runs_remaining_input_blocks`：验证 `stage="input_blocks.0"` 时 GPU 调用顺序为 `in1,in2,middle,out0,out1,out2`、补 skip 后数值等价。
- `load_config` 默认断言更新为 `input_blocks.3`；Z6 文件 **37 passed**。

## 3. Z31-2 host 热路径决策

按第 1 节 cProfile：`copy_` 10.2 s 中 `_bf16_round_f32` 3.58 s（BF16 语义必需的 f32↔bf16 往返）、`_matmul` 2.21 s（attention score 分块拼装输出，1080 高分辨率每层约 2.66 GB 分数矩阵）、`Graph.run` feed 2.44 s、`_fast_copy` 1.87 s；`_linear`/`_matmul` 的 NPU 执行时间本身占 17.2 s。没有发现可保持 BF16 逐算子语义与任意形状通用性的低风险大项，故本轮不改运行时数值路径；切分到 `input_blocks.3` 后 NPU prefix 仅 2.99 s，已完全被并行的 GPU 负向 6.89 s 掩盖，继续压缩 prefix 不再改善端到端 wall。

## 4. Z31-3 真实 ComfyUI 实测（BF16 + Hyper-SDXL LoRA@0.8，euler_ancestral/normal/cfg1.8，seed 20261214）

设备：REDMIBOOKPRO14（Arc A770 / Intel NPU），ComfyUI portable python；配置 `artifacts/_npux_config_z31_ib3_bf16.json`（仅把 `zero_hybrid_stop_after` 设为 `input_blocks.3`，其余与 Z30 BF16 口径一致），日志 `artifacts/_z31_ib3_plugin.log`。

### 4.1 2 步稳态（1080×1920 与 1024×1024）

| 尺寸 | 步 | NPUprefix | GPUneg | GPUsuffix | step wall | 备注 |
|---|---|---|---|---|---|---|
| 1080×1920 | step1 | 140.06 s | 12.83 s | 6.94 s | 147.15 s | 首步含建图/载权重/预排版（约 137 s） |
| 1080×1920 | step2 | 2.99 s | 6.89 s | 7.01 s | **13.91 s** | 稳态；Z30 `input` 档 44.15 s → **−68.5%，3.17×** |
| 1024×1024 | step3 | 82.11 s | 5.19 s | 2.86 s | 84.98 s | 首步含 1024 计划建图（约 80 s） |
| 1024×1024 | step4 | 1.48 s | 2.87 s | 2.87 s | **5.75 s** | 稳态；Z30 `input` 档 19.17 s → **−70.0%，3.33×** |

两档共同规律：`NPUprefix`（2.99 / 1.48 s）明显小于并行 `GPUneg`（6.89 / 2.87 s），NPU 工作被负向完全掩盖；关键路径 = `GPUneg + GPUsuffix`。2 步 API wall 分别为 324.17 s / 158.85 s（包含建图、CLIP、NPU VAE 等），其中 1080 API 的 NPU VAE decode 约 160 s，非采样前缀瓶颈。

### 4.2 1080×1920 8 步质量图（同一服务已缓存 1080 计划）

配置同上；8 步日志（`step 5`–`step 12`，每行对应 1 个采样步）：

| 步 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 均值 |
|---|---|---|---|---|---|---|---|---|---|
| NPUprefix (s) | 3.19 | 2.73 | 2.73 | 2.65 | 2.59 | 2.56 | 2.49 | 2.64 | 2.70 |
| GPUneg (s) | 6.77 | 6.88 | 6.96 | 1.59* | 7.08 | 7.09 | 7.10 | 7.07 | 6.32 |
| GPUsuffix (s) | 6.70 | 6.90 | 6.97 | 6.99 | 7.04 | 7.09 | 7.01 | 7.01 | 6.96 |
| wall (s) | 13.48 | 13.79 | 13.94 | 14.04 | 14.13 | 14.19 | 14.11 | 14.08 | **13.97** |

\* step4 的 GPUneg 1.59 s 为该次运行中的瞬时低值（其余步稳定在 6.8–7.1 s），不改变稳态约 14 s 的结论。

- 8 步采样合计 **111.76 s**（Z30 `input` 档 8 步采样 483.33 s → **−76.9%，4.33×**；Z30 稳态均值 44.19 s/步 → **−68.4%，3.16×**）。
- 本次 8 步 API wall 279.41 s（计划/模型已热、8 步采样 111.76 s，其余约 164 s 为 NPU VAE decode 与输出保存；不等于冷启动首次总耗时）。
- 输出：`artifacts/z31_ib3_1080_bf16_8step.png`（1080×1920 RGB，2,665,500 B）；画面为白发狐耳少女白裙夕阳屋顶，构图完整清晰。2 步输出 `artifacts/z31_ib3_1080_bf16_2step.png` / `z31_ib3_1024_bf16_2step.png` 共 4 个产物及 `.latent`。

### 4.3 图像对拍（split3 与 Z30/NPU/GPU 参考）

| 对比 | PSNR (dB) | 像素 cos |
|---|---|---|
| 1080 2步 split3 vs Z30 hybrid input 2步 | 37.264 | 0.999613 |
| 1080 2步 split3 vs Z30 GPU-only 2步 | 27.941 | 0.997169 |
| 1080 2步 split3 vs Z30 NPU-only 2步 | 29.169 | 0.997595 |
| 1080 8步 split3 vs Z30 hybrid input 8步 | 32.597 | 0.998900 |
| 1024 2步 split3 vs Z30 hybrid input 2步 | 39.172 | 0.999773 |
| 1024 2步 split3 vs Z30 GPU-only 2步 | 31.528 | 0.998678 |

split3 与 Z30/NPU/GPU 参考均保持同一构图与画面语义；相对 GPU-only 的残差主要来自 NPU 前 4 个 input_blocks 的 BF16 软件语义与 GPU 原生 FP16 的数值差，符合“混合执行位于 GPU 与 NPU 之间”的预期。

### 4.4 切分点选优说明

- `input_blocks.3` 前缀成本 2.99 s（1080）< `GPUneg` 6.89 s，富余约 3.9 s；
- 下一档 `input_blocks.4` 会把 7.67 s 的高分辨率 attention 块搬回 NPU，前缀升至约 10 s > `GPUneg`，要让总 wall 变好需 GPUsuffix 中的 block4 GPU 成本 > 约 3.1 s；但 GPUsuffix 总计仅 7.0 s，且包含 output_blocks 中更多高分辨率 transformer，block4 本身占比小，实际不划算；
- 更早的 `input_blocks.2` 省下的 1.7 s NPU 仍被 GPUneg 掩盖，却把 block3.down 多丢给 GPU，wall 略增。故 `input_blocks.3` 为当前实测最优点，作为 zero 后端 hybrid 默认切分点。

## 5. 验收清单

- [x] `npux/diffusion/zero_sdxl_unet.py`：`_resolve_prefix_stop_index` 支持 `input_blocks.<k>`，任意 k=0..8。
- [x] `npux_plugin_runtime.py`：hook 透传 `stage=input_blocks.<k>`；`_gpu_suffix_from_prefix` GPU 续跑剩余 input_blocks 并补 skip 栈；默认 `input_blocks.3`。
- [x] 真实 ComfyUI 1080×1920 / 1024×1024 2 步 + 1080 8 步实测与图像对拍通过。
- [x] Z6 单测 37 passed；全量 `pytest tests` 收集 **1173 项：1172 passed / 1 skipped / 0 failed，exit=0**（`artifacts/_z31_pytest_all.log`，耗时约 950 s）；`bench/selfcheck.py --full` **ALL GREEN 3 项 961.3 s**（单测 949.2 s / torch.export PoC 7.7 s / IR→VCL→NPU 4.4 s，均 exit=0，`artifacts/_z31_selfcheck_full.log`、`bench/selfcheck.json`）；`coverage_gate.py --quick` PASS、`--full` PASS（52 模型导出 51、全 NPU 51/51、节点 4598/4598=100%、IR 10381/10381=100%、R_exec 51/51、`compile_calls==0` 51/51、`vcl_loaded==False` 51/51，唯一边界 `t2_dynamic_nonzero` dynamic_output；min cos 0.99999826 / max maxabs 0.01388478；`artifacts/_z31_gate_full.json/.log`、`docs/zero_coverage_matrix.md` 已刷新）。
- [x] D 运行副本 `npux_plugin_runtime.py` 与 E 源同步；D 正式 `npux_config.json` 未改（缺失 `zero_hybrid_stop_after` 时按插件默认 `input_blocks.3` 生效）。
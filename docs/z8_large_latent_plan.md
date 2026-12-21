# Z8 计划：通用大 latent 路径（attention query 分块）与 1080×1920 验收

状态：已完成（Z8-0 ~ Z8-3 全部落地，含 1080×1920 f16 单次前向实测）

## 背景与目标

Z7 已把 `ZeroSDXLUNet` f16 流式稳态压到 11.26 s（16×16）并完成真实 ComfyUI 256×256 8 步冒烟，
但 1080×1920 仍未实测：标准 latent `(1,4,135,240)` 内部转置 + pad8 后为 `(1,4,240,136)`，
1/2 尺度 attention token 数 120×68=8160，当前 SpatialTransformer `Layers._attn` 把整个
`[1,heads,N,N]` scores/probs 同时留在内存里（N=8160 时全量两份约 5.3 GB），且没有按 query
分块的执行路径；32 GB 机器整跑风险高。

Z8 继续围绕「**任意、通用、0 编译**」：

- 任意 latent 尺寸仍由同一套 80 分块拓扑与零编译内核执行，不引入固定分辨率预编译桶；
- attention 分块是通用机制：按 query token 数阈值分块，对任意 N 成立，数学上与原全量
  attention 等价（每块独立对全部 K/V 做 softmax + 加权和）；
- 用户侧保持 `compile_calls=0`、不加载 `npux.vcl` / `npux.backends.npu`。

## 工作项与完成情况

- **Z8-0 计划与基线剖析（完成）**：
  - 旧代码（分块前）64×64 f16 基线 `docs/z8_baseline64_f16.json`（512×512 输出，padded=64，
    1/2 尺度 tokens=32×32=1024 正好等于默认阈值，不触发分块）：f16 载入 52.63 s、建图 313.2 s、
    预排版 10.39 s；两跑 408.0653 / **29.8222 s**，cos 0.9999998525 / maxabs 0.0022502；
    RSS 6475–6476 MB、峰值 wset 9082.1 / private 18924.5 MB；kernel_calls 14784/run、graphs 39。
  - 1080×1920 边界：latent `(1,4,135,240)` → 内部 padded `(1,4,240,136)`，1/2 尺度 120×68=8160
    tokens（32×32 的 256 tokens 的 31.9× 像素/平方级 attention）。
- **Z8-1 通用 attention query 分块（完成）**：
  - `ZeroSDXLUNet(..., attn_chunk_tokens: int = 1024)`（非负校验、`0` 关闭；写入 stats）；
    `_make_module(..., attn_chunk_tokens=...)` 传入 `Layers`；`_compile_step` 与
    `reference_forward_padded` 使用同一阈值。
  - `Layers._attn`：q/k/v 投影完成后，当 `chunk>0 and n>chunk` 时按 Python 常量范围对
    `q[:, :, start:end, :]` 分块，逐块 `matmul(q_part, k^T) * (64**-0.5)` → `softmax(-1)` →
    `matmul(probs, v)`，再沿 token 维 `torch.cat`；余数块自动取 `min(n, start+chunk)`，
    self-attn 与 cross-attn 统一生效，小尺寸 `n<=chunk` 走原单块路径。静态子图经
    `aten.slice.Tensor` + `Concat` 表达，零编译运行时复用已有内核（`compile_calls=0`）。
  - `bench/z6_zero_unet_bench.py` 新增 `--attn-chunk-tokens`（默认 1024）并写入 JSON；
    插件配置 `npux_plugin_runtime.py::load_config` 新增 `zero_attn_chunk_tokens`（默认 1024，
    非负整数校验，两处 `ZeroSDXLUNet` 构造传参，就绪日志带 `attn_chunk=`），
    `npux_config.example.json` 加默认值。
  - 新增单测 `tests/test_z6_zero_unet.py::test_z8_attention_query_chunk_matches_full_torch_and_zero_compile`
    （N=10/M=5、chunk=4 余数块 4+4+2 与 chunk=64 对比 full chunk=0；torch maxabs<1e-4、cos>0.999999；
    `TorchExportRunner.from_module(..., zero_compile=True)` 零编译执行 cos>0.9999、
    `compile_runtime.compile_calls==0`），插件配置测试补默认 1024 / 负值报错 / 字符串 "512" 解析。
- **Z8-2 大 latent 基准与 1080×1920 验收（完成）**：
  - 128×128 f16 分块（`docs/z8_chunk128_f16.json`）：latent (128,128) padded (128,128)，
    level1 tokens 64×64=4096 → 4 个 query 块（1024×4）；建图 191.12 s（export 41.87 s / bind
    8.14 s）+ f16 载入 47.99 s + 预排版 10.88 s；两跑 384.4112 / **131.4902 s**，finite，
    repeat_maxabs=0，cos **0.9999998804** / maxabs **0.002862**（reference 24.628 s）；
    kernel_calls 38703/run、graphs 33；RSS 6498.8–6502.5 MB（after 6809.6 MB），峰值 wset
    **8896.5 MB** / private 19256.8 MB；`compile_calls=0`、`vcl_loaded=false`、
    `compiler_backend_loaded=false`。像素为 64×64 的 4×，稳态耗时 131.49/29.82=4.41×。
  - 128×128 f16 分块 vs 不分块 A/B（`docs/z8_nachunk128_f16.json`，`--attn-chunk-tokens 0`）：
    不分块建图 **296.351 s**（export 39.35 / bind 8.06）、f16 载入 52.64 s、预排版 9.97 s，
    首跑 490.6612 s（含载入/建图/预排版，纯 forward ≈131.7 s），cos **0.9999998824** /
    maxabs 0.0027361（ref 27.634 s）、kernel_calls **35873/run**、graphs 37，RSS 6600.3 MB、
    峰值 wset **8784.7** / private 19173.9 MB。对比分块：建图 **191.12 s（−105.2 s / −35.5%）**、
    稳态 forward 131.4902 s（≈持平）、kernel_calls +7.9%（+2830，分段 MatMul 节点）、
    graphs 33、峰值 wset +111.8 MB（+1.27%）、private +82.9 MB。结论：128×128 下分块显著降低
    torch.export 建图耗时并把单张 attention score/probs 张量从约 671 MB 压到 168 MB
    （10 头×4096² vs 10 头×1024×4096，f32），但该尺寸全进程峰值工作集由 f16 载入/导出残留主导，
    未观察到 OS 峰值下降（分块路径略高 1.3%）；数值 cos/maxabs 与不分块一致在噪声内。
  - **1080×1920 f16 分块验收（`docs/z8_large1080_f16.json`）**：latent `(1,4,135,240)`
    → 内部 padded `(1,4,240,136)`；f16 载入 49.83 s、80 块建图 271.616 s（export 47.51 s /
    bind 8.18 s）、预排版 10.96 s；单次 forward **753.2253 s**（约 12.6 min），输出
    `(1,4,135,240)`、**finite=True**；torch CPU 参考对拍（同样 chunk=1024，55.63 s）
    cos **0.9999998573** / maxabs **0.0044569**；kernel_calls **106287/run**、graphs 32；
    RSS 6477.9 MB（after 6915.2 MB），峰值 wset **8702.0 MB** / private 19524.8 MB；
    `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`。
    结论：32 GB 机器上零编译通用路径可在内存可控（峰值工作集 8.7 GB）下跑通 1080×1920 前向，
    耗时 753 s/步量级，适合作为大尺寸正确性/兜底路径，吞吐仍显著慢于 legacy NPU 预编译路径。
  - 插件 `zero_attn_chunk_tokens` 已接入并通过配置校验单测；不改变 legacy 默认路径。
- **Z8-3 回归、文档与提交推送（完成）**：
  - 专项 `tests/test_z6_zero_unet.py` + `tests/test_zero_runtime.py`：**62 passed / 22.31 s**
    （`artifacts/_pytest_z8_special.log` / `.exit`）。
  - 全量 `pytest tests -o addopts="" -q`：**966 passed / 1 skipped / 0 failed / 827.85 s，exit 0**
    （`artifacts/_pytest_all_z8.log` / `.exit`）；文档（本计划、`goal.md`、`roadmap.md`、`usage.md`、
    插件 README）与 D 盘插件副本同步后提交推送。

## 结果汇总

| 尺寸（latent） | 配置 | 建图+预排版 | forward | 对拍 cos / maxabs | kernel_calls/run | 峰值 wset / private | RSS |
|---|---|---|---|---|---|---|---|
| 64×64（padded 64×64，旧代码基线） | f16，无分块触发 | 313.2 s + 10.39 s | 29.8222 s（稳态） | 0.9999998525 / 0.0022502 | 14784 | 9082.1 / 18924.5 MB | 6475–6476 MB |
| 128×128（padded 128×128） | f16，chunk=0（不分块 A/B） | 296.35 s + 9.97 s | 约 131.7 s（首跑扣除载入/建图/预排版） | 0.9999998824 / 0.0027361 | 35873 | 8784.7 / 19173.9 MB | 6600.3 MB |
| 128×128（padded 128×128） | f16，chunk=1024（4 块） | 191.12 s + 10.88 s | 131.4902 s（稳态） | 0.9999998804 / 0.002862 | 38703 | 8896.5 / 19256.8 MB | 6498.8–6502.5 MB |
| 135×240（1080×1920，padded 240×136） | f16，chunk=1024（level1 8 块 / level2 2 块） | 271.62 s + 10.96 s | 753.2253 s（首跑） | 0.9999998573 / 0.0044569 | 106287 | 8702.0 / 19524.8 MB | 6477.9 MB |

## 预期风险与取舍

- torch.export 对静态切片/拼接的图规模：N 大时 query 分块会展开为多个 matmul/softmax 节点，
  export 时间与图节点数上升；实测 128 建图 191.1 s、1080p 建图 271.6 s（80 块总量，可接受），
  graphs 33/32 未失控。
- 1080×1920 即便内存可行，计算量仍按像素/attention 平方增长，单步 753 s；验收目标首先是
  「可执行、有限值、内存不爆、零编译」，真实耗时作为后续优化基线。
- 分块不得改变小尺寸默认行为：默认阈值下 N≤阈值走原单块路径，64×64 基线（N=1024 等于阈值）
  不触发分块，行为与 Z7 一致；Z8 专项测试全通过。
- A/B 取舍补充：分块收益是「限制 attention 单张量峰值 + 显著缩短大 N 建图时间」，不是 128×128
  全进程 wset 下降（由 f16 载入/导出工作集主导）；1080×1920 全量 attention 两份约 5.3 GB，
  分块后每块 score/probs 约 334 MB×2（10 头×1024×8160 f32），实测全进程峰值 wset 8.70 GB。
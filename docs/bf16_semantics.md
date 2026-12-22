# BF16 软件模拟口径（FP16 存储 + BF16 语义）

> 目标：用户侧权重常驻 FP16（约 5.1 GB），不常驻 FP32；计算/激活按 BF16 语义
> （8 位指数、7 位尾数 RNE 舍入）模拟，保留动态范围并测量软件开销。
> 不新增编译内核（manifest 保持 496），不加载 `npux.vcl` / `npux.backends.npu`。

## 1. 权重：FP16 存储 + BF16 舍入 + 动态范围兜底

- `npux/diffusion/zero_sdxl_unet.py::_weight_f16`（`weight_mode="bf16"`）：
  1. checkpoint 权重读入后 `base.float()`，如有 LoRA 先合并 `delta(...)`；
  2. `merged.to(torch.bfloat16)` 做 BF16 RNE 舍入；
  3. 若张量全部有限且 `max|x| <= 65504` 且没有 `0 < |x| < 2^-24`，转 `float16`
     存储（BF16 数值在 f16 可表示范围内无损保留，仍是 BF16 舍入值）；
  4. 超出 f16 上界（`>65504`）、会被 f16 下溢清零（`<2^-24`）或非有限时，保留
     **f32 数组承载**（数值仍是 BF16 舍入值），键记录在 `_bf16_f32_fallback`；
     预排版跳过这些张量直接走 f32 权重视图，**保留 BF16 8 位指数完整动态范围**，
     且只在极端张量上付出 f32 内存；SDXL checkpoint 1050 个权重实测
     `max_abs=2.34375`、`scaled_weights=0`、`f32_fallback=0`。
- 测试：`test_bf16_software_simulated_weights_round_to_bf16_then_f16`、
  `test_bf16_dynamic_range_fallback_keeps_f32_outside_f16_range`。
- `bench/z6_zero_unet_bench.py --mode bf16` 默认 `weight_storage=float16+f32_fallback`，
  JSON 记录 `bf16_f32_fallback_tensors`。

## 2. 激活：逐算子 BF16 舍入（可开关）

- `npux/zero_runtime.py`：
  - 新增 `_bf16_round_f32(arr)`：大块走 torch `to(bfloat16).to(float32)` 并行转换；
    无 torch/异常回退 numpy `uint32` RNE 位运算（有限值与 torch 逐位一致，NaN payload
    允许不同）；不修改输入，返回 f32 数组，不增加常驻显存。
  - `ZeroCompileRuntime.execute(..., bf16_round=None)`：为 True 时在 `_run_op`
    （含 conv_fold/conv_add/matmul_add/gn_silu/sub_exp 各融合分支）后对每个 f32
    输出应用 `_bf16_round_value`；默认/显式 False 走原零开销路径。
  - `ZeroCompiledGraph.run(..., bf16_round=None)` 透传；`ZeroSDXLUNet` 在
    `weight_mode="bf16"` 默认 `bf16_activation_rounding=True`，`_exec_plan` 入口先对
    x/temb/context 做 BF16 舍入，每个 chunk 调 `cg.run(..., bf16_round=True)`；
    可传 `bf16_activation_rounding=False` 或 CLI `--no-bf16-activation-rounding`
    只保留权重 BF16 舍入做 A/B。
- 测试：`test_bf16_activation_rounding_fastpath_and_numpy_fallback`（torch/numpy 回退
  逐位一致、逐算子输出 BF16 可表示、默认关闭零开销、输入不修改）。

## 3. 软件模拟效率实测

- 微基准（`artifacts/_bf16_emu_probe2.log`）：
  - torch `f32→bf16→f32` 80 MB：6.8 ms ≈ **11.4 GB/s**（输入口径，读写合计约 23 GB/s）；
  - `torch bf16_round_to_f16` 80 MB 6.5 ms vs `f32_to_f16` 2.6 ms（2.52×）；
  - numpy 位运算回退 80 MB 102 ms（约 0.8 GB/s，仅作无 torch 兜底）。
- 完整 128×128 SDXL UNet（`artifacts/_z13_bf16_bench128.json`，stage `Z13-BF16`，
  `--mode bf16`，Hyper-SDXL-8steps-lora@0.8，2 runs + reference）：
  - `run_times_s=[269.8358, 46.0647]`，build `65.1414` / prelayout `6.6137`，
    稳态纯前向 **46.0647 s** vs f16 同口径 Z13 稳态 39.4337 s（`--no-lora`）：
    **+6.631 s / +16.8%**（主要是逐算子激活 BF16 舍入，权重 BF16 舍入不改变运行期
    内核/形状）；
  - 一次性权重载入 **151.05 s**（1672 张量 CPU BF16 舍入 + LoRA 合并，不常驻 f32）；
  - cos **0.9999961601** / maxabs **0.015995**（reference 为同一 BF16 舍入权重下的
    torch f32 前向；误差来自 NPU f16 内核近似 + 逐算子 BF16 激活舍入累积），
    repeat_maxabs `0`，16409 calls/run，`compile_calls=0`，峰值 wset 11402.5 MB，
    `bf16_f32_fallback_tensors=[]`。
- 结论：FP16 存储 + 逐算子 BF16 语义在当前 CPU 上约 **11 GB/s 级别**转换，128×128
  UNet 稳态额外约 **6.6 s（+16.8%）**，计算开销可接受；1080×1920 的额外开销按张量
  体积近似线性放大，可按需选择 strict/weights-only 两档口径。常规性能基线仍走 f16
  零额外开销路径，BF16 口径用于画质/NPU vs GPU 对比。

## 4. 回归

- 专项：`tests/test_z6_zero_unet.py + tests/test_zero_runtime.py` **82 passed / 1 warning / 22.88 s**
  （`artifacts/_pytest_bf16_special.log`）。
- 全量：`pytest tests` **986 passed, 1 skipped, 199 warnings / 795.71 s（exit 0）**
  （`artifacts/_pytest_all_bf16.log`）。

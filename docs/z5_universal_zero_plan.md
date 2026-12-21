# Z5 阶段计划：零编译大模型绑定优化与整 UNet 分块验收

## 硬约束（每一条都不可绕过）
1. **任意**：任意 latent/整图尺寸、非规则分辨率继续走通用路径，不新增枚举分辨率桶替代通用回退。
2. **通用**：算子/融合/权重调度基于图结构而非模型名；权重热换后自动重建缓存，零编译不变。
3. **0 编译**：用户侧 `compile_calls == 0`，不加载 `npux.vcl` / `npux.backends.npu`；仅使用 `artifacts/zero_kernels` 预编译内核。

## 任务拆分
- **Z5-0 基线剖析**：量出真实 SDXL VAE Decoder / CLIP-L / CLIP-G 绑定阶段与首跑/稳态耗时，定位一次性开销。
- **Z5-1 绑定期权重预排版 + 执行计划缓存**：
  - `ZeroCompiledGraph` 绑定时对图常量权重做一次性 f32 缓存、Conv NHWC/OHWI 重排、Linear C 连续重排；
  - 把 `execute()` 中纯静态的融合/计划推导缓存到图对象（按 topology/weights 身份失效），重复 run 不再重新扫描 159/328/908 ops；
  - 任意权重、任意形状、未命中内核仍走原通用回退，compile_calls 保持 0。
- **Z5-2 全 SDXL UNet 分块懒加载首次零编译**：
  - 新增 `bench/z2_unet_whole_bench.py`，按 9 个 input block + middle 3 段 + 9 个 output block + out conv 分块懒加载真实 checkpoint；
  - 补齐上下采样（input_blocks.3/6、output_blocks.2/5）、skip 接线与全部 transformer 深度（2/10 层）；每块跑完即释放 runner/权重；
  - torch CPU 参考对拍 cos/maxabs，全部块 `compile_calls=0`、`vcl_loaded=false`，记录逐块/总耗时与峰值内存。
- **Z5-3 回归、文档与提交**：zero 测试 + 全量 pytest；更新 goal/roadmap/usage/Z5 报告；commit 并走红米通道 push。

## 验收口径
- zero_runtime 单测全过，全量 pytest 全过；
- Z5-1 实测首跑/稳态不退化，首跑有可量化下降；
- Z5-2 整 UNet 所有块零编译、数值 cos ≥ 0.99（目标 ≥ 0.999）、无降级/无 VCL 加载。

## Z5-0 基线剖析结论

| 模型 | export 构建 | 首跑 | 稳态 | 首跑额外开销定位 |
|---|---:|---:|---:|---|
| SDXL VAE Decoder（latent 16×16） | 4.30–6.41 s | 1.502 s | 0.665–0.686 s | 首次内核图加载、tiled conv/GroupNorm 缓冲初始化；无 Linear 重排项 |
| SDXL CLIP-L Text Encoder（77 token） | 2.29–5.13 s | 0.653 s | 0.264–0.283 s | `_linear_weight_c` **0.194 s**（72 份 `(N,K)` 权重 `transB` 后转 C 连续）、`_kernel_graph` 加载 0.060 s、`_ensure_runtime` 0.040 s |

- 关键发现：CLIP 图中 Gemm 权重以 `(N,K)` C 连续存储、`transB=1`，执行时才 `swapaxes` 成 `(K,N)` F 连续视图再整份拷贝为 C 连续；全部 72 份一次性重排应前移到绑定期。
- 数据：`artifacts/_z50_vae_baseline.json`、`artifacts/_z50_clip_baseline.json`、`artifacts/_z50_profile_clip.py/.log`。

## Z5-1 绑定期权重重排 + 静态执行计划缓存

实现（`npux/zero_runtime.py`）：
- `ZeroCompileRuntime.prewarm_graph(graph)`：遍历图常量权重做 `_weight_f32_cached` 预热；Gemm/MatMul 第二输入按 `transB` 后有效视图判断是否非常规 C 连续，提前调 `_linear_weight_c`；Conv 4D 权重在未命中静态原生桶 / Conv-BN 折叠 / 任意 H/W tiled 桶时提前 `_conv_weight_ohwi`。异常只记录到统计 `error`，不破坏绑定。返回 `weight_f32 / linear_c / conv_reorder / seconds / error`。
- `ZeroCompiledGraph.__init__` 绑定末尾自动执行预热，统计写入 `cg.prewarm` 与 `cg.meta["prewarm"]`；热换权重仍按底层数组身份弱引用失效重建。
- 执行计划缓存：`_plan_cache_key` 以 `runtime id + graph.ops 表身份 + 算子数 + weights 字典身份/数量 + 标量权重值 6 位小数签名` 为键，缓存 `execute()` 的 12 元组静态窥孔融合计划；`len(ops)>=2` 的图首跑构建、后续 run 直接命中。修复了初版 key 用 `list(graph.topo())` 临时列表 id 导致每次 run 都 miss 的问题（`test_bind_prewarm_linear_and_plan_cache_zero_compile` 对象身份断言捕获）。

实测（`bench/z5_bind_prewarm_bench.py` → `docs/z5_bind_prewarm_bench.json`，全部 `compile_calls=0`、`vcl_loaded=false`）：

| 模型 | 绑定期 compile | 预热统计 | 三跑（首跑 / 二跑 / 三跑） | bind+首跑 | 对比 Z5-0 基线 | 数值 |
|---|---:|---|---|---:|---|---|
| VAE Decoder latent16 | 0.0056 s | `weight_f32=144, linear_c=0, conv=0`（0.0006 s） | **1.4054** / 0.7022 / 0.6766 s | **1.411 s** | 首跑 1.502→1.405（−6.5%）；稳态持平 | cos 0.999995130、maxabs 0.0024705、201 calls/run |
| CLIP-L | 0.1658 s | `weight_f32=233, linear_c=72`（0.1619 s） | **0.3683** / 0.2595 / 0.2525 s | **0.5341 s** | 首跑 0.653→0.368（−43.6%）；bind+首跑 0.659→0.534（−19.0%）；稳态 0.264→0.253–0.260（计划缓存再省 2–4%） | cos 0.999998792、maxabs 0.0236368、654 calls/run |

## Z5-2 全 SDXL UNet 分块懒加载首次零编译

- 新增 `bench/z2_unet_whole_bench.py`：覆盖真实 SDXL 全部 `input_blocks 0..8`、`middle_block 0..2`、`output_blocks 0..8`、`out.0 norm + out.2 conv` 共 **80 块**；每块用 `safe_open` 仅读本块权重，构造对应模块 → torch CPU 参考 → 共享 `ZeroCompileBackend` 绑定预热 → `runner.run`；每块结束释放 runner/权重并回收工作集。
- 验收数据（`docs/z2_unet_whole_bench.json`，latent 16×16，`--runs 2`）：
  - 权重懒加载总量 **10,240,670,736 B**（80 块逐块释放），`weight_load_s` 累计 96.27 s（H 盘 safetensors 随机分块读取为最大耗时段）、`export_build_s` 累计 41.825 s、`bind_compile_s` 累计 8.32 s、首跑累计 **10.605 s**、稳态累计 **7.486 s/run**、总墙钟 **209.53 s**。
  - `compile_calls=0`、`vcl_loaded=false`、`compiler_backend_loaded=false`、80 块 `degraded=false`；`kernel_calls` 合计 **6795/run**（两轮共 13590），`graphs_loaded=36`、`load_seconds=0.1716`。
  - 端到端输出 `(1,4,16,16)`：`final_cos=0.9999978821`、`final_maxabs=0.007448`、`finite=True`；最差单块 `output_blocks.0.1.layers_8_10` cos **0.99998346** / maxabs 0.23943，全部块 cos ≥ 0.999983；重复运行一致性 `repeat_maxabs=0.0`。
  - 内存：逐块 `gc + SetProcessWorkingSetSize(-1,-1)` 后空闲 RSS 稳定在 **168–225 MB**，OS 峰值工作集 **1176.0 MB**（对照未 trim 的 spatial8 冒烟 10.6 GB）；私有提交高水位 12.91 GB 来自 torch.export 反复导出 80 块遗留的 Python/FakeTensor 元数据，诊断无存活真实大张量，插件实际场景每块只导出一次。
- 结构覆盖：9 个 skip 连接、input 3/6 下采样、output 2/5 上采样、transformer 深度 2/10 层（C=1280 为 20 头×64、C=640 为 10 头×64，context 2048）、ResBlock 通道不等时 1×1 skip_connection、时间嵌入 FiLM、输出头 GN+SiLU+Conv。

## Z5-3 回归与收口

- `tests/test_zero_runtime.py`：新增 `test_bind_prewarm_linear_and_plan_cache_zero_compile`（Gemm transB=1 → Relu），最终代码 **44 passed / 19.86 s**（`artifacts/_pytest_zero_z5_final.log`；修复前一次 44 passed / 19.92 s 见 `artifacts/_pytest_zero_z5.log`）。
- 全量 `pytest tests -o addopts="" -q`：**948 passed, 1 skipped, 0 failed / 808.31 s**（`artifacts/_pytest_all_z5.log`，exit 0；比 Z4-38 多 1 个新增用例，0 回归）。
- Z5 结论：绑定阶段一次性权重重排 + 静态执行计划缓存使真实 CLIP-L bind+首跑下降 19%、稳态再降 2–4%，VAE 首跑下降 6.5%；全 SDXL UNet 80 分块以零编译、无降级、cos 0.9999979 跑通，物理峰值工作集 1.18 GB。下一步可在插件侧把 UNet 分块零编译路径接入 SDXL 采样与整图验证，并继续压缩 conv/linear host 开销。

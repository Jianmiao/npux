# B 路线进展（2026-12-17）

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


## 任意权重硬判据（136×240，ConstIO 逐字节）

**24/24 段 PASS**（`original_diff=0 B, perturbed_vs_ref_diff=0 B`）：
conv_in, out, in1_res, in2_res, in3_down, in4_res, in5_res, in6_down, out6, out7, out8,
out4, out5, out3, in4_tr, in5_tr, in7_res, in8_res,
**out0, out1, out2, in7_tr, in8_tr, mid**。

大型六段最终验证：
- 扰动参考 ConstIO 编译链 11:20–11:33 全部完成（单段约 110–137 s，退出码 2 仅因当时旧 segmap 未规范化，`--save-ref` 已落盘）。
- watcher 自动执行 `fix_runs_rot.py --block 8 --ref-ci ... --write`（向量化版每段 52–64 s，
  amb=0/unfit=0，仅少量 outlier_blocks，每段 1–13 个）→ `verify_cached.py`：
  out0/out1/out2/in7_tr/in8_tr/mid 全部 `original_diff=0 B perturbed_vs_ref_diff=0 B`。

### 本次补齐的 5 段

- out3 / in4_tr / in5_tr：`fix_runs_rot.py --block 8 --ref-ci ... --write` + `verify_cached.py` 通过。
- in7_res / in8_res：
  - `probe_1d.py` 修正 metadata 记录扫描：原来只认 `flag==0xFFFFFF` 的 16B 记录，
    实际 Conv bias 记录 flag 随 tile/通道变化；改为扫描所有 `scale==1.0f` 的 16B 记录，
    记录布局 `{u32 u0, u32 flag, f32 1.0, f32 val}`。
  - in8_res 原误判为 slotvec 的 c1.bias/c2.bias 改判为 1280 条 BiasTable；in7_res c2.bias 同理。
  - probe repack 0 B → 写回 → 扰动参考验证通过。

## 大型六段（out0, out1, out2, mid, in7_tr, in8_tr）

- `fix_bias_struct.py` 泛化：
  - `find_records` 改为全 `scale==1.0` 扫描；
  - `bias_names` 纳入旧 `slotvec` 的 `.c1.bias/.c2.bias`。
- 六段 bias 结构已 `--write` 写回（`.pre_biasstruct.bak`），dry/write 均：
  `unmatched_runs=0 amb_identity=0 shift_amb=0 rejected=0`，原权重 repack diff=0 B。
  - 覆盖记录数：out0/out1=179200 runs=287；out2=192176 runs=445；
    mid=183040 runs=308；in7_tr/in8_tr=170240 runs=248。
- 剩余非 bias 参数静态检查：
  - 所有 slotvec 均为单调连续 stride-32 B 块：n1280=4×320、n2560=8×320、
    out2 res.n1 n1920=5×384；无异常断点。
  - phasevec 为 `blocks.*.ff.bias`，base/rho=640/block=32/step=1/period=20/stride=16。
- `fix_runs_rot.py` 已向量化重写：
  - 先把旧 segs 展开为 dense `int32` source→dst，按 200k block 分块向量化检测
    已满足 `dst=base+((off+r)%8)` 的干净块；
  - 只对 gap/错槽/部分覆盖的少量 bad blocks 调原 `fit_block`（含 `--ref-ci` 消歧）；
  - 直接由 dense dst 合并新 segs，避免大型参数上构造百万级 Python tuple 列表。
  - out3 回归：8.8 s，旧/新 segs 3150/3150、25200/25200、12600/12600 不变，exit=0。

## 扰动参考 ConstIO 编译链（进行中）

- 首轮后台任务在 out0/out1 触发 `NPUX_RSS_MB=16000` 主动退出（exit=97）；
  旧 `b136_chain.log` 的成功上限为：out0/out1/out2=17000、in7_tr/in8_tr=16000、mid=18000。
- 已按逐段上限重启顺序编译：out0(17000) → out1(17000) → out2(17000)
  → in7_tr(16000) → in8_tr(16000) → mid(18000)。
  - 汇总日志：`artifacts/layout/_large_weq_ref_summary2.log`
  - 单段日志：`artifacts/layout/_weq_<seg>_keep.log`
  - 参考产物：`artifacts/layout/_weq_<seg>_ref.ci`
- 已挂后台 watcher：待编译链 `done` 后自动对六段依次执行
  `fix_runs_rot.py --block 8 --ref-ci ... --write --debug` →
  `verify_cached.py`，日志 `artifacts/layout/_large_post_summary.log`。

## 待办

1. 若 verify_cached 仍有差异，按差异槽位归属继续修 SlotVec/PhaseVec 或 Runs。
2. 24/24 段满足任意权重硬判据后，进入 B4：模板常驻 + 常数区重写 + 零编译 1080×1920。

## B4 首次整条 UNet 模板零编译（完成）

脚本 `bench/unet_tpl_136.py`：
- prep：torch 整图生成 latent 136×240（1080×1920 补边）随机输入与参考输出，
  落盘 `artifacts/layout/_unet136_ref.npz`；
- run：逐段从 checkpoint 读该段权重（f16）→ `repack_constio` 重写模板 ConstIO
  → `patch_section` → `zero.Runtime.load`，不调用 `vcl.Compiler`。

实测：
- 24 段模板重写 + 加载：**79.3 s**（模板 blob 合计 5.3 GB，加载后 24 段常驻）；
- 整条 UNet 一次前向：**20.3–23.9 s**（与历史直接编译 NPU 基线 26–28 s 同量级）；
- 输出 130,560 值：对 torch(f32 权重，checkpoint 本身为 f16 位型) 参考
  `cos=0.9998835, relL2=1.579e-2, max|d|=0.1128`。
- 单段任意权重 ConstIO 已 24/24 逐字节一致，因此该残差是运行时 f16 计算误差累积，
  不是布局错误；下一步接采样器出图与 NPU+GPU 并行。
## B4 接 ComfyUI 采样器：1080×1920 出图（完成，图已对拍）

在 `bench/npu_sample_tpl.py` 用 `240x136_tpl` 不存在时的转置复用路径
（`136x240_tpl` + 输入/输出转置 + 3×3 卷积核空间转置）跑 10 步 euler_ancestral：
- 基线参数：Hyper-SDXL-8steps-lora@0.8 + tsukifox_v3_step1200@0.8，CFG 1.8，
  10 步 euler_ancestral/normal，1080×1920，seed 20261214，latent 240×135。
- 实测：24 段带 LoRA 重打包加载 **250.6 s**（零 VCL 编译）；10 步采样 **228.3 s**
  （20 次 UNet 前向，首步 31.1s，之后每步约 21.8s：epsp 10.9s + epsn 10.9s）。
- 与 ComfyUI `final` latent：RMS 3.17e+00、max|d| 30.1（f16 模板数值误差在
  10 步祖先采样中被放大；输入 eps 本身与基线 max 级差约 1–2%，模型/采样路径一致）。
- 解码后与单 GPU 基线图 **PSNR 21.63 dB、像素 MAE 10.62**，肉眼同构图同角色
  （白发狐耳、白裙、黄昏天台城市天际线），无结构崩坏/色块；产物：
  `artifacts/npu_sample_tpl.png`（NPU）、`artifacts/npu_sample_tpl_ref.png`（基线）。

本轮修掉的三个实锤：
1. **采样归一化**：ComfyUI 记录给 UNet 的 `xs` 是 `x/sqrt(sigma^2+1)`（EPS，
   sigma_data=1），不是 sampler 的 x；KSampler 最终 `final` 是 `x/0.13025`（SDXL VAE
   空间）。`npu_sample_tpl.py` 已改为在 `x_sampler` 上做 ancestral 更新，比较前再归一化。
2. **条件批顺序**：ComfyUI `calc_cond_batch` 的 batch 顺序是 `[uncond, cond]`；
   轨迹原先把 `ctxs[0][:1]` 当正条件，导致 NPU 跑成负向 CFG（出图成了带 watermark/text
   的线稿页）。`comfy_sample_trace.py` 已修正并重导标签，`_sample_trace_lora.b64` 已交换
   `ctx_pos/ctx_neg`、`y_pos/y_neg`（旧轨迹备份 `_sample_trace_lora_wrongorder.b64`）。
3. **VAE post_quant_conv 缺失**：`npux/diffusion/vae.py` 的 `VaeDecoder` 未加载/未执行
   checkpoint 的 `first_stage_model.post_quant_conv.*`，之前直接解码出彩色棋盘格；已补上
   1×1 `post_quant_conv`，参考图恢复为正常月狐娘。

剩余精度项：`in4_tr` 转置单段相对误差约 4.4%（torch 同输入转置对称性 max 2.4e-6，
说明是 NPU f16 计算误差而非转置语义）；下一步做注意力精度收口（softmax 算后除 IR pass）
并进入 NPU+GPU 并行采样（#93）。

## 2026-12-17 下午：NPU+GPU 并行采样首次 >1x（run19）
- 关键修复：`tpl_runtime.load` 在扫描完 checkpoint/LoRA 后立刻关闭 `safe_open` 的 6.5GB mmap，再逐段加载/warm+free，服务端加载峰值从 ~20GB 降到 ~13.5GB；`zero.Graph.close` 显式清 `_blob_buf`，懒加载复用不再累积内存；客户端 warmup 后 `torch.xpu.empty_cache()`。
- 内存约束实测：服务端全 24 段常驻 (~12.5GB) + 客户端 XPU 权重 (~5.2GB) 超过 iGPU/共享内存可用上限（客户端加载报 UR_OUT_OF_DEVICE_MEMORY）。可行配置为常驻 20 段 + 懒加载 `in4_tr,in5_tr,out4,out5`（`NPUX_RELOAD_SEGS=in4_tr,in5_tr,out4,out5`），服务端稳态私有 ~7–8.9GB，客户端 ~9.8GB，全程稳定 10 步无 DEVICE_LOST。
- run19 结果：并行采样 10 步 167.06s（逐步 19.35/18.94/16.52/16.05/15.98/15.95/15.93/15.85/16.02/15.95s），相对单 GPU 191s 基线 **speedup 1.14x**；VAE 解码 3.4s，出图 `artifacts/npu_gpu_parallel_sample.png`（1080×1920）。latent vs 单 GPU RMS 3.356/max 27.69；PNG MAE 12.12 / PSNR 21.02dB（与 run6 完全一致，说明客户端合并 LoRA 后负向分支数值一致），肉眼无结构崩坏/色块。
- 数据：`artifacts/layout/_parallel_server_run19.log`、`_npu_server.log`、`_monitor_run19.log`。

## 2026-12-17 傍晚：并行采样变慢根因定位（run21/22 之后）
- 现象复盘：4 段懒加载方案在 run19 采样约 16s/步（总 167.06s, 1.14x），之后 run21/22 稳定约 22s/步；逐段日志显示常驻段耗时不变（in7_tr 0.86s、mid/out0/out1 0.93s 等），只有每次重建的懒加载段从约 1.3-1.7s 变成 2.6-3.5s。
- 对照实验：
  - 单独起 NPU 服务端（无 GPU 客户端）跑 trace 步：4 段懒加载 1.21-1.56s、单步 14.5-14.8s，说明代码路径本身未退化。
  - 加 4/6/8GB 占位进程压低空闲物理内存（模拟并行客户端占用）重复测：空闲 ~9.6GB→14.8s/步；~7.5GB→18.0s/步；~5.6GB→22.1s/步；~3.6GB→21.5s/步。确认懒加载变慢由低空闲物理内存下重建 graph 时驱动分配/提交内部内存触发，不是 GPU 计算争用（GPU 同步实测负向分支仅 7.5s，且 out4/out5 在 GPU 完成后仍慢）。
  - ComfyUI 客户端侧实测：import 后私有约 1.8GB；加载模型+RSS≈6GB（XPU weights 5.24GB）；合并 LoRA 后私有 8.99GB；清 parent 链后 8.2GB；XPU tensor 共 5.14GB、CPU tensor 清零。EmptyWorkingSet 只能再挤掉约 0.5GB 物理内存（XPU 5.2GB 不可回收）。
- 尝试过的缓解：
  - 3 段懒加载（run20）仍会在加载第 3 段时被内存压穿 DEVICE_LOST；
  - 5 段懒加载（加 out3，空出约 1.5GB）配合每步 EmptyWorkingSet：前两步 22.6/18.9s，之后稳定约 17.4-17.9s，10 步 185.0s（1.03x），仍慢于 run19；
  - 预建/预跑懒加载段（NPUX_PREWARM_LAZY=1）反而让前几步更慢，已关闭（默认0）；
  - 4 段懒加载 + 每步 trim：前 3 步 20.6/19.4/18.7s，仍受当前系统内存状态影响。
- 结论：run19（167.06s, 1.14x, PNG MAE12.12/PSNR21.02dB）仍是当前最佳验收数据；瓶颈是 32GB 机器上 ComfyUI XPU 客户端 + 20 段常驻 NPU 模板叠加后，懒加载段每次重建需要重新提交驱动内存。进一步压缩耗时需走“减少常驻段内存占用/让懒加载段不重建 graph/把部分段挪到 GPU”的路线。当前服务端默认仍保留 4 段懒加载配置（in4_tr,in5_tr,out4,out5），新增 trims 与预热开关均可用环境变量关闭。

## 2026-12-17 晚：滚动流式运行时（RollingUNetRuntime）落地与 run21
- 需求来源：质疑 24 段独立 graph + 20 段常驻约 9GB，希望改成「翻译/排序器」实时把原始权重送 NPU。先做了三项边界探针：
  1. **ConstIO 原位更新探针**（`bench/probe_inplace_constio.py`，in1_res/tpl_lora08_T，权重扰动 w*0.875+0.00390625）：GraphInitialize 后直接改 `_blob_buf` 再跑，输出与原图完全一致（max|Δ|=0）；再次 initialize 仍无效；只有 `zero.Graph(..., init=False)` 在 initialize 前改 `_blob_buf` 才生效（与新建 patched blob 完全一致）。结论：驱动在 GraphInitialize 时固化权重，已初始化 graph 不能原位换权，只能销毁重建。
  2. **滚动双缓冲可行性**（`bench/probe_overlap_init.py out4 out2`）：提交当前段执行后立刻创建+初始化下一段 graph，B load 0.902s 完全盖住 A 执行，总 0.907s vs 串行 1.674s，证明驱动层并发可行。
  3. **原始 checkpoint 实时翻译耗时**（`bench/bench_stream_translate.py` / `prof_stream_translate.py`）：in1_res 71ms、out6 107ms，但 out2 build+extract+repack 3.65s，其中 repack 1.63s 的 96.6% 在 `apply_runs`/numpy 重排。当前原始权重实时翻译每段大段 1.6~2.1s，暂时追不上 NPU 执行（~1s），先以缓存 blob 做滚动验证架构。
- 发现并修复一个隐性内存泄漏：`zero.Graph.__init__` 用 `ctypes.cast(self._blob_buf, c_void_p)` 会让 ctypes 在 buffer 上挂 `_objects={ptr:self}` 自引用环，几十~几百 MB 的 blob 缓冲必须等循环 GC 才释放；改为 `ctypes.addressof(self._blob_buf)` 后 graph.close 立即释放。另新增 `Runtime.load_file()` 直接从文件读入 ctypes 缓冲再建图，避免 bytes+buffer 双份峰值。
- 新模块 `npux/diffusion/roll_runtime.py`：`RollingUNetRuntime`，scan 后不加载任何图；`keep_names`（默认 `in7_tr,in8_tr`）启动预热后常驻；其余段每步用前 `load_file` 建图+执行+close，`_Prefetch` 后台线程在**当前段执行期间**加载下一段（`prefetch_depth=1`），close 可异步与下一段执行重叠；`bench/npu_branch_server.py` 新增 `NPUX_ROLLING=1`、`NPUX_KEEP_SEGS`、`NPUX_PREFETCH_DEPTH` 开关（旧路径默认不变）。
- 单 forward 实测（trace step0，`bench/bench_roll_forward.py`；对照：默认 20 段常驻 13.43s / peak RSS 12689MB / private 6.96GB；注意该对照脚本已用滚动预取+async close 隐藏 4 段懒加载）：
  | 配置 | 稳态 forward | peak RSS | 说明 |
  |---|---|---|---|
  | 全部 22+2 滚动（keep=in7_tr,in8_tr） | 16.0~16.2s | 6422MB | 交付默认，相对常驻省 ~6.3GB peak RSS |
  | 全 24 段滚动（keep 空） | 20.0s | 4785MB | 最省内存，但比单 GPU 基线慢，不采用 |
  | keep=in8_tr | 17.9s | 5594MB | 单保留 |
  | keep=in7_tr,in8_tr,mid,out0 | 16.0s | 7722MB | 多保留收益趋零，不采用 |
  | 全 24 段常驻（参考） | ~12.8s | ~12.5GB | 原形态 |
  保留 in7_tr,in8_tr 收益最高：既去掉两段每步首次建图的冷启动开销，也提供长执行窗口隐藏后续 mid/out 大段 load。
- **run21（NPU+GPU 全流程验收）**：`NPUX_ROLLING=1 NPUX_KEEP_SEGS=in7_tr,in8_tr` 跑 `bench/npu_gpu_parallel_server.py` 10 步采样：10 步逐步 22.18/17.81/17.29/17.15/17.31/17.39/17.29/17.17/17.16/17.32s，采样总 179.61s，相对单 GPU 191s 基线 **speedup 1.06x**；VAE 解码 5.0s，输出 1080×1920。latent vs 单 GPU RMS 3.3560 / max 27.691；PNG MAE 12.12 / PSNR 21.02dB，与 run19 数值完全一致；stdout 中 npu_epsmax 序列 4.957/4.594/4.473/4.523/4.254/4.371/4.496/4.191/4.168/3.176 与旧服务端完全一致，证明滚动路径数值等价。产物：`artifacts/npu_gpu_parallel_sample_rolling_run21.png`、`artifacts/layout/_npu_gpu_parallel_latent_rolling_run21.npy`、日志 `artifacts/layout/_parallel_rolling_run21.log`、`_npu_server.log`；run19 产物已备份 `*_run19.png/.npy/_npu_server_run19.log`。
- 注：run21 首步 22.18s 是冷启动（首次加载 keep/流式段与驱动缓存），之后稳定 17.2~17.4s；比 run19 的 15.9s 每步多 ~1.4s，但服务端峰值常驻内存从 ~12.7GB 降到 ~6.4GB，给 32GB 机器上的 XPU 客户端留出更多空闲物理内存，后续可继续通过优化 `apply_runs` 原始权重实时翻译 / 减少首次建图冷开销追回 1.4s。

## 2026-12-17 深夜：apply_runs 重打包向量化修正 + 实时翻译器原型实测
- **修正一个被旧性能对比掩盖的正确性 bug**：此前向量化 `apply_runs` 把 8 元素块按 `np.repeat(c//8, nb)` 散播，导致同一个 run 的连续块全部写到同一个目标块、后写覆盖前写；用 out2 对拍旧 Python 循环发现 452MB 字节不一致。修正为按每个 run 的目标块区间连续展开：`dst_idx = np.repeat(c//8 - cum, nb) + arange(total)`，源区间若按顺序完整连续（全部 698 个 flat + 18 个 hwoc + 15 个 ohowc runs 参数均满足）则直接 `dst_b[dst_idx] = src_b[:total]`。out2 全部 220 参数重打包与逐 run Python 循环 **逐字节相等（diff=0）**。
- `layout.Runs.segs` 改为直接存 int64 ndarray（`to_dict` 输出 list），避免每次 pack 把 300 万条 list-of-lists 重新转 numpy（单段省 ~0.45s）。out2 重打包 1.63s（旧 list 循环）→1.33~1.40s；tr.proj 单参数 0.069s→0.023s；全部 52 项 pytest 通过。
- **实时翻译路径落地**：`RollingUNetRuntime(..., realtime=True)` 不读缓存 `.blob`，每段现场 `SC.build(checkpoint+LoRA) → 转置 3x3 → SegMap.from_json → repack_constio → patch_section → Runtime.load`。新基准 `bench/bench_roll_rt.py --realtime --keep in7_tr,in8_tr --steps 1`：
  - keep 两段预热各 **35.45s / 35.94s**；单步 forward **129.32s**，4.746 eps_absmax 与缓存滚动一致（数值正确），peak RSS 13247MB。
  - 分段计时 in7_tr：`scan+lora index 0.04s | SC.build(含 LoRA) 27.34s | tpl 0.71s | segmap JSON 2.80s | repack 1.14s | patch 0.50s | load graph 0.51s`。瓶颈是 LoRA delta 的 CPU `u2@d2`（2 个 LoRA × 20 个 transformer block），不是翻译/重排本身；无 LoRA 的原始 in7_tr `SC.build+repack` 仅 2.39s（build1.17+repack1.22）。
  - 对照缓存 blob 滚动：keep in7_tr,in8_tr 启动 3.76s，单步 17.22s，peak 6449MB（与既有实测一致）。
- 结论：实时翻译原型已跑通且数值等价，但当前 CPU LoRA 合并使每步达到百秒级（129s）且峰值 13.2GB，不适合作为默认路径；`realtime` 默认 False。下一步若要真正落地用户设想的「原始权重实时翻译流」，必须先离线把 LoRA 预融合成单份 checkpoint（或缓存融合权重），再优化逐段 builder（去掉整模块 torch 构建）才有机会把单段压到 ~1s 内；否则当前滚动缓存 blob 仍是 17.2s/步 ~6.4GB 的最优折中。

## 2026-12-18 凌晨：快速原始权重翻译器（跳过模块构建）+ SegMap pickle 紧凑缓存
- 新增 `npux/diffusion/raw_translate.py`：`param_to_ckpt_key` 把 SegMap 的模块参数名直接映射到 checkpoint 键（覆盖 conv_in/down/res/tr/mid/up/out 全部 1672 个条目，0 缺失），`fast_repack_constio` 直接从 safetensors `get_tensor` → f16 → 3x3 空间转置 → 各条目 `pack`，不构造 PyTorch 模块、不持 P 字典。
- 正确性：in1_res/out/mid/in7_tr/out2 与 `SC.build+repack_constio` 输出 **逐字节相等（equal=True）**；in7_tr `build+extract` 1.39s 被省掉，repack 1.38s→1.27s；out2 fast repack1.72s；mid fast1.67s。
- `SegMap.from_json` 增加同名 `.pkl` 紧凑缓存（mtime 校验，to_json 同步刷新；174MB JSON 2.92s → 74MB pickle 0.04s，加载后 RSS 更低）。已为全部24段生成 `*_segmap_136x240.json.pkl`，之后自动命中。out2 单段快路径耗时分解：segmap 0.04s / tpl read 0.30s / getsec 0.15s / fast_repack 1.72s / patch 0.58s / zero load 0.53s。
- 实时翻译快路径（`RollingUNetRuntime(realtime=True, fast=True)`，暂不支持在线 LoRA，需 no-lora）实测：
  - 无 pkl 缓存：keep in7_tr/in8_tr 预热 7.38/6.78s，单步 40.04s，peak 9659MB；
  - 有 pkl 缓存：预热 4.99/4.84s，单步 **28.91s**，eps_absmax **4.797** 与无 pkl 完全一致，peak 9315MB。
  - 对照缓存 blob 滚动 keep in7_tr,in8_tr：预热2.1/1.6s，单步17.22s，peak6449MB；prefetch_depth=2 反而19.68s/17.89s、peak8083MB，不采用；保留12个小段也变慢18.19s/peak8290MB，不采用。
- 结论：即使去掉 LoRA 合并（预热 checkpoint）并干掉模块构建、SegMap改pickle，原始权重每步实时翻译仍需28.9s且峰值9.3GB，慢于缓存 blob 滚动17.2s/6.4GB；瓶颈转到 fast_repack ~1.2~1.7s/大段 + 模板blob拷贝/patch/load ~1.4s/段。per-step 全量实时翻译当前不具备速度/内存优势，缓存 blob 滚动仍是默认最优折中；实时翻译器适合作为「换权重/换LoRA时一次性生成缓存」的工具路径。

## XPU/NPU 共享原始权重探针（可行性边界）
- `probe/xpu_npu_alloc.cpp` + `probe/xpu_shared_alloc_test.py`：用 PyTorch XPU 自定义 allocator 尝试把 XPU 内存分配导向 NPU `zeMemAllocHost`。
- 结果：先手动触发 `npu_alloc` 可正常创建 NPU context 并拿到指针；但 XPU kernel 首次使用该内存即报 `UR_RESULT_ERROR_OUT_OF_RESOURCES` / `UR_RESULT_ERROR_DEVICE_LOST`。
- 结论：S0-2 的 PASS 仅限 Level Zero copy engine 的跨驱动 DMA 拷贝；GPU compute kernel 不能直接吃 NPU 分配的 host 内存，PyTorch XPU 也没有导入外部指针的可用路径。共享原始权重需走“DRAM 一份原始池 + GPU 分块 staging 到 XPU scratch”，不能做同一指针零拷贝。

## 实时翻译稳态对照与热路径优化（2026-12-17 续）
- 多步稳态（fast realtime 无 LoRA，keep=in7_tr,in8_tr，prefetch=1）：
  - 优化前：step0 30.97s / step1 25.78s / step2 25.30s，peak 9470MB。只比首次少 5.6s（冷盘/页缓存影响）；热态仍比缓存滚动 17.2s 慢 8s+，证明确实是翻译 CPU 成本主导。
- 优化 1（原地 bytearray + Graph 零拷贝）：
  - `raw_translate.fast_repack_constio_into` 写入单块 bytearray，`Runtime.load_buffer()` 用 `from_buffer` 零拷贝接管；去掉 `get_section/patch_section/Graph.from_buffer_copy` 多份 5GB 级拷贝。
  - 多步：step0 20.02s / step1 20.18s / step2 20.07s，peak 6473MB；eps_absmax 4.797/4.562/4.559 原值一致。
- 优化 2（native OpenMP runs scatter）：
  - `native/fastpack.cpp` → `npux/diffusion/_fastpack.dll`；`apply_runs` 源连续快速路径走 C+OpenMP+SSE 16B 搬运，单参数 29.5MB 0.043s→0.012s（约 3.6×，逐元素相等校验通过）。
  - 两段 24 段翻译总 repack 11.45s→6.58s；多步：18.69/18.69/18.62s，peak 6445MB，eps 仍一致。
- 结论：DRAM 热态实时翻译 18.65s/步、peak 6.44GB，已接近缓存 blob 滚动（17.2s/6.45GB），差距约 1.4s；不再需要 SSD 翻译 blob 缓存，但模板 `.blob` 仍每步从磁盘/page cache 读 5.2GB（约 2.6s）。
- 模板零化试验：把 ConstIO 先清零再 fast_repack → eps_absmax=0.000（失败），说明模板 ConstIO 还有 ~0.6% 未被 SegMap 覆盖的元数据/残量必须保留；后续若要省模板读盘需离线生成稀疏 skeleton（约 0.4GB 内存），不能直接清零。

## 稀疏 skeleton 缓存 + fast 实时翻译接入在线 LoRA（2026-12-17 再续）

- 稀疏 skeleton：对每段模板做两次 fast_repack（目标分别 0x00 / 0xFF）求 written 字节集；模板 ConstIO 中未被覆写的残量仅约 0.58% 字节。离线生成 `artifacts/blobs/136x240_skeleton`：header/tail 用 zlib(1) 压缩、残量非零字节存 (uint32 idx, uint8 val) npz。24 段磁盘占用 93.4MB（原模板 5577.8MB）；运行时 `bytearray(blob_size)` + 解压 header/tail + fancy-index 填残量重建骨架，再走 fast_repack。out2 校验：骨架+fast_repack 与完整模板+fast_repack 逐字节相等。
- 无 LoRA fast realtime + skeleton（keep=in7_tr,in8_tr）3 步 18.27 / 18.14 / 18.21s，peak 6454MB，eps_absmax 4.797 / 4.562 / 4.559；较无 skeleton（18.65s/6445MB）约省 0.5s（skeleton 重建 24 段约 2.2s CPU，与执行重叠；读盘成本原先大部分被 page cache 掩盖）。
- 在线 LoRA 接入 fast 实时翻译：`fast_repack_constio_into(..., lora=..., prefix=SC.PREFIX)` 在打包前按原口径把 `(base.float()+lora.delta).to(f16)` 合并；修正 `LoraSet.delta` 的 CPU bf16/f16 matmul 极慢路径（torch bf16 10240×1280 rank32 单次 0.82s → 转 f32 GEMM 再舍入回原 dtype 保留口径）。全模型 788 个 LoRA 权重 delta 总耗时约 7s（14 线程 7.43s / 8 线程 6.79s）。
- fast LoRA 实时翻译 + skeleton（2 LoRA@0.8，不读预生成 lora blob）2 步 25.66 / 25.29s，peak 7597MB，eps_absmax 4.742 / 4.547；对比此前在线 LoRA 慢路径 129.32s/13247MB 提速 5.1×、峰值降 5.6GB。当前与缓存 blob 滚动 17.2s/6.45GB 差距约 8s（主要是每步 7s LoRA delta GEMM）。

## 实时翻译 fast + skeleton 全链路并行采样验证（2026-12-17 续三）

- `bench/npu_branch_server.py` 滚动分支接入 `NPUX_REALTIME=1 NPUX_FAST=1 NPUX_SKELETON=1`：侧车不再读预生成的 LoRA 翻译 blob，每步从原始 checkpoint + 在线 LoRA delta + 稀疏 skeleton 实时翻译后建图。
- 尝试把 LoRA delta 改成 8 worker ThreadPool（每 worker 1 线程）证伪：独立测全模型 delta 6.45→4.28s，但流水线里与 NPU 主线程争抢导致单步 25.3→27.8s、峰值 7.6→8.2GB，已回滚；当前保留单线程顺序调用 torch 默认线程池。
- 端到端 `bench/npu_gpu_parallel_server.py`（ComfyUI XPU 负向分支 + NPU 实时翻译正向分支）10 步：总 265.2s（每步 25.6–27.5s，较缓存 blob 滚动 run21 179.6s 慢），latent vs 单 GPU 基线 RMS 3.3578 / max 29.598（run21 3.3560 / 27.691），PNG MAE 12.13 / PSNR 21.02dB（run21 12.12 / 21.02dB），数值与缓存路径一致。产物 `artifacts/npu_gpu_parallel_sample_rt_fast10.png`、`artifacts/layout/_npu_gpu_parallel_latent_rt_fast10.npy`、日志 `_parallel_rt_fast10.log`。
- 误跑旧单进程 `npu_gpu_parallel_sample.py` 时全 24 段常驻+GPU 同时加载再次触发 DEVICE_LOST，确认必须走 sidecar 滚动路径。

## 2026-12-18 凌晨：方案 2 —— 动态权重 ONNX graph input + 共享 DRAM 池零拷贝绑定（DynamicUNetRuntime）

- **思路落地**：24 段 UNet 不再把权重烘焙进 blob，而是把全部 Conv/Linear 权重作为 ONNX graph input，FP16 精度一次编译成无权重动态 blob（`artifacts/blobs/136x240_dyn/`：24 段 blob 总 477.04MB、共享权重池 5120.34MB、256B 对齐）；运行期一块 `zeMemAllocHost` DRAM 池装原始标准布局权重，`zeGraphSetArgumentValue` 把每个权重输入直接绑定到池内偏移（零拷贝），激活仍正常 feed。离线编译 `bench/build_dyn_unet.py --workers 4` 全程 373.7s。
- **关键修复/实现**：
  - `ir_export._emit_conv` 支持权重为 graph input（含动态 bias 的 Reshape+Add）；f32 模块导出 ONNX（`do_constant_folding=False` 保留 checkpoint 原名/原形），IR 侧转 `weight_dtype=float16`，避免 f16 直接导出 253s/段。
  - `DynamicUNetRuntime` 增加与 `TemplateUNetRuntime(transpose=True)` 同口径的 3x3 卷积核空间转置（输入 H/W 互换）；修正前 step0 vs 缓存模板 cos≈0.99986，修正后 **cos=0.99999994、max_abs=0.00390625、mean_abs=1.78e-4**，与缓存静态路径基本一致。
  - 填池从 `SC.build` 整模块构建改为 **直接 checkpoint 键映射 + 按参读取**（`_ckpt_param_key`）：无 LoRA 填池 16.1→**3.1s**，双 LoRA 24.9→**12.7~15.3s**；init 总 33.1→**14.6~19.5s**；不再构造 5GB 级 PyTorch 临时权重。
  - 5 个 68×120 自注意力段（`in4_tr,in5_tr,out3,out4,out5`）每张图在驱动里各占约 **1.45GB workspace**；全部常驻时 init RSS≈13.7GB、peak≈18.4GB、step 后≈16.5GB。改为默认 **用完即 close、下次 call 现建图**（每次重载约 0.38s open+0.29s close+首跑冷启动），常驻 19 段 + 5 段懒加载：solo init RSS **6.38GB**、peak **11.03GB**、step 后 9.18GB；并行 sidecar 稳态 RSS **9.15GB**、系统空闲约 **7.4GB**。
- **单步性能（solo，双 LoRA@0.8）**：
  - 全常驻 keep-heavy：step0 16.58s / step1 **13.84s**（peak 18.4GB）；
  - 5 段懒加载（交付默认）：step0 **18.74s**，输出与缓存模板一致；缓存静态模板同输入 step0 17.57s；
  - 懒加载重图成本拆解：`open≈0.38s + close≈0.29s`，加上新图首跑冷启动，实际每段约 +0.8~0.9s/步。
- **接入主并行链路**：`bench/npu_branch_server.py` 支持 `NPUX_RUNTIME=dyn`（sidecar 进程），`bench/npu_gpu_parallel_server.py` 直接读取；用 `NPUX_DYN_KEEP=seg1,seg2` 可保留少量重图（32GB 与 XPU 客户端并行时保留 1~2 个仍会 `zeCommandQueueCreate 0x70000002`，**默认不要设置**）。
- **端到端 run（动态权重并行采样，10 步，双 LoRA@0.8）**：
  - 命令：`NPUX_RUNTIME=dyn` 跑 `bench/npu_gpu_parallel_server.py --steps 10`；
  - 每步 NPU：24.0 / 22.9 / 19.9 / 18.1 / 18.2 / 18.0 / 18.2 / 18.2 / 18.2 / 18.4s，采样总 **195.1s**（单 GPU 基线 191s，0.98×；旧缓存滚动 run21 179.6s/1.06×）；GPU 负向分支与 NPU 正向并发，VAE 解码 5.0s 输出 1920×1080；
  - 数值：动态 10 步 latent vs 旧缓存滚动 run21 latent RMS 1.025 / cos 0.9836（Euler ancestral 对微小数值差敏感，单步 cos=0.99999994）；PNG vs rolling run21 **PSNR 32.53dB / MAE 2.20**，明显优于旧静态跨路径的 21.02dB；vs 单 GPU final latent RMS 3.3563（与 run21 3.3560 同量级）。
  - 产物：`artifacts/npu_gpu_parallel_sample_dyn10.png`、`artifacts/layout/_npu_gpu_parallel_latent_dyn10.npy`、日志 `artifacts/layout/_parallel_dyn_run5_final.log`。
  - 干净端到端复跑（22:28 启动，零重图常驻）采样 **197.8s**，VAE 3.8s，共 1920×1080 PNG 2.49MB；latent 与 notrim run 逐元素一致（maxabs=0），PNG vs single-GPU MAE 12.23 / PSNR 20.97dB（与 run21 同量级），日志与产物均落盘。
- **结论**：方案 2 已从探针打通到整条 SDXL UNet + NPU/GPU 并行采样/成图：无需每步翻译/重打包 5GB 级 blob，也无需在磁盘保留 5.5GB 静态模板；权重集合完全由 DRAM 共享池承载，可在线换 LoRA 只需重填池（LoRA merge + 填池约 12~15s 一次性）。当前代价是动态图执行比静态 ConstIO 略慢（attention≈1.2×、mid≈1.4×）以及 5 个重工作区图需懒加载重图（约 +4.4s/步）；下一步可做：同拓扑图复用/重绑定缓冲、把懒加载段建图与 NPU 执行重叠预取、或让 GPU 侧从该 DRAM 池分块 staging，进一步追回耗时并真正实现 GPU/NPU 共享原始权重。

## 2026-12-18 凌晨续：动态运行时速度快优化（共享拓扑组 + 预取 + 延迟 close + out4+out5 合图）

- **同拓扑共享组**：`in4_tr` 与 `in5_tr` 权重名/形状/输入签名完全相同，原始 blob 归一化内嵌段名后逐字节一致（仅偏移 5266 一处段名 1 字节差异）。`_setup_shared_groups` 将二者合并为 1 条已初始化图 + 41.7MB scratch 权重区：每次调用前把池内对应权重 memcpy 进 scratch，复用同一张图，省掉一份 1.45GB workspace 重建。输出与原实现逐元素一致（maxabs=0）。
- **重段后台预取**：轻段执行时向后看 `NPUX_DYN_PREFETCH_AHEAD`（默认2）段，后台线程 `npupf-<seg>` 调 `_open_graph()`，把重图打开与当前段 NPU 执行重叠；`in4_tr` 与 `out3` 的 open 已被隐藏。
- **重图延迟 close**：重段后面紧接轻段时，将 `net.close()` 放到下一段 `call()` 开头由 `npupf-close` 后台线程执行，与当前段 NPU 执行重叠；连续重段仍同步关闭。
- **out4+out5 合图（out45）**：`bench/build_fuse_out45.py` 把两个连续重段导出为一个 6 输入 ONNX（`x, skip0, skip1, emb, ctx`；118 个权重、137.4MB），编译出 `out45.blob`（73.8MB，编译 104.6s）；`DynamicUNetRuntime` 增加 `up3` 段类型与多 skip 输入支持，权重表新增 `ckpt` 字段做完整 checkpoint 键映射。`out345` 三合一（176 权重、110.6MB blob）虽能编译并执行一次，但后续段反复触发 `DEVICE_LOST(0x70000001)`/`OUT_OF_HOST_MEMORY(0x70000002)`，已判定驱动不支持而放弃；两段合图 out45 稳定。默认 `index.json` 已切换为 23 段融合索引（原 24 段备份为 `index_split.json`）。
- **其他开关**：`NPUX_DYN_PREQUEUE`（默认1）在初始化时为常驻图预建命令队列，避免重图关闭后动态建队列失败；`NPUX_DYN_KEEP` 与参数 `keep_segs` 合并，便于只保留指定重图；`NPUX_DYN_INDEX` 可覆盖 `index.json` 路径。
- **solo 同状态 A/B（双 LoRA@0.8，2 步，日志 `_dyn_oldcfg_test.log` / `_dyn_opt_test2.log` / `_dyn_fuse45_test.log`）**：
  - `oldcfg`（SHARE=0 PREFETCH=0 OVERLAP=0）：init 19.01s，step0 **18.66s** / step1 **18.01s**，rss6385MB / peak11053MB；
  - 共享组+预取+延迟close（无合图，仍是24段）：init 14.79s，step0 **17.22s** / step1 **16.80s**；
  - 再叠加 out45 合图（当前默认 index.json）：init 14.84s，step0 **16.61s** / step1 **15.92s**，rss6425→9217MB / peak11120MB；
  - 逐元素校验：三组 step0/step1 输出两两 maxabs 均为 **0.0**。稳态相对 oldcfg 共省 **2.09s/步（-11.6%）**。
- **out45 单步分解（`_probe_dyn_fuse45.log`，step1 15.93s）**：in4_tr 1.14、in5_tr 0.86、in7_tr 1.14、in8_tr 1.14、mid 1.26、out0 1.26、out1 1.26、out2 1.36、out3 1.56、out45 2.83（含 open 0.50s + 计算 2.33s）、out6 0.51、out7 0.19、out8 0.19、out 0.04；out3 的 open 在 npupf-out3 线程完成，out45 连续重段仍主线程 open。
- **并行链路验证（`NPUX_RUNTIME=dyn`，默认融合 index.json，10 步，双 LoRA@0.8）**：
  - server ready 16.3s（pool_fill13.3s graph_load1.5s），resident=19 / lazy=2 / 1 shared groups，rss6420MB / 系统 avail9997MB；稳态 rss9187MB / avail约6470–6590MB（与融合前相同，没有额外内存占用）；
  - 每步 NPU：20.51 / 19.50 / 19.28 / 18.95 / 18.82 / 18.64 / 18.77 / 18.72 / 18.74 / 18.84s，采样总 **191.7s**（VAE 4.0s，1920×1080），vs 单 GPU 基线 191s 约 1.00×；此前干净基线动态路径 197.8s，本次 -6.1s；与旧版 degraded 状态 A/B（3步 oldcfg 25.35/24.65/24.68 vs 融合 22.19/19.18/18.08）也有约 3–6.5s/步优势；
  - 数值：10 步 latent 与融合前动态基线 `_npu_gpu_parallel_latent_dyn10.npy` **maxabs=0.0**（逐元素一致）；PNG 对单 GPU MAE 12.23 / PSNR 20.97dB，与此前动态基线完全同口径；产物 `artifacts/npu_gpu_parallel_sample_dyn10_fuse.png`、`artifacts/layout/_npu_gpu_parallel_latent_dyn10_fuse.npy`、日志 `_parallel_dyn_fuse10.log`。
- **结论**：方案 2 的动态权重运行时在保持 DRAM 共享池零拷贝、输出逐元素不变的前提下，通过同拓扑图复用 + 预取/延迟 close + out4+out5 合图，把 24 段（实际重图5段）压到 23 段（实际常驻19 + 懒加载2组），solo 11.6%、并行全链路 6.1s 提速；并行采样已基本追平单 GPU 基线（191.7s vs 191s）。

## 2026-12-18：方案 2 通用化落地（npux/dynamic + 五模型验收）

- **新增通用模块 `npux/dynamic/`**（SDXL 专用的 `DynamicUNetRuntime` 保持不动，互不影响）：
  - `manifest.py`：manifest v1 读写，`ALIGN=256`；schema 包含 `weight_dtype`、`pool`/`pool_bytes`/`total_weight_bytes`、`segments[].{name,blob,inputs,outputs,weights,lazy}`；inputs/outputs 同时记录语义 `dtype` 与 NPU 端口 `device_dtype`（浮点统一 f16、int64 边界下沉 i32）；weights 记录 `{name,shape,offset,nbytes,dtype,source_dtype}`。
  - `exporter.py::build_dynamic_onnx()`：通用 ONNX → 动态 segment。自动把所有浮点 initializer（`min_weight_elems`/`keep_initializers` 可筛选）转成 f16 graph input，按 256B 对齐写入一份 `weights.bin` 池快照，调用 `OnnxFrontend + export_ir(weight_dtype=float16) + VCL.Compiler` 编译无权重 blob，写 `manifest.json`。支持多输入/多输出、float16/float32 权重、标量/任意 rank、`dynamic.onnx` 调试落盘；`python -m npux.dynamic.exporter <onnx> --out-dir ...` 可直接用。
  - `runtime.py::DynamicModelRuntime`：加载 manifest，用一块 `zero.Tensor`（`zeMemAllocHost`）分配原始权重 DRAM 池并读入 `weights.bin`；每个 segment 的权重 graph input 通过 `load_file(bindings={name: pool_ptr+offset})` 零拷贝绑到池内偏移，激活才 feed；支持多 segment 调用 `call(seg, **feeds)`、单段快捷 `run(...)`（单输出返回 ndarray、多输出返回 dict）、lazy segment（每次调用后 close）、prequeue（`NPUX_DYN_PREQUEUE` 默认开）、`weight_values` 直接灌池/无池文件模式，以及 **`set_weight(name, arr)` 原位热更新池内权重**（不重建图）。
  - `ir_export.py::_emit_conv` 补动态分组卷积路径：group>1 且权重是 graph input 时，用 `Reshape` 把 `[O,I/G,kH,kW]` 视图化为 `GroupConvolution` 所需的 `[G,O/G,I/G,kH,kW]`（此前只支持静态常量权重，MobileNetV2 会 KeyError）。（常量路径保持原逻辑，不改 SDXL 现有行为。）
- **新增验收脚本 `bench/bench_dynamic_onnx.py`**（`--work-dir` 命中已有 manifest 或 `--rebuild` 重新导出；CPU 参考走 `nf.load(..., device="cpu")`；输出 JSON 到 `artifacts/dynamic/results/`）。
- **五模型验收结果（f16 动态 blob + 共享 DRAM 池零拷贝绑定，CPU f32 参考对拍，3 次稳态均值）**：
  | 模型 | 权重数 | f16 池 MB | blob MB | 首次调用 s | 稳态 s | cos | rel_l2 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | mobilenetv2 | 106 | 6.98 | 2.44 | 0.0129 | 0.0071 | 0.999988 | 0.00497 |
  | resnet18 | 42 | 23.37 | 1.58 | 0.0182 | 0.0118 | 0.9999984 | 0.00200 |
  | bert-base | 9 | 14.17 | 2.81 | 0.0517 | 0.0307 | 0.9999995 | 0.00097 |
  | qwen2.5-0.5b-prefill | 9 | 23.88 | 7.12 | 0.1033 | 0.0534 | 0.9999994 | 0.00112 |
  | whisper-tiny-encoder | 9 | 3.55 | 2.30 | 0.0861 | 0.0455 | 0.9999997 | 0.00079 |
  - 5/5 模型全部 100% 浮点权重抽成 graph input、编译成功、NPU 执行成功；误差全部来自 f16 计算对 f32 参考（cos ≥ 0.999988，rel_l2 ≤ 0.5%），无 NaN/Inf。
  - 导出耗时：mobilenet 2.87s、resnet 2.74s、bert 7.59s、qwen 18.36s、whisper 4.60s（含 ONNX 加载/动态图构造/IR/VCL 编译，本机一次完成）。
  - 通用性含义：CNN（含 depthwise/分组卷积）、Transformer encoder（BERT/Whisper）、LLM prefill 结构（Qwen2.5）都能不改模型代码直接走这套池+blob；KV cache/state 这类输入输出只需作为普通多输入/多输出写进 manifest（runtime 已支持），模型侧切层/多段可由 manifest 多 segment 描述。
- **测试**：新增 `tests/test_dynamic_generic.py`（tiny ONNX 双输出验证多输出映射、pool offset 256B 对齐、`set_weight(w, 0)` 热更新后输出=bias/2bias 证明真读池、无池文件 + `weight_values` 填池模式）；`pytest tests/test_dynamic_generic.py -q` **2 passed**；`pytest tests -q` **54 passed**（约 30s，含原有用例）。
- **产物**：`artifacts/dynamic/{mobilenetv2,resnet18,bert-base,qwen2.5-0.5b-prefill,whisper-tiny-encoder}/`（各 `manifest.json` + `<name>.blob` + `weights.bin`，mobilenet 另存 `dynamic.onnx`）；验收 JSON `artifacts/dynamic/results/*.json`；日志 `artifacts/layout/_dyn_generic_*.log`。
- **已验证限制/下一步**：当前 exporter 每个 manifest 产 1 个 segment（manifest/runtime 已支持多 segment，多段合并池导出尚未封装成批量 API）；现有 SDXL 23 段动态索引走专用 `DynamicUNetRuntime`，尚未转写为通用 manifest adapter（下一步可补）；XPU kernel 直接吃 `zeMemAllocHost` 指针已确认不可行（此前 probe），GPU 侧共用该池只能走「池内按层/按段取数 → 分块 staging 到 XPU scratch」，通用 runtime 已有 `pool.array`/`weight_pool_snapshot()` 与按名权重视图可作为该接口基础。


## 2026-12-18：GPU/NPU 进程内共用 DRAM 原始权重池（桥接 + 验收）

- **跨进程/外部指针绑定结论（已探针确认）**：NPU graph 权重绑定只接受 `zeMemAllocHost` 分配的地址；普通 `mmap`/ctypes 外部指针在 `zeGraphSetArgumentValue` 返回 `ERROR_INVALID_ARGUMENT`。XPU kernel 也不能直接消费该 host 指针（此前 probe `OUT_OF_RESOURCES`/`DEVICE_LOST`）。因此共享方式定为：**同一进程内分配一块 `zeMemAllocHost` 原始权重池，NPU 零拷贝绑定；CPU/XPU 侧用 numpy 视图按层/段取数，staging 到 XPU scratch**。
- **关键初始化顺序**：在 ComfyUI Python（3.13 + torch 2.13.0+xpu）中，若先调用 `torch.xpu.is_available()`/初始化 XPU，`zero.Runtime()` 会报“没有找到带 ZE_extension_graph 的 NPU 驱动”；**先构造 `DynamicModelRuntime` 再触发 `torch.xpu`**，NPU 与 XPU 可在同一进程共存（`xpu_available=true`，设备 `Intel(R) Arc(TM) Graphics`）。
- **新增 `npux/dynamic/xpu_bridge.py::XpuWeightStager`**：torch 惰性导入；`stage_to_tensor()` 分配新 XPU tensor、`stage_into_scratch()` 复用 scratch、`iter_scratch_chunks()` 分块流式 staging；numpy dtype 显式转 torch dtype。
- **带宽验证 `bench/bench_gpu_stage_from_pool.py`**（ComfyUI python，mmap `weights.bin` 模拟池）：`classifier.1.weight` / `onnx::Conv_691` staging exact=True；F.conv2d 对拍 max_abs=0.03125；32MB 分块 staging 536.9MB 用 0.050s = **10.68 GB/s**，推算 5GB 权重一遍约 **0.50s**（结果 `artifacts/dynamic/results/gpu_staging_mobilenet.json`）。
- **进程内共享池验收 `bench/bench_inproc_npu_gpu_pool.py`**（ComfyUI python，mobilenetv2，结果 `artifacts/dynamic/results/inproc_npu_gpu_pool.json`）：
  - `view_addr == pool_ptr`（`0x1afdf950000`），`rt.weight_view("classifier.1.weight")`（f16, 1000×1280, 2.56MB）→ XPU tensor 逐元素 exact=True，staging 0.0040s；
  - 池内卷积权重经 `XpuWeightStager.stage_into_scratch` 在 XPU 做 F.conv2d，对 CPU f32 参考 max_abs=0.038（f16 精度内）；
  - `rt.set_weight("classifier.1.weight", zeros)` 后 NPU 输出 absmax 3.523→0.287，同时 GPU 侧重新 staging 的权重视图全零；恢复后 exact=True；
  - NPU 调用 3 次正常，runtime 关闭正常。
  - 证明：**同一块 `zeMemAllocHost` DRAM 原始权重池可同时被 NPU 零拷贝读、CPU/XPU 侧按权重名视图取数并 staging 到 XPU**，无需 SSD 重读，也无需翻译/重打包 blob。
- **测试**：`tests/test_dynamic_generic.py` 补 `weight_view` 断言（零拷贝地址=pool_address+offset、与 f16 原始权重逐元素相等、热更新后同步变零）；`pytest tests -q` **54 passed**。
- **距离真正接入 ComfyUI 还差**：① 通用 SDXL manifest adapter（把现有 23 段索引/权重池接入 `DynamicModelRuntime`，或让 ComfyUI 加载器直接建同一池）；② ComfyUI 自定义节点/加载器：先建 NPU runtime 再初始化 XPU，模型 UNet 不持久保存一份 GPU 权重，改为按 module/block forward 前从池视图 staging 到 XPU scratch（约 0.5s/5GB/步，可藏在 GPU 分支相对 NPU 的空闲窗口内）；③ 处理 checkpoint+LoRA 合并写入池及权重命名映射。

## 2026-12-18：SDXL 通用 manifest 适配 + ComfyUI 池 staging + 进程内 NPU/GPU 共用池采样

- **SDXL 旧索引 → 通用 manifest 适配（`npux/dynamic/sdxl_adapter.py`）**：
  - `legacy_index_to_manifest(index.json, ckpt_path)` 把 `artifacts/blobs/136x240_dyn/index.json` 的 23 段/1672 个权重转成通用 manifest v1，产物 `artifacts/blobs/136x240_dyn/manifest.json`（23 segments、1672 weights、pool_bytes=5,120,340,744；`pool` 为 null，由 checkpoint+LoRA 灌池）。
  - 权重全局名 `<segment>/<local>`（如 `in1_res/weight`），新增 `input` 字段指向旧 blob 端口局部名（`weight`/`bias`/`n1.weight`...）；`DynamicModelRuntime` 支持 `input` 端口别名与可选激活 shape（legacy 适配 manifest 不记录激活 shape）。
  - 用 checkpoint 扫描补全每个权重的 `ckpt` 全名（`model.diffusion_model....`）：1672/1672 全部唯一映射，形状全部核对一致；ComfyUI diffusion 参数共 1680 个，未被池覆盖的只有 `time_embed`/`label_emb` 共 8 个（合计约 10MB，ComfyUI 侧保持常驻）。
  - `build_weight_values()` 与旧 `DynamicUNetRuntime` 同口径（f16、LoRA 合并、3x3 空间转置）生成灌池权重；`ckpt_weight_map(manifest)` 给 GPU 侧按 checkpoint 参数名索引池内权重。
  - NPU 回归：用适配 manifest 启动通用 `DynamicModelRuntime`（`allow_missing_weights=True` 仅灌 `conv_in` 权重）跑 `conv_in`，输出 vs CPU f32 参考 **maxabs=0.00206 / meanabs=0.000116**；`weight_view("conv_in/weight")` 地址与池指针偏移完全一致。

- **`DynamicUNetRuntime` 增加池视图接口（保留 SDXL 专用优化）**：
  - `weight_index`（checkpoint 全名 → `{segment,name,offset,nbytes,shape}`）、`local_index`（`<seg>/<local>`）；`weight_view(key)` 返回池内 f16 零拷贝 numpy 视图；`weight_views(segment=...)` 迭代。
  - `load(with_graphs=False)` 可只填池/建索引、不打开 NPU 图（GPU 侧探针/加载器用）。

- **ComfyUI UNet 池 staging 钩子（`npux/dynamic/comfy_hooks.py`）**：
  - `PoolWeightSource.from_dyn_unet(rt)` / `from_generic_runtime(rt, manifest)` 按 checkpoint 参数名取池视图/偏移。
  - `install_pool_weights(unet, source, drop_weights=True)`：把 SDXL UNet 全部 1046 个叶子模块（51 Conv2d、739 Linear、46 GroupNorm、210 LayerNorm，共 1672 个参数）替换为池取数前向，置空原 Parameter 释放常驻权重；只跳过 4 个 time_embed/label_emb 模块。
  - `BlockStagingController`：按 `forward_timestep_embed` 实际迭代的直接子模块（`input_blocks.i.j` / `middle_block.j` / `output_blocks.i.j` / `out.j`，共 **35 组**）把池内连续区间一次 H2D 到一块复用的 XPU scratch（最大块 701.7MB），叶子前向只取 scratch 视图（无逐层小拷贝）；总搬运 5,120,339,720 B/前向，35 次拷贝。`wrap_unet_transposed_forward(unet)` 把整个 UNet 前向包成 NPU 同口径（latent 空间转置 + pad8 → UNet → 裁剪转置回）。
  - 探针 `bench/comfy_pool_hooks_probe.py`（transpose=False 基础验证，结果 `artifacts/dynamic/results/comfy_pool_hooks_probe.json`）：hook 前向 vs 原生 ComfyUI UNet 输出 **maxabs=0、meanabs=0、cos=1.0**（136×240 f16）；XPU `memory_allocated` 5232.2MB→14.6MB（**-5217.6MB**，drop 5120.3MB 权重）；稳态 pooled 前向 7.38s（首轮基线 6.27s；copy 阻塞等待此前 GPU 计算，stage_s 统计包含等待时间）。
  - 转置池探针 `bench/comfy_pool_hooks_transpose_probe.py`（transpose=True，与 NPU 实际池同布局，结果 `artifacts/dynamic/results/comfy_pool_hooks_transpose.json`）：转置 40 个 conv3x3 权重后基线在 pad8+转置输入上 6.28s；池 staging 前向 **6.76s（仅 +0.48s，可藏在 GPU 分支空闲窗口）**；`pooled_t vs baseline_t` **maxabs=0**；`wrapped_ct` 对 `baseline_t` 裁剪转置 **maxabs=0**；与原始未转置 240×135 基线差 maxabs=0.361 / meanabs=0.00550（属转置+pad8 表征与原始 ComfyUI 前向的差异，和 NPU 分支同口径）。

- **进程内 NPU+GPU 共用同一 DRAM 池的并行采样（`bench/npu_gpu_parallel_inproc.py`）**：
  - 执行顺序：先 `DynamicUNetRuntime(load_graphs=True)`（池 5.12GB + LoRA 合并 + 19 resident/2 lazy/1 shared graph，初始化 14.7s：pool_fill 11.9s、graph_load 1.2s）→ 再初始化 XPU/加载 ComfyUI 模型（4.2s，含临时 5.1GB 常驻权重）→ 安装池 staging 钩子释放 5120.3MB（XPU memory_allocated 5232→15MB）→ 采样。
  - 采样 hook：正向分支 NPU 在 Python 线程里 `rt.run(xp, 0.0, ctx_pos, emb)`，负向分支主线程 `comfy.samplers.calc_cond_batch(model,[conds[1]],...)` 走池 staging 的 ComfyUI UNet（内部自动转置/裁剪）；两分支吃同一块池、同一份已转置权重。
  - **10 步 1080×1920 采样结果（双 LoRA@0.8，euler_ancestral，seed 20261214）**：
    - 采样总耗时 **164.4s**（旧双进程并行 191.7s、单 GPU 基线 191s）→ **1.16×**；每步 wall = NPU 时间（16.1–16.7s，10 步 NPU sum 162.47s），GPU 分支稳态 6.66–6.73s（step0 冷启动 11.86s；10 步 GPU sum 72.12s），GPU 的 5.1GB/步 staging 开销被 NPU 时间完全覆盖；
    - 每步 staging 35 块共 5120MB，`stage_wall` 6.0–6.5s（含阻塞等待前序 GPU 计算）；稳态 RSS **12.3GB**、系统可用内存约 **9.3GB**（旧双进程为两套进程叠加）；
    - latent vs 单 GPU 基线 RMS 3.32 / maxabs 28.7（旧并行口径同量级；GPU 负向分支改为与 NPU 相同的转置+pad8 表征后会带来预期内的数值差异）；latent vs 旧双进程并行 RMS 2.12 / maxabs 25.3；PNG 对旧并行 MAE 5.48 / PSNR 26.34dB，对单 GPU 基线 MAE 11.7 / PSNR 21.1dB（旧并行 20.97dB），肉眼正常；
    - 产物：`artifacts/npu_gpu_parallel_inproc_sample.png`、`artifacts/layout/_npu_gpu_parallel_latent_inproc.npy`、`artifacts/dynamic/results/inproc_parallel_10step.json`、日志 `_inproc_parallel_1step.log` / `_inproc_parallel_2step.log` / `_inproc_parallel_10step.log`。
- **测试**：新增 `tests/test_sdxl_adapter.py`（旧索引→通用 manifest、ckpt 映射）、`tests/test_dynamic_generic.py` 增补端口别名/可选激活 shape 用例；`pytest tests -q` **57 passed**。
- **仍可收尾的点**：① 真正零常驻副本的「自定义加载器」——当前仍是 ComfyUI 正常加载后再 drop（加载瞬间会短暂出现 5.1GB XPU 权重 + 5.1GB 池）；可改为先构造 meta/空结构再直接从池 staging，省掉加载峰值。② 把 inproc 并行采样封装成 ComfyUI custom node（参数化模型/LoRA/步数/输出），方便在普通 workflow 里用。③ staging 若要在 GPU 分支变成瓶颈时进一步隐藏，可做双缓冲/独立拷贝 stream 预取下一块。

## 2026-12-18（续）：零加载峰值 meta 池加载器 + 全流程逐位对拍

- **问题**：`load_checkpoint_guess_config` 会把 5.1GB checkpoint 再读进 CPU/XPU 构造完整 UNet，随后钩子再把它丢掉；虽然稳态只剩池，但加载瞬间同时存在「池 5.12GB + 模型 5.12GB」，启动 RSS 峰值 11.9GB、XPU 瞬时 5232MB、加载耗 4.3–5.5s。
- **`npux/dynamic/comfy_loader.py`（新增）**：
  - `meta_state_dict_from_safetensors()`：只用 `safe_open().get_slice().get_shape()/get_dtype()` 生成 meta state_dict，不读任何权重数据；`build_meta_sdxl_model()` 复用 ComfyUI 自己的 `model_config_from_unet` + `get_model(device='meta')` 在 meta 上建 SDXL BaseModel（2567.5M 参数，0.08–0.31s）。
  - `load_sdxl_unet_from_pool(rt, ckpt, ...)`：meta 结构 → `install_pool_weights(drop_weights=True)`（1046 模块/1672 参数全部改为池 staging，meta 占位立即丢弃）→ 只从 checkpoint 实读 8 个池外参数（`time_embed.0/2`、`label_emb.0.0/0.2`，共 14.6MB）搬到 XPU → `model.to(load_device)` 把 `model_sampling.sigmas` 等小缓冲也搬到 XPU → `CoreModelPatcher` 包装。**注意 `model.to(load_device)` 这一步不能省**：否则 `model_sampling.sigmas` 留在 CPU，`normal_scheduler` 的 `torch.linspace` 与 `s.sigma()` 走 CPU 浮点，首步 sigma 变为 14.6146402359 而正常是 14.6146392822，引发 1 步 latent RMS 0.114 的偏差；搬到 XPU 后逐位一致。
  - 加载耗时 **0.13–0.36s**（原 4.3–5.5s）；加载后 XPU `memory_allocated` **14.6MB**（加载前 0，全程无 5232MB 瞬时副本）；RSS 6765MB（原加载峰值 11916MB，**-5.1GB**；池本身 5.12GB 仍占着）；`meta_left=0`。
  - `bench/comfy_loader_parity_probe.py` + `artifacts/dynamic/results/comfy_loader_parity.json`：同输入下常规加载+钩子 vs meta 池加载器的 GPU 分支输出 **maxabs=0、meanabs=0、cos=1.0**；8 个池外参数逐位相等；meta 加载器重复前向 maxabs=0。
  - `bench/npu_gpu_parallel_inproc.py` 默认改用 meta 池加载器（`--pool-loader` 保留兼容，`--legacy-loader` 走旧路径对照）；结果 JSON 增 `loader` 字段。
- **端到端对拍（NumPy 逐位一致）**：
  - 1 步：新默认加载器 vs 旧加载器 latent **maxabs=0、RMS=0**（`_inproc_1step_ref.npy` vs `_inproc_1step_metaloader3.npy`）。
  - 10 步完整（同 seed/参数/LoRA，1080×1920）：采样 168.25s（NPU sum 166.29s、GPU sum 72.72s、GPU 稳态 6.72–6.80s；初启 14.1s、加载 0.35s、VAE 6.7s，总 188.2s）；latent vs 旧加载器 10 步 `_npu_gpu_parallel_latent_inproc_preloader.npy` **maxabs=0、RMS=0**；成图 PNG vs 旧成图 **maxabs=0、MAE=0**（导出 `artifacts/npu_gpu_parallel_pool_loader_sample.png`；旧图 `npu_gpu_parallel_inproc_sample.png` 保留）。采样总耗时 164.4→168.25s 属步间波动（第 2 步 NPU 19.0s，其余 16.1–16.7s），输出完全不变。
  - 兼容旧结果：`artifacts/dynamic/results/inproc_parallel_10step_preloader.json` 保留加载器改造前的 164.44s 结果。
- **测试**：`pytest tests -q` 仍 **57 passed**。
- **下一步约束提示（custom node 封装）**：标准 ComfyUI custom node 在 `torch.xpu` 初始化之后才执行，而 `DynamicUNetRuntime` 必须在 `torch.xpu`/ComfyUI 初始化之前构造（否则 `zero.Runtime()` 找不到带 ZE_extension_graph 的 NPU 驱动）。因此真正接入 ComfyUI 插件需走启动前脚本（prestartup）或保持独立 runner（当前 `bench/npu_gpu_parallel_inproc.py`）+ 子进程/HTTP 调用；直接把池加载器塞进普通 custom node 的 `NODE_CLASS_MAPPINGS` 不可行。

## 2026-12-18（续）：ComfyUI 插件 ComfyUI-NPUX（界面开关 NPU / NPU+GPU 并行）

- **插件目录**：源文件 `comfy_plugin/ComfyUI-NPUX/`，已同步安装到 `D:\ComfyUI_windows_portable_intel\ComfyUI\custom_nodes\ComfyUI-NPUX\`；包含 `prestartup_script.py`、`npux_plugin_runtime.py`、`npux_plugin_nodes.py`、`__init__.py`、`npux_config.json`、`README.md`。
- **启动前预建共享池**：ComfyUI `main.py` 的 `execute_prestartup_script()` 会执行 `prestartup_script.py`。它在任何 `torch.xpu` 初始化前调用 `init_runtime_from_config()`：读 `npux_config.json`，构造 `DynamicUNetRuntime(ckpt, index, loras=[Hyper-SDXL 0.8, tsukifox_v3 0.8], transpose=True)`，`rt.load(with_graphs=True)` 并预热可驻留图，同时从 checkpoint 实读 `time_embed/label_emb` 8 个小权重（f32 CPU）供 NPU 分支算 emb。状态保存在插件共享模块 `npux_plugin_runtime._STATE`，普通节点执行时直接复用，不在节点阶段新建 NPU runtime。配置 `enabled=false` 或 `NPUX_PLUGIN_DISABLE=1` 可跳过（但脚本会留下 `Torch already imported` 警告，属预期）。
- **节点**（`NODE_CLASS_MAPPINGS`）：
  - `NPUXLoadSDXL`（显示名“NPUX SDXL 共享池加载器”）：输出 `MODEL / CLIP / VAE`。MODEL 走 `load_sdxl_unet_from_pool` 从预建池构建（meta 结构 + 8 个池外参数，XPU 常驻 14.6MB，缓存于插件状态）；CLIP/VAE 用新写的 `_load_clip_vae_without_unet()`，只实读 `conditioner.* / first_stage_model.* / denoiser.*` 836 个键（1802.8MB），UNet 键全部 meta 占位，跳过 5.1GB；`checkpoint` 必须与配置中的池绑定一致，否则报错并提示改配置重启。
  - `NPUXSetMode`（“NPUX 推理模式切换”）：`MODEL + enable_npu + npu_gpu_parallel -> MODEL`，克隆 model_options 并挂 `sampler_calc_cond_batch_function` hook；可接标准 `KSampler` / `SamplerCustom`。`enable_npu=False` 时纯 GPU（仍从共享池 35 块 staging 取权重）；`enable_npu=True, parallel=False` 时正负两分支都顺序走 NPU；`enable_npu=True, parallel=True` 时正向 NPU 线程 + 负向 GPU `calc_cond_batch` 并行。
  - `NPUXSampler`（“NPUX KSampler”）：标准 KSampler 参数 + `enable_npu` + `npu_gpu_parallel` 单节点封装，内部用 `_common_ksampler` 同口径实现。
  - `NPUXStatus`（“NPUX 状态”）：输出 prestartup 池状态文本。
- **NPU hook 的真实工作流适配**：不再用 trace 固定数组；从 ComfyUI processed cond 的 `model_conds["c_crossattn"].cond (1,77,2048)` 与 `model_conds["y"].cond (1,2816)` 实时提取 f32 numpy；步时间戳用 `model_i.model_sampling.timestep(sigma)` 得到离散 t（999..0）；x 归一化 + 转置 pad8 送 `rt.run`，eps 裁剪转置后计算 `x - eps*sigma` 并转成 `out_gpu.dtype`。仅支持 batch=1、单条无 area/mask 的 SDXL 文本条件与 240×135 latent；不满足时记录警告并回退 GPU `calc_cond_batch`。
- **端到端 API 实测**（`ComfyUI 0.19.3`，端口 8199，1080×1920，euler_ancestral/normal，cfg=1.8，seed=20261214，测试脚本 `comfy_plugin/comfy_plugin_api_test.py`）：
  - 启动：`prestartup READY total=40.60s`（冷盘 pool_fill=34.18s、graph_load=1.78s；19 resident/2 lazy/1 shared，pool=5120.3MB，LoRA 命中 788 权重）；ComfyUI 日志出现预期 `Torch already imported` 警告，服务正常。
  - `NPUXLoadSDXL`：meta loader 0.53s，`meta_left=0`，`extra_params=8 (14.6MB)`，XPU `memory_allocated=14.6MB`；CLIP/VAE 跳过 UNet 5.14s（836 keys，1802.8MB）；总 5.92s。
  - 并行 1 步（`NPUXSampler`）：prompt 到出图 53.87s；日志 `mode=NPU+GPU parallel sigma=14.6146 t=999 NPU 23.34s GPU 14.88s wall 23.34s`（首步含冷启动）；成图 `artifacts/comfy_plugin_parallel_1step.png`。
  - 纯 GPU 1 步：30.79s；成图 `artifacts/comfy_plugin_gpu_1step.png`；与并行图 PSNR 32.07dB / MAE 4.48（NPU/GPU 数值口径差异，画面一致）。
  - `NPUXSetMode` + 标准 `KSampler` 并行 1 步：36.22s；日志 `NPU 22.20s GPU 7.97s wall 22.20s`（GPU 稳态 7.97s，NPU 22.2s）；成图 `artifacts/comfy_plugin_setmode_parallel_1step.png` 与 `NPUXSampler` 并行图 **逐像素 maxabs=0 / MAE=0**。
  - NPU only（`enable_npu=True, parallel=False`）1 步：56.67s；日志 `mode=NPU only ... NPU total 43.67s`（正负两分支顺序各跑一次 NPU）；成图 `artifacts/comfy_plugin_npuonly_1step.png`。
- **限制/注意**：单一预建池绑定一个 checkpoint + 一组 LoRA + 240×135 latent；换模型需改 `npux_config.json` 并重启 ComfyUI；启动会常驻约 5.12GB DRAM（即使界面选纯 GPU 也不释放）；prestartup 导入 torch 会触发 ComfyUI 的 `Torch already imported` 警告（不影响运行）。

## 2026-12-18（续）：真实 ComfyUI 性能基线、逐段剖析与混合流水优化

- **基线三模式**（真实 ComfyUI 0.19.3，1080×1920，euler_ancestral/normal，cfg=1.8，seed=20261214，8 步；旧配置 `keep_heavy=false`、无 hybrid、无 GPU 预热；脚本 `comfy_plugin/comfy_plugin_bench.py`，JSON/图在 `artifacts/bench/comfy_bench_baseline8_8step_20261218_093408.json`）：
  - GPU only：API wall 159.44s；采样约 131s（约 16.38s/it，首步约 18.86s）。
  - NPU+GPU parallel（正向整段 NPU + 负向 GPU）：API wall 151.24s；逐 step NPU 18.84/18.89/17.33/16.33/16.35/16.21/16.32/16.26s（合计 136.53s），GPU 稳定 7.1–7.2s（首步 10.49s）。
  - NPU only：API wall 270.56s；每步约 32.0–32.3s（正负分支各约 16.1s）。
  - 成图差异 vs GPU-only 8 步：parallel PSNR 23.645dB / MAE 8.39；npu_only PSNR 23.633dB；parallel vs npu_only 29.942dB（NPU/GPU 数值差异随步数累积，画面一致）。
- **NPU 逐段剖析**（`bench/profile_npu_segments.py`；结果 `artifacts/dynamic/results/npu_segment_profile.json` / `npu_segment_profile_keepheavy.json`）：
  - 默认 `keep_heavy=false`：23 段 sum 约 15.9s（重段 4 个：in4_tr/in5_tr 共享图 + out3/out45）。
  - `keep_heavy=true`：22 resident/0 lazy，run0 16.37s → run1 14.01s（稳态省约 1.9s，约 12%）；out45 2.10s、out0/out1 各 1.29s、in7_tr/in8_tr 各 1.17s、mid 1.28s、in4_tr 0.90s、in5_tr 0.87s；重段建图从每次延迟变为启动时常驻，代价是多占约 5GB NPU 驱动 workspace（32GB 机器可承受）。
- **第一轮优化（已落地）**：
  - 插件配置 `keep_heavy=true`；prestartup 预热遍历 resident 图并补共享拓扑组图；状态 resident/lazy 统计修正。
  - `npux_plugin_runtime.py` 并行分支默认不在 NPU 线程运行时调用 `torch.xpu.synchronize()`（`NPUX_PLUGIN_SYNC_GPU` 默认 "0"，仅显式 "1" 提前同步）；改用 `torch.xpu.Event` 测 GPU 负向时间，异常/负值回退墙钟；join 后再 sync。
  - 结果：纯并行稳态 NPU 从首步 18.8s 降到 16.2–16.3s（首步含 lazy 建图与 GPU 争用）。
- **第二轮优化（正向分支跨设备混合流水，已实现并端到端验证）**：
  - `DynamicUNetRuntime` 新增通用 `run_prefix(x, ctx, emb, stop_after="mid")`（`run_prefix_mid` 保留兼容）：NPU 跑 conv_in → input 段 → mid → 可选 out0/out1/...，返回 `(h, hs_remaining)`（numpy f32、转置 pad8、hs 保持原始顺序），GPU 从剩余 `output_blocks` 接续。
  - 插件新增 `_resolve_unet` / `_gpu_suffix_from_prefix`：在 XPU 上按 ComfyUI `UNetModel._forward` 的 output 循环跑剩余 `output_blocks` 与 `unet.out`（emb 在 GPU 侧重算；context/y 取 `conds[0]`；pool staging pre-hooks 自动加载权重；输出裁 `[:lat_w,:lat_h]` 并转置回 `(1,4,240,135)`）。
  - hook 在 `parallel=True` 且 `hybrid_positive=true` 且有负向 cond 时走 hybrid：worker 线程跑 NPU prefix，主线程同时跑 `calc_cond_batch` 负向；join 后主线程接力 GPU suffix；日志 `mode=NPU prefix(out1)+GPU suffix ... NPUprefix a GPUsuffix b GPUneg c wall d xpuMB=alloc/reserved`。
  - 8 步 `stop_after=out0`（无预热）：API wall 132.94s，采样合计 102.7s，step1 18.46s（NPUprefix 10.48 / GPUneg 14.63 / GPUsuffix 3.83），稳态 11.97–12.12s（NPUprefix 7.47–7.56 / GPUneg 8.12–8.22 / GPUsuffix 3.81–3.92）。
  - 3 步 `stop_after=out1`（无预热）：API wall 71.02s，step1 17.53s，稳态 11.69/11.78s；`out1` 稳态最优；`out2` 预计 NPUprefix 约 10.1s 会反超，未采用。
- **第三轮优化（首步切分 + GPU 后台预热，已落地）**：
  - 新增配置 `hybrid_first_stop_after`（仅首步使用）与 `warmup_gpu`：加载器返回前把完整 UNet 预热放到后台线程（使用真实池 staging 路径，与后续 CLIP/VAE 加载及文本编码重叠）；hook 进入采样前与包装后的 `unet.forward` 都会 join，保证共享 staging scratch 不被两路前向同时改写（纯 GPU 模式安全）。
  - 首步 `out8`（完整正向 NPU）实测 NPUprefix 20.35s，比 `out1` 慢，弃用；且该轮在 VAEDecode 遇到一次 `UR_RESULT_ERROR_DEVICE_LOST`（out2 配置连续多次未复现，记录为偶发/已规避 out8 长首步）。
  - 首步 `out0` + `warmup_gpu=true`：GPUneg 冷启动 14.7s → 8.0–8.3s；10 步稳态 GPUsuffix 2.68–2.78s，NPUprefix 8.79–8.84s，稳态 11.48–11.84s。
  - **最终配置**：`keep_heavy=true`, `hybrid_positive=true`, `hybrid_stop_after="out1"`, `hybrid_first_stop_after="out0"`, `warmup_gpu=true`。
    - 10 步并行：API wall **155.56s**，采样合计 **117.41s**（≤120s 目标）；step1 **13.35s**（NPUprefix 9.85 / GPUneg 8.05 / GPUsuffix 3.50），稳态平均约 **11.56s**，首步额外开销约 **1.8s**（1–2s 目标）；日志 `artifacts/layout/_comfy_bench_warmup10.log`，JSON `artifacts/bench/comfy_bench_warmup10_10step_20261218_102520.json`。
    - 8 步并行：API wall **134.95s**，采样合计 **97.35s**（step1 13.82s，稳态约 11.9s）；相对基线 GPU-only（159.44s API / 131s 采样）API 省 24.5s（15.4%）、采样省 33.7s（25.7%）；相对基线 parallel（151.24s API / 136.53s 采样）省 16.3s / 39.2s。
    - 8 步成图 `comfy_bench_final8_warm_parallel_8step.png` vs GPU-only 基线 `comfy_bench_baseline8_gpu_8step.png`：PSNR **25.951dB** / MAE 5.875 / maxabs 188（纯 NPU 并行基线 23.645dB，混合后更接近 GPU）。
  - 代价记录：warmup 在首轮 prompt 会增加约 5–6s 的加载/CLIP 阶段墙钟（后台 staging 与 CLIP/VAE 加载争 CPU），换取首步采样从 16.8s 降到 13.4s、10 步采样进 120s；若更看重端到端 API 墙钟，可设 `warmup_gpu=false`（10 步 out2 实测 API 154.40s / 采样 122.05s）。
- **`NPUXStatus` 修复**：加 `OUTPUT_NODE=True` 并返回 `{"ui":{"text":[text]},"result":(text,)}`，单独提交 API 现在正常返回状态文本（之前 HTTP 400 “prompt 无输出”）；状态文本补充 keep_heavy 与 hybrid 配置。
- **验证与回归**：`pytest tests -q` **57 passed**；插件源码与安装副本同步（`npux_plugin_runtime.py` / `npux_plugin_nodes.py` / `npux_config.json` / `npux_config.example.json`）；`README.md` 补配置键、混合流水说明与性能表；`npux_config.example.json` 同步 `keep_heavy=true`、`hybrid_*`、`warmup_gpu=true`。
- **未决/后续**：首步额外开销 1.8s 主要来自 NPU 首次执行各图约 2.5–2.8s（GPU 已预热）；若把 NPU 也预热会加约 14s 启动时间，当前不做。通用性（多 checkpoint/LoRA/分辨率）仍按计划后置。

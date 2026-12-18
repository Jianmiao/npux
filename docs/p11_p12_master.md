# P11 + P12 总计划线程

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


> 把「兼容性主线」和「ComfyUI 图像垂直」合并成一条执行线。
> **P12 不再独立排期**，它是 P11 的图像应用分支：共用准入、桶化、切分/回退、量化、缓存；
> P12 只新增“图像模型导出 + ComfyUI 桥接”两段。

> **当前进度（2026-12-14）**：M0 准入矩阵完成（12 模型有卡，unexplained fail=0）；M1 9B 单层完成；M2 9B 32 层已跑完但仅作边界记录（f32 hybrid-linear hidden 0.9894、logits 0.9852；int8 32 层 0.8793，均未过 0.99）。**决策：P11 主验收改用 Qwen3.5-4B**——三段切分 seq8/16/32 已过线，logits cos ≥0.99999；32 层 prefill 2.72s、seq16/32 桶 2.74/6.01s；logits 投影热调用 0.04s；已用可变 attention mask 跑出连续 16 token 生成（“你好！我是 **Qwen3.5**，是通义千问”）。9B 不再作为全 NPU 门禁。

---

## 一、总目标

**P11 兼容性主线**：把 NPU 从“模型白名单”改成“尽力执行 + 可解释失败”。
模型进来后，要么整图 NPU，要么自动混合，要么给出 F1–F9 失败码和下一步建议；
不再要求每个模型先做一份专用转换脚本。

**P12 图像垂直**：让 NPU 通过 ComfyUI 生图。
首版只要求 **UNet/DiT 去噪主干在 NPU**，CLIP/Qwen3-VL 文本编码和 VAE 留在 XPU/CPU；
不承诺整条 ComfyUI 管线全 NPU，也不承诺交互式速度。

一句话：**先把“能不能接”做成通用能力，再把“能不能出图”做成第一个应用验证。**

---

## 二、已完成基线（计划的起点）

| 项目 | 结果 | 对总计划的意义 |
|---|---|---|
| P9 通用 ONNX | 9/10 整图 NPU，cos 0.9999889–1.0 | 陌生模型不是全无希望，缺口主要在前端静态化 |
| 算子语料 | 59/62 = 95.2%，OV 神谕 60/62 | 硬限制 GridSample/LogSoftmax 已有解释 |
| Qwen3.5 4B | 三段切分 seq8/16/32 过线，logits cos ≥0.99999 | 精度问题可用“NPU 前缀 + CPU recurrent + NPU 后缀”绕开 |
| 动态 shape | 单 blob 不可行 | 只能桶化，不承诺任意长度零浪费 |
| Qwen3.5-9B Q4 | 8.954B；磁盘 5.67GB；f16 17.91GB；int8 8.95GB | 9B 是尺寸扩展的最好样本 |
| ComfyUI | XPU 便携版已装；SDXL 全量 checkpoint UNet 2.567B / f16 5.13GB | SDXL 是图像垂直的第一站 |
| Qwen-Image 2.1 Turbo | DiT 6.76GB INT8 ConvRot；Qwen3-VL 8B 编码器 8.71GB | 第二站，依赖 int8 直通 |

---

## 三、统一验收

### P11 兼容性

| # | 指标 | 目标 |
|---|---|---|
| D1 | 一站式准入 | `nf run <model> --device auto` 或 `bench/admission.py` 一条命令 |
| D2 | 12 模型矩阵 | full ≥7，hybrid ≥4，unexplained fail = 0 |
| D3 | 4B 主目标 | Qwen3.5-4B 三段切分，seq8/16/32；logits cos ≥0.99；连续 ≥16 token |
| D4 | 4B int8 常驻 | 峰值 ≤10GB；cos ≥0.99；连续 ≥16 token |
| D3b | 9B 尺寸扩展（非门禁） | 记录逐层 f16 流式最终 logits、混合形态与失败边界，不要求 ≥0.99 |
| D5 | Cohere ASR | 3 个音频桶；CER/WER 相对 GPU 劣化 ≤2% |
| D6 | 前端覆盖 | 通用模型 full ≥9/10；算子语料 ≥59/62 |
| D7 | 回归 | 五基准 × 三端 cos ≥0.9999；延迟劣化 ≤10% |
| D8 | 可解释性 | 每个 fail 有 F 码、根因层、下一步建议；`nf plan` 可打印落端 |

### P12 图像垂直

| # | 指标 | 目标 |
|---|---|---|
| C1 | SDXL 单步 | latent cos ≥0.99；无 NaN |
| C2 | 512 出图 | 20 步；LPIPS ≤0.05 或 SSIM ≥0.95（对 XPU 同 seed） |
| C3 | 1024 出图 | 20 步；LPIPS ≤0.08；耗时记录 |
| C4 | 稳定性 | 连续 3 张；峰值内存 ≤12GB（SDXL） |
| C5 | Qwen Turbo | 8 步 1024；LPIPS ≤0.08；峰值内存 ≤16GB |
| C6 | 工程隔离 | ComfyUI 不新增 pip 依赖；sidecar 可独立重启 |

> 合并后的总验收：**12 个文本/视觉模型 + 2 个图像模型**。
> 文本模型看 full/hybrid/fail，图像模型看单步 cos + 整图 LPIPS + 稳定性。

---

## 四、统一工作包（P12 映射进 P11）

| 包 | 内容 | 对应原计划 |
|---|---|---|
| W0 | 准入矩阵、model card、F1–F9 分类 | P11 W0 |
| W1 | 前端通用化：ONNX opset、shape 折叠、GGUF、safetensors、量化算子 | P11 W1 |
| W2 | 形状与桶：文本 seq、音频桶、图像 512/768/1024 | P11 W2 |
| W3 | 切分与回退：能力查询、DP、CPU/GPU 回退、段边界对拍 | P11 W3 |
| W4 | 量化直通：int8 权重 + 图内 DequantizeLinear；int4 只做存储 | P11 W4 |
| W5 | 模型攻坚：9B、Cohere、Swin | P11 W5 |
| W6 | 运行时/缓存/CLI：blob key、`nf doctor/plan/run` | P11 W6 |
| W8 | NPUX IR / 通用虚拟指令集：NFIR、能力表、lowering、`nf.load` 零转译入口 | P11 W8 |
| V1 | ComfyUI 桥接：sidecar 协议、自定义节点、SDXL UNet 导出、单步对拍 | P12 C0/C1 |
| V2 | 图像垂直：SDXL 512/1024 采样、Qwen-Image 2.1 Turbo、VAE 可选 | P12 C2–C5 |
| W7 | 回归、报告、文档、打包 | P11 W7 + P12 文档 |

**复用关系**：P12 的 sidecar 直接调用 `nf.load`，不另写模型转换器；
P12 的 SDXL/Qwen 导出复用 W1 的 ONNX 前端、W2 的图像桶、W3 的切分、W4 的 int8；
P12 反哺 W1/W4：DiT attention、VAE conv、ConvRot 私有量化会成为新的前端/量化样本。

---

## 五、统一里程碑与依赖

> 时间是有效工程日，不是日历日。单工程师、单 NPU，编译和出图不能真正并行。

| 里程碑 | 工作量 | 内容 | 依赖 | 门禁 |
|---|---|---|---|---|
| M0 准入基线 | 2–3 日 | `bench/admission.py`；12 模型 model card | 无 | 12/12 有卡；unexplained fail = 0 |
| M1 9B 能跑 | 5–7 日 | 单层 f16 探针 + 32 层流式 | M0 | 单层峰值 <1.2GB；连续 16 token；cos ≥0.99 |
| M2 9B 常驻 | 7–10 日 | int8 权重直通 | M1 | 峰值 ≤10GB；cos ≥0.99；连续 16 token |
| M3 ComfyUI 桥接 | 4–6 日 | sidecar + 自定义节点 + SDXL UNet 导出 + 单步 | M0 | C1 达标；节点不污染 ComfyUI |
| M4 SDXL 出图 | 3–5 日 | 512/1024 采样闭环 | M3 | C2/C3/C4 达标 |
| M5 ASR 结构 | 5–7 日 | Cohere 3 桶 | M0/M3 | C5 前身：CER/WER 劣化 ≤2% |
| M6 Qwen Turbo | 5–8 日 | ConvRot 反量化 + DiT NPU | M2/M3 | C5 达标 |
| M7 前端收口 | 3–5 日 | Swin shape 链 + P9 矩阵 | M0 | 通用模型 full ≥9/10 |
| M7b NFIR 零转译入口 | 4–6 日 | NFIR schema + 硬件能力表 + `nf.load` 统一入口 | W1/W3/W6 + M2 | 4B HF 目录直接加载；三格式同入口；16 token |
| M8 回归交付 | 3–5 日 | 回归矩阵、报告、CLI、workflow | 全部 | 全绿；单命令准入；文档可复现 |

**总投入约 41–61 个有效工程日（8–12 周）。**

**关键路径**：
- 文本：M0 → M1/M2 → M6（Qwen Turbo 必须等 int8）
- 图像：M0 → M3 → M4（SDXL 不等 int8，可先跑）
- 前端：M0 → M7（Swin 不阻塞图像）
- 入口：M0 → M2 → M7b（NFIR 不阻塞 D3/D4，但决定用户是否碰 blob）

**排期建议**：
1. 第 1 周：M0 + M3 的 sidecar/节点骨架；
2. 第 2 周：M1 单层探针 + M3 的 SDXL UNet 导出；
3. 第 3–4 周：M2 int8 + M4 SDXL 512/1024；
4. 第 5 周：M5 Cohere；
5. 第 6 周：M6 Qwen Turbo；
6. 第 7 周：M7 Swin + M7b NFIR 入口；
7. 第 8 周：M8 收口。

M1 和 M3 可以交替做：9B 编译等缓存时，跑 SDXL 导出；但不要同时压满 NPU 和 XPU 内存。

---

## 六、Stop/Go 门禁

| 门 | 条件 | 不通过怎么办 |
|---|---|---|
| G0 | M0 矩阵出来，12 模型都有失败码 | 先修准入工具，不进入模型攻坚 |
| G1 | 9B 单层 f16 编译通过，峰值 <1.2GB | 9B 降级为“实验性”，先做 Cohere |
| G2 | NPU 接受 int8 权重 MatMul | 保留 f16 逐层流式；int8 只做存储 |
| G3 | SDXL 单步 cos ≥0.99 | 停在“单步实验”，不进入整图采样 |
| G4 | SDXL 512 出图 LPIPS ≤0.05 | 检查 sampler/sigmas；必要时 attention 回退 XPU |
| G5 | Cohere 3 桶 CER/WER 劣化 ≤2% | 至少保 1 桶 hybrid，其余标 CPU 回退 |
| G6 | Qwen Turbo 8 步出图 LPIPS ≤0.08 | 标记“实验性”，不纳入主验收 |

原则：**每条支线独立止损**。9B 失败不影响 SDXL，SDXL 失败不影响兼容性矩阵；
不要把整条总计划绑在一个模型上。

---

## 七、资源与风险

- **单 NPU、单机 31.5GB 内存**：9B f16 17.9GB、SDXL UNet 5.1GB、Qwen DiT f16 约 13GB；
  ComfyUI XPU 也在吃共享内存。编译 9B 时不要同时跑 ComfyUI 出图。
- **编译 vs 执行争用**：VCL 编译吃 CPU/内存，ComfyUI 采样吃 XPU；用时间片，不并发压满。
- **ComfyUI 环境隔离**：sidecar 用项目 venv；ComfyUI 节点只用 stdlib HTTP，不装 npux。
- **Qwen ConvRot**：私有量化格式，必须先按 `comfy_quant` 规则反量化；不直接把 U8/I8 喂 NPU。
- **速度预期**：SDXL 单步“秒级”而非“毫秒级”；首版不设交互门槛，报告真实 s/step。
- **范围控制**：不做全管线 NPU、不做视频扩散、不做训练、不逆向 vpux/驱动。

---

## 八、交付物

| 类型 | 文件/入口 |
|---|---|
| 总计划 | `docs/p11_p12_master.md`（本文） |
| P11 细节 | `docs/p11_compatibility.md` |
| P12 细节 | `docs/p12_comfyui.md` |
| 准入工具 | `bench/admission.py`、`bench/model_cards/*.json` |
| 9B | `bench/p11_qwen35_9b_stream.py`、`bench/p11_qwen35_9b_int8.py` |
| ASR | `bench/p11_cohere_asr.py` |
| ComfyUI 节点 | `comfyui/NPUXBridge/` |
| sidecar | `npux/comfy/server.py` |
| 图像对拍 | `bench/p12_sdxl_unet.py`、`bench/p12_sdxl_sample.py`、`bench/p12_qwen_image.py` |
| 工作流 | `comfyui/workflows/sdxl_npu.json`、`qwen_image_21_turbo_npu.json` |
| 回归/报告 | `bench/regression.py`、`docs/p11_report.md`、`docs/p12_report.md` |

---

## 九、前 10 个工程日的具体动作

1. **第 1–2 日**：写 `bench/admission.py`，先跑 12 个模型的严格 NPU + auto 两遍，
   产出 12 张 model card；同时起 ComfyUI sidecar 的 `/health` + dummy 节点。
2. **第 3–4 日**：从 ComfyUI SDXL checkpoint 导出 UNet 512 单桶 ONNX；
   在 XPU 上保存单步输入/输出，作为 NPU 对拍基线。
3. **第 5–7 日**：9B 单层 f16 编译 + 峰值探针；SDXL UNet 单步 NPU 编译。
4. **第 8–10 日**：过 G1/G3 门禁；过则继续 9B 32 层流式和 SDXL 512 采样，
   不过则按止损表切到 Cohere/Swin，不硬耗。

**第一周必须拿到两个硬结果**：一张可解释的 12 模型兼容性矩阵；
以及“9B 单层 + SDXL 单步”到底能不能上 NPU。后者决定第二阶段是继续图像垂直，
还是先回到兼容性主线补前端。

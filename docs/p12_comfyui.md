# P12 图像垂直：让 NPU 通过 ComfyUI 生图

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


> 定位：P12 是 P11 兼容性工程的第一个“应用垂直”，不是另一条主线。
> 目标不是“整条 ComfyUI 管线全 NPU”，而是 **UNet/DiT 的去噪主干跑 NPU，
> 文本编码与 VAE 先留在 XPU/CPU**，由 ComfyUI 负责工作流、采样调度和出图。
>
> 一句话：**先让 NPU 参与生图，再谈把更多节点搬上去；不承诺交互式速度。**
>
> **本文已并入总计划线程**：统一排期、依赖与 Stop/Go 门禁见 `docs/p11_p12_master.md`；
> 本文保留 C0–C5 的技术细节与验收数据。

---

## 一、现状（不是从零开始）

本机已有两套 ComfyUI：

| 目录 | 用途 | 关键模型 |
|---|---|---|
| `D:\ComfyUI_windows_portable_intel` | Intel XPU 便携版，Python 3.13，torch 2.13.0+xpu | SDXL 全量 checkpoint、Qwen-Image 2.1 Turbo INT8、Qwen3-VL 8B INT8 |
| `D:\ComfyUI for intel XPU` | 另一套 XPU 工作目录/测试 | fp16/int8/perf 测试素材 |

已确认的模型事实：

| 模型 | 文件 | 体积 | 结构/备注 |
|---|---|---|---|
| SDXL 全量 checkpoint | `NoobAI-XL-v1.0.safetensors` | 6.46GB | `model.diffusion_model` 2.567B 参数，f16 约 5.13GB；含 `conditioner` 双 CLIP 与 `first_stage_model` VAE |
| Qwen-Image 2.1 Turbo | `qwen_image_2.1_turbo_int8_convrot.safetensors` | 6.76GB | 680 个张量，U8/I8/F32/BF16 混合，带 `comfy_quant` 标记；私有 ConvRot INT8 格式 |
| Qwen3-VL 文本/视觉编码器 | `qwen3vl_8b_int8_convrot.safetensors` | 8.71GB | 8B 级，先留在 XPU/CPU，不搬 NPU |
| Qwen-Image 2.1 VAE | `qwen_image_2.1_vae_bf16.safetensors` | 0.63GB | 64 通道、16 倍压缩 latent；先留在 XPU |

**结论**：SDXL 是最合适的第一站：全量 checkpoint 自带文本编码器和 VAE，NPU 只需接 UNet；
Qwen-Image 2.1 是第二站，卡在私有 INT8 反量化和 8B 文本编码器，不适合作为首个验收。

---

## 二、为什么不能直接 `--device npu`

ComfyUI 的执行栈是 PyTorch + XPU，NPU 不是一个可用的 `torch.device`；把 ComfyUI 整体切到 NPU
需要重写 model management、attention、VAE 和采样器，成本远高于收益。可行的是：

```
ComfyUI（embedded Python 3.13，XPU）
  CheckpointLoaderSimple
  CLIP Text Encode（XPU）
  EmptyLatentImage
  NPUXSampler  ──HTTP/本地 socket──►  npux sidecar（项目 venv）
  VAEDecode（XPU）                          ├─ SDXL UNet blob / Qwen DiT blob
  SaveImage                                 └─ 只做去噪主干，不做 UI/工作流
```

**sidecar 架构**的理由：
- ComfyUI 的 Python 3.13 环境不装 `npux`、onnx、numpy 依赖，避免污染现有 XPU 环境；
- NPU 模型只编译一次，sidecar 常驻，ComfyUI 每次采样只传 latent/timestep/context；
- 传参很小：SDXL 512 的 latent `2×4×64×64` f16 约 128KB，context `2×77×2048` f16 约 630KB，
  单步通信开销可忽略；
- 出问题可单独重启 sidecar，不影响 ComfyUI 主进程。

**协议第一版**：JSON header + raw f16 tensor bytes（shape/dtype 显式），不引入 pickle；
接口 `GET /health`、`POST /load`、`POST /denoise`、`POST /sample`、`POST /shutdown`。

---

## 三、范围与验收口径

### 做

- **SDXL 512×512 / 1024×1024**：UNet 在 NPU，CLIP/VAE 在 XPU；ComfyUI 工作流出 PNG。
- **Qwen-Image 2.1 Turbo 1024**：DiT 在 NPU（依赖 P11 的 int8/反量化能力），
  文本编码器与 VAE 在 XPU；8 步 Turbo 出图。
- **质量对拍**：同一 seed、同一 sigmas，与 XPU 参考图比 LPIPS/SSIM，不只看“没崩”。
- **性能记录**：s/step、整图耗时、峰值内存；首版不设交互式速度门槛。
- **可解释失败**：UNet/DiT 编译失败时，报告哪类算子/哪段切分失败，能回退 XPU 出图。

### 不做

- 不承诺“ComfyUI 全管线 NPU”；文本编码器、VAE、ControlNet、LoRA 加载先留在 XPU。
- 不承诺 4096/8192 大图、视频扩散、多模型并发。
- 不为 Qwen 的 ConvRot 私有格式写“万能解析器”；只做该模型需要的反量化路径。
- 不改 ComfyUI 核心、不替换 torch、不逆向 XPU 内核。

### 验收指标

| # | 指标 | 口径 | 目标 |
|---|---|---|---|
| C1 | 单步数值 | SDXL UNet 单步 NPU vs torch，同输入 | latent cos ≥0.99，无 NaN |
| C2 | 512 出图 | 20 步 Euler/DDIM，CFG 5，固定 seed | 能出 PNG；LPIPS ≤0.05 或 SSIM ≥0.95（对 XPU 同 seed） |
| C3 | 1024 出图 | 20 步，固定 seed | 能出 PNG；LPIPS ≤0.08；耗时记录 |
| C4 | 稳定性 | 连续 3 张 | 无队列/内存错误；峰值内存 ≤12GB（SDXL） |
| C5 | Qwen Turbo | 8 步，1024，CFG 1 | 能出 PNG；LPIPS ≤0.08；峰值内存 ≤16GB |
| C6 | 工程隔离 | ComfyUI 环境 | 不新增 pip 依赖；sidecar 可独立重启 |

> 速度预期：SDXL UNet 2.57B、CFG batch 2，NPU 单步大概率在“秒级”而不是“毫秒级”；
> 首版目标是**能出图、数值对**，不是替代 XPU 的交互式生图。

---

## 四、工作包

### C0 桥接骨架（1–2 日）

- `comfyui/NPUXBridge/__init__.py` + `nodes.py`：自定义节点注册；
- `npux/comfy/server.py`：sidecar HTTP 服务；
- 节点：`NPUXLoader`（模型路径/分辨率桶）、`NPUXSampler`（latent、positive、negative、steps、cfg、seed）；
- 先用 dummy 后端验证 latent 往返、shape/dtype、错误传播；不碰 NPU。

验收：ComfyUI 里能加载节点、跑通“空 UNet”工作流，输出 shape 正确。

### C1 SDXL UNet 导出与单步对拍（3–5 日）

- 从 ComfyUI checkpoint 的 `model.diffusion_model` 导出 ONNX，**不走 diffusers**
  （当前 embedded 环境的 `diffusers` 与 `huggingface_hub` 版本冲突，`cached_download` 导入失败）；
- 静态桶：512（latent 64×64）、768（96×96）、1024（128×128）；CFG batch=2；
- 输入：`x`、`timesteps`、`context`、`y`（SDXL added_cond：text_embeds + time_ids）；
- 参考：同一 checkpoint 在 XPU 上跑单步，保存输入/输出张量；
- NPU 侧：`nf.load(..., device="npu")` 严格编译；失败则用 P11 的 coverage/plan 定位。

验收：单步 latent cos ≥0.99；记录编译耗时、峰值内存、单步耗时。

### C2 采样闭环与 512 出图（3–5 日）

- sidecar 实现 Euler/DDIM 采样（先固定 sigmas，不做复杂 sampler）；
- CFG：`eps = uncond + cfg * (cond - uncond)`；batch 2 或顺序两次；
- ComfyUI 节点返回最终 latent，接 `VAEDecode`（XPU）+ `SaveImage`；
- 用固定 prompt/seed 与 XPU 参考图对比；输出 workflow JSON。

验收：C2 达标；3 张连续稳定；记录整图耗时。

### C3 1024 与桶化（3–5 日）

- 1024 桶编译；检查 attention/GroupNorm/Conv 的 NPU 覆盖；
- 若 UNet 整图编译失败，按 P11 W3 切分：attention 或 up/down 段回退 XPU；
- 记录 512 vs 1024 的 s/step、内存、图像质量。

验收：C3 达标；切分版本不劣化 LPIPS。

### C4 Qwen-Image 2.1 Turbo（5–8 日，依赖 P11 int8）

- 用 `ComfyUI-QwenImage21-XPU` 的 `model_loader.py` 理解 `comfy_quant` / ConvRot 反量化规则；
  不直接把 U8/I8 原始权重喂 NPU；
- 两条路线：
  1. 反量化到 f16（约 13GB+），先验证 DiT 单步；
  2. 走 P11 W4 的 int8 权重直通，目标 6.76GB 常驻；
- 文本编码器 `qwen3vl_8b_int8_convrot` 留 XPU；VAE 留 XPU；
- 8 步 Turbo、CFG 1、1024 分辨率；与 XPU 参考图比 LPIPS。

验收：C5 达标；若 int8 直通失败，保留 f16 版本并标注“实验性、内存高”。

### C5 VAE/文本编码器上 NPU（可选，后置）

- 先做 VAE decoder 单步对拍；SDXL VAE 0.3B、Qwen VAE 0.63GB，内存压力小于 UNet；
- 文本编码器（CLIP/Qwen3-VL 8B）暂不搬：Qwen3-VL 8B 太大，收益低；
- 只有 C2/C4 稳定后才做，避免同时引入两个变量。

---

## 五、里程碑与顺序

| 里程碑 | 工作量 | 内容 | 门禁 |
|---|---|---|---|
| M12-0 桥接 | 1–2 日 | sidecar + dummy 节点 | latent 往返正确；ComfyUI 不污染 |
| M12-1 单步 | 3–5 日 | SDXL UNet 导出 + NPU 单步 | cos ≥0.99；内存/耗时记录 |
| M12-2 512 出图 | 3–5 日 | 20 步闭环 + ComfyUI 工作流 | C2 达标；3 张稳定 |
| M12-3 1024 | 3–5 日 | 1024 桶/切分 | C3 达标 |
| M12-4 Qwen Turbo | 5–8 日 | ConvRot 反量化 + DiT NPU | C5 达标；依赖 P11 int8 |
| M12-5 收口 | 2–3 日 | 文档、workflow、报告 | 可复现；失败有回退 |

**总投入约 17–28 个有效工程日**，其中 M12-1 是“NPU 到底能不能做扩散去噪”的判生死点。
若单步 cos 上不去或编译时间不可接受，立即停在“SDXL 单步实验”，不进入整图采样。

---

## 六、风险与止损

| 风险 | 概率 | 影响 | 止损 |
|---|---|---|---|
| UNet 图太大，vpux 编译超时/失败 | 中 | M12-1 失败 | 按 block 切分，先编译 down/mid/up 三段；仍失败则回退 XPU |
| attention/GroupNorm 数值不达标 | 中 | 图像脏 | 单步逐段对拍；必要时 attention 回退 XPU |
| CFG batch=2 内存不够 | 中 | 1024 跑不了 | 顺序跑 cond/uncond，时间换内存 |
| 采样器实现与 ComfyUI 不一致 | 高 | LPIPS 偏差被误判 | 固定 sigmas，先用 Euler；与 XPU 同 seed 对拍 |
| Qwen ConvRot 反量化不匹配 | 高 | DiT 输出错 | 先反量化到 f16 验证；int8 直通单独立项 |
| Qwen3-VL 8B 文本编码器太大 | 高 | 不能全 NPU | 明确留 XPU；不承诺全管线 |
| ComfyUI Python 3.13 依赖冲突 | 低 | 节点装不上 | sidecar 分离；节点只用 stdlib HTTP |
| 速度远低于 XPU | 高 | “能出图”但不可交互 | 首版不设速度门槛；报告真实 s/step，标注实验性 |

---

## 七、交付物

| 类型 | 路径/入口 |
|---|---|
| 计划 | `docs/p12_comfyui.md`（本文） |
| ComfyUI 节点 | `comfyui/NPUXBridge/`（`__init__.py`、`nodes.py`） |
| sidecar | `npux/comfy/server.py` |
| SDXL 导出/对拍 | `bench/p12_sdxl_unet.py`、`bench/p12_sdxl_sample.py` |
| Qwen 导出/对拍 | `bench/p12_qwen_image.py` |
| 工作流 | `comfyui/workflows/sdxl_npu.json`、`qwen_image_21_turbo_npu.json` |
| 报告 | `docs/p12_report.md`（真实 cos/LPIPS/s per step/内存） |

---

## 八、与 P11 的关系

- P11 是“能不能接陌生模型”的通用兼容层；P12 是它的第一个图像应用。
- P12 复用 P11 的：桶化、coverage、切分/回退、blob 缓存、失败码。
- P12 反哺 P11 的：大图静态桶、CFG batch、ConvRot 私有量化、VAE/DiT 算子覆盖。
- 顺序：P11 W0（准入矩阵）之后即可并行起 M12-0/M12-1；M12-4 必须等 P11 W4（int8 直通）。

**第一块砖**：先写 sidecar + dummy 节点，再导出 SDXL UNet 单步。
单步不过，不谈整图；单步过了，512 出图就是工程问题，不是可行性问题。

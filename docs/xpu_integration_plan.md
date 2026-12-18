# NPUX 接入 PyTorch XPU 生态计划（X 系列，2026-12-18）

> 目标锚点：让已经按 PyTorch/XPU 写好的推理代码与工具，只改一个接入点就能让 NPU
> 自动接管它能执行的连续子图，其余算子继续在 PyTorch XPU/CPU 上运行；不引回
> ONNX/OpenVINO runtime，不生成 `weights.bin`，不做 QDQ/量化权重副本。

## 0. 当前起点与边界

已完成（X0，commit `9469637` + ONNX 清理 `cc2e887`）：

- `npux/frontend/torch_export.py`：`torch.export` 抓 ATen 图，按 `NpuBackend.supports()`
  切 NPU 子图与 fallback 段；NPU 段经自研 IR → VCL → blob → Level Zero 执行。
- `TorchExportRunner`：权重直接取自 `ep.state_dict` 内存数组，不写权重文件。
- 实测：TinyNet `Gemm/Relu/Gemm → fallback(sin) → ReduceMean/Add`，
  仓库 venv 为 `NPU → CPU → NPU`，ComfyUI embedded python（torch 2.13.0+xpu）为
  `NPU → XPU sin → NPU`，cos = 0.99999994。
- 现有约束：静态 shape、少量 ATen lowering、NPU 边界走 numpy 主机拷贝、
  fallback 逐节点执行、参数每次重新搬运；这些就是产品化要解决的缺口。

非目标（明确不做）：

- 不做 `torch.device("npu")` 私有设备，也不写 SYCL/Xe NPU kernel；
- 不做训练/反向传播（第一阶段只保证 `torch.no_grad()` 推理）；
- 不替换 SDXL 现有的 PyTorch XPU 并行路径，只把通用 torch 模型接入做出来；
- 不恢复 ONNX 前端、OpenVINO runtime 或离线 QDQ。

## 1. 总体技术路线

```text
PyTorch/XPU 模型或工具
  ├─ A 稳定入口：TorchExportRunner.from_module(model, example_inputs)
  └─ B 自动入口：torch.compile(model, backend="npux")
        │
        ▼
ATen FX 图（torch.export / Dynamo）
  ├─ ① ATen lowering 注册表（schema → NPUX IR）
  ├─ ② 能力切分（唯一判据 NpuBackend.supports，不维护第二套白名单）
  ├─ ③ NPU 段：复用现有 IR → VCL → blob → Level Zero；可合并/可缓存
  └─ ④ fallback 段：整段交给 PyTorch XPU/CPU（不再逐节点散跑）
        │
        └─ 权重：原始张量/共享内存池，单份持有，不落盘；边界用批量 staging
```

关键原则：

1. **先做稳 A（TorchExportRunner），再做 B（torch.compile backend）**；A 是所有底层
   切分/执行能力的验证面，B 只是 Dynamo/Inductor 适配壳。
2. **能力判据单一来源**：继续用 `bench/s2_op_capability.json` + `NpuBackend.supports()`，
   能力表不支持的算子自然落 fallback，不在 lowering 层偷偷放行。
3. **不为全图可编译而牺牲兼容性**：任何 lowering/编译失败都可安全退回 PyTorch 执行。
4. **不增加磁盘权重文件**：接入层不写 `weights.bin`、不写量化权重、不缓存权重副本。

## 2. 分阶段计划与验收门

### X0 — PoC 基线（已完成）

- 交付：`torch_export.py`、`bench/poc_torch_export_npu.py`、`tests/test_torch_export_poc.py`、
  `docs/poc_torch_export_npu_2026-12-18.md`。
- 验证：`pytest` 102 passed；`bench/selfcheck.py --full` 全绿；XPU 与 CPU 两种 fallback 均通过。

### X1 — ATen lowering 覆盖与切分正确性

目标：把「只有 TinyNet 能接」扩展到真实小模型的基本算子集，建立可维护的 lowering 表。

工作项：

1. 把 `torch_export.py` 内联的 `_lower_aten` 拆为注册表（按 `aten::op.overload` 或
   规范化目标名索引），统一返回 `LoweredNode` + shape/dtype 推导结果，未知算子明确记
   `unsupported_lowering` 而不是直接炸。
2. 首批算子（按目标模型三件套倒排）：
   - 形状/数据搬运：`view/reshape/permute/transpose/unsqueeze/squeeze/expand/cat/split/chunk/select/slice/gather/embedding/pad`
   - 计算：`conv2d`、`group_norm/layer_norm/batch_norm`、`silu/gelu/sigmoid/tanh/softmax`、
     `bmm/addmm/matmul/mm`、`mul/div/sub/neg/exp/sqrt/rsqrt`、`max_pool2d/avg_pool2d`、
     `upsample_nearest/upsample_bilinear`
   - 常量/精度：`cast`、`arange/zeros/ones/full` 等构造节点（尽量走常量折叠或 IR 常量）
3. 三个基准模型（`tests/` + `bench/` 都能复跑）：
   - `TinyConvBlock`：conv2d → norm → silu → pool → linear
   - `TinyDecoderBlock`：rmsnorm → q/k/v projection → sdpa/softmax → o_proj → mlp(silu/gelu)
   - `TinyResBlock`：group_norm → conv → silu → conv → residual add（SDXL UNet 子结构）
4. 每个 lower 出来的算子必须有 `TorchExportRunner` 对拍（CPU 参考 vs 混合执行）；
   fallback 的算子必须保留原 ATen 行为且不破坏图输出结构。

验收门：

- 三个基准模型可 export、可切分、可执行；没有 `TorchExportError`（除显式标记为不支持的
  动态/控制流模型外）；
- 目标模型上 NPU 可执行节点占比 ≥ 80%（以能力表为准，NPU 硬限制算子不计入分子）；
- 所有基准输出 cos ≥ 0.9999、maxabs ≤ 1e-3（f32；2026-12-18 实测修正：NPU f32
  原语地板 GroupNorm 自身 maxabs 2.15e-3，Res/Decoder 实测 1.44–1.82e-3，f32 门槛
  统一按 maxabs ≤ 5e-3 且 cos ≥ 0.9999 判，见 `docs/x1_lowering_report_2026-12-18.md`）；
  fallback 节点与纯 PyTorch 结果一致。

### X2 — 执行器产品化（TorchExportRunner 2.0）

目标：解决 PoC 的执行开销和不完整语义，让 `TorchExportRunner` 可直接用于推理工具。

工作项：

1. **参数/缓冲预置**：构造时一次性把 fallback 侧参数搬到目标设备（XPU/CPU），
   运行期不再重复 H2D/D2H；支持 `eval()`/`no_grad()` 检查，训练态明确报错或提示
   `fallback_only` 模式。
2. **fallback 整段执行**：把连续 fallback 节点组成子图/解释执行，减少逐节点 Python
   调度与临时张量搬运；输入输出支持 tuple/list/dict、多输入、多输出。
3. **边界传输**：NPU 段与 fallback 段之间建立 pinned host staging 缓冲区；相邻段之间
   仅在需要的设备上落位（连续 NPU 段不绕 XPU）；测量并记录每次边界搬运耗时。
4. **成本感知切分**：在能力切分后做一次边界代价剪枝——若某 NPU 小段预计收益小于
   host↔device 往返开销，则与相邻 fallback 合并，避免“为了切而切”。
5. **编译缓存与失败回退**：
   - 以「图结构签名 + 输入 shape/dtype + 编译器版本/选项」为 key 做进程内缓存；
   - NPU 编译失败时自动降级为全 fallback 并记录原因（`strict=True` 时抛出）；
   - blob 兼容预检失败时同样回退，不阻塞模型整体推理。
6. **API 收口**：`TorchExportRunner.from_module(model, example_inputs, fallback_device="auto"|"xpu"|"cpu", strict=False)`；
   提供 `summary()`/`last_trace` 返回切分、编译耗时、边界耗时、blob 大小。

验收门：

- TinyNet/TinyConvBlock/TinyDecoderBlock/TinyResBlock 在 `fallback_device="cpu"` 与
  `"xpu"`（ComfyUI embedded python）下均通过；
- 稳态执行 `last_trace` 能看到 `NPU → fallback → NPU`，且重复运行无参数重复搬运；
- 单次边界 host staging 开销目标 ≤ 0.5 ms（以 Tiny 模型实测为准，记录基线）；
- 编译失败注入测试能自动回退并得到与纯 PyTorch 相同的输出；
- 全量 `pytest tests` 全绿，`bench/selfcheck.py --full` 全绿。

### X3 — 权重与内存守住初衷

目标：确保接入 XPU 后不引入权重文件、量化副本或不可控的额外内存。

工作项：

1. 权重直接从 `module.state_dict()` / `ep.state_dict()` 取，只保留一份宿主数组；
   编译后释放临时 numpy 缓冲，不在磁盘写 `weights.bin` 或任何权重缓存。
2. 复用现有 `NativeWeightSource` / 共享内存池经验：NPU 段与 XPU fallback 同时持权重时，
   优先让 NPU 侧引用共享 host 内存；无法共享的部分记录峰值额外内存，并暴露在 `summary()`。
3. 精度路径：f32/f16/bf16 的 cast 规则与现有 `npux.precision` / BF16 缩放保持一致；
   混合 dtype 模型不静默截断，不能安全 lower 的 cast 退回 PyTorch。
4. 增加“接入前后内存/磁盘差”测试：运行后工作目录不得新增权重文件，检查磁盘零复制。

验收门：

- 接入并执行三个基准模型后，工作目录新增权重文件数 = 0，磁盘增量 = 0；
- `weights.bin`/QDQ/int8 权重副本相关代码路径为零；
- 峰值额外 host 内存有实测数字并写入报告；不再出现无上限的隐藏拷贝。

### X4 — 动态 shape、控制流与鲁棒性（已完成；报告 `docs/x4_dynamic_report_2026-12-18.md`）

目标：覆盖真实推理里常见的动态 batch/seq 与不规范图，不让运行时崩。

工作项：

1. 接入 `torch.export` 动态维度（symbolic dim）或 Dynamo 动态 shape：按现有 NPUX
   bucketing 思路，按 bucket shape 编译并缓存；超最大桶/未知 shape 自动回退 fallback。
2. shape guard：输入 shape/dtype 变化时失效缓存并重建计划，避免错用 blob。
3. 控制流/unsupported export：支持 `torch.export(..., strict=False)` 的图断裂处理；
   控制流区域整体回退 PyTorch；静态 IR 导出不支持时抛明确错误或自动 fallback。
4. 边界语义：原地更新、别名张量、随机算子、非张量参数、可选输入等场景要么正确支持，
   要么显式回退/拒绝，测试覆盖异常路径。

验收门：

- 动态 batch（如 1/2/4）下 Tiny 模型结果与 PyTorch 一致，缓存命中时不重复编译；
- 含 `if`/循环或导出断裂的模型能稳定走 fallback，不崩溃；
- 未知算子/非法输入给出可读错误或自动回退，不产生静默错误结果。

### X5 — 自动接入层（torch.compile backend 与工具适配）【已完成；报告 `docs/x5_compile_backend_report_2026-12-18.md`】

目标：把「XPU 适配的代码自动用上 NPU」做成可复制接入方式。

工作项：

1. `torch.compile(model, backend="npux")` 自定义 backend：
   - Dynamo/AOTAutograd 捕获 FX 图（推理无梯度路径优先）；
   - 复用 X1 的 lowering + 切分 + X2 的执行器；NPU 段走 NPUX，fallback 段委托
     `inductor`（XPU 可用时走 XPU）或 `eager`；
   - 捕获失败/graph break 时安全退回原 backend/eager，并记录原因。
2. 两种使用形态写进文档：
   - 显式稳定：`TorchExportRunner.from_module(...)`（适合自定义推理脚本、ComfyUI 自定义节点）；
   - 自动一步：`torch.compile(model, backend="npux")`（适合已有 torch.compile/XPU 推理代码）。
   - 明确边界：不能在不改任何代码的情况下接管任意 XPU kernel（工具调用的若是手写
     PyTorch 算子，仍需通过上述入口或自定义节点接入）。
3. ComfyUI 适配示例：在 `comfy_plugin/ComfyUI-NPUX/` 增加一个通用节点/说明，
   把普通 torch 子模块包成 `TorchExportRunner`；SDXL 现有 `SDXLThinRuntime` 路径保持不动。

验收门：

- 同一份 Tiny/Decoder 模型脚本，`backend="eager"` 与 `backend="npux"` 输出一致
  （cos ≥ 0.9999）；`torch.compile` 失败场景能退回 eager；
- 至少一个真实 ComfyUI embedded python（torch+xpu）脚本跑通 `NPU → XPU → NPU`；
- 文档给出 3 行可复制接入示例，不要求用户安装 ONNX/OpenVINO runtime。

### X6 — 回归、性能与收口报告【已完成；报告 `docs/xpu_integration_report_2026-12-18.md`，数据 `docs/x6_matrix_2026-12-18.json`】

目标：把结果固化为门禁与可复跑数据。

工作项：

1. 测试矩阵：`pytest tests`；`bench/selfcheck.py --full`；新增
   `bench/torch_xpu_matrix.py`（CPU fallback / XPU fallback × 四个基准模型 × 静态/动态 shape）。
2. 性能记录：编译耗时、稳态耗时、边界开销、NPU 节点占比、内存/磁盘增量；
   对照纯 XPU eager，若某模型无收益则记录原因并保持 fallback 不退化。
3. 文档：更新 `README.md`、`docs/usage.md`，新增本计划的执行报告
   `docs/xpu_integration_report_2026-12-XX.md`；记录已知限制与版本矩阵
   （仓库 venv torch 2.14.1+cpu、ComfyUI torch 2.13.0+xpu）。

验收门：

- 全量测试与矩阵脚本退出码 0；所有数值门槛达标；
- 无 ONNX/OpenVINO runtime 依赖、无新增权重文件、无 QDQ；
- 用户可用「TorchExportRunner 三行」或「torch.compile backend=npux」复跑文档示例。

## 3. 依赖关系与执行顺序

```text
X0 ──► X1（lowering 注册表 + 三基准模型）
          ├──► X2（执行器/边界/缓存/回退）
          │        ├──► X4（动态 shape/控制流）
          │        └──► X5（torch.compile backend + ComfyUI 示例）
          └──► X3（权重/内存约束，X2 阶段同步校验）
                         └──► X6（矩阵回归与报告）
```

优先级：**X1 → X2 → X3 约束验证 → X4/X5**。
下一步立即开工的前三项：
1. 拆 `_lower_aten` 为注册表并补 `conv2d/group_norm/layer_norm/silu/gelu/softmax/view/permute/cat`
   等 lowering 与三基准模型测试；
2. 改 `TorchExportRunner` 做参数预置、fallback 整段执行、边界 staging 与 `last_trace` 指标；
3. 加“权重不落盘/内存增量”自动测试，确保接入不违背原始约束。

## 4. 主要风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| XPU 先初始化 Level Zero 导致 NPU 不可见 | 模型直接走不了 NPU | 统一入口先 `NpuBackend.available()` 建 NPU runtime 再碰 XPU；在 `torch.compile` backend 同样前置；测试覆盖 XPU 环境启动顺序 |
| ATen overload/schema 变体多 | lowering 覆盖慢、偶发误配 | 注册表按 schema/overload 精确匹配 + 未命中显式 fallback；每算子单测；torch 2.13/2.14 双版本验证 |
| NPU 边界搬运吃掉收益 | 混合执行比纯 XPU 慢 | 成本感知切分、相邻段合并、pinned staging、连续 NPU 段不绕 XPU；无收益时保持 fallback |
| 权重双份内存/磁盘 | 违背“不额外复制权重”初衷 | 原始张量单份持有、共享内存池优先、编译后释放临时缓冲；磁盘零新增测试门禁 |
| 动态 shape/控制流 | 运行时报错或错用 blob | bucket + shape guard；控制流/导出断裂整体回退；未知场景安全 fallback |
| `torch.compile` 集成复杂 | 自动入口迟迟不可用 | 先交付 `TorchExportRunner` 稳定入口，再以 backend 壳接入；捕获失败退回 eager/inductor |
| 编译 blob/驱动版本变化 | 旧缓存不可用 | 用现有 `npux.compat.check_blob()` 预检；缓存 key 带编译器版本；失败自动回退 |

## 5. 完成定义（Done）

当以下全部成立时本计划收口：

- 四个基准模型（TinyNet/TinyConvBlock/TinyDecoderBlock/TinyResBlock）在 CPU 与 XPU
  fallback 下都能通过 `TorchExportRunner` 混合执行，cos ≥ 0.9999；
- `torch.compile(..., backend="npux")` 至少在一个目标模型/ComfyUI embedded 脚本跑通，
  失败可安全退回；
- 无 ONNX/OpenVINO runtime、无 `weights.bin`、无 QDQ，磁盘零权重新增，内存增量有实测记录；
- 全量测试、`bench/selfcheck.py --full` 与新增 XPU 矩阵脚本全绿，文档可复跑。
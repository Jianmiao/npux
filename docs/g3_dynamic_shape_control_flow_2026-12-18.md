# G3 动态 shape 与控制流收口（2026-12-18）

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


## 结论

G3 三项验收全部通过：Swin-T 真实 ONNX 整图折叠后输出 `(1,1000)` 且与 `onnx.reference.ReferenceEvaluator` 对拍一致；
动态 batch / seq 通过 `OnnxBucketRuntime` 按桶懒编译与输出裁回；If / Loop / Scan 控制流在静态编译期显式拒绝，
由 `ControlFlowFallbackRuntime`（CPU 参考执行器）兜底并记录回退策略，不留隐式崩溃路径。
全量 `pytest tests` **111 passed**（G2 基线 107 + G3 新增 4）。

## 1. Swin-T shape 链修复

根因与修复：

- `npux/ir/fold.py`：常量折叠写入 `graph.weights` 时同步登记 `shapes/dtypes`（`_record_const`）；
  `Shape` 节点输入是常量时优先取 ndarray 的 `.shape`；`_FOLDABLE` 增加 `Range`、`ScatterND`（支持 none/add/mul/max/min 与负索引取模），
  覆盖 Swin 的窗口索引链。
- `npux/frontend/shapes.py`：补齐 `Equal/Greater/Less/Not/Where/GlobalAveragePool/GlobalMaxPool/Flatten` 形状传播（Flatten axis 支持负值）。
- `npux/frontend/onnx_frontend.py`：`fold_static` 与 `propagate` 交替迭代（最多 64 轮折叠 + 3 次传播）直到不再变化；
  折叠完成后用最终 shape 表同步 `graph.outputs` 并清理不再被引用的死常量；标量输入 shape `()` 不再被误判为缺 shape；
  新增 `input_shapes`（完整 shape / 按轴 dict / 按符号名 dict）与 `symbols` 固化动态维，缺失时错误提示给出分桶入口。
- `npux/backends/cpu/executor.py`：新增 `Not`；`Reshape` 的 shape 输入用 `np.ravel()` 兼容 `(N,1)` 常量。

实测（`bench/artifacts/wild/swin_t.onnx`，输入 `(1,3,224,224)`）：

| 指标 | 数值 |
|---|---|
| 原始节点 / 折叠后 op | 3608 → 682（folded=2926，shape_filled=555） |
| bad shapes | 0；输出 `(1,1000)` |
| `export_ir(weight_dtype="float16")` | 通过 |
| CPU load / compile / run | 0.74s / 0.01s / 0.22s |
| vs ReferenceEvaluator | maxabs=3.129e-7，cos=0.99999988，argmax 41=41（参考 1.34s） |

## 2. 动态 batch / seq 分桶

- `OnnxFrontend.load/load_proto(..., input_shapes=None, symbols=None)` 支持整图维度固化；
  未固化直接加载动态输入会报错并提示用 `input_shapes` / `symbols` / `OnnxBucketRuntime`。
- 新增 `npux/frontend/onnx_dynamic.py::OnnxBucketRuntime`：解析输入 `dim_param` 符号，`buckets` 支持按符号 dict（多符号）或 list（单符号），
  未指定桶时取 ≥ 实际大小的最小 2 的幂；按桶懒编译 `OnnxFrontend` + `CpuCompiled`，输入沿动态轴补零，输出按 `dim_param` 裁回实际大小；
  统计 `stats`（compiles/runs/bucket_hits/overflow/last_buckets）与 `last_record`，桶上限溢出抛明确 `ValueError`。
  当前限制：仅 `device="cpu"`；输入共享同一符号必须同大小；LLM attention mask 场景仍走 `npux.llm` 专用桶会话。

| 探针 | 输入 | 桶 | 输出 | vs ReferenceEvaluator | 统计 |
|---|---|---|---|---|---|
| `bench/probe_models/dyn_batch.onnx` | `(3,16)`，x shape `['b',16]` | 4 | `(3,16)` | maxabs=0.0 | compiles=1，runs=2；b=5 报“超过最大桶 4” |
| `bench/artifacts/dynamic_probe/addone_dyn.onnx` | `(1,5,64)`，seq 动态 | 8 | `(1,5,64)` | maxabs=0.0 | seq=3 自动落桶 4，compiles=2，runs=3；seq=9 报超上限 |

## 3. 控制流显式拒绝 + 切段回退

- `npux/frontend/onnx_frontend.py`：定义 `CONTROL_FLOW_OPS=("If","Loop","Scan")` 与 `ControlFlowNotSupportedError(ValueError)`；
  加载时记录 `graph.meta["control_flow"]`（节点清单、`compile="rejected"`、切段策略、CPU 回退说明），加载本身不崩。
- `npux/frontend/ir_export.py::export_ir` 与 `npux/backends/cpu/__init__.py::CpuCompiled`：遇到控制流显式抛 `ControlFlowNotSupportedError`（中文提示，列出算子）。
- 新增 `npux/frontend/control_flow.py`：`detect_control_flow`、`fallback_plan`、`ControlFlowFallbackRuntime`；
  回退运行时用 `onnx.reference.ReferenceEvaluator`（纯 numpy 参考执行，不依赖 OpenVINO/ONNX Runtime）执行整张含控制流图，
  `plan()`/`stats`/`records` 明确记录 `fallback_from=npux_static_compile`、`fallback_to=onnx.reference.ReferenceEvaluator`、`fallback_reason=control_flow:If|Loop`。
- `npux/capability.py`：登记 `If/Loop/Scan` 为 `REJECT`（静态整图拒绝，切段回退 CPU），`table_text` 类别顺序含 `REJECT`。
- 测试 `tests/test_g3_shape_control.py` 构造真实 If（then Add / else Sub）与 Loop 模型：显式拒绝通过，回退执行与 ReferenceEvaluator 结果一致（If cond True/False 均对齐，Loop 迭代返回一致）。

## 4. 改动的文件

`npux/ir/fold.py`、`npux/frontend/shapes.py`、`npux/frontend/onnx_frontend.py`、`npux/frontend/onnx_dynamic.py`、
`npux/frontend/control_flow.py`、`npux/frontend/ir_export.py`、`npux/backends/cpu/executor.py`、`npux/backends/cpu/__init__.py`、
`npux/capability.py`、`tests/test_g3_shape_control.py`。

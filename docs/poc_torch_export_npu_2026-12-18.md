# PoC：torch.export 图切分接入 NPU + PyTorch XPU 回退（2026-12-18）

> **ONNX 清理历史记录**：本文含清理前的实验记录；ONNX 前端、`.onnx` 资产与相关 bench 已于 2026-12-18 全部移除，当前口径见 `README.md` 与 `docs/usage.md`。


## 验证目标

用户要“踩在 GPU/PyTorch 生态上，让 NPU 真正接入 XPU”。本 PoC 不做
`torch.device("npu")` 私有后端，也不把 NPU 伪装成能跑 SYCL/Xe kernel 的设备，
而是走 PyTorch 图生态：

```text
nn.Module
  └─ torch.export.export()
       └─ ATen FX 图
            ├─ NPU 能接的连续子图 → NPUX IR → VCL 编译（内存 blob）→ NPU 执行
            └─ 其余算子           → 原 ATen 算子直接在 PyTorch 执行
                                     fallback_device=auto 时优先 XPU，其次 CPU
```

切分判据直接用现有 `NpuBackend.supports()`（QueryNetwork + VCL 真编译能力表），
不引入第二套手写白名单。

## 新增内容

- `npux/frontend/torch_export.py`
  - `partition_exported(ep)`：扫描 `torch.export.ExportedProgram` 的 ATen 图，
    把节点下沉成 NPUX IR（目前支持 linear/addmm/mm/matmul/relu/add/sub/mul/div/mean），
    按能力表切成 `npu` / `fallback` 连续段，生成 NPUX `Graph`。
  - `TorchExportRunner`：编译 NPU 段并执行；NPU 段之间、之外的 fallback 节点
    用原 `node.target(*args, **kwargs)` 在 `torch.device("xpu")` 或 CPU 上执行。
  - 权重来自 `ep.state_dict`，以 numpy 内存数组挂进 IR `Graph.weights`，全程不写
    `weights.bin` 或任何新权重文件；不涉及 QDQ / OpenVINO / ONNX Runtime。
- `npux/frontend/__init__.py`
  - ONNX 前端改为按需懒加载：`import npux.frontend.torch_export` 不再被迫依赖
    `onnx` 包，这样在 ComfyUI 的 XPU Python 环境里也能直接跑 torch 前端。
- `bench/poc_torch_export_npu.py`：可复现小模型端到端验证脚本。
- `tests/test_torch_export_poc.py`：切分、权重不落盘、NPU+CPU 混合执行对拍。

## PoC 模型与切分结果

`TinyNet`：`fc1(8→16) → ReLU → fc2(16→4)`，再与 `mean(sin(x), dim=-1, keepdim=True)`
相加。`aten.sin` 当前不在 NPU 能力表里，因此触发真实回退：

```text
[npu#0] linear, relu, linear_1 (Gemm, Relu, Gemm)
[fallback→xpu#0] sin (sin: IR Sin 未通过 NPU 能力表)
[npu#1] mean, add (ReduceMean, Add)
```

- NPU 段 0 输出 `linear_1`，回退段算 `sin`，NPU 段 1 读入 `sin` 与 `linear_1`
  算 `ReduceMean` + `Add`。
- 实际执行 trace 为 `NPU → XPU/CPU → NPU`，证明 NPU 子图与 PyTorch 生态
  可以在同一张导出图上混合运行，而不要求全图都能上 NPU。

## 实测结果

### 1) 仓库 venv（torch 2.14.1+cpu，fallback=CPU）

命令：

```powershell
.\.venv\Scripts\python.exe bench\poc_torch_export_npu.py
```

结果：

- 切分：`NPU(3 算子) → CPU(sin) → NPU(2 算子)`
- NPU 编译：seg#0 138.4 ms（blob 0.067 MB），seg#2 85.1 ms（blob 0.080 MB）
- 稳态执行：NPU 0.56 ms → CPU sin 0.06 ms → NPU 0.58 ms
- 输出 `(2, 4)` on CPU；`max|Δ| = 2.105e-04`，`cosine = 0.99999994`
- `exported vs eager max|Δ| = 0`，重复执行差异 `0`
- `POC OK`

### 2) ComfyUI embedded Python（torch 2.13.0+xpu，真实 XPU fallback）

命令：

```powershell
D:\ComfyUI_windows_portable_intel\python_embeded\python.exe bench\poc_torch_export_npu.py --fallback-device auto
```

结果：

- `torch.xpu.is_available() = True`，`auto` 解析为 `xpu:0`
- 切分同上：`NPU → xpu:0 → NPU`
- NPU 编译：seg#0 126.8 ms（0.067 MB），seg#2 87.8 ms（0.080 MB）
- 稳态 trace：NPU `linear/relu/linear_1` 0.55 ms → **XPU `sin` 0.19 ms** → NPU `mean/add` 0.53 ms
- 输出 `(2, 4)` on **`xpu:0`**；`max|Δ| = 2.105e-04`，`cosine = 0.99999994`
- `POC OK`

### 3) 测试

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_torch_export_poc.py -q
```

3 passed；全量 `pytest tests` 为 **107 passed**（无新增失败）；
`bench/g6_matrix.py --reps 1` 仍为 **24/24 ALL GREEN**（60.43s）。

## 关键发现 / 限制

1. **NPU runtime 初始化顺序（重要）**：在带 XPU 的 torch 环境里，
   `torch.export.export` 可能先触发 XPU/Level Zero 以 GPU-only 方式初始化，
   之后 `zeInit(0)` 不再枚举 NPU driver，表现为
   `没有找到带 ZE_extension_graph 的 NPU 驱动`。
   `TorchExportRunner.from_module` 已处理：先 `NpuBackend().available()` 建好
   NPU runtime，再 `torch.export.export`。若直接传已导出的 `ExportedProgram`，
   调用方需在触发 XPU/导出前先初始化 NPU runtime。
2. **权重路径**：PoC 只用 `ep.state_dict` 的原始张量，在内存里作为 NPU IR 常量
   编译；没有生成 `weights.bin`，也没有 int8 副本（QDQ 已删除）。
3. **跨设备边界**：PoC 在 NPU 段边界使用 numpy 主机拷贝（XPU fallback 时会
   多一次 CPU↔XPU 搬运）；正式接入应换成共享内存池 / XPU staging，避免边界拷贝。
4. **范围**：静态 shape、少量 ATen lowering 规则；动态 shape 需接现有 bucketing
   或走 fallback；fallback 目前逐节点调用原 ATen target，后续可整段打包成
   PyTorch 子图或 `torch.compile` backend。
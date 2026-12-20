# Z1：零编译运行时（全新未见架构首次 0 编译）

**日期**：2026-12-20  
**目标**：模型加载/首次推理路径完全不调用 VCL 编译器——不是「同拓扑换权重零编译」，而是新拓扑首次运行也 0 编译。  
**前提确认**：开发/打包阶段允许一次性预编译固定通用算子内核库；用户侧只加载 manifest + blob，不出现编译耗时。

## 1. 架构

```text
模型（任意新架构）
   │  torch.export / ATen lowering / IR
   ▼
npux.ir.Graph  ──►  npux.zero_runtime.ZeroCompileRuntime
                         │  ① 按算子 kind 查 manifest（预编译通用内核）
                         │  ② host 侧 tiling / 维度分块 / 权重作为运行期端口
                         │  ③ 组合调用 zero.Graph.run（Level Zero NPU）
                         ▼
                 artifacts/zero_kernels/*.blob
                 （开发期 bench/build_zero_kernels.py 生成一次）
```

- 用户侧模块 `npux/zero_runtime.py` 只依赖 `numpy` 与 `npux.zero`（Level Zero 执行器），**不 import `npux.vcl`，不调用任何 Compiler**。
- `npux/__init__.py` 的 VCL 符号已改为延迟导入：`import npux.zero_runtime` 时进程内不会出现 `npux.vcl`。
- 内核的权重/偏置全部是 blob 的**运行期输入端口**，不是编译进 ConstIO 的常量；换任意权重不需要重编。
- 任意新拓扑由 host 调度器把 IR 算子拆成固定 tile 的内核调用；维度不匹配时用零填充到 tile 边界，输出时裁掉填充。

## 2. 开发期内核库（预编译产物）

构建命令：

```powershell
.\.venv\Scripts\python.exe bench\build_zero_kernels.py
```

当前 10 个固定形状 f32 内核（tile=64），总大小 **934,776 B（0.89 MiB）**，开发期总编译耗时 **5.288 s**：

| kind | 内核 | 输入形状（权重均运行期输入） | 输出 |
|---|---|---|---|
| linear | MatMul + Add | x[1,64], w[64,64], b[1,64] | y[1,64] |
| add / sub / mul | 逐元素二元 | a[1,64], b[1,64] | y[1,64] |
| relu / silu / sigmoid / tanh | 逐元素一元 | x[1,64] | y[1,64] |
| softmax | Softmax(axis=1) | x[1,64] | y[1,64] |
| layernorm | LayerNormalization(axis=-1, eps=1e-5) | x[1,64], scale[64], bias[64] | y[1,64] |

产物目录 `artifacts/zero_kernels/`（manifest.json + 10 个 .blob，带 sha256 校验；`artifacts/` 按仓库规则不入库）。

运行时覆盖：
- 任意 `MatMul`/`Gemm` 维度：K/N 任意，按 64 tile 循环；K 方向用「上一次部分和当 bias 传给下一 tile」在内核里累加，不在 host 做矩阵算术；支持 bias（标量 / `[N]` / 逐行）与 `transA/transB` 布局转置。
- `Add`/`Sub`/`Mul` 支持 numpy 广播后逐元素分块；`Relu/Silu/Sigmoid/Tanh` 任意元素数分块。
- `LayerNormalization`/`Softmax` 当前只覆盖最后一维为 64 的形状；宽度不是 64 时显式抛 `UnsupportedOpError`，不静默给错误结果。
- 未覆盖算子显式抛 `UnsupportedOpError`，不调用编译器、不偷偷回退 CPU。

## 3. 实机验收（Intel NPU 3720，graph-1.8+）

跑法：`.\.venv\Scripts\python.exe bench\z1_zero_runtime_bench.py --json docs\z1_zero_runtime_bench.json`

| 拓扑（均为此前未编译过的新图） | 首次运行 | 第二次运行 | 与 numpy 对拍 | 备注 |
|---|---:|---:|---|---|
| A：40→96→40（SiLU+残差）→32→64（ReLU） | **0.1742 s** | 0.0272 s | cos **0.99999985**，maxabs 1.06e-3 | 首次含 4 个内核图加载；15 次 kernel 调用 |
| A 同拓扑换任意权重 | 0.0203 s | — | cos **0.99999968** | 已加载内核图仍为 4，无新增编译 |
| B：48→80→48（Sigmoid×x）→64→LayerNorm→Softmax | **0.0597 s** | — | cos **0.99999952**，maxabs 9.42e-5，概率和 0.999875 | 首次含 4 个新内核图加载 |

关键判定：
- `vcl_loaded = false`、`compiler_backend_loaded = false`（进程内未加载 `npux.vcl` / `npux.backends.npu`）；
- `compile_calls = 0`；
- 总 kernel 调用 59 次，加载 8 个内核图耗时 0.206 s（全部是预编译 blob 的加载，不是编译）。

## 4. 回归测试

`tests/test_zero_runtime.py`：**3 passed**；全量 `pytest tests -q` **exit 0**（908 项收集，0 failed / 1 skipped）。

- manifest/内核库元数据校验；
- 两个未见拓扑首次零编译 + 任意权重热换 + 未覆盖算子显式失败 + LN 非 64 宽度显式拒绝；
- 独立子进程验证 `import npux.zero_runtime` 与执行后 `npux.vcl`/`npux.backends.npu` 均未进入 `sys.modules`，`compile_calls == 0`。

## 5. 当前边界与下一阶段（Z2）

1. **算子覆盖仍是最小核心**：目前仅 10 个逐元素/线性/64 宽 Norm 内核；真实 SDXL/CLIP/VAE/LLM 需要的 Conv2D、Attention（QK^T/softmax/V）、Pool/Resize/Gather/归一化任意宽度等尚未进入零编译内核库。
2. **宽度 64 之外**：需要把 LayerNorm/Softmax 做成由通用 Reduce + 逐元素内核组合的任意宽度路径，或扩展多宽度 tile 内核；要保证 padding 不参与归约。
3. **性能**：当前 1×64×64 线性 tile + 每次调用的输入拷贝对真实大层会偏慢；下一阶段需增加大 tile、权重常驻端口/缓冲区复用、把多个逐元素算子融合成预编译组合内核，并接入 host 调度规划器。
4. **前端接入**：`TorchExportRunner` / `nf.load` 模型路径尚未默认路由到 `ZeroCompileRuntime`；需要把 IR/NFIR → 零编译执行器的选择、覆盖诊断和显式回退策略接进项目入口。
5. **验收升级**：Z2/Z3 目标是在一个从未见过的真实模型（非手写 MLP）首次加载上继续满足 `compile_calls == 0`、`vcl` 不加载、cos ≥ 0.999，并输出启动/推理耗时对照。
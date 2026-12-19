# X59（2026-12-20）：归一化 / 激活 / 数学与量化长尾

## 1. 本阶段目标

X58 已完成注意力 / Transformer 长尾（注册表 472 键，全量 846 项）。
本阶段按 `docs/goal.md` 队列覆盖归一化 / 激活 / 数学与量化长尾：

1. 激活长尾：`softshrink`、`hardshrink`、`celu`、`relu6`；
2. 数学一元 / 二元长尾：`erfc`、`exp2`、`log2`、`log10`、`trunc`、`frac`、`sinh`、`cosh`、`asinh`、`atanh`、`atan`、`asin`、`acos`、`erfinv`、`sinc`、`logaddexp`、`hypot`、`atan2`；
3. 归一化：`linalg_vector_norm` 的 `ord=±inf`，补齐 `F.normalize(p=inf)`；
4. 伪量化（QAT）：`fake_quantize_per_tensor_affine`（标量 + tensor qparams）、`fake_quantize_per_channel_affine`（buffer 与内联常量参数）。

## 2. 实现内容

### 2.1 激活长尾

- **`softshrink`**：`relu(x - λ) - relu(-x - λ)`，覆盖 `|x| <= λ` 置零的硬阈值语义，λ 为 0.5 / 1.0 均单段全 NPU。
- **`hardshrink`**：先算 `|x| - λ`，经 `_emit_sat01` 夹到 `[0,1]` 得保留掩码，再与 `x` 相乘；阈值边界 `±λ` 精确保留。
- **`celu`**：`relu(x) + min(0, alpha * (exp(x / alpha) - 1))`，只对负半轴做 `Exp`，避免 f16 正半轴 exp 溢出；支持任意正 `alpha`。
- **`relu6`**：`Clip(x, 0, 6)`，同时兼容 `relu6` / `relu6.default` 别名。

### 2.2 数学一元长尾

- **`erfc = 1 - erf`**；**`exp2 = exp(x * ln2)`**；**`log2` / `log10`** 复用 `log` 的定义域裁剪，再分别除以 `ln2` / `ln10`。
- **`trunc`**：正半轴 `Floor`、负半轴 `Ceil` 按符号掩码合并；**`frac = x - trunc(x)`**。
- **`sinh` / `cosh`**：对称化写成 `e^|x|` 与 `e^-|x|` 的组合（还原符号），避免直接 `e^x` 在 f16 大输入溢出；`asinh = log(x + sqrt(x² + 1))` 走符号对称形式；`atanh = 0.5 * log((1 + x) / (1 - x))`（输入先做定义域裁剪）。
- **`atan`**：`|x| > 1` 折到 `1/|x|`，再做两次半角归约后接 11 阶 Taylor 多项式；测试覆盖 `[-20, 20]`。
- **`asin`**：半角公式 `sign(x) * (π/2 - 2 * asin(u))`，`u = sqrt((1 - |x|) / 2) <= 0.707`，端点 `±1` 精确；**`acos = π/2 - asin`**。
- **`erfinv`**：Winitzki 初值 + 2 次基于 `erf` 的牛顿迭代，输入夹到 `[-0.999, 0.999]`。
- **`sinc`**：复用象限多项式 `sin` 计算 `sin(πx)/(πx)`；`|x|` 极小时将输入平移 `+1e-3` 规避 `0/0`，零点 / `1e-5` / `1e-4` 与常规点均通过。

### 2.3 数学二元长尾

- **`logaddexp`**：`max(a,b) + log1p(exp(-|a-b|))`，支持同形与广播（如 `(2,8)` 与 `(1,8)`）。
- **`hypot`**：`m * sqrt(1 + (n/m)²)`（`m=max(|a|,|b|)`、`n=min(|a|,|b|)`），避免平方溢出。
- **`atan2`**：先算 `y / |x| * sign(x)` 得到主象限角，再补齐 `x == 0`（`sign(y)*π/2`）、`x < 0`（`π*sign(y)`）、`y == 0 && x < 0`（`+π`）修正；坐标轴与四象限均有测试。

### 2.4 归一化：`linalg_vector_norm` 的 `ord=±inf`

- `ord=+inf` → `Abs + ReduceMax`，`ord=-inf` → `Abs + ReduceMin`，支持 `keepdim` 与 `dim` 元组；
- `F.normalize(p=inf, dim=...)` 随之全 NPU 可下沉；测试覆盖 `dim=1`、`dim=(1,2)`、`keepdim=True/False`，并校验归一化后每列最大绝对值为 1。

### 2.5 伪量化 `fake_quantize`（QAT）

- 注册 `fake_quantize_per_tensor_affine.default` / `.tensor_qparams` 与 `fake_quantize_per_channel_affine.default`（含无 `.default` 别名）；
- 统一公式：`q = Clip(Round(x / scale) + zp, qmin, qmax)`，`y = (q - zp) * scale`；IR 为 `Div → Round → Add → Clip → Sub → Mul`，其中 `Round` 在 vpux 上是 nearest-even；
- 支持标量参数、registered buffer、内联常量张量；per-channel 将 `scale` / `zero_point` 按 `axis` 广播到输入 rank（负 axis 归一化），校验通道数与 `axis` 一致、`scale > 0`；
- `fake_quantize` 仅做前向伪量化（STE 由训练框架处理），不引入 quantized dtype。

### 2.6 数值健壮性修正

- 新增 `_emit_sat01` 与新版 `_emit_sign_clip`：f16 下先把输入 `Clip` 到 `[-1,1]` / `[0,1]`，再乘安全增益 `5e4` 生成 0/1 饱和掩码；此前直接 `x * 1e6` 会在 f16 溢出成 `inf`，而 vpux 对 `Clip(inf)` 的结果不是 1，曾导致 `atan2` / `sinc` 误差。
- vpux `Div` 在分母来自负值图内张量时出现异常（`atan2` 图内 `(-3)/(-4)` 曾算成 `-30000`），因此 `atan2` 改用恒正分母 `|x| + [x==0] * 1e-3` 并在分子侧乘 `sign(x)` 规避。
- `_emit_trig` 重构后同时服务 `sin`/`cos` 与 `sinc` 的多项式路径。

### 2.7 注册表

- 新增 49 个键（含每个新算子的 `.default` 与无重载别名、以及 `fake_quantize_*` 的 5 个键）。
- 注册表 **472 → 521 键**。

## 3. 真机数据

> 平台：Redmi Book Pro 14 2024（Core Ultra 5 125H / NPU3720 / 驱动 32.0.100.5600，VCL 8.4），runner dtype=f16，全部单段全 NPU、0 回退、0 编译错误。

| 场景 | maxabs | cos | IR ops |
|---|---|---|---|
| softshrink λ=0.5 | 7.81e-4 | 0.9999999783 | 6 |
| hardshrink λ=0.5 | 1.95e-4 | 0.9999999974 | 6 |
| celu α=1.0 | 4.56e-4 | 0.9999999931 | 7 |
| relu6 | 7.81e-4 | 0.9999999968 | 1 |
| erfc | 3.41e-4 | 0.9999999932 | 2 |
| exp2 | 3.54e-3 | 0.9999999466 | 2 |
| log2 | 4.85e-3 | 0.9999999550 | 3 |
| log10 | 7.28e-4 | 0.9999999868 | 3 |
| trunc | 0 | 1.0000000000 | 6 |
| frac | 7.81e-4 | 0.9999997209 | 6 |
| sinh | 8.67e-3 | 0.9999999690 | 10 |
| cosh | 5.30e-3 | 0.9999999766 | 6 |
| asinh | 1.53e-3 | 0.9999999583 | 10 |
| atanh | 5.40e-4 | 0.9999999562 | 6 |
| atan（[-20,20]） | 7.04e-4 | 0.9999999917 | 41 |
| asin（含 ±1） | 1.41e-3 | 0.9999997957 | 57 |
| acos（含 ±1） | 1.89e-3 | 0.9999999261 | 57 |
| erfinv | 2.83e-3 | 0.9999997195 | 33 |
| sinc（含 0/1e-5/1e-4） | 2.11e-4 | 0.9999999955 | 59 |
| logaddexp | 1.12e-3 | 0.9999999359 | 8 |
| hypot | 2.98e-8 | 1.0000000000 | 10 |
| atan2（四象限 + 坐标轴） | 2.16e-3 | 0.9999999581 | 73 |
| F.normalize p=inf | 3.93e-4 | 0.9999999673 | 5 |
| fake_quantize per-tensor | 7.81e-4 | 0.9999999718 | 6 |
| fake_quantize per-channel | 4.88e-4 | 0.9999999698 | 6 |
| QAT 混合块（Linear→ReLU6→normalize p=inf→fake_quant） | 9.28e-5 | 0.9999999979 | 13 |

> 上表为测试文件同款输入下的实测明细；其余参数化用例（softshrink λ=1.0、hardshrink λ=0.25、celu α=0.5、tensor_qparams、per-channel 负轴归一 / 内联常量 / axis=2、F.normalize 与 `vector_norm` 多种 dim 组合、tie 值 nearest-even 与 ±10 截断）均在 `tests/test_xpu_x59_norm_activation_quant.py` 中真机单段全 NPU 对拍通过。

## 4. 测试与回归

- 新增 `tests/test_xpu_x59_norm_activation_quant.py`：**28 passed**（全部全 NPU 项单段 0 回退、0 编译错误；`_check` 门禁 cos ≥ 0.9999 且 maxabs/scale ≤ 3e-3，个别用例放宽到 5e-3）。
- 更新因 X59 新增支持而过时的负向 / 回退样例：
  - `tests/test_xpu_x1_lowering.py`：未知算子样本 `torch.erfc` → `torch.special.i1`；
  - `tests/test_xpu_x2_runner.py`：`_TinyNet` 回退算子 `atan` → `special_i1`；成本剪枝用例 `atan(relu(sinh(x)))` → `lgamma(relu(i0(x)))`；
  - `tests/test_xpu_x7_coverage.py::test_x7_atan_still_falls_back` → `test_x7_lgamma_still_falls_back`（负向样本改用仍无 lowering 的 `lgamma`）；
  - `tests/test_torch_export_poc.py`：`TinyNet` 回退算子 `atan` → `special_i1`。
- 全量 pytest 首轮：2 failed / 871 passed / 1 skipped（失败为 `test_torch_export_poc.py` 两例仍假设 `atan` 回退；改为 `special_i1` 后两文件均通过）；全量复跑：**874 项收集，873 passed / 1 skipped，exit 0**（790.77s）。

## 5. 已知边界

- **数学特殊函数**：`lgamma`、`digamma`、`polygamma`、`logaddexp2`、Bessel `i0/i1` 等仍无 lowering，保持回退（也作为本轮更新后的负向测试样本）。
- **近似精度**：`atan` / `asin` / `acos` / `erfinv` / `sinc` 为多项式或迭代近似，f16 下 abs 误差在 1e-3 ~ 3e-3 量级；`atanh` 在 `|x| ≥ 0.9` 附近受 f16 输入量化影响明显（0.99 会被量化为 0.98975），测试覆盖 `|x| ≤ 0.9`。
- **`vector_norm`**：本轮只补 `ord=±inf` 且带显式 `dim`（或 `dim` 元组）的路径；`ord=2` 全轴无 `dim` 的空权重深层归约仍未下沉（X59 未改动），`ord=±inf` 无 `dim` 全归约也未纳入测试门禁。
- **伪量化**：仅支持 `fake_quantize_per_tensor_affine` / `fake_quantize_per_channel_affine`；要求 `scale > 0`、合法 `qmin/qmax`、per-channel 参数长度与 `axis` 通道数一致；`quantize_per_tensor` / `dequantize` 等 quantized dtype 路径仍未实现。
- **f16 安全增益**：饱和 / 符号掩码的增益常数上限为 `5e4`，超过仍有溢出风险，后续新算子复用 `_emit_sign_clip` / `_emit_sat01` 时需保持输入先归一化。

## 6. 下一步

按 `docs/goal.md` 推进队列进入 **X60：多目标平台（4000 / 5010 / 5020）运行时 ABI 适配与能力表重标定**；B390 冒烟包（`dist/b390_smoke_kit.zip`）仍等朋友回传 `smoke_out.txt`，与 X60 独立。
# X56：卷积 / 池化长尾形态

> 日期：2026-12-20。范围：`npux/frontend/aten_lowering.py`、`tests/test_xpu_x56_conv_pool_longtail.py`。验证平台：本机 REDMIBOOKPRO14（Lunar Lake / NPU 3720，f16 档）。

## 1. 结果摘要

- 注册表新增 2 个 ATen 重载键：`conv1d.padding`、`conv3d.padding`；总数 **446 → 448 键**。
- 扩展 6 个既有 lowering 的通用形态：
  - `conv3d`：`padding="same"`（含偶有效核非对称补齐、与 `groups>1`/`dilation>1` 组合）
  - `conv2d`：`padding="same"`（含偶有效核非对称补齐、与 `groups>1`/`dilation>1` 组合）；分组与 depthwise 走原生 `Conv.group`
  - `conv1d`：字符串 padding `valid`/`same`、任意 `dilation>1`，并与分组 / 深度卷积组合
  - `conv_transpose2d`：`groups>1`、`dilation>1` 及两者组合
  - `max_pool1d`：`dilation>1`（含膨胀路径 `ceil_mode`）
  - `max_pool2d`：`dilation>1`（含 `ceil_mode` 与不对称 padding）
- 新增 `tests/test_xpu_x56_conv_pool_longtail.py`：**23 passed**（全部 1 段全 NPU、0 回退、`compile_errors={}`、cos ≥ 0.9999、相对误差 ≤ 3e-3）。
- 既有相关回归：X51/X52/X54 **43 passed**；X43/X46/X47（涉 Conv1d / MaxPool）**30 passed**。
- 全量 `pytest tests`：**790 项收集，exit 0（1 skipped，0 failed）**。

## 2. 实现说明

### 2.1 Conv3d `padding="same"`

PyTorch 字符串 `same` 只允许 `stride=1`，每条轴的补齐总量为有效核跨度减一：
`total_i = dilation_i * (k_i - 1)`，左侧取 `total_i // 2`，右侧取 `total_i - pad_b_i`
（有效核跨度为偶数时左右相差 1 的处理与 PyTorch 一致）。

- `conv3d` 的通用路径原先只带一个对称 `pad` 三元组；现改为 `pad_b` / `pad_e` 两组：
  输出尺寸公式用 `in + pad_b + pad_e - dilation*(k-1)`，显式 `Pad` 也分别写前/后补齐；
  按时间核 `kd` 拆 2D Conv 的既有逻辑不变；
- `padding="valid"` 统一成零补齐；数值 padding 仍展开成对称 `pad_b=pad_e`；
- `groups>1` 与 `dilation>1` 直接在拆出的 2D Conv 上生效（`kernel_shape` 与 `dilations`
  沿用原值，权重切片仍是 `[Cout, Cin/g, kH, kW]`）；
- 注册 `aten.conv3d.padding` 重载键（此前字符串 padding 在导出图里落到未注册目标）。

测试覆盖：k=3 对称 `same`、k=2 偶有效核非对称、`groups=2 + dilation=(2,1,1)`。

### 2.2 Conv2d 字符串 padding 与分组

`conv2d` / `conv2d.padding` 现在都接受字符串 padding：

- `"valid"` → `pad=(0,0)`；
- `"same"` → 要求 `stride=(1,1)`；按 `total = dilation*(k-1)` 计算 `pad_b=total//2`、
  `pad_e=total-pad_b`，先用显式常量 `Pad` 补成 `[N,C,H+tot_h,W+tot_w]`，再走零 pad 的原生
  `Conv`；
- `groups>1` / depthwise 继续把 `group` 直接传给 2D `Conv`，与字符串 padding、dilation
  组合无需额外拆图（实测 NPU 3720 的 `Conv.group` 正确）。

测试覆盖：k=3 `same`、k=2 偶核非对称、`same + groups=2 + dilation=2`、数值 pad + groups=2、
`valid`。

### 2.3 Conv1d 字符串 padding、dilation 与分组

`conv1d` 本身走 im2col + MatMul（绕开 vpux 在 H=1 的 4D Conv 只算 batch 0 的问题），
X56 把以下形态统一进同一条路径：

- 解析 `conv1d.padding` 重载；`padding="same"` 时 `total = dilation*(k-1)` 并拆成
  `pad_b` / `pad_e`，显式 `Pad` 的 6 元 pads 为 `[0,0,pad_b, 0,0,pad_e]`；
- 有效核跨度 `eff_k = dilation*(k-1)+1`，输出长度 `n_win = (L_pad - eff_k)//stride + 1`，
  并与导出 `out_shape` 校验；
- im2col / 分组 im2col / depthwise 三个分支的采样 Slice 起点从 `off` 改为 `off*dilation`；
- `groups>1` 均匀分组（按组切输入通道、组内 MatMul、输出通道 Concat）与 depthwise
  （逐通道权重 Expand/Mul 累加）均支持任意 `dilation`、`padding="same"`/`"valid"`。

注册 `aten.conv1d.padding` 重载键。测试覆盖：k=3/k=2 `same`、`same + dilation=2 + groups=2`、
depthwise `dilation=2`、`stride=2 + padding=1 + dilation=2 + groups=2`。

### 2.4 ConvTranspose2d `groups>1` / `dilation>1`

VCL 的 `ConvTranspose` 在 `group>1` 时会把输出通道压成 `Cout/groups`（X54 在 1D 上已证实），
因此 2D 也按组拆开：

1. 输入沿通道轴单轴 `Slice` 成 `[N, Cin/g, H, W]`；
2. 每组权重 `[Cin/g, Cout/g, kH, kW]` 单独调用 `group=1` 的原生 `ConvTranspose`；
3. 各组输出沿通道轴 `Concat` 回 `[N, Cout, OH, OW]`，再加 bias（`Reshape → Expand → Add`）。

`dilation>1` 用核零插值等价展开：有效核 `kh_eff = dh*(kh-1)+1`、`kw_eff = dw*(kw-1)+1`，
把原权重填到 `[::dh, ::dw]` 位置，底层 `dilations` 固定 `[1,1]`；保持 `stride` / `padding` /
`output_padding` 不变，输出形状与导出形状逐项校验。分组与膨胀因此可同时工作。

测试覆盖：`groups=2, k=2, stride=2`、`dilation=2, k=3`、`groups=2 + stride=2 + padding=1 +
output_padding=1 + dilation=2`。

### 2.5 MaxPool1d / MaxPool2d `dilation>1`

vpux 的 `MaxPool` 不支持 dilation 属性，改用「显式 Pad + 常量 Gather 逐 tap 采样 + Max」：

- 有效核跨度 `eff = dilation*(k-1)+1`；
- 非 ceil：校验导出输出尺寸与 `(L+2p-eff)//s+1` 一致，尾垫为 0；
  ceil：按 `(out-1)*s + eff - (L+2p)` 反推尾垫长度；
- 先对输入做常量 `Pad`：前端补 `padding`，后端补 `padding + tail`，填充值 `-30000.0`
  作为 max 的 `-inf` 语义；随后对每个核 tap `(ki, …)` 用固定索引 `ki*d + t*s` 做
  `Gather`，逐 tap `Max` 归约；
- 1D 直接在 `[N,C,L]` 上沿轴 2 Gather；2D 先沿 H 轴 Gather 出整行采样，再沿 W 轴 Gather
  （避免嵌套带步 Slice 触发 vpux `Max striding levels exceeded`，与 X54 MaxPool3d 的经验一致）；
- `dilation=1` 的既有原生 `MaxPool` 路径保持不变。

测试覆盖：MaxPool1d 普通膨胀、带 stride/padding 膨胀、膨胀 + ceil；MaxPool2d 普通膨胀、
`padding=1 + stride=2 + ceil`、矩形核/不对称 dilation。

## 3. 测试明细

| 组 | 数量 | 覆盖形态 |
|---|---:|---|
| Conv3d `same` | 3 | k=3、k=2 偶核非对称、groups=2 + dilation=(2,1,1) |
| Conv2d padding/groups | 5 | k=3/k=2 `same`、`same+groups+dilation`、数值 pad+groups、`valid` |
| Conv1d padding/groups/dilation | 5 | k=3/k=2 `same`、`same+dilation+groups`、depthwise dilation、stride2+pad1+dilation+groups |
| ConvTranspose2d groups/dilation | 3 | groups=2、dilation=2、两者 + stride/pad/output_padding |
| MaxPool1d dilation | 3 | 普通、stride/padding、ceil |
| MaxPool2d dilation | 3 | 普通、padding+stride+ceil、矩形核 |
| 混合链路 | 1 | Conv2d(`same`, groups=2) → ConvTranspose2d(groups=2, dilation=2) → MaxPool2d(dilation=2) 同段全 NPU |

## 4. 仍保留的边界

- 字符串 `padding="same"` 仅在 `stride=1` 下合法（PyTorch 本身禁止 strided `same`）；
- `ConvTranspose2d` 仍要求输出形状与导出形状一致；`pad_conv`/`output_padding` 的 PyTorch 合法组合由导出图保证，未额外扩展无效组合；
- Conv3d 整块 patch 的 MatMul 快路径仍只用于 `groups=1` 且零 pad、dilation=1、stride=kernel 的形态；
- MaxPool1d/2d 膨胀路径使用 `-30000.0` 作为填充哨兵；核 tap 数大时图规模随之增大（2D 为 `kH*kW` 组 Gather+Max），未做稀疏窗口特化；
- 其余未覆盖项转入 X57 队列：`nonzero` / `unique` / `masked_select` 等动态输出形态。
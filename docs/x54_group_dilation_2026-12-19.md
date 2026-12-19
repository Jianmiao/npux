# X54：分组卷积 / 转置卷积与 MaxPool3d 膨胀

> 日期：2026-12-19。范围：`npux/frontend/aten_lowering.py`、`tests/test_xpu_x54_group_dilation.py`。验证平台：本机 REDMIBOOKPRO14（Lunar Lake / NPU 3720，f16 档）。

## 1. 结果摘要

- 不新增注册键（仍为 **434 键**），扩展现有 4 个 lowering 的通用形态：
  - `conv3d`：`groups > 1`（把 `group` 直接传给按时间核拆出的 2D Conv）
  - `conv_transpose1d`：`groups > 1` + `dilation > 1`
  - `conv_transpose3d`：`groups > 1`
  - `max_pool3d`：任意 3 轴 `dilation`（时间轴折叠 + 空间轴膨胀采样）
- 新增 `tests/test_xpu_x54_group_dilation.py`：**13 passed**（全部 1 段全 NPU、0 回退、`compile_errors={}`、cos ≥ 0.9999、相对误差 ≤ 3e-3）。
- X51/X52 回归（`test_xpu_x51_conv3d_video.py` + `test_xpu_x52_pool3d_convt.py`）：**30 passed**。
- 全量 `pytest tests`：**744 项收集，exit 0（1 skipped，0 failed）**。

## 2. 实现说明

### 2.1 Conv3d groups>1

PyTorch/ONNX 分组卷积权重形状本来就是 `[Cout, Cin/groups, kD, kH, kW]`，与 2D Conv 的 `group` 属性完全一致。原有通用路径已经按时间核位置 `kd` 把权重切片成 `[Cout, Cin/groups, kH, kW]` 并折叠输入为 `[N*Do, Cin, Hpad, Wpad]`；只需：

- 校验 `cin % groups == 0`、`cout % groups == 0`、`cin == cin_w * groups`；
- 把 2D Conv 的 `group` 从 1 改成 `groups`；
- 整块 patch 的 MatMul 快路径只保留给 `groups == 1`（分组权重不能直接摊平成一个矩阵）。

测试覆盖 `groups=2` 普通、`groups=4` 深度可分组、`groups=2 + stride=(1,2,2) + padding=(1,0,1) + dilation=(2,1,1)`。

### 2.2 ConvTranspose1d groups>1 + dilation>1

X52 实测 VCL 的 `ConvTranspose` 在 `group > 1` 时会把输出通道压成 `Cout/groups`，因此不能直接透传分组属性。改为：

1. 按组对输入沿通道轴做单轴 `Slice` 得到 `[N, Cin/g, L]`，reshape 成 `[N, Cin/g, 1, L]`；
2. 每组权重切 `[Cin/g, Cout/g, kL]`，用 `group=1` 的 `ConvTranspose` 独立计算 `[N, Cout/g, 1, Lout]`；
3. 各组输出沿通道轴 `Concat` 回 `[N, Cout, 1, Lout]`，再加 bias。

`dilation > 1` 用“核零插值”等价展开：有效核宽 `kl_eff = d*(kl-1)+1`，把 `kl` 个权重放到步长 `d` 的位置上，`dilations` 置 `[1,1]` 后直接调用卷积。这样分组与膨胀可以同时生效（测试覆盖 `groups=2, dilation=2, stride=2, padding=1, output_padding=1`）。

### 2.3 ConvTranspose3d groups>1

沿用 X52 的等价转换 `ConvTranspose(x,w) = Conv(zero_insert(x, stride), flip(w^T))`，分组时权重先按组重排：

- PyTorch ConvTranspose3d 权重 `w` 形状 `[Cin, Cout/g, kD, kH, kW]`；
- 重排为 `[groups, Cin/g, Cout/g, ...]` → transpose 成 `[groups, Cout/g, Cin/g, ...]` → reshape 成 `[Cout, Cin/g, kD, kH, kW]`，再沿三个空间轴翻转；
- 调用的 `_conv3d_general_2d` 增加 `groups` 参数，把 2D Conv 的 `group` 设为 `groups`，权重布局天然匹配。

测试覆盖 `groups=2` 的 `stride=2, kernel=2` 与 `stride=1, kernel=3, padding=1` 两种。

### 2.4 MaxPool3d 任意 dilation

- 输出尺寸/ceil 尾垫公式统一改用有效核跨度 `eff = dilation*(kernel-1)+1`；
- 时间轴 `ki` 的采样帧索引改为 `ki*dd + t*sd`，折叠成 2D 帧后处理空间轴；
- 空间 `dilation` 为 1 时仍走单条 2D `MaxPool`；
- 空间 `dilation != 1` 时，在每个空间核 tap `(hj,wj)` 上用常量 `Gather` 沿 H、W 轴取采样网格 `[hj*dh + t*sh]` / `[wj*dw + t*sw]`，再 `Max` 归约所有 tap。
  - 首版用嵌套带步 `Slice` 实现，非 ceil + stride=1 的用例通过，但 `ceil_mode=True` + 二维 stride=2 用例被 vpux 报 `Max striding levels exceeded`；改成常量 `Gather` 后全部通过。
- 限制：核体积 `kd*kh*kw > 125` 时回退，避免图规模爆炸。

## 3. 测试明细

| 组 | 数量 | 覆盖形态 |
|---|---:|---|
| Conv3d groups | 3 | groups=2 普通、groups=4 深度卷积、groups=2 + stride/padding/dilation |
| ConvTranspose1d groups/dilation | 3 | groups=2、dilation=2、groups=2 + dilation=2 |
| ConvTranspose3d groups | 2 | groups=2 stride=2、groups=2 k=3 pad=1 |
| MaxPool3d dilation | 4 | 时间轴 dilation（普通/ceil）、空间轴 dilation（普通/ceil+stride2） |
| 3D 链 | 1 | ConvTranspose3d(分组) → Conv3d(分组) → MaxPool3d(时间膨胀) 同段全 NPU |

## 4. 仍保留的边界

- `conv3d` 字符串 `padding="same"` 仍回退；
- `ConvTranspose3d` 仍要求 `pad_conv = dilation*(k-1)-padding >= 0` 与 `output_padding <= stride-1`；
- `MaxPool3d` 核体积 >125 回退；`max_pool2d` 的 dilation 仍保持回退；
- `nonzero` / `unique` 动态输出 shape 仍为硬边界；真实 MoE 整层端到端回归列入后续。
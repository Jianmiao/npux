# X16：`adaptive_avg_pool2d` 任意输出尺寸

日期：2026-12-18
阶段：X16（X13 最后一个回退点收口）
状态：**完成**，真实用法探针 64/64 = 100%

## 1. 问题

X13 的真实用法探针 64 例里，唯一剩下的回退是：

```
adaptive_avg_pool2d 仅支持输出 1×1，收到 [7, 7]
```

这正是 ResNet 系列分类头的标准写法（`AdaptiveAvgPool2d((7,7))`，224→7），
也就是说「ResNet 能整段上 NPU」这件事一直缺最后一环，否则分类头必然回退 CPU。

torch 的 adaptive 池化分箱规则是**不等宽**的：

\[
h_0 = \left\lfloor \frac{i \cdot H}{o_h} \right\rfloor,\qquad
h_1 = \left\lceil \frac{(i+1) \cdot H}{o_h} \right\rceil
\]

所以不能一律用固定 kernel 的 `AveragePool`（224→7 恰好整除是巧合）。

## 2. 方案：三条路径

`npux/frontend/aten_lowering._lower_adaptive_avg_pool2d`：

| 条件 | 实现 | 说明 |
| --- | --- | --- |
| `oh == ow == 1` | `GlobalAveragePool(keep_dims=1)` | 最省，1 个 op |
| `H % oh == 0` 且 `W % ow == 0` | `AveragePool(kernel=(H/oh, W/ow), strides 同, pads 0)` | 整除时 adaptive 箱子就是等宽窗口，**精确等价** |
| 其余 | 逐箱 `Slice + ReduceMean`，行内 `Concat(axis=3)`、行间 `Concat(axis=2)` | 箱数个 Slice，图会变大，但精确 |

实现细节：

- 每个箱子：`Slice(axes=[2,3], starts=[h0,w0], ends=[h1,w1])` → `ReduceMean(axes=[2,3], keepdims=1)`，得到 `(N,C,1,1)`；
- 单行或单列时拼出来的张量形状已经正确，但节点名不是本 lowering 的输出名，最后用一次 `Mul(x, 1.0)` 收口（标量常量不触发广播坑）；
- `oh > H` 或 `ow > W`（输出大于输入）明确拒绝，避免静默错值。

## 3. 实测

| 用例 | 形状 | fallback | 形状 | maxabs |
| --- | --- | --- | --- | --- |
| 整除（快速路径） | `(1,8,32,32) → (4,4)` | 0 | 一致 | 2.6e-5 |
| 非整除（逐箱） | `(2,4,14,26) → (3,5)` | 0 | 一致 | 1.7e-4 |
| 1×1 | `(2,6,9,11) → (1,1)` | 0 | 一致 | 2e-3 内 |

门禁：

- 全量单测 **306 passed**（新增 3 项 adaptive 对拍）
- X13 真实用法探针 **64/64 = 100%**（历史：46.9% → 98.4% → 100%，`fallback`/`partial`/`export_fail` 全 0）
- X7 最小集探针 82/82、X14 整块探针 12/12
- 标定 25 项 24 ok、selfcheck ALL GREEN 3 项、X6 矩阵 16/16
- lowering 注册表 **283** 键

## 4. 复现

```powershell
cd E:\Intel NPU推理后端自建
.\.venv\Scripts\python.exe bench\x13_op_probe.py --json docs\x13_op_probe.json
.\.venv\Scripts\python.exe -m pytest tests\test_xpu_x13_op_bank.py -o addopts="" -q --disable-warnings
```
# X9：真实 attention 掩码链上 NPU（2026-12-18）

X8 用玩具用例证明了数值掩码能跑，但探针覆盖率只是「切分口径」，不等于真实链路能用。
X9 直接拿 SDXL / ComfyUI attention 的形态来验：**长度掩码 → 取反 → masked_fill = -1e4 → softmax → @v**。

## 一、要补的一环：掩码取反

ComfyUI 的 attention 基本都是 `attn.masked_fill(~mask, -inf)` 或 `masked_fill(mask == 0, -inf)`。
`~mask` 在 ATen 图里是 `aten.logical_not.default`，输出还是 bool。之前它没有 lowering，
整条 attention 会在这里断掉。

补法很简单：掩码位置上的取反就是 `1 - m`。同时把 `logical_not` / `bitwise_not` 加进
分区器的 `_MASK_USERS` 集合——这样「比较 → 取反 → masked_fill」这条链上的每个布尔节点
都会被标成数值掩码，链才连得起来。

## 二、实测

### 1) 长度掩码注意力（`pos < 6` → `~mask` → masked_fill）

```
Sub, Mul, Add, Clip,        # lt: pos < 6 的数值掩码
Sub,                        # 取反 1 - m
Transpose, MatMul, Div,     # q@kᵀ / sqrt(d)
Sub, Mul, Add,              # masked_fill: x + (-1e4 - x) * m
Softmax, MatMul             # softmax @ v
```

**一条 8 节点的 NPU 段，没有回退**。cos = 0.9999999，maxabs = 1.02e-3（NPU f32 地板）。

IR 里没有 `Select` / `Greater` / `Less`——布尔链一次都没出现，这正是设计意图。

### 2) ComfyUI 风格 float 掩码（`mask == 0`）

外部传入 float 0/1 掩码，`mask == 0` 走 `eq` 分支（`1 - clamp(|m|*4096, 0, 1)`）。
同样整段上 NPU，数值对拍通过。

### 3) 负向：bool 逃逸

同一套逻辑，只要把 `mask` 当返回值带出去（`return out, mask`），`lt` / `logical_not`
就必须回退——NPU 侧没有 i1 张量，不能拿 0/1 冒充 bool。这条断言写进了测试。

## 三、验收

| 项 | 结果 |
|---|---|
| `tests/test_xpu_x9_attention.py` | **5 项**（2 数值 / 2 图级 / 1 负向） |
| 全量 `pytest tests` | **252 passed**（X8 基线 247，+5） |
| 探针 | 不变，95.0%（76/80）——X9 补的是真实链路，不是新算子 |

## 四、结论与下一步

数值掩码这条路在真实 attention 形态上是成立的：**不需要布尔张量，也能把掩码语义完整搬上 NPU**。
代价是边界值（恰等于阈值）按 round-to-nearest 处理，这在 attention 掩码里无所谓（阈值就是长度整数）。

下一步值得做的是把它接进 SDXL 的实际执行路径：`SDXLThinRuntime` 的 attention 段目前整段交给
ComfyUI 的 PyTorch 实现，如果这一段能用 `TorchExportRunner` 抓住，UNet 里又会有相当比例的节点从 XPU
挪到 NPU。这件事要拿真实 checkpoint 跑，不能靠探针。
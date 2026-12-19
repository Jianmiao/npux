# X48：torchvision 经典 / 现代视觉架构整模型扫描（21/21 单段全 NPU）

日期：2026-12-19  
脚本：`bench/x48_torchvision_sweep.py`  
数据：`docs/x48_torchvision_sweep.json`  
测试：`tests/test_xpu_x48_torchvision.py`

## 结论

X48 把真实第三方模型覆盖从 torchvision 的两个示例（X17 ResNet18 / MobileNetV3-Small）
扩到 **21 个 torchvision 架构**，覆盖经典 CNN、现代 CNN / 混合骨干、视觉 Transformer
与稠密分割网络：**21/21 单段全 NPU、0 回退、`compile_errors={}`**，全部满足
cos ≥ 0.9999 且 maxabs ≤ 1e-2 或 rel ≤ 1e-2（实际最差 cos 0.9999990、最差 rel 2.066e-3）。
本轮补齐 4 类通用前端 / lowering 问题，ATen lowering 注册表 389→**396** 键。

## 覆盖架构（21）

统一小输入（CNN / 分割 1×3×64×64，Inception-v3 1×3×96×96，ViT / Swin / MaxViT
自定义小配置 1×3×32×32）、f16 编译、随机初始化（norm 权重 1、其余 `normal_(0, 0.05)`）、
seed=0。表格单位：NPU 节点数 / IR ops，cos / maxabs / rel 为 NPU f16 对 CPU f32。

| # | 架构 | 类别 | NPU 节点 / IR ops | cos | maxabs | rel |
|---|---|---|---:|:---:|---:|---:|
| 1 | alexnet | 经典 CNN | 22 / 101 | 0.9999997 | 9.96e-01 | 8.795e-4 |
| 2 | vgg11_bn | 经典 CNN | 38 / 144 | 0.9999996 | 3.48e+00 | 8.482e-4 |
| 3 | densenet121 | 稠密 CNN | 431 / 431 | 0.9999998 | 6.25e-4 | 4.871e-4 |
| 4 | squeezenet1_0 | 轻量 CNN | 66 / 67 | 0.9999999 | 9.62e-5 | 4.483e-4 |
| 5 | shufflenet_v2_x0_5 | 轻量 CNN | 258 / 258 | 0.9999999 | 2.49e-4 | 5.811e-4 |
| 6 | mnasnet0_5 | NAS CNN | 152 / 152 | 0.9999999 | 3.53e-4 | 6.687e-4 |
| 7 | efficientnet_b0 | 现代 CNN | 240 / 289 | 0.9999999 | 2.88e-4 | 5.994e-4 |
| 8 | efficientnet_v2_s | 现代 CNN | 511 / 613 | 0.9999997 | 9.52e-4 | 7.258e-4 |
| 9 | regnet_y_400mf | 现代 CNN | 270 / 270 | 0.9999999 | 5.39e-4 | 7.066e-4 |
| 10 | resnext50_32x4d | 分组卷积 | 175 / 175 | 0.9999998 | 4.86e-3 | 6.505e-4 |
| 11 | wide_resnet50_2 | 宽残差 CNN | 175 / 175 | 0.9999996 | 4.67e+01 | 7.239e-4 |
| 12 | convnext_tiny | 现代 CNN | 184 / 256 | 0.9999992 | 6.97e-3 | 1.434e-3 |
| 13 | googlenet | Inception CNN | 197 / 200 | 0.9999995 | 1.96e-3 | 1.559e-3 |
| 14 | inception_v3 | Inception CNN | 314 / 314 | 0.9999990 | 4.03e-3 | 2.066e-3 |
| 15 | swin_t | 视觉 Transformer | 199 / 227 | 0.9999997 | 9.86e-4 | 8.832e-4 |
| 16 | swin_v2_t | 视觉 Transformer | 265 / 305 | 0.9999997 | 9.38e-4 | 6.590e-4 |
| 17 | vit_b_16 | 视觉 Transformer | 80 / 103 | 0.9999998 | 3.66e-4 | 8.661e-4 |
| 18 | maxvit_t | 混合视觉骨干 | 202 / 268 | 0.9999997 | 6.76e-5 | 5.280e-4 |
| 19 | lraspp_mobilenet_v3_large | 语义分割 | 193 / 193 | 0.9999998 | 2.08e-4 | 1.280e-3 |
| 20 | deeplabv3_mobilenet_v3_large | 语义分割 | 208 / 208 | 0.9999998 | 7.11e-4 | 1.431e-3 |
| 21 | fcn_resnet50 | 语义分割 | 178 / 178 | 0.9999996 | 1.19e+00 | 1.424e-3 |

说明：AlexNet / VGG / WideResNet / FCN 的 logits 绝对值很大（对应 maxabs 0.996 / 3.48 /
46.7 / 1.19），但全部相对误差 rel ≤ 1.43e-3；其余 maxabs 均 ≤ 7e-3。
全部用例 `fallback=0`、`segments=1`、`compile_errors={}`。

## 本轮通用修复

- **`unflatten.int` / `unflatten.default`**：torchvision ViT 的 patch embedding
  `linear → unflatten(-1, [3, 32])`；按节点输出 shape 直接复用 Reshape lowering。
- **`swapaxes.default` / `swapaxes.int`**：MaxViT 的窗口 / 通道转置；复用 transpose
  lowering（按维置换的 `Transpose`）。
- **`adaptive_avg_pool2d` 支持输出大于输入**：AlexNet / VGG 在小于 224 输入时
  `adaptive_avg_pool2d(..., 6×6 / 7×7)` 的输出尺寸大于卷积特征图；移除拒绝分支，
  走逐箱 `Slice + ReduceMean` 的精确 floor/ceil 分箱（同一输入像素会被多个输出箱
  重复采样，与 torch 行为一致）。在 64×64 输入下 AlexNet 22 节点 / 101 ops、
  VGG11-BN 38 节点 / 144 ops 整图通过。
- **活视图 `zero_` 功能化 + `zero.default` lowering**：Swin V2 的注意力在
  `b = qkv_bias.clone(); b[L:2L].zero_()` 后把基张量 `clone` 送进 linear。
  `zero_` 没有 FX 数据流消费者，原死代码清理会把它删掉，导致 f16 图里 key bias
  未清零（随机 bias 下 cos 0.99992、rel 1.6%，对拍不达标）。X48 将
  `_has_live_view_inplace_copy` 扩展到 `zero_`（基张量是 call_function 产物且被
  其它节点/输出读取时触发 `run_decompositions` 功能化为 `slice_scatter + zero`），
  并新增 `zero.default`/`zero` lowering（等价全零 `Expand`）。修复后 Swin V2
  cos 0.9999997、maxabs 9.38e-4、rel 6.590e-4。新增单测
  `test_x48_live_view_zero_inplace_not_dropped` 固定这一语义。
- 注册表 389→**396** 键（新增 `unflatten.int`/`unflatten.default`、
  `swapaxes.default`/`swapaxes.int`/`swapaxes`、`zero.default`/`zero`）。

## 边界记录

- 本轮 ViT-B/16、Swin-T、Swin-V2-T、MaxViT-T 使用小配置（小图像、浅层、小宽度）
  以控制编译耗时；架构类名 / 代码路径与标准配置一致，未验证标准 224 输入下的
  端到端延迟。
- AlexNet / VGG11-BN 的 6×6、7×7 上采样分箱展开为逐箱 conv-free Slice/ReduceMean，
  小输入下整图节点数 22 / 38，但 op 数 101 / 144；224 输入时变成 1×1 核
  AveragePool 快速路径，不受影响。
- 之前边界保持：Hiera（VCL `Failed to find BLOCKED for 0`）、VideoMAE/ViViT
  （conv3d 无 lowering）、Whisper decoder、CLAP 音频分支等不在本轮范围。

## 回归测试口径调整

`tests/test_xpu_x4_dynamic.py::test_optional_input_fallback_and_unknown_op_fallback`
原负向样例 `_UnsupportedNet` 用 `adaptive_avg_pool2d(2×4 → 7×7)` 代表「未适配算子」；
X48 放开输出大于输入后该样本已全 NPU，负向角色改用无 lowering 的 `torch.sort`
（`sort.default`），保持「部分回退 + CPU 结果对拍」的测试意图。

## 验收

- `bench/x48_torchvision_sweep.py`：**21/21 单段全 NPU**（`docs/x48_torchvision_sweep.json`）
- `tests/test_xpu_x48_torchvision.py`：**24 passed**（21 模型 + unflatten/swapaxes +
  adaptive 上采样分箱 + 活视图 `zero_` 回归）
- 全量 `pytest tests`：**653 passed**（655.77s）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**（676.0s，单测 664.0s；见 `bench/selfcheck.json`）
- ATen lowering 注册表：389→**396** 键
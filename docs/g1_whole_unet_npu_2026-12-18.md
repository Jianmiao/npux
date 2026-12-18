# G1 验收：SDXL 整条 UNet（middle_block + 全部 up 段）走 NPU（2026-12-18）

## 做法

- 用真实 checkpoint（`🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors`）与既有 136×240 动态索引
  `artifacts/blobs/136x240_dyn/index.json`（23 段：conv_in → in1..in8 → mid → out0..out8/out45 → out）。
- `DynamicUNetRuntime(keep_heavy=True, prefetch=False)` 灌池并常驻 22 图 + 1 共享组；
  外面套通用 `SDXLThinRuntime`（`pack.json`：23 段、1672 权重、9 个 skip 接线），
  用 `thin.run(x, 0.0, ctx, emb)` 跑完整条 UNet，逐段记录设备，再与旧 `rt.run()` 对拍。
- 脚本：`bench/verify_sdxl_whole_unet_npu.py`；结果：`artifacts/layout/_sdxl_whole_unet_npu_g1.json`。

## 实测

| 项 | 结果 |
|---|---|
| runtime 加载（池 5120.34MB + 22 图 + 1 共享组） | 8.7s |
| `thin.run` 整条 UNet（23 段） | **19.40s**（首次，冷图） |
| 执行设备 | 23/23 段全部 `npu` |
| 执行顺序 | conv_in,in1_res,in2_res,in3_down,in4_res,in4_tr,in5_res,in5_tr,in6_down,in7_res,in7_tr,in8_res,in8_tr,mid,out0,out1,out2,out3,out45,out6,out7,out8,out |
| 输出有限性 / maxabs | finite=True / 1.0859 |
| 旧 `rt.run()`（热图） | 13.82s |
| 薄适配 vs 旧运行时 | **maxabs=0.0，cos=1.000000000（逐值一致）** |

## 结论

- `middle_block`（mid）与全部 output/up 段（out0..out8、out45）经薄适配 DAG 的 skip 接线在真实 NPU 上跑通，
  与旧专用运行路径逐值一致；136×240（1080×1920 桶）整条 UNet 全 NPU 覆盖成立。
- 此前已验收的 1080×1920 NPU+GPU 并行采样（插件 `out0..out1` 混合流水 10 步 117.41s、GPU-only 基线 159.44s）
  继续有效；需要整条正向分支走 NPU 时用 `thin.run`（`parallel=true, hybrid_positive=false`）即可。
- G1 完成，进入 G2（算子覆盖清单与长尾算子补齐）。
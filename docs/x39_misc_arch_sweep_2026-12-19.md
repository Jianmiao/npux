# X39：杂项剩余架构扫描（FNet / Chameleon / Gemma3n-Text 单段全 NPU）— 2026-12-19

## 背景与动机

X38 完成剩余 Decoder / Encoder 16 架构后，继续清理 transformers 5.5.4 中剩余的
杂项架构。本轮统一配置 hidden=64、seq=8、2 层、4 头、f16、weights
`normal_(0, 0.05)`，逐个探查并修复：

- FNet 默认 Fourier 路径导出为 `aten.fft_fftn.default → aten.real.default`，NPUX
  IR 不支持复数 dtype / FFT 算子；
- Gemma3n-Text 导出图里有 `aten.multiply.Tensor`，不在 ATen 注册表中；
- Chameleon 小配置构造需要显式 `vocabulary_map`。

## 改动

### `npux/frontend/fnet_fourier.py`（新增）

- 在 `torch.export` 完成后、lowering 前遍历 FX 图，匹配
  `aten.real.default(aten.fft_fftn.default(x, None, [1, 2]))`（3D float32 输入、
  `norm` 为 `None`/`backward`）。
- 实数 2D DFT 实部改写为实数矩阵乘：

  \[
  \operatorname{Re}(\mathrm{DFT2D}(x))[b,u,v]
  = \sum_{j,k} x[b,j,k]\left(C_L[j,u]C_H[k,v] - S_L[j,u]S_H[k,v]\right)
  \]

  其中 \(C_N[a,b]=\cos(2\pi ab/N)\)、\(S_N[a,b]=\sin(2\pi ab/N)\)。
- 矩阵由 `arange → unsqueeze → mul → cos/sin` 在 FX 图内构造，名称以
  `cos_`/`sin_` 开头交给 X25 `trig_fold` 静态折成常量权重；计算拆成 4 个
  双操作数 `aten.einsum.default`（先右乘 hidden 维矩阵，再左乘 seq 维矩阵）
  加 1 个 `aten.sub.Tensor`。
- 改写后原 `fft_fftn` / `real` 节点无消费者，直接删除；重复调用幂等返回 0。

### `npux/frontend/torch_export.py`

- 在 `apply_complex_rope_rewrite(ep)` 之后调用
  `apply_fnet_fourier_rewrite(ep)`。

### `npux/frontend/aten_lowering.py`

- binary 注册表补 `multiply.Tensor` / `multiply.default` → `Mul` 别名
  （Gemma3n-Text 的 `gelu * select` 回退点）；注册表 **358 → 360** 键。

### `npux/ir/trig_fold.py`

- `_MAX_STATIC_ELEMS` 从 65536 放宽到 `1 << 21`（2,097,152），覆盖 FNet 真实
  尺寸（seq512×hidden768）的 cos/sin DFT 矩阵静态折叠。

## 结果

`bench/x39_misc_arch_sweep.py`（hidden=64、seq=8、f16、2 层、4 头）：

| case | fallback | segments | nodes | IR ops | cos | maxabs | rel | 判定 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| fnet | 0 | 1 (npu) | 107 | 142 | 0.9999990 | 9.96e-4 | 4.167e-3 | OK |
| chameleon | 0 | 1 (npu) | 191 | 245 | 0.9999997 | 2.06e-4 | 8.675e-4 | OK |
| gemma3n_text | 0 | 1 (npu) | 517 | 644 | 0.9999887 | 1.55e-3 | 6.756e-3 | OK |

**3/3 单段全 NPU 0 回退**，`compile_errors={}`，数据落盘
`docs/x39_misc_arch_sweep.json`。

## 边界记录

- Chameleon 小配置必须传 `vocabulary_map={"<image>": ...}`；否则
  `ChameleonImageVocabularyMapping(None)` 报
  `AttributeError: 'NoneType' object has no attribute 'get'`。
- Gemma3n-Text 小配置需显式 `layer_types` 且 `num_kv_shared_layers=0`；否则
  `num_kv_shared_layers` 默认 15 大于层数，`prev_layers` 为空导致
  `ValueError: 'sliding_attention' is not in list`。
- FNet 本轮覆盖默认 `use_tpu_fourier_optimizations=False` 路径；`True` 分支仍导出
  complex64 einsum，留给后续复数 einsum 支持。
- 其余候选仍未纳入：
  - `reformer`：导出期 `RuntimeError: Tried to erase Node dropout_11 but it still
    had 1 users in the graph: {output: None}`；
  - `GraniteMoe / GraniteMoeShared / JetMoe`：旧式 MoE 动态路由仍有
    `item` / `sort` / `index_add` / 动态形状（前端回退 90 / 90 / 176）；
  - `longcat_flash`：导出期 `RuntimeError: Attempting to broadcast a dimension of
    length 8 at -1`；
  - `nllb_moe`：导出期 `RuntimeError: _apply(): Couldn't swap Linear.weight`；
  - `GraniteMoeHybrid`：mamba 动态分段与旧式路由未探查通过。

## 验收

- `bench/x39_misc_arch_sweep.py --json docs/x39_misc_arch_sweep.json`：**3/3 OK**
- `tests/test_xpu_x39_misc_arch.py`：**5 passed**（3 个整模型 +
  FNet Fourier 改写幂等检查 + `multiply.Tensor` 别名注册检查）
- 全量 `pytest tests -o addopts="" -q --disable-warnings`：**515 passed**（309.39s）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项（324.4s）**
- ATen lowering 注册表：**360** 键

## 遗留 / 下一阶段候选（X40）

- `reformer` 导出图 dropout 节点清理/输出规格同步；
- `GraniteMoe* / JetMoe` 旧式 MoE 动态路由静态化；
- `LongcatFlash` / `NllbMoe` 导出构造问题；
- FNet `use_tpu_fourier_optimizations=True` 的复数 einsum 支持；
- topk 双输出合并 pass、qwen3_next seq32/64 VPUX 编译限制；
- 掩码 sum 长上下文 f32 精度路径。
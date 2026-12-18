# 注意力精度收口：Softmax 算后除 IR pass（2026-12-18）

## 能力

新增 `npux/ir/softmax_div.py::rewrite_softmax_matmul(graph, min_key_len=512)`（别名 `apply_softmax_div`）：

- 匹配 `Softmax(S)`（输出只被 MatMul 作为第一输入消费、softmax 轴长度 `> min_key_len`，默认 512）→ 改写为
  `ReduceMax → Sub → Exp → ReduceSum(keepdims) → MatMul(e, V) → Div`，即 `(exp(S-max) @ V) / sum(exp)`。
- `softmax 轴 ≤ 512`、存在非 MatMul 消费者、Softmax 输出本身是图输出时原样保留（融合 Softmax 路径更省时）。
- 返回新图与统计 `{rewritten, skipped, min_key_len, details:[{softmax, axis, key_len, matmuls}]}`；原图不修改。
- `npux/dynamic/exporter.py::build_dynamic_graph(..., softmax_div_min_key=None)` 接入该 pass，metadata 写 `softmax_div` 统计（默认关闭保持旧行为）。

## 验证

- `tests/test_softmax_div.py` 4 项：
  1. 形状 (2,4,600) 长 key 改写后无 Softmax，含 ReduceMax/Sub/Exp/ReduceSum/MatMul/Div；CPU 输出 vs 原图 maxabs<1e-4、cos>0.999999。
  2. key=64 不改写，保持 Softmax+MatMul。
  3. Softmax 输出有 Relu 第二消费者时不改写。
  4. 真实 NPU 路径（(1,1,4,600) @ V(600,32)，build_dynamic_graph 开 `softmax_div_min_key=512`）输出 finite，vs f32 CPU 参考 cos>0.999、vs CPU IR cos>0.999，record device=npu。
- 真实 NPU 长序列对比（shape (1,1,4,4096) @ V(4096,32)，f16，vs f32 CPU 参考）：
  - 原融合 Softmax→MatMul：cos=0.9988123，relL2=4.888e-2，maxabs≈8e-4，build 0.62s，中位 wall 9.01ms。
  - 改写后算后除：**cos=0.9999997，relL2=8.451e-4（约 58× 改善）**，maxabs<1e-4，build 0.11s，中位 wall 9.36ms。
- 全量 `pytest tests` **105 passed**。

## 边界

- 仅覆盖 Softmax 输出直接喂 MatMul(input[0]) 的注意力写法；经 Reshape/Transpose 或输出被多处消费的图不改写。
- 真实 SDXL 长序列（Q=4096）下算后除的中间量会落内存，p12 实测单段 62→159ms；本 pass 按 key 长度开关（>512 才拆），cross-attention 保持融合 Softmax。

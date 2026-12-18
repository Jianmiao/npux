
## 多段混合路由实测（2026-12-18，mobilenetv2 真实 IR 切成 2 段）

- 新增 `npux/dynamic/graph_split.py::split_graph(graph, op_index)`：按拓扑序号把自研 IR 图切成两段，跨段张量自动成为左段输出/右段输入，权重按算子引用分配到所在段。
- 用真实 `artifacts/packs/mobilenetv2_ir`（100 ops）在 op_index=50 切成 `mnet_a`（50 ops，90 权重，含 54 个动态浮点权重 0.36MB）/`mnet_b`（50 ops，86 权重，6.61MB），导出 `artifacts/packs/mobilenetv2_2seg`（2 段，pool 6.98MB，构建 3.11s）。
- 正确性：`run --plan auto` 2 段拆分输出 vs 原单段包 NPU 输出 **maxabs=0.0、cos=1.0（bit-exact）**。
- `cli profile --devices npu,cpu --repeat 2 --warmup 1` 实测段耗时：
  | 段 | NPU | CPU | NPU 加速 |
  |---|---:|---:|---:|
  | mnet_a | 4575.0 µs | 16208.5 µs | 3.54× |
  | mnet_b | 2003.0 µs | 14729.5 µs | 7.35× |
- `run --plan auto --auto-profile`：读到 profile，`source=profile predicted=7679.4us assignment={'mnet_a':'npu','mnet_b':'npu'}`，3 次平均 wall **9.169 ms**（预测误差约 +19%，含 Python/同步开销）。
- 手动混合 `{"segments":{"mnet_a":"npu","mnet_b":"cpu"}}`：3 次平均 wall **30.315 ms**（mnet_a 6.194ms + mnet_b 14.183ms + 跨设备传输/边界），输出 vs 原包 NPU maxabs=0.00269、cos=0.99999958；纯 CPU wall **48.413 ms**。
- 结论：当前段耗时都落在 NPU 一侧更划算（CPU 段本身 14–16ms，远超 5.4ms 跨设备切换代价），自动路由正确收敛到全 NPU；跨设备混合路径本身正确但暂不占优，等出现 CPU 极便宜的段（如小 shape/控制段）或更长流水线时 DP 才会自动切混合。
- 回归：新增 `tests/test_graph_split.py` 3 项（切点/跨段张量/权重分配、非法切点、拆分 pack CPU 回放与参考一致）；全量 `pytest tests -q` **95 passed**。

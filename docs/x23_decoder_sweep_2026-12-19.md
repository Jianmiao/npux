# X23 执行报告：decoder 架构第三轮 + f16 数值健壮性（2026-12-19）

## 一、结论

- `bench/x23_decoder_sweep.py` **11/11 单段全 NPU**：0 回退、compile_errors 为空，cos ≥ 0.9999965、maxabs ≤ 5.2e-3（相对 ref 峰值 ≤ 3.2e-3）。
- X22 基线复跑 `bench/x22_decoder_sweep.py` **6/6 单段全 NPU**，无回归。
- 全量 `pytest tests` **375 passed**（X22 的 357 + 本轮新增 18）；`bench/selfcheck.py --full` **ALL GREEN 3 项 137.3s**。
- lowering 注册表 **336 → 339** 键（`broadcast_to.default`、`broadcast_to`、`pow.Scalar`）。
- 新增文件：`bench/x23_decoder_sweep.py`、`docs/x23_decoder_sweep.json`、`tests/test_xpu_x23_decoder_sweep.py`、`tests/test_xpu_x23_lowering.py`、`npux/ir/rmsnorm_scale.py`。

## 二、11 个 decoder 用例结果

| 用例 | 节点数 | fallback | 段数 | cos | maxabs | rel |
|---|---|---|---|---|---|---|
| `falcon_mqa` | 87 | 0 | 1 | 0.999999900 | 1.60e-4 | 6.26e-4 |
| `falcon_nd` | 93 | 0 | 1 | 0.999999880 | 2.20e-4 | 7.20e-4 |
| `falcon_alibi` | 70 | 0 | 1 | 0.999999899 | 1.83e-4 | 7.15e-4 |
| `gpt_bigcode_l1` | 65 | 0 | 1 | 0.999999873 | 2.00e-4 | 6.45e-4 |
| `persimmon_l1` | 98 | 0 | 1 | 0.999999871 | 1.87e-4 | 7.83e-4 |
| `olmo_l1` | 96 | 0 | 1 | 0.999999577 | 3.45e-3 | 1.16e-3 |
| `olmo2_l1` | 127 | 0 | 1 | 0.999996550 | 9.90e-4 | 3.15e-3 |
| `bloom_l1` | 83 | 0 | 1 | 0.999999886 | 2.39e-4 | 6.29e-4 |
| `gptj_l1` | 114 | 0 | 1 | 0.999999863 | 2.98e-4 | 1.14e-3 |
| `mpt_l1` | 63 | 0 | 1 | 0.999999781 | 2.95e-4 | 1.29e-3 |
| `gemma2_l1` | 152 | 0 | 1 | 0.999998784 | 5.13e-3 | 1.46e-3 |

口径：0 回退 + 单段全 NPU + compile_errors 为空 + cos ≥ 0.9999 + maxabs ≤ 1e-2（或相对 ref 峰值 ≤ 1e-2）。

## 三、本轮修复与新增

### 1. 前端 lowering / 导出修复（`npux/frontend/aten_lowering.py`、`torch_export.py`）

- **`index.Tensor` None 占位**：支持 `x[:, None, :]` 等下标里的 None 占位；单个非 None 索引且位置 > 0 时走常量内联或运行时 `Cast(i32)+Reshape+Gather`，全 None 直接拷贝，明确拒绝 slice 步长/非张量索引。
- **`broadcast_to` 别名**：`expand` 注册补 `broadcast_to.default`、`broadcast_to`（Falcon 变体使用）。
- **`flatten` 中间维合并**：`end != nd-1` 改为按目标 shape `Reshape`，补边界检查（Falcon `new_decoder_architecture` 的 `flatten(2,3)`）。
- **`repeat` rank 扩展**：`repeats` 长于输入时先在左侧补 1 维再 `Tile`（`GPT-J` 的 `embed_positions.repeat(1,1,1)`）；短于输入按 PyTorch 语义报错/限制。
- **`pow.Scalar`**：新增 `pow.Scalar` 注册（MPT）。
- **bf16 常量子图折叠**：`_const_eval_torch` + `_fold_bf16_const_node` 只在节点输出/直接输入为 bf16 时用真实 torch CPU 递归求值折叠成 f32 inline weight，失败保留原 dtype 守卫拒绝；既有 bf16 守卫测试不变。
- **f16 安全标量大数**：新增 `_F16_SAFE_BIG=30000.0` 与 `_safe_f16_scalar()`，`where.ScalarOther/ScalarSelf` 与 `masked_fill` 的标量大数/±inf 钳到 ±30000，避免 MPT 的 `finfo(float32).min` 转 f16 变 -inf 后 `inf*0=NaN`。
- **`to(bool)` 数值语义修正**：float16/float32 → bool 不再恒等返回，改为 `Sub(x,0)→Abs→Mul(4096)→Clip(0,1)` 生成 0/1 数值掩码（MPT `where(...).to(bool)` 掩码链路）。
- **修复 `where.ScalarSelf` 参数顺序 bug**：`ScalarSelf` 的参数是 `(condition, scalar_self, tensor_other)`；原逻辑在 `other` 是张量时把标量当张量操作数，既没走 `_safe_f16_scalar` 又形状错误（实测产生 overflow cast 警告和错误输出）。现按两参数各自是否节点分别处理，并加入 `test_where_scalar_f16_clamp_and_to_bool` 双向覆盖。
- **导出图死代码清理（DCE）**：`partition_exported` 在过滤出 user outputs 后，迭代删除不在图输出且无存活消费者的 `call_function` 节点并重建 consumers；Gemma2 导出图残留的未用滑窗 bool 分支被清掉，整图从 npu/fallback/npu 变为单段全 NPU。
- **RMSNorm 幂次缩放重写（`npux/ir/rmsnorm_scale.py`）**：识别 `Pow(x,2)→ReduceMean(axes=-1,keepdims=1)→Add(eps)→Sqrt→Div(1,s)→Mul(x,inv)`（中间单消费者），改写为 `xs=x*k, Pow(xs,2), eps*k², Mul(xs,inv)`。固定 `k=64` 会让 Gemma2（embedding 乘 sqrt(hidden) 后激活可达 5.4）平方溢出成 inf、整行输出归零（cos 0.9535）；改用 **`DEFAULT_SCALE=8.0`**：平方溢出阈值抬到 `|x|<32`，同时小激活 OLMo2 仍保精度。实测 OLMo2 小激活 maxabs 0.137（不改写）→ 9.9e-4（全模型 cos 0.9999966），Gemma2 全模型 cos 0.9999988 / maxabs 5.13e-3。

### 2. 测试

- `tests/test_xpu_x23_decoder_sweep.py`：11 个 decoder 架构整网用例（断言 0 回退、单段、无编译错误、cos/maxabs）。
- `tests/test_xpu_x23_lowering.py`：7 项单元测试，覆盖 repeat rank 扩展、pow.Scalar、where ScalarOther/ScalarSelf + to(bool) 掩码链、导出图 DCE、RMSNorm 小激活精度、RMSNorm 大激活不溢出。
- 合计新增 **18 项**测试；全量 **375 passed**。

## 四、遗留 / 下一步候选

- `qwen2_moe` 仍有约 12 个 fallback：bool 掩码 `and/expand`、`topk` 缺静态 shape、`argsort`、`empty_like`、`histc`、`transformers.grouped_mm_fallback` 等，需单独评估 MoE 路由链下沉成本。
- `deepseek_v3` 上次探针 config 参数导致 shape `[-1,8,0]` 报错，尚未用正确微型 config 判定支持性。
- `gptj`/`bloom`/`falcon_alibi` 运行时仍有 `ir_export.py` f16 cast overflow RuntimeWarning（输出数值达标），可在后续清理，确认警告来源为折叠常数还是中间常量。
- X24 候选：MoE decoder（Qwen2-MoE / Mixtral / DeepSeek 微型）算子补齐，或把 f16 数值/常量导出警告归零。

## 五、复现命令

```powershell
.\.venv\Scripts\python.exe -u bench\x23_decoder_sweep.py --json docs\x23_decoder_sweep.json
.\.venv\Scripts\python.exe -u bench\x22_decoder_sweep.py
.\.venv\Scripts\python.exe -m pytest tests\test_xpu_x23_lowering.py tests\test_xpu_x23_decoder_sweep.py -o addopts="" -q --disable-warnings
.\.venv\Scripts\python.exe -m pytest tests -o addopts="" -q --disable-warnings
.\.venv\Scripts\python.exe -u bench\selfcheck.py --full
```
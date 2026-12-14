# Qwen3.5 4B 在 Intel NPU 上的数值质量核查与混合执行

日期：2026-12-14（P10-D3）

## 结论

桶化（seq=8/16/32）的 **编译与执行链路已经跑通**，但全 NPU 前向的数值质量不达标：L0 层输出 cos 只有 0.948，整模型 logits cos 0.8187。

已经找到质量可用且尽量保留 NPU 的执行形态：**线性层切成 NPU 前缀 + CPU recurrent + NPU 后缀，全注意力层全 NPU**。整模型 logits cos 回到 0.9999989，top8 与全 OV 逐位一致；32 层执行 2.72 s，并已用可变 attention mask 跑出连续 16 token 生成。

根因不是 f16 本身，也不是 ONNX 图语义。逐层对拍结果：

| 路径 | L0 输出 cos vs PyTorch f32 |
|---|---:|
| PyTorch f16 | 0.99999943 |
| OpenVINO CPU f16 | 0.99999998 |
| NPUForge NPU f16（修 l2norm 后） | 0.94815722 |

也就是说，**同样的 f16 权重和 ONNX 图，PyTorch 与 OpenVINO CPU 都能保持 f32 级精度，只有 NPU 路径明显分叉**。这是 NPU 侧 f16 算子实现/累加精度问题，不是模型不能跑。

## 已定位的两个数值问题

### 1. l2norm 的 f16 平方下溢（已修）

Qwen3.5 线性注意力的 q/k l2norm 使用 `1/sqrt(sum(x^2)+eps)`。NPU 在平方、求和阶段把很小的项 flush 成 0，导致分母偏小、倒数偏大：

- 修复前：`Div_1` 输出 cos 0.99509，范数 89.94 vs OV 75.05，最小分母 0.01814 vs 0.02316。
- 修复方式：按 head 先把 x 缩放到 max≈32，再做平方/求和/开方/除法；因为 l2norm 对缩放不变，最终结果等价。
- 修复后：`Div_1` cos 0.99999987，L0 的 q/k 归一化段与 OV 对齐。

补丁脚本：`bench/patch_l2norm_scale.py`，可直接对任意含该模式的静态 ONNX 图插入缩放节点。

### 2. 线性注意力 recurrent 段仍然是误差主源（未修）

修完 l2norm 后，L0 的各段误差：

| 段 | cos | 备注 |
|---|---:|---|
| input_layernorm | 0.99999992 | 正常 |
| conv1d | 0.99999991 | 正常 |
| q/k l2norm | 0.99999987 | 补丁后正常 |
| ScatterND 状态更新 | 0.99943529 | 开始分叉 |
| 第二次 ScatterND | 0.99933004 | |
| RMSNormGated 输出 | 0.99799857 | 范数 107.03 vs 107.32 |
| 残差 Add | 0.97442030 | 范数 6.72 vs 7.63 |
| post_attention_layernorm | 0.87529887 | 归一化放大偏差 |
| gate_proj MatMul | 0.87199598 | |
| MLP down_proj | 0.95377328 | |
| L0 最终输出 | 0.94815722 | |

关键的“放大器”是 **out_proj**：线性注意力分支的 0.2% 级偏差经过 `out_proj` 后变成 2.6% 级，再叠加残差，L0 就掉到 0.948。隔离测试确认 `out_proj` / `gate_proj` 这两个 MatMul 本身在相同输入下 NPU vs OV cos 达 0.999999999，所以不是 MatMul 单独算错，而是 **recurrent 段的偏差方向被 out_proj 放大**。

recurrent 段包含大量 `Exp / Sub / Mul / Add / ScatterND` 的逐 token 累积，NPU 的 f16 实现与 IEEE f16 有差异，PyTorch/OV 都没有这个问题。当前没有在 NPU 上找到既保持 f16 又能消除该偏差的等价改写；继续做需要 f32 累加或 recurrent 段重构。

## 质量保底方案：混合执行

既然 8 个 full attention 层的 NPU 数值稳定（此前 32 层对拍中 full 层 avg cos 0.999998），可以让：

- **24 个 linear attention 层**：走 OpenVINO CPU（f16，精度等价 PyTorch f32）；
- **8 个 full attention 层**：走 NPU（已缓存 blob）。

在 `"你好，介绍一下你自己"`（4 个真实 token + 4 个 eos pad，seq=8）上做 prefill，比较最后一个真实 token 的 logits：

| 方案 | logits cos vs 全 OV | top8 |
|---|---:|---|
| 全 NPU | 0.81871226 | `，` `<|im_end|>` `。` `（` `\n` `自己` `\n\n` `？` |
| 混合（24 OV + 8 NPU） | **0.99999925** | `，` `。` `吧` `<|im_end|>` `？` `\n\n` `\n` `和` |
| 全 OV（参考） | 1.0 | 同混合，逐位一致 |

混合方案的 top8 与全 OV **完全一致**，logits cos 0.99999925。也就是说，用 NPU 承担数值稳定的 full attention 层、用 CPU 承担数值敏感的 linear attention 层，可以在当前 NPU f16 限制下保住输出质量。

## 更细的三段切分：只把 recurrent 放 CPU，其余全 NPU

整层线性注意力回退 CPU 还是太“浪费 NPU”。进一步把线性层切成三段：

1. **NPU 前缀**：input_layernorm、qkv/z/b/a 投影、conv1d、q/k l2norm；
2. **CPU recurrent**：整段 gated delta rule（seq8 从 `Mul_6` 到 `Reshape_16`，约 197 个逐 token 算子；seq16/32 的最终输出节点名不同，切点按 `out_proj` 输入动态取）；
3. **NPU 后缀**：out_proj、残差、post_attention_layernorm、整个 MLP。

这样 NPU 仍然承担所有 MatMul、卷积和 MLP；CPU 只处理数值敏感、计算量很小的 recurrent 段。

L0 单层验证：

| 指标 | 值 |
|---|---:|
| split vs 全 OV cos | **0.9999993811** |
| 范数 | 7.39249 vs 7.39304 |
| 最大绝对差 | 0.001953（f16 量化级） |

整模型 32 层（24 个线性层用三段切分，8 个 full 层全 NPU）在同一个 seq=8 输入上：

| 方案 | logits cos vs 全 OV | top8 |
|---|---:|---|
| 三段切分 | **0.9999988697** | `，` `。` `吧` `<|im_end|>` `？` `\n\n` `\n` `和` |
| 全 OV | 1.0 | 同三段切分，逐位一致 |

三段切分在 seq=16 / seq=32 桶上也成立。L0 单层与完整桶的验证：

| seq | L0 split vs OV cos | 整模型 logits cos vs OV | 备注 |
|---:|---:|---:|---|
| 8 | 0.99999938 | 0.99999887 | top8 逐位一致 |
| 16 | 0.99999947 | 0.99999077 | top5 逐位一致；OV seq16 vs OV seq8 本身只有 0.9749，差异来自 pad/attention 语义，不是切分误差 |
| 32 | 0.99999955 | 0.99999043 | top5 逐位一致 |

seq 变化时 `Reshape_16` 不再是最终注意力输出；切分点必须取 `out_proj/MatMul` 的第一个输入（seq16 是 `Reshape_24`，seq32 是 `Reshape_40`）。第一版按固定节点名切分，seq16 的 CPU 段输出形状变成 `(1,32,1,128)`，整模 cos 掉到 0.8285；改成按 `out_proj` 输入动态取切点后恢复。


耗时（同一台机器，seq=8 单次 prefill，blob 已缓存）：

| 阶段 | 耗时 |
|---|---:|
| 预加载 48 个 NPU 段 + 编译 24 个 CPU recurrent 段 | 19.1 s |
| 32 层执行 | **2.72 s** |
| 最终 248320 词表 logits 投影（CPU） | 冷启 2.23 s / 热 0.04 s |
| 对照：全 NPU 32 层 | 2.0 s |
| 对照：全 OV 32 层 | 26.3 s |

三段切分的 2.72 s 已经接近全 NPU 的 2.0 s；24 次 NPU→CPU→NPU 段切换仍是主要差异。最终词表投影原来每次 memmap 读 1.27 GB BF16 权重约 17.7 s，改成 f32 常驻后热调用 0.04 s（`bf16_embed.logits_weight()`）。

seq=16/32 桶（blob 已缓存）：预加载 21.8 s / 32.1 s，32 层执行 2.74 s / 6.01 s。seq=32 的 warm 执行比旧记录 7.39 s 快，是因为 blob 已命中，不再把首次编译算进去。

**连续生成（无 KV/state cache 的基线）**：`bench/p10_qwen35_4b_generate.py` 每次把当前整段 token 重新前向，按最小桶 8/16/32 运行，16 个新 token 全部走 NPU 前缀/后缀 + CPU recurrent。关闭 thinking、用 chat template 后输出：

> 你好！我是 **Qwen3.5**，是通义千问

warm 解码在 seq16 桶约 0.3–0.5 s/token，seq32 桶约 0.6–1.0 s/token。这是功能闭环，不是性能形态；真正的 KV/state cache 还在下一步。

**padding 污染与可变 mask**：原导出图把 full attention 的 causal mask 固化成 `[1,1,S,S]` 常量，右侧 pad 会被最后一个真实 token 看到，生成时容易直接输出 `<|im_end|>`。已把 8 个 full-attention 层的 mask 常量改成图输入（`chain_L{li}_seq{S}_mask.onnx`），NPU 能编译并接受不同 mask，单层实测换 mask 输出差 0.576，生成质量随之恢复。

**CPU recurrent 替换尝试（暂不采用）**：手写 numpy 版逐 token gated delta rule + gated RMSNorm，单层对拍 cos 0.99999999，但整机跑到第 24 层必现 `0xC0000005`（访问冲突）；保留 24 个 OV CPU 子图时同一路径可跑完 32 层。判断是 VPUX 驱动在连续 NPU→纯 CPU→NPU 切换下的稳定性问题，不是数值问题，所以当前仍用 OV CPU 子图。

**这条结果把误差源钉死了**：NPU 前缀和后缀都没有问题，唯一需要 CPU 的就是 gated delta rule 的 recurrent 段。全 NPU 要达标，必须让 recurrent 段在 NPU 上以足够精度执行；在当前 VPUX f16 路径下做不到，三段切分是目前质量与 NPU 利用率最平衡的形态。


## 运行时数据（seq=8 prefill，单次冷启动）

| 方案 | 32 层耗时 | 说明 |
|---|---:|---|
| 全 NPU | 2.0 s | 96 个 blob 已缓存，纯加载+执行 |
| 全 OV CPU | 26.3 s | 每层 0.6–0.9 s 编译 + 执行 |
| 三段切分 | 2.72 s | 24 层 NPU 前缀/后缀 + 24 个 CPU recurrent 子图 |

三段切分已经接近全 NPU 的纯执行时间，剩余的段切换开销可以接受。连续生成目前是无 cache 重算，下一步补 KV/state cache 后，解码应从 0.6–1.0 s/token 降到百毫秒级。

## 复现命令

```powershell
cd "E:\Intel NPU推理后端自建"
& ".\.venv\Scripts\python.exe" bench\p10_qwen35_4b_hybrid.py
& ".\.venv\Scripts\python.exe" bench\p10_qwen35_4b_split.py
& ".\.venv\Scripts\python.exe" bench\p10_qwen35_4b_bucket_split.py --text "你好，介绍一下你自己" --bucket 16
& ".\.venv\Scripts\python.exe" bench\build_mask_variants.py
& ".\.venv\Scripts\python.exe" bench\p10_qwen35_4b_generate.py
```

产物（decode 相关的新图默认落在工作区 `C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-17\npuforge_decode`，可用 `DEC_OUT` 环境变量覆盖；`bench\artifacts\qwen35_4b` 只作只读源图）：

- `bench/artifacts/qwen35_4b/hybrid_logits.json`：三套完整 logits；
- `bench/artifacts/qwen35_4b/split_logits.json`：三段切分 seq8 logits；
- `bench/artifacts/qwen35_4b/bucket_split_summary.json`：seq8/16/32 三档 cos 与 top5；
- `bench/artifacts/qwen35_4b/bucket_split_runtime_seq16.json` / `_seq32.json`：warm 桶执行数据；
- `bench/artifacts/qwen35_4b/generate_nocache.json`：16 token 无 cache 生成记录；
- `bench/artifacts/qwen35_4b/chain_L{li}_seq{S}_mask.onnx`：8 个 full-attention 层的可变 mask 变体；
- `bench/patch_l2norm_scale.py`：l2norm 缩放补丁；
- `bench/build_recur_step.py`：线性层单 token 递推图（state cache）；
- `bench/build_decode_graphs.py`：seq1 `dec_prefix_L{li}.onnx`（带 conv_state）与 `dec_suffix_L{li}.onnx`；
- `bench/dbg_recur_step.py` / `dbg_recur_step_multi.py` / `dbg_decode_layer.py` / `dbg_decode_diag.py`：递推与整层 decode 对拍；
- `bench/bf16_embed.py`：BF16 embedding memmap + f32 logits 权重常驻。

## 单 token 递推图（state cache 的核心件，已落地并验证）

`bench/build_recur_step.py` 用 30 个节点手搭了线性注意力的单步递推：输入 `q,k,v,beta,g,z` 与 `state_in [1,32,128,128]`，输出 `out [1,1,4096]` 与 `state_out`，gated RMSNorm 一并放在图内。状态用 f32 保存（每层 2 MB，24 层合计约 50 MB），换掉整段图里的 f16 累进 ScatterND。

验证方式是把整段 `recur.onnx` 与「逐 token 喂 8 次单步图」对拍（`bench/dbg_recur_step.py`、`bench/dbg_recur_step_multi.py`），随机 hidden 走真实 prefix：

| 层 | COS_OUT | COS_STATE |
|---|---:|---:|
| L00 | 1.000000000000 | 1.000000000000 |
| L01 | 1.000000000000 | 0.999999999999 |
| L06 | 1.000000000000 | 1.000000000000 |
| L30 | 1.000000000000 | 1.000000000000 |

也就是说：状态递推这条路在数值上是闭合的，把「整段重算」换成真正逐 token decode 已经没有数学障碍。prefill 侧的终态提取点也定位了——整段图里最后一个输出形状为 `[1,32,128,128]` 的 `Add` 就是终态（seq8 时为 `Add_10`），做 ONNX surgery 时按形状抓即可，不必依赖节点命名。

**一个代价很高的坑（已定位并写进实现）**：q 的 `1/√K` 缩放不在 prefix 里，而是藏在 recurrent 图内部（`Mul_6 = Cast_1 × Reciprocal`）。这个线性注意力的 attn 幅度只有约 5.6e-4，方差约 2.5e-7，和 RMSNorm 的 `eps=1e-6` 同量级，所以归一化对输入尺度**不是**尺度不变的。手搭单步图时漏掉这个缩放，state 仍然精确（cos 1.0），但输出 cos 只有 0.883——之前手写 numpy / torch recurrent 对不上，根因就在这里，不是公式写错。

## full 层导出图的 mask 语义是错的（本轮实测确认）

`chain_L{li}_seq{S}_sim.onnx` 里的 causal mask 不是加性 `-inf`，而是一个 0/1 下三角矩阵，直接 `Add` 到 attention 分数上：可见位置 `+1`、未来位置 `+0`。也就是说未来 token 并没有被排除，只是少了一个 +1 的偏置。

把 mask 换成标准加性 mask（可见 0 / 屏蔽 -65504）后，L3 seq8 逐位置对拍：

| 位置 | cos | maxdiff |
|---|---:|---:|
| t=0 | 0.896 | 4.27 |
| t=1 | 0.875 | 2.64 |
| t=2 | 0.750 | 1.53 |
| t=3 | 0.898 | 2.41 |
| t=4 | 0.887 | 2.79 |
| t=5 | 0.888 | 1.37 |
| t=6 | 0.904 | 0.94 |
| t=7 | **1.000000** | 0.0001 |

最后一行 mask 全是 1，加一个常数不改变 softmax，所以**只取最后位置 logits 的 prefill / 生成完全看不出问题**——之前所有对拍都只比最后位置，因此这个 bug 一直被掩盖；前 7 个位置其实一直在被未来 token 污染。这也顺带解释了「把 mask 常量改成图输入后单层输出差 0.576」：那 0.576 就是污染量，不是随机波动。

结论：decode 图必须用 `-inf` 语义的 mask（可见 0 / 屏蔽 -65504），不能沿用这个 0/1 加性偏置；P10 阶段的「padding 污染」和它是同一族问题。

## 整层 decode 链路：24 个线性层已闭环

`bench/build_decode_graphs.py` 补上了 seq1 的两张图：

- `dec_prefix_L{li}.onnx`：`hidden[1,1,2560] + conv_state[1,8192,3]` → q,k,v,beta,g,z + `conv_state_new`。因果卷积改成「3 帧历史 + 当前帧」拼成 4 帧、`pads=0`，不再需要整段的「左 3 右 3 pad + 尾部 Slice」；q/k 的 16 头先 Tile 成 32 头再做 l2norm，全部照整段图的口径。
- `dec_suffix_L{li}.onnx`：o_proj + 残差 + post-layernorm + MLP + 残差全是逐 token 运算，只把静态形状从 8/16/32 改成 1，权重与节点原样保留。

对拍（随机 hidden 走 L0 seq8 整段三段切分作为基准）：

| 项 | 结果 |
|---|---:|
| prefix_dec 六路输出（q/k/v/beta/g/z）逐 token | 全部 cos 1.000000 |
| 线性层整层输出 | cos 0.99999999 |
| 逐 token（t=0…7） | 全部 1.000000 |

两个踩过的坑值得记下来：

1. **Tile 的顺序**。整段图是 `Unsqueeze(axis=3) → Tile([1,1,1,2,1]) → Reshape`，等价于「相邻复制」（head0, head0, head1, head1…）。我一开始直接对 `[1,16,128]` 用 `repeats=[1,2,1]`，得到的是「前 16 后 16」的顺序，q/k 头整体错位，输出 cos 掉到 0.03——state 侧完全正常，所以这类错误只会在整层对拍上暴露。
2. **Conv 必须是 4-D**。`[1,8192,4]` 直接进 Conv 会让前端报 `data_rank.compatible(filters_rank - 1)`，得先 `Unsqueeze(axis=2)` 成 `[1,8192,1,4]`，输出再 `Squeeze`。

单层 decode 步（prefix_dec + 递推图 + suffix_dec，OpenVINO CPU，warm）12.9 ms，×32 层约 412 ms/token；作为对比，当前无 cache 重算是 0.6–1.0 s/token。**这只覆盖 24 个线性层**，8 个 full-attention 层还没有 decode 图，所以现在还不能跑完整生成。

full 层待做的部分已经摸清：interleaved partial RoPE（q 16 头 × 512，k/v 4 头 × 256，rotary 只作用于每头前 64/256 通道，用 64×64 置换矩阵实现 rotate_half，kv 头 ×4 展开到 16），`cos/sin` 目前是按位置 0…7 烘成常量的，decode 要改成图输入 + past-KV 输入。

## 8 个 full-attention 层的 past-KV decode 图（已落地）

`bench/build_full_decode.py` 直接从一个 `chain_L{li}_seq8_sim.onnx` 里按节点关系抽权重重建一张 seq1 图：

- 结构：input_ln → q_proj(8192=16×512) 前 256 走 q_norm+RoPE、后 256 当 sigmoid gate；k/v 各 4×256 走 k_norm+RoPE；GQA 4→16（Unsqueeze→Tile([1,1,4,1,1])→Reshape，保持「每头连续复制 4 次」的顺序）；`q·kᵀ×0.0625 + mask → softmax → ·v`；⊙gate → o_proj → 残差 → post_ln → MLP。
- RoPE 用原图的 64×64 置换矩阵（`ScatterND_1_output_0`，上半块 -I）和 `cos/sin` 常量，两者都转成图输入，partial rotary 只作用于每头前 64 维。
- KV 用固定桶 `[1,16,K,K,256]`，按位置 `ScatterND` 写入（indices 是 `[16,3]` 的 `[0,head,pos]`），图直接吐回写好的 buffer，host 侧零整理。
- **mask 用 -inf 语义**（可见 0 / 屏蔽 -65504），不再沿用原图那个 0/1 加性偏置。

8 层全部对拍（每层与「mask 已换成 -inf 语义」的整段图逐 token 比）：

| 层 | COS | 单层 min(cos_tok) | 单步耗时 |
|---|---:|---:|---:|
| L03 | 0.999999995 | 0.999999983 | 9.49 ms |
| L07 | 0.999999992 | 0.999999977 | 9.56 ms |
| L11 | 0.999999986 | 0.999999963 | 9.42 ms |
| L15 | 0.999999972 | 0.999999936 | 9.44 ms |
| L19 | 0.999999986 | 0.999999942 | 9.42 ms |
| L23 | 0.999999978 | 0.999999947 | 9.52 ms |
| L27 | 0.999999975 | 0.999999928 | 9.76 ms |
| L31 | 0.999999985 | 0.999999963 | 9.37 ms |

## 端到端逐 token decode：32 层跑通（无重算）

`bench/run_decode_e2e.py` 把 32 层串起来逐 token 推理，每层 cache 常驻：

- 24 个线性层：`dec_prefix`(NPU) → `recur_step`(CPU, f32 state) → `dec_suffix`(NPU)，conv_state 与 recurrent state 都跨 token 保存；
- 8 个 full 层：`dec_full`(NPU)，past-KV 桶 + mask 跨 token 维护。

参考基准是同一批图跑的整段 prefill（full 层 mask 修正为 -inf）。结果（4 个真实 token + 4 个 pad，seq8）：

| 项 | 结果 |
|---|---:|
| 32 层逐层 min cos（跨 token 取最小） | 0.999905（最低在 L29） |
| 最终 hidden 全位置 cos | 0.999978 |
| logits cos | 0.999953 |
| top5 | 完全一致（`<|im_start|>` / `Human` / `<|im_end|>` / `基于` / `Here`） |
| 端到端 | **505 ms/token**（32 层，80 次 infer） |

耗时对比：无 cache 重算 0.6–1.0 s/token，现在 505 ms/token。当前瓶颈已经从「算」变成「调度」——每 token 要发 80 次 OV infer（24×3 + 8），单次固定开销占了明显比例；把调度收进执行器（减少 Python 侧往返、state 零拷贝）是下一步的主攻方向，而不是换算子。

## 真正跑起来：4B 在 NPU 上自回归生成

`bench/run_decode_generate.py` 把这套 decode 循环接成生成器（prompt 逐 token 过 32 层，最后位置取 logits，greedy 续写）。第一版实测：

```
prompt 4 token → prefill 3.34s
生成 12 token 16.57s → 1381 ms/token
```

拆开看，**1381 ms 里 logits 占了 1137 ms，32 层前向只要 244 ms**。原因很直白：tied embedding 的 `[248320, 2560]` 权重在 CPU 侧是 f32（2.54 GB），每次 logits 都要整表扫一遍，有效带宽只有 ~2.2 GB/s。

修法是把最后这一层投影单独做成一张 f16 MatMul 图（`bench/build_logits_graph.py`，权重 1.18 GB），编到 GPU 上：

| logits 实现 | 单次耗时 |
|---|---:|
| CPU numpy（f32 常驻） | 1137 ms |
| GPU（f16 MatMul 图） | **18–22 ms** |

接上之后（16 token）：

```
生成 16 token 4.78s → 299 ms/token
  其中 32 层前向 277 ms/token，logits 22 ms/token
```

生成样例（greedy，未调参）：

```
，并说明你与ChatGPT的区别。

<think>你好
```

速度曲线：整段重算 0.6–1.0 s/token → 505 ms/token（纯 decode 链路） → **299 ms/token**（logits 卸载后）。32 层 decode 本身 277 ms，已经低于「80 次 infer 的固定开销 + 24 层 f32 递推」的预期下限附近，继续压要动调度层了。

## padding 无关性复核（已彻底修掉）

mask 换成 -inf 语义之后，同一段 8 token 分别走 seq8 桶（无 pad）与 seq16 桶（8 真实 + 8 pad），pad 在 key 维被屏蔽，逐位置对比（`bench/dbg_pad_invariance.py`）：

| 层 | 屏蔽 pad | 不屏蔽（旧行为） |
|---|---:|---:|
| L03 | **1.000000**（8 位全 1） | 0.7436 ~ 0.9996 |
| L07 | **1.000000** | 0.9086 ~ 0.9958 |
| L11 | **1.000000** | 0.9337 ~ 1.0000 |
| L15 | **1.000000** | 0.9363 ~ 0.99998 |
| L19 | **1.000000** | 0.8452 ~ 0.9974 |
| L23 | **1.000000** | 0.8136 ~ 0.9972 |
| L27 | **1.000000** | 0.6918 ~ 0.9967 |
| L31 | **1.000000** | 0.7825 ~ 0.99999 |

整链 32 层也复核了（`bench/run_prefill_pad.py`）：同一段 4 token 文本，seq8 桶（4 真实 + 4 pad）与 seq16 桶（4 真实 + 12 pad）最后真实 token 的 **logits cos = 1.000000000**，top5 完全一致。

也就是说 pad 数量现在对结果零影响——不是「误差可忽略」，是逐位相同。

## 常驻内存基线（D4 门禁的起点）

`--max-new 2` 跑完实测峰值工作集 **20.12 GB**，拆开看：

| 阶段 | 峰值 |
|---|---:|
| 加载 8 层 / 16 层 / 24 层 / 32 层 | 4.1 / 7.7 / 11.1 / 14.5 GB |
| 加 logits 图与推理临时 buffer 后 | 20.12 GB |

每层 decode 图加载约 450 MB（ONNX 205 MB + IR 副本 + 编译期权重），而 f16 权重本身只有 ~230 MB。D4 要求 ≤10 GB，还差一倍，缺口全部来自「ONNX 解析 + IR 中间态」而不是模型本身。

下一步的两条压缩路径：
1. 把 32 层编译产物做成 blob 常驻（复用 `bench/npu_blob_cache.py` 的 BlobCache），直接反序列化已编译模型，跳过 ONNX/IR 中间态，目标 ≤10 GB；
2. 权重走 int8（W8A16，权重 `Dq → MatMul`），每层从 230 MB 降到 115 MB，同时满足 cos ≥0.99 与连续 16 token 的门禁。

## D4：int8 常驻达标（含 logits 投影）

`bench/probe_int8_layer.py` 是通用的「MatMul 权重 per-output-channel 对称量化 + DequantizeLinear」改写器（`axis=1`，因为权重在 ONNX 里是 `[in, out]`；小于 256 的常量如 RoPE 置换矩阵跳过）。`bench/build_int8_decode.py` 把 32 层全量量化。

单层验证（dec_full_L3，kv32）：

| 项 | f16 | int8 |
|---|---:|---:|
| ONNX 体积 | 205 MB | 103 MB |
| NPU 编译后 RSS 增量 | +474 MB | +256 MB |
| 精度 | — | cos 0.999996 / maxdiff 0.019 |

全量之后，再把 tied embedding 的 logits 投影也量化（1213 MB → 607 MB，随机输入 cos 0.999929，top5 不变）。

**32 层 + logits 全 int8 的端到端**（16 token 生成，文本与 f16 版逐 token 完全一致）：

| 配置 | 峰值 RSS | ms/token | 32 层前向 | logits |
|---|---:|---:|---:|---:|
| f16 | 20.12 GB | 299 | 277 ms | 22 ms |
| **int8** | **9.98 GB** | **187** | 177 ms | 10 ms |

int8 不只省内存，还更快——权重带宽减半直接体现在 32 层前向上（277 → 177 ms）。

严格对拍（`run_decode_e2e --int8 1`，随机 hidden，与 f16 整段 prefill 比）：

| 项 | 结果 |
|---|---:|
| logits cos | **0.991388** |
| 最终 hidden cos | 0.995409 |
| 逐层 min cos | 0.978（L29） |
| top5 | 前 4 名一致，第 5 名不同 |

**D4 三条件的结论**：峰值 9.98 GB（门槛 10 GB）、logits cos 0.9914（门槛 0.99）、连续 16 token 生成 —— 三项都过，但两条都卡在线上，余量很薄。

余量风险要记清楚：
1. 9.98 GB 只比门槛低 20 MB，重复跑可能有波动；真正要留余量得靠自研执行器（80 张图各带一份常驻 infer buffer，这部分 4.8 GB 是 OV 的固定开销，我们自己能省）。
2. logits cos 0.9914 是随机输入下的最坏情形；真实文本生成 16 token 与 f16 逐 token 相同，实际可用性更好。若要更稳，可以对 q/k/v 保留 f16、只量化 o_proj 与 MLP 三个大矩阵（它们占每层权重的 80%）。

## 下一步

1. ~~补 8 个 full-attention 层的 past-KV decode 图~~（已完成，见上）；
2. ~~用可变 mask 的 full 层重跑 seq8/16/32 prefill 对拍~~（已完成：逐位相同，见上）；
3. ~~评估 4B int8 常驻（D4），峰值 ≤10 GB、logits cos ≥0.99~~（已完成：9.98 GB / 0.9914 / 16 token，卡线达标，见上）；
4. 统一 `--bucket auto` 入口，并把 Python 段调度收进 NPUForge 执行器（当前 80 次 infer/token 的固定开销是下一个瓶颈）；
5. KV 桶从 32 扩到 128/256，验证长上下文下 mask 与 ScatterND 的稳定性。


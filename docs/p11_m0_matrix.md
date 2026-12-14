# P11-M0 准入矩阵

> 生成时间：2026-12-14 09:18:48　·　full=9 hybrid=0 fail=1 not_run=2 known=1

| 模型 | 域 | 状态 | cos | 编译 s | 运行 s | 峰值 MB | F 码 | 根因 | 下一步 |
|---|---|---|---:|---:|---:|---:|---|---|---|
| resnet18 | cv | full | 0.9999997 | 0.156 | 1.124 | 602.6 | - | - | - |
| mobilenetv2 | cv | full | 0.9999834 | 0.058 | 0.664 | 478.4 | - | - | - |
| bert-base | nlp | full | 0.9999996 | 0.146 | 9.562 | 1893.5 | - | - | - |
| whisper-tiny-encoder | audio | full | 0.9999998 | 0.033 | 2.635 | 1045.5 | - | - | - |
| qwen2.5-0.5b-prefill | llm | full | 0.9999995 | 0.341 | 27.997 | 5197.9 | - | - | - |
| vit_b_16 | cv | full | 0.9999986 | 1.025 | 9.355 | 2837.7 | - | - | - |
| convnext_tiny | cv | full | 0.9999996 | 0.335 | 2.667 | 1259.5 | - | - | - |
| swin_t | cv | fail | - | 1.202 | - | 1147.8 | F3 | shape 链未闭合/轴语义错位 | 补静态折叠、shape 传播，归一化负维度 |
| deeplabv3_resnet50 | cv | full | 0.9999994 | 0.45 | 5.031 | 1835.1 | - | - | - |
| gpt2_tiny | nlp | full | 0.9999991 | 0.046 | 0.723 | 670.5 | - | - | - |
| qwen3.5-9b | llm | not_run | - | - | - | - | F5 | 9B Q4 需先展开/量化直通；NPU 当前只吃 f16 静态图 | P11-M1：先做单层 f16 探针，再决定逐层流式或 int8 常驻 |
| cohere-transcribe | asr | not_run | - | - | - | - | F1 | safetensors 架构构造器未接 Cohere ASR（Conformer | P11-W1：读 config/modeling，先让 nf.load 产出可分析图 |
| qwen3.5-4b | llm | known | - | - | - | - | - | - | 保持三段切分；P11 不重跑，只做回归 |

> M1 后续：9B 单层已用“attention 段 + MLP 段”两段 NPU 跑通，seq16 最终 cos 0.99787，单段 NPU 驻留 288.9MB；单图整层仍只有 cos 0.8478。详见 `docs/p11_m1_9b.md`、`bench/m1_qwen35_9b.json`。M0 快照中的 `not_run` 保留为当时状态。

## 口径

- `full`：`device="npu"` 严格编译并整图执行，cos 对 CPU/torch 参考。
- `hybrid`：严格失败后 `device=None` 自动切分成功；回退段明细看 card 的 `auto.summary`。
- `not_run`：M0 只登记结构与阻断原因，执行在 M1/W1 攻坚。
- `known`：已有 P10 结论的基线，不重复跑。
- F 码见 `docs/p11_compatibility.md` 第六节；`unexplained_fail` 必须为 0。

## 完整卡

见 `bench/model_cards/*.json` 与 `bench/admission_matrix.json`。

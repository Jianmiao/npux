"""把 Qwen3.5-4B 的三段切分反向抽成 NFIR 契约图（W8 第一步：只抽取，不改执行）。"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT  # noqa: E402
from npuforge.nfir import NFGraph, Segment, Link, Verdict, TensorSpec, artifact_of  # noqa: E402
from transformers import Qwen3_5Config  # noqa: E402

H = 2560
FULL = [3, 7, 11, 15, 19, 23, 27, 31]
LINEAR = [i for i in range(32) if i not in FULL]


def build(bucket: int) -> NFGraph:
    g = NFGraph(
        name=f"qwen3.5-4b/seq{bucket}",
        root=OUT,
        meta={
            "model": "Qwen3.5-4B",
            "source": "hf-safetensors",
            "hidden": H,
            "layers": 32,
            "bucket": bucket,
            "scheme": "npu-prefix + cpu-recurrent + npu-suffix",
        },
    )

    def hspec(name):
        return TensorSpec(name, (1, bucket, H), "float16")

    prev = None
    for li in range(32):
        if li in LINEAR:
            d = f"split_L{li}_seq{bucket}"
            pre_id, rec_id, suf_id = f"L{li}.pre", f"L{li}.rec", f"L{li}.suf"
            cut = [TensorSpec(f"cut{i}", (1, 32, bucket, 128), "float16") for i in range(3)]
            cut += [TensorSpec(f"cut{i}", (1, 32, bucket), "float16") for i in range(3, 5)]
            cut += [TensorSpec("cut5", (1, bucket, 4096), "float16")]
            g.segments += [
                Segment(pre_id, li * 3, "npu", [hspec("hidden")], cut, 0,
                        [artifact_of(OUT, f"{d}/prefix.onnx")],
                        "qkv/z/b/a 投影 + conv1d + qk l2norm"),
                Segment(rec_id, li * 3 + 1, "cpu", cut, [TensorSpec("recur_out", (1, bucket, 4096), "float16")], 197,
                        [artifact_of(OUT, f"{d}/recur.onnx")],
                        "gated delta rule 逐 token + gated RMSNorm"),
                Segment(suf_id, li * 3 + 2, "npu",
                        [hspec("hidden"), TensorSpec("recur_out", (1, bucket, 4096), "float16")],
                        [hspec(f"L{li}.out")], 0,
                        [artifact_of(OUT, f"{d}/suffix.onnx")],
                        "out_proj + 残差 + MLP"),
            ]
            g.links += [Link(pre_id, rec_id, "cut0"), Link(rec_id, suf_id, "recur_out")]
            if prev:
                g.links.append(Link(prev, pre_id, "hidden"))
            prev = suf_id
        else:
            fid = f"L{li}.full"
            g.segments.append(Segment(
                fid, li * 3, "npu",
                [hspec("hidden"), TensorSpec("attn_mask", (1, 1, bucket, bucket), "float16")],
                [hspec(f"L{li}.out")], 0,
                [artifact_of(OUT, f"chain_L{li}_seq{bucket}_mask.onnx")],
                "full attention + MLP，causal mask 作为图输入"))
            if prev:
                g.links.append(Link(prev, fid, "hidden"))
            prev = fid

    g.verdicts = [
        Verdict("gated_delta_rule(recurrent)", "cpu", "F4-f16-divergence",
                "整图 NPU f16 时 logits cos 0.8187；f16 逐 token 累积分叉，故 recurrent 段固定 CPU"),
        Verdict("linear_attn.qkv/z/b/a/out_proj", "npu", "full-npu",
                "单 MatMul 对拍 0.999999999，投影留在 NPU"),
        Verdict("full_attention", "npu", "mask-as-input",
                "causal mask 由常量改为图输入，NPU 可编译；换 mask 单层输出差 0.576"),
        Verdict("lm_head", "cpu", "memory-bound",
                "248320×2560 BF16 权重 1.27GB，f32 常驻后热调用 0.04s"),
    ]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", default="8,16,32")
    args = ap.parse_args()
    out = []
    for b in [int(x) for x in args.buckets.split(",")]:
        g = build(b)
        p = os.path.join(OUT, f"nfir_qwen35_4b_seq{b}.json")
        g.save(p)
        # round-trip 校验：重新读入后 hash 必须一致
        h1 = g.graph_hash()
        g2 = NFGraph.load(p)
        h2 = g2.graph_hash()
        print(g.summary())
        print(f"  pending={g.pending()[:5]}{'...' if len(g.pending()) > 5 else ''}")
        print(f"  round-trip hash {'OK' if h1 == h2 else 'MISMATCH'} {h1[:12]} / {h2[:12]}")
        print(f"  -> {p}", flush=True)
        out.append({"bucket": b, "hash": h1, "pending": len(g.pending()),
                    "segments": len(g.segments), "path": p})
    json.dump(out, open(os.path.join(OUT, "nfir_summary.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
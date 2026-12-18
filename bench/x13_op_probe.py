"""X13 算子覆盖探针（第二梯队）：把 X7 探针之外、真实模型里常见的 ATen 算子拉进来量化覆盖率。

X7 的 82 例已到 100%，但那 82 例是"最小可代表集"。这一份专门挑真实模型的真实用法：
SDXL UNet（padding/上采样/triu/分组卷积）、ResNet（ceil_mode 池化/分组卷积）、BERT/LLM
（var/std 归一化、argmax、cumsum、logsumexp）、whisper（conv1d/pad reflect）。

只做图切分（不编译），口径与 X7 一致：
``all_npu`` = 全图都能下沉，``partial`` = 有 NPU 段但仍有回退，``fallback`` = 全回退。

运行：
    .\\.venv\\Scripts\\python.exe bench\\x13_op_probe.py
    .\\.venv\\Scripts\\python.exe bench\\x13_op_probe.py --json docs\\x13_op_probe.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from x7_op_probe import _analyse  # noqa: E402  复用同一套切分分析


def _cases():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def m(fn):
        class _M(nn.Module):
            def forward(self, x):
                return fn(x)

        return _M

    x2 = lambda: torch.randn(2, 8)
    x3 = lambda: torch.randn(2, 8, 16)
    x4 = lambda: torch.randn(2, 3, 8, 8)
    x4g = lambda: torch.randn(2, 4, 8, 8)
    x4b = lambda: torch.randn(1, 4, 16, 16)
    x1d = lambda: torch.randn(2, 4, 32)
    xsp = lambda: torch.randn(2, 3, 32, 32)

    return [
        # --- 上采样 / 池化（SDXL、ResNet 常见） ---
        ("upsample", "bicubic2d", m(lambda x: F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)), x4),
        ("upsample", "nearest_exact", m(lambda x: F.interpolate(x, scale_factor=2, mode="nearest-exact")), x4),
        ("upsample", "bilinear_align_true", m(lambda x: F.interpolate(x, size=(16, 16), mode="bilinear", align_corners=True)), x4),
        ("upsample", "upsample_nearest1d", m(lambda x: F.interpolate(x, scale_factor=2, mode="nearest")), x1d),
        ("pool", "avg_pool2d_ceil", m(lambda x: F.avg_pool2d(x, 3, stride=2, ceil_mode=True)), xsp),
        ("pool", "max_pool2d_pad", m(lambda x: F.max_pool2d(x, 3, stride=2, padding=1)), xsp),
        ("pool", "avg_pool2d_count_include_pad_false",
         m(lambda x: F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)), x4),
        ("pool", "adaptive_avg_pool2d_7", m(lambda x: F.adaptive_avg_pool2d(x, (7, 7))), xsp),
        # --- 卷积族 ---
        ("conv", "conv2d_grouped", lambda: nn.Conv2d(4, 4, 3, padding=1, groups=2), x4g),
        ("conv", "conv2d_depthwise", lambda: nn.Conv2d(4, 4, 3, padding=1, groups=4), x4g),
        ("conv", "conv2d_nobias", lambda: nn.Conv2d(3, 4, 3, padding=1, bias=False), x4),
        ("conv", "conv1d", lambda: nn.Conv1d(4, 4, 3, padding=1), x1d),
        ("conv", "conv_transpose2d_stride2_bias", lambda: nn.ConvTranspose2d(4, 4, 4, stride=2, padding=1), x4g),
        # --- 形状（步长切片 / 展开 / 翻转） ---
        ("shape", "slice_step2", m(lambda x: x[..., ::2]), x2),
        ("shape", "narrow", m(lambda x: x.narrow(1, 2, 4)), x2),
        ("shape", "flip", m(lambda x: torch.flip(x, dims=[1])), x2),
        ("shape", "roll", m(lambda x: torch.roll(x, 1, dims=1)), x2),
        ("shape", "repeat_interleave", m(lambda x: torch.repeat_interleave(x, 2, dim=1)), x2),
        ("shape", "repeat", m(lambda x: x.repeat(1, 2)), x2),
        ("shape", "expand", m(lambda x: x.unsqueeze(0).expand(3, 2, 8)), x2),
        ("shape", "unbind", m(lambda x: x.unbind(dim=1)[0]), x3),
        ("shape", "triu", m(lambda x: torch.triu(x.unsqueeze(0))), lambda: torch.randn(4, 4)),
        ("shape", "tril", m(lambda x: torch.tril(x.unsqueeze(0))), lambda: torch.randn(4, 4)),
        ("shape", "pixel_shuffle", m(lambda x: F.pixel_shuffle(x, 2)), lambda: torch.randn(1, 4, 8, 8)),
        ("shape", "unfold", m(lambda x: x.unfold(1, 4, 4)), lambda: torch.randn(2, 8)),
        ("shape", "cat3", m(lambda x: torch.cat([x, x, x], dim=-1)), x2),
        # --- pad 变体 ---
        ("pad", "pad_reflect", m(lambda x: F.pad(x, (2, 2), mode="reflect")), x2),
        ("pad", "pad_replicate", m(lambda x: F.pad(x, (2, 2), mode="replicate")), x2),
        ("pad", "pad_circular", m(lambda x: F.pad(x, (2, 2), mode="circular")), x2),
        ("pad", "pad_constant_value", m(lambda x: F.pad(x, (1, 2), mode="constant", value=1.5)), x2),
        # --- 归约 / 统计 ---
        ("reduce", "argmax", m(lambda x: torch.argmax(x, dim=-1)), x2),
        ("reduce", "topk", m(lambda x: torch.topk(x, 2, dim=-1).values), x2),
        ("reduce", "cumsum", m(lambda x: torch.cumsum(x, dim=-1)), x2),
        ("reduce", "logsumexp", m(lambda x: torch.logsumexp(x, dim=-1, keepdim=True)), x2),
        ("reduce", "var_dim", m(lambda x: torch.var(x, dim=-1, keepdim=True, unbiased=False)), x2),
        ("reduce", "std_dim", m(lambda x: torch.std(x, dim=-1, keepdim=True, unbiased=False)), x2),
        ("reduce", "prod_dim", m(lambda x: torch.prod(x, dim=-1)), lambda: torch.rand(2, 8) + 0.5),
        ("reduce", "norm_p1", m(lambda x: torch.norm(x, p=1, dim=-1)), x2),
        ("reduce", "mean_neg_dims", m(lambda x: x.mean(dim=(-2, -1), keepdim=True)), x4),
        ("reduce", "amax_neg_pair", m(lambda x: x.amax(dim=(-2, -1), keepdim=True)), x4),
        # --- 逐元素补充 ---
        ("elementwise", "floor", m(torch.floor), x2),
        ("elementwise", "ceil", m(torch.ceil), x2),
        ("elementwise", "round", m(torch.round), x2),
        ("elementwise", "sign", m(torch.sign), x2),
        ("elementwise", "fmod_scalar", m(lambda x: torch.fmod(x, 2.0)), x2),
        ("elementwise", "remainder_scalar", m(lambda x: torch.remainder(x, 2.0)), x2),
        ("elementwise", "pow_tensor", m(lambda x: torch.pow(x.abs(), torch.full_like(x, 1.5))), x2),
        ("elementwise", "div_floor", m(lambda x: torch.div(x, 2.0, rounding_mode="floor")), x2),
        ("elementwise", "clamp_tensor_bounds", m(lambda x: torch.clamp(x, min=torch.full((1,), -0.5), max=torch.full((1,), 0.5))), x2),
        ("elementwise", "softmax_f32_dtype", m(lambda x: F.softmax(x, dim=-1, dtype=torch.float32)), x2),
        ("elementwise", "silu_inplace", m(lambda x: F.silu(x, inplace=True)), x2),
        ("elementwise", "threshold", m(lambda x: F.threshold(x, 0.0, 0.0)), x2),
        # --- 矩阵补充 ---
        ("matmul", "matmul_4d", m(lambda x: x @ torch.ones(1, 1, 16, 16)), lambda: torch.randn(2, 2, 8, 16)),
        ("matmul", "linear_nobias", lambda: nn.Linear(8, 4, bias=False), x2),
        ("matmul", "einsum_3op", m(lambda x: torch.einsum("bnd,bnd->bn", x, x)), x3),
        ("matmul", "addmm_beta0", m(lambda x: torch.addmm(torch.zeros(2, 4), x, torch.ones(8, 4), beta=0.0)), x2),
        ("matmul", "sdpa_scale", m(lambda x: F.scaled_dot_product_attention(x, x, x, scale=0.25)), lambda: torch.randn(2, 4, 6, 16)),
        # --- 归一化补充 ---
        ("norm", "group_norm_affine", lambda: nn.GroupNorm(2, 4), x4g),
        ("norm", "layer_norm_3d", m(lambda x: F.layer_norm(x, (16,))), x3),
        ("norm", "instance_norm_affine", lambda: nn.InstanceNorm2d(3, affine=True), x4),
        ("norm", "batch_norm_module", lambda: nn.BatchNorm2d(3).eval(), x4),
        # --- 索引补充 ---
        ("index", "index_select_dim0", m(lambda x: torch.index_select(x, 0, torch.tensor([1, 0]))), x2),
        ("index", "embedding_scaled", lambda: nn.Embedding(8, 4, scale_grad_by_freq=False),
         lambda: torch.randint(0, 8, (2, 6))),
        ("index", "masked_fill_bool", m(lambda x: x.masked_fill(x > 0, -1.0)), x2),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--group", default=None)
    args = ap.parse_args()

    import torch
    from npux.backends.npu import NpuBackend

    backend = NpuBackend()
    if not backend.available():
        print(f"X13 PROBE: NPU 不可用（{getattr(backend, '_err', None)}），仍继续只做图切分")

    rows = []
    for group, name, factory, inp in _cases():
        if args.group and group != args.group:
            continue
        torch.manual_seed(0)
        info = _analyse(factory(), (inp(),))
        row = {"group": group, "case": name, **info}
        rows.append(row)
        if not info["export_ok"]:
            tag, detail = "EXPORT_FAIL", info.get("export_error", "")[:90]
        elif info.get("partition_error"):
            tag, detail = "PARTITION_FAIL", info["partition_error"][:90]
        elif info["all_npu"]:
            tag, detail = "NPU", ",".join(sorted(set(info["npu_ir_ops"].values())))[:90]
        else:
            tag = "PARTIAL" if info["npu_nodes"] else "FALLBACK"
            detail = "; ".join(f"{k}={v}" for k, v in info["fallback_reasons"].items())[:140]
        print(f"[{tag:14s}] {group:12s} {name:30s} {info.get('npu_nodes', 0)}/{info.get('nodes', 0)}  {detail}")

    total = len(rows)
    all_npu = sum(1 for r in rows if r.get("all_npu"))
    partial = sum(1 for r in rows if r.get("export_ok") and not r.get("all_npu") and r.get("npu_nodes"))
    fallback = sum(1 for r in rows if r.get("export_ok") and not r.get("npu_nodes"))
    export_fail = sum(1 for r in rows if not r.get("export_ok"))
    print(
        f"\nX13 PROBE cases={total} all_npu={all_npu} partial={partial} "
        f"fallback={fallback} export_fail={export_fail} "
        f"coverage={all_npu / total * 100:.1f}%"
    )
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "torch": torch.__version__,
                    "cases": total,
                    "all_npu": all_npu,
                    "partial": partial,
                    "fallback": fallback,
                    "export_fail": export_fail,
                    "all_npu_coverage": round(all_npu / total * 100, 2),
                    "rows": rows,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"JSON -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
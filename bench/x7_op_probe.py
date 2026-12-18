"""X7 算子覆盖探针：逐个 ATen 算子族跑 torch.export + 切分，输出 NPU 覆盖与回退原因。

只做图切分（不编译、不跑 NPU），因此速度很快；用于决定「下一步补哪些 lowering」。
每个样例给出：是否导出成功、NPU 节点数/总节点数、回退节点及原因
（``unsupported_lowering:`` = 没有 lowering 或展开后 IR 不受支持；
``unsupported_capability:`` = 有 lowering 但 IR 未过 NPU 能力表）。

运行：
    .\\.venv\\Scripts\\python.exe bench\\x7_op_probe.py
    .\\.venv\\Scripts\\python.exe bench\\x7_op_probe.py --json docs\\x7_op_probe.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _cases():
    """返回 [(组名, 用例名, module_factory, input_factory)]。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def m(fn):
        class _M(nn.Module):
            def forward(self, x):
                return fn(x)

        return _M

    class _Linear(nn.Module):
        """真实 nn.Linear：权重是 lifted parameter，而不是字面量。"""

        def __init__(self, in_features, out_features):
            super().__init__()
            self.net = nn.Linear(in_features, out_features)

        def forward(self, x):
            return self.net(x)

    x2 = lambda: torch.randn(2, 8)
    x3 = lambda: torch.randn(2, 8, 16)
    x4 = lambda: torch.randn(2, 3, 8, 8)
    x4g = lambda: torch.randn(2, 4, 8, 8)
    xa = lambda: torch.randn(2, 4, 6, 16)
    xi = lambda: torch.randint(0, 5, (2, 6))

    cases = [
        # --- 激活 ---
        ("activation", "relu", m(torch.relu), x2),
        ("activation", "relu6_hardtanh", m(lambda x: F.hardtanh(x, 0.0, 6.0)), x2),
        ("activation", "hardswish", m(F.hardswish), x2),
        ("activation", "hardsigmoid", m(F.hardsigmoid), x2),
        ("activation", "leaky_relu", m(lambda x: F.leaky_relu(x, 0.01)), x2),
        ("activation", "elu", m(lambda x: F.elu(x, 1.0)), x2),
        ("activation", "selu", m(F.selu), x2),
        ("activation", "gelu_exact", m(F.gelu), x2),
        ("activation", "gelu_tanh", m(lambda x: F.gelu(x, approximate="tanh")), x2),
        ("activation", "silu", m(F.silu), x2),
        ("activation", "mish", m(F.mish), x2),
        ("activation", "softplus", m(F.softplus), x2),
        ("activation", "sigmoid", m(torch.sigmoid), x2),
        ("activation", "tanh", m(torch.tanh), x2),
        ("activation", "exp", m(torch.exp), x2),
        ("activation", "log", m(torch.log), lambda: torch.rand(2, 8) + 0.5),
        ("activation", "pow_scalar", m(lambda x: torch.pow(x, 2.0)), x2),
        ("activation", "rsqrt", m(torch.rsqrt), lambda: torch.rand(2, 8) + 0.5),
        ("activation", "sqrt", m(torch.sqrt), lambda: torch.rand(2, 8) + 0.5),
        ("activation", "clamp", m(lambda x: torch.clamp(x, -1.0, 1.0)), x2),
        ("activation", "dropout_eval", m(lambda x: F.dropout(x, 0.1, training=False)), x2),
        # --- 逐元素 ---
        ("elementwise", "add", m(lambda x: x + 1.5), x2),
        ("elementwise", "sub", m(lambda x: x - 0.5), x2),
        ("elementwise", "mul", m(lambda x: x * 2.0), x2),
        ("elementwise", "div", m(lambda x: x / 3.0), x2),
        ("elementwise", "add_tensor", m(lambda x: x + torch.ones_like(x)), x2),
        ("elementwise", "mul_tensor", m(lambda x: x * torch.ones_like(x)), x2),
        ("elementwise", "rsub", m(lambda x: torch.rsub(x, 1.0)), x2),
        ("elementwise", "addcmul", m(lambda x: torch.addcmul(x, x, x, value=0.5)), x2),
        ("elementwise", "lerp", m(lambda x: torch.lerp(x, x * 2, 0.25)), x2),
        ("elementwise", "where", m(lambda x: torch.where(x > 0, x, torch.zeros_like(x))), x2),
        ("elementwise", "masked_fill", m(lambda x: x.masked_fill(x < 0, 0.0)), x2),
        # --- 矩阵 ---
        ("matmul", "linear", lambda: _Linear(8, 4), x2),
        ("matmul", "addmm", lambda: nn.Linear(8, 4), x2),
        ("matmul", "mm", m(lambda x: x @ torch.ones(8, 4)), x2),
        ("matmul", "bmm", m(lambda x: torch.bmm(x, torch.ones(2, 8, 4))), lambda: torch.randn(2, 4, 8)),
        ("matmul", "baddbmm", m(lambda x: torch.baddbmm(torch.zeros(2, 4, 4), x, torch.ones(2, 8, 4))),
         lambda: torch.randn(2, 4, 8)),
        ("matmul", "einsum", m(lambda x: torch.einsum("bnd,bmd->bnm", x, x)), x3),
        ("matmul", "sdpa", m(lambda x: F.scaled_dot_product_attention(x, x, x)), xa),
        ("matmul", "sdpa_causal", m(lambda x: F.scaled_dot_product_attention(x, x, x, is_causal=True)), xa),
        ("matmul", "sdpa_bool_mask", m(lambda x: F.scaled_dot_product_attention(
            x, x, x, attn_mask=torch.arange(6.0)[:, None] >= torch.arange(6.0)[None, :])), xa),
        # --- 归一化 ---
        ("norm", "layer_norm", m(lambda x: F.layer_norm(x, (8,))), x2),
        ("norm", "layer_norm_affine", lambda: nn.LayerNorm(8), x2),
        ("norm", "group_norm", m(lambda x: F.group_norm(x, 2)), x4g),
        ("norm", "batch_norm_eval", m(lambda x: F.batch_norm(x, torch.zeros(3), torch.ones(3), training=False)), x4),
        ("norm", "instance_norm", m(lambda x: F.instance_norm(x)), x4),
        ("norm", "rms_norm", m(lambda x: F.rms_norm(x, (8,), None, None)), x2),
        ("norm", "normalize_l2", m(lambda x: F.normalize(x, p=2.0, dim=-1)), x2),
        # --- 归约 ---
        ("reduce", "mean_all", m(lambda x: x.mean()), x2),
        ("reduce", "mean_dim", m(lambda x: x.mean(dim=-1, keepdim=True)), x2),
        ("reduce", "sum_dim", m(lambda x: x.sum(dim=-1)), x2),
        ("reduce", "sum_all", m(lambda x: x.sum()), x2),
        ("reduce", "amax", m(lambda x: x.amax(dim=-1, keepdim=True)), x2),
        ("reduce", "amin", m(lambda x: x.amin(dim=-1, keepdim=True)), x2),
        ("reduce", "max_dim", m(lambda x: x.max(dim=-1).values), x2),
        ("reduce", "softmax", m(lambda x: F.softmax(x, dim=-1)), x2),
        ("reduce", "log_softmax", m(lambda x: F.log_softmax(x, dim=-1)), x2),
        # --- 卷积 / 池化 / 上采样 ---
        ("conv", "conv2d", lambda: nn.Conv2d(3, 4, 3, padding=1), x4),
        ("conv", "conv_transpose2d", lambda: nn.ConvTranspose2d(3, 3, 2, stride=2), x4),
        ("conv", "avg_pool2d", m(lambda x: F.avg_pool2d(x, 2)), x4),
        ("conv", "max_pool2d", m(lambda x: F.max_pool2d(x, 2)), x4),
        ("conv", "adaptive_avg_pool2d", m(lambda x: F.adaptive_avg_pool2d(x, (1, 1))), x4),
        ("conv", "adaptive_max_pool2d", m(lambda x: F.adaptive_max_pool2d(x, (1, 1))), x4),
        ("conv", "upsample_nearest2d", m(lambda x: F.interpolate(x, scale_factor=2, mode="nearest")), x4),
        ("conv", "upsample_bilinear2d", m(lambda x: F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)), x4),
        # --- 形状 / 索引 ---
        ("shape", "view", m(lambda x: x.view(2, 2, 4)), x2),
        ("shape", "flatten", m(lambda x: x.flatten(1)), x3),
        ("shape", "transpose", m(lambda x: x.transpose(1, 2)), x3),
        ("shape", "permute", m(lambda x: x.permute(0, 2, 1)), x3),
        ("shape", "unsqueeze", m(lambda x: x.unsqueeze(0)), x2),
        ("shape", "squeeze", m(lambda x: x.unsqueeze(0).squeeze(0)), x2),
        ("shape", "cat", m(lambda x: torch.cat([x, x], dim=-1)), x2),
        ("shape", "stack", m(lambda x: torch.stack([x, x], dim=0)), x2),
        ("shape", "split", m(lambda x: torch.split(x, 4, dim=-1)[1]), x2),
        ("shape", "select", m(lambda x: x[:, 0]), x2),
        ("shape", "gather", m(lambda x: torch.gather(x, 1, torch.zeros(2, 1, dtype=torch.long))), x2),
        ("shape", "index_select", m(lambda x: torch.index_select(x, 1, torch.tensor([0, 2]))), x2),
        ("shape", "embedding", lambda: nn.Embedding(8, 4), xi),
        ("shape", "pad", m(lambda x: F.pad(x, (1, 1), mode="constant", value=0.0)), x2),
        ("shape", "to_float16", m(lambda x: x.to(torch.float16)), x2),
        ("shape", "clone", m(lambda x: x.clone()), x2),
        ("shape", "contiguous", m(lambda x: x.transpose(0, 1).contiguous()), x2),
    ]
    return cases


def _analyse(module, inputs):
    import torch
    from npux.frontend.torch_export import partition_exported

    try:
        ep = torch.export.export(module.eval(), inputs, strict=False)
    except Exception as exc:  # noqa: BLE001
        return {"export_ok": False, "export_error": f"{type(exc).__name__}: {exc}"}
    try:
        plan = partition_exported(ep)
    except Exception as exc:  # noqa: BLE001
        return {"export_ok": True, "partition_error": f"{type(exc).__name__}: {exc}"}

    total = len(plan.npu_nodes) + len(plan.fallback_nodes)
    reasons = {}
    for seg in plan.segments:
        if seg.kind != "fallback":
            continue
        for n in seg.node_names:
            reasons[n] = seg.fallback_reasons.get(n, "fallback")
    lowered = {}
    for seg in plan.npu_segments:
        for n in seg.node_names:
            lowered[n] = ",".join(seg.ir_ops)
    return {
        "export_ok": True,
        "nodes": total,
        "npu_nodes": len(plan.npu_nodes),
        "fallback_nodes": len(plan.fallback_nodes),
        "pruned": sorted(plan.pruned_reasons),
        "fallback_reasons": reasons,
        "npu_ir_ops": lowered,
        "all_npu": len(plan.fallback_nodes) == 0 and total > 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--group", default=None, help="只看某一组，如 activation")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    import torch
    from npux.backends.npu import NpuBackend

    backend = NpuBackend()
    if not backend.available():
        print(f"X7 PROBE: NPU 不可用（{getattr(backend, '_err', None)}），仍继续只做图切分")

    rows = []
    for group, name, factory, inp in _cases():
        if args.group and group != args.group:
            continue
        torch.manual_seed(0)
        module = factory()
        inputs = (inp(),)
        info = _analyse(module, inputs)
        row = {"group": group, "case": name, **info}
        rows.append(row)
        if not info["export_ok"]:
            tag = "EXPORT_FAIL"
            detail = info.get("export_error", "")[:90]
        elif info.get("partition_error"):
            tag = "PARTITION_FAIL"
            detail = info["partition_error"][:90]
        elif info["all_npu"]:
            tag = "NPU"
            detail = ",".join(sorted(set(info["npu_ir_ops"].values())))[:90]
        else:
            tag = "PARTIAL" if info["npu_nodes"] else "FALLBACK"
            detail = "; ".join(f"{k}={v}" for k, v in info["fallback_reasons"].items())[:140]
        print(f"[{tag:14s}] {group:12s} {name:24s} {info.get('npu_nodes', 0)}/{info.get('nodes', 0)}  {detail}")

    total = len(rows)
    all_npu = sum(1 for r in rows if r.get("all_npu"))
    partial = sum(1 for r in rows if r.get("export_ok") and not r.get("all_npu") and r.get("npu_nodes"))
    fallback = sum(1 for r in rows if r.get("export_ok") and not r.get("npu_nodes"))
    export_fail = sum(1 for r in rows if not r.get("export_ok"))
    print(
        f"\nX7 PROBE cases={total} all_npu={all_npu} partial={partial} "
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
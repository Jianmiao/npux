"""BF16 → FP16 精度边界（2^k 缩放）接入通用 WeightPack。

NPU 浮点通道只有 FP16：bf16 权重只要数值落在 FP16 范围内就能逐位无损转成
FP16；超出 ±65504 的部分按 2^k 缩放（只缩不放）压回 FP16，并记录 scale。
对 MatMul/Gemm/Conv 的权重，缩放同时作用到 bias，并在算子输出后插入
2^(-k) 的幂次 Mul（可能拆成多个 ≤2^15 的因子，保证常量在 f16 里精确可表示），
从而保持整图数学语义不变。权重与统计写进 WeightPack.metadata["bf16_boundary"]。
"""

from __future__ import annotations

import math
import os

import numpy as np

from ..ir import Graph, Op
from .weight_codec import bf16_u16_to_f32, f32_to_bf16_u16

F16_MAX = 65504.0
F16_MIN_NORMAL = 2.0 ** -14
DEFAULT_LIMIT = 32768.0
MAX_FACTOR = 2.0 ** 15  # 32768，f16 可精确表示的最大 2 的幂之一

_SCALE_OPS = {"MatMul": 1, "Gemm": 1, "Conv": 1}  # 权重输入下标


def round_to_bf16(arr) -> np.ndarray:
    """把浮点数组舍入到 bf16 语义（用 float32 承载，无 numpy bf16 类型）。"""
    a = np.asarray(arr, dtype=np.float32)
    return bf16_u16_to_f32(f32_to_bf16_u16(a)).astype(np.float32)


def fit_scale_array(arr, limit: float = DEFAULT_LIMIT) -> float:
    """选 2^k (k<=0) 让 |arr| 峰值落进 limit；只缩不放。"""
    a = np.asarray(arr)
    m = float(np.max(np.abs(a))) if a.size else 0.0
    if m == 0.0 or not math.isfinite(m):
        return 1.0
    k = min(0, int(math.floor(math.log2(limit / m))))
    return float(2.0 ** k)


def scale_to_f16(arr, limit: float = DEFAULT_LIMIT):
    """bf16 语义数组 → 缩放后的 f16 数组。

    返回 ``(h, scale, info)``；info 记录 scale/k/max_abs/lossless/flushed/
    overflow/worst_rel。转换不丢尾数（bf16 尾数比 f16 窄），只有低于 f16
    规格化下界的元素会被标记为 flushed。
    """
    a = round_to_bf16(arr)
    s = fit_scale_array(a, limit)
    abs_a = np.abs(a)
    nz = abs_a[abs_a > 0]
    flushed = int(((nz * s) < F16_MIN_NORMAL).sum()) if nz.size else 0
    overflow = bool((nz * s > F16_MAX).any()) if nz.size else False
    scaled = a.astype(np.float32) * np.float32(s)
    h = scaled.astype(np.float16)
    back = h.astype(np.float32) / np.float32(s)
    if nz.size:
        rel = np.abs(back - a) / np.maximum(abs_a, 1e-38)
        worst_rel = float(rel[abs_a > 0].max())
    else:
        worst_rel = 0.0
    info = {
        "scale": float(s),
        "k": int(round(math.log2(s))) if s > 0 else 0,
        "max_abs": float(abs_a.max()) if a.size else 0.0,
        "lossless": bool(flushed == 0 and not overflow),
        "flushed": flushed,
        "overflow": overflow,
        "worst_rel": float(worst_rel),
    }
    return h, float(s), info


def inverse_scale_factors(scale: float) -> list[float]:
    """把 1/scale（2 的幂）拆成若干 ≤2^15 的精确 f16 因子。"""
    if scale <= 0:
        raise ValueError(f"scale 必须为正数，收到 {scale!r}")
    inv = 1.0 / float(scale)
    factors: list[float] = []
    while inv > MAX_FACTOR:
        factors.append(MAX_FACTOR)
        inv /= MAX_FACTOR
    factors.append(inv)
    return factors


def _unique_name(base: str, taken: set[str]) -> str:
    name = base
    i = 1
    while name in taken:
        name = f"{base}_{i}"
        i += 1
    taken.add(name)
    return name


def scale_bf16_graph(
    graph: Graph,
    *,
    limit: float = DEFAULT_LIMIT,
    ops=("MatMul", "Gemm", "Conv"),
) -> tuple[Graph, dict]:
    """对目标算子的 bf16 语义权重做 2^k 缩放并改写图，返回 (新图, 统计)。

    只处理「权重仅被支持算子以权重位消费」的张量；缩放后同时缩放同算子的
    bias，并在输出后插 2^(-k) 的 Mul 恢复尺度。原图不修改。
    """
    target_ops = set(ops)
    weights = dict(graph.weights)
    shapes = dict(graph.shapes)
    dtypes = dict(graph.dtypes)
    taken = set(weights) | {t.name for t in graph.inputs} | {t.name for t in graph.outputs}
    for op in graph.ops:
        for t in op.outputs:
            taken.add(t)

    consumers: dict[str, list[Op]] = {}
    for op in graph.ops:
        for i, n in enumerate(op.inputs):
            consumers.setdefault(n, []).append((op, i))

    # 先判定哪些权重可以安全缩放（所有消费者都是支持算子且作为权重输入）。
    eligible: dict[str, list[Op]] = {}
    skipped: list[str] = []
    for wname, raw in graph.weights.items():
        if not isinstance(raw, np.ndarray) or not np.issubdtype(raw.dtype, np.floating):
            continue
        uses = consumers.get(wname) or []
        if not uses:
            skipped.append(wname)
            continue
        ok = True
        op_list: list[Op] = []
        for op, idx in uses:
            if op.type not in target_ops or idx != _SCALE_OPS[op.type]:
                ok = False
                break
            if op.type == "Gemm" and len(op.inputs) >= 3 and op.inputs[2] == wname:
                ok = False
                break
            bname = op.inputs[2] if len(op.inputs) >= 3 else None
            if bname and bname in graph.weights and len(consumers.get(bname) or []) > 1:
                ok = False
                break
            op_list.append(op)
        if not ok:
            skipped.append(wname)
            continue
        eligible[wname] = op_list

    stats = {
        "source_dtype": "bfloat16",
        "target_dtype": "float16",
        "limit": float(limit),
        "weights": {},
        "scaled_weights": 0,
        "compensated_ops": 0,
        "inserted_muls": 0,
        "skipped": skipped,
        "lossy_weights": [],
        "flushed_total": 0,
        "worst_rel": 0.0,
    }
    scaled_ws: dict[str, float] = {}
    scaled_biases: set[str] = set()
    info_by_weight: dict[str, dict] = {}

    for wname, op_list in eligible.items():
        arr = np.asarray(weights[wname], dtype=np.float32)
        h, s, info = scale_to_f16(arr, limit)
        info_by_weight[wname] = info
        stats["weights"][wname] = dict(info)
        stats["flushed_total"] += int(info["flushed"])
        stats["worst_rel"] = max(stats["worst_rel"], float(info["worst_rel"]))
        if not info["lossless"]:
            stats["lossy_weights"].append(wname)
        scaled_ws[wname] = s
        if s != 1.0:
            stats["scaled_weights"] += 1
            # 缩放后的值本身已可被 f16 精确表示，用 f32 承载交给导出器再转 f16。
            weights[wname] = (round_to_bf16(arr) * np.float32(s)).astype(np.float32)
        else:
            weights[wname] = round_to_bf16(arr).astype(np.float32)

    new_ops: list[Op] = []
    for op in graph.ops:
        wname = op.inputs[1] if (op.type in target_ops and len(op.inputs) > 1) else None
        s = scaled_ws.get(wname) if wname else None
        if s is None:
            new_ops.append(op)
            continue

        inputs = list(op.inputs)
        bname = inputs[2] if len(inputs) >= 3 else None
        if bname and bname in graph.weights and bname not in scaled_biases:
            barr = np.asarray(graph.weights[bname], dtype=np.float32)
            weights[bname] = (round_to_bf16(barr) * np.float32(s)).astype(np.float32)
            scaled_biases.add(bname)

        if s == 1.0:
            new_ops.append(Op(op.type, op.name, inputs, list(op.outputs), dict(op.attrs)))
            continue

        # 把算子输出改成临时名，再串上 2^(-k) Mul 链恢复原尺度，原输出名留给最后一个 Mul。
        out_names = list(op.outputs)
        tmp_outs = []
        for y in out_names:
            tmp = _unique_name(f"{y}__bs", taken)
            tmp_outs.append(tmp)
            shapes[tmp] = tuple(shapes.get(y, ()))
            dtypes[tmp] = str(dtypes.get(y, "float32"))
        new_ops.append(Op(op.type, op.name, inputs, tmp_outs, dict(op.attrs)))
        stats["compensated_ops"] += 1

        factors = inverse_scale_factors(s)
        for oi, (y, tmp) in enumerate(zip(out_names, tmp_outs)):
            cur = tmp
            for fi, factor in enumerate(factors):
                last = fi == len(factors) - 1
                if last:
                    nxt = y
                else:
                    nxt = _unique_name(f"{y}__bs_m{fi}", taken)
                    shapes[nxt] = tuple(shapes.get(y, ()))
                    dtypes[nxt] = str(dtypes.get(y, "float32"))
                cname = _unique_name(f"{op.name}__bs_inv{oi}_{fi}", taken)
                weights[cname] = np.asarray([factor], dtype=np.float32)
                shapes[cname] = (1,)
                dtypes[cname] = "float32"
                new_ops.append(Op(
                    "Mul", f"{op.name}/bf16_unscale_{oi}_{fi}",
                    [cur, cname], [nxt], {},
                ))
                stats["inserted_muls"] += 1
                cur = nxt

    g2 = Graph(
        f"{graph.name}_bf16", list(graph.inputs), list(graph.outputs), new_ops,
        weights, shapes, dtypes,
    )
    stats["worst_rel"] = round(float(stats["worst_rel"]), 8)
    stats["lossless_all"] = len(stats["lossy_weights"]) == 0
    stats["num_weights"] = len(info_by_weight)
    return g2, stats


def export_bf16_pack(
    graph: Graph,
    out_dir: str,
    *,
    name: str | None = None,
    min_weight_elems: int = 1,
    limit: float = DEFAULT_LIMIT,
    ops=("MatMul", "Gemm", "Conv"),
    log=print,
):
    """把 bf16 语义权重按 2^k 精度边界导出成 WeightPack（NPU f16 blob）。"""
    from .exporter import build_dynamic_graph
    from .weightpack import build_weightpack

    out_abs = os.path.abspath(out_dir)
    os.makedirs(out_abs, exist_ok=True)
    g2, stats = scale_bf16_graph(graph, limit=limit, ops=ops)
    if stats["num_weights"] == 0:
        raise ValueError("export_bf16_pack: 图中没有可处理的 MatMul/Gemm/Conv 浮点权重")
    manifest = build_dynamic_graph(
        g2, out_abs, name=name, weight_dtype="float16",
        min_weight_elems=min_weight_elems, kind="npux-bf16",
        extra_metadata={"bf16_boundary": stats}, log=log,
    )
    pack = build_weightpack(
        os.path.join(out_abs, "manifest.json"), out_abs, name=name,
        architecture="bf16_boundary", weight_dtype="float16",
        metadata={"bf16_boundary": stats}, log=None,
    )
    pack.validate()
    return pack
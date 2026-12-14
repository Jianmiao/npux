"""跨设备精度边界：bf16（GPU 侧）↔ f16 + 2^k（NPU 侧）。

NPU 上没有 bf16 张量类型，GPU 上 bf16 是原生的。两边要拼一条流水线，
边界就必须有一个**不丢精度**的换算约定。f16 的尾数比 bf16 宽 3 位，
所以 bf16 → f16 本身不丢尾数，唯一的风险是量纲：bf16 能表示到 1e38，
f16 只到 65504。

于是换算就是一次 2 的幂缩放：

    f16 = bf16 / 2^k        （k ≤ 0，只缩不放，避免把小的放大到溢出）
    bf16 = f16 * 2^k

k 取 2 的整数次幂，乘除在二进制上是纯指数平移，尾数一位不动——
这就是"无损"的全部依据。反过来 f16 → bf16 会丢 3 位尾数，这是 bf16 的
定义带来的，不是换算的问题。

    from npuforge.precision import to_npu, from_npu
    h, k = to_npu(x_bf16)      # NPU 段输入
    ...                        # NPU 段算，全程 f16
    y = from_npu(h_out, k)     # 回到 GPU 的 bf16
"""
from __future__ import annotations

import math

import torch

F16_MAX = 65504.0
F16_MIN_SUB = 2.0 ** -24        # 5.96e-8，f16 能表示的最小非零值
F16_MIN_NORMAL = 2.0 ** -14     # 6.10e-5，再往下就进非规格化区，尾数不够、会丢精度
# 留一点余量：真正的算子链里，边界张量后面紧跟的卷积/加法还会涨一点幅值
DEFAULT_LIMIT = 32768.0


def fit_scale(t: torch.Tensor, limit: float = DEFAULT_LIMIT) -> float:
    """选一个 2 的幂当缩放因子，让 t 的绝对值峰值落进 limit 以内。

    只缩不放（k ≤ 0）：放大一个本来就小的张量没有好处，反而会把
    上游权重顶出 f16 上限。
    """
    m = float(t.abs().max()) if t.numel() else 0.0
    if m == 0.0 or not math.isfinite(m):
        return 1.0
    k = math.floor(math.log2(limit / m))
    k = min(k, 0)
    return float(2.0 ** k)


def to_npu(t: torch.Tensor, limit: float = DEFAULT_LIMIT) -> tuple[torch.Tensor, float]:
    """GPU 侧 bf16 → NPU 侧 f16。返回 (张量, 缩放因子)，因子要一起传下去。"""
    s = fit_scale(t, limit)
    return (t.float() * s).to(torch.float16), s


def from_npu(t: torch.Tensor, scale: float) -> torch.Tensor:
    """NPU 侧 f16 → GPU 侧 bf16。scale 是 to_npu 返回的那个。"""
    return (t.float() / scale).to(torch.bfloat16)


def is_lossless(t: torch.Tensor, scale: float = 1.0) -> tuple[bool, int]:
    """判断 bf16 → f16(×scale) → bf16 能不能一字不差地回来。

    溢出一路好防（缩放把峰值压进 65504 就行），真正会翻车的是**下溢**：
    f16 的规格化下界是 2^-14 ≈ 6.1e-5，再往下就进非规格化区、尾数不够，
    再往下到 2^-24 ≈ 5.96e-8 就彻底冲成 0。而 bf16 本身能表示到 1e-38。
    所以一个张量若同时含 ~1e5 和 ~1e-9，它天然装不进"单一张量 + 单一缩放"这条路。

    返回 (是否无损, 会掉出规格化区的元素个数)。
    """
    if not t.numel():
        return True, 0
    a = t.abs().float()
    nz = a[a > 0]
    if not nz.numel():
        return True, 0
    under = int((nz * scale < F16_MIN_NORMAL).sum())
    over = bool(float(nz.max()) * scale > F16_MAX)
    return (under == 0 and not over), under


def cast_f16(t: torch.Tensor, limit: float = DEFAULT_LIMIT) -> torch.Tensor:
    """GPU 段内部要临时降到 f16 时用（比如省显存），同样是先缩后降。"""
    s = fit_scale(t, limit)
    return (t.float() * s).to(torch.float16)


def boundary_cost(shape, device="xpu", dtype_dst=torch.float16) -> dict:
    """量一次边界换算的真实开销，给并行切分算账用。"""
    import time
    t = torch.randn(*shape, device=device, dtype=torch.bfloat16)
    for _ in range(3):
        t.to(dtype_dst)
    if device == "xpu":
        torch.xpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        t.to(dtype_dst)
    if device == "xpu":
        torch.xpu.synchronize()
    cast_ms = (time.perf_counter() - t0) / 20 * 1000

    t0 = time.perf_counter()
    for _ in range(20):
        (t.float() * 0.5).to(dtype_dst)
    if device == "xpu":
        torch.xpu.synchronize()
    scaled_ms = (time.perf_counter() - t0) / 20 * 1000

    n = 1
    for s in shape:
        n *= s
    return {"shape": tuple(shape), "mb": n * 2 / 1024 / 1024,
            "cast_ms": cast_ms, "scaled_ms": scaled_ms}
"""精度边界换算的回归测试：bf16 → f16(×2^k) → bf16 的成立条件与边界。"""
import math

import torch

from npuforge.precision import (F16_MAX, F16_MIN_SUB, fit_scale, from_npu,
                                is_lossless, to_npu)


def test_roundtrip_when_range_fits():
    """动态范围装得进 f16 时，换算必须一字不差。"""
    torch.manual_seed(0)
    # 从 3e4 铺到 3e-4，跨 8 个数量级，缩放 0.25 后仍全在 f16 规格化区内
    mags = torch.logspace(-3.5, 4.5, 64)
    x = (mags * torch.sign(torch.randn(64))).to(torch.bfloat16).reshape(4, 4, 4)
    h, s = to_npu(x, limit=32768.0)
    assert 0.0 < s <= 1.0, f"缩放因子只该缩不该放，拿到 {s}"
    assert float(h.abs().max()) <= F16_MAX, "缩放后仍超 f16 上限"
    ok, flushed = is_lossless(x, s)
    assert ok and flushed == 0, f"这个范围应该无损，冲掉 {flushed} 个"
    y = from_npu(h, s)
    assert torch.equal(x, y), "bf16 → f16(缩放) → bf16 应无损"


def test_randn_practical_loss_is_negligible():
    """真实激活那样的 randn：贴零的几个元素会被冲掉，但绝对误差可以忽略。"""
    torch.manual_seed(1)
    x = (torch.randn(2, 4, 32, 32) * 3e4).to(torch.bfloat16)
    h, s = to_npu(x, limit=32768.0)
    y = from_npu(h, s)
    _, flushed = is_lossless(x, s)
    err = (x.float() - y.float()).abs().max()
    assert err < 1e-6, f"最大绝对误差 {err} 太大"


def test_underflow_is_detected_not_hidden():
    """同时含 1e5 和 1e-9 的张量装不进去，必须被识别为有损。"""
    x = torch.tensor([1e5, -2e5, 3e-9, 1e-10], dtype=torch.bfloat16)
    _, s = to_npu(x, limit=32768.0)
    ok, flushed = is_lossless(x, s)
    assert not ok and flushed >= 2, f"下溢没被识别出来：ok={ok} flushed={flushed}"


def test_k_is_power_of_two():
    x = torch.randn(64) * 7e4
    s = fit_scale(x)
    assert s <= 1.0
    assert abs(math.log2(s) - round(math.log2(s))) < 1e-9, "缩放因子必须是 2 的整数次幂"


def test_no_upscale_small_tensor():
    x = torch.full((8,), 1e-4, dtype=torch.bfloat16)
    assert fit_scale(x) == 1.0, "小张量不该被放大"


def test_saturated_input_gets_scaled():
    x = torch.full((8,), 5e5, dtype=torch.bfloat16)   # bf16 表示得了，f16 表示不了
    h, s = to_npu(x, limit=32768.0)
    assert float(h.abs().max()) <= F16_MAX
    assert torch.equal(from_npu(h, s), x), "饱和输入也必须无损回来"


def test_min_subnormal_constant():
    assert abs(F16_MIN_SUB - 5.960464477539063e-08) < 1e-20


def test_zero_and_empty():
    assert fit_scale(torch.zeros(4)) == 1.0
    assert fit_scale(torch.zeros(0)) == 1.0
    assert is_lossless(torch.zeros(4))[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok  {name}")
    print("全部通过")

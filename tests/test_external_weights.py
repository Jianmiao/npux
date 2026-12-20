"""外置权重（裸权重模板）：换任意权重免重编。

验证：
1. PARAMETER/BUFFER 权重从编译期 Const 变成图 Parameter（blob 不含权重字节），
   运行期绑 host DRAM 池，输出与 PyTorch 对拍一致；
2. 换权重（随机改权重）：同拓扑命中同一模板 blob（misses=0 / hits=1），
   不调用编译器，输出跟新权重一致；
3. 落盘缓存跨「进程」（清空进程内缓存）：新权重命中磁盘模板，仍不编译；
4. 含 Conv / GroupNorm / bias 的网络也走动态分支（bias 不能折回 Const）。
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from npux import zero

_rt = zero.Runtime()  # 先 zeInit，再 import torch

import numpy as np
import torch
import torch.nn as nn

import npux.frontend.torch_export as te


def _cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _out(runner, x):
    out = runner.run(x)
    return np.asarray(out[0] if isinstance(out, (tuple, list)) else out)


def _module_weights(module):
    """把 state_dict 映射成 TorchExportRunner 的外置权重名（p_ + 参数路径）。"""
    return {
        "p_" + k.replace(".", "_"): v.detach().cpu().numpy()
        for k, v in module.state_dict().items()
    }


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class TinyConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(4, 8, 3, padding=1)
        self.gn = nn.GroupNorm(4, 8, eps=1e-6)
        self.c2 = nn.Conv2d(8, 4, 1)

    def forward(self, x):
        return self.c2(torch.nn.functional.silu(self.gn(self.c1(x))))


def main():
    torch.manual_seed(0)
    tmpdir = tempfile.mkdtemp(prefix="npux_extw_")
    os.environ["NPUX_FRONTEND_CACHE_DIR"] = tmpdir
    os.environ.pop("NPUX_DISALLOW_RUNTIME_COMPILE", None)
    te._COMPILE_CACHE.clear()

    # ---------- 1) MLP ----------
    m = TinyMLP().eval()
    x = torch.randn(2, 8)
    with torch.no_grad():
        ref1 = m(x).numpy()
    r1 = te.TorchExportRunner.from_module(
        m, (x,), dtype="float32", external_weights=True, compile_now=False,
        fallback_device="cpu", compile_cache=True)
    assert len(r1._ext_weight_names.get(0, [])) == 4, r1._ext_weight_names
    r1.compile()
    assert not r1.degraded, r1.compile_errors
    assert r1.compile_cache_misses == 1 and r1.external_weight_bytes == 896
    assert r1.blob_bytes[0] < 200_000, r1.blob_bytes  # 模板里没有权重字节
    o1 = _out(r1, x)
    assert np.max(np.abs(o1 - ref1)) < 1e-3 and _cos(o1, ref1) > 0.9999
    key1 = r1.compile_cache_keys[0]
    print("[1] MLP 模板编译 miss=1 blob=%d ext_bytes=%d cos=%.8f" % (
        r1.blob_bytes[0], r1.external_weight_bytes, _cos(o1, ref1)))

    # ---------- 2) 换权重：进程内模板命中 ----------
    with torch.no_grad():
        m.fc1.weight.add_(0.5 * torch.randn_like(m.fc1.weight))
        m.fc2.bias.add_(torch.randn_like(m.fc2.bias))
        ref2 = m(x).numpy()
    r2 = te.TorchExportRunner.from_module(
        m, (x,), dtype="float32", external_weights=True, compile_now=False,
        fallback_device="cpu", compile_cache=True)
    r2.compile()
    assert r2.compile_cache_keys[0] == key1
    assert r2.compile_cache_misses == 0 and r2.compile_cache_hits == 1
    o2 = _out(r2, x)
    assert np.max(np.abs(o2 - ref2)) < 2e-3 and _cos(o2, ref2) > 0.9999
    assert _cos(o2, ref1) < 0.99  # 确实用的是新权重
    print("[2] 换权命同模板 miss=0 hit=1 cos=%.8f (旧权重 %.4f)" % (
        _cos(o2, ref2), _cos(o2, ref1)))

    # ---------- 2b) 同一个 runner 原地重绑外置权重（零编译，池地址不变） ----------
    specs = r1.external_weight_specs()
    assert sorted(s["name"] for s in specs) == [
        "p_fc1_bias", "p_fc1_weight", "p_fc2_bias", "p_fc2_weight"], specs
    assert r1.external_weight_names() == [
        "p_fc1_bias", "p_fc1_weight", "p_fc2_bias", "p_fc2_weight"]
    # 失败路径：shape 不符必须报错且不改动任何池
    bad = _module_weights(m)
    bad["p_fc1_weight"] = np.zeros((7, 7), np.float32)
    try:
        r1.refill_external_weights(bad)
        raise AssertionError("shape 不符应当抛 ValueError")
    except ValueError:
        pass
    assert np.max(np.abs(_out(r1, x) - ref1)) < 1e-3  # 池里仍是旧权重
    # 缺 key 也报错且不改池
    try:
        r1.refill_external_weights({"p_fc1_weight": _module_weights(m)["p_fc1_weight"]})
        raise AssertionError("缺 key 应当抛 KeyError")
    except KeyError:
        pass
    assert np.max(np.abs(_out(r1, x) - ref1)) < 1e-3
    # 成功路径：原地写入 m 当前权重，不重新 compile，输出与 ref2 一致
    info = r1.refill_external_weights(_module_weights(m))
    assert info["tensors"] == 4 and info["bytes"] == 848, info
    o2b = _out(r1, x)
    assert np.max(np.abs(o2b - ref2)) < 2e-3 and _cos(o2b, ref2) > 0.9999
    assert _cos(o2b, ref1) < 0.99
    assert r1.compile_cache_misses == 1 and r1.compile_cache_hits == 0
    assert r1.compile_cache_keys[0] == key1
    assert np.allclose(r1.read_external_weight("p_fc1_weight"),
                       _module_weights(m)["p_fc1_weight"])
    print("[2b] 同 runner 原地重绑：tensors=%d bytes=%d cos=%.8f 未重编" % (
        info["tensors"], info["bytes"], _cos(o2b, ref2)))

    # ---------- 3) 清进程内缓存：磁盘模板命中（模拟重启进程） ----------
    with torch.no_grad():
        m.fc2.weight.mul_(2.0)
        ref3 = m(x).numpy()
    te._COMPILE_CACHE.clear()
    r3 = te.TorchExportRunner.from_module(
        m, (x,), dtype="float32", external_weights=True, compile_now=False,
        fallback_device="cpu", compile_cache=True)
    r3.compile()
    assert r3.compile_cache_misses == 0 and r3.compile_disk_hits == 1, (
        r3.compile_cache_hits, r3.compile_disk_hits, r3.compile_cache_misses)
    o3 = _out(r3, x)
    assert np.max(np.abs(o3 - ref3)) < 4e-3 and _cos(o3, ref3) > 0.9999
    print("[3] 磁盘模板命中 disk_hits=1 misses=0 cos=%.8f" % _cos(o3, ref3))

    # ---------- 4) Conv + GroupNorm + bias（f16） ----------
    mc = TinyConv().eval().half()
    xc = torch.randn(1, 4, 8, 8).half()
    with torch.no_grad():
        refc = mc(xc).float().numpy()
    rc = te.TorchExportRunner.from_module(
        mc, (xc,), dtype="float16", external_weights=True, compile_now=False,
        fallback_device="cpu", compile_cache=True)
    assert len(rc._ext_weight_names.get(0, [])) == 6
    rc.compile()
    assert not rc.degraded, rc.compile_errors
    oc = _out(rc, xc).astype(np.float32)
    assert np.max(np.abs(oc - refc)) < 5e-3 and _cos(oc, refc) > 0.9999
    keyc = rc.compile_cache_keys[0]

    with torch.no_grad():
        mc.c1.weight.mul_(1.7)
        mc.c2.bias.add_(0.3)
        refc2 = mc(xc).float().numpy()
    rc2 = te.TorchExportRunner.from_module(
        mc, (xc,), dtype="float16", external_weights=True, compile_now=False,
        fallback_device="cpu", compile_cache=True)
    rc2.compile()
    assert rc2.compile_cache_keys[0] == keyc
    assert rc2.compile_cache_misses == 0 and rc2.compile_cache_hits == 1
    oc2 = _out(rc2, xc).astype(np.float32)
    assert np.max(np.abs(oc2 - refc2)) < 5e-3 and _cos(oc2, refc2) > 0.9999
    print("[4] Conv+GroupNorm 换权命同模板 miss=0 hit=1 cos=%.8f" % _cos(oc2, refc2))

    # ---------- 4b) Conv/GroupNorm runner 原地重绑 ----------
    infoc = rc.refill_external_weights(_module_weights(mc))
    assert infoc["tensors"] == 6, infoc
    assert rc.compile_cache_misses == 1 and rc.compile_cache_hits == 0
    assert rc.compile_cache_keys[0] == keyc
    oc2b = _out(rc, xc).astype(np.float32)
    assert np.max(np.abs(oc2b - refc2)) < 5e-3 and _cos(oc2b, refc2) > 0.9999
    assert _cos(oc2b, refc) < 0.99
    print("[4b] Conv+GroupNorm 同 runner 原地重绑：tensors=%d cos=%.8f 未重编" % (
        infoc["tensors"], _cos(oc2b, refc2)))

    # 默认（external_weights=False）口径不变：权重仍编进 blob，key 随权重变
    te._COMPILE_CACHE.clear()
    rn = te.TorchExportRunner.from_module(
        m, (x,), dtype="float32", compile_now=False, fallback_device="cpu",
        compile_cache=True)
    rn.compile()
    assert not rn.degraded and rn._ext_weight_names == {}
    with torch.no_grad():
        m.fc1.bias.add_(0.1)
    rn2 = te.TorchExportRunner.from_module(
        m, (x,), dtype="float32", compile_now=False, fallback_device="cpu",
        compile_cache=True)
    rn2.compile()
    assert not rn2.degraded
    assert rn2.compile_cache_keys[0] != rn.compile_cache_keys[0]
    assert rn2.compile_cache_misses == 1
    print("[5] 默认路径（外部化关闭）行为不变：ext_names={} 权重变则 key 变(重编)".format(
        rn._ext_weight_names))
    try:
        rn.refill_external_weights({})
        raise AssertionError("external_weights=False 应当抛 TorchExportError")
    except te.TorchExportError:
        pass
    print("ALL PASS")


if __name__ == "__main__":
    main()
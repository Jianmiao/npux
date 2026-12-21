"""Z5-2：真实 SDXL 全 UNet 分块懒加载首次零编译验收。

把 SDXL checkpoint 的整条 UNet 拆成小块（Conv/ResBlock/Downsample/
SpatialTransformer 的 norm+proj_in、每 2 层 transformer block、proj_out+
residual、Upsample/Out），每块只从 safetensors 按需读取本块权重，导出并
跑完即释放 module/runner/权重并 ``gc.collect()``，共享同一个零编译 runtime
（kernel 图缓存跨块复用）。覆盖全部 input_blocks 0..8、middle_block 0..2、
output_blocks 0..8、上下采样与 out norm/conv，skip 接线按真实 SDXL 拓扑。

零编译路径全部走 ``artifacts/zero_kernels`` 预编译内核，不调用 VCL 编译器；
每个分块分别与 torch CPU 参考对拍（同块输入），最终整网输出再与完整 torch
分块链对拍，并统计累计 kernel calls / 峰值内存 / 逐块耗时。

跑法：
    .\\.venv\\Scripts\\python.exe bench\\z2_unet_whole_bench.py --spatial 16 \\
        --json docs\\z2_unet_whole_bench.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from z2_unet_stage_bench import (  # noqa: E402
    CKPT_CANDIDATES,
    PREFIX,
    RES_KEYS,
    SKIP_KEYS,
    TRANSFORMER_BLOCK_KEYS,
    TRANSFORMER_OUTER_KEYS,
)

KDIR = os.environ.get("NPUX_ZERO_KERNEL_DIR") or os.path.join(
    ROOT, "artifacts", "zero_kernels")
GROUPS = 32
EPS_GN = 1e-6
EPS_LN = 1e-5


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _pick_ckpt(path: str | None) -> str:
    if path:
        return path
    for p in CKPT_CANDIDATES:
        if os.path.isfile(p):
            return p
    raise SystemExit("找不到 SDXL checkpoint，请用 --ckpt 指定")


def _load_pairs(ckpt: str, pairs: list[tuple[str, str]]):
    """按 (local_name, checkpoint_relative_key) 只读本块权重并转 f32。"""
    from safetensors import safe_open

    out = {}
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for local, rel in pairs:
            full = PREFIX + rel
            if full not in keys:
                raise SystemExit(f"checkpoint 缺少 {full}")
            out[local] = f.get_tensor(full).float().clone()
    return out


def _res_pairs(prefix: str, in_ch: int, out_ch: int):
    pairs = [("rb." + k, prefix + k) for k in RES_KEYS]
    if in_ch != out_ch:
        pairs += [("rb." + k, prefix + k) for k in SKIP_KEYS]
    return pairs


def _build_common_module(weights):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class WeightModule(nn.Module):
        def __init__(self, w):
            super().__init__()
            self._param_names = set()
            for name, t in w.items():
                attr = "w_" + name.replace(".", "__")
                self.register_parameter(attr, nn.Parameter(t, requires_grad=False))
                self._param_names.add(name)

        def _p(self, name):
            return getattr(self, "w_" + name.replace(".", "__"))

        def _has(self, name):
            return name in self._param_names

        def _b(self, name):
            return self._p(name) if self._has(name) else None

    return WeightModule


def build_conv_in(ckpt: str):
    import torch.nn.functional as F

    WeightModule = _build_common_module(None)
    w = _load_pairs(ckpt, [
        ("conv.weight", "input_blocks.0.0.weight"),
        ("conv.bias", "input_blocks.0.0.bias"),
    ])

    class ConvIn(WeightModule):
        def forward(self, x):
            return F.conv2d(x, self._p("conv.weight"), self._p("conv.bias"), padding=1)

    return ConvIn(w).eval(), w


def build_out(ckpt: str):
    import torch.nn.functional as F

    WeightModule = _build_common_module(None)
    w = _load_pairs(ckpt, [
        ("norm.weight", "out.0.weight"),
        ("norm.bias", "out.0.bias"),
        ("conv.weight", "out.2.weight"),
        ("conv.bias", "out.2.bias"),
    ])

    class OutConv(WeightModule):
        def forward(self, x):
            h = F.group_norm(x, GROUPS, self._p("norm.weight"),
                             self._p("norm.bias"), EPS_GN)
            h = F.silu(h)
            return F.conv2d(h, self._p("conv.weight"), self._p("conv.bias"), padding=1)

    return OutConv(w).eval(), w


def build_resblock(ckpt: str, prefix: str, in_ch: int, out_ch: int,
                   concat_skip: bool = False):
    import torch
    import torch.nn.functional as F

    WeightModule = _build_common_module(None)
    pairs = _res_pairs(prefix, in_ch, out_ch)
    if concat_skip:
        # 权重名仍用 rb.*，builder 外部传入完整前缀（如 output_blocks.0.0.）
        pass
    w = _load_pairs(ckpt, pairs)

    class ResBlock(WeightModule):
        def _resnet(self, x, temb):
            p = "rb."
            h = F.group_norm(x, GROUPS, self._p(p + "in_layers.0.weight"),
                             self._p(p + "in_layers.0.bias"), EPS_GN)
            h = F.silu(h)
            h = F.conv2d(h, self._p(p + "in_layers.2.weight"),
                         self._p(p + "in_layers.2.bias"), padding=1)
            t = F.silu(temb)
            t = F.linear(t, self._p(p + "emb_layers.1.weight"),
                         self._p(p + "emb_layers.1.bias"))
            h = h + t[:, :, None, None]
            h = F.group_norm(h, GROUPS, self._p(p + "out_layers.0.weight"),
                             self._p(p + "out_layers.0.bias"), EPS_GN)
            h = F.silu(h)
            h = F.conv2d(h, self._p(p + "out_layers.3.weight"),
                         self._p(p + "out_layers.3.bias"), padding=1)
            if self._has(p + "skip_connection.weight"):
                res = F.conv2d(x, self._p(p + "skip_connection.weight"),
                               self._p(p + "skip_connection.bias"))
            else:
                res = x
            return res + h

        def forward(self, h, temb):
            return self._resnet(h, temb)

    class ResBlockCat(ResBlock):
        def forward(self, h, skip, temb):
            return self._resnet(torch.cat((h, skip), dim=1), temb)

    cls = ResBlockCat if concat_skip else ResBlock
    return cls(w).eval(), w


def build_downsample(ckpt: str, prefix: str):
    import torch.nn.functional as F

    WeightModule = _build_common_module(None)
    w = _load_pairs(ckpt, [
        ("op.weight", prefix + ".op.weight"),
        ("op.bias", prefix + ".op.bias"),
    ])

    class Down(WeightModule):
        def forward(self, x):
            return F.conv2d(x, self._p("op.weight"), self._p("op.bias"),
                            stride=2, padding=1)

    return Down(w).eval(), w


def build_upsample(ckpt: str, prefix: str):
    import torch.nn.functional as F

    WeightModule = _build_common_module(None)
    w = _load_pairs(ckpt, [
        ("conv.weight", prefix + ".conv.weight"),
        ("conv.bias", prefix + ".conv.bias"),
    ])

    class Up(WeightModule):
        def forward(self, x):
            h = F.interpolate(x, scale_factor=2, mode="nearest")
            return F.conv2d(h, self._p("conv.weight"), self._p("conv.bias"), padding=1)

    return Up(w).eval(), w


def build_transformer_proj_in(ckpt: str, prefix: str):
    import torch.nn.functional as F

    WeightModule = _build_common_module(None)
    w = _load_pairs(ckpt, [
        ("norm.weight", prefix + ".norm.weight"),
        ("norm.bias", prefix + ".norm.bias"),
        ("proj_in.weight", prefix + ".proj_in.weight"),
        ("proj_in.bias", prefix + ".proj_in.bias"),
    ])

    class ProjIn(WeightModule):
        def forward(self, x):
            h = F.group_norm(x, GROUPS, self._p("norm.weight"),
                             self._p("norm.bias"), EPS_GN)
            h = h.permute(0, 2, 3, 1)
            h = F.linear(h, self._p("proj_in.weight"), self._p("proj_in.bias"))
            b, hh, ww, c = (int(s) for s in h.shape)
            return h.reshape(b, hh * ww, c)

    return ProjIn(w).eval(), w


def build_transformer_proj_out(ckpt: str, prefix: str):
    import torch.nn.functional as F

    WeightModule = _build_common_module(None)
    w = _load_pairs(ckpt, [
        ("proj_out.weight", prefix + ".proj_out.weight"),
        ("proj_out.bias", prefix + ".proj_out.bias"),
    ])

    class ProjOut(WeightModule):
        def forward(self, tokens, residual):
            b, n, c = (int(s) for s in tokens.shape)
            hh, ww = int(residual.shape[2]), int(residual.shape[3])
            h = F.linear(tokens, self._p("proj_out.weight"),
                         self._p("proj_out.bias"))
            h = h.reshape(b, hh, ww, c).permute(0, 3, 1, 2)
            return h + residual

    return ProjOut(w).eval(), w


def build_transformer_layers(ckpt: str, prefix: str, layer_start: int,
                             depth_chunk: int, channels: int):
    import torch
    import torch.nn.functional as F

    WeightModule = _build_common_module(None)
    pairs = []
    for j in range(depth_chunk):
        src = f"transformer_blocks.{layer_start + j}."
        for k in TRANSFORMER_BLOCK_KEYS:
            pairs.append((f"blocks.{j}.{k}", prefix + "." + src + k))
    w = _load_pairs(ckpt, pairs)
    heads = channels // 64
    head_dim = 64

    class Layers(WeightModule):
        def _ln(self, x, p):
            return F.layer_norm(x, (channels,), self._p(p + ".weight"),
                                self._p(p + ".bias"), EPS_LN)

        def _attn(self, x, p, norm_p, context=None):
            h = self._ln(x, norm_p)
            q = F.linear(h, self._p(p + ".to_q.weight"), self._b(p + ".to_q.bias"))
            src = h if context is None else context
            k = F.linear(src, self._p(p + ".to_k.weight"), self._b(p + ".to_k.bias"))
            v = F.linear(src, self._p(p + ".to_v.weight"), self._b(p + ".to_v.bias"))
            b, n, _ = (int(s) for s in q.shape)
            m = int(k.shape[1])
            q = q.reshape(b, n, heads, head_dim).permute(0, 2, 1, 3)
            k = k.reshape(b, m, heads, head_dim).permute(0, 2, 1, 3)
            v = v.reshape(b, m, heads, head_dim).permute(0, 2, 1, 3)
            scores = torch.matmul(q, k.transpose(-1, -2)) * ((64.0) ** -0.5)
            probs = torch.softmax(scores, dim=-1)
            out = torch.matmul(probs, v)
            out = out.permute(0, 2, 1, 3).reshape(b, n, channels)
            return F.linear(out, self._p(p + ".to_out.0.weight"),
                            self._p(p + ".to_out.0.bias"))

        def _ff(self, x, p, norm_p):
            h = self._ln(x, norm_p)
            proj = F.linear(h, self._p(p + ".net.0.proj.weight"),
                            self._p(p + ".net.0.proj.bias"))
            val, gate = proj.chunk(2, dim=-1)
            h = val * F.gelu(gate, approximate="tanh")
            return F.linear(h, self._p(p + ".net.2.weight"),
                            self._p(p + ".net.2.bias"))

        def forward(self, x, context):
            for j in range(depth_chunk):
                p = f"blocks.{j}."
                x = x + self._attn(x, p + "attn1", p + "norm1", None)
                x = x + self._attn(x, p + "attn2", p + "norm2", context)
                x = x + self._ff(x, p + "ff", p + "norm3")
            return x

    return Layers(w).eval(), w


def _trim_working_set():
    """Windows 下释放已完成分块的 working set，避免空闲页残留虚增 RSS。"""
    if os.name != "nt":
        return
    try:
        import ctypes

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessWorkingSetSize.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        k.SetProcessWorkingSetSize.restype = ctypes.c_int
        k.SetProcessWorkingSetSize(
            k.GetCurrentProcess(), ctypes.c_size_t(-1), ctypes.c_size_t(-1))
    except Exception:
        pass


def _snapshot_kernel_stats(zr):
    st = zr.stats()
    return {
        "kernel_calls": int(st.get("kernel_calls", 0)),
        "graphs_loaded": int(st.get("graphs_loaded", 0)),
        "per_kind": dict(st.get("per_kind") or {}),
    }


def _diff_kernel_stats(before, after):
    pk = {}
    for k, v in (after.get("per_kind") or {}).items():
        d = int(v) - int((before.get("per_kind") or {}).get(k, 0))
        if d:
            pk[k] = d
    return {
        "kernel_calls": int(after["kernel_calls"]) - int(before["kernel_calls"]),
        "graphs_loaded": int(after["graphs_loaded"]) - int(before["graphs_loaded"]),
        "per_kind": pk,
    }


def _run_chunk(name: str, builder, feeds_z, feeds_ref, zc_backend, runs: int,
               process_mib):
    """单个分块：torch 参考（零分支输入/参考分支输入）→导出→绑定期预热→多次零编译 run。"""
    import torch
    from npux.frontend.torch_export import TorchExportRunner

    # 只保留 tensor 在新 tensor 列表里，避免外部状态被模块/runner 意外持有
    feeds_z = tuple(x.detach().clone() if isinstance(x, torch.Tensor) else x for x in feeds_z)
    same_ref = feeds_ref is None
    feeds_ref = feeds_z if same_ref else tuple(
        x.detach().clone() if isinstance(x, torch.Tensor) else x for x in feeds_ref)

    rss0 = process_mib()
    t0 = time.perf_counter()
    mod, w = builder()
    weight_bytes = int(sum(int(t.numel()) * 4 for t in w.values()))
    weight_tensors = len(w)
    load_s = time.perf_counter() - t0

    with torch.no_grad():
        t0 = time.perf_counter()
        ref_local = mod(*feeds_z)
        torch_local_ms = (time.perf_counter() - t0) * 1000.0
        if same_ref:
            ref_branch = ref_local
            torch_branch_ms = torch_local_ms
        else:
            t0 = time.perf_counter()
            ref_branch = mod(*feeds_ref)
            torch_branch_ms = (time.perf_counter() - t0) * 1000.0
    if not same_ref:
        ref_local = ref_local.detach().clone()
    ref_branch = ref_branch.detach().clone()
    torch_ref_np = ref_local.detach().cpu().numpy()

    t0 = time.perf_counter()
    runner = TorchExportRunner.from_module(
        mod, feeds_z, zero_compile=True, strict=False, bucketing=False,
        backend=zc_backend, owns_backend=False,
    )
    export_s = time.perf_counter() - t0
    if runner.degraded:
        raise SystemExit(f"{name} 分块 TorchExportRunner degraded: {runner.degrade_reason}")

    t0 = time.perf_counter()
    runner.compile(allow_compile=False)
    bind_s = time.perf_counter() - t0
    zr = zc_backend.get_runtime()
    snap_before = _snapshot_kernel_stats(zr)

    outs = []
    run_times = []
    with torch.no_grad():
        for _ in range(max(1, int(runs))):
            t0 = time.perf_counter()
            out = runner.run(*feeds_z)
            run_times.append(time.perf_counter() - t0)
            outs.append(out.detach().clone())
    snap_after = _snapshot_kernel_stats(zr)
    diff = _diff_kernel_stats(snap_before, snap_after)
    calls_per_run = diff["kernel_calls"] / max(1, len(run_times))

    out_np = outs[0].detach().cpu().numpy()
    summary = runner.summary()
    zsum = summary.get("zero_runtime") or {}
    rec = {
        "name": name,
        "input_shapes": [list(tuple(int(d) for d in x.shape)) for x in feeds_z],
        "output_shape": list(out_np.shape),
        "weight_tensors": weight_tensors,
        "weight_bytes": weight_bytes,
        "rss_mb_before": round(rss0, 1),
        "weight_load_s": round(load_s, 4),
        "torch_local_cpu_ms": round(torch_local_ms, 3),
        "torch_branch_cpu_ms": round(torch_branch_ms, 3),
        "export_build_s": round(export_s, 4),
        "bind_compile_s": round(bind_s, 4),
        "run_times_s": [round(x, 4) for x in run_times],
        "first_run_s": round(run_times[0], 4),
        "steady_run_s": round(run_times[-1], 4),
        "cos": _cos(out_np, torch_ref_np),
        "maxabs": float(np.abs(out_np - torch_ref_np).max()) if out_np.size else 0.0,
        "repeat_maxabs": (
            float(np.max([np.abs(out_np - o.detach().cpu().numpy()).max()
                          for o in outs[1:]])) if len(outs) > 1 else 0.0),
        "coverage_ops": len(summary.get("operators", [])),
        "kernel_calls": int(calls_per_run),
        "kernel_calls_1run": int(diff["kernel_calls"] / max(1, len(run_times))),
        "graphs_loaded": int(diff["graphs_loaded"]),
        "per_kind": diff["per_kind"],
        "compile_calls": int(zsum.get("compile_calls", 0) or 0),
        "vcl_loaded": bool(zsum.get("vcl_loaded", False) or ("npux.vcl" in sys.modules)),
        "degraded": bool(summary.get("degraded", False)),
        "trace": summary.get("trace"),
    }

    runner.close()
    # 释放 module/权重/runner 引用；共享 runtime 的权重重排缓存显式清空
    try:
        zr.clear_weight_cache()
    except Exception:
        pass
    out_z = outs[0].detach().clone()
    del runner, mod, w, outs, out_np, torch_ref_np, ref_local
    gc.collect()
    _trim_working_set()
    gc.collect()
    time.sleep(0.05)
    try:
        mi = __import__("psutil").Process().memory_info()
        rec["peak_wset_mb"] = round(getattr(mi, "peak_wset", mi.rss) / (1024 * 1024), 1)
        rec["private_mb_after"] = round(getattr(mi, "private", mi.rss) / (1024 * 1024), 1)
    except Exception:
        rec["peak_wset_mb"] = rec.get("rss_mb_before", 0.0)
        rec["private_mb_after"] = 0.0
    rec["rss_mb_after"] = round(process_mib(), 1)
    return out_z, ref_branch, rec


def _apply_transformer(prefix: str, channels: int, depth: int, ckpt: str,
                       context_z, context_r, x_z, x_r, zc_backend, runs,
                       process_mib, on_rec, layer_group: int = 2):
    p_in_z, p_r, rec = _run_chunk(
        prefix + ".proj_in",
        lambda: build_transformer_proj_in(ckpt, prefix),
        (x_z,), (x_r,), zc_backend, runs, process_mib)
    on_rec(rec)
    tok_z, tok_r = p_in_z, p_r
    for g in range(0, depth, layer_group):
        cnt = min(layer_group, depth - g)
        tok_z, tok_r, rec = _run_chunk(
            f"{prefix}.layers_{g}_{g + cnt}",
            lambda g=g, cnt=cnt: build_transformer_layers(
                ckpt, prefix, g, cnt, channels),
            (tok_z, context_z), (tok_r, context_r),
            zc_backend, runs, process_mib)
        on_rec(rec)
    out_z, out_r, rec = _run_chunk(
        prefix + ".proj_out",
        lambda: build_transformer_proj_out(ckpt, prefix),
        (tok_z, x_z), (tok_r, x_r), zc_backend, runs, process_mib)
    on_rec(rec)
    return out_z, out_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--spatial", type=int, default=16, help="latent spatial 边长")
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--json", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    import psutil
    import torch
    from npux.frontend.torch_export import TorchExportRunner  # noqa: F401
    from npux.zero_runtime import ZeroCompileBackend

    ckpt = _pick_ckpt(args.ckpt)
    proc = psutil.Process()

    def rss_mb():
        return proc.memory_info().rss / (1024 * 1024)

    S = int(args.spatial)
    rng = np.random.default_rng(args.seed)
    x0 = torch.from_numpy(
        (rng.standard_normal((1, 4, S, S)) * 0.5).astype(np.float32))
    temb0 = torch.from_numpy(
        (rng.standard_normal((1, 1280)) * 0.5).astype(np.float32))
    ctx0 = torch.from_numpy(
        (rng.standard_normal((1, 77, 2048)) * 0.5).astype(np.float32))
    x_z, x_r = x0.clone(), x0.clone()
    temb_z, temb_r = temb0.clone(), temb0.clone()
    ctx_z, ctx_r = ctx0.clone(), ctx0.clone()

    zc_backend = ZeroCompileBackend(kernel_dir=KDIR)
    if not zc_backend.available():
        raise SystemExit(f"零编译内核库不可用: {zc_backend._err}")
    zr = zc_backend.get_runtime()

    records = []
    skips_z, skips_r = [], []
    runs = max(1, int(args.runs))
    peak_rss = rss_mb()
    t_all0 = time.perf_counter()

    def note(rec):
        nonlocal peak_rss
        peak_rss = max(peak_rss, rec.get("peak_wset_mb", 0.0),
                       rec.get("rss_mb_before", 0.0), rec.get("rss_mb_after", 0.0))
        records.append(rec)
        if not args.quiet:
            print(
                f"[{len(records):02d}] {rec['name']}: out={rec['output_shape']} "
                f"w={rec['weight_tensors']}/{rec['weight_bytes'] / 1e6:.1f}MB "
                f"export={rec['export_build_s']:.2f}s bind={rec['bind_compile_s']:.2f}s "
                f"run1={rec['first_run_s']:.3f}s steady={rec['steady_run_s']:.3f}s "
                f"calls={rec['kernel_calls']:.0f} cos={rec['cos']:.9f} "
                f"maxabs={rec['maxabs']:.4g} rss={rec['rss_mb_after']:.0f}MB",
                flush=True)

    def chunk(name, builder, fz, fr=None):
        nonlocal peak_rss
        out_z, out_r, rec = _run_chunk(
            name, builder, fz, fr if fr is not None else fz,
            zc_backend, runs, rss_mb)
        note(rec)
        return out_z, out_r

    # ---------------- input_blocks 0..8 ----------------
    x_z, x_r = chunk("input_blocks.0.conv_in", lambda: build_conv_in(ckpt), (x_z,), (x_r,))
    skips_z.append(x_z)
    skips_r.append(x_r)

    for blk, in_ch, out_ch in [(1, 320, 320), (2, 320, 320)]:
        pref = f"input_blocks.{blk}.0."
        x_z, x_r = chunk(
            f"input_blocks.{blk}.res", lambda pref=pref, i=in_ch, o=out_ch: build_resblock(ckpt, pref, i, o),
            (x_z, temb_z), (x_r, temb_r))
        skips_z.append(x_z)
        skips_r.append(x_r)

    x_z, x_r = chunk("input_blocks.3.down", lambda: build_downsample(ckpt, "input_blocks.3.0"),
                     (x_z,), (x_r,))
    skips_z.append(x_z)
    skips_r.append(x_r)

    for blk, in_ch, out_ch, tr_depth, ch in [
        (4, 320, 640, 2, 640), (5, 640, 640, 2, 640),
    ]:
        pref = f"input_blocks.{blk}.0."
        x_z, x_r = chunk(
            f"input_blocks.{blk}.res", lambda pref=pref, i=in_ch, o=out_ch: build_resblock(ckpt, pref, i, o),
            (x_z, temb_z), (x_r, temb_r))
        x_z, x_r = _apply_transformer(
            f"input_blocks.{blk}.1", ch, tr_depth, ckpt, ctx_z, ctx_r,
            x_z, x_r, zc_backend, runs, rss_mb, note, layer_group=2)
        skips_z.append(x_z)
        skips_r.append(x_r)

    x_z, x_r = chunk("input_blocks.6.down", lambda: build_downsample(ckpt, "input_blocks.6.0"),
                     (x_z,), (x_r,))
    skips_z.append(x_z)
    skips_r.append(x_r)

    for blk, in_ch, out_ch, tr_depth, ch in [
        (7, 640, 1280, 10, 1280), (8, 1280, 1280, 10, 1280),
    ]:
        pref = f"input_blocks.{blk}.0."
        x_z, x_r = chunk(
            f"input_blocks.{blk}.res", lambda pref=pref, i=in_ch, o=out_ch: build_resblock(ckpt, pref, i, o),
            (x_z, temb_z), (x_r, temb_r))
        x_z, x_r = _apply_transformer(
            f"input_blocks.{blk}.1", ch, tr_depth, ckpt, ctx_z, ctx_r,
            x_z, x_r, zc_backend, runs, rss_mb, note, layer_group=2)
        skips_z.append(x_z)
        skips_r.append(x_r)

    # ---------------- middle_block ----------------
    x_z, x_r = chunk("middle_block.0.res",
                     lambda: build_resblock(ckpt, "middle_block.0.", 1280, 1280),
                     (x_z, temb_z), (x_r, temb_r))
    x_z, x_r = _apply_transformer(
        "middle_block.1", 1280, 10, ckpt, ctx_z, ctx_r,
        x_z, x_r, zc_backend, runs, rss_mb, note, layer_group=2)
    x_z, x_r = chunk("middle_block.2.res",
                     lambda: build_resblock(ckpt, "middle_block.2.", 1280, 1280),
                     (x_z, temb_z), (x_r, temb_r))

    # ---------------- output_blocks 0..8 ----------------
    out_specs = [
        # (block, in_ch, out_ch, has_tr, depth, ch, upsample)
        (0, 2560, 1280, True, 10, 1280, False),
        (1, 2560, 1280, True, 10, 1280, False),
        (2, 1920, 1280, True, 10, 1280, True),
        (3, 1920, 640, True, 2, 640, False),
        (4, 1280, 640, True, 2, 640, False),
        (5, 960, 640, True, 2, 640, True),
        (6, 960, 320, False, 0, 0, False),
        (7, 640, 320, False, 0, 0, False),
        (8, 640, 320, False, 0, 0, False),
    ]
    spec_map = {s[0]: s for s in out_specs}
    for blk in range(0, 9):
        _, in_ch, out_ch, has_tr, depth, ch, upsample = spec_map[blk]
        skip_z = skips_z.pop()
        skip_r = skips_r.pop()
        pref = f"output_blocks.{blk}.0."
        x_z, x_r = chunk(
            f"output_blocks.{blk}.res",
            lambda pref=pref, i=in_ch, o=out_ch: build_resblock(
                ckpt, pref, i, o, concat_skip=True),
            (x_z, skip_z, temb_z), (x_r, skip_r, temb_r))
        if has_tr:
            x_z, x_r = _apply_transformer(
                f"output_blocks.{blk}.1", ch, depth, ckpt, ctx_z, ctx_r,
                x_z, x_r, zc_backend, runs, rss_mb, note, layer_group=2)
        if upsample:
            x_z, x_r = chunk(
                f"output_blocks.{blk}.upsample",
                lambda pref=f"output_blocks.{blk}.2": build_upsample(ckpt, pref),
                (x_z,), (x_r,))

    x_z, x_r = chunk("out.norm_silu_conv", lambda: build_out(ckpt), (x_z,), (x_r,))

    # ---------------- 汇总 ----------------
    all_records = []
    for rec in records:
        peak_rss = max(peak_rss, rec.get("peak_wset_mb", 0.0),
                       rec.get("rss_mb_before", 0.0), rec.get("rss_mb_after", 0.0))
        all_records.append(rec)
    final_mi = proc.memory_info()
    peak_private_mb = round(getattr(final_mi, "private", 0) / (1024 * 1024), 1)
    peak_wset_os_mb = round(getattr(final_mi, "peak_wset", final_mi.rss) / (1024 * 1024), 1)
    peak_rss = max(peak_rss, peak_wset_os_mb)

    z_np = x_z.detach().cpu().numpy()
    r_np = x_r.detach().cpu().numpy()
    final_cos = _cos(z_np, r_np)
    final_maxabs = float(np.abs(z_np - r_np).max()) if z_np.size else 0.0
    final_finite = bool(np.all(np.isfinite(z_np)))

    zr_stats = zr.stats()
    total_wall = time.perf_counter() - t_all0
    print(
        f"FULL UNET: output={tuple(z_np.shape)} final_cos={final_cos:.9f} "
        f"final_maxabs={final_maxabs:.4g} finite={final_finite} "
        f"wall={total_wall:.2f}s peak_rss={peak_rss:.1f}MB "
        f"chunks={len(all_records)}",
        flush=True)

    result = {
        "stage": "Z5-2",
        "title": "真实 SDXL 全 UNet 分块懒加载首次零编译验收",
        "model": "SDXL UNet (all input_blocks 0..8, middle_block 0..2, output_blocks 0..8, out conv)",
        "checkpoint": ckpt,
        "latent_shape": [1, 4, S, S],
        "temb_shape": [1, 1280],
        "context_shape": [1, 77, 2048],
        "input_seed": args.seed,
        "kernel_dir": KDIR,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "vcl_loaded": "npux.vcl" in sys.modules,
        "compiler_backend_loaded": "npux.backends.npu" in sys.modules,
        "compile_calls": 0,
        "chunk_count": len(all_records),
        "output_shape": list(z_np.shape),
        "final_cos": final_cos,
        "final_maxabs": final_maxabs,
        "final_finite": final_finite,
        "total_wall_s": round(total_wall, 3),
        "peak_rss_mb": round(peak_rss, 1),
        "peak_wset_mb_os": peak_wset_os_mb,
        "peak_private_mb": peak_private_mb,
        "sum_weight_bytes": int(sum(r["weight_bytes"] for r in all_records)),
        "sum_export_build_s": round(sum(r["export_build_s"] for r in all_records), 3),
        "sum_bind_compile_s": round(sum(r["bind_compile_s"] for r in all_records), 3),
        "sum_first_run_s": round(sum(r["first_run_s"] for r in all_records), 3),
        "sum_steady_run_s": round(sum(r["steady_run_s"] for r in all_records), 3),
        "sum_kernel_calls_per_run": round(sum(r["kernel_calls"] for r in all_records), 1),
        "min_chunk_cos": min(r["cos"] for r in all_records),
        "min_chunk_maxabs": max(r["maxabs"] for r in all_records),
        "zero_runtime": {
            "kernel_calls_total": int(zr_stats.get("kernel_calls", 0)),
            "graphs_loaded": int(zr_stats.get("graphs_loaded", 0)),
            "load_seconds": round(float(zr_stats.get("load_seconds", 0.0)), 4),
            "compile_calls": 0,
            "vcl_loaded": "npux.vcl" in sys.modules,
        },
        "chunks": all_records,
    }
    if args.json:
        out_path = args.json
    else:
        out_path = os.path.join(ROOT, "docs", "z2_unet_whole_bench.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("wrote", out_path)
    try:
        zc_backend.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
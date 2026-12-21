"""NPU VAE 编解码（SDXL / SD1.x 同款 LDM VAE）。

思路：
- 权重直接从 checkpoint 的 first_stage_model.* 读取为 CPU float16，包成可导出的
  nn.Module，交给零编译运行时（固定通用算子内核库 + host 调度；不调用编译器、
  不加载 VCL/NPU 编译后端，首次运行即执行）。
- 全分辨率 VAE 解码的 mid attention 在 1080x1920 下有 ~3.2 万 token，NPU 上
  编译/显存都不现实；因此统一走固定 tile（latent 32×32 / 像素 256×256）的
  重叠分块 + 羽化融合，所有分辨率复用同一 tile 图。VAE 的 GroupNorm 本身跨空间，
  分块解码是 ComfyUI 低显存 VAE 同款做法，差异主要在 tile 边界，重叠 25% 后
  肉眼基本不可见。
- 首次使用只导出静态图并绑定通用内核句柄（毫秒级），同进程内复用。
"""
from __future__ import annotations

import copy
import logging
import os
import threading
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

LOGGER = logging.getLogger("NPUX.vae")


def _log(msg: str):
    """写进插件日志文件（与 NPUX 主日志同一份，ComfyUI 控制台里也能看到）。"""
    try:
        import npux_plugin_runtime as npr
        npr.plugin_log(msg)
    except Exception:
        LOGGER.info(msg)

TILE_LATENT = 32          # 解码 tile：latent 尺寸（输出 256×256）
OVERLAP_LATENT = 8        # 解码重叠：latent 尺寸（输出 64px）
SCALE = 8
TILE_PIXEL = TILE_LATENT * SCALE
OVERLAP_PIXEL = OVERLAP_LATENT * SCALE
GN_EPS = 1e-6
ATTN_CHUNK = 1024
# Z4-29：自适应 decoder 分块候选。单 tile 实测耗时（A770 NPU，warm）：
# Z4-30：单 tile 实测耗时（A770 NPU，warm）：32 latent（256px）=0.80s，
# 64 latent（512px）=3.84s（host _resize 相位切片优化后）。
DEC_TILE_COST_S = {32: 0.800, 64: 3.840}


def choose_decoder_tile(h: int, w: int) -> int:
    """在支持的 tile 尺寸中按预计总耗时选最优；太小的尺寸不参与大 tile。"""
    best_tile = TILE_LATENT
    best_cost = None
    for tile, cost_s in sorted(DEC_TILE_COST_S.items()):
        if h < tile or w < tile:
            continue
        overlap = max(1, tile // 4)
        ys = _positions(h, tile, overlap)
        xs = _positions(w, tile, overlap)
        est = len(ys) * len(xs) * cost_s
        if best_cost is None or est < best_cost - 1e-9:
            best_cost = est
            best_tile = tile
    return best_tile

_DEC_PREFIX = "first_stage_model.decoder."
_PQ_PREFIX = "first_stage_model.post_quant_conv."
_ENC_PREFIX = "first_stage_model.encoder."
_Q_PREFIX = "first_stage_model.quant_conv."

_WEIGHT_CACHE: dict[tuple[str, str], nn.Module] = {}
_RUNNER_CACHE: dict[tuple, tuple] = {}
_RUNTIME_CACHE: dict[str, "NpuVaeRuntime"] = {}
_CACHE_LOCK = threading.RLock()


def _load_params(ckpt: str, kind: str) -> nn.ParameterDict:
    """从 checkpoint 直接读解码器/编码器权重，CPU f16。"""
    key = (str(ckpt), kind)
    with _CACHE_LOCK:
        cached = _WEIGHT_CACHE.get(key)
        if cached is not None:
            return cached
        params = nn.ParameterDict()
        with safe_open(ckpt, framework="pt", device="cpu") as f:
            if kind == "decoder":
                main_prefix, main_name = _DEC_PREFIX, ""
                main_keys = ((_PQ_PREFIX, "post_quant_conv."),)
            else:
                main_prefix, main_name = _ENC_PREFIX, ""
                main_keys = ((_Q_PREFIX, "quant_conv."),)
            for k in f.keys():
                if k.startswith(main_prefix):
                    name = main_name + k[len(main_prefix):]
                else:
                    name = None
                    for pref, dst in main_keys:
                        if k.startswith(pref):
                            name = dst + k[len(pref):]
                            break
                    if name is None:
                        continue
                safe = name.replace(".", "__")
                params[safe] = nn.Parameter(
                    f.get_tensor(k).to(device="cpu", dtype=torch.float16).contiguous(),
                    requires_grad=False,
                )
        _WEIGHT_CACHE[key] = params
        return params


class _WeightBag(nn.Module):
    def __init__(self, ckpt: str, kind: str):
        super().__init__()
        self.params = _load_params(ckpt, kind)
        self._names = {k.replace(".", "__"): k for k in self.params.keys()}

    def _has(self, name: str) -> bool:
        return name.replace(".", "__") in self.params

    def _w(self, name: str):
        return self.params[name.replace(".", "__")]


class VaeDecGraph(_WeightBag):
    def __init__(self, ckpt: str, tile_h: int, tile_w: int):
        super().__init__(ckpt, "decoder")
        self.tile_h = int(tile_h)
        self.tile_w = int(tile_w)
        self.has_pq = self._has("post_quant_conv.weight")

    def conv(self, x, name, pad=1):
        return F.conv2d(x, self._w(name + ".weight"), self._w(name + ".bias"), stride=1, padding=pad)

    def gn(self, x, name, groups=32):
        return F.group_norm(x, groups, self._w(name + ".weight"), self._w(name + ".bias"), GN_EPS)

    def resnet(self, x, p):
        h = self.conv(F.silu(self.gn(x, p + ".norm1")), p + ".conv1")
        h = self.conv(F.silu(self.gn(h, p + ".norm2")), p + ".conv2")
        if self._has(p + ".nin_shortcut.weight"):
            x = self.conv(x, p + ".nin_shortcut", pad=0)
        return x + h

    def attn(self, x, p, chunk=ATTN_CHUNK):
        h = self.gn(x, p + ".norm")
        q = self.conv(h, p + ".q", pad=0)
        k = self.conv(h, p + ".k", pad=0)
        v = self.conv(h, p + ".v", pad=0)
        b, c, hh, ww = q.shape
        q = q.reshape(b, c, -1).permute(0, 2, 1)
        k = k.reshape(b, c, -1)
        v = v.reshape(b, c, -1).permute(0, 2, 1)
        scale = c ** -0.5
        outs = []
        for i in range(0, q.shape[1], chunk):
            logits = torch.bmm(q[:, i:i + chunk], k) * scale
            outs.append(torch.bmm(torch.softmax(logits, dim=2), v))
        h_ = torch.cat(outs, dim=1).permute(0, 2, 1).reshape(b, c, hh, ww)
        return x + self.conv(h_, p + ".proj_out", pad=0)

    def upsample(self, x, p):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x, p + ".conv")

    def forward(self, z):
        h = z
        if self.has_pq:
            h = self.conv(h, "post_quant_conv", pad=0)
        h = self.conv(h, "conv_in")
        h = self.resnet(h, "mid.block_1")
        h = self.attn(h, "mid.attn_1")
        h = self.resnet(h, "mid.block_2")
        for blk in ("up.3", "up.2", "up.1", "up.0"):
            for i in (0, 1, 2):
                h = self.resnet(h, f"{blk}.block.{i}")
            if self._has(f"{blk}.upsample.conv.weight"):
                h = self.upsample(h, f"{blk}.upsample")
        h = F.silu(self.gn(h, "norm_out"))
        return self.conv(h, "conv_out")


class VaeEncGraph(_WeightBag):
    def __init__(self, ckpt: str, tile_h: int, tile_w: int):
        super().__init__(ckpt, "encoder")
        self.tile_h = int(tile_h)
        self.tile_w = int(tile_w)

    def conv(self, x, name, pad=1, stride=1):
        return F.conv2d(x, self._w(name + ".weight"), self._w(name + ".bias"), stride=stride, padding=pad)

    def gn(self, x, name, groups=32):
        return F.group_norm(x, groups, self._w(name + ".weight"), self._w(name + ".bias"), GN_EPS)

    def resnet(self, x, p):
        h = self.conv(F.silu(self.gn(x, p + ".norm1")), p + ".conv1")
        h = self.conv(F.silu(self.gn(h, p + ".norm2")), p + ".conv2")
        if self._has(p + ".nin_shortcut.weight"):
            x = self.conv(x, p + ".nin_shortcut", pad=0)
        return x + h

    def attn(self, x, p, chunk=ATTN_CHUNK):
        h = self.gn(x, p + ".norm")
        q = self.conv(h, p + ".q", pad=0)
        k = self.conv(h, p + ".k", pad=0)
        v = self.conv(h, p + ".v", pad=0)
        b, c, hh, ww = q.shape
        q = q.reshape(b, c, -1).permute(0, 2, 1)
        k = k.reshape(b, c, -1)
        v = v.reshape(b, c, -1).permute(0, 2, 1)
        scale = c ** -0.5
        outs = []
        for i in range(0, q.shape[1], chunk):
            logits = torch.bmm(q[:, i:i + chunk], k) * scale
            outs.append(torch.bmm(torch.softmax(logits, dim=2), v))
        h_ = torch.cat(outs, dim=1).permute(0, 2, 1).reshape(b, c, hh, ww)
        return x + self.conv(h_, p + ".proj_out", pad=0)

    def forward(self, img):
        h = self.conv(img, "conv_in")
        for blk in ("down.0", "down.1", "down.2", "down.3"):
            for i in (0, 1):
                h = self.resnet(h, f"{blk}.block.{i}")
            if self._has(f"{blk}.downsample.conv.weight"):
                # LDM 下采样：右下补一行一列再 stride=2 卷积
                h = F.pad(h, (0, 1, 0, 1), mode="constant", value=0)
                h = self.conv(h, f"{blk}.downsample.conv", pad=0, stride=2)
        h = self.resnet(h, "mid.block_1")
        h = self.attn(h, "mid.attn_1")
        h = self.resnet(h, "mid.block_2")
        h = F.silu(self.gn(h, "norm_out"))
        h = self.conv(h, "conv_out")
        h = self.conv(h, "quant_conv", pad=0)
        return h[:, :4]


def _compile_graph(graph: nn.Module, example: torch.Tensor, tag: str):
    from npux.frontend.torch_export import TorchExportRunner

    graph = graph.eval()
    for p in graph.parameters():
        p.requires_grad_(False)
    t0 = time.perf_counter()
    _log(f"VAE {tag}: 导出 NPU 图...")
    runner = TorchExportRunner.from_module(
        graph, (example,), fallback_device="cpu", dtype="float16", compile_now=False,
        zero_compile=True, bucketing=False,
    )
    segs = [(s.kind, len(s.node_names)) for s in runner.plan.segments]
    fb = len(runner.plan.fallback_nodes)
    _log(f"VAE {tag}: 导出 {time.perf_counter() - t0:.1f}s segs={segs} fallback={fb}，绑定零编译内核库...")
    t1 = time.perf_counter()
    # Z 路线零编译：预编译通用算子内核库 + host 分块调度，不调用编译器、
    # 不加载 VCL/NPU 编译后端；任意权重/新拓扑都首次直接执行。
    runner.compile(allow_compile=False)
    if runner.degraded:
        raise RuntimeError(f"NPU VAE {tag} 零编译绑定失败: {runner.compile_errors}")
    zr = runner.zero_diagnostics()
    _log(f"VAE {tag}: 零编译绑定 {time.perf_counter() - t1:.2f}s "
         f"coverage={zr.get('coverage')} kernels={zr.get('kernel_calls', 0)} "
         f"compile_calls={zr.get('compile_calls', 0)}")
    return runner, graph


def _get_runner(ckpt: str, kind: str, tile_h: int, tile_w: int):
    key = (str(ckpt), kind, int(tile_h), int(tile_w))
    with _CACHE_LOCK:
        hit = _RUNNER_CACHE.get(key)
        if hit is not None:
            return hit[0]
    if kind == "decoder":
        graph = VaeDecGraph(ckpt, tile_h, tile_w)
        example = torch.zeros(1, 4, tile_h, tile_w, dtype=torch.float16)
        tag = f"decode tile {tile_h}x{tile_w}"
    else:
        graph = VaeEncGraph(ckpt, tile_h, tile_w)
        example = torch.zeros(1, 3, tile_h, tile_w, dtype=torch.float16)
        tag = f"encode tile {tile_h}x{tile_w}"
    runner, graph = _compile_graph(graph, example, tag)
    with _CACHE_LOCK:
        _RUNNER_CACHE[key] = (runner, graph)
    return runner


def _feather_mask(th: int, tw: int, feather: int) -> torch.Tensor:
    mask = torch.ones((1, 1, th, tw), dtype=torch.float32)
    fh = min(int(feather), th)
    fw = min(int(feather), tw)
    if fh > 0 and fh < th:
        ramp = torch.arange(1, fh + 1, dtype=torch.float32) / fh
        mask[:, :, :fh, :] *= ramp.view(1, 1, fh, 1)
        mask[:, :, -fh:, :] *= ramp.flip(0).view(1, 1, fh, 1)
    if fw > 0 and fw < tw:
        ramp = torch.arange(1, fw + 1, dtype=torch.float32) / fw
        mask[:, :, :, :fw] *= ramp.view(1, 1, 1, fw)
        mask[:, :, :, -fw:] *= ramp.flip(0).view(1, 1, 1, fw)
    return mask


_MASK_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


def _get_mask(th: int, tw: int, feather: int) -> torch.Tensor:
    key = (th, tw, feather)
    m = _MASK_CACHE.get(key)
    if m is None:
        m = _feather_mask(th, tw, feather)
        _MASK_CACHE[key] = m
    return m


def _positions(size: int, tile: int, overlap: int):
    """分块起点：末块贴齐图像边缘，保证每块都是完整 tile×tile、不用补边。

    旧写法把末块内缩并 replicate 补到 tile 尺寸：补出来的行/列会被卷积当成
    真实邻居，而整图解码在图像边缘用的是零填充 → 图像最外圈（尤其底边）
    误差明显偏大。贴边分块后，边缘块自己的零填充和整图解码完全一致。
    """
    if size <= tile:
        return [0]
    stride = max(1, tile - overlap)
    pos = list(range(0, size - tile, stride))
    pos.append(size - tile)
    return pos


class NpuVaeRuntime:
    def __init__(self, ckpt: str):
        self.ckpt = str(ckpt)
        self._lock = threading.RLock()
        self.last_decode_plan = None

    def _dec_runner(self):
        return _get_runner(self.ckpt, "decoder", TILE_LATENT, TILE_LATENT)

    def _enc_runner(self):
        return _get_runner(self.ckpt, "encoder", TILE_PIXEL, TILE_PIXEL)

    @staticmethod
    def _decode_plan(h: int, w: int):
        """返回 (direct, tile_latent, overlap_latent)。"""
        if h <= TILE_LATENT and w <= TILE_LATENT:
            return True, h, 0
        # Z4-31：512×512 latent64² 正好命中单个 512px 原生 tile64 图，
        # 直接整图运行并跳过 mask/分母与羽化合成（与单 tile 数学等价）。
        if h == 64 and w == 64:
            return True, 64, 0
        tile = choose_decoder_tile(h, w)
        return False, tile, max(1, tile // 4)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: [B,4,h,w] (CPU/XPU 均可) -> raw 像素 [B,3,h*8,w*8] float32 CPU。"""
        z = z.detach().to(device="cpu", dtype=torch.float16).contiguous()
        if z.ndim == 5:
            z = z[:, :, 0]
        if z.ndim != 4 or z.shape[1] != 4:
            raise ValueError(f"NPU VAE decode 仅支持 4 通道 2D latent，收到 {tuple(z.shape)}")
        H, W = int(z.shape[2]), int(z.shape[3])
        direct, tile, overlap = self._decode_plan(H, W)
        if direct:
            runner = _get_runner(self.ckpt, "decoder", H, W)
            self.last_decode_plan = ("direct", H, W)
        else:
            runner = _get_runner(self.ckpt, "decoder", tile, tile)
            self.last_decode_plan = ("tile", tile, overlap)
        outs = []
        for b in range(z.shape[0]):
            outs.append(self._decode_one(z[b:b + 1], runner, tile, overlap, direct))
        return torch.cat(outs, dim=0)

    def _decode_one(self, z: torch.Tensor, runner, tile: int = TILE_LATENT,
                    overlap: int = OVERLAP_LATENT, direct: bool = False) -> torch.Tensor:
        _, _, H, W = z.shape
        if direct or (H <= TILE_LATENT and W <= TILE_LATENT):
            res = runner.run(z.contiguous())
            return res.detach().to(device="cpu", dtype=torch.float32)
        OH, OW = H * SCALE, W * SCALE
        out = torch.zeros((1, 3, OH, OW), dtype=torch.float32)
        den = torch.zeros((1, 1, OH, OW), dtype=torch.float32)
        ys = _positions(H, tile, overlap)
        xs = _positions(W, tile, overlap)
        tile_px = tile * SCALE
        mask = _get_mask(tile_px, tile_px, overlap * SCALE)
        for py in ys:
            for px in xs:
                tile_in = z[:, :, py:py + tile, px:px + tile]
                res = runner.run(tile_in.contiguous())
                res = res.detach().to(device="cpu", dtype=torch.float32)
                oy, ox = py * SCALE, px * SCALE
                out[:, :, oy:oy + tile_px, ox:ox + tile_px] += res * mask
                den[:, :, oy:oy + tile_px, ox:ox + tile_px] += mask
        return out / den.clamp_min(1e-6)

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: [B,3,H,W] in [-1,1] (CPU/XPU 均可) -> latent [B,4,H/8,W/8] float32 CPU。"""
        x = pixels.detach().to(device="cpu", dtype=torch.float16).contiguous()
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"NPU VAE encode 仅支持 [B,3,H,W]，收到 {tuple(x.shape)}")
        if x.shape[2] % SCALE != 0 or x.shape[3] % SCALE != 0:
            raise ValueError(f"图像尺寸需为 {SCALE} 的倍数，收到 {tuple(x.shape[2:])}")
        runner = self._enc_runner_for(x.shape[2], x.shape[3])
        outs = []
        for b in range(x.shape[0]):
            outs.append(self._encode_one(x[b:b + 1], runner))
        return torch.cat(outs, dim=0)

    def _enc_runner_for(self, h: int, w: int):
        if h <= TILE_PIXEL and w <= TILE_PIXEL:
            return _get_runner(self.ckpt, "encoder", h, w)
        return self._enc_runner()

    def _encode_one(self, x: torch.Tensor, runner) -> torch.Tensor:
        _, _, H, W = x.shape
        if H <= TILE_PIXEL and W <= TILE_PIXEL:
            res = runner.run(x.contiguous())
            return res.detach().to(device="cpu", dtype=torch.float32)
        LH, LW = H // SCALE, W // SCALE
        out = torch.zeros((1, 4, LH, LW), dtype=torch.float32)
        den = torch.zeros((1, 1, LH, LW), dtype=torch.float32)
        ys = _positions(H, TILE_PIXEL, OVERLAP_PIXEL)
        xs = _positions(W, TILE_PIXEL, OVERLAP_PIXEL)
        mask = _get_mask(TILE_PIXEL // SCALE, TILE_PIXEL // SCALE, OVERLAP_LATENT)
        for py in ys:
            for px in xs:
                tile = x[:, :, py:py + TILE_PIXEL, px:px + TILE_PIXEL]
                res = runner.run(tile.contiguous())
                res = res.detach().to(device="cpu", dtype=torch.float32)
                oy, ox = py // SCALE, px // SCALE
                out[:, :, oy:oy + TILE_LATENT, ox:ox + TILE_LATENT] += res * mask
                den[:, :, oy:oy + TILE_LATENT, ox:ox + TILE_LATENT] += mask
        return out / den.clamp_min(1e-6)


def _get_runtime(ckpt: str) -> NpuVaeRuntime:
    with _CACHE_LOCK:
        rt = _RUNTIME_CACHE.get(str(ckpt))
        if rt is None:
            rt = NpuVaeRuntime(ckpt)
            _RUNTIME_CACHE[str(ckpt)] = rt
        return rt


def release_vae_ckpt(ckpt_path):
    """释放某个 checkpoint 对应的 VAE runner/图/host 池与 CPU 权重副本。

    热切 checkpoint 淘汰旧 bundle 时调用，避免每换一个模型就多留一份
    VAE 权重 + host 池（约 0.33GB）。
    """
    if not ckpt_path:
        return
    ckpt = str(ckpt_path)
    with _CACHE_LOCK:
        for k in [k for k in _RUNNER_CACHE if k[0] == ckpt]:
            runner, _graph = _RUNNER_CACHE.pop(k)
            try:
                runner.close()
            except Exception:
                pass
        for k in [k for k in _WEIGHT_CACHE if k[0] == ckpt]:
            _WEIGHT_CACHE.pop(k, None)
        _RUNTIME_CACHE.pop(ckpt, None)


def _npu_decode_impl(self, samples_in, runtime, vae_options=None):
    out = runtime.decode(samples_in)
    out = self.process_output(out)
    out = out.to(device=self.output_device, dtype=self.vae_output_dtype())
    return out.movedim(1, -1)


def _npu_encode_impl(self, pixel_samples, runtime):
    if getattr(self, "latent_dim", 2) != 2:
        raise RuntimeError("NPU VAE encode 仅支持 2D latent VAE")
    pixel_samples = self.vae_encode_crop_pixels(pixel_samples)
    pixel_samples = pixel_samples.movedim(-1, 1)
    pixels = self.process_input(pixel_samples)
    out = runtime.encode(pixels)
    return out.to(device=self.output_device, dtype=self.vae_output_dtype())


def enable_npu_vae(vae, ckpt_path: str, mode: str = "NPU+GPU"):
    """返回一个浅拷贝的 VAE，其 decode/encode/decode_tiled/encode_tiled 走 NPU。

    原始 vae 对象与其 GPU 权重不动；GPU only 分支可继续用原对象。
    """
    if vae is None:
        return vae
    if not ckpt_path:
        ckpt_path = getattr(vae, "_npux_ckpt_path", None)
    if not ckpt_path:
        _log("VAE: 未提供 checkpoint 路径，无法启用 NPU VAE")
        raise RuntimeError("NPUX VAE 需要 checkpoint 路径")

    runtime = _get_runtime(ckpt_path)
    strict = (mode == "NPU only")
    clone = copy.copy(vae)
    clone._npux_device_mode = mode
    clone._npux_ckpt_path = ckpt_path
    orig_decode = vae.decode
    orig_encode = vae.encode

    def _decode(self, samples_in, vae_options={}):
        try:
            return _npu_decode_impl(self, samples_in, runtime, vae_options)
        except Exception as e:
            if strict:
                raise
            LOGGER.exception("NPUX NPU VAE decode 失败，NPU+GPU 模式下回退 GPU: %s", e)
            _log(f"VAE: NPU decode 失败，回退 GPU: {e!r}")
            return orig_decode(samples_in, **vae_options)

    def _encode(self, pixel_samples):
        try:
            return _npu_encode_impl(self, pixel_samples, runtime)
        except Exception as e:
            if strict:
                raise
            LOGGER.exception("NPUX NPU VAE encode 失败，NPU+GPU 模式下回退 GPU: %s", e)
            _log(f"VAE: NPU encode 失败，回退 GPU: {e!r}")
            return orig_encode(pixel_samples)

    def _decode_tiled(self, samples, **kwargs):
        return _decode(self, samples)

    def _encode_tiled(self, pixel_samples, **kwargs):
        return _encode(self, pixel_samples)

    clone.decode = types.MethodType(_decode, clone)
    clone.encode = types.MethodType(_encode, clone)
    clone.decode_tiled = types.MethodType(_decode_tiled, clone)
    clone.encode_tiled = types.MethodType(_encode_tiled, clone)
    return clone
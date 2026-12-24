"""Z6：通用 SDXL 零编译 UNet 运行时（任意 latent 尺寸 + 计划缓存 + 权重重绑）。

把 Z5-2 的一次性全 UNet 分块验收推进成可复用运行时：

- 首次遇到某个 ``(padded_h, padded_w, context_len)`` 形状时，逐块构建 SDXL
  UNet 的 80 个分块模块并走 ``TorchExportRunner(zero_compile=True)`` 导出；
  导出后丢弃 module/runner，只保留 ``ZeroCompiledGraph``，后续重复前向直接
  ``cg.run(np.ndarray)``，不重复 torch.export、不加载 VCL、不触发编译。
- 支持任意 latent 尺寸：内部按传统 NPU 空间转置+右下 pad 到 8 的倍数，
  执行后切回标准 ``(1, 4, H, W)``；不同形状按 LRU 各自缓存一套分块图。
- 权重两种驻留模式：
  - ``f32``：首次建图时把每块导出权重（f32 ndarray）直接留作该块
    ``graph.weights`` 的稳定数组，runtime 的 linear/conv 重排缓存跨前向保持；
  - ``f16``：常驻 checkpoint f16 权重，每块运行前转 f32 临时数组、运行后换回
    空占位并清空 runtime 权重重排缓存；图 key/数量不变，静态计划缓存继续命中。
- LoRA 合并口径与 legacy 共享池一致：``(base.float() + delta_comfy).to(f16)``。
"""

from __future__ import annotations

import gc
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

PREFIX = "model.diffusion_model."
GROUPS = 32
EPS_GN_RES = 1e-5   # ResBlock / out 的 GroupNorm 默认 eps（与 ComfyUI nn.GroupNorm 一致）
EPS_GN_TF = 1e-6    # SpatialTransformer.norm 的显式 eps
EPS_LN = 1e-5

RES_KEYS = (
    "in_layers.0.weight", "in_layers.0.bias",
    "in_layers.2.weight", "in_layers.2.bias",
    "emb_layers.1.weight", "emb_layers.1.bias",
    "out_layers.0.weight", "out_layers.0.bias",
    "out_layers.3.weight", "out_layers.3.bias",
)
SKIP_KEYS = ("skip_connection.weight", "skip_connection.bias")
TRANSFORMER_BLOCK_KEYS = (
    "norm1.weight", "norm1.bias",
    "norm2.weight", "norm2.bias",
    "norm3.weight", "norm3.bias",
    "attn1.to_q.weight", "attn1.to_k.weight", "attn1.to_v.weight",
    "attn1.to_out.0.weight", "attn1.to_out.0.bias",
    "attn2.to_q.weight", "attn2.to_k.weight", "attn2.to_v.weight",
    "attn2.to_out.0.weight", "attn2.to_out.0.bias",
    "ff.net.0.proj.weight", "ff.net.0.proj.bias",
    "ff.net.2.weight", "ff.net.2.bias",
)

DEFAULT_CKPT_CANDIDATES = (
    r"H:\Stablediffusion模型\checkpoint\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors",
    r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors",
)

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_KERNEL_DIR = os.environ.get("NPUX_ZERO_KERNEL_DIR") or os.path.join(
    _ROOT, "artifacts", "zero_kernels"
)


def _pad8(v: int) -> int:
    return (int(v) + 7) // 8 * 8


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class _F32ArenaSlot:
    """Z18：f16 常驻权重 -> 临时 f32 的双缓冲复用区。

    每个前向步会把全部 5GB 级权重按分块转成 f32 喂给 NPU；旧实现每块
    ``astype(copy=True)`` 重新分配并释放几十到几百 MB，插件进程内 Windows
    内存页不断返还/重新缺页，既拖慢后台预取又抢占主线程内存带宽。这里把
    两个槽位持久化（对应预取的双缓冲），用预分配 torch copy_ 就地转换，
    稳态零大块分配、零重复缺页。
    """

    __slots__ = ("raw", "buf", "cap", "offset")

    def __init__(self):
        self.raw: np.ndarray | None = None
        self.buf: np.ndarray | None = None
        self.cap = 0
        self.offset = 0

    def begin(self, need: int) -> None:
        need = max(int(need), 1)
        if self.buf is None or self.cap < need:
            # 一次性按需求容量分配并切出 64B 绝对地址对齐视图（numpy 原始
            # 分配不保证 64B 对齐）；后续稳态复用已驻留页。
            raw = np.empty(need + 16, dtype=np.float32)
            skip = ((-int(raw.ctypes.data)) & 63) // 4
            self.raw = raw
            self.buf = raw[skip:skip + need]
            self.cap = need
        self.offset = 0

    def alloc(self, shape, order: str = "C") -> np.ndarray:
        if self.buf is None:
            raise RuntimeError("arena.begin 未调用")
        n = 1
        for v in shape:
            n *= int(v)
        # 64 字节对齐（16 个 f32），torch copy_ 向量化读写更稳。
        off = (self.offset + 15) & ~15
        self.offset = off + int(n)
        if self.offset > self.cap:
            raise BufferError(f"arena 空间不足: need={self.offset} cap={self.cap}")
        return np.ndarray(tuple(int(v) for v in shape), dtype=np.float32,
                          buffer=self.buf, offset=off * 4, order=order)


def _copy_to_f32_prealloc(dst: np.ndarray, src: np.ndarray) -> None:
    """把 f16/bf16/其他数值源就地转成 dst f32（预分配目标）。"""
    try:
        import torch
        st = torch.from_numpy(src)
        torch.from_numpy(dst).copy_(st)
        return
    except Exception:  # noqa: BLE001
        np.copyto(dst, src, casting="unsafe")


def _resolve_prefix_stop_index(steps, stop_after: str = "middle") -> tuple[int, str]:
    """把 ``stop_after`` 解析成分块下标（含）与规范段名。

    支持 ``input``（input_blocks 全部）、``input_blocks.<k>``（k=0..8，停在
    input_blocks.k 之后，GPU 可续跑剩余 input_blocks 再 middle/output）、
    ``mid``/``middle``（middle_block 全部）、``out0``..``out8`` 或
    ``output_blocks.<k>``（output_blocks.k 全部块）。这些边界上的最后一个
    分块都写回主干状态 ``x``，返回的 ``(h, skips)`` 可直接交给 GPU 后缀
    从对应位置继续执行。
    """
    raw = str(stop_after or "middle").strip().lower().replace(" ", "")
    names = [str(getattr(st.chunk, "name", "")) for st in steps]

    def last_with(prefix: str) -> int:
        idx = [i for i, n in enumerate(names) if n.startswith(prefix)]
        if not idx:
            raise ValueError(f"stop_after={stop_after!r}: 找不到分块前缀 {prefix!r}")
        return max(idx)

    if raw in ("input", "inputs", "input_blocks", "in"):
        return last_with("input_blocks."), "input"
    if raw.startswith("input_blocks."):
        head = raw[len("input_blocks."):].split(".", 1)[0]
        if head.isdigit():
            k = int(head)
            if not 0 <= k <= 8:
                raise ValueError(
                    f"stop_after={stop_after!r}: input_blocks 下标需在 0..8")
            return (last_with(f"input_blocks.{k}."),
                    f"input_blocks.{k}")
    if raw in ("middle", "mid", "middle_block", "mid_block"):
        return last_with("middle_block."), "middle"
    k = None
    if raw.startswith("out") and raw[3:].isdigit():
        k = int(raw[3:])
    elif raw.startswith("output_blocks."):
        head = raw[len("output_blocks."):].split(".", 1)[0]
        if head.isdigit():
            k = int(head)
    if k is not None:
        if not 0 <= k <= 8:
            raise ValueError(f"stop_after={stop_after!r}: output_blocks 下标需在 0..8")
        return last_with(f"output_blocks.{k}."), f"output_blocks.{k}"
    raise ValueError(
        f"未知 stop_after={stop_after!r}；可用: input / input_blocks.<0..8> / "
        f"mid / out0..out8 / output_blocks.<k>")


@dataclass
class _ChunkSpec:
    name: str
    kind: str
    pairs: list[tuple[str, str]]          # (local_name, checkpoint_relative_key)
    feeds: tuple[str, ...]                # module forward 参数名（按顺序）
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def local_names(self) -> tuple[str, ...]:
        return tuple(local for local, _rel in self.pairs)

    @property
    def exported_names(self) -> tuple[str, ...]:
        # TorchExportRunner 对模块 Parameter 的命名规则：p_w_<local 里的 . 换成 __>
        return tuple("p_w_" + local.replace(".", "__") for local in self.local_names)


@dataclass
class _TopoItem:
    spec: _ChunkSpec
    bindings: dict[str, str]              # forward 参数名 -> 运行时变量源名
    out_slot: str = "x"                   # "x" | "tokens"
    save_residual: bool = False
    push_skip: bool = False


def _res_pairs(prefix: str, in_ch: int, out_ch: int) -> list[tuple[str, str]]:
    pairs = [("rb." + k, prefix + k) for k in RES_KEYS]
    if in_ch != out_ch:
        pairs += [("rb." + k, prefix + k) for k in SKIP_KEYS]
    return pairs


def _res_item(name: str, prefix: str, in_ch: int, out_ch: int,
              concat_skip: bool = False, push_skip: bool = False) -> _TopoItem:
    kind = "rescat" if concat_skip else "res"
    spec = _ChunkSpec(
        name=name, kind=kind, pairs=_res_pairs(prefix, in_ch, out_ch),
        feeds=("h", "skip", "temb") if concat_skip else ("h", "temb"),
        meta={"in_ch": in_ch, "out_ch": out_ch},
    )
    bindings = ({"h": "x", "skip": "skip", "temb": "temb"} if concat_skip
                else {"h": "x", "temb": "temb"})
    return _TopoItem(spec=spec, bindings=bindings, out_slot="x",
                     push_skip=push_skip)


def _transformer_items(prefix: str, channels: int, depth: int,
                       push_skip_final: bool = False) -> list[_TopoItem]:
    items: list[_TopoItem] = []
    p_in = _ChunkSpec(
        name=prefix + ".proj_in", kind="proj_in",
        pairs=[
            ("norm.weight", prefix + ".norm.weight"),
            ("norm.bias", prefix + ".norm.bias"),
            ("proj_in.weight", prefix + ".proj_in.weight"),
            ("proj_in.bias", prefix + ".proj_in.bias"),
        ],
        feeds=("x",), meta={"channels": channels},
    )
    items.append(_TopoItem(
        spec=p_in, bindings={"x": "x"}, out_slot="tokens", save_residual=True))

    for g in range(0, depth, 2):
        cnt = min(2, depth - g)
        pairs = []
        for j in range(cnt):
            src = f"{prefix}.transformer_blocks.{g + j}."
            for k in TRANSFORMER_BLOCK_KEYS:
                pairs.append((f"blocks.{j}.{k}", src + k))
        spec = _ChunkSpec(
            name=f"{prefix}.layers_{g}_{g + cnt}", kind="layers",
            pairs=pairs, feeds=("x", "context"),
            meta={"channels": channels, "layer_start": g, "depth_chunk": cnt},
        )
        items.append(_TopoItem(
            spec=spec, bindings={"x": "tokens", "context": "context"},
            out_slot="tokens"))

    p_out = _ChunkSpec(
        name=prefix + ".proj_out", kind="proj_out",
        pairs=[
            ("proj_out.weight", prefix + ".proj_out.weight"),
            ("proj_out.bias", prefix + ".proj_out.bias"),
        ],
        feeds=("tokens", "residual"), meta={"channels": channels},
    )
    items.append(_TopoItem(
        spec=p_out, bindings={"tokens": "tokens", "residual": "residual"},
        out_slot="x", push_skip=push_skip_final))
    return items


def build_sdxl_topology() -> list[_TopoItem]:
    """按真实 SDXL UNet 执行顺序返回 80 个分块拓扑项（与形状无关）。"""
    items: list[_TopoItem] = []

    items.append(_TopoItem(
        spec=_ChunkSpec(
            name="input_blocks.0.conv_in", kind="conv_in",
            pairs=[
                ("conv.weight", "input_blocks.0.0.weight"),
                ("conv.bias", "input_blocks.0.0.bias"),
            ], feeds=("x",), meta={"out_ch": 320},
        ),
        bindings={"x": "x"}, out_slot="x", push_skip=True))

    for blk in (1, 2):
        items.append(_res_item(
            f"input_blocks.{blk}.res", f"input_blocks.{blk}.0.",
            320, 320, push_skip=True))

    items.append(_TopoItem(
        spec=_ChunkSpec(
            name="input_blocks.3.down", kind="down",
            pairs=[
                ("op.weight", "input_blocks.3.0.op.weight"),
                ("op.bias", "input_blocks.3.0.op.bias"),
            ], feeds=("x",), meta={"channels": 320},
        ),
        bindings={"x": "x"}, out_slot="x", push_skip=True))

    for blk, in_ch, out_ch, depth, ch in (
        (4, 320, 640, 2, 640),
        (5, 640, 640, 2, 640),
    ):
        items.append(_res_item(
            f"input_blocks.{blk}.res", f"input_blocks.{blk}.0.",
            in_ch, out_ch))
        items.extend(_transformer_items(
            f"input_blocks.{blk}.1", ch, depth, push_skip_final=True))

    items.append(_TopoItem(
        spec=_ChunkSpec(
            name="input_blocks.6.down", kind="down",
            pairs=[
                ("op.weight", "input_blocks.6.0.op.weight"),
                ("op.bias", "input_blocks.6.0.op.bias"),
            ], feeds=("x",), meta={"channels": 640},
        ),
        bindings={"x": "x"}, out_slot="x", push_skip=True))

    for blk, in_ch, out_ch, depth, ch in (
        (7, 640, 1280, 10, 1280),
        (8, 1280, 1280, 10, 1280),
    ):
        items.append(_res_item(
            f"input_blocks.{blk}.res", f"input_blocks.{blk}.0.",
            in_ch, out_ch))
        items.extend(_transformer_items(
            f"input_blocks.{blk}.1", ch, depth, push_skip_final=True))

    items.append(_res_item(
        "middle_block.0.res", "middle_block.0.", 1280, 1280))
    items.extend(_transformer_items("middle_block.1", 1280, 10))
    items.append(_res_item(
        "middle_block.2.res", "middle_block.2.", 1280, 1280))

    out_specs = [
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
    for blk, in_ch, out_ch, has_tr, depth, ch, upsample in out_specs:
        items.append(_res_item(
            f"output_blocks.{blk}.res", f"output_blocks.{blk}.0.",
            in_ch, out_ch, concat_skip=True))
        if has_tr:
            items.extend(_transformer_items(
                f"output_blocks.{blk}.1", ch, depth))
        if upsample:
            pref = f"output_blocks.{blk}.2"
            items.append(_TopoItem(
                spec=_ChunkSpec(
                    name=f"output_blocks.{blk}.upsample", kind="up",
                    pairs=[
                        ("conv.weight", pref + ".conv.weight"),
                        ("conv.bias", pref + ".conv.bias"),
                    ], feeds=("x",), meta={"channels": out_ch},
                ),
                bindings={"x": "x"}, out_slot="x"))

    items.append(_TopoItem(
        spec=_ChunkSpec(
            name="out.norm_silu_conv", kind="out",
            pairs=[
                ("norm.weight", "out.0.weight"),
                ("norm.bias", "out.0.bias"),
                ("conv.weight", "out.2.weight"),
                ("conv.bias", "out.2.bias"),
            ], feeds=("x",), meta={"out_ch": 4},
        ),
        bindings={"x": "x"}, out_slot="x"))
    return items


def _make_module(spec: _ChunkSpec, local: dict[str, Any],
                 attn_chunk_tokens: int = 1024):
    """用给定本地权重 dict（local_name -> torch f32 Tensor）构建分块模块。

    ``attn_chunk_tokens``：SpatialTransformer 自注意力/交叉注意力的 query token
    分块阈值（0 = 关闭；仅在 query 与 key/value token 数都大于阈值时按连续 query
    切片分块，softmax 仍覆盖完整 K/V；短 context 的交叉注意力不拆块以免增加图节点）。
    """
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

    kind = spec.kind

    if kind == "conv_in":
        class ConvIn(WeightModule):
            def forward(self, x):
                return F.conv2d(x, self._p("conv.weight"),
                                self._p("conv.bias"), padding=1)
        return ConvIn(local).eval()

    if kind == "out":
        class OutConv(WeightModule):
            def forward(self, x):
                h = F.group_norm(x, GROUPS, self._p("norm.weight"),
                                 self._p("norm.bias"), EPS_GN_RES)
                h = F.silu(h)
                return F.conv2d(h, self._p("conv.weight"),
                                self._p("conv.bias"), padding=1)
        return OutConv(local).eval()

    if kind in ("res", "rescat"):
        class ResBlock(WeightModule):
            def _resnet(self, x, temb):
                p = "rb."
                h = F.group_norm(x, GROUPS, self._p(p + "in_layers.0.weight"),
                                 self._p(p + "in_layers.0.bias"), EPS_GN_RES)
                h = F.silu(h)
                h = F.conv2d(h, self._p(p + "in_layers.2.weight"),
                             self._p(p + "in_layers.2.bias"), padding=1)
                t = F.silu(temb)
                t = F.linear(t, self._p(p + "emb_layers.1.weight"),
                             self._p(p + "emb_layers.1.bias"))
                h = h + t[:, :, None, None]
                h = F.group_norm(h, GROUPS, self._p(p + "out_layers.0.weight"),
                                 self._p(p + "out_layers.0.bias"), EPS_GN_RES)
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

        cls = ResBlockCat if kind == "rescat" else ResBlock
        return cls(local).eval()

    if kind == "down":
        class Down(WeightModule):
            def forward(self, x):
                return F.conv2d(x, self._p("op.weight"), self._p("op.bias"),
                                stride=2, padding=1)
        return Down(local).eval()

    if kind == "up":
        class Up(WeightModule):
            def forward(self, x):
                h = F.interpolate(x, scale_factor=2, mode="nearest")
                return F.conv2d(h, self._p("conv.weight"),
                                self._p("conv.bias"), padding=1)
        return Up(local).eval()

    if kind == "proj_in":
        class ProjIn(WeightModule):
            def forward(self, x):
                h = F.group_norm(x, GROUPS, self._p("norm.weight"),
                                 self._p("norm.bias"), EPS_GN_TF)
                h = h.permute(0, 2, 3, 1)
                h = F.linear(h, self._p("proj_in.weight"),
                             self._p("proj_in.bias"))
                b, hh, ww, c = (int(s) for s in h.shape)
                return h.reshape(b, hh * ww, c)
        return ProjIn(local).eval()

    if kind == "proj_out":
        class ProjOut(WeightModule):
            def forward(self, tokens, residual):
                b, _n, c = (int(s) for s in tokens.shape)
                hh, ww = int(residual.shape[2]), int(residual.shape[3])
                h = F.linear(tokens, self._p("proj_out.weight"),
                             self._p("proj_out.bias"))
                h = h.reshape(b, hh, ww, c).permute(0, 3, 1, 2)
                return h + residual
        return ProjOut(local).eval()

    if kind == "layers":
        channels = int(spec.meta["channels"])
        depth_chunk = int(spec.meta["depth_chunk"])
        heads = channels // 64
        head_dim = 64

        class Layers(WeightModule):
            def _ln(self, x, p):
                return F.layer_norm(x, (channels,), self._p(p + ".weight"),
                                    self._p(p + ".bias"), EPS_LN)

            def _attn(self, x, p, norm_p, context=None):
                h = self._ln(x, norm_p)
                q = F.linear(h, self._p(p + ".to_q.weight"),
                             self._b(p + ".to_q.bias"))
                src = h if context is None else context
                k = F.linear(src, self._p(p + ".to_k.weight"),
                             self._b(p + ".to_k.bias"))
                v = F.linear(src, self._p(p + ".to_v.weight"),
                             self._b(p + ".to_v.bias"))
                b, n, _ = (int(s) for s in q.shape)
                m = int(k.shape[1])
                q = q.reshape(b, n, heads, head_dim).permute(0, 2, 1, 3)
                k = k.reshape(b, m, heads, head_dim).permute(0, 2, 1, 3)
                v = v.reshape(b, m, heads, head_dim).permute(0, 2, 1, 3)

                def _attend(q_part):
                    qn = int(q_part.shape[2])
                    scores = torch.matmul(q_part, k.transpose(-1, -2)) * (64.0 ** -0.5)
                    probs = torch.softmax(scores, dim=-1)
                    part = torch.matmul(probs, v)
                    return part.permute(0, 2, 1, 3).reshape(b, qn, channels)

                chunk = int(attn_chunk_tokens)
                # Z9-2：仅长 query×长 K/V 才切 query；交叉注意力 context 很短
                # （SDXL 为 77）时整块计算更省图节点与调度，且不影响任意形状/数值。
                if chunk > 0 and n > chunk and m > chunk:
                    outs = []
                    for start in range(0, n, chunk):
                        end = min(n, start + chunk)
                        outs.append(_attend(q[:, :, start:end, :]))
                    out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)
                else:
                    out = _attend(q)
                return F.linear(out, self._p(p + ".to_out.0.weight"),
                                self._b(p + ".to_out.0.bias"))

            def _ff(self, x, p, norm_p):
                h = self._ln(x, norm_p)
                proj = F.linear(h, self._p(p + ".net.0.proj.weight"),
                                self._p(p + ".net.0.proj.bias"))
                val, gate = proj.chunk(2, dim=-1)
                h = val * F.gelu(gate)
                return F.linear(h, self._p(p + ".net.2.weight"),
                                self._p(p + ".net.2.bias"))

            def forward(self, x, context):
                for j in range(depth_chunk):
                    p = f"blocks.{j}."
                    x = x + self._attn(x, p + "attn1", p + "norm1", None)
                    x = x + self._attn(x, p + "attn2", p + "norm2", context)
                    x = x + self._ff(x, p + "ff", p + "norm3")
                return x

        return Layers(local).eval()

    raise ValueError(f"未知分块类型: {kind}")


def _trim_working_set() -> None:
    """Windows 下回收已释放页的 working set，避免构建期 RSS 虚高触发换页。"""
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


def _prune_dead_f32_cache(zr) -> None:
    """清掉 runtime._weight_f32_cache 里已失效键的残留 f32 副本。

    Z5 的 ``_weight_f32_cached`` 只在缓存条目达到 4096 时才清理死弱引用；
    建第二套形状图时被换下的导出权重会留下整份 f32 副本，长期占内存，这里主动清。
    """
    cache = getattr(zr, "_weight_f32_cache", None)
    if not cache:
        return
    dead = [k for k, v in cache.items() if v[0]() is None]
    for k in dead:
        cache.pop(k, None)


@dataclass
class _PlanStep:
    chunk: _ChunkSpec
    cg: Any
    cg_inputs: tuple[str, ...]
    source_names: tuple[str, ...]
    out_slot: str
    save_residual: bool
    push_skip: bool
    exported_to_local: tuple[tuple[str, str], ...]
    local_to_rel: tuple[tuple[str, str], ...]
    out_name: str
    input_shapes: list[list[int]]
    output_shape: list[int]
    export_s: float
    bind_s: float
    prewarm: dict | None
    f16_exported: tuple[tuple[str, str], ...] = ()
    f16_locals: frozenset = frozenset()


@dataclass
class _ShapePlan:
    key: tuple[int, int, int]
    steps: list[_PlanStep]
    build_s: float
    export_s: float
    bind_s: float
    built_at: float


class ZeroSDXLUNet:
    """SDXL UNet 零编译运行时（任意 latent 尺寸 + 计划缓存 + 权重重绑）。

    参数：
    - ``ckpt_path``：SDXL safetensors checkpoint；
    - ``loras``：可选 ``[(path, strength), ...]``，合并口径与 legacy 共享池一致；
    - ``weight_mode``：``"f16"``（默认，常驻 checkpoint f16 约 5.1GB，逐块转 f32
      流式运行，内存优先）、``"f32"``（常驻 f32 + 重排缓存约 12GB，吞吐优先）
      或 ``"bf16"``（软件模拟 BF16：权重先按 bf16 语义舍入再以 f16 常驻/执行，
      NPU 仍走 f16 通道；f16 尾数更宽，只有低于 f16 规格化下界的小权重变非规格化）；
    - ``kernel_dir``：零编译预编译内核目录（默认 ``artifacts/zero_kernels``）；
    - ``max_plans``：按形状缓存的图集合上限（LRU，默认 2）；
    - ``attn_chunk_tokens``：SpatialTransformer query 分块阈值（默认 1024，0 关闭）；
    - ``runtime``：可选已初始化的 ``npux.zero.Runtime``（插件 prestartup 在触碰
      torch.xpu 之前先行创建并共享，确保 NPU 驱动先于 GPU 枚举加载）；
    - ``log``：可选日志回调 ``log(str)``。
    """

    def __init__(self, ckpt_path: str | None = None, *, loras=None,
                 weight_mode: str = "f16", kernel_dir: str | None = None,
                 max_plans: int = 2, prefetch: bool = True,
                 attn_chunk_tokens: int = 1024,
                 bf16_activation_rounding: bool | None = None,
                 runtime=None,
                 log: Callable[[str], None] | None = None):
        if weight_mode not in ("f32", "f16", "bf16"):
            raise ValueError(f"weight_mode 只能是 f32、f16 或 bf16: {weight_mode!r}")
        if int(attn_chunk_tokens) < 0:
            raise ValueError(f"attn_chunk_tokens 不能为负: {attn_chunk_tokens}")
        self.log = log or (lambda _m: None)
        self.ckpt_path = ckpt_path or self._pick_ckpt()
        if not os.path.isfile(self.ckpt_path):
            raise FileNotFoundError(self.ckpt_path)
        self.kernel_dir = kernel_dir or DEFAULT_KERNEL_DIR
        self.weight_mode = weight_mode
        # bf16 模式默认开启逐算子 BF16 激活舍入（FP16 存储 + f32 承载 BF16 语义）；
        # 传 False 可只保留权重 BF16 舍入做快路径 A/B。
        self.bf16_activation_rounding = (
            (weight_mode == "bf16") if bf16_activation_rounding is None
            else bool(bf16_activation_rounding))
        self.max_plans = max(1, int(max_plans))
        self.prefetch = bool(prefetch)
        # 实验开关：bf16→f32 逐块权重转换结果常驻（跨 forward 复用，避免每步重转）。
        # 默认关闭；开启后常驻 f16 之外再驻留约 10GB f32 预排版权重。
        self.persist_f32_weights = False
        self._persist_f32_locals: dict[int, dict[str, np.ndarray]] = {}
        # Z41-5：f16 线性/超核常驻权重直算（默认开启；NPUX_ZERO_F16=0 回退 f32 流式）。
        self.f16_linear_weights = os.environ.get("NPUX_ZERO_F16", "1") != "0"
        self._f16_direct_weights = 0
        self.attn_chunk_tokens = int(attn_chunk_tokens)
        self.loras_spec = list(loras or [])

        self._topo = build_sdxl_topology()
        if len(self._topo) != 80:
            raise RuntimeError(f"SDXL 分块数异常: {len(self._topo)}")

        self._weights_f16: dict[str, np.ndarray] | None = None  # rel -> f16 ndarray（Z7 预排版）
        self._weights_f32: dict[str, np.ndarray] | None = None  # local -> f32 ndarray
        # Z7：f16 常驻权重的一次性布局预排版记录
        self._f16_layouts: dict[str, str] = {}       # rel -> linear_f / conv_ohwi_*
        # rel -> (连续 f16 底层数组, 逻辑 shape, 逻辑 strides)
        self._f16_view_meta: dict[str, tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]] = {}
        # BF16 动态范围兜底：超出 FP16 可表示范围的张量保留 f32（仍为 BF16 舍入值）。
        self._bf16_f32_fallback: set[str] = set()
        self._loras = None
        self._placeholder = np.zeros(0, dtype=np.float32)
        # Z18：流式 f16→f32 双缓冲复用区（懒分配，close 释放）。
        self._f32_arena_slots = (_F32ArenaSlot(), _F32ArenaSlot())
        self._lock = threading.RLock()
        self._plans: "OrderedDict[tuple[int, int, int], _ShapePlan]" = OrderedDict()
        # Z33：hybrid 前缀模式只构建/缓存实际会执行的前缀分块计划，
        # 避免首步冷启动把 GPU 接手的后 76 块（80 块中）也导出建图。
        self._prefix_plans: "OrderedDict[tuple, _ShapePlan]" = OrderedDict()

        self._stats = {
            "plans_built": 0,
            "chunks_built": 0,
            "plan_cache_hits": 0,
            "forward_calls": 0,
            "last_forward_s": 0.0,
            "prefix_calls": 0,
            "prefix_plans_built": 0,
            "last_prefix_s": 0.0,
            "total_prefix_s": 0.0,
            "last_build_s": 0.0,
            "total_build_s": 0.0,
            "total_forward_s": 0.0,
            "weight_mode": weight_mode,
            "max_plans": self.max_plans,
            "prelayout_linear": 0,
            "prelayout_conv": 0,
            "prelayout_bytes": 0,
            "prelayout_s": 0.0,
            "prelayout_conflicts": [],
            "attn_chunk_tokens": self.attn_chunk_tokens,
            "bf16_activation_rounding": self.bf16_activation_rounding,
        }

        from safetensors import safe_open
        from npux.zero_runtime import ZeroCompileBackend

        with safe_open(self.ckpt_path, framework="pt", device="cpu") as f:
            all_keys = list(f.keys())
        stems = [k[len(PREFIX):-len(".weight")] for k in all_keys
                 if k.startswith(PREFIX) and k.endswith(".weight")]
        if self.loras_spec:
            from npux.diffusion.lora import LoraSet
            self._loras = LoraSet(self.loras_spec, stems)
            self.log(f"ZeroSDXLUNet LoRA 命中权重 {len(self._loras)} 个: "
                     f"{[(os.path.basename(p), s) for p, s in self.loras_spec]}")
        if self.weight_mode == "f32":
            self._weights_f32 = {}
        else:
            self._weights_f16 = {}

        self._backend = ZeroCompileBackend(kernel_dir=self.kernel_dir, runtime=runtime)
        if not self._backend.available():
            err = getattr(self._backend, "_err", "unavailable")
            raise RuntimeError(f"零编译内核库不可用: {err}")
        self._zr = self._backend.get_runtime()

    # ------------------------------------------------------------------ 基础
    @staticmethod
    def _pick_ckpt() -> str:
        for p in DEFAULT_CKPT_CANDIDATES:
            if os.path.isfile(p):
                return p
        raise FileNotFoundError("找不到 SDXL checkpoint，请显式传入 ckpt_path")

    def _ensure_lock(self):
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._lock = lock
        return lock

    @staticmethod
    def _bf16_round_f16_torch(merged):
        """对 f32 torch 张量原地按 BF16 RNE 语义舍入，再决定 f16 / f32 承载。

        原地位运算（``merged`` 被改写为 BF16 舍入后的 f32 值）避免旧实现
        为每个权重分配 bf16/abs/mask/非零子数组等多份整张量临时内存；
        数值语义与 ``f32→bf16→f32`` 后做范围检查完全一致。
        """
        import torch
        if not merged.is_contiguous():
            merged = merged.contiguous()
        u = merged.view(torch.int32)
        n = int(u.numel())
        if n:
            mag = u & 0x7FFFFFFF
            max_mag = int(mag.max().item())
            if max_mag >= 0x7F800000:
                del mag
                return merged, True
            mag.masked_fill_(mag == 0, 0x7FFFFFFF)
            min_mag = int(mag.min().item())
            del mag
        else:
            max_mag = 0
            min_mag = 0x7FFFFFFF
        lsb = (u >> 16) & 1
        u.add_(0x7FFF).add_(lsb).bitwise_and_(0xFFFF0000)
        del lsb
        max_abs = float(np.array([max_mag], dtype=np.uint32).view(np.float32)[0])
        min_nz = (float(np.array([min_mag], dtype=np.uint32).view(np.float32)[0])
                  if min_mag != 0x7FFFFFFF else 0.0)
        fallback = max_abs > 65504.0 or (0.0 < min_nz < 2.0 ** -24)
        if fallback:
            return merged, True
        return merged.to(torch.float16), False

    def _weight_f16(self, rel_key: str, f) -> np.ndarray:
        """读 checkpoint 一个键（f16 ndarray），按 legacy 口径合并 LoRA 并转置 3×3 卷积核。

        运行时内部在「H/W 互换」的转置空间执行（与 legacy transpose=True 同口径），
        因此 3×3 卷积核的空间两维也必须在合并 LoRA 后转置；1×1 卷积核不变。
        """
        import torch
        full = PREFIX + rel_key
        base = f.get_tensor(full)
        mode = getattr(self, "weight_mode", "f16")
        if mode == "bf16":
            # 软件模拟 BF16：先得到合并后的权值，再舍入到 bf16 语义（尾数 7 位）。
            # 绝大多数权重可无损落入 f16 常驻；仅当数值超出 FP16 动态范围
            # （|x|>65504 或 0<|x|<2^-24 会被 f16 溢出/清零）时保留 f32 承载
            # （数值仍是 BF16 舍入值），以保留 BF16 8 位指数的完整动态范围。
            merged = base.float()
            if (self._loras is not None and rel_key.endswith(".weight")
                    and self._loras.has(rel_key[:-len(".weight")])):
                delta = self._loras.delta(
                    rel_key[:-len(".weight")], tuple(int(v) for v in base.shape),
                    mode="comfy")
                if delta is not None:
                    # 原地累加，避免再分配一份整张量 f32。
                    merged.add_(delta)
            arr, fallback = self._bf16_round_f16_torch(merged)
            if fallback:
                fb = getattr(self, "_bf16_f32_fallback", None)
                if fb is not None:
                    fb.add(rel_key)
            if arr.ndim == 4 and tuple(int(v) for v in arr.shape[2:]) == (3, 3):
                arr = arr.permute(0, 1, 3, 2).contiguous()
            elif not arr.is_contiguous():
                arr = arr.contiguous()
            return arr.numpy()
        elif (self._loras is not None and rel_key.endswith(".weight")
                and self._loras.has(rel_key[:-len(".weight")])):
            delta = self._loras.delta(
                rel_key[:-len(".weight")], tuple(int(v) for v in base.shape),
                mode="comfy")
            arr = (base.float() + delta).to(torch.float16)
        else:
            arr = base.to(torch.float16)
        if arr.ndim == 4 and tuple(int(v) for v in arr.shape[2:]) == (3, 3):
            arr = arr.permute(0, 1, 3, 2).contiguous()
        elif not arr.is_contiguous():
            arr = arr.contiguous()
        return arr.numpy()

    def _load_f16_all(self, items=None):
        """f16/bf16 模式：按需读权重，按 checkpoint 相对键缓存到 ``_weights_f16``。

        ``items`` 缺省为全部 topo 块；Z33 前缀模式只传前缀块，冷启动只读
        实际会用到的少量权重（input_blocks.3 前缀仅 24 个张量，约占全模型
        权重 0.2%），后续若需完整前向再次调用会自动补齐缺失张量。LoRA 在
        每个张量首次载入时合并，全部 topo 权重齐备后才释放 LoRA 集。
        """
        assert self._weights_f16 is not None
        from safetensors import safe_open
        items = self._topo if items is None else items
        t0 = time.perf_counter()
        before = len(self._weights_f16)
        with safe_open(self.ckpt_path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for item in items:
                for _local, rel in item.spec.pairs:
                    full = PREFIX + rel
                    if full not in keys:
                        raise KeyError(f"checkpoint 缺少 {full}")
                    if rel not in self._weights_f16:
                        self._weights_f16[rel] = self._weight_f16(rel, f)
        all_rels = {rel for item in self._topo for _local, rel in item.spec.pairs}
        if all_rels.issubset(self._weights_f16):
            # LoRA 已全部合并进常驻权重；释放 mmap 句柄，避免 LoRA 文件映射在
            # 稳态阶段继续占系统文件缓存/地址空间。
            self._loras = None
        self.log(f"ZeroSDXLUNet 载入权重 f16 完成: "
                 f"{len(self._weights_f16)} 个张量（本次新增 {len(self._weights_f16) - before}），"
                 f"{time.perf_counter() - t0:.2f}s")

    def _local_weights_for_build(self, spec: _ChunkSpec, f=None,
                                for_export: bool = False):
        """给模块构建器提供本块 f32 torch Tensor 字典；f32 首次建图时按需读盘。

        ``for_export=True``：torch.export 只读取参数的 shape/dtype，图结构不依赖
        权重数值（真实权重导出后都会替换为运行期权重/占位符）；f16 模式直接构造
        同形状 f32 零张量，跳过逐张量 f16->f32 转换/连续化/拷贝（Z9-5）。
        """
        import torch
        rel_of = {local: rel for local, rel in spec.pairs}
        if self.weight_mode == "f32" and self._weights_f32 is not None:
            have_all = all(rel in self._weights_f32 for rel in rel_of.values())
            if have_all:
                return {local: torch.from_numpy(self._weights_f32[rel_of[local]])
                        for local in spec.local_names}
            if f is None:
                from safetensors import safe_open
                with safe_open(self.ckpt_path, framework="pt", device="cpu") as fh:
                    return self._local_weights_for_build(spec, fh)
            out = {}
            for local, rel in spec.pairs:
                if rel in self._weights_f32:
                    out[local] = torch.from_numpy(self._weights_f32[rel])
                else:
                    t16 = self._weight_f16(rel, f)
                    out[local] = torch.from_numpy(
                        np.ascontiguousarray(t16)).float().clone()
            return out
        # f16 模式：从常驻 f16 视图/原数组转临时 f32（逻辑值正确，建图/参考路径）
        if self._weights_f16 is not None and all(
                rel in self._weights_f16 for rel in rel_of.values()):
            if for_export:
                return {
                    local: torch.zeros(
                        tuple(int(v) for v in self._weights_f16[rel_of[local]].shape),
                        dtype=torch.float32)
                    for local in spec.local_names
                }
            return {local: torch.from_numpy(
                        np.ascontiguousarray(self._weights_f16[rel_of[local]])
                    ).float().clone()
                    for local in spec.local_names}
        # 兜底：直接从 checkpoint 读
        if f is None:
            from safetensors import safe_open
            with safe_open(self.ckpt_path, framework="pt", device="cpu") as fh:
                return self._local_weights_for_build(spec, fh)
        return {local: torch.from_numpy(
                    np.ascontiguousarray(self._weight_f16(rel, f))
                ).float().clone()
                for local, rel in spec.pairs}

    # ------------------------------------------------------------------ 建图
    def _simulate_shape(self, item: _TopoItem, cur_shape: tuple[int, ...],
                        skips_shapes: list[tuple[int, ...]],
                        residual_shape: tuple[int, ...] | None):
        """返回 (arg_shapes, out_shape, new_residual_shape)。"""
        kind = item.spec.kind
        if kind == "conv_in":
            arg_shapes = {"x": cur_shape}
            out = (1, int(item.spec.meta["out_ch"]), cur_shape[2], cur_shape[3])
        elif kind == "out":
            arg_shapes = {"x": cur_shape}
            out = (1, int(item.spec.meta["out_ch"]), cur_shape[2], cur_shape[3])
        elif kind == "res":
            arg_shapes = {"h": cur_shape, "temb": (1, 1280)}
            out = (1, int(item.spec.meta["out_ch"]), cur_shape[2], cur_shape[3])
        elif kind == "rescat":
            if not skips_shapes:
                raise RuntimeError(f"skip 栈下溢: {item.spec.name}")
            skip_shape = skips_shapes.pop()
            arg_shapes = {"h": cur_shape, "skip": skip_shape, "temb": (1, 1280)}
            out = (1, int(item.spec.meta["out_ch"]), cur_shape[2], cur_shape[3])
        elif kind == "down":
            arg_shapes = {"x": cur_shape}
            out = (1, int(item.spec.meta["channels"]),
                   cur_shape[2] // 2, cur_shape[3] // 2)
        elif kind == "up":
            arg_shapes = {"x": cur_shape}
            out = (1, int(item.spec.meta["channels"]),
                   cur_shape[2] * 2, cur_shape[3] * 2)
        elif kind == "proj_in":
            arg_shapes = {"x": cur_shape}
            out = (1, cur_shape[2] * cur_shape[3], int(item.spec.meta["channels"]))
        elif kind == "layers":
            arg_shapes = {"x": cur_shape, "context": self._ctx_shape}
            out = cur_shape
        elif kind == "proj_out":
            if residual_shape is None:
                raise RuntimeError("proj_out 缺少 residual")
            arg_shapes = {"tokens": cur_shape, "residual": residual_shape}
            out = residual_shape
        else:
            raise ValueError(kind)
        new_residual = cur_shape if kind == "proj_in" else residual_shape
        return arg_shapes, out, new_residual

    def _compile_step(self, item: _TopoItem, arg_shapes: dict[str, tuple[int, ...]],
                      out_shape: tuple[int, ...], f=None) -> _PlanStep:
        import torch
        from npux.frontend.torch_export import TorchExportRunner

        spec = item.spec
        local_t = self._local_weights_for_build(spec, f, for_export=True)
        mod = _make_module(spec, local_t,
                           attn_chunk_tokens=self.attn_chunk_tokens)
        feed_shapes = [tuple(int(v) for v in arg_shapes[name])
                       for name in spec.feeds]
        dummy = tuple(torch.zeros(s, dtype=torch.float32) for s in feed_shapes)

        t_exp = time.perf_counter()
        runner = TorchExportRunner.from_module(
            mod, dummy, zero_compile=True, strict=False, bucketing=False,
            backend=self._backend, owns_backend=False,
        )
        export_s = time.perf_counter() - t_exp
        if runner.degraded:
            raise RuntimeError(
                f"{spec.name} TorchExportRunner degraded: {runner.degrade_reason}")
        t_bind = time.perf_counter()
        runner.compile(allow_compile=False)
        bind_s = time.perf_counter() - t_bind
        if not runner.compiled:
            raise RuntimeError(f"{spec.name} 零编译未产出图")
        cg = next(iter(runner.compiled.values()))

        # 图输入名与模块 forward 参数名一致；输出必须单张量
        cg_inputs = tuple(cg.inputs)
        if set(cg_inputs) != set(spec.feeds) or len(cg_inputs) != len(spec.feeds):
            raise RuntimeError(
                f"{spec.name} 图输入名不匹配: cg={cg_inputs} feeds={spec.feeds}")

        # torch.export/IR 可能把若干中间节点也列进 graph.outputs（如 attention 的
        # linear 输出），模块真正的返回值由 export 的 output 节点指明；按名字取。
        out_node = next((n for n in runner.ep.graph.nodes if n.op == "output"), None)
        cand = None
        if out_node is not None:
            raw_out = out_node.args[0] if len(out_node.args) == 1 else out_node.args
            if isinstance(raw_out, (tuple, list)) and len(raw_out) == 1:
                raw_out = raw_out[0]
            if isinstance(raw_out, tuple) and len(raw_out) == 1:
                raw_out = raw_out[0]
            cand = getattr(raw_out, "name", None)
        if cand in cg.outputs:
            out_name = cand
        elif len(cg.outputs) == 1:
            out_name = cg.outputs[0]
        else:
            raise RuntimeError(
                f"{spec.name} 无法定位真实输出: export_out={cand} cg={cg.outputs}")
        if int((cg.meta or {}).get("compile_calls", 0) or 0) != 0:
            raise RuntimeError(f"{spec.name} compile_calls 非 0: {cg.meta}")

        gweights = cg.graph.weights
        exp_names = spec.exported_names
        missing = [e for e in exp_names if e not in gweights]
        if missing:
            raise RuntimeError(
                f"{spec.name} 导出权重缺少:\n"
                f"  缺少 {missing}\n  实际 {tuple(gweights.keys())}")
        # 导出器可能在图里放少量非参数的常量权重（如 add__c0_bcs 广播常量），
        # 这些常量属于图本身：f32 模式原样保留，f16 流式模式也不替换。
        extra_weights = tuple(k for k in gweights.keys() if k not in set(exp_names))
        exp_to_local = {exp: local for exp, local in
                        zip(exp_names, spec.local_names)}
        local_to_rel = dict(spec.pairs)
        # Z41-5：识别可直接以 f16 常驻权重运行且只被 Gemm/MatMul 消费的 2D 权重。
        f16_bind: list[tuple[str, str]] = []
        f16_locals: set[str] = set()
        if (self.weight_mode != "f32" and self.f16_linear_weights
                and self._weights_f16 is not None):
            consumers: dict[str, set[str]] = {}
            for _op in cg.graph.ops:
                for _nm in getattr(_op, "inputs", ()) or ():
                    consumers.setdefault(_nm, set()).add(
                        getattr(_op, "type", ""))
            _fb = getattr(self, "_bf16_f32_fallback", set())
            for exp, local in exp_to_local.items():
                rel = local_to_rel[local]
                if rel in _fb:
                    continue
                arr = self._weights_f16.get(rel)
                if (not isinstance(arr, np.ndarray)
                        or arr.dtype != np.float16):
                    continue
                try:
                    sh = tuple(int(v) for v in cg.graph.shape_of(exp))
                except Exception:  # noqa: BLE001
                    continue
                if len(sh) != 2 or sh != tuple(int(v) for v in arr.shape):
                    cs = consumers.get(exp)
                    # Z41-6：4D Conv 权重也直接绑定 f16（OIHW C 连续），
                    # 命中原生 f16 tiled Conv 时零转换；未命中路径仍可自行回退。
                    if (len(sh) == 4 and sh == tuple(int(v) for v in arr.shape)
                            and cs and all(t == "Conv" for t in cs)):
                        f16_bind.append((exp, rel))
                        f16_locals.add(local)
                    continue
                cs = consumers.get(exp)
                if cs and all(t in ("Gemm", "MatMul") for t in cs):
                    f16_bind.append((exp, rel))
                    f16_locals.add(local)
        if f16_bind:
            cg.graph._zero_keep_f16_weights = {e for e, _ in f16_bind}
        if self.weight_mode == "f32":
            assert self._weights_f32 is not None
            for exp, local in exp_to_local.items():
                rel = local_to_rel[local]
                if rel in self._weights_f32:
                    gweights[exp] = self._weights_f32[rel]
                else:
                    arr = np.asarray(gweights[exp], dtype=np.float32)
                    if not arr.flags["C_CONTIGUOUS"]:
                        arr = np.ascontiguousarray(arr)
                    gweights[exp] = arr
                    self._weights_f32[rel] = arr
        else:
            for exp in exp_to_local:
                gweights[exp] = self._placeholder

        source_names = tuple(item.bindings[name] for name in cg_inputs)
        prewarm = (cg.meta or {}).get("prewarm")
        step = _PlanStep(
            chunk=spec, cg=cg, cg_inputs=cg_inputs, source_names=source_names,
            out_slot=item.out_slot, save_residual=item.save_residual,
            push_skip=item.push_skip,
            exported_to_local=tuple(exp_to_local.items()),
            local_to_rel=tuple(spec.pairs),
            out_name=out_name,
            input_shapes=[list(s) for s in feed_shapes],
            output_shape=list(out_shape),
            export_s=round(export_s, 4), bind_s=round(bind_s, 4),
            prewarm=dict(prewarm) if isinstance(prewarm, dict) else None,
            f16_exported=tuple(f16_bind),
            f16_locals=frozenset(f16_locals),
        )
        # 释放 module/runner；图只保留 ZeroCompiledGraph / IR graph
        try:
            runner.close()   # ZeroCompiledGraph.close 为空操作，不影响已取出的 cg
        except Exception:
            pass
        del runner, mod, local_t, dummy
        if self.weight_mode == "f32":
            _prune_dead_f32_cache(self._zr)
        return step

    def _build_plan(self, key: tuple[int, int, int],
                    stop_index: int | None = None) -> _ShapePlan:
        """构建形状计划；``stop_index`` 给定时只构建到该分块（含）的前缀计划。

        Z33：hybrid 前缀模式只执行到 GPU 接手边界，没必要把后续分块也做
        torch.export/零编译绑定。前缀计划与完整计划共用同一套模拟/编译/
        预排版路径，分块代码、权重布局与数值完全一致，只是截断在边界。
        """
        hp, wp, ctx_len = key
        if stop_index is not None and not 0 <= int(stop_index) < len(self._topo):
            raise ValueError(f"stop_index 越界: {stop_index} / {len(self._topo)}")
        items = self._topo if stop_index is None else self._topo[:int(stop_index) + 1]
        if self.weight_mode in ("f16", "bf16") and self._weights_f16 is not None:
            self._load_f16_all(items)

        from safetensors import safe_open
        t0 = time.perf_counter()
        self._ctx_shape = (1, int(ctx_len), 2048)
        cur_shape = (1, 4, int(hp), int(wp))
        skips_shapes: list[tuple[int, ...]] = []
        residual_shape = None
        steps: list[_PlanStep] = []
        sum_export = 0.0
        sum_bind = 0.0
        log_every = max(1, len(items) // 8)

        fh = safe_open(self.ckpt_path, framework="pt", device="cpu") \
            if self.weight_mode == "f32" else None
        try:
            for idx, item in enumerate(items):
                arg_shapes, out_shape, residual_shape = self._simulate_shape(
                    item, cur_shape, skips_shapes, residual_shape)
                step = self._compile_step(item, arg_shapes, out_shape, fh)
                steps.append(step)
                sum_export += step.export_s
                sum_bind += step.bind_s
                cur_shape = out_shape
                if item.push_skip:
                    skips_shapes.append(out_shape)
                if (idx + 1) % log_every == 0 or idx + 1 == len(items):
                    self.log(
                        f"ZeroSDXLUNet 建图 {idx + 1}/{len(items)} "
                        f"({item.spec.name}) shape={hp}x{wp} ctx={ctx_len} "
                        f"build={time.perf_counter() - t0:.1f}s"
                        + (f" prefix_stop={stop_index}" if stop_index is not None else "")
                    )
                # 避免 FakeTensor/Python 元数据跨块累积：每块回收一次循环引用，每 4 块
                # trim 一次工作集即可（Z10-4：原每块 2 次 gc + 1 次 trim + sleep 占建图近半）；
                # 末尾补一次，保证计划返回前临时元数据已释放。
                if (idx + 1) % 2 == 0 or idx + 1 == len(items):
                    gc.collect()
                if (idx + 1) % 4 == 0 or idx + 1 == len(items):
                    _trim_working_set()
        finally:
            if fh is not None:
                fh.__exit__(None, None, None)
        if stop_index is None:
            if skips_shapes:
                raise RuntimeError(f"建图结束 skip 栈未清空: {len(skips_shapes)}")
            if tuple(cur_shape) != (1, 4, int(hp), int(wp)):
                raise RuntimeError(f"建图输出形状异常: {cur_shape} != {(1, 4, hp, wp)}")
        elif len(steps) != int(stop_index) + 1:
            raise RuntimeError(
                f"前缀建图块数异常: {len(steps)} != {int(stop_index) + 1}")
        build_s = time.perf_counter() - t0
        if self.weight_mode in ("f16", "bf16") and self._weights_f16 is not None:
            self._apply_f16_prelayout(steps)
        self._stats["plans_built"] += 1
        if stop_index is not None:
            self._stats["prefix_plans_built"] += 1
        self._stats["chunks_built"] += len(steps)
        self._stats["last_build_s"] = round(build_s, 4)
        self._stats["total_build_s"] += build_s
        return _ShapePlan(
            key=key, steps=steps, build_s=round(build_s, 4),
            export_s=round(sum_export, 4), bind_s=round(sum_bind, 4),
            built_at=time.time(),
        )

    def _apply_f16_prelayout(self, steps):
        """Z7-1：按当前图 prewarm 需求对 f16 常驻权重做一次性布局预排版。

        - linear transB 权重：预转置成 F 连续视图（逻辑 shape 不变），f32 转换后
          ``swapaxes`` 直接得到 C 连续，运行时 ``_linear_weight_c`` 零拷贝；
        - 走 im2col OHWI 重排的 Conv 权重：底层按 (kH,kW,C,O) 顺序存，用
          ``as_strided`` 暴露原 (O,C,kH,kW) 逻辑视图；f32 转换只转底层连续缓冲
          一次，运行时 ``transpose(2,3,1,0)`` 已是 C 连续，跳过重排。
        预排版替换原 f16 数组（不保留双份），常驻内存不变；布局只与 NumPy 视图
        有关，逻辑数值与参考/后续形状建图完全一致。
        """
        assert self._weights_f16 is not None
        import torch
        t0 = time.perf_counter()
        reqs: dict[str, str] = {}
        for step in steps:
            pre = step.prewarm or {}
            exp_to_local = dict(step.exported_to_local)
            local_to_rel = dict(step.local_to_rel)
            for exp_name in pre.get("linear_names", ()) or ():
                local = exp_to_local.get(exp_name)
                if local is not None and local in local_to_rel:
                    reqs.setdefault(local_to_rel[local], "linear_f")
            for pair in pre.get("conv_names", ()) or ():
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    continue
                local = exp_to_local.get(pair[0])
                if local is None or local not in local_to_rel:
                    continue
                # Z41-6：UNet 4D 卷积走原生 f16 tiled Conv（权重需 OIHW 连续），
                # 不再重排成 OHWI；仅保持 C 连续即可，未命中回退仍可转 f32 重排。
                kind = "conv_oihw_f16"
                reqs.setdefault(local_to_rel[local], kind)

        n_lin = n_conv = n_bytes = 0
        bf16_fb = getattr(self, "_bf16_f32_fallback", set())
        for rel, kind in reqs.items():
            if rel in bf16_fb:
                # 动态范围兜底的 f32 权重无需 f16 预排版，直接走 f32 路径。
                continue
            arr = self._weights_f16.get(rel)
            if arr is None or not isinstance(arr, np.ndarray):
                continue
            cur = self._f16_layouts.get(rel)
            if cur is not None:
                if cur != kind and [rel, cur, kind] not in self._stats["prelayout_conflicts"]:
                    self._stats["prelayout_conflicts"].append([rel, cur, kind])
                continue
            if kind == "linear_f":
                if arr.ndim != 2 or arr.flags["F_CONTIGUOUS"]:
                    continue
                # arr (N,K) C → backing (K,N) C → view (N,K) F；逻辑值相等。
                # 用 torch 的连续转置拷贝（比 numpy 转置拷贝快约 8-12×）。
                backing = torch.from_numpy(
                    np.ascontiguousarray(arr)).transpose(-2, -1).contiguous().numpy()
                view = backing.T
                self._weights_f16[rel] = view
                self._f16_view_meta[rel] = (
                    backing, tuple(int(v) for v in view.shape),
                    tuple(int(v) for v in view.strides),
                )
                self._f16_layouts[rel] = kind
                n_lin += 1
                n_bytes += int(arr.nbytes)
            else:
                if arr.ndim != 4:
                    continue
                if not arr.flags["C_CONTIGUOUS"]:
                    self._weights_f16[rel] = np.ascontiguousarray(arr)
                self._f16_layouts[rel] = kind
                n_conv += 1
                n_bytes += int(arr.nbytes)
        if n_lin or n_conv:
            # 预排版已替换 5GB 级大权重；剩余少量未预排版张量仍可能是
            # safetensors mmap 视图（共享底层映射），会让旧文件页继续留在
            # 工作集（实测约 +2GB RSS）。把它们拷成独立小数组即可释放整个
            # mmap 映射，常驻内存回到 ~5.1GB 权重本身。
            detached = getattr(self, "_f16_detached_small", None)
            if detached is None:
                detached = set()
                self._f16_detached_small = detached
            for rel, arr in list(self._weights_f16.items()):
                if rel in self._f16_layouts or rel in detached:
                    continue
                if isinstance(arr, np.ndarray):
                    self._weights_f16[rel] = np.array(arr, copy=True)
                    detached.add(rel)
        dt = time.perf_counter() - t0
        self._stats["prelayout_linear"] += n_lin
        self._stats["prelayout_conv"] += n_conv
        self._stats["prelayout_bytes"] += n_bytes
        self._stats["prelayout_s"] = round(float(self._stats["prelayout_s"]) + dt, 4)
        if n_lin or n_conv:
            self.log(
                f"ZeroSDXLUNet f16 预排版完成: linear_f={n_lin} conv_ohwi={n_conv} "
                f"{n_bytes / 1e6:.1f}MB in {dt:.2f}s "
                f"(累计 {len(self._f16_layouts)} 个张量)"
            )

    def _f16_weight_f32(self, rel: str, arena: _F32ArenaSlot | None = None) -> np.ndarray:
        """把预排版后的 f16 权重转成本块临时 f32（保持目标布局，单次转换拷贝）。"""
        assert self._weights_f16 is not None
        meta = self._f16_view_meta.get(rel)
        if meta is not None:
            backing, shape, strides = meta
            if arena is not None:
                b32 = arena.alloc(backing.shape, order="C")
                _copy_to_f32_prealloc(b32, backing)
            else:
                # 只做一次连续 f16→f32 转换（无转置/重排），再按原 strides 还原逻辑视图
                b32 = backing.astype(np.float32, order="C", copy=True)
            ratio = int(b32.itemsize) // max(1, int(backing.itemsize))
            return np.lib.stride_tricks.as_strided(
                b32, shape=shape, strides=tuple(int(s) * ratio for s in strides),
            )
        arr = self._weights_f16[rel]
        if arr.dtype == np.float32:
            return arr
        if arena is not None:
            order = "F" if (arr.flags["F_CONTIGUOUS"]
                            and not arr.flags["C_CONTIGUOUS"]) else "C"
            dst = arena.alloc(arr.shape, order=order)
            _copy_to_f32_prealloc(dst, arr)
            return dst
        # order="K"：C 连续保持 C、F 连续保持 F（linear transB 依赖 F 序）
        return arr.astype(np.float32, order="K", copy=True)

    # ------------------------------------------------------------------ 执行
    def _get_plan(self, key: tuple[int, int, int]) -> tuple[_ShapePlan, bool]:
        plan = self._plans.get(key)
        if plan is not None:
            self._plans.move_to_end(key)
            return plan, True
        self.log(f"ZeroSDXLUNet 首次建图 shape={key[0]}x{key[1]} ctx={key[2]} "
                 f"mode={self.weight_mode}")
        plan = self._build_plan(key)
        self._plans[key] = plan
        while len(self._plans) > self.max_plans:
            old_key, old_plan = self._plans.popitem(last=False)
            self.log(f"ZeroSDXLUNet 淘汰形状计划 {old_key} "
                     f"({len(old_plan.steps)} 块)")
        return plan, False

    def _resolve_topo_stop(self, stop_after: str) -> tuple[int, str]:
        """不建图先按 topo 块名解析前缀停止下标（与完整计划的下标一致）。"""
        from types import SimpleNamespace
        shim = [SimpleNamespace(chunk=SimpleNamespace(name=it.spec.name))
                for it in self._topo]
        return _resolve_prefix_stop_index(shim, stop_after)

    def _get_prefix_plan(self, key: tuple[int, int, int], stop_after: str
                         ) -> tuple[_ShapePlan, bool, int, str]:
        """取前缀计划：只构建/缓存到 ``stop_after`` 边界的前缀分块（Z33）。

        返回 ``(plan, hit, stop_index, canonical_stage)``。优先级：
        1. 已有完整计划（例如同实例先跑过 NPU-only 全图）→ 直接截断复用；
        2. 已缓存同形状同边界的前缀计划 → 命中复用；
        3. 否则只建前缀计划（权重也只补该前缀块所需张量）。
        测试里用 ``__new__`` 手工构造且未挂 ``_prefix_plans`` 时保持旧路径。
        """
        plans = getattr(self, "_prefix_plans", None)
        if plans is None:
            plan, hit = self._get_plan(key)
            stop_index, canonical = _resolve_prefix_stop_index(plan.steps, stop_after)
            return plan, hit, stop_index, canonical
        full = self._plans.get(key)
        if full is not None:
            if hasattr(self._plans, "move_to_end"):
                self._plans.move_to_end(key)
            stop_index, canonical = _resolve_prefix_stop_index(full.steps, stop_after)
            return full, True, stop_index, canonical
        stop_index, canonical = self._resolve_topo_stop(stop_after)
        ckey = (key, canonical)
        plan = plans.get(ckey)
        if plan is not None:
            plans.move_to_end(ckey)
            return plan, True, stop_index, canonical
        self.log(
            f"ZeroSDXLUNet 首次前缀建图 shape={key[0]}x{key[1]} ctx={key[2]} "
            f"stop={canonical} chunks={stop_index + 1}/{len(self._topo)} "
            f"mode={self.weight_mode}"
        )
        plan = self._build_plan(key, stop_index=stop_index)
        plans[ckey] = plan
        while len(plans) > self.max_plans:
            old_key, old_plan = plans.popitem(last=False)
            self.log(f"ZeroSDXLUNet 淘汰前缀计划 {old_key} "
                     f"({len(old_plan.steps)} 块)")
        return plan, False, stop_index, canonical

    def _exec_plan(self, plan: _ShapePlan, xp: np.ndarray, temb: np.ndarray,
                   context: np.ndarray, *, zero: bool,
                   stop_index: int | None = None):
        """执行分块计划；``stop_index`` 给定时只执行到该分块并返回 (h, skips)。

        stop_index=None 为完整前向；前缀模式供 NPU+GPU hybrid 使用：提前停在
        任意分块边界，返回当前主干激活与尚未消费的 skip 列表（早期→晚期顺序），
        不重建图、不改变算子的零编译/BF16 语义。
        """
        xp = np.ascontiguousarray(xp, dtype=np.float32)
        temb = np.ascontiguousarray(temb, dtype=np.float32)
        context = np.ascontiguousarray(context, dtype=np.float32)
        bf16_round = bool(getattr(self, "bf16_activation_rounding", False))
        if bf16_round:
            from npux.zero_runtime import _bf16_round_f32
            xp = _bf16_round_f32(xp)
            temb = _bf16_round_f32(temb)
            context = _bf16_round_f32(context)
        if tuple(xp.shape[-2:]) != (plan.key[0], plan.key[1]):
            raise ValueError(
                f"padded shape {(xp.shape[-2], xp.shape[-1])} != "
                f"plan {(plan.key[0], plan.key[1])}")
        if tuple(context.shape[:2]) != (1, plan.key[2]):
            raise ValueError(
                f"context shape {context.shape} 与 plan ctx={plan.key[2]} 不匹配")

        state = {"x": xp, "tokens": None, "residual": None,
                 "temb": temb, "context": context}
        skips: list[Any] = []
        use_stream = zero and self.weight_mode in ("f16", "bf16")
        use_persist = use_stream and bool(getattr(self, "persist_f32_weights", False))
        do_prefetch = use_stream and bool(getattr(self, "prefetch", True))
        arena_slots = (getattr(self, "_f32_arena_slots", None)
                       if use_stream else None)
        if arena_slots is None and use_stream:
            arena_slots = (_F32ArenaSlot(), _F32ArenaSlot())
            self._f32_arena_slots = arena_slots
        zr = self._zr
        pool = None
        if do_prefetch and plan.steps:
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="npux-f16-cast")
        next_fut = None
        try:
            if pool is not None:
                if use_persist:
                    next_fut = pool.submit(
                        self._persist_locals_for_step, plan.steps[0])
                else:
                    next_fut = pool.submit(
                        self._f16_locals_for_step, plan.steps[0],
                        arena_slots[0] if arena_slots is not None else None)
            for step_idx, step in enumerate(plan.steps):
                if stop_index is not None and step_idx > stop_index:
                    break
                if step.save_residual:
                    state["residual"] = state["x"]
                feeds: dict[str, Any] = {}
                for in_name, src in zip(step.cg_inputs, step.source_names):
                    if src == "skip":
                        if not skips:
                            raise RuntimeError(f"{step.chunk.name} skip 栈下溢")
                        val = skips.pop()
                    else:
                        val = state[src]
                    if val is None:
                        raise RuntimeError(f"{step.chunk.name} 输入 {in_name} 为空")
                    feeds[in_name] = val

                locals_arr = None
                if zero:
                    if use_persist:
                        if pool is not None:
                            assert next_fut is not None
                            locals_arr = next_fut.result()
                            next_fut = None
                            if (step_idx + 1 < len(plan.steps)
                                    and (stop_index is None
                                         or step_idx < stop_index)):
                                next_fut = pool.submit(
                                    self._persist_locals_for_step,
                                    plan.steps[step_idx + 1])
                        else:
                            locals_arr = self._persist_locals_for_step(step)
                    elif use_stream:
                        # f16 常驻 → 本块临时 f32，绑定到 graph.weights；计划 key 仅看
                        # 字典身份和权重数量，值替换不影响静态计划缓存命中。
                        assert self._weights_f16 is not None
                        if pool is not None:
                            assert next_fut is not None
                            locals_arr = next_fut.result()
                            next_fut = None
                            # 当前块计算期间后台预取下一块 f32（最多多驻留一个块，
                            # 最大块约 278MB），隐藏 f16→f32 转换。
                            if (step_idx + 1 < len(plan.steps)
                                    and (stop_index is None
                                         or step_idx < stop_index)):
                                nxt_slot = (arena_slots[(step_idx + 1) % 2]
                                            if arena_slots is not None else None)
                                next_fut = pool.submit(
                                    self._f16_locals_for_step,
                                    plan.steps[step_idx + 1], nxt_slot)
                        else:
                            locals_arr = self._f16_locals_for_step(
                                step,
                                arena_slots[0] if arena_slots is not None else None)
                    if use_persist or use_stream:
                        f16_bind = dict(getattr(step, "f16_exported", ()) or ())
                        assert self._weights_f16 is not None
                        for exp, local in step.exported_to_local:
                            if exp in f16_bind:
                                step.cg.graph.weights[exp] = (
                                    self._weights_f16[f16_bind[exp]])
                            else:
                                step.cg.graph.weights[exp] = locals_arr[local]
                    try:
                        if bf16_round:
                            out = step.cg.run(feeds, bf16_round=True)
                        else:
                            out = step.cg.run(feeds)
                    finally:
                        if use_stream and not use_persist:
                            for exp, _local in step.exported_to_local:
                                step.cg.graph.weights[exp] = self._placeholder
                            locals_arr = None
                            try:
                                zr.clear_weight_cache()
                            except Exception:
                                pass
                    if step.out_name not in out:
                        raise RuntimeError(
                            f"{step.chunk.name} 输出缺少 {step.out_name}: {list(out)}")
                    out = out[step.out_name]
                else:
                    raise RuntimeError("_exec_plan(zero=False) 请使用 reference_forward")
                state[step.out_slot] = out
                if step.push_skip:
                    skips.append(out)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        if stop_index is not None:
            return state["x"], list(skips)
        if skips:
            raise RuntimeError(f"执行结束 skip 栈未清空: {len(skips)}")
        return state["x"]

    def _f16_step_arena_elems(self, step) -> int:
        """估算一个分块在复用 arena 中所需的 f32 元素数（含 64B 对齐余量）。"""
        assert self._weights_f16 is not None
        rel_of = dict(step.local_to_rel)
        f16_locals = getattr(step, "f16_locals", None) or frozenset()
        need = 0
        seen = set()
        for local in step.chunk.local_names:
            if local in f16_locals:
                continue
            rel = rel_of[local]
            if rel in seen:
                continue
            seen.add(rel)
            meta = self._f16_view_meta.get(rel)
            if meta is not None:
                n = int(meta[0].size)
            else:
                arr = self._weights_f16.get(rel)
                if arr is None or arr.dtype == np.float32:
                    continue
                n = int(arr.size)
            need += (n + 15) & ~15
        return need

    def _persist_locals_for_step(self, step) -> dict[str, np.ndarray]:
        """bf16→f32 结果跨 forward 常驻：同一计划块只转一次。"""
        cache = self._persist_f32_locals
        key = id(step)
        ent = cache.get(key)
        if ent is not None and ent[0] is step:
            return ent[1]
        arr = self._f16_locals_for_step(step, None)
        cache[key] = (step, arr)
        return arr

    def _f16_locals_for_step(self, step, arena: _F32ArenaSlot | None = None) -> dict[str, np.ndarray]:
        """把一个分块的预排版 f16 权重转成临时 f32（可在线程中执行，只读权重）。"""
        assert self._weights_f16 is not None
        rel_of = dict(step.local_to_rel)
        if arena is not None:
            arena.begin(self._f16_step_arena_elems(step))
        cache: dict[str, np.ndarray] = {}
        out: dict[str, np.ndarray] = {}
        f16_locals = getattr(step, "f16_locals", None) or frozenset()
        for local in step.chunk.local_names:
            if local in f16_locals:
                continue
            rel = rel_of[local]
            arr = cache.get(rel)
            if arr is None:
                arr = self._f16_weight_f32(rel, arena=arena)
                cache[rel] = arr
            out[local] = arr
        return out

    def forward_padded(self, xp: np.ndarray, temb: np.ndarray,
                       context: np.ndarray) -> np.ndarray:
        """输入/输出均在内部转置+pad8 空间 ``(1,4,padW,padH)``。"""
        xp = np.ascontiguousarray(xp, dtype=np.float32)
        if xp.ndim != 4 or xp.shape[0] != 1 or xp.shape[1] != 4:
            raise ValueError(f"padded latent 形状应为 (1,4,H,W): {xp.shape}")
        if int(xp.shape[2]) % 8 or int(xp.shape[3]) % 8:
            raise ValueError(
                f"padded 空间应为 8 的倍数（避免下/上采样 skip 错位）: {xp.shape}")
        temb = np.ascontiguousarray(temb, dtype=np.float32)
        context = np.ascontiguousarray(context, dtype=np.float32)
        key = (int(xp.shape[2]), int(xp.shape[3]), int(context.shape[1]))
        with self._ensure_lock():
            t0 = time.perf_counter()
            plan, hit = self._get_plan(key)
            if hit:
                self._stats["plan_cache_hits"] += 1
            out = self._exec_plan(plan, xp, temb, context, zero=True)
            dt = time.perf_counter() - t0
            self._stats["forward_calls"] += 1
            self._stats["last_forward_s"] = round(dt, 4)
            self._stats["total_forward_s"] += dt
            return out

    def forward_prefix_padded(self, xp: np.ndarray, temb: np.ndarray,
                              context: np.ndarray, stop_after: str = "mid"
                              ) -> tuple[np.ndarray, list[np.ndarray]]:
        """只执行前向到指定段边界，返回 ``(h, remaining_skips)``。

        输入与 ``forward_padded`` 同口径（内部转置+pad8 空间）；输出 ``h`` 与
        ``remaining_skips`` 也在该空间，skips 按早期→晚期顺序排列（GPU 后缀
        ``pop()`` 取最深 skip）。复用同一份已建计划与 BF16/流式权重路径，不新增
        任何图或编译调用；供 NPU 前缀 + GPU 后缀混合执行使用。
        """
        xp = np.ascontiguousarray(xp, dtype=np.float32)
        if xp.ndim != 4 or xp.shape[0] != 1 or xp.shape[1] != 4:
            raise ValueError(f"padded latent 形状应为 (1,4,H,W): {xp.shape}")
        if int(xp.shape[2]) % 8 or int(xp.shape[3]) % 8:
            raise ValueError(
                f"padded 空间应为 8 的倍数（避免下/上采样 skip 错位）: {xp.shape}")
        temb = np.ascontiguousarray(temb, dtype=np.float32)
        context = np.ascontiguousarray(context, dtype=np.float32)
        key = (int(xp.shape[2]), int(xp.shape[3]), int(context.shape[1]))
        with self._ensure_lock():
            t0 = time.perf_counter()
            plan, hit, stop_index, canonical = self._get_prefix_plan(key, stop_after)
            if hit:
                self._stats["plan_cache_hits"] += 1
            h, skips = self._exec_plan(
                plan, xp, temb, context, zero=True, stop_index=stop_index)
            dt = time.perf_counter() - t0
            self._stats["prefix_calls"] += 1
            self._stats["last_prefix_s"] = round(dt, 4)
            self._stats["total_prefix_s"] += dt
            self._stats["last_prefix_stage"] = canonical
            return h, skips

    def forward(self, x: np.ndarray, temb: np.ndarray,
                context: np.ndarray) -> np.ndarray:
        """标准 ComfyUI 口径：x=(1,4,H,W) f32，temb=(1,1280)，context=(1,L,2048)。

        任意 H/W（无需 8 的倍数）都会转置+右下 pad8 后执行，再切回原形状。
        """
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 4 or x.shape[0] != 1 or x.shape[1] != 4:
            raise ValueError(f"latent 形状应为 (1,4,H,W): {x.shape}")
        h, w = int(x.shape[2]), int(x.shape[3])
        hp, wp = _pad8(w), _pad8(h)   # 内部转置空间 (rows=W, cols=H)
        xp_src = np.ascontiguousarray(x.transpose(0, 1, 3, 2))
        if (hp, wp) != (w, h):
            xp = np.zeros((1, 4, hp, wp), dtype=np.float32)
            xp[:, :, :w, :h] = xp_src
        else:
            xp = xp_src
        out = self.forward_padded(xp, temb, context)
        cropped = np.ascontiguousarray(out[:, :, :w, :h])
        out_std = np.ascontiguousarray(cropped.transpose(0, 1, 3, 2))
        if tuple(out_std.shape) != (1, 4, h, w):
            raise RuntimeError(f"输出形状异常: {out_std.shape} != {(1, 4, h, w)}")
        return out_std

    # ------------------------------------------------------------------ 参考
    def reference_forward_padded(self, xp: np.ndarray, temb: np.ndarray,
                                 context: np.ndarray) -> np.ndarray:
        """torch CPU 逐块参考（用于验收对拍，非性能路径）。"""
        import torch
        xp_t = torch.from_numpy(np.ascontiguousarray(xp, dtype=np.float32))
        temb_t = torch.from_numpy(np.ascontiguousarray(temb, dtype=np.float32))
        context_t = torch.from_numpy(np.ascontiguousarray(context, dtype=np.float32))
        key = (int(xp_t.shape[2]), int(xp_t.shape[3]), int(context_t.shape[1]))
        with self._ensure_lock():
            plan, _hit = self._get_plan(key)
        state = {"x": xp_t, "tokens": None, "residual": None,
                 "temb": temb_t, "context": context_t}
        skips: list[Any] = []
        with torch.no_grad():
            for step in plan.steps:
                if step.save_residual:
                    state["residual"] = state["x"]
                local = {}
                rel_of = dict(step.local_to_rel)
                for local_name in step.chunk.local_names:
                    rel = rel_of[local_name]
                    if self.weight_mode == "f32":
                        assert self._weights_f32 is not None
                        local[local_name] = torch.from_numpy(
                            self._weights_f32[rel])
                    else:
                        assert self._weights_f16 is not None
                        local[local_name] = torch.from_numpy(
                            self._weights_f16[rel]).float()
                mod = _make_module(
                    step.chunk, local,
                    attn_chunk_tokens=getattr(self, "attn_chunk_tokens", 1024))
                args = []
                for src in step.source_names:
                    if src == "skip":
                        if not skips:
                            raise RuntimeError(f"{step.chunk.name} skip 栈下溢")
                        val = skips.pop()
                    else:
                        val = state[src]
                    if val is None:
                        raise RuntimeError(f"{step.chunk.name} 参考输入为空")
                    args.append(val)
                out = mod(*args)
                del mod, local, args
                state[step.out_slot] = out
                if step.push_skip:
                    skips.append(out)
        if skips:
            raise RuntimeError(f"参考执行 skip 栈未清空: {len(skips)}")
        return state["x"].detach().cpu().numpy().astype(np.float32, copy=False)

    def reference_forward(self, x: np.ndarray, temb: np.ndarray,
                          context: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        h, w = int(x.shape[2]), int(x.shape[3])
        hp, wp = _pad8(w), _pad8(h)
        xp_src = np.ascontiguousarray(x.transpose(0, 1, 3, 2))
        if (hp, wp) != (w, h):
            xp = np.zeros((1, 4, hp, wp), dtype=np.float32)
            xp[:, :, :w, :h] = xp_src
        else:
            xp = xp_src
        out = self.reference_forward_padded(xp, temb, context)
        return np.ascontiguousarray(out[:, :, :w, :h].transpose(0, 1, 3, 2))

    # ------------------------------------------------------------------ 状态
    def stats(self, *, include_runtime: bool = True) -> dict:
        out = dict(self._stats)
        out["plans"] = [
            {
                "key": list(k), "chunks": len(p.steps),
                "build_s": p.build_s, "export_s": p.export_s, "bind_s": p.bind_s,
            }
            for k, p in self._plans.items()
        ]
        out["plan_cache_size"] = len(self._plans)
        out["stored_weight_tensors"] = (
            len(self._weights_f32 or {}) if self.weight_mode == "f32"
            else len(self._weights_f16 or {}))
        out["stored_weight_bytes"] = (
            sum(int(a.nbytes) for a in (self._weights_f32 or {}).values())
            if self.weight_mode == "f32"
            else sum(int(a.nbytes) for a in (self._weights_f16 or {}).values())
        )
        out["f16_layouts"] = dict(self._f16_layouts)
        out["bf16_activation_rounding"] = bool(
            getattr(self, "bf16_activation_rounding", False))
        out["bf16_f32_fallback_tensors"] = sorted(
            getattr(self, "_bf16_f32_fallback", set()))
        out["vcl_loaded"] = ("npux.vcl" in __import__("sys").modules)
        out["compiler_backend_loaded"] = (
            "npux.backends.npu" in __import__("sys").modules)
        if include_runtime:
            try:
                out["zero_runtime"] = dict(self._zr.stats())
            except Exception as e:  # noqa: BLE001
                out["zero_runtime"] = {"error": repr(e)}
        return out

    def close(self):
        with self._ensure_lock():
            self._plans.clear()
            self._weights_f32 = {} if self.weight_mode == "f32" else self._weights_f32
            self._weights_f16 = {} if self.weight_mode in ("f16", "bf16") else self._weights_f16
            self._f16_layouts.clear()
            self._f16_view_meta.clear()
            self._f32_arena_slots = None
            if hasattr(self, "_f16_detached_small"):
                self._f16_detached_small.clear()
            try:
                self._zr.clear_weight_cache()
            except Exception:
                pass
            try:
                self._backend.close()
            except Exception:
                pass
            gc.collect()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
"""把 ComfyUI UNet 的叶子权重改成「从共享 DRAM 权重池按块 staging 到 XPU」的钩子。

适用对象：已加载的 ComfyUI SDXL 模型（``model.model.diffusion_model``）。
池里存的是 f16 原始权重（可含 LoRA 合并）；本模块把每个 Linear/Conv2d/GroupNorm/
LayerNorm 的 weight/bias 从池里取，并按顶层块（input_blocks.i / middle_block.j /
output_blocks.i / out）整块 staging 到一块复用的 XPU scratch。块内叶子前向只是
对 scratch 取视图（零拷贝、无逐层 H2D），并可选把模块里原来的常驻参数字段置空
（drop_weights=True），从而避免在 GPU 侧长期保留第二份完整权重。

不处理 time_embed/label_emb（只有 8 个参数、合计约 10MB，不在 SDXL 动态池里），
这些模块保持原来的常驻权重即可。

池内按块布局是连续的（旧 SDXL 动态池按段顺序排布，顶层块对应段/连续段），
所以每个块只需要一次大块 H2D（5.1GB ≈ 23 次拷贝，而不是 1672 次小拷贝）。
"""
from __future__ import annotations

import time

import numpy as np


class PoolWeightSource:
    """按 checkpoint 参数全名从 DRAM 池取 f16 权重视图的来源。"""

    def __init__(self, key_to_name: dict[str, str], view_fn, meta_fn=None,
                 pool_bytes_fn=None, prefix: str = "model.diffusion_model."):
        self.key_to_name = dict(key_to_name)
        self._view_fn = view_fn
        self._meta_fn = meta_fn
        self._pool_bytes_fn = pool_bytes_fn
        self.prefix = prefix
        self.staging_count = 0
        self.staging_bytes = 0
        self.staging_s = 0.0
        self.forward_calls = 0

    @classmethod
    def from_dyn_unet(cls, runtime, prefix: str = "model.diffusion_model."):
        """从 DynamicUNetRuntime（SDXL 专用运行时）构造。"""
        keys = list(runtime.weight_index.keys())

        def meta(k):
            r = runtime.weight_index[k]
            return {"offset": int(r["offset"]), "nbytes": int(r["nbytes"]),
                    "shape": tuple(r["shape"])}

        return cls({k: k for k in keys}, lambda k: runtime.weight_view(k),
                   meta_fn=meta, pool_bytes_fn=lambda: runtime.pool.array, prefix=prefix)

    @classmethod
    def from_generic_runtime(cls, runtime, manifest=None,
                             prefix: str = "model.diffusion_model."):
        """从通用 DynamicModelRuntime + sdxl 适配 manifest 构造。"""
        if manifest is None:
            manifest = runtime.manifest
        from .sdxl_adapter import ckpt_weight_map

        cm = ckpt_weight_map(manifest)
        key_to_name = {k: v["name"] for k, v in cm.items()}
        meta_by_name = {v["name"]: {"offset": int(v["offset"]), "nbytes": int(v["nbytes"]),
                                     "shape": tuple(v["shape"])} for v in cm.values()}

        def meta(k):
            return meta_by_name[key_to_name[k]]

        return cls(key_to_name, lambda k: runtime.weight_view(key_to_name[k]),
                   meta_fn=meta, pool_bytes_fn=lambda: runtime.weight_pool_snapshot().view(np.uint8),
                   prefix=prefix)

    def has(self, ckpt_key: str) -> bool:
        return ckpt_key in self.key_to_name

    def view(self, ckpt_key: str) -> np.ndarray:
        return self._view_fn(ckpt_key)

    def meta(self, ckpt_key: str) -> dict:
        if self._meta_fn is not None:
            return self._meta_fn(ckpt_key)
        v = self.view(ckpt_key)
        return {"offset": None, "nbytes": int(v.nbytes), "shape": tuple(v.shape)}

    def pool_bytes(self) -> np.ndarray | None:
        if self._pool_bytes_fn is None:
            return None
        return self._pool_bytes_fn()

    def stage(self, ckpt_key: str, torch, device, dtype):
        """逐权重 staging 到 XPU 张量（无块控制器的兜底路径）。"""
        t0 = time.perf_counter()
        view = self.view(ckpt_key)
        cpu = torch.from_numpy(view)
        if cpu.dtype != dtype:
            t = cpu.to(device=device, dtype=dtype)
        else:
            t = cpu.to(device=device)
        dt = time.perf_counter() - t0
        self.staging_count += 1
        self.staging_bytes += int(view.nbytes)
        self.staging_s += dt
        return t

    def reset_stats(self):
        self.staging_count = 0
        self.staging_bytes = 0
        self.staging_s = 0.0
        self.forward_calls = 0

    def stats(self) -> dict:
        return {
            "staging_count": self.staging_count,
            "staging_bytes": self.staging_bytes,
            "staging_s": round(self.staging_s, 4),
            "forward_calls": self.forward_calls,
        }


def _group_of(rel_name: str):
    # 以 forward_timestep_embed 实际迭代的直接子模块为 staging 组：
    # input_blocks.i.j / output_blocks.i.j / middle_block.j / out.j。
    parts = rel_name.split(".")
    if not parts:
        return None
    if parts[0] in ("input_blocks", "output_blocks") and len(parts) >= 3:
        return f"{parts[0]}.{parts[1]}.{parts[2]}"
    if parts[0] == "middle_block" and len(parts) >= 2:
        return f"middle_block.{parts[1]}"
    if parts[0] == "out" and len(parts) >= 2:
        return f"out.{parts[1]}"
    return None


class BlockStagingController:
    """按顶层块把池内连续区间一次 H2D 到复用的 XPU scratch，并给叶子提供视图。"""

    def __init__(self, source: PoolWeightSource, torch, device: str = "xpu", log=None):
        self.source = source
        self.torch = torch
        self.device = device
        self.log = log
        pool = source.pool_bytes()
        if pool is None:
            raise ValueError("BlockStagingController 需要 PoolWeightSource 提供池字节视图")
        self._pool = pool
        self.groups: dict[str, dict] = {}
        self.group_order: list[str] = []
        self._build_groups()
        self._scratch = None
        self._scratch_bytes = 0
        self._views: dict[str, object] = {}
        self.current_group = None
        self.stage_order: list[str] = []
        self.stage_count = 0
        self.stage_bytes = 0
        self.stage_s = 0.0
        if log:
            log(f"[block-staging] {len(self.groups)} groups, max span "
                f"{max(v['span'] for v in self.groups.values())/1e6:.1f}MB")

    def _build_groups(self):
        prefix = self.source.prefix
        for key in self.source.key_to_name:
            if not key.startswith(prefix):
                continue
            rel = key[len(prefix):]
            grp = _group_of(rel)
            if grp is None:
                continue
            m = self.source.meta(key)
            if m.get("offset") is None:
                raise ValueError(f"权重 {key} 缺少池偏移")
            g = self.groups.setdefault(grp, {"weights": [], "lo": None, "hi": None})
            g["weights"].append((key, int(m["offset"]), int(m["nbytes"]), tuple(m["shape"])))
            g["lo"] = int(m["offset"]) if g["lo"] is None else min(g["lo"], int(m["offset"]))
            g["hi"] = int(m["offset"]) + int(m["nbytes"]) if g["hi"] is None else max(
                g["hi"], int(m["offset"]) + int(m["nbytes"]))
        for grp, g in self.groups.items():
            g["weights"].sort(key=lambda x: x[1])
            g["span"] = g["hi"] - g["lo"]
            if g["span"] % 2 != 0:
                raise ValueError(f"组 {grp} 字节跨度 {g['span']} 不是偶数")
        # 仅用于可读的顺序报告
        def order_key(name):
            parts = name.split(".")
            top = parts[0]
            nums = tuple(int(p) if p.isdigit() else 0 for p in parts[1:])
            rank = {"input_blocks": 0, "middle_block": 1, "output_blocks": 2, "out": 3}.get(top, 4)
            return (rank,) + nums
        self.group_order = sorted(self.groups, key=order_key)

    def stage_group(self, name: str):
        if self.current_group == name:
            return
        g = self.groups.get(name)
        if g is None:
            raise KeyError(f"没有 staging 组 {name!r}")
        span = g["span"]
        lo, hi = g["lo"], g["hi"]
        torch = self.torch
        if span == 0:
            self._views = {}
            self.current_group = name
            return
        n_f16 = span // 2
        if self._scratch is None or self._scratch_bytes < span:
            # 一次分配最大块（约 813MB）并复用；比 5.1GB 常驻权重省 ~4.3GB。
            max_span = max(v["span"] for v in self.groups.values())
            self._scratch = torch.empty(max_span // 2, dtype=torch.float16, device=self.device)
            self._scratch_bytes = max_span
        src_u8 = self._pool[lo:hi]
        src_f16 = src_u8.view(np.float16)
        t0 = time.perf_counter()
        self._scratch[:n_f16].copy_(torch.from_numpy(src_f16))
        # copy_ 从 pageable host 到 xpu 默认是阻塞语义；这里不显式 synchronize，
        # 后续算子在同一 stream 上排队，拷贝完成前不会读到数据。
        dt = time.perf_counter() - t0
        views = {}
        scratch = self._scratch
        for key, off, nbytes, shape in g["weights"]:
            rel = off - lo
            start = rel // 2
            n_elems = nbytes // 2
            views[key] = scratch[start:start + n_elems].view(*shape)
        self._views = views
        self.current_group = name
        self.stage_order.append(name)
        self.stage_count += 1
        self.stage_bytes += span
        self.stage_s += dt

    def get_tensor(self, key: str, device, dtype):
        v = self._views.get(key)
        if v is None:
            raise KeyError(f"权重 {key!r} 还没被当前 staging 组加载（当前组 {self.current_group!r}）")
        if v.device != device:
            v = v.to(device=device)
        if v.dtype != dtype:
            v = v.to(dtype=dtype)
        return v

    def reset_stats(self):
        self.stage_order = []
        self.stage_count = 0
        self.stage_bytes = 0
        self.stage_s = 0.0

    def stats(self) -> dict:
        return {
            "stage_count": self.stage_count,
            "stage_bytes": self.stage_bytes,
            "stage_s": round(self.stage_s, 4),
            "stage_gbps": round(self.stage_bytes / 1e9 / self.stage_s, 2) if self.stage_s > 0 else None,
            "stage_order": list(self.stage_order),
        }


def _make_forward(kind: str, mod, wkey: str, bkey: str | None,
                  source: PoolWeightSource, controller: BlockStagingController | None,
                  torch):
    import torch.nn.functional as F

    def get_w(key, x):
        if controller is not None:
            return controller.get_tensor(key, x.device, x.dtype)
        return source.stage(key, torch, x.device, x.dtype)

    if kind == "linear":
        def forward(x):
            source.forward_calls += 1
            w = get_w(wkey, x)
            b = get_w(bkey, x) if bkey else None
            return F.linear(x, w, b)
        return forward

    if kind == "conv2d":
        stride = tuple(mod.stride)
        padding = tuple(mod.padding) if isinstance(mod.padding, tuple) else (mod.padding, mod.padding)
        dilation = tuple(mod.dilation)
        groups = int(mod.groups)
        padding_mode = getattr(mod, "padding_mode", "zeros")

        def forward(x):
            source.forward_calls += 1
            w = get_w(wkey, x)
            b = get_w(bkey, x) if bkey else None
            if padding_mode != "zeros":
                if padding_mode == "circular":
                    x = F.pad(x, (padding[1], padding[1], padding[0], padding[0]), mode="circular")
                elif padding_mode == "reflect":
                    x = F.pad(x, (padding[1], padding[1], padding[0], padding[0]), mode="reflect")
                elif padding_mode == "replicate":
                    x = F.pad(x, (padding[1], padding[1], padding[0], padding[0]), mode="replicate")
                pad_arg = (0, 0)
            else:
                pad_arg = padding
            return F.conv2d(x, w, b, stride=stride, padding=pad_arg, dilation=dilation, groups=groups)
        return forward

    if kind == "groupnorm":
        num_groups = int(mod.num_groups)
        eps = float(mod.eps)

        def forward(x):
            source.forward_calls += 1
            w = get_w(wkey, x)
            b = get_w(bkey, x) if bkey else None
            return F.group_norm(x, num_groups, w, b, eps)
        return forward

    if kind == "layernorm":
        normalized_shape = tuple(mod.normalized_shape)
        eps = float(mod.eps)

        def forward(x):
            source.forward_calls += 1
            w = get_w(wkey, x)
            b = get_w(bkey, x) if bkey else None
            return F.layer_norm(x, normalized_shape, w, b, eps)
        return forward

    raise ValueError(kind)


def wrap_unet_transposed_forward(unet, multiple: int = 8):
    """把整个 UNet 前向包成 NPU 同口径：latent 空间转置 + pad 到 8 的倍数，
    返回前裁回原尺寸并转置回来。配合池内 transpose=True 的 3x3 权重使用。"""
    import torch.nn.functional as F

    orig_forward = type(unet).forward
    stats = {"calls": 0, "padded_shapes": []}

    def forward(x, *args, **kwargs):
        stats["calls"] += 1
        h, w = int(x.shape[-2]), int(x.shape[-1])
        xt = x.transpose(-1, -2).contiguous()
        ph = (w + multiple - 1) // multiple * multiple
        pw = (h + multiple - 1) // multiple * multiple
        if ph != w or pw != h:
            xt = F.pad(xt, (0, pw - h, 0, ph - w))
        if len(stats["padded_shapes"]) < 8:
            stats["padded_shapes"].append([h, w, int(xt.shape[-2]), int(xt.shape[-1])])
        y = orig_forward(unet, xt, *args, **kwargs)
        y = y[..., :w, :h].transpose(-1, -2).contiguous()
        return y

    unet.forward = forward
    return stats


def _resolve_group_module(unet, group: str):
    parts = group.split(".")
    if parts[0] in ("input_blocks", "output_blocks"):
        seq = getattr(unet, parts[0])[int(parts[1])]
        return seq[int(parts[2])] if len(parts) > 2 else seq
    if parts[0] == "middle_block":
        return unet.middle_block[int(parts[1])]
    if parts[0] == "out":
        return unet.out[int(parts[1])] if len(parts) > 1 else unet.out
    raise KeyError(group)


def install_pool_weights(unet, source: PoolWeightSource, prefix: str = "model.diffusion_model.",
                         drop_weights: bool = True, log=None, torch=None,
                         block_staging: bool = True, device: str = "xpu"):
    """把 unet 里所有能在池里找到的叶子权重改为池 staging 前向。

    block_staging=True 时按顶层块整块 H2D 到复用 scratch（推荐）；否则逐权重 staging。
    返回统计信息 dict。drop_weights=True 会释放模块上的原 Parameter（池内权重应已
    是合并后的最终权重，不能再叠加 LoRA patch）。
    """
    if torch is None:
        import torch as _torch
        torch = _torch
    controller = None
    if block_staging:
        controller = BlockStagingController(source, torch, device=device, log=log)
    stats = {
        "modules": 0,
        "params": 0,
        "bytes_dropped": 0,
        "skipped": [],
        "by_type": {},
        "block_staging": bool(block_staging),
        "controller": controller,
    }
    for name, mod in unet.named_modules():
        if not isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d,
                                torch.nn.GroupNorm, torch.nn.LayerNorm)):
            continue
        if not (hasattr(mod, "weight") or hasattr(mod, "bias")):
            continue
        sub = (name + ".") if name else ""
        wkey = prefix + sub + "weight"
        bkey = prefix + sub + "bias"
        has_w = source.has(wkey)
        has_b = source.has(bkey)
        if not has_w:
            stats["skipped"].append(name)
            continue
        if not (source.meta(wkey).get("offset") is not None) and block_staging:
            # 理论上池 source 都有 offset；缺了则退回逐权重路径
            block_staging = False
            controller = None
        if isinstance(mod, torch.nn.Linear):
            kind = "linear"
        elif isinstance(mod, torch.nn.Conv2d):
            kind = "conv2d"
        elif isinstance(mod, torch.nn.GroupNorm):
            kind = "groupnorm"
        else:
            kind = "layernorm"
        bias_key = bkey if (has_b and getattr(mod, "bias", None) is not None) else None
        if bias_key is None and getattr(mod, "bias", None) is not None and not has_b:
            stats["skipped"].append(name + ".bias")
        fwd = _make_forward(kind, mod, wkey, bias_key, source, controller, torch)
        mod.forward = fwd
        nbytes = 0
        if hasattr(mod, "weight") and mod.weight is not None:
            nbytes += int(mod.weight.numel() * mod.weight.element_size())
        if hasattr(mod, "bias") and mod.bias is not None:
            nbytes += int(mod.bias.numel() * mod.bias.element_size())
        if drop_weights:
            if hasattr(mod, "weight") and mod.weight is not None:
                mod.weight = None
            if bias_key is not None and hasattr(mod, "bias") and mod.bias is not None:
                mod.bias = None
        stats["modules"] += 1
        stats["params"] += (1 if has_w else 0) + (1 if bias_key else 0)
        stats["bytes_dropped"] += nbytes
        stats["by_type"][kind] = stats["by_type"].get(kind, 0) + 1
    if controller is not None:
        for group in controller.group_order:
            mod = _resolve_group_module(unet, group)
            mod.register_forward_pre_hook(lambda m, inp, g=group: controller.stage_group(g))
    if log:
        log(f"[pool-hooks] modules={stats['modules']} params={stats['params']} "
            f"dropped={stats['bytes_dropped']/1e6:.1f}MB by_type={stats['by_type']} "
            f"skipped={len(stats['skipped'])} block_staging={block_staging}")
    return stats
"""不落 5GB 常驻副本的 ComfyUI SDXL 加载器：直接在 meta 设备上建结构，权重全部走共享池。

常规 ``comfy.sd.load_checkpoint_guess_config`` 会把整份 checkpoint（约 5.1GB）读进内存并在
XPU 上构造一份完整 UNet 权重，再等我们挂钩子把权重丢掉；加载瞬间会同时存在「池 5.12GB +
模型 5.12GB」两份权重。这里的加载器：

1. 只用 ``safetensors.safe_open`` 读 key/shape/dtype（不读张量内容），造一份 meta state_dict；
2. 用 ComfyUI 自己的模型检测/构造逻辑在 ``meta`` 设备上生成 UNet（不分配任何权重内存）；
3. 调用 ``install_pool_weights(drop_weights=True)`` 把 1672 个池内参数换成池 staging 前向；
4. 只从 checkpoint 实读池外的少量参数（time_embed/label_emb 共 8 个，约 10MB）并搬到 XPU；
5. 包成 ``CoreModelPatcher``，行为与常规加载的 SDXL ModelPatcher 一致。
"""
from __future__ import annotations

import time


_SAFETENSORS_DTYPES = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "I16": "int16",
    "I32": "int32",
    "I64": "int64",
    "F16": "float16",
    "BF16": "bfloat16",
    "F32": "float32",
    "F64": "float64",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
}


def _torch_dtype(s, torch):
    name = _SAFETENSORS_DTYPES.get(s)
    if name is None:
        raise ValueError(f"unsupported safetensors dtype {s!r}")
    return getattr(torch, name)


def meta_state_dict_from_safetensors(ckpt_path, torch):
    """只读 key/shape/dtype 构造 meta state_dict（不读取任何权重数据）。"""
    from safetensors import safe_open

    out = {}
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        metadata = f.metadata()
        for k in f.keys():
            sl = f.get_slice(k)
            out[k] = torch.empty(sl.get_shape(), dtype=_torch_dtype(sl.get_dtype(), torch),
                                 device="meta")
    return out, metadata


def build_meta_sdxl_model(ckpt_path, torch, log=None):
    """按 ComfyUI 的模型检测逻辑在 meta 设备上构造 SDXL BaseModel（无权重内存）。"""
    import comfy.model_detection as mdet
    import comfy.model_management as mm
    import comfy.utils as cutils

    t0 = time.perf_counter()
    meta_sd, metadata = meta_state_dict_from_safetensors(ckpt_path, torch)
    prefix = mdet.unet_prefix_from_state_dict(meta_sd)
    parameters = cutils.calculate_parameters(meta_sd, prefix)
    weight_dtype = cutils.weight_dtype(meta_sd, prefix)
    load_device = mm.get_torch_device()

    model_config = mdet.model_config_from_unet(meta_sd, prefix, metadata=metadata,
                                               use_base_if_no_match=False)
    if model_config is None:
        raise RuntimeError("无法从 checkpoint 元数据识别 UNet 架构")

    unet_weight_dtype = list(model_config.supported_inference_dtypes)
    if model_config.quant_config is not None:
        weight_dtype = None
    unet_dtype = mm.unet_dtype(model_params=parameters, supported_dtypes=unet_weight_dtype,
                               weight_dtype=weight_dtype)
    manual_cast_dtype = mm.unet_manual_cast(unet_dtype, load_device,
                                            model_config.supported_inference_dtypes)
    model_config.set_inference_dtype(unet_dtype, manual_cast_dtype)

    model = model_config.get_model(meta_sd, prefix, device=torch.device("meta"))
    if log:
        log(f"[meta-loader] built meta model in {time.perf_counter()-t0:.2f}s "
            f"(prefix={prefix}, params={parameters/1e6:.1f}M, unet_dtype={unet_dtype}, "
            f"manual_cast={manual_cast_dtype}, load_device={load_device})")
    info = {
        "prefix": prefix,
        "parameters": int(parameters),
        "unet_dtype": str(unet_dtype),
        "manual_cast_dtype": None if manual_cast_dtype is None else str(manual_cast_dtype),
        "load_device": str(load_device),
        "meta_build_s": round(time.perf_counter() - t0, 3),
        "metadata": metadata,
    }
    return model, model_config, info


def load_sdxl_unet_from_pool(runtime, ckpt_path, *, extra_prefixes=("time_embed.", "label_emb."),
                             drop_weights=True, block_staging=True, transpose_wrap=True,
                             device="xpu", log=None):
    """加载 SDXL ModelPatcher：UNet 结构在 meta 上建，池内权重零常驻，只实读池外小模块。

    参数
    ----
    runtime : DynamicUNetRuntime
        已灌池（且可选已建 NPU 图）的 SDXL 运行时，池内是 f16 / 已并 LoRA / 可选转置后的权重。
    ckpt_path : str
        原始 checkpoint 路径；仅用于识别架构和读 ``time_embed``/``label_emb`` 等池外小权重。
    transpose_wrap : bool
        是否给 UNet 包 ``wrap_unet_transposed_forward``（池内 3x3 权重已空间转置时必须 True）。

    返回 ``(model_patcher, unet, info)``。``info["controller"]`` 是 BlockStagingController。
    """
    import torch
    import comfy.model_management as mm
    import comfy.model_patcher as cpat
    from safetensors import safe_open
    from .comfy_hooks import (PoolWeightSource, install_pool_weights,
                              wrap_unet_transposed_forward)

    t_all = time.perf_counter()
    model, model_config, info = build_meta_sdxl_model(ckpt_path, torch, log=log)
    prefix = info["prefix"]
    unet = model.diffusion_model.eval()
    unet_dtype = getattr(torch, info["unet_dtype"].replace("torch.", ""))

    # 1) 池内权重全部换成池 staging 前向，并丢掉 meta 占位 Parameter
    source = PoolWeightSource.from_dyn_unet(runtime)
    hook_stats = install_pool_weights(unet, source, prefix=prefix, drop_weights=drop_weights,
                                      block_staging=block_staging, device=device, log=log)

    # 2) 只实读池外小模块（time_embed/label_emb 等）的真实权重，放到目标设备
    t0 = time.perf_counter()
    replaced = 0
    loaded_bytes = 0
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        ckpt_keys = set(f.keys())
        for full_name, p in list(unet.named_parameters()):
            if not full_name.startswith(tuple(extra_prefixes)):
                continue
            key = prefix + full_name
            if key not in ckpt_keys:
                continue
            t = f.get_tensor(key)
            parent_path, _, leaf = full_name.rpartition(".")
            parent = unet.get_submodule(parent_path) if parent_path else unet
            new_p = torch.nn.Parameter(t.to(device=device, dtype=unet_dtype),
                                       requires_grad=p.requires_grad)
            setattr(parent, leaf, new_p)
            replaced += 1
            loaded_bytes += int(t.numel() * t.element_size())
    materialize_s = time.perf_counter() - t0

    # 3) 检查是否还有残留 meta 张量（理论上只剩池外小模块，已变成真实参数）
    leftover = []
    for n, p in list(unet.named_parameters()) + list(unet.named_buffers()):
        if p is not None and getattr(p, "device", None) is not None and p.device.type == "meta":
            leftover.append(n)
    if leftover:
        raise RuntimeError(f"meta 张量残留（池未覆盖且未被实读）: {leftover[:8]}"
                           f"（共 {len(leftover)} 个）")

    if transpose_wrap:
        wrap_stats = wrap_unet_transposed_forward(unet)
    else:
        wrap_stats = {"calls": 0, "padded_shapes": []}

    # 4) 模型其余小参数已在 XPU；更新 BaseModel.device，按 ComfyUI 默认方式包 patcher
    t0 = time.perf_counter()
    load_device = torch.device(info["load_device"])
    model.device = load_device
    # 与常规加载器一致：把 BaseModel 其余小缓冲（model_sampling.sigmas 等）也搬到 XPU；
    # 池内权重参数已被置 None，不会产生额外权重搬运。
    model.to(device=load_device)
    patcher = cpat.CoreModelPatcher(model, load_device=load_device,
                                    offload_device=mm.unet_offload_device())
    move_s = time.perf_counter() - t0

    try:
        xpu_mem = torch.xpu.memory_allocated() / 1e6 if torch.xpu.is_available() else None
    except Exception:
        xpu_mem = None
    info.update({
        "hook_modules": hook_stats["modules"],
        "hook_params": hook_stats["params"],
        "hook_bytes_dropped": hook_stats["bytes_dropped"],
        "hook_skipped": list(hook_stats["skipped"]),
        "controller": hook_stats["controller"],
        "source": source,
        "extra_params_replaced": replaced,
        "extra_bytes_loaded": loaded_bytes,
        "meta_params_left": len(leftover),
        "materialize_s": round(materialize_s, 3),
        "patcher_wrap_s": round(move_s, 3),
        "wrap_stats": wrap_stats,
        "xpu_mem_after_load_mb": None if xpu_mem is None else round(xpu_mem, 1),
        "total_s": round(time.perf_counter() - t_all, 3),
    })
    if log:
        log(f"[meta-loader] pool hooks: modules={hook_stats['modules']} "
            f"params={hook_stats['params']} dropped_mb={hook_stats['bytes_dropped']/1e6:.1f} "
            f"extra_params={replaced} ({loaded_bytes/1e6:.1f}MB) "
            f"meta_left={len(leftover)} xpu_mem={xpu_mem:.0f}MB total={info['total_s']:.2f}s"
            if xpu_mem is not None else
            f"[meta-loader] pool hooks: modules={hook_stats['modules']} extra_params={replaced} "
            f"meta_left={len(leftover)} total={info['total_s']:.2f}s")
    return patcher, unet, info
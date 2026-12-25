"""NPUX ComfyUI 插件共享状态与运行时（prestartup 与自定义节点共用）。

关键约束：
  * ``DynamicUNetRuntime`` 必须在任何 ``torch.xpu`` 初始化 / ComfyUI 导入之前构造，
    所以由 ``prestartup_script.py`` 在本模块里预建共享 DRAM 权重池与 NPU 图；
  * 自定义节点加载时只是从 ``_STATE`` 里取已建好的 runtime，不在节点执行阶段新建；
  * GPU 分支通过 ``npux.dynamic.comfy_loader`` 从同一块池拿到权重（块级 staging），
    NPU 分支直接零拷贝使用这块池；
  * 界面开关只决定采样时走哪种分支：
      - enable_npu=False：纯 GPU（两份 CFG 分支顺序在 GPU 上跑，权重仍来自共享池）；
      - enable_npu=True, parallel=False：正负两分支都顺序走 NPU；
      - enable_npu=True, parallel=True：正向分支走 NPU，负向分支走 GPU，并行执行。
"""
from __future__ import annotations

import gc
import json
import logging
import math
import os
import sys
import threading
import time
import traceback

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(PLUGIN_DIR, "npux_config.json")

_LOG_LOCK = threading.Lock()
_STATE_LOCK = threading.RLock()
_SWITCH_LOCK = threading.Lock()
_STATE = {
    "initialized": False,
    "ready": False,
    "error": None,
    "config": None,
    "config_path": None,
    "log_path": None,
    "rt": None,
    "te": None,
    "le": None,
    "npu_lock": threading.Lock(),
    "init_time_s": None,
    "pool_fill_s": None,
    "graph_load_s": None,
    "resident_count": None,
    "pool_bytes": None,
    "active_ckpt": None,
    "pool_generation": 0,
    "switch_count": 0,
    "last_switch_s": None,
    "bundle_cache": None,
    "switch_state": None,
    "zero_unet": None,
    "zero_unet_backend": "legacy",
    "zero_runtime": None,
}

_SAFE_DTYPE = {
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


def _boost_current_thread_priority():
    """Windows 采样线程提权：避免被 NPU 驱动忙等线程按时间片均分拖慢。

    ComfyUI 的 NPU 分支运行在临时 worker 线程里，默认 Normal 优先级；Level Zero
    运行时在执行期间有十余个忙等线程，隐藏窗口的 ComfyUI 进程没有前台调度加成时，
    计算线程会被分掉约 20-30% 的 CPU（实测单步 45s → 60s+）。把该 worker 线程
    提到 THREAD_PRIORITY_HIGHEST（2）即可恢复到与主线程/独立基准一致。
    """
    if os.name != "nt":
        return None
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        k32.SetThreadPriority.restype = ctypes.c_int
        prev = k32.SetThreadPriority(k32.GetCurrentThread(), 2)
        return prev if prev else None
    except Exception:  # noqa: BLE001
        return None


def _torch_dtype(s, torch):
    name = _SAFE_DTYPE.get(s)
    if name is None:
        raise ValueError(f"unsupported safetensors dtype {s!r}")
    return getattr(torch, name)


def _abs_path(path, base):
    path = os.path.expanduser(os.path.expandvars(str(path)))
    if not os.path.isabs(path):
        path = os.path.join(base, path)
    return os.path.abspath(path)


def find_config_path():
    env = os.environ.get("NPUX_PLUGIN_CONFIG")
    if env:
        env = os.path.abspath(os.path.expandvars(os.path.expanduser(env)))
        return env if os.path.isfile(env) else None
    if os.path.isfile(DEFAULT_CONFIG_PATH):
        return DEFAULT_CONFIG_PATH
    return None


def load_config(path=None):
    if path is None:
        path = find_config_path()
    if path is None:
        return None
    path = os.path.abspath(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    base = os.path.dirname(path)
    cfg["_config_path"] = path
    if cfg.get("project_root"):
        cfg["project_root"] = _abs_path(cfg["project_root"], base)
    if cfg.get("checkpoint"):
        cfg["checkpoint"] = _abs_path(cfg["checkpoint"], base)
    if cfg.get("index"):
        cfg["index"] = _abs_path(cfg["index"], base)
    if cfg.get("log_file"):
        cfg["log_file"] = _abs_path(cfg["log_file"], base)
    else:
        cfg["log_file"] = os.path.join(base, "npux_plugin.log")
    loras = []
    for item in cfg.get("loras") or []:
        if isinstance(item, dict):
            p = _abs_path(item["path"], base)
            s = float(item.get("scale", item.get("strength", 1.0)))
        else:
            p = _abs_path(item[0], base)
            s = float(item[1]) if len(item) > 1 else 1.0
        loras.append((p, s))
    cfg["loras"] = loras
    cfg.setdefault("transpose", True)
    cfg.setdefault("keep_heavy", False)
    cfg.setdefault("keep_segs", [])
    cfg.setdefault("hybrid_positive", True)
    cfg.setdefault("hybrid_stop_after", "out1")
    # 首步 GPU 需冷启动（首次负向分支 kernel 编译/预热约多 7s）；
    # 首步可让 NPU 多跑几段（如 out2/out3），避免 GPU 冷启动结束后还要串行跑
    # 较长的 GPU suffix。留空表示首步与后续一致。
    cfg.setdefault("hybrid_first_stop_after", "")
    # Z31：实测 1080×1920/1024×1024 下 input_blocks.3 最优（NPUprefix 约
    # 2.7/1.5 s，可被并行 GPUneg 6.9/2.9 s 完全掩盖；GPU 接续剩余 input_blocks
    # 4..8+middle+output）。原来的 input 会留在 NPU 跑昂贵的 4/5/7/8 attention。
    cfg.setdefault("zero_hybrid_stop_after", "input_blocks.3")
    cfg.setdefault("zero_hybrid_first_stop_after", "")
    # Z39：NPU+GPU 模式下 VAE 编解码后端默认 gpu：用 ComfyUI 原生 XPU VAE
    # （1080×1920 decode 约 11.8s vs NPU 约 38–43s）；显式 npu 走 NPU 零编译 VAE。
    vae_be = str(cfg.get("hybrid_vae_backend", "gpu") or "gpu").strip().lower()
    if vae_be in ("gpu", "xpu"):
        vae_be = "gpu"
    elif vae_be != "npu":
        raise ValueError(
            f"hybrid_vae_backend 只能是 npu 或 gpu，得到 {vae_be!r}")
    cfg["hybrid_vae_backend"] = vae_be
    # Z39：NPU+GPU 模式下 CLIP 文本编码后端默认 gpu：用 ComfyUI 原生 XPU CLIP
    # （省去 NPU 图导出/绑定约 18s 与每次冷提示词 NPU 编码约 14s，原生稳态约 0.3s）；
    # 显式 npu 走 NPU 零编译 CLIP。
    clip_be = str(cfg.get("hybrid_clip_backend", "gpu") or "gpu").strip().lower()
    if clip_be in ("gpu", "xpu"):
        clip_be = "gpu"
    elif clip_be != "npu":
        raise ValueError(
            f"hybrid_clip_backend 只能是 npu 或 gpu，得到 {clip_be!r}")
    cfg["hybrid_clip_backend"] = clip_be
    cfg.setdefault("warmup_gpu", True)
    cfg.setdefault("prewarm", True)
    cfg.setdefault("latent_height", 240)
    cfg.setdefault("latent_width", 135)
    backend = str(cfg.get("npu_unet_backend", "legacy")).strip().lower()
    if backend not in ("legacy", "zero"):
        raise ValueError(
            f"npu_unet_backend 只能是 legacy 或 zero，得到 {backend!r}")
    cfg["npu_unet_backend"] = backend
    wmode = str(cfg.get("zero_unet_weight_mode", "f16")).strip().lower()
    if wmode not in ("f16", "f32", "bf16"):
        raise ValueError(
            f"zero_unet_weight_mode 只能是 f16、f32 或 bf16，得到 {wmode!r}")
    cfg["zero_unet_weight_mode"] = wmode
    chunk = cfg.get("zero_attn_chunk_tokens", 2048)
    try:
        chunk = int(chunk)
    except (TypeError, ValueError):
        raise ValueError(
            f"zero_attn_chunk_tokens 必须是 >=0 的整数，得到 {chunk!r}")
    if chunk < 0:
        raise ValueError(
            f"zero_attn_chunk_tokens 必须是 >=0 的整数，得到 {chunk!r}")
    cfg["zero_attn_chunk_tokens"] = chunk
    return cfg


def plugin_log(msg, config=None):
    """写插件日志文件（若配置）+ Python logging。"""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [NPUX] {msg}"
    cfg = config if config is not None else _STATE.get("config")
    path = None
    if isinstance(cfg, dict):
        path = cfg.get("log_file")
    if not path:
        path = _STATE.get("log_path")
    if path:
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with _LOG_LOCK:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:
            pass
    try:
        logging.getLogger("NPUX").info(msg)
    except Exception:
        pass


def get_state():
    return _STATE


def _error_summary():
    err = _STATE.get("error")
    if not err:
        return "尚未执行 prestartup 初始化"
    text = str(err)
    if len(text) > 1200:
        text = text[:600] + "\n...\n" + text[-600:]
    return text


def runtime_error_message():
    cfg = _STATE.get("config") or {}
    log_path = cfg.get("log_file") or DEFAULT_CONFIG_PATH.replace("npux_config.json", "npux_plugin.log")
    return (
        "NPUX 共享池运行时未就绪（prestartup 未成功初始化）。\n"
        f"配置: {_STATE.get('config_path') or find_config_path() or '未找到 npux_config.json'}\n"
        f"日志: {log_path}\n"
        f"错误: {_error_summary()}"
    )


def runtime_status_text():
    if _STATE.get("ready"):
        cfg = _STATE.get("config") or {}
        pool_mb = (_STATE.get("pool_bytes") or 0) / 1e6
        loras = ", ".join(
            f"{os.path.basename(p)}@{s}" for p, s in (cfg.get("loras") or [])
        ) or "无"
        active = _STATE.get("active_ckpt") or cfg.get("checkpoint", "")
        startup = cfg.get("checkpoint", "")
        hot = ""
        if os.path.normcase(os.path.abspath(active)) != os.path.normcase(os.path.abspath(startup)):
            hot = f" | startup={os.path.basename(startup)} hot_switches={_STATE.get('switch_count') or 0}"
        return (
            f"NPUX runtime READY | backend={cfg.get('npu_unet_backend', 'legacy')} "
            f"| checkpoint={os.path.basename(active)}{hot} | "
            f"pool={pool_mb:.1f}MB | loras={loras} | transpose={cfg.get('transpose')} | "
            f"keep_heavy={cfg.get('keep_heavy')} | hybrid={cfg.get('hybrid_positive')}:{cfg.get('hybrid_stop_after')} | "
            f"resident={_STATE.get('resident_count')} | prestartup={_STATE.get('init_time_s')}s | "
            f"log={cfg.get('log_file')}"
        )
    return f"NPUX runtime NOT READY | {runtime_error_message()}"


def _load_te_le(ckpt):
    """只读 checkpoint 里 time_embed / label_emb 的小权重，供 NPU hook 构造 timestep 条件。"""
    import torch
    from safetensors import safe_open
    from npux.diffusion.unet import LabelEmb, TimestepEmb

    te, le = TimestepEmb(), LabelEmb()
    with safe_open(ckpt, framework="pt") as f:
        g = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()  # noqa: E731
        te.l0.weight.data, te.l0.bias.data = g("time_embed.0.weight"), g("time_embed.0.bias")
        te.l2.weight.data, te.l2.bias.data = g("time_embed.2.weight"), g("time_embed.2.bias")
        le.l0.weight.data, le.l0.bias.data = g("label_emb.0.0.weight"), g("label_emb.0.0.bias")
        le.l2.weight.data, le.l2.bias.data = g("label_emb.0.2.weight"), g("label_emb.0.2.bias")
    te.eval()
    le.eval()
    for p in list(te.parameters()) + list(le.parameters()):
        p.requires_grad_(False)
    return te, le


def _bake_lora_patches_into_model(patcher, log):
    """把 LoRA patches 原地合并进原生 MODEL 权重并清空 patches。

    ComfyUI 默认在 load_models_gpu 时才应用 patches：先对每个带 patch 的权重做
    CPU 备份（SDXL 约 5.1GB），再把合并后的权重放回 XPU。zero-only 模式下
    GPU MODEL 只做负向/尾段，常驻 CPU 备份会与 ZeroSDXLUNet 的 FP16 权重争抢
    主机内存并触发页文件抖动。这里在加载阶段用与 load_models_gpu 相同的
    calculate_weight + stochastic_rounding 语义合并，随后清空 patches，避免备份。
    """
    try:
        patches = getattr(patcher, "patches", None)
        if not patches:
            return 0
        if getattr(patcher, "backup", None):
            return 0
        import torch
        import comfy.model_patcher as _cmp
        import comfy.utils as _cu
        targets = []
        for k in list(patches.keys()):
            w, set_func, _convert_func = _cmp.get_key_weight(patcher.model, k)
            if w is None or set_func is not None:
                log(f"zero-only LoRA 合并跳过（{k} 不支持原地合并）")
                return 0
            targets.append(k)
        try:
            dev = patcher.load_device
        except Exception:
            dev = None
        t0 = time.perf_counter()
        baked = []
        try:
            with torch.no_grad():
                for k in targets:
                    if dev is None:
                        w, _s, _c = _cmp.get_key_weight(patcher.model, k)
                        dev = w.device
                    outw = patcher.patch_weight_to_device(k, device_to=dev, return_weight=True)
                    _cu.set_attr_param(patcher.model, k, outw)
                    baked.append(k)
        except Exception:
            for k in baked:
                patches.pop(k, None)
            raise
        patches.clear()
        try:
            patcher.backup.clear()
        except Exception:
            pass
        log(
            f"zero-only LoRA 已合并进原生权重: {len(baked)} 个张量 in "
            f"{time.perf_counter() - t0:.2f}s（避免 ComfyUI 5GB CPU 备份）"
        )
        return len(baked)
    except Exception as e:
        log(f"zero-only LoRA 合并失败，保留 ComfyUI 延迟 patch: {e!r}")
        return 0


def _load_native_model_bundle(ckpt_path, cfg, log):
    """zero-only 模式：不建 legacy 共享池，直接用 ComfyUI 原生加载器拿 MODEL/CLIP/VAE。

    NPU 分支由 ZeroSDXLUNet 独立持有 FP16 常驻权重；这里的原生 MODEL 只服务
    KSampler 骨架与 GPU 负向/纯 GPU 分支（GPU 原生算力，不再走共享池 staging）。
    """
    import torch
    import folder_paths
    import comfy.sd
    import comfy.utils

    t0 = time.perf_counter()
    out = comfy.sd.load_checkpoint_guess_config(
        ckpt_path,
        output_vae=True,
        output_clip=True,
        output_clipvision=False,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
    )
    if out is None:
        raise RuntimeError("原生 MODEL/CLIP/VAE 加载失败：load_checkpoint_guess_config 返回 None")
    patcher, clip, vae, _clipvision = out[:4]
    if patcher is None or clip is None or vae is None:
        raise RuntimeError("原生 MODEL/CLIP/VAE 加载失败：checkpoint 缺少 MODEL/CLIP/VAE 权重")
    n_lora = 0
    for p, s in cfg.get("loras") or []:
        lora = comfy.utils.load_torch_file(p, safe_load=True)
        # legacy 池只合 UNet；CLIP 侧保持原始权重（strength_clip=0）以对齐口径。
        patcher, clip = comfy.sd.load_lora_for_models(patcher, clip, lora, float(s), 0.0)
        n_lora += 1
    if n_lora:
        _bake_lora_patches_into_model(patcher, log)
        try:
            del lora
        except NameError:
            pass
    try:
        clip._npux_ckpt_path = ckpt_path
        vae._npux_ckpt_path = ckpt_path
    except Exception:
        pass
    try:
        xpu_mb = round(torch.xpu.memory_allocated() / 1e6, 1)
    except Exception:
        xpu_mb = None
    info = {
        "backend": "zero-native-gpu",
        "loras_applied": n_lora,
        "meta_params_left": 0,
        "xpu_mem_after_load_mb": xpu_mb,
        "load_s": round(time.perf_counter() - t0, 2),
    }
    log(
        f"原生 GPU MODEL+CLIP+VAE 就绪 total={info['load_s']:.2f}s "
        f"loras={n_lora} xpu_mem_after={xpu_mb}MB"
    )
    return patcher, clip, vae, info


def init_runtime_from_config():
    """由 prestartup_script.py 调用；异常记录到状态与日志，不抛出以免拖垮 ComfyUI 启动。"""
    with _STATE_LOCK:
        if _STATE.get("initialized"):
            return _STATE
        _STATE["initialized"] = True
        _STATE["init_time_s"] = None
        t_all = time.perf_counter()
        try:
            cfg_path = find_config_path()
            _STATE["config_path"] = cfg_path
            if cfg_path is None:
                _STATE["error"] = "未找到 npux_config.json（可用环境变量 NPUX_PLUGIN_CONFIG 指定）"
                return _STATE
            cfg = load_config(cfg_path)
            _STATE["config"] = cfg
            _STATE["log_path"] = cfg["log_file"]
            if os.environ.get("NPUX_PLUGIN_DISABLE", "").lower() in ("1", "true", "yes", "on"):
                _STATE["error"] = "NPUX_PLUGIN_DISABLE 已设置，prestartup 跳过"
                plugin_log(_STATE["error"], cfg)
                return _STATE
            if not cfg.get("enabled", False):
                _STATE["error"] = "npux_config.json 中 enabled=false"
                plugin_log(_STATE["error"], cfg)
                return _STATE

            project_root = cfg.get("project_root")
            ckpt = cfg.get("checkpoint")
            index = cfg.get("index")
            zero_backend = cfg.get("npu_unet_backend") == "zero"
            if not project_root or not os.path.isdir(project_root):
                raise FileNotFoundError(f"project_root 不存在: {project_root}")
            if not ckpt or not os.path.isfile(ckpt):
                raise FileNotFoundError(f"checkpoint 不存在: {ckpt}")
            if not zero_backend and (not index or not os.path.isfile(index)):
                raise FileNotFoundError(f"index 不存在: {index}")
            for p, _s in cfg.get("loras") or []:
                if not os.path.isfile(p):
                    raise FileNotFoundError(f"LoRA 不存在: {p}")

            if project_root not in sys.path:
                sys.path.insert(0, project_root)

            plugin_log(
                f"prestartup init start pid={os.getpid()} python={sys.version.split()[0]} "
                f"backend={cfg.get('npu_unet_backend')} "
                f"checkpoint={os.path.basename(ckpt)} loras={len(cfg.get('loras') or [])} "
                f"transpose={cfg.get('transpose')}",
                cfg,
            )

            # 这里的 torch import 发生在任何 torch.xpu 初始化之前，这是必须的；
            # ComfyUI main.py 之后可能打印 "Torch already imported" 警告，不影响本插件。
            import torch  # noqa: F401
            if zero_backend:
                plugin_log(
                    f"prestartup torch cpu threads={torch.get_num_threads()} "
                    f"interop={torch.get_num_interop_threads()}",
                    cfg,
                )
                # zero-only：跳过 legacy DynamicUNetRuntime（5.1GB 池 / VCL 图 / pack /
                # prewarm），只读 header 构造懒建图的 ZeroSDXLUNet + 小 TE/LE 权重。
                # 关键：必须在 ComfyUI 触碰 torch.xpu 之前先构造 npux.zero.Runtime()
                # 加载带 ZE_extension_graph 的 NPU 驱动，否则 GPU 枚举后 NPU 会报
                # “没有找到带 ZE_extension_graph 的 NPU 驱动”。
                from npux.diffusion.zero_sdxl_unet import ZeroSDXLUNet
                from npux.hot_switch import HotSwitchState, RuntimeBundleCache
                from npux.zero import Runtime as ZeroRuntime

                t_drv = time.perf_counter()
                zero_runtime = ZeroRuntime()
                driver_s = time.perf_counter() - t_drv
                t_z0 = time.perf_counter()
                zero_unet = ZeroSDXLUNet(
                    ckpt,
                    loras=cfg.get("loras") or None,
                    weight_mode=cfg.get("zero_unet_weight_mode", "f16"),
                    attn_chunk_tokens=int(cfg.get("zero_attn_chunk_tokens", 2048)),
                    runtime=zero_runtime,
                    log=lambda m: plugin_log(m, cfg),
                )
                te, le = _load_te_le(ckpt)
                switch_state = HotSwitchState(active_path=ckpt)
                bundle_cache = RuntimeBundleCache(max_size=None, release=_release_bundle_cached)
                _STATE.update(
                    ready=True,
                    error=None,
                    rt=None,
                    thin=None,
                    pack=None,
                    te=te,
                    le=le,
                    active_ckpt=os.path.abspath(ckpt),
                    pool_generation=1,
                    bundle_cache=bundle_cache,
                    switch_state=switch_state,
                    zero_unet=zero_unet,
                    zero_unet_backend="zero",
                    zero_runtime=zero_runtime,
                    init_time_s=round(time.perf_counter() - t_all, 2),
                    pool_fill_s=0.0,
                    graph_load_s=0.0,
                    resident_count=0,
                    pool_bytes=0,
                )
                plugin_log(
                    f"zero UNet 就绪（zero-only 懒建图，无 legacy 池） "
                    f"mode={cfg.get('zero_unet_weight_mode', 'f16')} "
                    f"attn_chunk={cfg.get('zero_attn_chunk_tokens', 2048)} "
                    f"driver={driver_s:.2f}s init={time.perf_counter() - t_z0:.2f}s "
                    f"loras={len(zero_unet._loras or [])}",
                    cfg,
                )
                plugin_log(
                    f"prestartup READY zero-only total={_STATE['init_time_s']:.2f}s "
                    f"pool=0.0MB resident=0 lazy=0 backend=zero",
                    cfg,
                )
                return _STATE

            from npux.diffusion.dyn_runtime import DynamicUNetRuntime
            from npux.diffusion.unet import LabelEmb, TimestepEmb

            t0 = time.perf_counter()
            rt = DynamicUNetRuntime(
                ckpt,
                index,
                loras=cfg.get("loras") or None,
                log=lambda m: plugin_log(m, cfg),
                load_graphs=False,
                keep_heavy=bool(cfg.get("keep_heavy", False)),
                keep_segs=list(cfg.get("keep_segs") or []),
                transpose=bool(cfg.get("transpose", True)),
            )
            rt.load(with_graphs=True)

            # 通用 WeightPack + SegmentGraph 薄适配层：旧 index→带 skip 接线的通用
            # manifest，固化成 runtime_filled=True 的 pack；执行/前缀切分走通用 DAG。
            from npux.dynamic.sdxl_adapter import write_legacy_sdxl_pack
            from npux.dynamic.sdxl_thin import SDXLThinRuntime

            t_pack0 = time.perf_counter()
            pack_dir = cfg.get("pack_dir") or os.path.dirname(index)
            pack = write_legacy_sdxl_pack(
                index, pack_dir, ckpt_path=ckpt,
                log=lambda m: plugin_log(m, cfg),
            )
            pack_info = pack.validate()
            thin = SDXLThinRuntime(pack=pack, runtime=rt)
            pack_build_s = time.perf_counter() - t_pack0
            plugin_log(
                f"thin adapter ready: segments={len(thin.graph.seg_by_name)} "
                f"skips={len(thin.skip_order)} inputs={thin.inputs} outputs={thin.outputs} "
                f"runtime_filled={pack_info.get('runtime_filled')} "
                f"fingerprint={pack_info.get('fingerprint')} pack_build={pack_build_s:.2f}s",
                cfg,
            )

            n_pre = 0
            if cfg.get("prewarm", True):
                for _nm, net in rt.nets.items():
                    if net is None:
                        continue
                    net._ensure_pipeline()
                    net._exec_list()
                    n_pre += 1
                # 共享拓扑组（in4_tr/in5_tr）的图不在 rt.nets 里，单独预热
                for _gid, grp in getattr(rt, "_shared", {}).items():
                    g_ = grp.get("graph")
                    if g_ is None:
                        continue
                    g_._ensure_pipeline()
                    g_._exec_list()
                    n_pre += 1

            te, le = _load_te_le(ckpt)

            from npux.hot_switch import HotSwitchState, RuntimeBundleCache
            switch_state = HotSwitchState(active_path=ckpt)
            bundle_cache = RuntimeBundleCache(max_size=None, release=_release_bundle_cached)

            resident = (sum(1 for g_ in rt.nets.values() if g_ is not None)
                        + sum(1 for grp in getattr(rt, "_shared", {}).values()
                              if grp.get("graph") is not None))
            lazy = (sum(1 for g_ in rt.nets.values() if g_ is None)
                    + sum(1 for grp in getattr(rt, "_shared", {}).values()
                          if grp.get("graph") is None))

            # Z6：可选零编译 UNet 后端（legacy 默认不变）。构造只读 header/索引，
            # 分块图与权重转换延迟到首次采样前向（首次约 90s 建 80 块图）。
            zero_unet = None
            if cfg.get("npu_unet_backend") == "zero":
                from npux.diffusion.zero_sdxl_unet import ZeroSDXLUNet

                t_z0 = time.perf_counter()
                zero_unet = ZeroSDXLUNet(
                    ckpt,
                    loras=cfg.get("loras") or None,
                    weight_mode=cfg.get("zero_unet_weight_mode", "f16"),
                    attn_chunk_tokens=int(cfg.get("zero_attn_chunk_tokens", 2048)),
                    log=lambda m: plugin_log(m, cfg),
                )
                plugin_log(
                    f"zero UNet 就绪（懒建图） mode={cfg.get('zero_unet_weight_mode', 'f16')} "
                    f"attn_chunk={cfg.get('zero_attn_chunk_tokens', 2048)} "
                    f"init={time.perf_counter() - t_z0:.2f}s loras={len(zero_unet._loras or [])}",
                    cfg,
                )

            _STATE.update(
                ready=True,
                error=None,
                rt=rt,
                te=te,
                le=le,
                active_ckpt=os.path.abspath(ckpt),
                pool_generation=1,
                bundle_cache=bundle_cache,
                switch_state=switch_state,
                zero_unet=zero_unet,
                zero_unet_backend=cfg.get("npu_unet_backend", "legacy"),
                init_time_s=round(time.perf_counter() - t_all, 2),
                pool_fill_s=round(float(getattr(rt, "pool_fill_time", 0.0)), 2),
                graph_load_s=round(float(getattr(rt, "graph_load_time", 0.0)), 2),
                resident_count=resident,
                pool_bytes=int(getattr(rt, "total_bytes", 0)),
                pack=pack,
                thin=thin,
            )
            plugin_log(
                f"prestartup READY total={_STATE['init_time_s']:.2f}s "
                f"pool_fill={_STATE['pool_fill_s']:.2f}s graph_load={_STATE['graph_load_s']:.2f}s "
                f"resident={resident} lazy={lazy} "
                f"pool={_STATE['pool_bytes'] / 1e6:.1f}MB "
                f"dag_segments={len(thin.graph.seg_by_name)} pack_build={pack_build_s:.2f}s",
                cfg,
            )
        except Exception:
            err = traceback.format_exc()
            _STATE["ready"] = False
            _STATE["error"] = err
            plugin_log("prestartup FAILED:\n" + err)
        return _STATE


def _load_clip_vae_without_unet(ckpt_path, log=None):
    """只实读 conditioner / first_stage_model / denoiser 小键，UNet 键用 meta 占位。

    避免为了拿 CLIP/VAE 又把 5.1GB UNet 读进 CPU；返回 ``(clip, vae)``。
    """
    import torch
    import folder_paths
    import comfy.sd
    from safetensors import safe_open

    log = log or (lambda m: plugin_log(m))
    actual_prefixes = ("conditioner.", "first_stage_model.", "denoiser.")
    t0 = time.perf_counter()
    sd = {}
    n_actual = 0
    actual_bytes = 0
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        metadata = f.metadata()
        for k in f.keys():
            if k.startswith(actual_prefixes):
                t = f.get_tensor(k)
                sd[k] = t
                n_actual += 1
                actual_bytes += int(t.numel() * t.element_size())
            else:
                sl = f.get_slice(k)
                sd[k] = torch.empty(
                    sl.get_shape(), dtype=_torch_dtype(sl.get_dtype(), torch), device="meta"
                )
    out = comfy.sd.load_state_dict_guess_config(
        sd,
        output_vae=True,
        output_clip=True,
        output_clipvision=False,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        output_model=False,
        metadata=metadata,
    )
    if out is None:
        raise RuntimeError("CLIP/VAE 加载失败：load_state_dict_guess_config 返回 None")
    _model, clip, vae, _clipvision = out
    if clip is None:
        raise RuntimeError("CLIP/VAE 加载失败：checkpoint 中没有 CLIP 权重")
    if vae is None:
        raise RuntimeError("CLIP/VAE 加载失败：checkpoint 中没有 VAE 权重")
    # 供设备选择节点在 NPU 模式下接管 CLIP/VAE 时定位原始权重文件
    try:
        clip._npux_ckpt_path = ckpt_path
        vae._npux_ckpt_path = ckpt_path
    except Exception:
        pass
    del sd
    gc.collect()
    log(
        f"CLIP/VAE 已加载（跳过 UNet）: actual_keys={n_actual} "
        f"{actual_bytes / 1e6:.1f}MB in {time.perf_counter() - t0:.2f}s"
    )
    return clip, vae


def _refresh_te_le(ckpt_path):
    """热切换时把池外的 time_embed / label_emb 小权重原地刷新为新 checkpoint 的值。

    原地 copy_ 保持对象身份不变，已捕获 te/le 引用的 NPU hook 继续有效。
    """
    te = _STATE.get("te")
    le = _STATE.get("le")
    if te is None or le is None:
        return
    import torch
    from safetensors import safe_open

    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        g = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()  # noqa: E731
        pairs = [
            (te.l0.weight, g("time_embed.0.weight")),
            (te.l0.bias, g("time_embed.0.bias")),
            (te.l2.weight, g("time_embed.2.weight")),
            (te.l2.bias, g("time_embed.2.bias")),
            (le.l0.weight, g("label_emb.0.0.weight")),
            (le.l0.bias, g("label_emb.0.0.bias")),
            (le.l2.weight, g("label_emb.0.2.weight")),
            (le.l2.bias, g("label_emb.0.2.bias")),
        ]
    with torch.no_grad():
        for dst, src in pairs:
            dst.data.copy_(src.to(device=dst.device, dtype=dst.dtype))


def _release_bundle(bundle):
    """释放被淘汰 bundle 占用的 NPU 资源：CLIP 适配器图/host 池 + VAE runner 缓存。"""
    if not bundle:
        return
    try:
        _patcher, clip, vae, _info = bundle
    except Exception:
        return
    try:
        from npux_npu_clip import release_npu_clip
        release_npu_clip(clip)
    except Exception:
        pass
    try:
        from npux_npu_vae import release_vae_ckpt
        release_vae_ckpt(getattr(vae, "_npux_ckpt_path", None))
    except Exception:
        pass


def _release_bundle_cached(key, bundle):
    """RuntimeBundleCache 的 release 回调（key 为归一化 checkpoint 键）。"""
    _release_bundle(bundle)


def _evict_bundles(keep=None):
    """按 NPUX_BUNDLE_CACHE（默认 2）做 LRU 淘汰（核心 RuntimeBundleCache）。"""
    cache = _STATE.get("bundle_cache")
    if cache is None:
        return []
    evicted = cache.evict(keep)
    for k in evicted:
        plugin_log(f"bundle evict: {os.path.basename(k)} (cache max={cache.limit(keep)})")
    return evicted


def _hot_switch_zero_only(ckpt_path, log):
    """zero-only 模式的 checkpoint 切换：重建 ZeroSDXLUNet + 刷新 TE/LE，无共享池。"""
    from npux.diffusion.zero_sdxl_unet import ZeroSDXLUNet

    cfg = _STATE.get("config") or {}
    state = _STATE.get("switch_state")
    driver = _STATE.get("zero_runtime")
    if driver is None:
        from npux.zero import Runtime as ZeroRuntime

        driver = ZeroRuntime()
        with _STATE_LOCK:
            _STATE["zero_runtime"] = driver
    t0 = time.perf_counter()
    new_zero = ZeroSDXLUNet(
        ckpt_path,
        loras=cfg.get("loras") or None,
        weight_mode=cfg.get("zero_unet_weight_mode", "f16"),
        attn_chunk_tokens=int(cfg.get("zero_attn_chunk_tokens", 2048)),
        runtime=driver,
        log=log,
    )
    try:
        _refresh_te_le(ckpt_path)
    except Exception:
        try:
            new_zero.close()
        except Exception:
            pass
        raise
    with _STATE_LOCK:
        old_zero = _STATE.get("zero_unet")
        _STATE["zero_unet"] = new_zero
        _STATE["active_ckpt"] = os.path.abspath(ckpt_path)
        if state is not None:
            snap = state.commit(
                ckpt_path,
                elapsed_s=time.perf_counter() - t0,
                info={"backend": "zero-only", "loras": len(cfg.get("loras") or [])},
            )
            _STATE["pool_generation"] = snap["generation"]
            _STATE["switch_count"] = snap["switch_count"]
            _STATE["last_switch_s"] = snap["last_switch_s"]
        else:
            _STATE["pool_generation"] = int(_STATE.get("pool_generation") or 0) + 1
            _STATE["switch_count"] = int(_STATE.get("switch_count") or 0) + 1
            _STATE["last_switch_s"] = round(time.perf_counter() - t0, 2)
        _STATE["pool_fill_s"] = 0.0
    if old_zero is not None:
        try:
            old_zero.close()
        except Exception:
            pass
    log(
        f"hot-switch: zero-only 已切到 {os.path.basename(ckpt_path)} "
        f"({time.perf_counter() - t0:.2f}s，无 legacy 池，懒重建图)"
    )


def _hot_switch_pool(ckpt_path, log):
    """把共享池权重原地换成新 checkpoint（同拓扑、零编译、不重建 NPU 图）。

    核心逻辑走项目级 ``npux.hot_switch.switch_unet_weights``（npu_lock 串行、
    池外 TE/LE 刷新、失败回滚），插件只负责同步 ``_STATE`` 与日志。
    """
    from npux.hot_switch import switch_unet_weights

    cfg = _STATE.get("config") or {}
    rt = _STATE.get("rt")
    if rt is None:
        if cfg.get("npu_unet_backend") == "zero":
            return _hot_switch_zero_only(ckpt_path, log)
        raise RuntimeError("NPUX 共享池运行时未就绪")
    log(
        f"hot-switch: 开始切权重 {os.path.basename(ckpt_path)} "
        f"(零编译：模板/NPU 图复用，原地重灌 {(_STATE.get('pool_bytes') or 0) / 1e6:.1f}MB 共享池)..."
    )
    state = _STATE.get("switch_state")
    t0 = time.perf_counter()
    info = switch_unet_weights(
        rt,
        ckpt_path,
        loras=cfg.get("loras") or None,
        extra_refresh=_refresh_te_le,
        state=state,
        lock=_STATE["npu_lock"],
        log=log,
    )
    t_refill = time.perf_counter() - t0
    with _STATE_LOCK:
        _STATE["active_ckpt"] = info.get("active_ckpt") or os.path.abspath(ckpt_path)
        if state is not None:
            snap = state.snapshot()
            _STATE["pool_generation"] = snap["generation"]
            _STATE["switch_count"] = snap["switch_count"]
            _STATE["last_switch_s"] = snap["last_switch_s"]
        else:
            _STATE["pool_generation"] = int(_STATE.get("pool_generation") or 0) + 1
            _STATE["switch_count"] = int(_STATE.get("switch_count") or 0) + 1
            _STATE["last_switch_s"] = round(t_refill, 2)
        _STATE["pool_fill_s"] = round(float(info.get("fill_s", t_refill)), 2)
        old_zero = _STATE.get("zero_unet") if cfg.get("npu_unet_backend") == "zero" else None
    if cfg.get("npu_unet_backend") == "zero":
        from npux.diffusion.zero_sdxl_unet import ZeroSDXLUNet

        new_zero = ZeroSDXLUNet(
            ckpt_path,
            loras=cfg.get("loras") or None,
            weight_mode=cfg.get("zero_unet_weight_mode", "f16"),
            attn_chunk_tokens=int(cfg.get("zero_attn_chunk_tokens", 2048)),
            log=log,
        )
        with _STATE_LOCK:
            _STATE["zero_unet"] = new_zero
        if old_zero is not None:
            try:
                old_zero.close()
            except Exception:
                pass
        log(f"hot-switch: zero UNet 已切到新 checkpoint（懒重建图）")
    log(
        f"hot-switch: 共享池已就地切到 {os.path.basename(ckpt_path)} "
        f"refill={info.get('fill_s')}s weights={info.get('n_weights')} lora_hits={info.get('lora_hits')} "
        f"（模板与 NPU 图全部复用，未编译任何 blob）"
    )


def _same_ckpt_path(path_a, path_b):
    """判断两个 checkpoint 路径是否指向同一文件（同文件不同盘符/短路径不误触发重灌）。"""
    if not path_a or not path_b:
        return False
    try:
        if os.path.exists(path_a) and os.path.exists(path_b):
            return os.path.samefile(path_a, path_b)
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(path_a)) == os.path.normcase(os.path.abspath(path_b))


def load_model_bundle(ckpt_path, log=None):
    """取共享池 + 构建/缓存 ComfyUI MODEL(meta 池加载器) + CLIP + VAE。

    与配置不同的同拓扑 checkpoint 不再报错：先把共享权重池原地重灌为新权重
    （零编译，模板/NPU 图全部复用），再按需构建该 checkpoint 的 MODEL/CLIP/VAE
    并按 LRU 缓存（NPUX_BUNDLE_CACHE，默认 2：当前 + 上一个）。
    """
    with _SWITCH_LOCK:
        if not _STATE.get("ready"):
            raise RuntimeError(runtime_error_message())
        cfg = _STATE.get("config") or {}
        log = log or (lambda m: plugin_log(m, cfg))
        actual = os.path.abspath(ckpt_path)
        key = os.path.normcase(actual)
        state = _STATE.get("switch_state")
        active = state.active_path if state is not None else _STATE.get("active_ckpt")
        same_active = bool(active) and _same_ckpt_path(actual, active)
        if not same_active:
            try:
                _hot_switch_pool(actual, log)
            except Exception as e:
                raise RuntimeError(
                    f"NPUX 热切换 checkpoint 失败（共享池保持原权重 "
                    f"{os.path.basename(active or '')}）：{e}"
                ) from e

        cache = _STATE.get("bundle_cache")
        if cache is None:
            from npux.hot_switch import RuntimeBundleCache
            cache = RuntimeBundleCache(max_size=None, release=_release_bundle_cached)
            _STATE["bundle_cache"] = cache
        cache.set_active(key)
        bundle = cache.get(key)
        if bundle is not None:
            log(
                f"MODEL+CLIP+VAE 复用缓存 bundle: {os.path.basename(actual)} "
                f"(active={os.path.basename(_STATE.get('active_ckpt') or '')})"
            )
            return bundle

        t0 = time.perf_counter()
        if _STATE.get("rt") is None:
            patcher, clip, vae, info = _load_native_model_bundle(actual, cfg, log)
            log(
                f"zero-only 原生模型加载完成 {time.perf_counter() - t0:.2f}s "
                f"(backend={info.get('backend')} loras={info.get('loras_applied')} "
                f"xpu_mem_after={info.get('xpu_mem_after_load_mb')}MB)"
            )
            if cfg.get("warmup_gpu", False):
                log("zero-only 原生 MODEL：由 ComfyUI/XPU 首次采样自行加载权重，跳过 legacy 池 warmup_gpu")
        else:
            from npux.dynamic.comfy_loader import load_sdxl_unet_from_pool

            patcher, unet, info = load_sdxl_unet_from_pool(
                _STATE["rt"], actual, log=log
            )
            log(
                f"池加载器完成 {time.perf_counter() - t0:.2f}s "
                f"(meta_left={info.get('meta_params_left')} extra_params={info.get('extra_params_replaced')} "
                f"extra={info.get('extra_bytes_loaded', 0) / 1e6:.1f}MB "
                f"xpu_mem_after={info.get('xpu_mem_after_load_mb')}MB)"
            )
            if cfg.get("warmup_gpu", False):
                _start_gpu_warmup(patcher, unet, cfg, log)
            clip, vae = _load_clip_vae_without_unet(actual, log=log)
        _STATE["native_clip"] = clip
        _install_native_clip_lazy_reload(clip, log)
        bundle = (patcher, clip, vae, info)
        evicted = cache.put(key, bundle)
        for vk in evicted:
            log(f"bundle evict: {os.path.basename(vk)} (cache max={cache.limit()})")
        log(
            f"MODEL+CLIP+VAE 就绪 total={time.perf_counter() - t0:.2f}s "
            f"active_ckpt={os.path.basename(actual)}"
        )
        return bundle


def _start_gpu_warmup(patcher, unet, cfg, log):
    """在加载器返回后、首次采样前，后台线程先跑一遍完整 UNet 预热 GPU 内核。

    首步负向 GPU 分支冷启动约 14.7s（稳态 8.15s），多出的 ~6.5s 是 XPU 首次
    执行各块 kernel 的开销；这段预热与 ComfyUI 后续的 CLIP 文本编码/排队重叠，
    不占采样计时。hook 进入采样前会 join 该线程确保 GPU 空闲。
    """
    import threading

    with _STATE_LOCK:
        old = _STATE.get("gpu_warmup")
        if old is not None:
            return
        rec = {"thread": None, "err": None, "ok": False, "dt": None}
        _STATE["gpu_warmup"] = rec

    def worker():
        t0 = time.perf_counter()
        rec["tid"] = threading.get_ident()
        try:
            import torch
            dev = getattr(patcher, "load_device", None) or torch.device("xpu")
            # 预热输入的 dtype 必须跟实际权重一致：--bf16-unet 时权重是 bf16，
            # 而 patcher.get_dtype_inference() 仍返回 fp16，直接喂 fp16 输入会在
            # 第一层 Linear 报 "mat1 and mat2 must have the same dtype"。
            dtype = None
            try:
                dtype = next(unet.parameters()).dtype
            except Exception:
                dtype = None
            if dtype is None or not getattr(dtype, "is_floating_point", False):
                dtype = None
                fn = getattr(patcher, "get_dtype_inference", None)
                if callable(fn):
                    try:
                        dtype = fn()
                    except Exception:
                        dtype = None
                if dtype is None:
                    dtype = torch.float16
            lat_h = int(cfg.get("latent_height", 240))
            lat_w = int(cfg.get("latent_width", 135))
            with torch.no_grad():
                x = torch.zeros((1, 4, lat_h, lat_w), device=dev, dtype=dtype)
                t = torch.tensor([999.0], device=dev, dtype=torch.float32)
                ctx = torch.zeros((1, 77, 2048), device=dev, dtype=dtype)
                y = torch.zeros((1, 2816), device=dev, dtype=dtype)
                out = unet(x, t, ctx, y)
                try:
                    torch.xpu.synchronize()
                except Exception:
                    pass
                del out
            rec["ok"] = True
            rec["dt"] = round(time.perf_counter() - t0, 2)
            log(f"GPU warmup done in {rec['dt']:.2f}s")
        except Exception as e:  # noqa: BLE001
            rec["err"] = repr(e)
            rec["dt"] = round(time.perf_counter() - t0, 2)
            log(f"GPU warmup FAILED after {rec['dt']:.2f}s: {e!r}")

    th = threading.Thread(target=worker, name="npux-gpu-warmup", daemon=True)
    rec["thread"] = th
    orig_fwd = getattr(unet, "forward", None)
    if orig_fwd is not None:
        def guarded_forward(x, *args, **kwargs):
            # 任何非预热线程的 UNet 调用（如纯 GPU 模式直接进 KSampler）先等预热完成，
            # 避免共享 staging scratch 被两路前向同时改写。
            if threading.get_ident() != rec.get("tid"):
                _wait_gpu_warmup(log)
            return orig_fwd(x, *args, **kwargs)
        unet.forward = guarded_forward
    log("GPU warmup started (background)")
    th.start()


def _wait_gpu_warmup(log=None):
    with _STATE_LOCK:
        rec = _STATE.get("gpu_warmup")
    if not rec:
        return 0.0
    th = rec.get("thread")
    t0 = time.perf_counter()
    if th is not None and th.is_alive():
        th.join()
    dt = time.perf_counter() - t0
    if dt > 0.05 and log:
        log(f"GPU warmup join waited {dt:.2f}s (ok={rec.get('ok')} err={rec.get('err')})")
    return dt


def _install_native_clip_lazy_reload(clip, log=None):
    """给原生 CLIP 装上采样期彻底释放 + 下次编码按需重载的薄包装。

    XPU 共享显存与主机物理内存是同一块 RAM，仅 detach 到 CPU 并不会释放物理内存；
    这里在采样前把 CLIP 权重整个丢弃（保留 tokenizer 和 clip 对象身份），下次
    CLIPTextEncode 调用 encode_from_tokens* 时从 checkpoint 重新构建 CLIP。
    """
    if clip is None or getattr(clip, "_npux_lazy_reload_installed", False):
        return
    try:
        import functools
        import types

        ckpt_path = getattr(clip, "_npux_ckpt_path", None)
        if not ckpt_path:
            return
        state = getattr(clip, "_npux_lazy_state", None)
        if not isinstance(state, dict):
            state = {
                "released": bool(getattr(clip, "_npux_released", False)),
                "owner": clip,
            }
            clip._npux_lazy_state = state

        def _ensure_loaded(target, mode=None, attach=True):
            if not state.get("released", False):
                return
            import time as _time
            import folder_paths
            import comfy.sd

            t0 = _time.perf_counter()
            target_ckpt = getattr(target, "_npux_ckpt_path", None) or ckpt_path
            new_out = comfy.sd.load_checkpoint_guess_config(
                target_ckpt,
                output_vae=False,
                output_clip=True,
                output_clipvision=False,
                embedding_directory=folder_paths.get_folder_paths("embeddings"),
                output_model=False,
            )
            new_clip = new_out[1] if new_out is not None else None
            if new_clip is None:
                raise RuntimeError("CLIP lazy reload 失败：checkpoint 中没有 CLIP 权重")
            target.cond_stage_model = new_clip.cond_stage_model
            target.patcher = new_clip.patcher
            target._npux_released = False
            owner = state.get("owner")
            if owner is not None and owner is not target:
                owner.cond_stage_model = new_clip.cond_stage_model
                owner.patcher = new_clip.patcher
                owner._npux_released = False
            state["released"] = False
            want_mode = (
                mode or getattr(target, "_npux_device_mode", None)
                or state.get("device_mode")
            )
            if want_mode:
                state["device_mode"] = want_mode
            n_att = 0
            # Z19：NPU 模式下重载出的新 cond_stage_model 没有 adapter；按
            # target/state 记录的模式重新挂上，避免下一 prompt 静默退回 CPU。
            # enable_npu_clip 自己会重挂，传 attach=False 防止重复调用。
            if attach and want_mode in ("NPU only", "NPU+GPU"):
                try:
                    from npux_npu_clip import attach_npu_clip_adapters
                    n_att = attach_npu_clip_adapters(target, want_mode)
                except Exception as e:  # noqa: BLE001
                    if log:
                        log(f"native CLIP 重载后重挂 NPU adapter 失败: {e!r}")
            if log:
                extra = f"，重挂 NPU adapter {n_att} 个" if n_att else ""
                log(
                    f"native CLIP 按需重载完成 {_time.perf_counter() - t0:.2f}s"
                    f"（mode={want_mode or 'n/a'}{extra}）"
                )

        orig_sched = clip.encode_from_tokens_scheduled
        orig_tok = clip.encode_from_tokens
        cls = type(clip)
        sched_cls = getattr(cls, "encode_from_tokens_scheduled", None)
        tok_cls = getattr(cls, "encode_from_tokens", None)

        def _rebind(target):
            """把 wrapper 绑定到指定 CLIP 对象；浅拷贝 clone 必须重绑到 clone 自身。

            否则 wrapper 闭包里的原始 bound method 会让 clone 走回原 CLIP 的
            load_model（把已搬到 CPU f16 的权重重新搬上 XPU），NPU adapter 导出
            时就会因模块在 XPU 上而失败。
            """
            if sched_cls is not None and tok_cls is not None:
                def _sched(tokens, *args, **kwargs):
                    return sched_cls(target, tokens, *args, **kwargs)

                def _tok(tokens, *args, **kwargs):
                    return tok_cls(target, tokens, *args, **kwargs)
            else:
                _sched = orig_sched
                _tok = orig_tok

            def _wrapped_sched(tokens, *args, **kwargs):
                _ensure_loaded(target)
                return _sched(tokens, *args, **kwargs)

            def _wrapped_tok(tokens, *args, **kwargs):
                _ensure_loaded(target)
                return _tok(tokens, *args, **kwargs)

            def _lazy_ensure(mode=None, attach=True):
                return _ensure_loaded(target, mode=mode, attach=attach)

            target.encode_from_tokens_scheduled = _wrapped_sched
            target.encode_from_tokens = _wrapped_tok
            target._npux_lazy_ensure_loaded = _lazy_ensure
            target._npux_lazy_reload_installed = True
            target._npux_lazy_state = state

        _rebind(clip)
        clip._npux_lazy_rebind = _rebind
    except Exception as e:  # noqa: BLE001
        if log:
            log(f"native CLIP lazy reload 安装失败（保留原行为）: {e!r}")


def _should_offload_native_clip_for_sampling(cfg, step):
    """采样首步前是否释放原生 CLIP。

    Z39 默认 hybrid_clip_backend=gpu 不释放：CLIP 常驻 XPU（~1.6GB）可避免换提示词
    时 4s 级重载；仅显式 npu 时默认采样前释放。显式配置
    offload_native_clip_for_sampling 时以显式值为准。
    """
    if int(step) != 0:
        return False
    v = cfg.get("offload_native_clip_for_sampling", None)
    if v is None:
        v = str(cfg.get("hybrid_clip_backend", "gpu")) == "npu"
    return bool(v)


def _offload_native_clip_for_sampling(log=None):
    """采样前彻底释放原生 CLIP 权重（~1.6GB  XPU 共享内存 + 主机副本）。

    文本编码完成后 CLIP 在采样阶段不再使用；调用前已安装 lazy reload 包装，
    下一次文本编码会从 checkpoint 按需重建 CLIP。失败时退回 detach→CPU。
    """
    clip = _STATE.get("native_clip")
    if clip is None:
        return 0.0
    try:
        import gc
        import torch
        patcher = getattr(clip, "patcher", None)
        cond = getattr(clip, "cond_stage_model", None)
        if patcher is None or cond is None:
            return 0.0
        p = next(iter(cond.parameters()), None)
        if p is None or str(p.device).split(":")[0] == "cpu":
            return 0.0
        t0 = time.perf_counter()
        if getattr(clip, "_npux_lazy_reload_installed", False):
            try:
                patcher.detach(unpatch_all=True)
                clip.cond_stage_model = None
                clip.patcher = None
                clip._npux_released = True
                state = getattr(clip, "_npux_lazy_state", None)
                if isinstance(state, dict):
                    state["released"] = True
                gc.collect()
                try:
                    torch.xpu.empty_cache()
                except Exception:
                    pass
                from npux.diffusion.zero_sdxl_unet import _trim_working_set
                _trim_working_set()
                dt = time.perf_counter() - t0
                if log:
                    log(f"native CLIP release-all + xpu.empty_cache + trim {dt:.2f}s")
                return dt
            except Exception as e:  # noqa: BLE001
                if log:
                    log(f"native CLIP release-all 失败，回退 detach: {e!r}")
        patcher.detach(unpatch_all=True)
        try:
            torch.xpu.empty_cache()
        except Exception:
            pass
        dt = time.perf_counter() - t0
        if log:
            log(f"native CLIP offload→CPU + xpu.empty_cache {dt:.2f}s")
        return dt
    except Exception as e:  # noqa: BLE001
        if log:
            log(f"native CLIP offload skipped: {e!r}")
        return 0.0


def _extract_cond_arrays(cond_list):
    """从 ComfyUI processed cond 列表里取 SDXL 的 c_crossattn / y 作为 numpy f32。

    只接受最简单的单条、batch=1、无 area/mask 的文本条件；其他情况返回 None，
    调用方回退到普通 GPU calc_cond_batch。
    """
    if not cond_list or not isinstance(cond_list, list) or len(cond_list) != 1:
        return None
    cd = cond_list[0]
    if not isinstance(cd, dict):
        return None
    mc = cd.get("model_conds")
    if not isinstance(mc, dict):
        return None
    cc_obj = mc.get("c_crossattn")
    y_obj = mc.get("y")
    if cc_obj is None or y_obj is None:
        return None
    ctx_t = getattr(cc_obj, "cond", None)
    y_t = getattr(y_obj, "cond", None)
    if ctx_t is None or y_t is None:
        return None
    if not hasattr(ctx_t, "detach") or not hasattr(y_t, "detach"):
        return None
    if tuple(ctx_t.shape) != (1, 77, 2048) or tuple(y_t.shape) != (1, 2816):
        return None
    ctx_np = ctx_t.detach().float().cpu().contiguous().numpy().astype("float32", copy=True)
    y_np = y_t.detach().float().cpu().contiguous().numpy().astype("float32", copy=True)
    return ctx_np, y_np


def _pad8_cpu(x):
    import torch
    _b, _c, h, w = x.shape
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    if (ph, pw) == (h, w):
        return x
    return torch.nn.functional.pad(x, (0, pw - w, 0, ph - h))


def _resolve_unet(model_i):
    """从 sampler hook 拿到的 model 对象里取出 UNetModel。"""
    unet = getattr(model_i, "diffusion_model", None)
    if unet is not None:
        return unet
    inner = getattr(model_i, "model", None)
    if inner is not None:
        unet = getattr(inner, "diffusion_model", None)
        if unet is not None:
            return unet
    if hasattr(model_i, "get_model_object"):
        try:
            unet = model_i.get_model_object("diffusion_model")
            if unet is not None:
                return unet
        except Exception:
            pass
    raise RuntimeError(f"无法从 {type(model_i).__name__} 解析 diffusion_model")


def _gpu_suffix_from_prefix(model_i, x, t_val, cond_pos, h_np, hs_np, lat_h, lat_w,
                            stage="middle", from_zero=False):
    """接手 NPU prefix 的 (h, hs_remaining)，在 GPU 上跑剩余 middle/output_blocks + out，返回 eps f32。

    输入 h/hs 在 NPU 内部转置 + pad8 的激活空间：legacy 共享池的 3x3 权重也已
    空间转置，可直接交给 GPU 后缀；zero 后端的 ``ZeroSDXLUNet`` 内部同样在转置
    空间计算，但原生 GPU MODEL 是标准空间权重，``from_zero=True`` 时需把每个
    激活转置回标准 (H,W) 再送入 ``unet``，输出裁回原始 latent 且无需再转置。
    context/y 直接用 hook 里已处理好的正向 cond 张量；
    ``stage="input"`` 表示 NPU 停在 input_blocks 之后（h 为 input_blocks 输出，
    尚未过 middle_block），先补跑 GPU middle_block；``stage="input_blocks.<k>"``
    表示 NPU 停在 input_blocks.k 之后，GPU 先续跑剩余 input_blocks k+1..8
    并补 skip 栈，再跑 middle+output；``stage="middle"`` 表示 NPU 已跑完
    middle_block（或更后面的 output_blocks，由 len(hs) 决定起点）。
    """
    import numpy as np
    import torch
    from comfy.ldm.modules.diffusionmodules.openaimodel import (
        forward_timestep_embed,
        timestep_embedding,
    )

    def _to_std(a):
        arr = np.ascontiguousarray(a, dtype=np.float32)
        if from_zero:
            arr = np.ascontiguousarray(arr.transpose(0, 1, 3, 2))
        return arr

    unet = _resolve_unet(model_i)
    dtype = None
    fn = getattr(model_i, "get_dtype_inference", None)
    if callable(fn):
        try:
            dtype = fn()
        except Exception:
            dtype = None
    if dtype is None:
        dtype = getattr(unet, "dtype", None) or torch.float16
    dev = x.device
    cd = cond_pos[0] if isinstance(cond_pos, list) else cond_pos
    mc = cd["model_conds"]
    ctx_t = mc["c_crossattn"].cond.to(device=dev, dtype=dtype)
    y_t = mc["y"].cond.to(device=dev, dtype=dtype)

    with torch.no_grad():
        h = torch.from_numpy(_to_std(h_np)).to(device=dev, dtype=dtype)
        hs = [
            torch.from_numpy(_to_std(a)).to(device=dev, dtype=dtype)
            for a in hs_np
        ]
        n_out = len(unet.output_blocks)
        timesteps = torch.tensor([float(t_val)], device=dev, dtype=torch.float32)
        t_emb = timestep_embedding(
            timesteps, unet.model_channels, repeat_only=False
        ).to(dtype=dtype)
        emb = unet.time_embed(t_emb)
        if getattr(unet, "num_classes", None) is not None:
            emb = emb + unet.label_emb(y_t)
        transformer_options = {"original_shape": list(h.shape), "transformer_index": 0}
        stage_s = str(stage).strip().lower().replace(" ", "")
        input_blk = None
        if stage_s.startswith("input_blocks."):
            head = stage_s[len("input_blocks."):].split(".", 1)[0]
            if head.isdigit():
                input_blk = int(head)
        if input_blk is not None:
            # NPU 停在 input_blocks.<k> 之后：GPU 先续跑剩余 input_blocks
            # k+1..8 并逐个补进 skip 栈，再走 middle/output。所有 skip 与
            # 主干激活都已转回标准 (H, W) 空间，可直接交给原生 GPU UNet。
            in_blocks = getattr(unet, "input_blocks", None)
            if in_blocks is None or not 0 <= input_blk < len(in_blocks):
                raise RuntimeError(
                    f"GPU suffix input_blocks 下标非法: {input_blk} / "
                    f"{None if in_blocks is None else len(in_blocks)}"
                )
            for idx in range(input_blk + 1, len(in_blocks)):
                transformer_options["block"] = ("input", idx)
                h = forward_timestep_embed(
                    in_blocks[idx], h, emb, ctx_t, transformer_options)
                hs.append(h)
        start_block = n_out - len(hs)
        if start_block < 0 or len(hs) > n_out:
            raise RuntimeError(
                f"NPU prefix skips={len(hs)} 与 UNet output_blocks={n_out} 不匹配"
            )
        if input_blk is not None or stage_s in (
                "input", "inputs", "in", "input_blocks"):
            transformer_options["block"] = ("middle", 0)
            if getattr(unet, "middle_block", None) is not None:
                h = forward_timestep_embed(
                    unet.middle_block, h, emb, ctx_t, transformer_options)
        for idx in range(start_block, n_out):
            module = unet.output_blocks[idx]
            transformer_options["block"] = ("output", idx)
            hsp = hs.pop()
            h = torch.cat([h, hsp], dim=1)
            output_shape = hs[-1].shape if len(hs) > 0 else None
            h = forward_timestep_embed(
                module, h, emb, ctx_t, transformer_options, output_shape
            )
        h = h.type(dtype)
        out = unet.out(h)
        if from_zero:
            eps = out[:, :, :lat_h, :lat_w].contiguous().float()
        else:
            eps = out[:, :, :lat_w, :lat_h].transpose(-1, -2).contiguous().float()
        if tuple(eps.shape) != (1, 4, lat_h, lat_w):
            raise RuntimeError(f"GPU suffix eps shape 异常: {tuple(eps.shape)}")
        return eps


def _zero_unet_eps(zero_unet, xc_np, emb_np, ctx_np, lat_h, lat_w):
    """调用 ZeroSDXLUNet 算 eps；输入标准 latent 空间，输出标准 NCHW f32 tensor。"""
    import numpy as np
    import torch

    out = zero_unet.forward(xc_np, emb_np, ctx_np)
    arr = np.ascontiguousarray(out, dtype=np.float32)
    if tuple(arr.shape) != (1, 4, int(lat_h), int(lat_w)):
        raise RuntimeError(
            f"zero UNet eps shape 异常: {arr.shape} != "
            f"{(1, 4, int(lat_h), int(lat_w))}")
    return torch.from_numpy(arr).float()


def make_npu_hook(parallel=True, log=None):
    """构造 sampler_calc_cond_batch_function hook。

    legacy 后端只处理 SDXL 1080x1920（latent 240x135）、batch=1 的单条文本 cond；
    zero 后端（npu_unet_backend=zero）支持任意 latent 尺寸与任意 context 长度；
    遇到不支持的结构仍记录日志并回退普通 GPU calc_cond_batch。
    """
    with _STATE_LOCK:
        if not _STATE.get("ready"):
            raise RuntimeError(runtime_error_message())
        cfg = dict(_STATE.get("config") or {})
        rt = _STATE.get("rt")
        thin = _STATE.get("thin")
        te = _STATE["te"]
        le = _STATE["le"]
        npu_lock = _STATE["npu_lock"]
        zero_enabled = str(cfg.get("npu_unet_backend", "legacy")) == "zero"
        if zero_enabled and _STATE.get("zero_unet") is None:
            raise RuntimeError("npu_unet_backend=zero 但 zero_unet 未初始化")
        if not zero_enabled and rt is None:
            raise RuntimeError("legacy 后端需要共享池运行时，但 rt 未初始化")

    log = log or (lambda m: plugin_log(m, cfg))
    lat_h = int(cfg.get("latent_height", 240))
    lat_w = int(cfg.get("latent_width", 135))
    hybrid_cfg = bool(cfg.get("hybrid_positive", False))
    if zero_enabled:
        # zero 后端用独立的切分点配置（默认 input：NPU 只跑 input_blocks，
        # GPU 接手 middle+全部 output_blocks+out；input 档在 1024/1080 实测都
        # 比 mid 更快，因为 NPU 的 output 段占全图 ~57%）；legacy 的 out1 口径保持不变。
        hybrid_stop_after = str(
            cfg.get("zero_hybrid_stop_after", "input_blocks.3")
            or "input_blocks.3")
        hybrid_first_stop_after = str(
            cfg.get("zero_hybrid_first_stop_after", "") or "")
    else:
        hybrid_stop_after = str(cfg.get("hybrid_stop_after", "out1") or "out1")
        hybrid_first_stop_after = str(cfg.get("hybrid_first_stop_after", "") or "")
    step_holder = {"i": 0}

    def hook(call_args):
        import numpy as np
        import torch
        import comfy.samplers

        conds = call_args.get("conds")
        x = call_args.get("input")
        sigma = call_args.get("sigma")
        model_i = call_args.get("model")
        mo = call_args.get("model_options") or {}

        step = step_holder["i"]
        step_holder["i"] = step + 1

        # 确保加载阶段后台发起的 GPU 预热已结束，避免与首步 GPU 负向争用/并发
        _wait_gpu_warmup(log)

        # 采样阶段原生 CLIP 不再使用：默认（NPU CLIP 模式）释放其 XPU/主机权重
        # （原生 CPU 权重可由 lazy reload 在下次文本编码时按需重建），给 ZeroSDXLUNet
        # 让出内存；hybrid_clip_backend=gpu 时默认保留常驻以免换提示词重载。
        if (zero_enabled
                and _should_offload_native_clip_for_sampling(cfg, step)):
            if _offload_native_clip_for_sampling(log) > 0.0:
                zu = _STATE.get("zero_unet")
                if zu is not None and not getattr(zu, "_weights_f16", None):
                    try:
                        from npux.diffusion.zero_sdxl_unet import _trim_working_set
                        _trim_working_set()
                    except Exception:
                        pass

        # 采样阶段不再需要 CLIP 的 NPU runner 图/host 权重池：文本编码已完成，
        # 在首个采样步（也是 ZeroSDXLUNet 懒建图）前释放，避免与采样争抢主机内存。
        # 保留 CPU 原权重，后续新 prompt 的文本编码会按需重建 runner。
        try:
            from npux_npu_clip import release_npu_clip_runners
            n_clip_rel = release_npu_clip_runners()
            if n_clip_rel:
                log(
                    f"step {step + 1}: 释放 CLIP NPU runner 缓存 {n_clip_rel} 个"
                    "（采样期不再占用 host 权重池）"
                )
        except Exception:
            pass

        def fallback(reason):
            log(f"step {step + 1}: NPU 分支回退 GPU（{reason}）")
            return comfy.samplers.calc_cond_batch(model_i, conds, x, sigma, mo)

        try:
            if not conds or len(conds) != 2:
                return fallback("conds 结构非 [pos, neg]")
            if x is None or x.ndim != 4 or x.shape[0] != 1 or x.shape[1] != 4:
                return fallback(f"latent shape 不支持: {None if x is None else tuple(x.shape)}")
            lat_h_cur, lat_w_cur = int(x.shape[2]), int(x.shape[3])
            if lat_h_cur <= 0 or lat_w_cur <= 0:
                return fallback(f"latent 尺寸非法: {(lat_h_cur, lat_w_cur)}")
            if not zero_enabled and (lat_h_cur, lat_w_cur) != (lat_h, lat_w):
                return fallback(
                    f"latent 尺寸 {(lat_h_cur, lat_w_cur)} != 配置 ({lat_h}, {lat_w})")
            pos = _extract_cond_arrays(conds[0])
            if pos is None:
                return fallback("positive cond 结构不支持（需单条 batch=1 SDXL 文本条件）")
            neg = None
            if conds[1] is not None:
                neg = _extract_cond_arrays(conds[1])
                if neg is None:
                    return fallback("negative cond 结构不支持（需单条 batch=1 SDXL 文本条件）")

            sig_val = float(sigma.detach().float().reshape(-1)[0].cpu().item())
            with torch.no_grad():
                t_val = float(
                    model_i.model_sampling.timestep(sigma.detach().reshape(1))
                    .reshape(-1)[0].detach().float().cpu().item()
                )
            xc_np = (
                x.detach().float() / ((sig_val * sig_val + 1.0) ** 0.5)
            ).cpu().numpy().astype(np.float32, copy=True)
            use_hybrid = bool(hybrid_cfg and parallel and conds[1] is not None)
            xp = None
            if (not zero_enabled) or use_hybrid:
                xc_t = torch.from_numpy(np.ascontiguousarray(xc_np))
                xp = _pad8_cpu(xc_t.transpose(-1, -2)).contiguous().numpy().astype(
                    np.float32, copy=False
                )

            def npu_eps(ctx_np, y_np):
                """在 CPU/NPU 侧算 eps，返回 CPU f32 tensor（不碰 torch.xpu）。"""
                with torch.no_grad():
                    emb_t = te(torch.tensor([float(t_val)], dtype=torch.float32)) + le(
                        torch.from_numpy(np.ascontiguousarray(y_np, dtype=np.float32))
                    )
                emb_np = emb_t.detach().float().contiguous().numpy().astype(
                    np.float32, copy=True
                )
                with npu_lock:
                    if zero_enabled:
                        zu = _STATE.get("zero_unet")
                        if zu is None:
                            raise RuntimeError("zero UNet 未就绪")
                        eps = _zero_unet_eps(
                            zu, xc_np, emb_np, ctx_np, lat_h_cur, lat_w_cur)
                    else:
                        if thin is not None:
                            out = thin.run(xp, 0.0, ctx_np, emb=emb_np)
                        else:
                            out = rt.run(xp, 0.0, ctx_np, emb=emb_np)
                        eps = (
                            torch.from_numpy(np.ascontiguousarray(out))[:, :, :lat_w, :lat_h]
                            .transpose(-1, -2)
                            .contiguous()
                            .float()
                        )
                if tuple(eps.shape) != (1, 4, lat_h_cur, lat_w_cur):
                    raise RuntimeError(f"NPU eps shape 异常: {tuple(eps.shape)}")
                return eps

            if parallel:
                res = {}

                def worker():
                    res["t0"] = time.perf_counter()
                    _boost_current_thread_priority()
                    try:
                        if use_hybrid:
                            with torch.no_grad():
                                emb_t = te(
                                    torch.tensor([float(t_val)], dtype=torch.float32)
                                ) + le(
                                    torch.from_numpy(
                                        np.ascontiguousarray(pos[1], dtype=np.float32)
                                    )
                                )
                            emb_np = emb_t.detach().float().contiguous().numpy().astype(
                                np.float32, copy=True
                            )
                            stop = (
                                hybrid_first_stop_after
                                if (step == 0 and hybrid_first_stop_after)
                                else hybrid_stop_after
                            )
                            res["stop"] = stop
                            stop_s = str(stop).strip().lower().replace(" ", "")
                            if stop_s in (
                                "input", "inputs", "in", "input_blocks"
                            ):
                                res["stage"] = "input"
                            elif (zero_enabled and stop_s.startswith(
                                    "input_blocks.")):
                                head = stop_s[len("input_blocks."):].split(".", 1)[0]
                                res["stage"] = (
                                    f"input_blocks.{int(head)}"
                                    if head.isdigit() else "middle"
                                )
                            else:
                                res["stage"] = "middle"
                            with npu_lock:
                                if zero_enabled:
                                    zu = _STATE.get("zero_unet")
                                    if zu is None:
                                        raise RuntimeError("zero UNet 未就绪")
                                    res["prefix_h"], res["prefix_hs"] = (
                                        zu.forward_prefix_padded(
                                            xp, emb_np, pos[0], stop_after=stop)
                                    )
                                elif thin is not None:
                                    res["prefix_h"], res["prefix_hs"] = thin.run_prefix(
                                        xp, pos[0], emb=emb_np, stop_after=stop
                                    )
                                else:
                                    res["prefix_h"], res["prefix_hs"] = rt.run_prefix(
                                        xp, pos[0], emb=emb_np, stop_after=stop
                                    )
                        else:
                            res["eps"] = npu_eps(pos[0], pos[1])
                    except Exception as e:  # noqa: BLE001
                        res["err"] = repr(e)
                    res["t1"] = time.perf_counter()

                t_hook0 = time.perf_counter()
                th = threading.Thread(
                    target=worker, name=f"npux-npu-step{step}", daemon=True
                )
                th.start()
                ev0 = ev1 = None
                try:
                    if hasattr(torch.xpu, "Event"):
                        ev0 = torch.xpu.Event(enable_timing=True)
                        ev1 = torch.xpu.Event(enable_timing=True)
                        ev0.record()
                except Exception:
                    ev0 = ev1 = None
                t_gpu0 = time.perf_counter()
                if conds[1] is not None:
                    out_neg = comfy.samplers.calc_cond_batch(
                        model_i, [conds[1]], x, sigma, mo
                    )[0]
                else:
                    out_neg = torch.zeros_like(x)
                if ev1 is not None:
                    ev1.record()
                # 默认不在 NPU 线程运行期间调用 torch.xpu.synchronize()：
                # 主线程同步等待会和 NPU 线程抢驱动/CPU，实测让 NPU 慢约 2s/步。
                # GPU 结果在同一 stream 上排队，后续算子会自然按序等待；
                # join 之后再同步一次仅用于拿到准确的 GPU event 计时。
                if os.environ.get("NPUX_PLUGIN_SYNC_GPU", "0") == "1":
                    torch.xpu.synchronize()
                t_gpu1 = time.perf_counter()
                th.join()
                if ev1 is not None and os.environ.get("NPUX_PLUGIN_SYNC_GPU", "0") != "1":
                    try:
                        torch.xpu.synchronize()
                    except Exception:
                        pass
                    try:
                        gpu_s = ev0.elapsed_time(ev1) / 1000.0
                        if not (0.0 < gpu_s < 120.0):
                            gpu_s = max(0.0, t_gpu1 - t_gpu0)
                    except Exception:
                        gpu_s = t_gpu1 - t_gpu0
                else:
                    gpu_s = t_gpu1 - t_gpu0
                if res.get("err"):
                    raise RuntimeError(f"NPUX NPU 分支失败: {res['err']}")
                if use_hybrid:
                    # 正向：NPU 先算到切分点（zero 默认 input+middle；legacy 默认
                    # 到 out1），再交给刚跑完负向的 GPU 跑剩余 middle/output 路径
                    t_suf0 = time.perf_counter()
                    eps_gpu = _gpu_suffix_from_prefix(
                        model_i, x, t_val, conds[0],
                        res["prefix_h"], res["prefix_hs"],
                        lat_h_cur, lat_w_cur,
                        stage=res.get("stage", "middle"),
                        from_zero=zero_enabled,
                    )
                    try:
                        torch.xpu.synchronize()
                    except Exception:
                        pass
                    t_suf1 = time.perf_counter()
                    den_pos = (x.float() - eps_gpu * sig_val).to(dtype=out_neg.dtype)
                    t_end = time.perf_counter()
                    mem_txt = ""
                    try:
                        mem_txt = (
                            f" xpuMB={torch.xpu.memory_allocated() / 1e6:.0f}"
                            f"/{torch.xpu.memory_reserved() / 1e6:.0f}"
                        )
                    except Exception:
                        pass
                    log(
                        f"step {step + 1}: mode=NPU prefix({res.get('stop', hybrid_stop_after)})+GPU suffix "
                        f"sigma={sig_val:.4f} t={t_val:.0f} "
                        f"backend={'zero' if zero_enabled else 'legacy'} "
                        f"NPUprefix {res['t1'] - res['t0']:.2f}s "
                        f"GPUneg {gpu_s:.2f}s GPUsuffix {t_suf1 - t_suf0:.2f}s "
                        f"wall {t_end - t_hook0:.2f}s{mem_txt}"
                    )
                    return [den_pos, out_neg]
                t_end = time.perf_counter()
                eps_t = res["eps"].to(device=x.device, dtype=torch.float32)
                den_pos = (x.float() - eps_t * sig_val).to(dtype=out_neg.dtype)
                log(
                    f"step {step + 1}: mode=NPU+GPU parallel sigma={sig_val:.4f} "
                    f"t={t_val:.0f} backend={'zero' if zero_enabled else 'legacy'} "
                    f"NPU {res['t1'] - res['t0']:.2f}s "
                    f"GPU {gpu_s:.2f}s wall {t_end - t_hook0:.2f}s"
                )
                return [den_pos, out_neg]

            # NPU-only：正负分支都顺序走 NPU
            t0 = time.perf_counter()
            eps_pos = npu_eps(pos[0], pos[1]).to(device=x.device, dtype=torch.float32)
            den_pos = (x.float() - eps_pos * sig_val).to(dtype=x.dtype)
            if neg is not None:
                eps_neg = npu_eps(neg[0], neg[1]).to(device=x.device, dtype=torch.float32)
                den_neg = (x.float() - eps_neg * sig_val).to(dtype=x.dtype)
            else:
                den_neg = torch.zeros_like(x)
            log(
                f"step {step + 1}: mode=NPU only sigma={sig_val:.4f} "
                f"t={t_val:.0f} backend={'zero' if zero_enabled else 'legacy'} "
                f"NPU total {time.perf_counter() - t0:.2f}s"
            )
            return [den_pos, den_neg]
        except Exception as e:  # noqa: BLE001
            # 运行时异常直接抛出，避免静默退化掩盖问题
            raise RuntimeError(f"NPUX hook 失败: {e}") from e

    hook._npux_hook = True
    hook._npux_parallel = bool(parallel)
    return hook


def patch_model_with_mode(model, enable_npu=False, parallel=True, log=None):
    """返回克隆后的 MODEL：按开关挂 NPU/GPU 并行 hook；关 NPU 时移除本插件旧 hook。"""
    try:
        import comfy.model_patcher as cpat
    except Exception:
        cpat = None
    if enable_npu and not _STATE.get("ready"):
        raise RuntimeError(runtime_error_message())
    m = model.clone()
    try:
        if cpat is not None and hasattr(cpat, "create_model_options_clone"):
            m.model_options = cpat.create_model_options_clone(model.model_options)
        else:
            m.model_options = dict(model.model_options)
    except Exception:
        m.model_options = dict(getattr(model, "model_options", {}))
    old = m.model_options.get("sampler_calc_cond_batch_function")
    if enable_npu:
        m.model_options["sampler_calc_cond_batch_function"] = make_npu_hook(
            parallel=bool(parallel), log=log
        )
    elif getattr(old, "_npux_hook", False):
        m.model_options.pop("sampler_calc_cond_batch_function", None)
    return m

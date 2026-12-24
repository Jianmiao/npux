"""NPUX ComfyUI 自定义节点。

节点：
  * NPUX SDXL 共享池加载器：MODEL(meta 池加载器) + CLIP + VAE（只实读 1.8GB CLIP/VAE）
  * NPUX 推理设备选择：接在模型加载链之后，统一选择 GPU only / NPU only / NPU+GPU，
    输出 MODEL / CLIP / VAE 给下游标准节点（CLIPTextEncode、KSampler、VAEDecode 等）
  * NPUX 状态：输出 prestartup 共享池状态文本
"""
from __future__ import annotations

import os
import sys
import time

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

import npux_plugin_runtime as npr  # noqa: E402
try:
    from npux_generic_torch import NPUXGenericTorchRunner  # noqa: E402
except Exception:  # noqa: BLE001 - 精简安装可只装设备选择节点
    NPUXGenericTorchRunner = None


DEVICE_CHOICES = ("GPU only", "NPU only", "NPU+GPU")


def _hybrid_vae_backend(cfg) -> str:
    """Z39：NPU+GPU 模式的 VAE 后端选择（配置 hybrid_vae_backend）。

    用户拍板默认 "gpu"：NPU+GPU 模式下 VAE 交给 ComfyUI 原生 XPU VAE
    （1080×1920 decode 约 11.8s vs NPU 约 38–43s）；显式设 "npu" 时走
    NPU 零编译 VAE（用于纯 NPU 验证或逐位/高精度复现）。NPU only 永远 NPU。
    """
    v = str((cfg or {}).get("hybrid_vae_backend", "gpu") or "gpu").strip().lower()
    return "npu" if v == "npu" else "gpu"


def _hybrid_clip_backend(cfg) -> str:
    """Z39：NPU+GPU 模式的 CLIP 文本编码后端选择（配置 hybrid_clip_backend）。

    用户拍板默认 "gpu"：NPU+GPU 模式下跳过 NPU CLIP 接管，文本编码交给
    ComfyUI 原生 XPU CLIP（省去冷启动导出/绑定约 18s 与每次新提示词 NPU
    编码约 14s；原生稳态约 0.3s/次）；显式设 "npu" 时走 NPU 零编译 CLIP。
    NPU only 永远 NPU。
    """
    v = str((cfg or {}).get("hybrid_clip_backend", "gpu") or "gpu").strip().lower()
    return "npu" if v == "npu" else "gpu"


def _checkpoint_choices():
    try:
        import folder_paths
        cps = list(folder_paths.get_filename_list("checkpoints"))
    except Exception:
        cps = []
    cfg = npr.get_state().get("config") or {}
    want = os.path.basename(cfg.get("checkpoint", "")) if cfg.get("checkpoint") else None
    if want and want in cps:
        cps = [want] + [c for c in cps if c != want]
    return cps


class NPUXLoadSDXL:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (
                    _checkpoint_choices(),
                    {
                        "tooltip": "任意同架构 SDXL checkpoint 都可直接选择：换权重时会把原始权重"
                                   "原地重灌进共享 DRAM 池（约 40s，零编译，模板/NPU 图全部复用），"
                                   "无需重启 ComfyUI；池内仍按 npux_config.json 的 LoRA/转置布局合并。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("MODEL", "CLIP", "VAE")
    OUTPUT_TOOLTIPS = (
        "池加载的 SDXL ModelPatcher（GPU/NPU 共用同一份 DRAM 原始权重池）。",
        "由同一 checkpoint 的 conditioner 权重构建的 CLIP（不读取 UNet 权重）。",
        "由同一 checkpoint 的 first_stage_model 权重构建的 VAE。",
    )
    FUNCTION = "load"
    CATEGORY = "NPUX"
    DESCRIPTION = (
        "从 NPUX 共享 DRAM 权重池构建 SDXL MODEL，同时只实读 CLIP/VAE 权重，避免加载 5.1GB "
        "UNet 副本。切换到其他同架构 checkpoint 时原地重灌共享池权重（不重编模板、不重启），"
        "支持运行中热切权重。"
    )

    @classmethod
    def IS_CHANGED(cls, checkpoint=None):
        # 共享池热切换代数：每次换权重 +1，使 ComfyUI 输入签名缓存失效，
        # 避免复用切换前基于旧池构建的 MODEL/CLIP/VAE 缓存输出。
        return int(npr.get_state().get("pool_generation") or 0)

    def load(self, checkpoint):
        import folder_paths

        st = npr.get_state()
        if not st.get("ready"):
            raise RuntimeError(npr.runtime_error_message())
        ckpt_path = folder_paths.get_full_path("checkpoints", checkpoint)
        if not ckpt_path or not os.path.isfile(ckpt_path):
            raise RuntimeError(f"找不到 checkpoint 文件: {checkpoint}")
        t0 = time.perf_counter()
        patcher, clip, vae, info = npr.load_model_bundle(
            ckpt_path, log=lambda m: npr.plugin_log(m)
        )
        npr.plugin_log(
            f"NPUXLoadSDXL: {os.path.basename(ckpt_path)} "
            f"total={time.perf_counter() - t0:.2f}s meta_left={info.get('meta_params_left')} "
            f"xpu_mem_after={info.get('xpu_mem_after_load_mb')}MB"
        )
        return (patcher, clip, vae)


class NPUXDeviceSwitch:
    """唯一的推理设备切换节点：接在模型加载链之后，统一控制下游的 UNet 采样、CLIP 文本编码、VAE 编解码。
    输出 MODEL / CLIP / VAE，下游继续使用 ComfyUI 原生节点（CLIPTextEncode / KSampler / VAEDecode）。
    设备选项：
      - GPU only：纯 GPU（共享池 staging），CLIP/VAE 原样透传
      - NPU only：CLIP 文本编码、UNet 采样（正负 CFG 分支顺序）、VAE 编解码全走 NPU
      - NPU+GPU：采样为正向 NPU 前缀 + GPU 尾段、负向 GPU 并行；CLIP/VAE 默认走原生 XPU
        （最快路径）；配置 hybrid_clip_backend/hybrid_vae_backend="npu" 可显式切回 NPU
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {"tooltip": "接模型加载链（NPUX 共享池加载器 / LoRA 等）输出的 MODEL。"},
                ),
                "device": (
                    list(DEVICE_CHOICES),
                    {
                        "default": "NPU+GPU",
                        "tooltip": "后续推理使用的设备：GPU only / NPU only / NPU+GPU。",
                    },
                ),
            },
            "optional": {
                "clip": (
                    "CLIP",
                    {"tooltip": "接模型加载链输出的 CLIP；NPU/NPU+GPU 模式下文本编码走 NPU。"},
                ),
                "vae": (
                    "VAE",
                    {"tooltip": "接模型加载链输出的 VAE；NPU/NPU+GPU 模式下编解码走 NPU。"},
                ),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("MODEL", "CLIP", "VAE")
    OUTPUT_TOOLTIPS = (
        "已按所选设备模式配置的 MODEL。",
        "已按所选设备模式配置的 CLIP：NPU only 走 NPU，NPU+GPU 默认 GPU（可配 npu），GPU only 原样透传。",
        "已按所选设备模式配置的 VAE：NPU only 走 NPU，NPU+GPU 默认 GPU（可配 npu），GPU only 原样透传。",
    )
    FUNCTION = "apply"
    CATEGORY = "NPUX"
    DESCRIPTION = (
        "唯一的 NPUX 推理设备选择节点：接在模型加载链之后，选择 GPU only / NPU only / "
        "NPU+GPU；下游用 ComfyUI 原生 CLIPTextEncode、KSampler、VAEDecode/VAEEncode 即可。"
        "GPU only=全原生 GPU；NPU only=CLIP/采样/VAE 全走 NPU；NPU+GPU=采样 NPU+GPU 并行，"
        "CLIP/VAE 默认走原生 XPU。配置 hybrid_clip_backend=\"npu\" / hybrid_vae_backend=\"npu\" "
        "可让 NPU+GPU 的 CLIP / VAE 改走 NPU 零编译（各自默认 gpu）。"
    )

    def apply(self, model, device="NPU+GPU", clip=None, vae=None):
        mode = str(device).strip()
        if mode == "GPU only":
            enable_npu, parallel = False, False
        elif mode == "NPU only":
            enable_npu, parallel = True, False
        elif mode == "NPU+GPU":
            enable_npu, parallel = True, True
        else:
            raise ValueError(
                f"未知的 NPUX 设备选项 {device!r}，可选: {', '.join(DEVICE_CHOICES)}"
            )

        patched = npr.patch_model_with_mode(model, enable_npu, parallel)

        clip_out, vae_out = clip, vae
        ckpt_hint = None
        if clip is not None:
            ckpt_hint = getattr(clip, "_npux_ckpt_path", None) or ckpt_hint
        if vae is not None:
            ckpt_hint = getattr(vae, "_npux_ckpt_path", None) or ckpt_hint
        if ckpt_hint is None:
            cfg = npr.get_state().get("config") or {}
            ckpt_hint = cfg.get("checkpoint")

        if enable_npu:
            cfg = npr.get_state().get("config") or {}
            hybrid_vae_backend = _hybrid_vae_backend(cfg)
            hybrid_clip_backend = _hybrid_clip_backend(cfg)
            use_npu_vae = not (mode == "NPU+GPU" and hybrid_vae_backend == "gpu")
            use_npu_clip = not (mode == "NPU+GPU" and hybrid_clip_backend == "gpu")
            if use_npu_clip:
                try:
                    from npux_npu_clip import enable_npu_clip
                    if clip is not None:
                        clip_out = enable_npu_clip(clip, ckpt_hint, mode=mode)
                except Exception as e:
                    if mode == "NPU only":
                        raise
                    npr.plugin_log(f"NPUXDeviceSwitch: CLIP NPU 接管失败，回退原 CLIP: {e}")
                    clip_out = clip
            elif clip is not None:
                # Z37：hybrid_clip_backend=gpu 时 CLIP 保持 ComfyUI 原生 XPU 实现。
                try:
                    setattr(clip_out, "_npux_device_mode", "GPU only")
                except Exception:
                    pass
            if use_npu_vae:
                try:
                    from npux_npu_vae import enable_npu_vae
                    if vae is not None:
                        vae_out = enable_npu_vae(vae, ckpt_hint, mode=mode)
                except Exception as e:
                    if mode == "NPU only":
                        raise
                    npr.plugin_log(f"NPUXDeviceSwitch: VAE NPU 接管失败，回退原 VAE: {e}")
                    vae_out = vae
            elif vae is not None:
                # Z36：hybrid_vae_backend=gpu 时 VAE 保持 ComfyUI 原生 XPU 实现。
                try:
                    setattr(vae_out, "_npux_device_mode", "GPU only")
                except Exception:
                    pass
        else:
            for obj in (clip_out, vae_out):
                if obj is not None:
                    try:
                        setattr(obj, "_npux_device_mode", mode)
                    except Exception:
                        pass

        if enable_npu and clip_out is not clip:
            clip_backend = "NPU"
        elif enable_npu:
            clip_backend = "GPU-only (NPU idle)"
        else:
            clip_backend = "GPU"
        if enable_npu and vae_out is not vae:
            vae_backend = "NPU"
        elif enable_npu:
            vae_backend = "GPU-only (NPU idle)"
        else:
            vae_backend = "GPU"
        npr.plugin_log(
            f"NPUXDeviceSwitch: device={mode} "
            f"(enable_npu={enable_npu}, parallel={parallel}, "
            f"clip={clip_backend}, vae={vae_backend})"
        )
        return (patched, clip_out, vae_out)


# 兼容旧节点类型名（已保存工作流里的 NPUXSetMode 仍可加载）
NPUXSetMode = NPUXDeviceSwitch


class NPUXStatus:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "status"
    CATEGORY = "NPUX"
    OUTPUT_NODE = True
    DESCRIPTION = "输出 prestartup 预建的 NPUX 共享池 / NPU runtime 状态文本。"

    def status(self):
        text = npr.runtime_status_text()
        npr.plugin_log("status node: " + text)
        # 同时返回 UI 文本与 STRING 输出：单独放一个状态节点在画布上即可执行/显示
        return {"ui": {"text": [text]}, "result": (text,)}


NODE_CLASS_MAPPINGS = {
    "NPUXLoadSDXL": NPUXLoadSDXL,
    "NPUXSetMode": NPUXDeviceSwitch,
    "NPUXStatus": NPUXStatus,
}
if NPUXGenericTorchRunner is not None:
    NODE_CLASS_MAPPINGS["NPUXGenericTorchRunner"] = NPUXGenericTorchRunner

NODE_DISPLAY_NAME_MAPPINGS = {
    "NPUXLoadSDXL": "NPUX SDXL 共享池加载器",
    "NPUXSetMode": "NPUX 推理设备选择",
    "NPUXStatus": "NPUX 状态",
}
if NPUXGenericTorchRunner is not None:
    NODE_DISPLAY_NAME_MAPPINGS["NPUXGenericTorchRunner"] = "NPUX 通用 Torch 子模块"
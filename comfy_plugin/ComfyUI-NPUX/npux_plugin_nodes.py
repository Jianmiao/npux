"""NPUX ComfyUI 自定义节点。

节点：
  * NPUX SDXL 共享池加载器：MODEL(meta 池加载器) + CLIP + VAE（只实读 1.8GB CLIP/VAE）
  * NPUX 推理模式切换：给 MODEL 挂/摘 NPU/GPU 并行采样 hook（配合标准 KSampler 使用）
  * NPUX KSampler：把模式开关和标准 KSampler 合在一个节点里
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
from npux_generic_torch import NPUXGenericTorchRunner  # noqa: E402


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


def _common_ksampler(model, seed, steps, cfg, sampler_name, scheduler,
                     positive, negative, latent, denoise=1.0):
    import torch
    import comfy.sample
    import comfy.utils
    import latent_preview

    latent_image = latent["samples"]
    latent_image = comfy.sample.fix_empty_latent_channels(
        model, latent_image, latent.get("downscale_ratio_spacial", None)
    )
    noise = comfy.sample.prepare_noise(latent_image, seed, latent.get("batch_index", None))
    noise_mask = latent.get("noise_mask", None)
    callback = latent_preview.prepare_callback(model, steps)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    samples = comfy.sample.sample(
        model, noise, steps, cfg, sampler_name, scheduler, positive, negative,
        latent_image, denoise=denoise, noise_mask=noise_mask, callback=callback,
        disable_pbar=disable_pbar, seed=seed,
    )
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out["samples"] = samples
    return out


class NPUXLoadSDXL:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (
                    _checkpoint_choices(),
                    {
                        "tooltip": "必须与 npux_config.json 中 prestartup 预建共享池的 checkpoint 一致；"
                                   "池内已合并配置的 LoRA/转置布局，不能在此切换其他权重。",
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
        "从 ComfyUI 启动时（prestartup）预建的 NPUX 共享 DRAM 权重池构建 SDXL MODEL，"
        "同时只实读 CLIP/VAE 权重，避免加载 5.1GB UNet 副本。"
    )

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


class NPUXSetMode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enable_npu": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "开=采样启用 NPU；关=纯 GPU（GPU 仍从共享 DRAM 池分块 staging 取权重）。",
                    },
                ),
                "npu_gpu_parallel": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "仅 enable_npu=True 时有效。开=正向分支 NPU + 负向分支 GPU 并行；"
                                   "关=正负两分支都顺序走 NPU（NPU only，较慢）。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "NPUX"
    DESCRIPTION = (
        "按开关克隆 MODEL 并挂载/移除 NPU+GPU 并行条件批处理 hook；"
        "输出接标准 KSampler / SamplerCustom 即可。"
    )

    def apply(self, model, enable_npu=False, npu_gpu_parallel=True):
        return (npr.patch_model_with_mode(model, bool(enable_npu), bool(npu_gpu_parallel)),)


class NPUXSampler:
    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers

        return {
            "required": {
                "model": ("MODEL", {"tooltip": "接 NPUX SDXL 共享池加载器的 MODEL。"}),
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                     "control_after_generate": True},
                ),
                "steps": ("INT", {"default": 8, "min": 1, "max": 10000}),
                "cfg": (
                    "FLOAT",
                    {"default": 1.8, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01},
                ),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "denoise": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "enable_npu": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "开=采样启用 NPU；关=纯 GPU（GPU 仍从共享 DRAM 池分块 staging 取权重）。",
                    },
                ),
                "npu_gpu_parallel": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "仅 enable_npu=True 时有效。开=正向 NPU + 负向 GPU 并行；"
                                   "关=正负两分支都顺序走 NPU（NPU only）。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("LATENT",)
    OUTPUT_TOOLTIPS = ("去噪后的 latent。",)
    FUNCTION = "sample"
    CATEGORY = "NPUX"
    DESCRIPTION = (
        "带 NPU 开关的 SDXL KSampler：可选纯 GPU（共享池）、NPU only、或 NPU+GPU 并行。"
    )

    def sample(self, model, seed, steps, cfg, sampler_name, scheduler,
               positive, negative, latent_image, denoise=1.0,
               enable_npu=False, npu_gpu_parallel=True):
        patched = npr.patch_model_with_mode(
            model, bool(enable_npu), bool(npu_gpu_parallel)
        )
        out = _common_ksampler(
            patched, seed, steps, cfg, sampler_name, scheduler,
            positive, negative, latent_image, denoise=denoise,
        )
        return (out,)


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
    "NPUXSetMode": NPUXSetMode,
    "NPUXSampler": NPUXSampler,
    "NPUXStatus": NPUXStatus,
    "NPUXGenericTorchRunner": NPUXGenericTorchRunner,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NPUXLoadSDXL": "NPUX SDXL 共享池加载器",
    "NPUXSetMode": "NPUX 推理模式切换",
    "NPUXSampler": "NPUX KSampler",
    "NPUXStatus": "NPUX 状态",
    "NPUXGenericTorchRunner": "NPUX 通用 Torch 子模块",
}
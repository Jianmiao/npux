"""离线编译 SDXL CLIP / VAE 的裸权重 NPU 模板（同拓扑、任意权重免重编）。

CLIP / VAE 的 PARAMETER / BUFFER 权重不编进 blob，而是图 Parameter 输入端口：
模板 blob 只由拓扑（算子/形状/端口名）+ 编译目标决定，权重落在运行期 host DRAM
池里按地址绑定。所以换任意 checkpoint / 权重都直接命中同一模板，只需重建池（约
1~2 秒）不重编；本脚本只是把「首次见到新拓扑时的那一次模板编译」提前到离线做，
不做也能用——插件运行时遇到新拓扑会自动现编一次并落盘到同一目录。

用法（用 ComfyUI 自带的 python_embeded，保证和运行时同一套 torch / VCL）：
    D:\\ComfyUI_windows_portable_intel\\python_embeded\\python.exe -s ^
        D:\\ComfyUI_windows_portable_intel\\ComfyUI\\custom_nodes\\ComfyUI-NPUX\\build_frontend_cache.py

产物写到 <project_root>/artifacts/blobs/frontend_cache/（可用 --cache-dir 覆盖），
与插件运行期 NPUX_FRONTEND_CACHE_DIR 指向同一目录。
退出码 0 = 所需的全部裸权重模板都已落盘。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_comfy_root() -> str | None:
    env = os.environ.get("COMFYUI_ROOT", "").strip()
    if env and os.path.isdir(os.path.join(env, "comfy")):
        return os.path.abspath(env)
    # custom_nodes/ComfyUI-NPUX -> ComfyUI 根
    cand = os.path.dirname(os.path.dirname(HERE))
    if os.path.isdir(os.path.join(cand, "comfy")) and os.path.isdir(os.path.join(cand, "comfy_extras")):
        return cand
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="npux_config.json 路径（默认同目录）")
    ap.add_argument("--ckpt", default=None, help="checkpoint 路径（默认取 npux_config.json）")
    ap.add_argument("--cache-dir", default=None, help="blob 落盘目录（默认 <project_root>/artifacts/blobs/frontend_cache）")
    ap.add_argument("--text", default="a photo of a cat, masterpiece, best quality, detailed",
                    help="用于触发 CLIP 编码的提示词（不影响图结构）")
    args = ap.parse_args()

    # 构建阶段允许真的调用 VCL 编译器
    os.environ["NPUX_ALLOW_RUNTIME_COMPILE"] = "1"
    os.environ.pop("NPUX_BLOB_CACHE", None)

    root = _find_comfy_root()
    if root is None:
        print("[build] 找不到 ComfyUI 根目录，请设置 COMFYUI_ROOT 环境变量", flush=True)
        return 2
    for p in (root, os.path.join(root, "comfy"), HERE):
        if p not in sys.path:
            sys.path.insert(0, p)

    import npux_plugin_runtime as npr

    cfg_path = os.path.abspath(args.config) if args.config else npr.find_config_path()
    if not cfg_path or not os.path.isfile(cfg_path):
        print(f"[build] 找不到 npux_config.json（{cfg_path}）", flush=True)
        return 2
    os.environ["NPUX_PLUGIN_CONFIG"] = cfg_path
    cfg = npr.load_config(cfg_path)
    npr._STATE["config"] = cfg
    npr._STATE["log_path"] = cfg["log_file"]

    project_root = cfg.get("project_root")
    if not project_root or not os.path.isdir(project_root):
        print(f"[build] project_root 不存在: {project_root}", flush=True)
        return 2
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    cache_dir = args.cache_dir or os.path.join(project_root, "artifacts", "blobs", "frontend_cache")
    cache_dir = os.path.abspath(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    os.environ["NPUX_FRONTEND_CACHE_DIR"] = cache_dir

    ckpt = os.path.abspath(args.ckpt) if args.ckpt else cfg.get("checkpoint")
    if not ckpt or not os.path.isfile(ckpt):
        print(f"[build] checkpoint 不存在: {ckpt}", flush=True)
        return 2

    print(f"[build] comfy={root}", flush=True)
    print(f"[build] ckpt={ckpt}", flush=True)
    print(f"[build] cache_dir={cache_dir}", flush=True)

    # 与 prestartup 一致：zero.Runtime 先于 torch.xpu 初始化
    from npux.zero import Runtime as _ZeroRuntime
    _zero_rt = _ZeroRuntime()
    import torch  # noqa: F401

    entries = []  # (tag, runner)
    t_all = time.perf_counter()

    print("[build] 加载 CLIP / VAE（跳过 UNet）...", flush=True)
    clip, vae = npr._load_clip_vae_without_unet(ckpt, log=lambda m: print(f"[load] {m}", flush=True))

    # ---------------- CLIP：CLIP-L + bigG 文本编码图 ----------------
    from npux_npu_clip import enable_npu_clip

    clip_npu = enable_npu_clip(clip, ckpt, mode="NPU only")
    t0 = time.perf_counter()
    tokens = clip_npu.tokenize(args.text)
    out = clip_npu.encode_from_tokens_scheduled(tokens)
    cond = out[0][0]
    print(f"[build] CLIP 预编码完成 {time.perf_counter() - t0:.1f}s cond={tuple(cond.shape)} "
          f"finite={bool(torch.isfinite(cond).all())}", flush=True)
    for nm in ("clip_l", "clip_g"):
        mod = getattr(clip_npu.cond_stage_model, nm, None)
        tr = getattr(mod, "transformer", None)
        runners = getattr(tr, "_runners", None)
        if not runners:
            print(f"[build] FAILED: {nm} 没有生成任何预编译 runner", flush=True)
            return 1
        for key, runner in runners.items():
            entries.append((f"CLIP {nm} key={key}", runner))

    # ---------------- VAE：decode 32×32 latent tile / encode 256×256 pixel tile ----------------
    from npux_npu_vae import TILE_LATENT, TILE_PIXEL, _get_runner, enable_npu_vae

    enable_npu_vae(vae, ckpt, mode="NPU only")
    for kind, th, tw in (("decoder", TILE_LATENT, TILE_LATENT), ("encoder", TILE_PIXEL, TILE_PIXEL)):
        t0 = time.perf_counter()
        runner = _get_runner(ckpt, kind, th, tw)
        print(f"[build] VAE {kind} {th}x{tw} 就绪 {time.perf_counter() - t0:.1f}s", flush=True)
        entries.append((f"VAE {kind} {th}x{tw}", runner))

    # ---------------- 汇总 + manifest ----------------
    manifest_path = os.path.join(cache_dir, "manifest.json")
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if not isinstance(manifest, dict):
            manifest = {}
    except Exception:
        manifest = {}
    ok = True
    from npux.frontend.torch_export import _disk_cache_load

    for tag, runner in entries:
        misses = getattr(runner, "compile_cache_misses", 0)
        hits = getattr(runner, "compile_cache_hits", 0)
        disk = getattr(runner, "compile_disk_hits", 0)
        keys = list(getattr(runner, "compile_cache_keys", {}).values())
        blobs = sum(int(v or 0) for v in getattr(runner, "blob_bytes", {}).values())
        # miss 只说明「本次构建真的跑了编译器」；真正要确认的是 blob 已经落盘可读
        present = sum(1 for k in keys if _disk_cache_load(cache_dir, k) is not None)
        print(f"[build] {tag}: misses={misses} hits={hits} disk_hits={disk} "
              f"keys={len(keys)} on_disk={present} blob={blobs / 1e6:.1f}MB", flush=True)
        if not keys or present != len(keys):
            ok = False
        for k in keys:
            manifest[k] = {"tag": tag, "blob_bytes": blobs,
                           "external_weight_bytes": int(getattr(runner, "external_weight_bytes", 0)),
                           "weightless_template": True,
                           "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)

    files = [x for x in os.listdir(cache_dir) if x.endswith(".blob")]
    total_mb = sum(os.path.getsize(os.path.join(cache_dir, x)) for x in files) / 1e6
    print(f"[build] cache_dir: {len(files)} blobs, {total_mb:.1f}MB, manifest={len(manifest)} entries", flush=True)
    print(f"[build] {'OK' if ok else 'INCOMPLETE'} total={time.perf_counter() - t_all:.1f}s "
          f"(复跑全为 disk_hits 即表示模板与权重无关，换任意 checkpoint 免重编)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
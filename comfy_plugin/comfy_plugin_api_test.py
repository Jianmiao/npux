"""NPUX ComfyUI 插件端到端 API 测试：提交真实工作流并保存出图。

用法（ComfyUI 监听 8188 时）：
  python comfy_plugin/comfy_plugin_api_test.py --device "NPU+GPU" --steps 1 \\
      --out E:\\NPUX\\artifacts\\comfy_plugin_parallel_1step.png

工作流：
  NPUXLoadSDXL → NPUXSetMode(device, clip, vae) → CLIPTextEncode ×2 →
  EmptyLatentImage → KSampler(原生) → VAEDecode(原生) → SaveImage
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

CKPT = "🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
POS = "1girl, solo, white hair, fox ears, white dress, sunset, rooftop, masterpiece, best quality"
NEG = "lowres, bad anatomy, bad hands, worst quality, low quality"


def _get_json(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def _post_json(url, payload):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def build_workflow(args):
    return {
        "1": {"class_type": "NPUXLoadSDXL", "inputs": {"checkpoint": args.ckpt}},
        "2": {
            "class_type": "NPUXSetMode",
            "inputs": {
                "model": ["1", 0],
                "device": args.device,
                "clip": ["1", 1],
                "vae": ["1", 2],
            },
        },
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": args.prompt, "clip": ["2", 1]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": args.negative, "clip": ["2", 1]}},
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": args.width, "height": args.height, "batch_size": 1},
        },
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "seed": args.seed,
                "steps": args.steps,
                "cfg": args.cfg,
                "sampler_name": args.sampler,
                "scheduler": args.scheduler,
                "positive": ["3", 0],
                "negative": ["4", 0],
                "latent_image": ["5", 0],
                "denoise": 1.0,
                "model": ["2", 0],
            },
        },
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["2", 2]}},
        "8": {
            "class_type": "SaveImage",
            "inputs": {"images": ["7", 0], "filename_prefix": args.prefix},
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--device", default="NPU+GPU", choices=["GPU only", "NPU only", "NPU+GPU"])
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--cfg", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--sampler", default="euler_ancestral")
    ap.add_argument("--scheduler", default="normal")
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1920)
    ap.add_argument("--prompt", default=POS)
    ap.add_argument("--negative", default=NEG)
    ap.add_argument("--ckpt", default=CKPT, help="必须与 npux_config.json / prestartup 共享池绑定的 checkpoint 一致")
    ap.add_argument("--prefix", default="NPUX_plugin_test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}"
    stats = _get_json(base + "/system_stats")
    print("system:", stats.get("system", {}).get("comfyui_version"), "devices:", len(stats.get("devices", [])))

    wf = build_workflow(args)
    t0 = time.perf_counter()
    resp = _post_json(base + "/prompt", {"prompt": wf, "client_id": f"npux-test-{int(time.time())}"})
    pid = resp.get("prompt_id")
    print("submitted prompt_id=", pid, "number=", resp.get("number"), "node_errors=", resp.get("node_errors"))
    if not pid:
        raise SystemExit("no prompt_id")
    deadline = time.perf_counter() + args.timeout
    hist = None
    while time.perf_counter() < deadline:
        time.sleep(2.0)
        h = _get_json(f"{base}/history/{pid}")
        if pid in h:
            hist = h[pid]
            break
    if hist is None:
        raise SystemExit("timeout waiting history")
    status = hist.get("status", {})
    print("status:", status.get("status_str"), "completed=", status.get("completed"))
    for msg in status.get("messages", [])[-8:]:
        print("  msg:", msg[0], str(msg[1])[:300])
    if status.get("status_str") != "success":
        raise SystemExit("execution failed")
    outputs = hist.get("outputs", {})
    images = []
    for node_id, out in outputs.items():
        for im in out.get("images", []):
            images.append(im)
    print("images:", images[:5], "wall_s:", round(time.perf_counter() - t0, 2))
    if not images:
        raise SystemExit("no output image")
    im = images[-1]
    q = urllib.parse.urlencode(
        {"filename": im["filename"], "subfolder": im.get("subfolder", ""), "type": im.get("type", "output")}
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{base}/view?{q}", timeout=30) as r:
        out.write_bytes(r.read())
    print("saved", str(out), "bytes=", out.stat().st_size)


if __name__ == "__main__":
    main()
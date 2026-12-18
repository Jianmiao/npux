"""NPUX ComfyUI 插件端到端 API 测试：提交真实工作流并保存出图。

用法（先用 python main.py --port 8199 启动 ComfyUI）：
  python comfy_plugin/comfy_plugin_api_test.py --port 8199 --enable-npu --steps 1 \
      --out ..\\artifacts\\comfy_plugin_parallel_1step.png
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
    sampling = {
        "seed": args.seed,
        "steps": args.steps,
        "cfg": args.cfg,
        "sampler_name": args.sampler,
        "scheduler": args.scheduler,
        "positive": ["2", 0],
        "negative": ["3", 0],
        "latent_image": ["4", 0],
        "denoise": 1.0,
    }
    if args.use_setmode:
        wf = {
            "1": {"class_type": "NPUXLoadSDXL", "inputs": {"checkpoint": CKPT}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": args.prompt, "clip": ["1", 1]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": args.negative, "clip": ["1", 1]}},
            "4": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": 1080, "height": 1920, "batch_size": 1},
            },
            "5a": {
                "class_type": "NPUXSetMode",
                "inputs": {
                    "model": ["1", 0],
                    "enable_npu": bool(args.enable_npu),
                    "npu_gpu_parallel": not bool(args.no_parallel),
                },
            },
            "5": {"class_type": "KSampler", "inputs": {"model": ["5a", 0], **sampling}},
            "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
            "7": {
                "class_type": "SaveImage",
                "inputs": {"images": ["6", 0], "filename_prefix": args.prefix},
            },
        }
        return wf
    return {
        "1": {"class_type": "NPUXLoadSDXL", "inputs": {"checkpoint": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": args.prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": args.negative, "clip": ["1", 1]}},
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 1080, "height": 1920, "batch_size": 1},
        },
        "5": {
            "class_type": "NPUXSampler",
            "inputs": {
                "model": ["1", 0],
                **sampling,
                "enable_npu": bool(args.enable_npu),
                "npu_gpu_parallel": not bool(args.no_parallel),
            },
        },
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {
            "class_type": "SaveImage",
            "inputs": {"images": ["6", 0], "filename_prefix": args.prefix},
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--cfg", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--sampler", default="euler_ancestral")
    ap.add_argument("--scheduler", default="normal")
    ap.add_argument("--prompt", default=POS)
    ap.add_argument("--negative", default=NEG)
    ap.add_argument("--prefix", default="NPUX_plugin_test")
    ap.add_argument("--enable-npu", action="store_true")
    ap.add_argument("--no-parallel", action="store_true")
    ap.add_argument("--use-setmode", action="store_true",
                    help="用 NPUXSetMode + 标准 KSampler，而不是 NPUXSampler")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=360.0)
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
    for msg in status.get("messages", [])[-6:]:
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
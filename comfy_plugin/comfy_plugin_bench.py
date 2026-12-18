"""ComfyUI 真实插件性能基线：启动一次 ComfyUI，依次跑 纯GPU / NPU+GPU并行 / NPU only。

用法（在工程根目录用 ComfyUI python 或工程 venv 均可）：
  python comfy_plugin/comfy_plugin_bench.py --steps 8 --modes gpu,parallel,npu_only
后台运行也可以，进度会写入 JSON。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(r"E:\Intel NPU推理后端自建")
COMFY_ROOT = Path(r"D:\ComfyUI_windows_portable_intel\ComfyUI")
COMFY_PY = r"D:\ComfyUI_windows_portable_intel\python_embeded\python.exe"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comfy_plugin_api_test import CKPT, POS, NEG, build_workflow  # noqa: E402


def get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url, payload, timeout=30):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def psnr(a, b):
    import numpy as np
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def compare_images(paths):
    try:
        from PIL import Image
        import numpy as np
    except Exception as e:
        return {"error": str(e)}
    imgs = {}
    for tag, p in paths.items():
        try:
            imgs[tag] = np.asarray(Image.open(p).convert("RGB"))
        except Exception as e:
            print(f"[diff] {tag}: {e}", flush=True)
    out = {}
    tags = list(imgs)
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            a, b = imgs[tags[i]], imgs[tags[j]]
            if a.shape != b.shape:
                out[f"{tags[i]}_vs_{tags[j]}"] = {"shape": [list(a.shape), list(b.shape)]}
                continue
            diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
            out[f"{tags[i]}_vs_{tags[j]}"] = {
                "psnr_db": round(psnr(a, b), 3),
                "mae": round(float(diff.mean()), 4),
                "maxabs": float(diff.max()),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--sampler", default="euler_ancestral")
    ap.add_argument("--scheduler", default="normal")
    ap.add_argument("--modes", default="gpu,parallel,npu_only")
    ap.add_argument("--config", default="", help="传给 NPUX_PLUGIN_CONFIG 的插件配置路径")
    ap.add_argument("--out-dir", default=str(ROOT / "artifacts" / "bench"))
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--no-start", action="store_true", help="复用已启动的 ComfyUI 服务")
    ap.add_argument("--use-setmode", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    result_path = out_dir / f"comfy_bench_{args.tag}_{args.steps}step_{stamp}.json"
    result = {
        "tag": args.tag,
        "steps": args.steps,
        "cfg": args.cfg,
        "seed": args.seed,
        "sampler": args.sampler,
        "scheduler": args.scheduler,
        "use_setmode": bool(args.use_setmode),
        "config": args.config or "(default)",
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "starting",
        "modes": {},
    }

    def save():
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    print(f"[bench] result json: {result_path}", flush=True)

    # 找插件日志
    cfg_path = Path(args.config) if args.config else (ROOT / "comfy_plugin" / "ComfyUI-NPUX" / "npux_config.json")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        plugin_log = Path(cfg.get("log_file") or (ROOT / "artifacts" / "layout" / "_comfy_plugin.log"))
    except Exception:
        plugin_log = ROOT / "artifacts" / "layout" / "_comfy_plugin.log"
    plugin_log.parent.mkdir(parents=True, exist_ok=True)
    if not plugin_log.exists():
        plugin_log.write_text("", encoding="utf-8")

    base = f"http://127.0.0.1:{args.port}"
    proc = None
    server_log_path = ROOT / "artifacts" / "layout" / f"_comfy_bench_{args.tag}_server.log"
    server_err_path = ROOT / "artifacts" / "layout" / f"_comfy_bench_{args.tag}_server.err.log"
    server_log_f = server_err_f = None

    try:
        if not args.no_start:
            try:
                get_json(base + "/system_stats", timeout=3)
                raise SystemExit(f"port {args.port} already has a server; stop it or use --no-start")
            except SystemExit:
                raise
            except Exception:
                pass
            env = os.environ.copy()
            if args.config:
                env["NPUX_PLUGIN_CONFIG"] = args.config
            server_log_f = open(server_log_path, "wb")
            server_err_f = open(server_err_path, "wb")
            t_srv = time.perf_counter()
            proc = subprocess.Popen(
                [COMFY_PY, "-u", "main.py", "--listen", "127.0.0.1", "--port", str(args.port)],
                cwd=str(COMFY_ROOT), env=env, stdout=server_log_f, stderr=server_err_f,
            )
            print(f"[bench] started ComfyUI pid={proc.pid}, waiting ready...", flush=True)
            deadline = time.perf_counter() + 240.0
            while time.perf_counter() < deadline:
                if proc.poll() is not None:
                    raise SystemExit(f"ComfyUI exited early code={proc.returncode}; see {server_err_path}")
                try:
                    st = get_json(base + "/system_stats", timeout=3)
                    result["server_start_s"] = round(time.perf_counter() - t_srv, 2)
                    result["comfyui_version"] = st.get("system", {}).get("comfyui_version")
                    print(f"[bench] server ready in {result['server_start_s']}s", flush=True)
                    save()
                    break
                except Exception:
                    time.sleep(2.0)
            else:
                raise SystemExit("timeout waiting ComfyUI server ready")
        else:
            st = get_json(base + "/system_stats", timeout=5)
            result["comfyui_version"] = st.get("system", {}).get("comfyui_version")
            print("[bench] using existing server", flush=True)

        # 先读一次 NPUXStatus 信息（仅确认节点正常）
        try:
            wf_status = {"1": {"class_type": "NPUXStatus", "inputs": {}}}
            st_resp = post_json(base + "/prompt", {"prompt": wf_status, "client_id": f"npux-status-{int(time.time())}"})
            spid = st_resp.get("prompt_id")
            if spid:
                dl = time.perf_counter() + 30
                while time.perf_counter() < dl:
                    time.sleep(0.5)
                    h = get_json(f"{base}/history/{spid}")
                    if spid in h:
                        outs = h[spid].get("outputs", {})
                        result["status_node_output"] = {k: v.get("text") for k, v in outs.items()}
                        print("[bench] NPUXStatus:", str(result["status_node_output"])[:200], flush=True)
                        break
        except Exception as e:
            result["status_node_error"] = str(e)
            print("[bench] status node check failed:", e, flush=True)

        mode_specs = {
            "gpu": dict(enable_npu=False, no_parallel=True, label="GPU only"),
            "parallel": dict(enable_npu=True, no_parallel=False, label="NPU+GPU parallel"),
            "npu_only": dict(enable_npu=True, no_parallel=True, label="NPU only"),
        }
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        image_paths = {}
        for mode in modes:
            spec = mode_specs[mode]
            ns = argparse.Namespace(
                seed=args.seed, steps=args.steps, cfg=args.cfg,
                sampler=args.sampler, scheduler=args.scheduler,
                prompt=POS, negative=NEG, prefix=f"NPUX_bench_{mode}_{args.steps}step",
                enable_npu=spec["enable_npu"], no_parallel=spec["no_parallel"],
                use_setmode=args.use_setmode,
            )
            wf = build_workflow(ns)
            log_start = plugin_log.stat().st_size if plugin_log.exists() else 0
            print(f"[bench] submitting mode={mode} ({spec['label']}) steps={args.steps}...", flush=True)
            t0 = time.perf_counter()
            resp = post_json(base + "/prompt", {"prompt": wf, "client_id": f"npux-bench-{mode}-{int(time.time())}"})
            pid = resp.get("prompt_id")
            if not pid:
                result["modes"][mode] = {"error": f"no prompt_id: {resp}"}
                save()
                raise SystemExit(f"no prompt_id for {mode}")
            hist = None
            deadline = time.perf_counter() + args.timeout
            while time.perf_counter() < deadline:
                time.sleep(1.0)
                h = get_json(f"{base}/history/{pid}")
                if pid in h:
                    hist = h[pid]
                    break
            wall = time.perf_counter() - t0
            if hist is None:
                result["modes"][mode] = {"error": "timeout", "wall_s": round(wall, 2)}
                save()
                raise SystemExit(f"timeout waiting {mode}")
            status = hist.get("status", {})
            status_str = status.get("status_str")
            images = []
            for _nid, out in hist.get("outputs", {}).items():
                images.extend(out.get("images", []))
            mode_res = {
                "label": spec["label"],
                "status": status_str,
                "api_wall_s": round(wall, 2),
                "messages": [[m[0], str(m[1])[:500]] for m in status.get("messages", [])[-8:]],
            }
            if status_str != "success":
                print(f"[bench] mode={mode} FAILED: {mode_res['messages']}", flush=True)
                result["modes"][mode] = mode_res
                save()
                raise SystemExit(f"mode {mode} failed")
            if images:
                im = images[-1]
                q = urllib.parse.urlencode(
                    {"filename": im["filename"], "subfolder": im.get("subfolder", ""), "type": im.get("type", "output")}
                )
                img_path = out_dir / f"comfy_bench_{args.tag}_{mode}_{args.steps}step.png"
                with urllib.request.urlopen(f"{base}/view?{q}", timeout=30) as r:
                    img_path.write_bytes(r.read())
                mode_res["image"] = str(img_path)
                mode_res["image_bytes"] = img_path.stat().st_size
                image_paths[mode] = str(img_path)
            # 抓取本次新增的插件日志
            try:
                with open(plugin_log, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(log_start)
                    new_lines = [ln.rstrip("\n") for ln in f.readlines()]
                mode_res["plugin_log"] = new_lines
                step_lines = [ln for ln in new_lines if " step " in ln]
                mode_res["step_lines"] = step_lines
                print(f"[bench] mode={mode} done wall={wall:.2f}s steps={len(step_lines)}", flush=True)
                for ln in step_lines:
                    print("   ", ln, flush=True)
            except Exception as e:
                mode_res["plugin_log_error"] = str(e)
            result["modes"][mode] = mode_res
            save()

        if image_paths:
            result["image_diffs"] = compare_images(image_paths)
            print("[bench] image diffs:", json.dumps(result["image_diffs"], ensure_ascii=False), flush=True)

        result["status"] = "done"
        result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save()
        print(f"[bench] ALL DONE -> {result_path}", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            print(f"[bench] ComfyUI pid={proc.pid} stopped", flush=True)
        for f in (server_log_f, server_err_f):
            try:
                f.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
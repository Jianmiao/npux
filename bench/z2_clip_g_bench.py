"""Z4-24 真实 SDXL 第二文本编码器 CLIP-G（OpenCLIP ViT-bigG/14）首次零编译实机验收。

从 SDXL checkpoint ``conditioner.embedders.1.model.*`` 加载 OpenCLIP text tower
（32 层、hidden=1280、20 头、head_dim=64、seq=77、vocab=49408，quick_gelu，
causal mask），包装为固定 shape ``torch.nn.Module``，同时输出 last hidden
``(1,77,1280)`` 与 pooled projection ``(1,1280)``（argmax token gather +
``text_projection`` 右乘），经 ``TorchExportRunner.from_module(..., zero_compile=True)``
零编译执行。

跑法：
    .\\.venv\\Scripts\\python.exe bench\\z2_clip_g_bench.py --json artifacts\\_z424_clip_g.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

KDIR = os.path.join(ROOT, "artifacts", "zero_kernels")
CKPT_CANDIDATES = [
    r"H:\Stablediffusion模型\checkpoint\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors",
    r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors",
]
PREFIX = "conditioner.embedders.1.model."


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _pick_ckpt(path: str | None) -> str:
    if path:
        return path
    for p in CKPT_CANDIDATES:
        if os.path.isfile(p):
            return p
    raise SystemExit("找不到 SDXL checkpoint，请用 --ckpt 指定")


def _load_clip_g_weights(ckpt: str):
    from safetensors import safe_open

    w = {}
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        for key in f.keys():
            if not key.startswith(PREFIX):
                continue
            name = key[len(PREFIX):]
            w[name] = f.get_tensor(key).detach().float().clone()
    if len(w) != 390:
        raise SystemExit(f"CLIP-G 权重数量异常: {len(w)}（期望 390）")
    return w


def _build_clip_g_module(ckpt: str):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    weights = _load_clip_g_weights(ckpt)

    class ClipGTextModule(nn.Module):
        def __init__(self, w, layers=32, hidden=1280, heads=20, seq=77):
            super().__init__()
            self.layers = layers
            self.hidden = hidden
            self.heads = heads
            self.seq = seq
            for name, t in w.items():
                self.register_parameter(
                    "w_" + name.replace(".", "__"),
                    nn.Parameter(t.detach().float().clone(), requires_grad=False),
                )

        def _p(self, name):
            return getattr(self, "w_" + name.replace(".", "__"))

        @staticmethod
        def _quick_gelu(x):
            return x * torch.sigmoid(1.702 * x)

        def forward(self, input_ids, causal_mask):
            h = (F.embedding(input_ids, self._p("token_embedding.weight"))
                 + self._p("positional_embedding"))
            pfx = "transformer.resblocks."
            for i in range(self.layers):
                p = pfx + str(i) + "."
                residual = h
                h = F.layer_norm(h, (self.hidden,), self._p(p + "ln_1.weight"),
                                 self._p(p + "ln_1.bias"), eps=1e-5)
                qkv = F.linear(h, self._p(p + "attn.in_proj_weight"),
                               self._p(p + "attn.in_proj_bias"))
                q, k, v = qkv.chunk(3, dim=-1)
                q = q.reshape(1, self.seq, self.heads, self.hidden // self.heads).transpose(1, 2)
                k = k.reshape(1, self.seq, self.heads, self.hidden // self.heads).transpose(1, 2)
                v = v.reshape(1, self.seq, self.heads, self.hidden // self.heads).transpose(1, 2)
                scores = torch.matmul(q, k.transpose(-2, -1)) * (self.hidden // self.heads) ** -0.5
                scores = scores + causal_mask
                probs = torch.softmax(scores, dim=-1)
                attn = torch.matmul(probs, v)
                attn = attn.transpose(1, 2).reshape(1, self.seq, self.hidden)
                h = residual + F.linear(attn, self._p(p + "attn.out_proj.weight"),
                                        self._p(p + "attn.out_proj.bias"))
                residual = h
                h = F.layer_norm(h, (self.hidden,), self._p(p + "ln_2.weight"),
                                 self._p(p + "ln_2.bias"), eps=1e-5)
                h = F.linear(h, self._p(p + "mlp.c_fc.weight"), self._p(p + "mlp.c_fc.bias"))
                h = self._quick_gelu(h)
                h = F.linear(h, self._p(p + "mlp.c_proj.weight"), self._p(p + "mlp.c_proj.bias"))
                h = residual + h
            hidden = F.layer_norm(h, (self.hidden,), self._p("ln_final.weight"),
                                  self._p("ln_final.bias"), eps=1e-5)
            pooled_idx = torch.argmax(input_ids, dim=-1)
            idx3 = pooled_idx[:, None, None].expand(1, 1, self.hidden)
            pooled_vec = torch.gather(hidden, 1, idx3).squeeze(1)
            pooled = torch.matmul(pooled_vec, self._p("text_projection"))
            return hidden, pooled

    return ClipGTextModule(weights).eval(), len(weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import torch

    from npux.frontend.torch_export import TorchExportRunner

    ckpt = _pick_ckpt(args.ckpt)
    t_load0 = time.perf_counter()
    mod, nw = _build_clip_g_module(ckpt)
    load_s = time.perf_counter() - t_load0
    rng = np.random.default_rng(args.seed)
    ids_np = rng.integers(0, 49407, size=(1, 77), dtype=np.int64)
    # 模拟 SDXL tokenizer：有效 token 后填充 endoftext=49407；argmax 取首个 eos 位置
    ids_np[0, 12:] = 49407
    ids = torch.from_numpy(ids_np)
    mask_np = np.triu(np.full((1, 1, 77, 77), -1e9, dtype=np.float32), k=1)
    mask = torch.from_numpy(mask_np)
    feeds = (ids, mask)

    with torch.no_grad():
        t0 = time.perf_counter()
        ref_hidden, ref_pooled = mod(*feeds)
        torch_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    runner = TorchExportRunner.from_module(
        mod, feeds, zero_compile=True, strict=False, bucketing=False,
        zero_kernel_dir=KDIR,
    )
    export_s = time.perf_counter() - t0
    if runner.degraded:
        raise SystemExit(f"TorchExportRunner degraded: {runner.degrade_reason}")

    with torch.no_grad():
        t0 = time.perf_counter()
        out_h, out_p = runner.run(*feeds)
        first_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out_h2, out_p2 = runner.run(*feeds)
        second_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out_h3, out_p3 = runner.run(*feeds)
        third_s = time.perf_counter() - t0

    summary = runner.summary()
    zr = summary.get("zero_runtime") or {}
    ah = ref_hidden.detach().cpu().numpy()
    bh = out_h.detach().cpu().numpy()
    bh2 = out_h2.detach().cpu().numpy()
    bh3 = out_h3.detach().cpu().numpy()
    ap_ = ref_pooled.detach().cpu().numpy()
    bp = out_p.detach().cpu().numpy()
    bp2 = out_p2.detach().cpu().numpy()
    bp3 = out_p3.detach().cpu().numpy()
    rep = {
        "stage": "Z4-24",
        "title": "真实 SDXL 第二文本编码器 CLIP-G（OpenCLIP bigG/14）首次零编译实机验收",
        "model": "Checkpoint conditioner.embedders.1.model (OpenCLIP ViT-bigG/14 text tower, 32 layers, hidden 1280, heads 20, seq 77, quick_gelu, pooled text_projection)",
        "checkpoint": ckpt,
        "input_ids_shape": [1, 77],
        "causal_mask_shape": [1, 1, 77, 77],
        "hidden_shape": list(bh.shape),
        "pooled_shape": list(bp.shape),
        "weight_tensors": nw,
        "input_seed": args.seed,
        "kernel_dir": KDIR,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "weight_load_s": round(load_s, 4),
        "vcl_loaded": "npux.vcl" in sys.modules,
        "compiler_backend_loaded": "npux.backends.npu" in sys.modules,
        "compile_calls": int(zr.get("compile_calls", -1)),
        "export_build_s": round(export_s, 4),
        "torch_cpu_ms": round(torch_ms, 3),
        "first_run_s": round(first_s, 4),
        "second_run_s": round(second_s, 4),
        "third_run_s": round(third_s, 4),
        "hidden_repeat_maxabs": float(np.abs(bh - bh2).max()),
        "hidden_repeat3_maxabs": float(np.abs(bh - bh3).max()),
        "pooled_repeat_maxabs": float(np.abs(bp - bp2).max()),
        "pooled_repeat3_maxabs": float(np.abs(bp - bp3).max()),
        "hidden_cos": _cos(bh, ah),
        "hidden_maxabs": float(np.abs(bh - ah).max()),
        "pooled_cos": _cos(bp, ap_),
        "pooled_maxabs": float(np.abs(bp - ap_).max()),
        "cos": _cos(bh, ah),
        "maxabs": float(np.abs(bh - ah).max()),
        "coverage_ops": int(zr.get("supported_count", 0)),
        "zero_runtime": zr,
        "trace": summary.get("trace"),
        "degraded": bool(summary.get("degraded", False)),
    }
    print(f"[clip_g] load={load_s:.2f}s first={rep['first_run_s']}s second={rep['second_run_s']}s "
          f"third={rep['third_run_s']}s hidden_cos={rep['hidden_cos']:.8f} "
          f"hidden_maxabs={rep['hidden_maxabs']:.6g} pooled_cos={rep['pooled_cos']:.8f} "
          f"pooled_maxabs={rep['pooled_maxabs']:.6g} calls={zr.get('kernel_calls')} "
          f"compile_calls={rep['compile_calls']} coverage={zr.get('coverage')} "
          f"ops={rep['coverage_ops']}", flush=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fp:
            json.dump(rep, fp, ensure_ascii=False, indent=2)
        print(f"-> {args.json}")


if __name__ == "__main__":
    main()
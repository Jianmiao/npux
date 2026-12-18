"""PoC：torch.export 抓图 → NPU 子图（NPUX）+ PyTorch XPU/CPU 回退。

验证链路：
    torch.export.export(TinyNet)
      ├─ NPU 段 0：linear → relu → linear     （Gemm / Relu / Gemm）
      ├─ 回退段  ：sin                        （IR Sin 不在 NPU 能力表 → PyTorch）
      └─ NPU 段 1：mean → add                 （ReduceMean / Add）
并检查混合执行结果与纯 PyTorch eager/exported 基线一致。

用法（仓库根目录）：
    .\\.venv\\Scripts\\python.exe bench\\poc_torch_export_npu.py
    D:\\ComfyUI_windows_portable_intel\\python_embeded\\python.exe bench\\poc_torch_export_npu.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from npux.frontend.torch_export import TorchExportRunner  # noqa: E402


class TinyNet(nn.Module):
    """两段 NPU 子图夹一个必须回退的 sin。"""

    def __init__(self, in_dim: int = 8, hidden: int = 16, out_dim: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        y = self.fc2(h)
        s = torch.sin(x).mean(dim=-1, keepdim=True)
        return y + s


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().float().cpu().flatten()
    b = b.detach().float().cpu().flatten()
    denom = float(torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b))
    if denom == 0.0:
        return 1.0 if float((a - b).abs().max()) == 0.0 else 0.0
    return float(torch.dot(a, b) / denom)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="torch.export → NPU 子图 + PyTorch XPU/CPU 回退 PoC")
    ap.add_argument("--fallback-device", default="auto", help="auto | cpu | xpu")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--in-dim", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--out-dim", type=int, default=4)
    ap.add_argument("--json", action="store_true", help="只输出一行 JSON 摘要")
    args = ap.parse_args(argv)

    torch.manual_seed(20261218)
    model = TinyNet(args.in_dim, args.hidden, args.out_dim).eval()
    x = torch.randn(args.batch, args.in_dim)

    with torch.no_grad():
        ref_eager = model(x)

    # from_module 内部会先建 NPU Level Zero runtime，再 torch.export.export；
    # 避免 torch 内部先初始化 XPU 导致 ze_loader 以 GPU-only 启动、看不到 NPU。
    runner = TorchExportRunner.from_module(model, (x,), fallback_device=args.fallback_device)
    try:
        runner.compile()
        with torch.no_grad():
            ref_exported = runner.ep.module()(x)
        with torch.no_grad():
            out = runner.run(x)
            # 再跑一轮拿稳态耗时（首轮包含 NPU 驱动预热）
            out2 = runner.run(x)
            trace = list(runner.last_trace)

        exported_vs_eager = float((ref_exported - ref_eager).abs().max())
        max_abs = float((out.cpu() - ref_exported.cpu()).abs().max())
        max_rel = float(
            ((out.cpu() - ref_exported.cpu()).abs()
             / ref_exported.cpu().abs().clamp_min(1e-6)).max()
        )
        cosine = _cosine(out, ref_exported)
        repeat_diff = float((out2.cpu() - out.cpu()).abs().max())
        ok = bool(max_abs <= 1e-3 and cosine >= 0.99999 and exported_vs_eager <= 1e-5)

        summary = {
            "ok": ok,
            "torch": torch.__version__,
            "fallback_device": str(runner.device),
            "plan": [
                {
                    "index": s.index,
                    "kind": s.kind,
                    "nodes": s.node_names,
                    "ir_ops": s.ir_ops,
                    "inputs": s.inputs,
                    "outputs": s.outputs,
                    "fallback_reasons": s.fallback_reasons,
                }
                for s in runner.plan.segments
            ],
            "compile_ms": {str(k): round(v, 3) for k, v in runner.compile_ms.items()},
            "blob_bytes": {str(k): v for k, v in runner.blob_bytes.items()},
            "trace": [
                {
                    "kind": t["kind"],
                    "nodes": t["nodes"],
                    "device": t["device"],
                    "ms": round(t.get("ms", 0.0), 4),
                    "outputs": t.get("outputs"),
                }
                for t in trace
            ],
            "output_shape": list(out.shape),
            "output_device": str(out.device),
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
            "cosine": cosine,
            "repeat_diff": repeat_diff,
            "exported_vs_eager_max_abs": exported_vs_eager,
            "weights_on_disk": False,
        }

        if args.json:
            print(json.dumps(summary, ensure_ascii=False))
        else:
            print("NPUX torch.export PoC")
            print(f"torch={torch.__version__}  fallback_device={runner.device}")
            print("切分：")
            print("  " + runner.plan.describe(str(runner.device)).replace("\n", "\n  "))
            print("NPU 编译：")
            for seg in runner.plan.npu_segments:
                blob = runner.blob_bytes.get(seg.index)
                mb = (blob / 1024 / 1024) if blob else 0.0
                print(
                    f"  seg#{seg.index}: {', '.join(seg.node_names)}  "
                    f"compile={runner.compile_ms.get(seg.index, 0):.1f}ms  blob={mb:.3f}MB"
                )
            print("执行 trace（稳态）：")
            for t in trace:
                extra = f" outputs={t['outputs']}" if t.get("outputs") else ""
                print(
                    f"  [{t['kind']}/{t['device']}] {', '.join(t['nodes'])}  "
                    f"{t['ms']:.2f}ms{extra}"
                )
            print(
                f"输出: shape={tuple(out.shape)} device={out.device}  "
                f"max|Δ|={max_abs:.3e}  rel={max_rel:.3e}  cosine={cosine:.8f}"
            )
            print(f"权重：原 state_dict 内存直用，未写权重文件；重复执行差异={repeat_diff:.3e}")
            print(f"exported vs eager max|Δ|={exported_vs_eager:.3e}")
            print("POC OK" if ok else "POC FAILED")
        return 0 if ok else 1
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
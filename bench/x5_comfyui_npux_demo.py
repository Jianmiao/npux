"""X5 验收演示：用 ComfyUI embedded python（torch+xpu）跑通
``torch.compile(backend="npux")`` 的 NPU → XPU → NPU 混合路径，以及 ComfyUI
通用 Torch 子模块包装器。

运行：
    D:\\ComfyUI_windows_portable_intel\\python_embeded\\python.exe bench\\x5_comfyui_npux_demo.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main() -> int:
    import torch
    import torch.nn as nn

    # 关键顺序：先初始化 NPU runtime（zeInit），再碰 torch.xpu。
    from npux.backends.npu import NpuBackend

    backend = NpuBackend()
    if not backend.available():
        print(f"X5 DEMO FAILED: NPU 不可用: {getattr(backend, '_err', None)}")
        return 1
    xpu = getattr(torch, "xpu", None)
    has_xpu = bool(xpu is not None and xpu.is_available())
    fallback = "xpu" if has_xpu else "cpu"

    import npux.frontend.torch_compile_backend as tcb

    class Hybrid(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 8)
            self.fc2 = nn.Linear(8, 8)

        def forward(self, x):
            h = torch.relu(self.fc1(x))     # NPU
            h = torch.sin(h)                 # PyTorch fallback（XPU/CPU）
            return torch.relu(self.fc2(h))   # NPU

    torch.manual_seed(0)
    model = Hybrid().eval()
    x = torch.randn(2, 8)
    tcb.clear_compile_history()
    cm = torch.compile(model, backend="npux", options={"fallback_device": fallback})
    with torch.no_grad():
        ref = model(x)
        out = cm(x)
        out2 = cm(x)
    runner = tcb.last_runner()
    s = tcb.last_compile_summary()
    trace = [(t["kind"], t.get("device")) for t in runner.last_trace]
    cos = torch.nn.functional.cosine_similarity(
        out.detach().cpu().double().flatten(), ref.double().flatten(), dim=0
    ).item()
    maxabs = (out.detach().cpu() - ref).abs().max().item()
    print(
        f"[X5 compile] fallback={fallback} out_device={out.device} "
        f"trace={trace} cos={cos:.9f} maxabs={maxabs:.6g} "
        f"npu_nodes={s['npu_nodes']} fallback_nodes={s['fallback_nodes']} "
        f"events={len(tcb.compile_history())}"
    )
    assert len(tcb.compile_history()) == 1
    assert trace == [("npu", "npu"), ("fallback", fallback), ("npu", "npu")], trace
    assert cos >= 0.9999 and maxabs <= 5e-3
    assert out.device.type == fallback
    assert s["weight_host_view_bytes"] == s["weight_total_bytes"] > 0
    assert s["disk_weight_bytes_written"] == 0
    assert (out.detach().cpu() - out2.detach().cpu()).abs().max().item() <= 1e-5

    # ComfyUI 通用子模块包装器：export_runner 形态
    plugin_dir = os.path.join(ROOT, "comfy_plugin", "ComfyUI-NPUX")
    if plugin_dir not in sys.path:
        sys.path.insert(0, plugin_dir)
    import npux_generic_torch as ngt

    class ImageBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 3, padding=1)

        def forward(self, x):
            return torch.relu(self.conv(x))

    torch.manual_seed(1)
    block = ImageBlock().eval()
    x_img = torch.randn(1, 3, 16, 16)
    gen_runner = ngt.wrap_torch_submodule(
        block, (x_img,), method="export_runner", fallback_device=fallback
    )
    try:
        with torch.no_grad():
            out_img = ngt.run_submodule_handle(gen_runner, x_img)
            ref_img = block(x_img)
        gcos = torch.nn.functional.cosine_similarity(
            out_img.detach().cpu().double().flatten(),
            ref_img.double().flatten(),
            dim=0,
        ).item()
        gmax = (out_img.detach().cpu() - ref_img).abs().max().item()
        gs = gen_runner.summary()
        gtrace = [(t["kind"], t.get("device")) for t in gen_runner.last_trace]
        print(
            f"[X5 generic] trace={gtrace} cos={gcos:.9f} maxabs={gmax:.6g} "
            f"npu_nodes={gs['npu_nodes']} fallback_nodes={gs['fallback_nodes']} "
            f"disk_weight_bytes_written={gs['disk_weight_bytes_written']}"
        )
        assert gcos >= 0.9999 and gmax <= 5e-3
        assert gs["npu_nodes"] >= 1
        assert gs["weight_host_view_bytes"] == gs["weight_total_bytes"] > 0
        assert gs["disk_weight_bytes_written"] == 0
    finally:
        gen_runner.close()

    print("X5 COMFYUI EMBEDDED DEMO OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
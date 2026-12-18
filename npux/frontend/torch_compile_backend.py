"""``torch.compile(model, backend="npux")`` 自定义后端（X5）。

设计：
- 统一入口先调用 ``NpuBackend.available()`` 初始化 NPU runtime（zeInit），再触碰
  torch.export / Dynamo 捕获后的图；
- Dynamo 提供的 FX GraphModule 中，模块参数/缓冲是占位符输入；先把它们转成
  ``get_attr`` 缓冲，再复用 ``TorchExportRunner.from_module`` 做 ATen lowering、
  图切分和编译，从而保持「权重共享原张量、不落盘、不写 weights.bin/QDQ」；
- 运行期返回的可调用对象只取回用户输入位置参数（权重参数被忽略，仍由 runner
  内部持有其共享视图）；fallback 段按输入设备选择 XPU 或 CPU 上的 PyTorch eager；
- 捕获、重写、导出、编译任一环节失败（或 NPU 不可用）都退回原 FX GraphModule
  的 eager 执行，并把原因记录到进程内 ``compile_history`` / ``last_compile_summary``。
"""

from __future__ import annotations

import copy
import time
from typing import Any

_LAST_SUMMARY: dict | None = None
_LAST_RUNNER: Any = None
_HISTORY: list[dict] = []
_MAX_HISTORY = 64
_REGISTERED = False


def _record(summary: dict) -> dict:
    global _LAST_SUMMARY
    _LAST_SUMMARY = summary
    _HISTORY.append(summary)
    if len(_HISTORY) > _MAX_HISTORY:
        del _HISTORY[: len(_HISTORY) - _MAX_HISTORY]
    return summary


def last_compile_summary() -> dict | None:
    """最近一次 backend 调用（编译成功或回退）的摘要。"""
    return dict(_LAST_SUMMARY) if _LAST_SUMMARY is not None else None


def last_runner():
    """最近一次由 backend 构建的 TorchExportRunner（尚未首次运行时为 None）。"""
    return _LAST_RUNNER


def compile_history() -> list[dict]:
    """进程内最近 N（最多 64）次 backend 调用摘要。"""
    return [dict(x) for x in _HISTORY]


def clear_compile_history() -> None:
    global _LAST_SUMMARY, _LAST_RUNNER
    _LAST_SUMMARY = None
    _LAST_RUNNER = None
    _HISTORY.clear()


def _source_is_weight(source: Any) -> bool:
    cur = source
    for _ in range(16):
        if cur is None:
            break
        cname = type(cur).__name__
        if "ParamBuffer" in cname:
            return True
        for attr in ("member", "name", "index"):
            val = getattr(cur, attr, None)
            if isinstance(val, str) and val in ("_parameters", "_buffers"):
                return True
        cur = getattr(cur, "base", None)
    txt = repr(source)
    return "_parameters" in txt or "_buffers" in txt


def _split_weight_placeholders(gm, example_inputs) -> tuple[Any, list[int], list[int]]:
    """把 Dynamo gm 中的参数/缓冲占位符改成 get_attr，返回新 gm 和位置索引。

    返回 ``(new_gm, weight_positions, user_positions)``；不修改传入的 gm，
    这样后端失败时可以直接返回原始 gm.forward 作为 eager fallback。
    """
    import torch

    g2 = copy.deepcopy(gm)
    placeholders = [n for n in g2.graph.nodes if n.op == "placeholder"]
    if len(placeholders) != len(example_inputs):
        raise RuntimeError(
            f"gm 占位符数 {len(placeholders)} 与示例输入数 {len(example_inputs)} 不一致"
        )
    weight_positions: list[int] = []
    user_positions: list[int] = []
    for i, node in enumerate(placeholders):
        ga = node.meta.get("grapharg")
        src = getattr(ga, "source", None)
        is_weight = _source_is_weight(src)
        if not is_weight:
            ex = example_inputs[i]
            # 参数/缓冲也可能没有 source 元数据：Parameter 明确是权重；普通
            # Tensor 若名字明显来自 self 参数/缓冲也按权重处理。
            if isinstance(ex, torch.nn.Parameter):
                is_weight = True
        if not is_weight:
            user_positions.append(i)
            continue
        w = example_inputs[i]
        if not isinstance(w, torch.Tensor):
            raise RuntimeError(f"权重占位符 {node.name} 的示例值不是 Tensor: {type(w)}")
        if getattr(w, "is_meta", False) or type(w).__name__ == "FakeTensor":
            raise RuntimeError(f"权重占位符 {node.name} 是 meta/Fake 张量，无法取得真实权重")
        attr = f"_npux_weight_{i}"
        g2.register_buffer(attr, w.detach())
        with g2.graph.inserting_before(node):
            get_attr = g2.graph.get_attr(attr)
        node.replace_all_uses_with(get_attr)
        g2.graph.erase_node(node)
        weight_positions.append(i)
    g2.graph.lint()
    g2.recompile()
    return g2, weight_positions, user_positions


def _infer_fallback_device(options: dict, user_examples, device=None) -> str:
    explicit = options.get("fallback_device")
    if explicit:
        return str(explicit)
    if device is not None:
        return str(device)
    import torch

    for ex in user_examples:
        if isinstance(ex, torch.Tensor) and ex.device.type != "cpu":
            return ex.device.type if ex.device.type in ("xpu", "cuda") else "cpu"
    return "cpu"


def _summarize_runner(runner, extra: dict) -> dict:
    try:
        rs = runner.summary()
    except Exception:
        rs = {}
    out = {
        "backend": "npux",
        "status": "compiled",
        "reason": None,
        "npu_nodes": rs.get("npu_nodes", 0),
        "fallback_nodes": rs.get("fallback_nodes", 0),
        "npu_ratio": rs.get("npu_ratio", 0.0),
        "degraded": bool(rs.get("degraded", False)),
        "degrade_reason": rs.get("degrade_reason"),
        "eager_fallback": bool(rs.get("eager_fallback", False)),
        "compile_ms": rs.get("compile_ms", {}),
        "compile_total_ms": rs.get("compile_total_ms", 0.0),
        "compile_cache_hits": rs.get("compile_cache_hits", 0),
        "compile_cache_misses": rs.get("compile_cache_misses", 0),
        "blob_total_bytes": rs.get("blob_total_bytes", 0),
        "weight_total_bytes": rs.get("weight_total_bytes", 0),
        "weight_host_view_bytes": rs.get("weight_host_view_bytes", 0),
        "weight_host_copy_bytes_peak": rs.get("weight_host_copy_bytes_peak", 0),
        "weight_host_copy_bytes_released": rs.get("weight_host_copy_bytes_released", 0),
        "disk_weight_bytes_written": rs.get("disk_weight_bytes_written", 0),
        "weight_files_written": rs.get("weight_files_written", 0),
        "device": str(runner.device),
        "buckets_compiled": rs.get("buckets_compiled", 0),
        "bucket_hits": rs.get("bucket_hits", 0),
        "bucket_misses": rs.get("bucket_misses", 0),
    }
    out.update(extra)
    return out


def _build_runtime_runner(g2, user_args, backend, fallback_device: str):
    """在首次真实调用时构建 TorchExportRunner（不进入 ``from_module``）。

    这里刻意只走 ``torch.export.export(..., strict=False)``：``from_module`` 会先
    尝试 ``strict=True``，后者在 torch.compile 生成函数的运行时上下文里会再次
    触发 Dynamo 捕获并导致外层 guard 失效/重复编译。strict=False 导出失败或
    检测到控制流时返回 eager runner，保持安全回退语义。
    """
    import torch
    from .torch_export import TorchExportRunner, _find_control_flow_target

    args = tuple(user_args)
    kwargs = {
        "backend": backend,
        "fallback_device": fallback_device,
        "strict": False,
    }
    ep = None
    err = None
    try:
        ep = torch.export.export(g2, args, strict=False)
    except Exception as exc:
        err = exc
    if ep is None:
        return TorchExportRunner._make_eager_runner(
            g2,
            args,
            kwargs,
            reason=f"export_failed: {type(err).__name__}: {err}",
        )
    cf = _find_control_flow_target(ep)
    if cf is not None:
        return TorchExportRunner._make_eager_runner(
            g2, args, kwargs, reason=f"control_flow: {cf}"
        )
    runner = TorchExportRunner(
        ep,
        backend=backend,
        fallback_device=fallback_device,
        strict=False,
        module=g2,
        module_inputs=args,
    )
    runner.compile()
    return runner


def npux_backend(gm, example_inputs, **options):
    """torch.compile 的自定义 backend；失败时安全退回原 FX GraphModule eager。"""
    t0 = time.perf_counter()
    import torch

    # torch.compile(..., options={...}) 会被 Dynamo 包在 options 键里传入
    if isinstance(options.get("options"), dict):
        options = {**options, **options["options"]}

    # 关键顺序：先初始化 NPU runtime（zeInit），否则 XPU 先初始化 ze_loader 会让
    # NPU driver 以 GPU-only 模式落地，后续 NPU 不可见。
    backend = None
    npu_err = None
    try:
        from ..backends.npu import NpuBackend

        backend = NpuBackend()
        if not backend.available():
            npu_err = getattr(backend, "_err", None) or "NPU 不可用"
    except Exception as exc:  # pragma: no cover - 环境相关
        npu_err = f"{type(exc).__name__}: {exc}"

    def _fallback(reason: str, **extra):
        summary = {
            "backend": "npux",
            "status": "fallback",
            "reason": reason,
            "npu_ready": npu_err is None,
            "compile_total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        summary.update(extra)
        _record(summary)
        return gm.forward

    if npu_err is not None:
        return _fallback(f"npu_unavailable: {npu_err}")

    try:
        example_inputs = tuple(example_inputs)
        g2, weight_positions, user_positions = _split_weight_placeholders(
            gm, example_inputs
        )
        # 重写后的 GraphModule 只做导出载体；训练态由 torch.compile 调用方负责，
        # 但 TorchExportRunner 只接受推理态，故这里显式 eval。
        g2.eval()
    except Exception as exc:
        reason = f"compile_failed: {type(exc).__name__}: {exc}"
        return _fallback(reason, npu_ready=True)

    if not user_positions:
        # 无用户输入图（常量/仅权重）：原 gm 执行更直接
        return gm.forward

    # 注意：不能在 Dynamo 调用 backend 的编译阶段内执行 torch.export.export /
    # TorchExportRunner.compile（会重入 eval_frame 上下文并导致进程崩溃）。
    # 因此后端阶段只做图重写并把 export/编译延迟到第一次真实调用（仍在
    # torch.compile 生成的包装函数内，但 Dynamo tracing 已结束）。
    summary = {
        "backend": "npux",
        "status": "pending",
        "reason": None,
        "npu_ready": True,
        "weight_placeholders": len(weight_positions),
        "user_placeholders": len(user_positions),
        "weight_total_bytes": 0,
        "weight_host_view_bytes": 0,
        "weight_host_copy_bytes_peak": 0,
        "weight_host_copy_bytes_released": 0,
        "disk_weight_bytes_written": 0,
        "weight_files_written": 0,
        "compile_total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    _record(summary)
    state: dict[str, Any] = {"runner": None, "failed": False, "closed": False}

    def _close():
        state["closed"] = True
        runner = state.get("runner")
        if runner is not None:
            try:
                runner.close()
            except Exception:
                pass

    def compiled(*args, **kwargs):
        if kwargs:
            return gm.forward(*args, **kwargs)
        if len(args) != len(example_inputs):
            return gm.forward(*args, **kwargs)
        user_args = [args[i] for i in user_positions]
        if state["failed"]:
            return gm.forward(*args)
        if state["runner"] is None:
            try:
                fallback_device = _infer_fallback_device(options, user_args)
                runner = _build_runtime_runner(
                    g2, user_args, backend, fallback_device
                )
                global _LAST_RUNNER
                _LAST_RUNNER = runner
                state["runner"] = runner
                summary.update(
                    _summarize_runner(
                        runner,
                        {
                            "weight_placeholders": len(weight_positions),
                            "user_placeholders": len(user_positions),
                            # backend 回调本身耗时（不含延迟到首次运行期的 export/compile）
                            "backend_callback_ms": round(
                                (time.perf_counter() - t0) * 1000.0, 3
                            ),
                        },
                    )
                )
                if summary.get("degraded") or summary.get("eager_fallback"):
                    summary["status"] = "fallback"
                    summary["reason"] = summary.get("degrade_reason") or summary.get("reason")
                else:
                    summary["status"] = "compiled"
                    summary["reason"] = None
            except Exception as exc:
                state["failed"] = True
                summary.update(
                    {
                        "status": "fallback",
                        "reason": f"compile_failed: {type(exc).__name__}: {exc}",
                    }
                )
                return gm.forward(*args)
        return state["runner"].run(*user_args)

    compiled._npux_runner = lambda: state["runner"]  # type: ignore[attr-defined]
    compiled._npux_summary = summary  # type: ignore[attr-defined]
    compiled._npux_close = _close  # type: ignore[attr-defined]
    return compiled


def register_npux_backend() -> bool:
    """把 backend="npux" 注册到 torch._dynamo（幂等）；返回是否已可用。"""
    global _REGISTERED
    try:
        import torch._dynamo as dynamo

        if "npux" in dynamo.list_backends():
            _REGISTERED = True
            return True
        dynamo.register_backend(npux_backend, name="npux", tags=("npux",))
        _REGISTERED = True
        return True
    except Exception:
        return False


# 导入本模块即注册，满足文档里的「import 后直接 backend="npux"」三行接入。
register_npux_backend()

__all__ = [
    "npux_backend",
    "register_npux_backend",
    "last_compile_summary",
    "last_runner",
    "compile_history",
    "clear_compile_history",
]
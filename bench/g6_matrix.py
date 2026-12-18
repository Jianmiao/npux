"""G6 泛化回归矩阵：一条命令跑「基准模型 × 权重格式 × 设备组合」。

矩阵三层（全部走真实执行，不用 mock 数据）：
  1. 基准模型 × 设备（ONNX 原生权重）：resnet18 / mobilenetv2 / bert-base /
     whisper-tiny-encoder / qwen2.5-0.5b-prefill × CPU / NPU / GPU；
     指标：cos / max_abs（对 CPU 参考）、时延 median/min、形状、NPU 覆盖率。
  2. 权重格式 × 设备组合（mobilenetv2 两段 pack，G4 原生挂载不落 weights.bin）：
     ONNX / safetensors / pth / gguf × CPU / NPU / GPU / 混合（NPU+CPU）；
     另跑 mobilenetv2_2seg 的 4 种混合设备组合。
  3. 混合回退 / 缺口探针：abs_relu 自动混合（Abs 落 CPU）；GPU 对 Abs 的
     显式不支持会原样记录成 expected_gap，不冒充通过。

判据：
  · 任一模型/格式/设备 cell 执行失败、输出形状不一致、cos < 0.999 或非有限值 → 红；
  · expected_fallback / expected_gap 只作为已知缺口记录，不冒充通过也不计红线；
  · 退出码 0 表示矩阵全绿，1 表示有红线。

用法：
  python bench/g6_matrix.py
  python bench/g6_matrix.py --models mobilenetv2 --reps 1
  python bench/g6_matrix.py --out artifacts/g6 --no-formats
输出：
  artifacts/g6/g6_matrix.json（机器可读）
  artifacts/g6/g6_report.md（人读报表）
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import sys
import time
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

warnings.filterwarnings("ignore", message="The given NumPy array is not writable.*")

BASELINE_JSON = os.path.join(ROOT, "bench", "baseline.json")
MODEL_ORDER = ["resnet18", "mobilenetv2", "bert-base", "whisper-tiny-encoder",
               "qwen2.5-0.5b-prefill"]
DEVICES = ("cpu", "npu", "gpu")
PLAN_NAMES = ("cpu", "npu", "gpu", "mixed")
FORMATS = ("onnx", "safetensors", "pth", "gguf")
COS_MIN = 0.999
MOBILENET_PACK = os.path.join(ROOT, "artifacts", "packs", "mobilenetv2_2seg")
ABS_RELU_ONNX = os.path.join(ROOT, "bench", "artifacts", "p5", "abs_relu.onnx")


# --------------------------------------------------------------------------- 基础工具
def cos_maxabs(got, ref) -> tuple[float, float]:
    """返回 (余弦相似度, 最大绝对误差)；形状不一致直接抛 ValueError。"""
    a = np.asarray(got, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: got {list(a.shape)} vs ref {list(b.shape)}")
    a = a.ravel()
    b = b.ravel()
    if a.size == 0:
        return 1.0, 0.0
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("nan"), float("nan")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0, 0.0
    if na == 0.0 or nb == 0.0:
        return 0.0, float(np.max(np.abs(a - b)))
    cos = float((a @ b) / (na * nb))
    return cos, float(np.max(np.abs(a - b)))


def make_cell(got, ref, *, threshold: float = COS_MIN, **extra) -> dict:
    """把一次执行结果归类为 ok/fail，并附带 cos/max_abs/shape。"""
    try:
        cos, max_abs = cos_maxabs(got, ref)
        shape = list(np.asarray(got).shape)
        ok = (math.isfinite(cos) and math.isfinite(max_abs) and cos >= threshold)
        cell = {"status": "ok" if ok else "fail", "ok": bool(ok),
                "cos": round(cos, 8) if math.isfinite(cos) else None,
                "max_abs": round(max_abs, 8) if math.isfinite(max_abs) else None,
                "shape": shape, "threshold": threshold}
        if not ok:
            cell["error"] = f"accuracy gate failed: cos={cos:.8f}, max_abs={max_abs:.8f}"
    except Exception as exc:  # noqa: BLE001
        cell = {"status": "fail", "ok": False, "cos": None, "max_abs": None,
                "shape": None, "threshold": threshold,
                "error": f"{type(exc).__name__}: {exc}"}
    cell.update(extra)
    return cell


def error_cell(exc: BaseException, **extra) -> dict:
    lines = [ln for ln in str(exc).strip().splitlines() if ln.strip()]
    msg = lines[-1][:300] if lines else ""
    cell = {"status": "fail", "ok": False, "cos": None, "max_abs": None,
            "shape": None, "error": f"{type(exc).__name__}: {msg}"}
    cell.update(extra)
    return cell


def time_callable(fn, reps: int = 3, warmup: int = 1) -> dict:
    """预热后执行 reps 次，返回毫秒 median/min/samples。"""
    for _ in range(max(0, int(warmup))):
        fn()
    samples = []
    for _ in range(max(1, int(reps))):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": round(float(statistics.median(samples)), 3),
        "min_ms": round(float(min(samples)), 3),
        "samples_ms": [round(x, 3) for x in samples],
    }


def _seed_for(name: str) -> int:
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16) % (2 ** 31 - 1)


def feeds_for(name: str, baseline_models: dict) -> dict[str, np.ndarray]:
    spec = baseline_models[name]["inputs"]
    rng = np.random.default_rng(_seed_for(name))
    return {k: (rng.standard_normal(tuple(v)) * 0.5).astype(np.float32)
            for k, v in spec.items()}


def _clean_error(exc: BaseException) -> str:
    lines = [ln for ln in str(exc).strip().splitlines() if ln.strip()]
    return f"{type(exc).__name__}: {lines[-1][:300] if lines else ''}"


def _extract_blocked_ops(msg: str) -> list[str]:
    """从错误消息里抽取点名的算子，便于看矩阵直接定位。"""
    ops = []
    for pat in (r"不支持这些算子：\[(.*?)\]", r"不支持\s*(\w+)（", r"with type:\s*(\w+)",
                r"算子\s+(\w+)"):
        for m in re.finditer(pat, msg):
            body = m.group(1)
            for tok in re.findall(r"[A-Za-z][A-Za-z0-9_]*", body):
                if tok not in ops:
                    ops.append(tok)
    return ops


# --------------------------------------------------------------------------- 覆盖率
def run_coverage(path: str) -> dict:
    """调用 npux.coverage.report，只保留可读摘要（不把大列表塞进报表）。"""
    try:
        from npux import coverage
        r = coverage.report(path, fold=True, query=True)
    except Exception as exc:  # noqa: BLE001
        return {"error": _clean_error(exc)}
    fb = r.get("fallback_by_type")
    if isinstance(fb, str):
        try:
            fb = json.loads(fb)
        except Exception:  # noqa: BLE001
            pass
    if not isinstance(fb, dict):
        fb = {}
    out = {}
    for k in ("layers_total", "layers_on_npu", "coverage", "layers_compute",
              "compute_on_npu", "coverage_compute", "frontend_blocked",
              "npu_unsupported", "blocked_op", "dynamic_blocked", "error"):
        if k in r:
            out[k] = r[k]
    out["fallback_by_type"] = fb
    if r.get("fallback_layers"):
        # report 里 fallback_layers 可能是 list 或字符串；统计非 Const 的缺口类型
        fl = r["fallback_layers"]
        if isinstance(fl, str):
            try:
                fl = json.loads(fl)
            except Exception:  # noqa: BLE001
                fl = []
        if isinstance(fl, list):
            by_type: dict[str, int] = {}
            for item in fl:
                if isinstance(item, dict) and item.get("type") not in (None, "Const", "Parameter"):
                    t = str(item.get("type"))
                    by_type[t] = by_type.get(t, 0) + 1
            out["non_const_fallback_by_type"] = by_type
    return out


# --------------------------------------------------------------------------- 模型矩阵
def run_models_matrix(args, baseline_models: dict, out: dict) -> dict[str, np.ndarray]:
    import npux as nf

    names = args.models or list(MODEL_ORDER)
    refs: dict[str, np.ndarray] = {}
    rows = []
    for name in names:
        if name not in baseline_models:
            rows.append({"model": name, "devices": {}, "gaps": [
                {"kind": "asset", "detail": f"baseline.json 中没有模型 {name}"}]})
            continue
        mdl_path = os.path.join(ROOT, "models", f"{name}.onnx")
        row = {"model": name, "path": f"models/{name}.onnx", "devices": {}, "gaps": []}
        if not os.path.isfile(mdl_path):
            for dev in DEVICES:
                row["devices"][dev] = error_cell(
                    FileNotFoundError(mdl_path), device=dev)
            row["gaps"].append({"kind": "asset", "detail": "ONNX 模型文件缺失"})
            rows.append(row)
            continue
        feeds = feeds_for(name, baseline_models)
        cov = run_coverage(mdl_path)
        row["coverage"] = cov
        if cov.get("frontend_blocked") or cov.get("npu_unsupported") or cov.get("blocked_op"):
            row["gaps"].append({
                "kind": "coverage",
                "detail": f"blocked_op={cov.get('blocked_op')} "
                          f"frontend_blocked={cov.get('frontend_blocked')} "
                          f"npu_unsupported={cov.get('npu_unsupported')} "
                          f"error={cov.get('error')}",
            })
        cpu_ref = None
        for dev in DEVICES:
            m = None
            try:
                t0 = time.perf_counter()
                m = nf.load(mdl_path, device=dev)
                y0 = list(m.run(feeds).values())[0]
                cold_s = time.perf_counter() - t0
                y = np.asarray(y0)
                timing = time_callable(lambda m=m, feeds=feeds: m.run(feeds),
                                       reps=args.reps, warmup=1)
                if dev == "cpu":
                    cpu_ref = y.copy()
                    cell = make_cell(y, cpu_ref, device=dev)
                else:
                    cell = (make_cell(y, cpu_ref, device=dev) if cpu_ref is not None
                            else error_cell(RuntimeError("CPU 参考输出缺失"), device=dev))
                cell.update(timing)
                cell["cold_s"] = round(cold_s, 3)
                cell["devices"] = [dev]
                cell["weights_format"] = "onnx"
                row["devices"][dev] = cell
            except Exception as exc:  # noqa: BLE001
                row["devices"][dev] = error_cell(exc, device=dev)
            finally:
                if m is not None:
                    try:
                        m.close()
                    except Exception:  # noqa: BLE001
                        pass
        if cpu_ref is not None:
            refs[name] = cpu_ref
        rows.append(row)
    out["models"] = rows
    return refs


# --------------------------------------------------------------------------- 混合执行
def _run_pack_exec(pack_obj, plan, feeds: dict[str, np.ndarray], reps: int,
                   *, capture_runtime: bool = False) -> dict:
    """打开一次 pack 执行器，输出 + 纯执行时延（可选带 NPU native_stats）。"""
    from npux.dynamic.segment_graph import open_pack_executors

    res = {}
    pack2, graph, plan_obj, ex_map, fb_obj, close_fn, devices = open_pack_executors(
        pack_obj, plan=plan, fallback=None, log=lambda _s: None)
    try:
        if capture_runtime and "npu" in ex_map:
            rt = getattr(ex_map["npu"], "runtime", None)
            if rt is not None:
                res["native_stats"] = dict(getattr(rt, "native_stats", {}) or {})
        out = graph.run(ex_map, feeds, plan=plan_obj, record=[], fallback=None)
        timing = time_callable(
            lambda: graph.run(ex_map, feeds, plan=plan_obj, record=[], fallback=None),
            reps=reps, warmup=1)
        res["output"] = out
        res["devices"] = list(devices)
        res["plan"] = plan_obj.to_dict()
        res["segments"] = [{"segment": nm, "device": plan_obj.device_for(nm)}
                           for nm in graph.seg_by_name]
        res["timing"] = timing
    finally:
        close_fn()
    return res


def run_mixed_cases(args, refs: dict[str, np.ndarray], out: dict) -> None:
    from npux.dynamic.weightpack import WeightPack

    baseline_models = json.load(open(BASELINE_JSON, encoding="utf-8"))["models"]
    cases = []
    if not os.path.isdir(MOBILENET_PACK):
        out["mixed_cases"] = [{
            "case": "mobilenetv2_2seg", "status": "fail", "ok": False,
            "error": f"缺两段 pack：{MOBILENET_PACK}",
        }]
        return
    feeds = feeds_for("mobilenetv2", baseline_models)
    x = feeds["input"]
    ref = refs.get("mobilenetv2")
    if ref is None:
        import npux as nf
        m = nf.load(os.path.join(ROOT, "models", "mobilenetv2.onnx"), device="cpu")
        try:
            ref = np.asarray(list(m.run(feeds).values())[0])
        finally:
            m.close()

    pack_obj_proto = WeightPack.load(MOBILENET_PACK)
    # 按 pack 里的 segment 顺序构造 2 段混合组合
    seg_names = [s["name"] for s in pack_obj_proto.segments]
    if len(seg_names) < 2:
        out["mixed_cases"] = [{"case": "mobilenetv2_2seg", "status": "fail",
                               "ok": False, "error": "pack 不是多段"}]
        return
    a, b = seg_names[0], seg_names[1]
    plans = [("npu+cpu", a, "npu", b, "cpu"), ("npu+gpu", a, "npu", b, "gpu"),
             ("gpu+cpu", a, "gpu", b, "cpu"), ("cpu+gpu", a, "cpu", b, "gpu")]
    for label, sa, da, sb, db in plans:
        plan = {"default": db, "segments": {sa: da, sb: db}}
        case = {"case": f"mobilenetv2_2seg/{label}", "model": "mobilenetv2",
                "pack": os.path.relpath(MOBILENET_PACK, ROOT).replace("\\", "/"),
                "device_plan": label, "plan": plan}
        try:
            pack_obj = WeightPack.load(MOBILENET_PACK)
            r = _run_pack_exec(pack_obj, plan, {"input": x}, args.reps)
            cell = make_cell(r["output"]["output"], ref)
            cell.update(r["timing"])
            cell.update({
                "model": "mobilenetv2", "pack": case["pack"],
                "device_plan": label, "plan": plan,
                "segments": r["segments"], "devices": r["devices"],
                "weights_format": "pack",
            })
            cell["case"] = case["case"]
            cases.append(cell)
        except Exception as exc:  # noqa: BLE001
            c = error_cell(exc, case=case["case"], model="mobilenetv2",
                           pack=case["pack"], device_plan=label, plan=plan,
                           weights_format="pack")
            cases.append(c)
    out["mixed_cases"] = cases


# --------------------------------------------------------------------------- 格式矩阵
def _read_onnx_initializers(path: str) -> dict[str, np.ndarray]:
    import onnx
    from onnx import numpy_helper

    m = onnx.load(path)
    return {i.name: np.asarray(numpy_helper.to_array(i)) for i in m.graph.initializer}


def prepare_native_format_files(weights: dict[str, np.ndarray], native_dir: str,
                                onnx_source: str) -> dict[str, dict]:
    """把同一份权重写进四种格式文件；ONNX 直接用真实模型文件。"""
    from npux.formats import safetensors_fmt, torch_fmt

    os.makedirs(native_dir, exist_ok=True)
    files: dict[str, dict] = {
        "onnx": {"path": os.path.abspath(onnx_source),
                 "bytes": os.path.getsize(onnx_source)},
    }
    st_path = os.path.join(native_dir, "mobilenetv2.safetensors")
    safetensors_fmt.save(st_path, {k: np.ascontiguousarray(v) for k, v in weights.items()})
    files["safetensors"] = {"path": os.path.abspath(st_path),
                            "bytes": os.path.getsize(st_path)}

    import torch
    from npux.formats import torch_fmt as _torch_fmt
    pt_path = os.path.join(native_dir, "mobilenetv2.pth")
    _torch_fmt.save(pt_path, {k: torch.from_numpy(np.ascontiguousarray(v))
                              for k, v in weights.items()})
    files["pth"] = {"path": os.path.abspath(pt_path),
                    "bytes": os.path.getsize(pt_path)}

    gg_path = os.path.join(native_dir, "mobilenetv2.gguf")
    from gguf import GGUFWriter
    w = GGUFWriter(gg_path, "mobilenetv2")
    for k, v in weights.items():
        w.add_tensor(k, np.ascontiguousarray(v))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    files["gguf"] = {"path": os.path.abspath(gg_path),
                     "bytes": os.path.getsize(gg_path)}
    return files


def _prepare_mounted_pack(src_pack: str, dst_pack: str, fmt: str, native_path: str) -> str:
    """复制两段 pack，改成 native_source 挂载模式并去掉 weights.bin。"""
    if os.path.isdir(dst_pack):
        shutil.rmtree(dst_pack)
    shutil.copytree(src_pack, dst_pack, ignore=shutil.ignore_patterns("__pycache__"))
    pack_json = os.path.join(dst_pack, "pack.json")
    data = json.load(open(pack_json, "r", encoding="utf-8"))
    for seg in data.get("segments", []):
        for wt in seg.get("weights", []):
            if wt.get("input"):
                wt["native_name"] = wt["input"]
            elif wt.get("native_name") is None:
                wt["native_name"] = str(wt.get("name", "")).split("::")[-1]
    data["native_source"] = {"format": fmt, "path": os.path.abspath(native_path)}
    data["pool"] = None
    meta = dict(data.get("metadata") or {})
    meta["g6_native_mount"] = True
    data["metadata"] = meta
    json.dump(data, open(pack_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    wb = os.path.join(dst_pack, "weights.bin")
    if os.path.exists(wb):
        os.remove(wb)
    man_path = os.path.join(dst_pack, "manifest.json")
    if os.path.isfile(man_path):
        try:
            man = json.load(open(man_path, "r", encoding="utf-8"))
            for seg in man.get("segments", []):
                for wt in seg.get("weights", []):
                    if wt.get("input"):
                        wt["native_name"] = wt["input"]
            man["native_source"] = data["native_source"]
            man["pool"] = None
            json.dump(man, open(man_path, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2)
        except Exception:  # noqa: BLE001
            pass
    return dst_pack


def run_format_matrix(args, refs: dict[str, np.ndarray], out: dict,
                      out_dir: str) -> None:
    from npux.dynamic.weightpack import WeightPack

    baseline_models = json.load(open(BASELINE_JSON, encoding="utf-8"))["models"]
    onnx_path = os.path.join(ROOT, "models", "mobilenetv2.onnx")
    weights = _read_onnx_initializers(onnx_path)
    native_dir = os.path.join(out_dir, "native")
    files = prepare_native_format_files(weights, native_dir, onnx_path)
    feeds = feeds_for("mobilenetv2", baseline_models)
    x = feeds["input"]
    ref = refs.get("mobilenetv2")
    if ref is None:
        import npux as nf
        m = nf.load(onnx_path, device="cpu")
        try:
            ref = np.asarray(list(m.run(feeds).values())[0])
        finally:
            m.close()

    plans = {
        "cpu": "cpu",
        "npu": "npu",
        "gpu": "gpu",
        "mixed": {"default": "cpu", "segments": {"mnet_a": "npu", "mnet_b": "cpu"}},
    }
    fmt_rows = []
    pack_root = os.path.join(out_dir, "packs")
    os.makedirs(pack_root, exist_ok=True)
    for fmt in FORMATS:
        row = {"format": fmt, "native": files[fmt], "cells": {}}
        try:
            pack_dir = _prepare_mounted_pack(
                MOBILENET_PACK, os.path.join(pack_root, f"mobilenetv2_2seg_{fmt}"),
                fmt, files[fmt]["path"])
            pack_obj = WeightPack.load(pack_dir)
            val = pack_obj.validate()
            row["native_mount"] = bool(pack_obj.native_mounted)
            row["weights_bin"] = os.path.exists(os.path.join(pack_dir, "weights.bin"))
            row["tensors"] = val.get("tensors")
        except Exception as exc:  # noqa: BLE001
            row["setup_error"] = _clean_error(exc)
            for pn in PLAN_NAMES:
                row["cells"][pn] = error_cell(exc, format=fmt, device_plan=pn)
            fmt_rows.append(row)
            continue
        for pname in PLAN_NAMES:
            plan = plans[pname]
            try:
                pack_obj = WeightPack.load(pack_dir)
                r = _run_pack_exec(pack_obj, plan, {"input": x}, args.reps,
                                   capture_runtime=(pname in ("npu", "mixed")))
                cell = make_cell(r["output"]["output"], ref)
                cell.update(r["timing"])
                cell.update({"model": "mobilenetv2_2seg", "format": fmt,
                             "device_plan": pname, "plan": r["plan"],
                             "segments": r["segments"], "devices": r["devices"],
                             "weights_format": fmt,
                             "native_mount": row["native_mount"],
                             "weights_bin": row["weights_bin"]})
                if r.get("native_stats"):
                    st = r["native_stats"]
                    cell["native_stats"] = {
                        "pool_source": st.get("pool_source"),
                        "native_format": st.get("native_format"),
                        "native_weights": st.get("native_weights"),
                        "direct_weights": st.get("native_direct_weights"),
                        "converted_weights": st.get("native_converted_weights"),
                        "fill_s": round(float(st.get("native_fill_s", 0.0)), 4),
                    }
                row["cells"][pname] = cell
            except Exception as exc:  # noqa: BLE001
                row["cells"][pname] = error_cell(exc, model="mobilenetv2_2seg",
                                                 format=fmt, device_plan=pname,
                                                 weights_format=fmt)
        fmt_rows.append(row)
    out["formats"] = fmt_rows


# --------------------------------------------------------------------------- 回退/缺口探针
def run_fallback_probes(args, out: dict) -> None:
    import npux as nf

    probes = []
    if not os.path.isfile(ABS_RELU_ONNX):
        out["fallback_probes"] = [{
            "probe": "abs_relu", "status": "skip", "detail": "abs_relu.onnx 不存在"}]
        return
    x = np.random.RandomState(0).randn(1, 8).astype(np.float32)
    ref = None
    m = nf.load(ABS_RELU_ONNX, device="cpu")
    try:
        ref = np.asarray(list(m.run({"x": x}).values())[0])
    finally:
        m.close()

    # auto：NPU 不支持的 Abs 应被切成 CPU 段，Relu/Add 落 NPU，记录 fallback 段
    try:
        m = nf.load(ABS_RELU_ONNX, device="auto")
        try:
            y = np.asarray(list(m.run({"x": x}).values())[0])
            cg = list(m._compiled.values())[0]
            pl = getattr(cg, "plan", None)
            segs = []
            if pl is not None:
                for s in pl.segments:
                    segs.append({"backend": s.backend,
                                 "ops": [op.type for op in s.ops]})
            cos, max_abs = cos_maxabs(y, ref)
            mixed = len({s["backend"] for s in segs}) > 1
            fallback_ops = []
            for s in segs:
                if s["backend"] == "cpu":
                    for op in s["ops"]:
                        if op not in fallback_ops:
                            fallback_ops.append(op)
            ok = bool(mixed and cos >= COS_MIN)
            probes.append({
                "probe": "abs_relu/auto", "model": "abs_relu.onnx",
                "mode": "auto_mixed", "status": "expected_fallback" if ok else "fail",
                "ok": bool(ok), "mixed": mixed, "segments": segs,
                "fallback_ops": fallback_ops, "cos": round(cos, 8),
                "max_abs": round(max_abs, 8), "threshold": COS_MIN,
                "note": "NPU 不支持 Abs → 自动切到 CPU，其余段落 NPU",
            })
        finally:
            m.close()
    except Exception as exc:  # noqa: BLE001
        probes.append({"probe": "abs_relu/auto", "model": "abs_relu.onnx",
                       "mode": "auto_mixed", "status": "fail", "ok": False,
                       "error": _clean_error(exc)})

    # GPU 显式跑 Abs：应明确报不支持并点名算子（这是缺口定位样例，不是红线）
    try:
        m = nf.load(ABS_RELU_ONNX, device="gpu")
        try:
            y = np.asarray(list(m.run({"x": x}).values())[0])
            cos, max_abs = cos_maxabs(y, ref)
            ok = cos >= COS_MIN
            probes.append({"probe": "abs_relu/gpu", "model": "abs_relu.onnx",
                           "mode": "gpu_explicit", "status": "ok" if ok else "fail",
                           "ok": bool(ok), "cos": round(cos, 8),
                           "max_abs": round(max_abs, 8)})
        finally:
            m.close()
    except Exception as exc:  # noqa: BLE001
        msg = _clean_error(exc)
        blocked = _extract_blocked_ops(msg)
        expected = bool(blocked) or "ClUnsupported" in msg or "不支持" in msg
        probes.append({
            "probe": "abs_relu/gpu", "model": "abs_relu.onnx",
            "mode": "gpu_explicit",
            "status": "expected_gap" if expected else "fail",
            "ok": False if not expected else None,
            "known_gap": bool(expected), "blocked_ops": blocked,
            "error": msg,
            "note": "GPU 后端未实现 Abs；矩阵直接点名算子，后续按名补 kernel",
        })
    out["fallback_probes"] = probes


# --------------------------------------------------------------------------- 汇总/报表
def collect_cells(result: dict) -> list[dict]:
    cells = []
    for row in result.get("models", []):
        for dev, c in (row.get("devices") or {}).items():
            x = dict(c)
            x.setdefault("model", row.get("model"))
            x.setdefault("device", dev)
            x.setdefault("device_plan", dev)
            x.setdefault("format", "onnx")
            x["_group"] = "models"
            cells.append(x)
    for c in result.get("mixed_cases", []) or []:
        x = dict(c)
        x.__setitem__("_group", "mixed")
        x.setdefault("format", "pack")
        cells.append(x)
    for row in result.get("formats", []) or []:
        for pname, c in (row.get("cells") or {}).items():
            x = dict(c)
            x.setdefault("model", "mobilenetv2_2seg")
            x.setdefault("format", row.get("format"))
            x.setdefault("device_plan", pname)
            x["_group"] = "formats"
            cells.append(x)
    return cells


def summarize_result(result: dict) -> dict:
    cells = collect_cells(result)
    passed = sum(1 for c in cells if c.get("status") == "ok")
    failed_cells = [c for c in cells if c.get("status") != "ok"]
    probes = result.get("fallback_probes") or []
    expected_gaps = [p for p in probes if p.get("status") == "expected_gap"]
    expected_fallbacks = [p for p in probes if p.get("status") == "expected_fallback"]
    probe_fails = [p for p in probes if p.get("status") == "fail"]
    gaps = []
    for row in result.get("models", []) or []:
        for g in row.get("gaps", []) or []:
            x = dict(g)
            x.setdefault("model", row.get("model"))
            x.setdefault("status", "open")
            gaps.append(x)
        cov = row.get("coverage") or {}
        unc = cov.get("layers_total")
        on_npu = cov.get("layers_on_npu")
        if isinstance(unc, int) and isinstance(on_npu, int) and unc > on_npu:
            # 只有计算层没上 NPU 才算缺口；Const/Parameter 是常量层，不算
            comp = cov.get("coverage_compute")
            if comp is not None and comp < 1.0:
                gaps.append({
                    "model": row.get("model"), "kind": "coverage",
                    "detail": f"计算层覆盖 {comp:.4f}，fallback={cov.get('fallback_by_type')}",
                    "status": "open",
                })
    for p in probes:
        if p.get("status") == "expected_gap":
            gaps.append({
                "model": p.get("model"), "kind": "backend_unsupported",
                "op": ",".join(p.get("blocked_ops") or []) or None,
                "detail": p.get("error"), "status": "known_gap",
            })
        if p.get("status") == "expected_fallback":
            gaps.append({
                "model": p.get("model"), "kind": "runtime_fallback",
                "op": ",".join(p.get("fallback_ops") or []) or None,
                "detail": f"自动混合段 {p.get('segments')}", "status": "handled",
            })
    green = (len(failed_cells) == 0 and len(probe_fails) == 0 and len(cells) > 0)
    summary = {
        "green": bool(green),
        "total_cells": len(cells),
        "passed": passed,
        "failed": len(failed_cells) + len(probe_fails),
        "failed_cells": [
            {"model": c.get("model"), "format": c.get("format"),
             "device_plan": c.get("device_plan"), "error": c.get("error")}
            for c in failed_cells
        ] + [{"probe": p.get("probe"), "error": p.get("error")} for p in probe_fails],
        "expected_gaps": len(expected_gaps),
        "expected_fallbacks": len(expected_fallbacks),
        "models": len(result.get("models", []) or []),
        "formats": len(result.get("formats", []) or []),
        "device_plans": list(PLAN_NAMES),
        "gaps": gaps,
    }
    result["summary"] = summary
    return summary


def _cell_text(cell: dict | None) -> str:
    if not cell:
        return "-"
    st = str(cell.get("status", "?")).upper()
    if cell.get("status") != "ok":
        err = str(cell.get("error") or "")[:60].replace("|", "/")
        return f"{st} ({err})"
    cos = cell.get("cos")
    med = cell.get("median_ms")
    cs = "-" if cos is None else f"{cos:.6f}"
    ms = "-" if med is None else f"{med:.2f}ms"
    return f"OK cos={cs} {ms}"


def _fmt_pct(v) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v) * 100:.2f}%"
    except Exception:  # noqa: BLE001
        return str(v)


def render_markdown(result: dict) -> str:
    summary = result.get("summary") or summarize_result(result)
    lines = []
    lines.append("# NPUX G6 泛化回归矩阵报表")
    lines.append("")
    lines.append(f"- 生成时间：{result.get('generated_at', '-')}")
    lines.append(f"- 结论：**{'ALL GREEN' if summary.get('green') else 'RED'}** "
                 f"（cells {summary.get('passed')}/{summary.get('total_cells')}，"
                 f"failed={summary.get('failed')}，expected_gaps={summary.get('expected_gaps')}）")
    lines.append(f"- 阈值：cos ≥ {result.get('thresholds', {}).get('cos_min', COS_MIN)}，"
                 "形状一致、数值有限；latency 仅记录不设硬红线")
    lines.append(f"- 环境：{result.get('environment', {}).get('platform', '-')} / "
                 f"python {result.get('environment', {}).get('python', '-')}")
    if summary.get("failed_cells"):
        lines.append("")
        lines.append("**红线失败项：**")
        for f in summary["failed_cells"]:
            lines.append(f"- {f}")
    lines.append("")
    lines.append("## 1. 基准模型 × 设备矩阵（ONNX）")
    lines.append("")
    lines.append("| 模型 | NPU 层数/总层数 | 计算覆盖 | 缺口算子 | CPU | NPU | GPU |")
    lines.append("|---|---:|---:|---|---|---|---|")
    for row in result.get("models", []):
        cov = row.get("coverage") or {}
        layers = f"{cov.get('layers_on_npu', '-')}/{cov.get('layers_total', '-')}"
        comp = _fmt_pct(cov.get("coverage_compute"))
        gap = cov.get("blocked_op") or cov.get("error") or "-"
        gap = str(gap).replace("|", "/")[:50]
        devs = row.get("devices") or {}
        lines.append(f"| {row.get('model')} | {layers} | {comp} | {gap} | "
                     f"{_cell_text(devs.get('cpu'))} | {_cell_text(devs.get('npu'))} | "
                     f"{_cell_text(devs.get('gpu'))} |")

    mixed = result.get("mixed_cases") or []
    if mixed:
        lines.append("")
        lines.append("## 2. 混合设备执行（mobilenetv2_2seg）")
        lines.append("")
        lines.append("| 用例 | 段路由 | cos | max_abs | median | 状态 |")
        lines.append("|---|---|---:|---:|---:|---|")
        for c in mixed:
            segs = ", ".join(f"{s.get('segment')}:{s.get('device')}"
                             for s in (c.get("segments") or []))
            cos = "-" if c.get("cos") is None else f"{c['cos']:.6f}"
            ma = "-" if c.get("max_abs") is None else f"{c['max_abs']:.6f}"
            ms = "-" if c.get("median_ms") is None else f"{c['median_ms']:.2f}ms"
            st = str(c.get("status", "?")).upper()
            if c.get("error"):
                st += f" ({str(c['error'])[:80]})"
            lines.append(f"| {c.get('case')} | {segs or '-'} | {cos} | {ma} | {ms} | {st} |")

    formats = result.get("formats") or []
    if formats:
        lines.append("")
        lines.append("## 3. 权重格式 × 设备组合（mobilenetv2_2seg 原生挂载，无 weights.bin）")
        lines.append("")
        lines.append("| 格式 | 原生文件 | CPU | NPU | GPU | 混合(NPU+CPU) |")
        lines.append("|---|---:|---|---|---|---|")
        for row in formats:
            cells = row.get("cells") or {}
            nbytes = (row.get("native") or {}).get("bytes")
            size = f"{nbytes / 1e6:.2f}MB" if nbytes else "-"
            lines.append(f"| {row.get('format')} | {size} | "
                         f"{_cell_text(cells.get('cpu'))} | {_cell_text(cells.get('npu'))} | "
                         f"{_cell_text(cells.get('gpu'))} | {_cell_text(cells.get('mixed'))} |")

    probes = result.get("fallback_probes") or []
    if probes:
        lines.append("")
        lines.append("## 4. 混合回退与缺口探针")
        lines.append("")
        lines.append("| 探针 | 状态 | 路由/段 | fallback/blocked 算子 | max_abs | 说明 |")
        lines.append("|---|---|---|---|---:|---|")
        for p in probes:
            segs = "; ".join(
                f"{s.get('backend')}:{'+'.join(s.get('ops', []))}"
                for s in (p.get("segments") or [])) or "-"
            ops = ", ".join(p.get("fallback_ops") or p.get("blocked_ops") or []) or "-"
            ma = "-" if p.get("max_abs") is None else f"{float(p['max_abs']):.6f}"
            note = p.get("note") or p.get("error") or ""
            st = str(p.get("status", "?")).upper()
            lines.append(f"| {p.get('probe')} | {st} | {segs} | {ops} | {ma} | "
                         f"{str(note)[:120].replace('|', '/')} |")

    gaps = summary.get("gaps") or []
    lines.append("")
    lines.append("## 5. 缺口定位汇总")
    lines.append("")
    if gaps:
        lines.append("| 模型 | 类型 | 算子 | 状态 | 说明 |")
        lines.append("|---|---|---|---|---|")
        for g in gaps:
            detail = str(g.get("detail") or "").replace("|", "/").replace("\n", " ")[:160]
            lines.append(f"| {g.get('model')} | {g.get('kind')} | "
                         f"{g.get('op') or '-'} | {g.get('status')} | {detail} |")
    else:
        lines.append("当前矩阵无未解释缺口。")
    lines.append("")
    lines.append("复跑命令：")
    lines.append("")
    lines.append("```")
    lines.append("python bench/g6_matrix.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def finalize_result(result: dict, reps: int, out_dir: str) -> dict:
    result["schema"] = "npux.g6.matrix.v1"
    result["generated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    result["reps"] = int(reps)
    result["thresholds"] = {"cos_min": COS_MIN, "shape": "exact", "finite": True}
    result["environment"] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "root": ROOT,
        "out_dir": os.path.relpath(out_dir, ROOT).replace("\\", "/"),
    }
    summarize_result(result)
    return result


def write_outputs(result: dict, out_dir: str) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "g6_matrix.json")
    md_path = os.path.join(out_dir, "g6_report.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(result))
    return json_path, md_path


# --------------------------------------------------------------------------- 入口
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NPUX G6 泛化回归矩阵")
    ap.add_argument("--models", nargs="*", default=None,
                    help="只跑指定基准模型（默认五个全跑）")
    ap.add_argument("--reps", type=int, default=3, help="时延采样次数（默认 3）")
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts", "g6"),
                    help="输出目录")
    ap.add_argument("--no-formats", action="store_true", help="跳过四格式×设备矩阵")
    ap.add_argument("--no-mixed", action="store_true", help="跳过混合设备矩阵")
    ap.add_argument("--no-probes", action="store_true", help="跳过回退/缺口探针")
    args = ap.parse_args(argv)

    baseline_models = json.load(open(BASELINE_JSON, encoding="utf-8"))["models"]
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    out: dict = {"kind": "g6-regression-matrix"}
    t0 = time.perf_counter()
    refs = run_models_matrix(args, baseline_models, out)
    if not args.no_mixed:
        run_mixed_cases(args, refs, out)
    else:
        out["mixed_cases"] = []
    if not args.no_formats:
        run_format_matrix(args, refs, out, out_dir)
    else:
        out["formats"] = []
    if not args.no_probes:
        run_fallback_probes(args, out)
    else:
        out["fallback_probes"] = []
    finalize_result(out, args.reps, out_dir)
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    json_path, md_path = write_outputs(out, out_dir)
    s = out["summary"]
    print(f"G6 {'ALL GREEN' if s['green'] else 'RED'} "
          f"cells={s['passed']}/{s['total_cells']} failed={s['failed']} "
          f"expected_gaps={s['expected_gaps']} elapsed={out['elapsed_s']}s")
    for row in out.get("models", []):
        devs = row.get("devices") or {}
        print(f"  {row.get('model'):<26} cpu={_cell_text(devs.get('cpu')):<28} "
              f"npu={_cell_text(devs.get('npu')):<28} gpu={_cell_text(devs.get('gpu'))}")
    for row in out.get("formats", []):
        cells = row.get("cells") or {}
        print(f"  format {row.get('format'):<12} "
              f"cpu={_cell_text(cells.get('cpu')):<24} npu={_cell_text(cells.get('npu')):<24} "
              f"gpu={_cell_text(cells.get('gpu')):<24} mixed={_cell_text(cells.get('mixed'))}")
    print(f"  json={json_path}")
    print(f"  md={md_path}")
    if not s["green"]:
        for f in s["failed_cells"]:
            print(f"  FAIL {f}")
    return 0 if s["green"] else 1


if __name__ == "__main__":
    sys.exit(main())
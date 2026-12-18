"""G4 实测：ONNX / safetensors(SDXL) / GGUF(LLM) 原生权重直接挂载。

输出：artifacts/g4/g4_bench.json + 控制台汇总。
运行：
  .venv\\Scripts\\python.exe -u bench\\g4_native_mount_bench.py
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import onnx
import psutil
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1024 / 1024


def cos(a, b) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def dir_files(d: str) -> dict:
    out = {}
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if os.path.isfile(p):
                out[fn] = os.path.getsize(p)
    return out


def bench_mobilenet(out_root: str) -> dict:
    from npux.dynamic import DynamicModelRuntime, build_dynamic_onnx

    onnx_path = os.path.join(ROOT, "models", "mobilenetv2.onnx")
    out_dir = os.path.join(out_root, "mobilenet_mount")
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    t0 = time.perf_counter()
    man = build_dynamic_onnx(
        onnx_path, out_dir, mount_native=True, weight_dtype="float16", log=lambda _s: None
    )
    export_s = time.perf_counter() - t0
    files = dir_files(out_dir)
    assert "weights.bin" not in files, "挂载型导出不应生成 weights.bin"
    assert man["pool"] is None and man["native_source"]["format"] == "onnx"

    meta_in = man["segments"][0]["inputs"][0]
    rng = np.random.default_rng(123)
    x = (rng.standard_normal(tuple(meta_in["shape"])) * 0.5).astype(np.float32)

    gc.collect()
    rss0 = rss_mb()
    t0 = time.perf_counter()
    rt = DynamicModelRuntime(os.path.join(out_dir, "manifest.json"), log=lambda _s: None)
    init_s = time.perf_counter() - t0
    rss1 = rss_mb()
    try:
        y = rt.run(**{meta_in["name"]: x})
        stats = dict(rt.native_stats)
        pool_addr = rt.pool_address
        # CPU/GPU 共享池证据：numpy 权重视图指针 == 池基址 + manifest offset
        w0 = man["segments"][0]["weights"][0]
        wv = rt.weight_view(w0["name"])
        shared_ptr_ok = (wv.ctypes.data == pool_addr + int(w0["offset"]))
        rt_stats = rt.stats()
    finally:
        rt.close()

    ref = ReferenceEvaluator(onnx.load(onnx_path))
    y_ref = ref.run(None, {meta_in["name"]: x})[0]
    out = {
        "onnx": onnx_path,
        "onnx_bytes": os.path.getsize(onnx_path),
        "out_dir": out_dir,
        "files": files,
        "extra_disk_bytes": sum(files.values()),
        "weights_bin_avoided_bytes": int(man["pool_bytes"]),
        "total_weight_bytes": int(man["total_weight_bytes"]),
        "export_s": round(export_s, 3),
        "init_s": round(init_s, 3),
        "pool_bytes": int(man["pool_bytes"]),
        "pool_load_s": float(rt_stats.get("pool_load_s", 0.0)),
        "native_stats": stats,
        "rss_before_mb": round(rss0, 1),
        "rss_after_mb": round(rss1, 1),
        "rss_delta_mb": round(rss1 - rss0, 1),
        "shared_ptr_ok": bool(shared_ptr_ok),
        "maxabs": float(np.max(np.abs(y.astype(np.float32) - y_ref.astype(np.float32)))),
        "cos": cos(y, y_ref),
        "argmax_equal": bool(int(np.argmax(y)) == int(np.argmax(y_ref))),
    }
    print(f"[mobilenet] export={export_s:.2f}s init={init_s:.2f}s fill={stats.get('native_fill_s'):.3f}s "
          f"maxabs={out['maxabs']:.5g} cos={out['cos']:.8f} shared_ptr={shared_ptr_ok}", flush=True)
    return out


def bench_sdxl(out_root: str, manifest_path: str, ckpt: str) -> dict:
    from npux.dynamic import DynamicModelRuntime

    if not (os.path.isfile(manifest_path) and os.path.isfile(ckpt)):
        return {"skipped": True, "reason": "manifest 或 checkpoint 不存在"}
    man = json.load(open(manifest_path, encoding="utf-8"))
    weights = [w for s in man["segments"] for w in s.get("weights", [])]
    gc.collect()
    rss0 = rss_mb()
    t0 = time.perf_counter()
    rt = DynamicModelRuntime(
        manifest_path, native_weights=ckpt, load_graphs=False, log=lambda _s: None
    )
    init_s = time.perf_counter() - t0
    rss1 = rss_mb()
    try:
        stats = dict(rt.native_stats)
        pool_bytes = rt.pool_bytes
        # 抽查：3x3 卷积（spatial transpose）与普通 2D 权重都与 checkpoint 逐元素一致
        sample_checks = []
        with safe_open(ckpt, framework="pt") as f:
            targets = []
            for w in weights:
                shp = tuple(w["shape"])
                if len(shp) == 4 and shp[2:] == (3, 3):
                    targets.append(w)
                    break
            for w in weights:
                shp = tuple(w["shape"])
                if len(shp) == 2 and w not in targets:
                    targets.append(w)
                    break
            for w in weights:
                if w not in targets:
                    targets.append(w)
                    break
            for w in targets:
                arr = np.ascontiguousarray(f.get_tensor(w["ckpt"]).numpy(), dtype=np.float16)
                if len(arr.shape) == 4 and arr.shape[2:] == (3, 3):
                    arr = np.ascontiguousarray(arr.transpose(0, 1, 3, 2))
                got = rt.weight_view(w["name"])
                sample_checks.append({
                    "name": w["name"], "ckpt": w["ckpt"],
                    "shape": list(got.shape), "exact": bool(np.array_equal(got, arr)),
                })
    finally:
        rt.close()
    out = {
        "manifest": manifest_path,
        "ckpt": ckpt,
        "segments": len(man["segments"]),
        "weight_count": len(weights),
        "pool_bytes": int(pool_bytes),
        "init_s": round(init_s, 3),
        "native_stats": stats,
        "rss_before_mb": round(rss0, 1),
        "rss_after_mb": round(rss1, 1),
        "rss_delta_mb": round(rss1 - rss0, 1),
        "sample_checks": sample_checks,
        "all_samples_exact": all(c["exact"] for c in sample_checks),
        "weights_bin_written": False,
        "load_graphs": False,
        "note": "136x240_dyn 旧版 manifest 与局部重编 blob 端口数存在历史不一致，挂载验收只检权重灌池",
    }
    print(f"[sdxl] init={init_s:.2f}s fill={stats.get('native_fill_s'):.2f}s "
          f"weights={stats.get('native_weights')} direct={stats.get('native_direct_weights')}/"
          f"{stats.get('native_direct_bytes')}B peak_temp={stats.get('native_peak_temp_bytes')}B "
          f"exact={out['all_samples_exact']}", flush=True)
    return out


def _make_llm_tile_onnx(path: str, hidden: int, ffn: int):
    """构造两张真实 Qwen3.5-4B GGUF 张量对应的算子子图（权重占位零值）。"""
    w_norm = np.zeros((hidden,), np.float32)
    w_gate = np.zeros((hidden, ffn), np.float32)  # 目标布局 [in, out] = native.T
    g = helper.make_graph(
        [
            helper.make_node("Mul", ["x", "w_norm"], ["x_norm"], name="norm"),
            helper.make_node("MatMul", ["x_norm", "w_gate"], ["out"], name="gate"),
        ],
        "qwen35_tile",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, hidden])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, ffn])],
        initializer=[
            numpy_helper.from_array(w_norm, "w_norm"),
            numpy_helper.from_array(w_gate, "w_gate"),
        ],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, path)


def bench_gguf(out_root: str, gguf_path: str) -> dict:
    from npux.dynamic import DynamicModelRuntime, build_dynamic_onnx
    from npux.dynamic.native_weights import NativeWeightSource

    if not os.path.isfile(gguf_path):
        return {"skipped": True, "reason": "GGUF 不存在"}

    # 1) 真实 GGUF 索引（426 张量）耗时
    t0 = time.perf_counter()
    with NativeWeightSource(gguf_path) as src:
        open_s = time.perf_counter() - t0
        desc = src.descriptor()
        raw_bytes = sum(int(src.info(n).get("raw_nbytes", 0)) for n in src.names)
        logical_bytes = sum(int(src.info(n).get("nbytes", 0)) for n in src.names)
        quantized_tensors = sum(1 for n in src.names if src.info(n).get("quantized"))
        gate_info = src.info("blk.0.ffn_gate.weight")
        norm_info = src.info("blk.0.attn_norm.weight")
        norm_vec = src.view("blk.0.attn_norm.weight").copy()
        gate_t = src.view("blk.0.ffn_gate.weight").T.copy()  # native [9216,2560] -> [2560,9216]
    hidden, ffn = 2560, 9216
    assert tuple(gate_info["shape"]) == (ffn, hidden)

    # 2) 用两张真实 GGUF 张量导出挂载型 NPU 子图（无 weights.bin）
    out_dir = os.path.join(out_root, "gguf_llm_tile_mount")
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    tmpdir = tempfile.mkdtemp(prefix="npux_g4_llm_")
    tile_onnx = os.path.join(tmpdir, "tile.onnx")
    try:
        _make_llm_tile_onnx(tile_onnx, hidden, ffn)
        t0 = time.perf_counter()
        man = build_dynamic_onnx(
            tile_onnx, out_dir, mount_native=True, weight_dtype="float16",
            name="qwen35_4b_tile", log=lambda _s: None,
        )
        export_s = time.perf_counter() - t0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    # 原生来源指到真实 GGUF，并映射张量名（w_gate 需要 [out,in]→[in,out] 转置）
    man["native_source"] = {
        "path": os.path.abspath(gguf_path), "format": "gguf",
        "tensor_count": 2, "transform": None,
    }
    seg = man["segments"][0]
    for w in seg["weights"]:
        if w["name"] == "w_norm":
            w["native_name"] = "blk.0.attn_norm.weight"
        elif w["name"] == "w_gate":
            w["native_name"] = "blk.0.ffn_gate.weight"
            w["native_transform"] = {"type": "transpose", "axes": [1, 0]}
    man_path = os.path.join(out_dir, "manifest.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    files = dir_files(out_dir)
    assert "weights.bin" not in files

    rng = np.random.default_rng(2026)
    x = (rng.standard_normal((1, hidden)) * 0.1).astype(np.float32)
    gc.collect()
    rss0 = rss_mb()
    t0 = time.perf_counter()
    rt = DynamicModelRuntime(man_path, log=lambda _s: None)
    init_s = time.perf_counter() - t0
    rss1 = rss_mb()
    try:
        y = rt.run(x=x)
        stats = dict(rt.native_stats)
        pool_bytes = rt.pool_bytes
    finally:
        rt.close()

    # f16 参考口径：先算 f16 的中间值，再与 NPU 输出对比
    norm_f16 = norm_vec.astype(np.float16).astype(np.float32)
    gate_f16 = gate_t.astype(np.float16).astype(np.float32)
    x_norm = (x * norm_f16).astype(np.float16).astype(np.float32)
    ref = x_norm @ gate_f16
    out = {
        "gguf": gguf_path,
        "gguf_file_bytes": os.path.getsize(gguf_path),
        "index": {
            "open_s": round(open_s, 3),
            "tensor_count": desc["tensor_count"],
            "raw_bytes": int(raw_bytes),
            "logical_f32_bytes": int(logical_bytes),
            "quantized_tensors": int(quantized_tensors),
        },
        "mount_tensors": {
            "blk.0.ffn_gate.weight": dict(gate_info),
            "blk.0.attn_norm.weight": dict(norm_info),
        },
        "subgraph": {"hidden": hidden, "ffn": ffn, "ops": ["Mul", "MatMul"]},
        "out_dir": out_dir,
        "files": files,
        "extra_disk_bytes": sum(files.values()),
        "weights_bin_avoided_bytes": int(man["pool_bytes"]),
        "export_s": round(export_s, 3),
        "init_s": round(init_s, 3),
        "pool_bytes": int(pool_bytes),
        "native_stats": stats,
        "rss_before_mb": round(rss0, 1),
        "rss_after_mb": round(rss1, 1),
        "rss_delta_mb": round(rss1 - rss0, 1),
        "maxabs": float(np.max(np.abs(y.astype(np.float32) - ref))),
        "cos": cos(y, ref),
        "out_shape": list(y.shape),
        "out_absmax": float(np.max(np.abs(y))),
    }
    print(f"[gguf] index={open_s:.3f}s ({desc['tensor_count']} tensors, {quantized_tensors} quantized) "
          f"tile export={export_s:.2f}s init={init_s:.2f}s fill={stats.get('native_fill_s'):.2f}s "
          f"maxabs={out['maxabs']:.5g} cos={out['cos']:.8f}", flush=True)
    return out


def main():
    out_root = os.path.join(ROOT, "artifacts", "g4")
    os.makedirs(out_root, exist_ok=True)
    result = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "host": "REDMIBOOKPRO14"}
    result["mobilenetv2"] = bench_mobilenet(out_root)
    result["sdxl"] = bench_sdxl(
        out_root,
        os.path.join(ROOT, "artifacts", "blobs", "136x240_dyn", "manifest.json"),
        r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors",
    )
    result["llm_gguf"] = bench_gguf(
        out_root, r"E:\AI\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
    )
    out_json = os.path.join(out_root, "g4_bench.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[done] -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
"""离线编译 SDXL 24 段「通用语言」动态权重 blob（权重全部作为 graph input）。

输出：
  artifacts/blobs/136x240_dyn/<seg>.blob / <seg>.json
  artifacts/blobs/136x240_dyn/index.json
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("NPUX_RSS_MB", "14000")

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LATENT = (136, 240)
OUT_DIR = os.path.join(ROOT, "artifacts", "blobs", "136x240_dyn")


def build_one(task):
    seg_name, sg, out_dir = task
    t_all = time.perf_counter()
    blob_path = os.path.join(out_dir, f"{seg_name}.blob")
    meta_path = os.path.join(out_dir, f"{seg_name}.json")
    if os.path.exists(blob_path) and os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        meta["cached"] = True
        return meta

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    try:
        import onnx
        import torch
        from safetensors import safe_open
        from npux import vcl
        from npux.diffusion import seg_compile as SC
        from npux.diffusion import segments as S
        from npux.frontend import OnnxFrontend
        from npux.frontend.ir_export import export_ir

        with safe_open(CKPT, framework="pt") as f:
            mod, inames = SC.build(f, sg, None, torch.float32)
        mod.eval()
        samples = S.seg_samples(inames, sg[3], sg[4], sg[5], sg[8], LATENT)
        t0 = time.perf_counter()
        buf = io.BytesIO()
        torch.onnx.export(mod, tuple(samples), buf, input_names=list(inames),
                          output_names=["y"], opset_version=17,
                          do_constant_folding=False, dynamo=False)
        onnx_bytes = buf.getvalue()
        t_export = time.perf_counter() - t0

        P = {k: tuple(v.shape) for k, v in mod.named_parameters()}
        proto = onnx.load_from_string(onnx_bytes)
        g = proto.graph
        init_names = [t.name for t in g.initializer]
        missing = [k for k in P if k not in init_names]
        extra = [k for k in init_names if k not in P]
        if missing or extra:
            raise RuntimeError(f"{seg_name}: params/initializers mismatch "
                               f"missing={missing[:5]} extra={extra[:5]}")

        weights = []
        kept = []
        for init in list(g.initializer):
            if init.name not in P:
                kept.append(init)
                continue
            dims = [int(d) for d in init.dims]
            nbytes = 2
            for d in dims:
                nbytes *= d
            vi = onnx.helper.make_tensor_value_info(
                init.name, onnx.TensorProto.FLOAT16, dims)
            g.input.append(vi)
            weights.append({"name": init.name, "shape": dims, "nbytes": nbytes})
        del g.initializer[:]
        g.initializer.extend(kept)
        onnx.checker.check_model(proto)

        t0 = time.perf_counter()
        fg = OnnxFrontend().load_proto(proto, name=seg_name)
        xml, wbin = export_ir(fg, weight_dtype="float16")
        ins = [vcl.TensorSpec(i, "f16", len(t.shape)) for i, t in enumerate(fg.inputs)]
        outs = [vcl.TensorSpec(i, "f16", len(t.shape)) for i, t in enumerate(fg.outputs)]
        blob = vcl.Compiler().compile(xml, wbin, ins, outs)
        t_compile = time.perf_counter() - t0

        os.makedirs(out_dir, exist_ok=True)
        tmp = blob_path + ".tmp"
        with open(tmp, "wb") as wf:
            wf.write(blob)
        os.replace(tmp, blob_path)

        meta = {
            "name": seg_name,
            "kind": sg[1],
            "inames": list(inames),
            "blob": f"{seg_name}.blob",
            "blob_bytes": len(blob),
            "onnx_bytes": len(onnx_bytes),
            "weights": weights,
            "weight_bytes": sum(w["nbytes"] for w in weights),
            "export_s": round(t_export, 2),
            "compile_s": round(t_compile, 2),
            "total_s": round(time.perf_counter() - t_all, 2),
        }
        tmp = meta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as wf:
            json.dump(meta, wf, ensure_ascii=False)
        os.replace(tmp, meta_path)
        return meta
    except Exception as e:
        return {"name": seg_name, "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-2000:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="逗号分隔只编这些段")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    from safetensors import safe_open
    from npux.diffusion import seg_compile as SC

    with safe_open(CKPT, framework="pt") as f:
        segs = SC.scan(f)
    if a.only:
        want = {s.strip() for s in a.only.split(",") if s.strip()}
        segs = [s for s in segs if s[0] in want]

    os.makedirs(OUT_DIR, exist_ok=True)
    if a.rebuild:
        for s in segs:
            for ext in (".blob", ".json"):
                p = os.path.join(OUT_DIR, s[0] + ext)
                if os.path.exists(p):
                    os.remove(p)

    tasks = [(s[0], s, OUT_DIR) for s in segs]
    print(f"building {len(tasks)} dynamic segments with {a.workers} workers", flush=True)
    t_all = time.perf_counter()
    metas = []
    if a.workers <= 1:
        for t in tasks:
            m = build_one(t)
            metas.append(m)
            print(f"  {m.get('name')}: " + (
                f"ERR {m['error']}" if "error" in m else
                f"blob={m['blob_bytes']/1e6:.2f}MB w={m['weight_bytes']/1e6:.2f}MB "
                f"exp={m['export_s']}s comp={m['compile_s']}s"
                + (" cached" if m.get("cached") else "")), flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers) as pool:
            for m in pool.imap_unordered(build_one, tasks):
                metas.append(m)
                print(f"  {m.get('name')}: " + (
                    f"ERR {m['error']}" if "error" in m else
                    f"blob={m['blob_bytes']/1e6:.2f}MB w={m['weight_bytes']/1e6:.2f}MB "
                    f"exp={m['export_s']}s comp={m['compile_s']}s"
                    + (" cached" if m.get("cached") else "")), flush=True)

    errs = [m for m in metas if "error" in m]
    if errs:
        for m in errs:
            print(f"ERROR {m['name']}: {m['error']}\n{m.get('trace','')}", flush=True)
        raise SystemExit(1)

    if a.only:
        # 只编子集时不覆盖 index.json（等全量或由 make_index 重算）
        print(f"done subset in {time.perf_counter()-t_all:.1f}s", flush=True)
        return

    # 按 scan 顺序组装 index.json，分配全局 raw pool 偏移（256B 对齐）
    by_name = {m["name"]: m for m in metas}
    align = 256
    off = 0
    segs_out = []
    for s in segs:
        m = by_name[s[0]]
        wlist = []
        for w in m["weights"]:
            off = (off + align - 1) // align * align
            wlist.append({"name": w["name"], "shape": w["shape"],
                          "offset": off, "nbytes": w["nbytes"]})
            off += w["nbytes"]
        segs_out.append({
            "name": m["name"], "kind": m["kind"], "inames": m["inames"],
            "blob": m["blob"], "blob_bytes": m["blob_bytes"],
            "weights": wlist,
        })
    index = {
        "latent": list(LATENT), "dtype": "float16", "align": align,
        "total_bytes": off,
        "total_blob_bytes": sum(s["blob_bytes"] for s in segs_out),
        "segments": segs_out,
    }
    ip = os.path.join(OUT_DIR, "index.json")
    tmp = ip + ".tmp"
    with open(tmp, "w", encoding="utf-8") as wf:
        json.dump(index, wf, ensure_ascii=False)
    os.replace(tmp, ip)
    print(f"index written: segments={len(segs_out)} pool={off/1e6:.2f}MB "
          f"blobs={index['total_blob_bytes']/1e6:.2f}MB "
          f"total={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
"""实验：把 out3+out4+out5 三个连续重段合成为单个动态权重 blob（out345），
生成 index_fuse.json（其余 21 段复用现有 136x240_dyn 目录里的 blob/元数据）。

目的：把每步需要懒加载重建的重图数从 5（共享后 4）进一步降到 3（共享后 2），
观察驱动 workspace 是否仍为单份量级、速度是否提升。
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("NPUX_RSS_MB", "14000")

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LATENT = (136, 240)
OUT_DIR = os.path.join(ROOT, "artifacts", "blobs", "136x240_dyn")


class Up3Seg:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    import onnx
    import torch
    import torch.nn as nn
    from safetensors import safe_open
    from npux import vcl
    from npux.diffusion import segments as S
    from npux.diffusion import seg_compile as SC
    from npux.diffusion.dyn_runtime import _ckpt_param_key
    from npux.frontend import OnnxFrontend
    from npux.frontend.ir_export import export_ir

    blob_path = os.path.join(OUT_DIR, "out345.blob")
    meta_path = os.path.join(OUT_DIR, "out345.json")

    t_all = time.perf_counter()
    class Up3(nn.Module):
        def __init__(self, b3, b4, b5):
            super().__init__()
            self.b3, self.b4, self.b5 = b3, b4, b5

        def forward(self, x, skip0, skip1, skip2, emb, ctx):
            h = self.b3(x, skip0, emb, ctx)
            h = self.b4(h, skip1, emb, ctx)
            h = self.b5(h, skip2, emb, ctx)
            return h

    with safe_open(CKPT, framework="pt") as f:
        segs = {s[0]: s for s in SC.scan(f)}
        m3, _ = SC.build(f, segs["out3"], None, torch.float32)
        m4, _ = SC.build(f, segs["out4"], None, torch.float32)
        m5, _ = SC.build(f, segs["out5"], None, torch.float32)
        mod = Up3(m3, m4, m5).eval()

    s3 = S.seg_samples(["x", "skip", "emb", "ctx"], segs["out3"][3], segs["out3"][4],
                       segs["out3"][5], segs["out3"][8], LATENT)
    s4 = S.seg_samples(["x", "skip", "emb", "ctx"], segs["out4"][3], segs["out4"][4],
                       segs["out4"][5], segs["out4"][8], LATENT)
    s5 = S.seg_samples(["x", "skip", "emb", "ctx"], segs["out5"][3], segs["out5"][4],
                       segs["out5"][5], segs["out5"][8], LATENT)
    inames = ["x", "skip0", "skip1", "skip2", "emb", "ctx"]
    samples = (s3[0], s3[1], s4[1], s5[1], s3[2], s3[3])
    print("samples:", [tuple(t.shape) for t in samples], flush=True)

    t0 = time.perf_counter()
    buf = io.BytesIO()
    torch.onnx.export(mod, samples, buf, input_names=inames,
                      output_names=["y"], opset_version=17,
                      do_constant_folding=False, dynamo=False)
    onnx_bytes = buf.getvalue()
    t_export = time.perf_counter() - t0
    print(f"export {t_export:.1f}s onnx={len(onnx_bytes)/1e6:.1f}MB", flush=True)

    P = {k: tuple(v.shape) for k, v in mod.named_parameters()}
    proto = onnx.load_from_string(onnx_bytes)
    g = proto.graph
    init_names = [t.name for t in g.initializer]
    missing = [k for k in P if k not in init_names]
    extra = [k for k in init_names if k not in P]
    if missing or extra:
        raise RuntimeError(f"params/initializers mismatch missing={missing[:8]} extra={extra[:8]}")
    weights = []
    kept = []
    seg_by_prefix = {"b3.": segs["out3"], "b4.": segs["out4"], "b5.": segs["out5"]}
    for init in list(g.initializer):
        if init.name not in P:
            kept.append(init)
            continue
        dims = [int(d) for d in init.dims]
        nbytes = 2
        for d in dims:
            nbytes *= d
        sg = None
        rest = None
        for pref, cand in seg_by_prefix.items():
            if init.name.startswith(pref):
                sg = cand
                rest = init.name[len(pref):]
                break
        if sg is None:
            raise RuntimeError(f"unmapped initializer {init.name}")
        ckpt_key = _ckpt_param_key(sg[1], sg[2], rest)
        vi = onnx.helper.make_tensor_value_info(init.name, onnx.TensorProto.FLOAT16, dims)
        g.input.append(vi)
        weights.append({"name": init.name, "shape": dims, "nbytes": nbytes,
                        "ckpt": ckpt_key})
    del g.initializer[:]
    g.initializer.extend(kept)
    onnx.checker.check_model(proto)
    print(f"weights: {len(weights)} total {sum(w['nbytes'] for w in weights)/1e6:.1f}MB", flush=True)

    t0 = time.perf_counter()
    fg = OnnxFrontend().load_proto(proto, name="out345")
    xml, wbin = export_ir(fg, weight_dtype="float16")
    ins = [vcl.TensorSpec(i, "f16", len(t.shape)) for i, t in enumerate(fg.inputs)]
    outs = [vcl.TensorSpec(i, "f16", len(t.shape)) for i, t in enumerate(fg.outputs)]
    blob = vcl.Compiler().compile(xml, wbin, ins, outs)
    t_compile = time.perf_counter() - t0
    print(f"compile {t_compile:.1f}s blob={len(blob)/1e6:.1f}MB", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = blob_path + ".tmp"
    with open(tmp, "wb") as wf:
        wf.write(blob)
    os.replace(tmp, blob_path)

    meta = {
        "name": "out345",
        "kind": "up3",
        "inames": inames,
        "skip_count": 3,
        "blob": "out345.blob",
        "blob_bytes": len(blob),
        "onnx_bytes": len(onnx_bytes),
        "weights": [{"name": w["name"], "shape": w["shape"], "nbytes": w["nbytes"],
                     "ckpt": w["ckpt"]} for w in weights],
        "weight_bytes": sum(w["nbytes"] for w in weights),
        "export_s": round(t_export, 2),
        "compile_s": round(t_compile, 2),
        "total_s": round(time.perf_counter() - t_all, 2),
    }
    with open(meta_path + ".tmp", "w", encoding="utf-8") as wf:
        json.dump(meta, wf, ensure_ascii=False)
    os.replace(meta_path + ".tmp", meta_path)

    # 组装 index_fuse.json（其余段复用现有 blob；重新顺序分配池偏移）
    with open(os.path.join(OUT_DIR, "index.json"), encoding="utf-8") as f:
        old_idx = json.load(f)
    by_name = {s["name"]: s for s in old_idx["segments"]}
    order = []
    for s in old_idx["segments"]:
        if s["name"] == "out3":
            order.append(None)  # placeholder for fused
        elif s["name"] in ("out4", "out5"):
            continue
        else:
            order.append(s)
    align = 256
    off = 0
    segs_out = []
    fused_inserted = False
    for s in order:
        if s is None:
            s = {"name": "out345", "kind": "up3", "inames": inames,
                 "blob": "out345.blob", "blob_bytes": len(blob),
                 "weights": [{"name": w["name"], "shape": w["shape"],
                              "nbytes": w["nbytes"], "ckpt": w["ckpt"]}
                             for w in weights]}
            fused_inserted = True
        wlist = []
        for w in s["weights"]:
            off = (off + align - 1) // align * align
            nw = {"name": w["name"], "shape": w["shape"], "offset": off,
                  "nbytes": w["nbytes"]}
            if "ckpt" in w:
                nw["ckpt"] = w["ckpt"]
            wlist.append(nw)
            off += int(w["nbytes"])
        segs_out.append({"name": s["name"], "kind": s["kind"], "inames": s["inames"],
                         "blob": s["blob"], "blob_bytes": s["blob_bytes"],
                         "weights": wlist})
    if not fused_inserted:
        raise RuntimeError("out3 not found in index.json")
    idx = {"latent": old_idx["latent"], "dtype": old_idx["dtype"], "align": align,
           "total_bytes": off,
           "total_blob_bytes": sum(s["blob_bytes"] for s in segs_out),
           "segments": segs_out}
    ip = os.path.join(OUT_DIR, "index_fuse.json")
    with open(ip + ".tmp", "w", encoding="utf-8") as wf:
        json.dump(idx, wf, ensure_ascii=False)
    os.replace(ip + ".tmp", ip)
    print(f"index_fuse written: segments={len(segs_out)} pool={off/1e6:.2f}MB "
          f"blobs={idx['total_blob_bytes']/1e6:.2f}MB total={time.perf_counter()-t_all:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
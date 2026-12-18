"""把 out4+out5 两个连续重段合成为单个动态权重 blob（out45）。

实测 out3+out4+out5 三段合图（out345）在 NPU 驱动上执行一次后会让后续段
DEVICE_LOST（0x70000001），两段合图 out45 则稳定且输出逐元素一致。
默认以 index_split.json（原始 24 段索引）为基底生成 index.json（23 段）。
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
    ap.add_argument("--base-index", default="index_split.json")
    ap.add_argument("--out-index", default="index.json")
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

    blob_path = os.path.join(OUT_DIR, "out45.blob")
    meta_path = os.path.join(OUT_DIR, "out45.json")

    t_all = time.perf_counter()
    class Up2(nn.Module):
        def __init__(self, b4, b5):
            super().__init__()
            self.b4, self.b5 = b4, b5

        def forward(self, x, skip0, skip1, emb, ctx):
            h = self.b4(x, skip0, emb, ctx)
            h = self.b5(h, skip1, emb, ctx)
            return h

    with safe_open(CKPT, framework="pt") as f:
        segs = {s[0]: s for s in SC.scan(f)}
        m4, _ = SC.build(f, segs["out4"], None, torch.float32)
        m5, _ = SC.build(f, segs["out5"], None, torch.float32)
        mod = Up2(m4, m5).eval()

    s4 = S.seg_samples(["x", "skip", "emb", "ctx"], segs["out4"][3], segs["out4"][4],
                       segs["out4"][5], segs["out4"][8], LATENT)
    s5 = S.seg_samples(["x", "skip", "emb", "ctx"], segs["out5"][3], segs["out5"][4],
                       segs["out5"][5], segs["out5"][8], LATENT)
    inames = ["x", "skip0", "skip1", "emb", "ctx"]
    samples = (s4[0], s4[1], s5[1], s4[2], s4[3])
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
    seg_by_prefix = {"b4.": segs["out4"], "b5.": segs["out5"]}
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
    fg = OnnxFrontend().load_proto(proto, name="out45")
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
        "name": "out45",
        "kind": "up3",
        "inames": inames,
        "skip_count": 2,
        "blob": "out45.blob",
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
    with open(os.path.join(OUT_DIR, a.base_index), encoding="utf-8") as f:
        old_idx = json.load(f)
    by_name = {s["name"]: s for s in old_idx["segments"]}
    order = []
    for s in old_idx["segments"]:
        if s["name"] == "out4":
            order.append(None)  # placeholder for fused
        elif s["name"] == "out5":
            continue
        else:
            order.append(s)
    align = 256
    off = 0
    segs_out = []
    fused_inserted = False
    for s in order:
        if s is None:
            s = {"name": "out45", "kind": "up3", "inames": inames,
                 "blob": "out45.blob", "blob_bytes": len(blob),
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
        raise RuntimeError("out4 not found in index.json")
    idx = {"latent": old_idx["latent"], "dtype": old_idx["dtype"], "align": align,
           "total_bytes": off,
           "total_blob_bytes": sum(s["blob_bytes"] for s in segs_out),
           "segments": segs_out}
    ip = os.path.join(OUT_DIR, a.out_index)
    with open(ip + ".tmp", "w", encoding="utf-8") as wf:
        json.dump(idx, wf, ensure_ascii=False)
    os.replace(ip + ".tmp", ip)
    print(f"{a.out_index} written: segments={len(segs_out)} pool={off/1e6:.2f}MB "
          f"blobs={idx['total_blob_bytes']/1e6:.2f}MB total={time.perf_counter()-t_all:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
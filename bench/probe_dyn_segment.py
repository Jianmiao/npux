"""方案2真实段探针：把 SDXL 一个段的全部权重改成 ONNX graph input。

对比：
  静态权重 ONNX（initializer）编译出的 blob  vs  全动态权重 ONNX 编译出的 blob
  - 编译耗时、blob 体积
  - 同输入同权重下输出一致性（vs 静态 blob / torch f32）
  - 单次 Graph.run 延迟（动态图要喂全部权重）
  - 改一份权重后输出确实跟着变
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("NPUX_RSS_MB", "14000")

import numpy as np
import torch
from safetensors import safe_open

from npux import zero
from npux.diffusion import seg_compile as SC
from npux.diffusion import segments as S
from npux.frontend import OnnxFrontend
from npux.frontend.ir_export import export_ir
from npux import vcl

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LATENT = (136, 240)


def compile_dyn(data: bytes, weight_dtype: str = "float16") -> bytes:
    import onnx
    proto = onnx.load_from_string(data)
    g = OnnxFrontend().load_proto(proto, name="seg")
    xml, wbin = export_ir(g, weight_dtype=weight_dtype)
    prec = "f16" if weight_dtype == "float16" else "f32"
    ins = [vcl.TensorSpec(i, prec, len(t.shape)) for i, t in enumerate(g.inputs)]
    outs = [vcl.TensorSpec(i, prec, len(t.shape)) for i, t in enumerate(g.outputs)]
    blob = vcl.Compiler().compile(xml, wbin, ins, outs)
    del g, proto, xml, wbin
    return blob


def initializers_to_inputs(data: bytes, param_names: set[str] | None = None,
                           keep_scalars: bool = True) -> tuple[bytes, dict[str, np.ndarray]]:
    """把权重类 initializer 改成 graph input（标量小常量默认留在图里）。

    注意：torch.onnx 常数折叠会把部分参数改名为 onnx::MatMul_*，所以不能只按
    named_parameters 名字筛，按元素数筛才能覆盖到全部真实权重。
    """
    import onnx
    from onnx import numpy_helper
    p = onnx.load_from_string(data)
    g = p.graph
    vals: dict[str, np.ndarray] = {}
    kept = []
    for init in list(g.initializer):
        arr = numpy_helper.to_array(init)
        is_param = (init.name in param_names) if param_names is not None else False
        is_weight = (arr.dtype.kind == "f" and arr.ndim > 0 and arr.size > 1)
        if keep_scalars and not is_weight and not is_param:
            kept.append(init)
            continue
        arr16 = arr.astype(np.float16) if arr.dtype.kind == "f" else arr
        vals[init.name] = arr16
        dt = onnx.TensorProto.FLOAT16 if arr16.dtype == np.float16 else init.data_type
        vi = onnx.helper.make_tensor_value_info(init.name, dt, list(init.dims))
        g.input.append(vi)
    del g.initializer[:]
    g.initializer.extend(kept)
    onnx.checker.check_model(p)
    return p.SerializeToString(), vals


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def diff_report(tag, got, ref):
    got = np.asarray(got, np.float32)
    ref = np.asarray(ref, np.float32)
    d = np.abs(got - ref)
    print(f"  [{tag}] cos={cos(got, ref):.8f} max_abs={d.max():.6g} "
          f"mean_abs={d.mean():.6g} ref_absmax={np.abs(ref).max():.4g}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--no-static", action="store_true")
    ap.add_argument("--tpl-static", action="store_true",
                    help="用 artifacts/blobs/136x240_tpl/<seg>.blob 当静态基线（免重编译）")
    ap.add_argument("--no-fold", action="store_true",
                    help="ONNX 导出关闭 constant folding（initializer 保持 PyTorch 参数名/形状）")
    a = ap.parse_args()

    print(f"=== segment={a.seg} latent={LATENT} ===", flush=True)
    with safe_open(CKPT, framework="pt") as f:
        segs = SC.scan(f)
        sg = [s for s in segs if s[0] == a.seg][0]
        print(f"  seg={sg}", flush=True)
        t0 = time.perf_counter()
        mod, inames = SC.build(f, sg, None, torch.float32)
        print(f"  build module {time.perf_counter()-t0:.2f}s", flush=True)

    mod.eval()
    samples = S.seg_samples(inames, sg[3], sg[4], sg[5], sg[8], LATENT)
    t0 = time.perf_counter()
    if a.no_fold:
        buf = io.BytesIO()
        torch.onnx.export(mod, tuple(samples), buf, input_names=list(inames),
                          output_names=["y"], opset_version=17,
                          do_constant_folding=False, dynamo=False)
        data = buf.getvalue()
    else:
        data = S.export_onnx(mod, inames, samples)
    print(f"  export onnx {len(data)/1e6:.3f} MB in {time.perf_counter()-t0:.2f}s"
          f" no_fold={a.no_fold}", flush=True)
    import onnx
    proto = onnx.load_from_string(data)
    init_names = [t.name for t in proto.graph.initializer]
    P = {k: v.detach().cpu().numpy().astype(np.float16) for k, v in mod.named_parameters()}
    print(f"  params={len(P)} initializers={len(init_names)} "
          f"weight_total={sum(v.nbytes for v in P.values())/1e6:.2f} MB", flush=True)
    print("  param keys:", sorted(P.keys()), flush=True)
    print("  init names:", init_names, flush=True)

    # 随机输入（固定种子）
    rng = np.random.default_rng(0)
    test_feeds = {}
    for nm, t in zip(inames, samples):
        sh = tuple(t.shape)
        if nm == "x":
            arr = (rng.standard_normal(sh) * 0.5).astype(np.float16)
        elif nm == "emb":
            arr = (rng.standard_normal(sh) * 0.5).astype(np.float16)
        else:
            arr = (rng.standard_normal(sh) * 0.5).astype(np.float16)
        test_feeds[nm] = arr

    # torch 参考（f32）
    t0 = time.perf_counter()
    with torch.no_grad():
        mod32 = mod.float()
        ref_t = mod32(*[torch.from_numpy(test_feeds[n]).float() for n in inames]).numpy()
    print(f"  torch f32 ref {time.perf_counter()-t0:.2f}s out={ref_t.shape}", flush=True)

    # ---- 静态图 ----
    static_out = None
    static_run_ms = None
    if not a.no_static:
        t0 = time.perf_counter()
        if a.tpl_static:
            tpl_path = os.path.join(ROOT, "artifacts", "blobs", "136x240_tpl", f"{a.seg}.blob")
            rt_s = zero.Runtime()
            gs = rt_s.load_file(tpl_path)
            sblob = None
            scomp = 0.0
            print(f"  [static] template {tpl_path} ({os.path.getsize(tpl_path)/1e6:.3f} MB)", flush=True)
            print(f"  [static] load+init {time.perf_counter()-t0:.2f}s args={len(gs.args)}", flush=True)
            print(f"  [static] args={[(x.name, x.shape, x.precision) for x in gs.args]}", flush=True)
        else:
            sblob = compile_dyn(data, "float16")
            scomp = time.perf_counter() - t0
            print(f"  [static] blob={len(sblob)/1e6:.3f} MB compile={scomp:.2f}s", flush=True)
            rt = zero.Runtime()
            t0 = time.perf_counter()
            gs = rt.load(sblob)
            print(f"  [static] load+init {time.perf_counter()-t0:.2f}s args={len(gs.args)}", flush=True)
        out_s = gs.run(test_feeds)
        static_out = np.asarray(list(out_s.values())[0], np.float32)
        diff_report("static vs torch", static_out, ref_t)
        ts = []
        for _ in range(a.runs):
            t0 = time.perf_counter()
            gs.run(test_feeds)
            ts.append(time.perf_counter() - t0)
        static_run_ms = float(np.mean(ts) * 1000)
        print(f"  [static] run mean={static_run_ms:.2f}ms min={min(ts)*1000:.2f}ms", flush=True)
        gs.close()
        del sblob

    # ---- 动态图 ----
    dyn_data, init_vals = initializers_to_inputs(data, set(P), keep_scalars=True)
    dyn_weight_mb = sum(v.nbytes for v in init_vals.values() if getattr(v, "dtype", None) is not None) / 1e6
    print(f"  [dynamic] onnx {len(dyn_data)/1e6:.3f} MB, "
          f"inputs={2 + len(init_vals)}, kept_constants={len(init_names) - len(init_vals)}, "
          f"dynamic_bytes={dyn_weight_mb:.2f} MB", flush=True)
    t0 = time.perf_counter()
    dblob = compile_dyn(dyn_data, "float16")
    dcomp = time.perf_counter() - t0
    print(f"  [dynamic] blob={len(dblob)/1e6:.3f} MB compile={dcomp:.2f}s", flush=True)
    rt = zero.Runtime()
    t0 = time.perf_counter()
    gd = rt.load(dblob)
    print(f"  [dynamic] load+init {time.perf_counter()-t0:.2f}s args={len(gd.args)}", flush=True)
    print(f"  [dynamic] inputs: {[x.name for x in gd.inputs][:6]} ... total={len(gd.inputs)}", flush=True)

    # 权重 feeds：全部动态输入对应的值
    weight_feeds = {}
    for nm in init_vals:
        weight_feeds[nm] = P[nm] if nm in P else init_vals[nm]

    def mk_feeds(wf):
        fd = dict(test_feeds)
        fd.update(wf)
        return fd

    out_d = gd.run(mk_feeds(weight_feeds))
    dyn_out = np.asarray(list(out_d.values())[0], np.float32)
    diff_report("dynamic vs torch", dyn_out, ref_t)
    if static_out is not None:
        diff_report("dynamic vs static", dyn_out, static_out)

    # 改一份权重（挑最大的权重），确认输出跟着变
    conv_names = [nm for nm, arr in weight_feeds.items() if getattr(arr, "ndim", 0) >= 2]
    conv_names.sort(key=lambda n: -weight_feeds[n].size)
    print("  big weights:", [(n, weight_feeds[n].shape) for n in conv_names[:4]], flush=True)
    pert_name = conv_names[0]
    wf2 = dict(weight_feeds)
    wf2[pert_name] = (wf2[pert_name].astype(np.float32) * 1.05 + 0.001).astype(np.float16)
    dyn_out2 = np.asarray(list(gd.run(mk_feeds(wf2)).values())[0], np.float32)
    print(f"  perturb {pert_name}: cos(base,new)={cos(dyn_out, dyn_out2):.6f} "
          f"max|delta|={np.abs(dyn_out2-dyn_out).max():.4g}", flush=True)
    assert cos(dyn_out, dyn_out2) < 0.9999999, "改权重后输出没变化，动态图可能没真正读新权重"

    ts = []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        gd.run(mk_feeds(weight_feeds))
        ts.append(time.perf_counter() - t0)
    dyn_run_ms = float(np.mean(ts) * 1000)
    print(f"  [dynamic] run mean={dyn_run_ms:.2f}ms min={min(ts)*1000:.2f}ms "
          f"max={max(ts)*1000:.2f}ms", flush=True)
    if static_run_ms:
        print(f"  => dynamic/static = {dyn_run_ms/static_run_ms:.2f}x", flush=True)
    gd.close()

    # ---- 外部 DRAM 池 + 指针绑定（零拷贝）：权重放池里，Graph 不再逐 run 复制 ----
    print("  [zero-copy] allocating raw weight pool ...", flush=True)
    align = 256
    offsets = {}
    off = 0
    for nm, arr in weight_feeds.items():
        off = (off + align - 1) // align * align
        offsets[nm] = off
        off += arr.nbytes
    total = off
    try:
        t0 = time.perf_counter()
        pool = zero.Tensor(rt, (total,), np.uint8)
        print(f"  [zero-copy] pool {total/1e6:.2f} MB alloc+copy start "
              f"({time.perf_counter()-t0:.2f}s)", flush=True)
        for nm, arr in weight_feeds.items():
            o = offsets[nm]
            v = pool.array[o:o + arr.nbytes].view(np.float16).reshape(arr.shape)
            v[...] = arr
        print(f"  [zero-copy] pool fill done in {time.perf_counter()-t0:.2f}s", flush=True)
        bindings = {nm: pool.ptr.value + offsets[nm] for nm in weight_feeds}
        t0 = time.perf_counter()
        gz = rt.load(dblob, bindings=bindings)
        print(f"  [zero-copy] graph load+init {time.perf_counter()-t0:.2f}s", flush=True)
        out_z = np.asarray(list(gz.run(test_feeds).values())[0], np.float32)
        diff_report("zero-copy vs torch", out_z, ref_t)
        diff_report("zero-copy vs dynamic-feed", out_z, dyn_out)
        ts = []
        for _ in range(a.runs):
            t0 = time.perf_counter()
            gz.run(test_feeds)
            ts.append(time.perf_counter() - t0)
        z_run_ms = float(np.mean(ts) * 1000)
        print(f"  [zero-copy] run mean={z_run_ms:.2f}ms min={min(ts)*1000:.2f}ms "
              f"max={max(ts)*1000:.2f}ms", flush=True)
        if static_run_ms:
            print(f"  => zero-copy/static = {z_run_ms/static_run_ms:.2f}x", flush=True)
        # 改权重池里一份权重，验证图确实直接读池子
        pert_off = offsets[pert_name]
        pv = pool.array[pert_off:pert_off + weight_feeds[pert_name].nbytes].view(np.float16).reshape(weight_feeds[pert_name].shape)
        pv[...] = wf2[pert_name]
        out_z2 = np.asarray(list(gz.run(test_feeds).values())[0], np.float32)
        print(f"  [zero-copy] perturb in-pool {pert_name}: "
              f"cos(base,new)={cos(out_z, out_z2):.6f} "
              f"max|delta|={np.abs(out_z2-out_z).max():.4g}", flush=True)
        gz.close()
        pool.free(rt)
    except Exception as e:
        print(f"  [zero-copy] FAILED: {type(e).__name__}: {e}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
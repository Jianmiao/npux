"""S2-1 自研 IR 导出器验证：NPGraph -> IR v11 -> 格式校验 -> VCL 编译 -> NPU 执行。

不依赖 openvino 的 Python 造图 API；openvino 只在这里当**格式检查器**和 CPU 对拍基准。
"""

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import npuforge as nf
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

MODELS = os.path.join(ROOT, "models")
OUT = os.path.join(ROOT, "bench", "ir")
os.makedirs(OUT, exist_ok=True)

results = {}


def export_one(tag, onnx_name):
    t0 = time.perf_counter()
    g = OnnxFrontend().load(os.path.join(MODELS, onnx_name))
    xml, wbin = export_ir(g)
    ms = (time.perf_counter() - t0) * 1000

    xp = os.path.join(OUT, f"{tag}.xml")
    bp = os.path.join(OUT, f"{tag}.bin")
    open(xp, "wb").write(xml)
    open(bp, "wb").write(wbin)
    print(f"[{tag}] ops={len(g.ops)} xml={len(xml)}B weights={len(wbin)}B export={ms:.1f}ms")
    return g, xp, bp


def check_readable(tag, xp):
    """OpenVINO 的读取器能读通就证明 IR 格式合法。"""
    import openvino as ov
    core = ov.Core()
    try:
        m = core.read_model(xp)
        n_in = len(m.inputs)
        n_out = len(m.outputs)
        print(f"[{tag}] ov.read_model OK  inputs={n_in} outputs={n_out}")
        return m, None
    except Exception as e:
        print(f"[{tag}] ov.read_model FAIL: {type(e).__name__}: {e}")
        return None, f"{type(e).__name__}: {e}"


def main():
    tag = "resnet18_nf"
    g, xp, bp = export_one(tag, "resnet18.onnx")
    results["export"] = {"ops": len(g.ops), "xml_bytes": os.path.getsize(xp),
                         "weights_bytes": os.path.getsize(bp)}

    m, err = check_readable(tag, xp)
    results["readable"] = err is None
    if err:
        results["read_error"] = err
        json.dump(results, open(os.path.join(ROOT, "bench", "s2_ir_export.json"), "w"), indent=2)
        return

    # 用 OpenVINO CPU 跑一遍，确认导出的图语义和原 ONNX 一致（导出器没写错属性）
    core_ov = __import__("openvino").Core()
    cm = core_ov.compile_model(m, "CPU")
    inp = m.input(0)
    rng = np.random.default_rng(7)
    x = rng.standard_normal(inp.shape).astype(np.float32)

    y_ov = cm([x])[cm.output(0)]
    print(f"[{tag}] ov-cpu on exported IR: out={y_ov.shape} mean={float(np.mean(y_ov)):.4f}")

    # 原始 ONNX 的参考输出：用我们自己的 CPU 执行器
    from npuforge.backends.cpu.executor import run_graph
    y_ours = run_graph(g, {g.inputs[0].name: x.astype(np.float16)})
    key = g.outputs[0].name
    a = y_ov.ravel().astype(np.float32)
    b = y_ours[key].ravel().astype(np.float32)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    maxabs = float(np.abs(a - b).max())
    print(f"[{tag}] exported-IR(ov-cpu) vs npuforge-cpu: cosine={cos:.8f} max_abs={maxabs:.3e}")
    results["semantics"] = {"cosine": cos, "max_abs": maxabs}

    # ---- 4. VCL 编译成 NPU blob（不经过 ov::Core）----
    xml = open(xp, "rb").read()
    wbin = open(bp, "rb").read()
    nf_in = g.inputs[0]
    nf_out = g.outputs[0]
    blob = None
    with nf.Compiler() as c:
        print(f"[{tag}] VCL compiler version={c.info.version}")
        t0 = time.perf_counter()
        try:
            blob = c.compile(
                xml, wbin,
                inputs=[nf.TensorSpec(0, "f16", len(nf_in.shape))],
                outputs=[nf.TensorSpec(0, "f16", len(nf_out.shape))],
            )
            cms = (time.perf_counter() - t0) * 1000
            print(f"[{tag}] VCL blob={len(blob)}B compile={cms:.0f}ms")
            results["vcl"] = {"ok": True, "blob_bytes": len(blob), "compile_ms": round(cms, 1)}
        except Exception as e:
            cms = (time.perf_counter() - t0) * 1000
            print(f"[{tag}] VCL FAIL after {cms:.0f}ms: {type(e).__name__}: {e}")
            results["vcl"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    if blob:
        open(os.path.join(OUT, f"{tag}.blob"), "wb").write(blob)
        # ---- 5. Level Zero 加载并执行 ----
        rt = nf.Runtime()
        gp = rt.load(blob)
        print(f"[{tag}] npu load={gp.load_ms:.1f}ms init={gp.init_stage} "
              f"args={[(a.name, a.shape, a.precision) for a in gp.args]}")
        results["npu"] = {"load_ms": round(gp.load_ms, 2),
                          "args": [{"name": a.name, "shape": list(a.shape),
                                    "precision": a.precision, "input": a.is_input}
                                   for a in gp.args]}

        y_npu = gp.run({gp.inputs[0].name: x.astype(np.float16)})
        y_n = list(y_npu.values())[0].astype(np.float32).ravel()
        y_ref = np.asarray(y_ov).astype(np.float32).ravel()
        cos_n = float(y_n @ y_ref / (np.linalg.norm(y_n) * np.linalg.norm(y_ref) + 1e-12))
        maxabs_n = float(np.abs(y_n - y_ref).max())
        top1_same = int(np.argmax(y_n) == np.argmax(y_ref))
        print(f"[{tag}] NPU vs ov-cpu: cosine={cos_n:.8f} max_abs={maxabs_n:.3e} top1_same={top1_same}")

        # ---- 6. 稳态延迟 ----
        for _ in range(3):
            gp.run({gp.inputs[0].name: x.astype(np.float16)})
        N = 20
        t0 = time.perf_counter()
        for _ in range(N):
            gp.run({gp.inputs[0].name: x.astype(np.float16)})
        ms = (time.perf_counter() - t0) / N * 1000
        print(f"[{tag}] NPU steady {ms:.2f} ms/infer")
        results["npu"].update({"cosine": cos_n, "max_abs": maxabs_n,
                               "top1_same": bool(top1_same), "steady_ms": round(ms, 3)})
        gp.close()

    json.dump(results, open(os.path.join(ROOT, "bench", "s2_ir_export.json"), "w"), indent=2)
    print("saved -> bench/s2_ir_export.json")


if __name__ == "__main__":
    main()

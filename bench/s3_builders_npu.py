"""S3-2 压实：构造器产出的图在 NPU 上真跑。

bench/s3_builders.py 证明的是「构造器语义正确」（CPU vs 独立 numpy 参考）。
这里证明「同一张图能被 VCL 编译成 blob 并在 NPU 上执行」，参考值取 CPU 执行器的输出。
两个口径都过，构造器才算能用：CPU 保证语义，NPU 保证它是 NPU 的图而不是随便一张图。
"""
import json
import os
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.backends.cpu import CpuCompiled
from npuforge.backends.npu import NpuBackend
from npuforge.frontend.builders import bert as B
from npuforge.frontend.builders import llama as LM

rng = np.random.default_rng(11)
B_, S, H, HEADS, KV, I, LAY = 1, 8, 64, 4, 2, 128, 2
HD = H // HEADS


def cosine(a, b):
    a = np.asarray(a, np.float32).ravel()
    b = np.asarray(b, np.float32).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def mk_bert():
    sd = {}
    for L in range(LAY):
        p = f"L{L}."
        for n in ("q", "k", "v", "o"):
            sd[p + f"attn.{n}.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
            sd[p + f"attn.{n}.bias"] = rng.standard_normal(H).astype(np.float32) * 0.02
        for ln in ("ln1", "ln2"):
            sd[p + ln + ".weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
            sd[p + ln + ".bias"] = (rng.standard_normal(H) * 0.02).astype(np.float32)
        sd[p + "ff1.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff1.bias"] = rng.standard_normal(I).astype(np.float32) * 0.02
        sd[p + "ff2.weight"] = rng.standard_normal((H, I)).astype(np.float32) * 0.08
        sd[p + "ff2.bias"] = rng.standard_normal(H).astype(np.float32) * 0.02
    return B.build({"hidden_size": H, "num_hidden_layers": LAY, "num_attention_heads": HEADS,
                    "intermediate_size": I, "layer_norm_eps": 1e-12}, sd, batch=B_, seq=S)


def mk_llama(bias):
    sd = {}
    for L in range(LAY):
        p = f"L{L}."
        sd[p + "rn1.weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
        sd[p + "rn2.weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
        sd[p + "attn.q.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        sd[p + "attn.k.weight"] = rng.standard_normal((KV * HD, H)).astype(np.float32) * 0.08
        sd[p + "attn.v.weight"] = rng.standard_normal((KV * HD, H)).astype(np.float32) * 0.08
        sd[p + "attn.o.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        if bias:
            for n, sh in (("q", H), ("k", KV * HD), ("v", KV * HD), ("o", H)):
                sd[p + f"attn.{n}.bias"] = (rng.standard_normal(sh) * 0.02).astype(np.float32)
        sd[p + "ff.gate.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff.up.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff.down.weight"] = rng.standard_normal((H, I)).astype(np.float32) * 0.08
    cfg = {"hidden_size": H, "num_hidden_layers": LAY, "num_attention_heads": HEADS,
           "num_key_value_heads": KV, "intermediate_size": I, "rms_norm_eps": 1e-6}
    return LM.build(cfg, sd, with_qkv_bias=bias, batch=B_, seq=S)


def one(tag, graph, npu):
    rec = {"nodes": len(graph.topo()), "ops": sorted({n.type for n in graph.topo()})}
    x = rng.standard_normal(graph.inputs[0].shape).astype(np.float32)
    cp = CpuCompiled(graph, {})
    y_cpu = cp.run({"hidden": x})[graph.outputs[0].name].astype(np.float32)
    try:
        t0 = time.perf_counter()
        cg = npu.compile(graph, dtype="float32")
        rec["compile_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    except Exception as e:
        rec["status"] = "vcl_fail"
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"  [{tag}] vcl_fail {rec['error']}")
        return rec
    try:
        y = cg.run({cg.inputs[0]: x})[cg.outputs[0]].astype(np.float32)
        rec["cosine_vs_cpu"] = cosine(y, y_cpu)
        rec["max_abs"] = float(np.abs(y - y_cpu).max())
        rec["blob_bytes"] = cg.meta.get("blob_bytes")
        for _ in range(3):
            cg.run({cg.inputs[0]: x})
        N = 20
        t0 = time.perf_counter()
        for _ in range(N):
            cg.run({cg.inputs[0]: x})
        rec["steady_ms"] = round((time.perf_counter() - t0) / N * 1000, 3)
        rec["status"] = "ok" if rec["cosine_vs_cpu"] >= 0.99999 else "low_cosine"
    except Exception as e:
        rec["status"] = "run_fail"
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        cg.close()
    print(f"  [{tag}] {rec['status']} cos={rec.get('cosine_vs_cpu', float('nan')):.9f} "
          f"max_abs={rec.get('max_abs', float('nan')):.3e} "
          f"compile={rec.get('compile_ms')}ms steady={rec.get('steady_ms')}ms "
          f"blob={rec.get('blob_bytes')}B ops={len(rec['ops'])}")
    return rec


def main():
    npu = NpuBackend()
    if not npu.available():
        print("NPU 不可用:", npu._err)
        return
    rep = {}
    rep["bert"] = one("bert", mk_bert(), npu)
    rep["llama"] = one("llama", mk_llama(False), npu)
    rep["qwen2"] = one("qwen2", mk_llama(True), npu)
    p = os.path.join(ROOT, "bench", "s3_builders_npu.json")
    json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\n全部 ok:", all(v["status"] == "ok" for v in rep.values()))
    print("saved ->", p)


if __name__ == "__main__":
    main()

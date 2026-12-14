"""S7-2：自研 kernel 以「段」为单位与 OV GPU 混跑（gpu_cl + gpu）。

背景：整图走自研 kernel 时 resnet18 只有 OV 的 0.027×（conv 太弱），
但 MatMul/Gemm/Softmax 在 S7-1 里是 OV 的 1.5–2×。所以按既定纪律：
热点达标的那几类交给 gpu_cl，conv 这类不达标的继续留在 OV。

判据：与纯 OV GPU 的结果 cosine；延迟同轮交错取中位数。
"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.engine import Engine
from npuforge.frontend.onnx_frontend import OnnxFrontend

MODELS = sys.argv[1:] or ["bert-base", "qwen2.5-0.5b-prefill"]
ITERS = 10
ROUNDS = 5


def cosine(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def timed(fn, feeds, iters):
    fn(feeds)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(feeds)
        ts.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(ts)


def per_backend(cg, feeds):
    """按后端累计各段耗时，回答「段边界到底多贵」。"""
    vals = dict(feeds)
    tot, cnt = {}, {}
    for seg, part in cg.parts:
        fin = {k: vals[k] for k in part.inputs}
        t0 = time.perf_counter()
        out = part.run(fin)
        dt = (time.perf_counter() - t0) * 1e6
        tot[part.backend] = tot.get(part.backend, 0.0) + dt
        cnt[part.backend] = cnt.get(part.backend, 0) + 1
        vals.update(out)
    return {k: {"us": round(v, 1), "segs": cnt[k], "us_per_seg": round(v / cnt[k], 1)}
            for k, v in tot.items()}


def run_model(name, out):
    graph = OnnxFrontend().load(rf"models\{name}.onnx")
    feeds = {t.name: np.random.RandomState(0).randn(*graph.shape_of(t.name)).astype(np.float32)
             for t in graph.inputs}

    eng_ov = Engine(enable=("gpu",))
    cg_ov = eng_ov.compile(graph)
    plan_ov = eng_ov.plan(graph)

    eng_mix = Engine(enable=("gpu_cl", "gpu", "cpu"))
    plan_mix = eng_mix.plan(graph)
    mix_backends = [s.backend for s in plan_mix.segments]
    cg_mix = eng_mix.compile(graph)
    y_mix = cg_mix.run(feeds)
    y_ov = cg_ov.run(feeds)

    oname = graph.outputs[0].name
    cos = cosine(y_ov[oname], y_mix[oname])

    ov_ms, mix_ms = [], []
    for _ in range(ROUNDS):
        ov_ms.append(timed(cg_ov.run, feeds, ITERS))
        mix_ms.append(timed(cg_mix.run, feeds, ITERS))
    ov_m, mix_m = statistics.median(ov_ms), statistics.median(mix_ms)

    entry = {
        "model": name,
        "ops": len(graph),
        "ov_segments": [s.backend for s in plan_ov.segments],
        "mix_segments": mix_backends,
        "mix_seg_count": {b: mix_backends.count(b) for b in set(mix_backends)},
        "per_backend": per_backend(cg_mix, feeds),
        "cos": round(cos, 8),
        "ov_us": round(ov_m, 1),
        "mix_us": round(mix_m, 1),
        "speedup": round(ov_m / mix_m, 4),
        "ov_rounds_ms": [round(v / 1000, 3) for v in ov_ms],
        "mix_rounds_ms": [round(v / 1000, 3) for v in mix_ms],
    }
    out.append(entry)
    print(json.dumps(entry, ensure_ascii=False, indent=2))
    cg_ov.close()
    cg_mix.close()


def main():
    out = []
    for m in MODELS:
        try:
            run_model(m, out)
        except Exception as e:
            print(f"[FAIL] {m}: {type(e).__name__}: {e}")
    with open(r"bench\s7_mixed.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

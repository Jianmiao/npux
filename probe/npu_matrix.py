import time
import numpy as np
import openvino as ov
from openvino import opset13 as ops

core = ov.Core()
F16 = np.float16


def mm(a, b):
    return ops.matmul(a, b, False, False)


def build_mlp(b=1, s=256, d=1024, ffn=4096, prec=F16):
    x = ops.parameter([b, s, d], prec, name="x")
    g = ops.gelu(mm(x, ops.constant(np.random.randn(d, ffn).astype(prec))), "erf")
    y = mm(g, ops.constant(np.random.randn(ffn, d).astype(prec)))
    return ov.Model([y], [x], "mlp")


def build_attn(b=1, s=256, h=8, d=1024, prec=F16):
    x = ops.parameter([b, s, d], prec, name="x")
    W = [ops.constant((np.random.randn(d, d) * 0.02).astype(prec)) for _ in range(4)]
    q, k, v = [mm(x, w) for w in W[:3]]
    shp = [b, s, h, d // h]

    def tr(t):
        return ops.transpose(ops.reshape(t, shp, False), [0, 2, 1, 3])

    q, k, v = tr(q), tr(k), tr(v)
    sc = ops.multiply(mm(q, ops.transpose(k, [0, 1, 3, 2])), ops.constant(prec(1 / np.sqrt(d // h))))
    m = np.triu(np.full((s, s), -1e4, prec), 1)
    sc = ops.add(sc, ops.constant(m))
    p = ops.softmax(sc, -1)
    o = mm(p, v)
    o = ops.reshape(ops.transpose(o, [0, 2, 1, 3]), [b, s, d], False)
    return ov.Model([mm(o, W[3])], [x], "attn_causal")


def build_gqa(b=1, s=256, h=8, kvh=2, d=1024, prec=F16):
    x = ops.parameter([b, s, d], prec, name="x")
    hd = d // h
    Wq = ops.constant((np.random.randn(d, h * hd) * 0.02).astype(prec))
    Wk = ops.constant((np.random.randn(d, kvh * hd) * 0.02).astype(prec))
    Wv = ops.constant((np.random.randn(d, kvh * hd) * 0.02).astype(prec))
    q = ops.reshape(mm(x, Wq), [b, s, h, hd], False)
    k = ops.reshape(mm(x, Wk), [b, s, kvh, hd], False)
    v = ops.reshape(mm(x, Wv), [b, s, kvh, hd], False)
    q, k, v = [ops.transpose(t, [0, 2, 1, 3]) for t in (q, k, v)]

    def rep(t):
        t = ops.reshape(t, [b, kvh, 1, s, hd], False)
        t = ops.broadcast(t, [b, kvh, h // kvh, s, hd], "NUMPY")
        return ops.reshape(t, [b, h, s, hd], False)

    k, v = rep(k), rep(v)
    sc = mm(q, ops.transpose(k, [0, 1, 3, 2]))
    p = ops.softmax(sc, -1)
    o = mm(p, v)
    o = ops.reshape(ops.transpose(o, [0, 2, 1, 3]), [b, s, d], False)
    return ov.Model([o], [x], "gqa_no_rope")


def build_norm_rope_silu(b=1, s=256, d=1024, prec=F16):
    x = ops.parameter([b, s, d], prec, name="x")
    ax = ops.constant(np.array([-1], np.int64))
    mean = ops.reduce_mean(x, ax, True)
    d0 = ops.subtract(x, mean)
    var = ops.reduce_mean(ops.multiply(d0, d0), ax, True)
    n = ops.divide(d0, ops.sqrt(ops.add(var, ops.constant(prec(1e-5)))))
    half = d // 2
    x1 = ops.slice(n, ops.constant(np.array([0], np.int64)), ops.constant(np.array([half], np.int64)),
                   ops.constant(np.array([1], np.int64)), ops.constant(np.array([2], np.int64)))
    x2 = ops.slice(n, ops.constant(np.array([half], np.int64)), ops.constant(np.array([d], np.int64)),
                   ops.constant(np.array([1], np.int64)), ops.constant(np.array([2], np.int64)))
    y = ops.concat([ops.multiply(x1, ops.constant(prec(0.5))), ops.multiply(x2, ops.constant(prec(-0.5)))], 2)
    y = ops.multiply(y, ops.swish(ops.multiply(n, ops.constant(prec(1.702))), ops.constant(prec(1.0))))
    return ov.Model([y], [x], "norm_rope_silu")


def build_dynamic(s=256, d=1024, prec=F16):
    x = ops.parameter([-1, s, d], prec, name="x")
    y = mm(x, ops.constant(np.random.randn(d, 4096).astype(prec)))
    return ov.Model([y], [x], "dyn_batch")


def try_compile(name, model, device="NPU"):
    try:
        t = time.time()
        core.compile_model(model, device)
        dt = time.time() - t
        print(f"[OK]   {name:<28} {dt*1000:8.1f} ms")
        return True
    except Exception as e:
        msg = str(e).strip().splitlines()
        head = next((l for l in msg if l.strip()), "")
        print(f"[FAIL] {name:<28} {head[:300]}")
        return False


if __name__ == "__main__":
    print("OV:", ov.__version__, "devices:", core.available_devices)
    try_compile("MLP f16 1x256x1024", build_mlp())
    try_compile("MLP f32 1x256x1024", build_mlp(prec=np.float32))
    try_compile("CausalAttn 8h f16", build_attn())
    try_compile("GQA 8h/2kv no-rope", build_gqa())
    try_compile("RMSNorm+RoPE+SiLU bone", build_norm_rope_silu())
    try_compile("Dynamic batch", build_dynamic())

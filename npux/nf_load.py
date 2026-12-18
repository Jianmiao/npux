"""W8b 最小可用：`nf.load` 统一入口。

定位见 docs/p11_compatibility.md「W8」——这里是**接口层**，不是能力层：
把已经跑通的 Qwen3.5-4B decode 链路（24 个线性层 prefix/recur/suffix + 8 个 full 层 past-KV）
封成一个入口，外加编译缓存与落端说明；不改任何数值路径。

    import npux.nf_load as nf
    m = nf.load(r"H:\models\qwen3.5-4b-hf")
    print(m.explain())
    print(m.generate("你好", max_new=16)["text"])

首次调用编译 80 张图；进程内缓存编译结果，不再使用 OpenVINO blob 缓存。
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

NEG = -65504.0
LINEAR = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30]
FULL = [3, 7, 11, 15, 19, 23, 27, 31]
_REPO_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".npux", "cache")
DEFAULT_CACHE = (os.environ.get("NPUX_CACHE")
                 or (_REPO_CACHE if os.path.isdir(_REPO_CACHE)
                     else os.path.join(os.path.expanduser("~"), ".npux", "cache")))
DEFAULT_GRAPHS = os.environ.get("NPUX_GRAPHS") or os.environ.get("DEC_OUT")


def capabilities(op=None):
    """算子能力表：op 非空查单个算子，否则返回整张表。"""
    from . import capability
    if op:
        e = capability.resolve(op)
        if not e:
            return f"{op}: 未登记（按未知算子处理，会切 CPU 并记录）"
        eng, dt, cons, ev, note = e
        return f"{op}: {eng} | {dt} | {cons} | 证据 {ev}" + (f" | {note}" if note else "")
    return capability.table_text()


def _file_key(path: str, dev: str, extra: str = "") -> str:
    """缓存 key：文件名 + 大小 + 16 段采样内容 + 设备。

    只取头部不够——换权重不改结构的 ONNX（GGUF 注入就是这么来的）文件头一模一样，
    会撞 key。但取 5 个点也不够：conv 那种几 MB 的 initializer 可能整段落在采样点之间，
    于是"权重不同、key 相同"，跑出来就是旧 blob 的结果（实测踩过）。
    现在按 1/16 间隔取 16 段、每段 64KB，覆盖到 1MB 粒度，代价仍是常数级。
    """
    size = os.path.getsize(path)
    chunk = 65536
    n = 16
    offs = sorted({min(size - chunk, (size * i) // n) if size > chunk else 0 for i in range(n)})
    h = hashlib.sha256()
    h.update(os.path.basename(path).encode())
    h.update(str(size).encode())
    with open(path, "rb") as f:
        for off in offs:
            f.seek(max(0, off))
            h.update(f.read(chunk))
    h.update(dev.encode())
    h.update(extra.encode())
    return h.hexdigest()[:24]


class Handle:
    """一个已装载的模型。"""

    def __init__(self, kind, model_dir, graph, tok, kv, int8, stats):
        self.kind = kind
        self.model_dir = model_dir
        self.graph = graph
        self._tok = tok
        self.kv = kv
        self.int8 = int8
        self.stats = stats
        self._nets = {}
        self._closed = False

    # ---- 说明 ----
    def explain(self) -> str:
        g = self.graph
        lines = [g.summary(), ""]
        lines.append("层  | 类型   | 落端            | 说明")
        for li in range(32):
            ss = [s for s in g.segments if s.sid.startswith(f"L{li:02d}")]
            backs = " / ".join(s.backend.upper() for s in ss)
            note = " + ".join(dict.fromkeys(s.note for s in ss if s.note))
            lines.append(f"L{li:02d} | {'linear' if len(ss) == 3 else 'full':<6} | "
                         f"{backs:<15} | {note}")
        lg = g.segment("logits")
        lines.append(f"--  | logits | {lg.backend.upper():<15} | {lg.note}")
        c = self.stats
        lines.append("")
        lines.append(f"图：{c['graphs']} 张（NPU {c['npu']} / CPU {c['cpu']}）"
                     f"  缓存命中 {c['hit']}  新编译 {c['miss']}  加载 {c['load_s']:.1f}s")
        pend = g.pending()
        if pend:
            lines.append(f"⚠ 未落盘段 {len(pend)} 个：{', '.join(pend[:6])}"
                         f"{' …' if len(pend) > 6 else ''}")
        return "\n".join(lines)

    def nfir(self):
        """拿到完整 NFGraph（Segment/Link/Verdict/hash 都在）。"""
        return self.graph

    def save_contract(self, path) -> str:
        """把执行契约落成 .nfir（JSON），可跨机比对 hash。"""
        return self.graph.save(path)

    def verdicts(self):
        return [(v.subject, v.backend, v.code, v.detail) for v in self.graph.verdicts]

    # ---- 推理 ----
    def generate(self, text, max_new=16, greedy=True):
        return _decode_generate(self, text, max_new=max_new, greedy=greedy)

    def run(self, feed, out_index=0):
        """单图模型（ONNX）直接推理。"""
        cm = self._nets[0]
        return np.asarray(cm(feed)[cm.outputs[out_index]])

    def io_names(self):
        cm = self._nets[0]
        return ([i.get_any_name() for i in cm.inputs],
                [o.get_any_name() for o in cm.outputs])

    def capabilities(self, op=None):
        """算子能力表（落端/dtype/约束/证据）；op=None 打整张表。"""
        return capabilities(op)

    def close(self):
        self._nets.clear()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _graph_of(model_dir, kv, int8, gdir=None, compiled=None):
    """把 4B decode 链路描述成一张 NFGraph：24 线性层各拆 3 段，8 full 层各 1 段，外加 logits 段。

    段是真段（一落端一产物），不是"层"的别名：linear 层的前半 NPU、recur 段 CPU、
    后半 NPU；artifacts 指向真实 onnx，pending() 因此能发现缺图。
    """
    from .nfir import Artifact, Link, NFGraph, Segment, TensorSpec, Verdict, artifact_of

    name = f"qwen3.5-4b-decode-kv{kv}-{'i8' if int8 else 'f16'}"
    root = gdir or ""
    base = os.path.join(root, "i8") if int8 else root
    segs, links, verdicts = [], [], []

    def art(p, tag=""):
        if not p or not root:
            return Artifact(os.path.basename(p or ""), "onnx", tag, 0)
        return artifact_of(root, p, "onnx", tag)

    prev_out = "embed"
    for li in range(32):
        sid = f"L{li:02d}"
        if li in LINEAR:
            pre = os.path.join(base, f"dec_prefix_L{li}.onnx")
            rec = os.path.join(root, f"recur_step_L{li}.onnx")
            suf = os.path.join(base, f"dec_suffix_L{li}.onnx")
            segs.append(Segment(f"{sid}.pre", len(segs), "npu",
                                [TensorSpec("hidden", (1, 1, 2560)),
                                 TensorSpec("conv_state", (1, 8192, 3))],
                                [TensorSpec("q", (1, 1, 4096)), TensorSpec("k", (1, 1, 4096)),
                                 TensorSpec("v", (1, 1, 4096)), TensorSpec("b", (1, 1, 32)),
                                 TensorSpec("g", (1, 1, 32)), TensorSpec("z", (1, 1, 4096))],
                                ops=0, artifacts=[art(pre, "prefix")], note="f16"))
            segs.append(Segment(f"{sid}.rec", len(segs), "cpu",
                                [TensorSpec("q", (1, 1, 4096)), TensorSpec("k", (1, 1, 4096)),
                                 TensorSpec("v", (1, 1, 4096)), TensorSpec("b", (1, 1, 32)),
                                 TensorSpec("g", (1, 1, 32)), TensorSpec("z", (1, 1, 4096)),
                                 TensorSpec("state", (1, 32, 128, 128), "float32")],
                                [TensorSpec("y", (1, 1, 4096)),
                                 TensorSpec("state", (1, 32, 128, 128), "float32")],
                                artifacts=[art(rec, "recur")], note="f32 state"))
            segs.append(Segment(f"{sid}.suf", len(segs), "npu",
                                [TensorSpec("hidden", (1, 1, 2560)), TensorSpec("y", (1, 1, 4096))],
                                [TensorSpec("hidden", (1, 1, 2560))],
                                artifacts=[art(suf, "suffix")], note="f16"))
            links += [Link(prev_out, f"{sid}.pre", "hidden"),
                      Link(f"{sid}.pre", f"{sid}.rec", "qkv+bgz"),
                      Link(f"{sid}.rec", f"{sid}.suf", "y")]
            verdicts.append(Verdict(f"{sid}.rec", "cpu", "C1",
                                    "SSM 递推 state 是 f32 逐元素乘加，NPU 段间无法保持 f32 精度"))
            prev_out = f"{sid}.suf"
        else:
            full = os.path.join(base, f"dec_full_L{li}_kv{kv}.onnx")
            segs.append(Segment(sid, len(segs), "npu",
                                [TensorSpec("hidden", (1, 1, 2560)),
                                 TensorSpec("past_k", (1, 16, kv, 256)),
                                 TensorSpec("past_v", (1, 16, kv, 256))],
                                [TensorSpec("hidden", (1, 1, 2560)),
                                 TensorSpec("past_k", (1, 16, kv, 256)),
                                 TensorSpec("past_v", (1, 16, kv, 256))],
                                artifacts=[art(full, "full")], note="past-KV 单图"))
            links.append(Link(prev_out, sid, "hidden"))
            prev_out = sid

    lp = os.path.join(root, "logits_proj_i8.onnx" if int8 else "logits_proj_f16.onnx")
    segs.append(Segment("logits", len(segs), "gpu",
                        [TensorSpec("xn", (1, 1, 2560))],
                        [TensorSpec("logits", (1, 1, 248320))],
                        artifacts=[art(lp, "logits")], note="vocab GEMM，NPU 上收益低"))
    links.append(Link(prev_out, "logits", "hidden"))
    verdicts.append(Verdict("logits", "gpu", "G1", "248320×2560 GEMM，NPU 调度开销大于收益"))

    return NFGraph(
        name=name,
        root=root,
        segments=segs,
        links=links,
        verdicts=verdicts,
        meta={"arch": "qwen3.5", "params": "4b", "hidden": 2560, "layers": 32,
              "linear_layers": len(LINEAR), "full_layers": len(FULL),
              "full_attention_interval": 4, "kv": kv, "int8": bool(int8),
              "vocab": 248320, "graphs": len(segs)},
    )


class _Port(str):
    """兼容旧 OV 风格的端口对象：本质是张量名字符串。"""

    def get_any_name(self):
        return str(self)

    @property
    def any_name(self):
        return str(self)


class _CompiledNet:
    """把自研 CompiledGraph 包成旧调用方 (callable + .inputs/.outputs) 的形状。"""

    def __init__(self, cg, graph):
        self.cg = cg
        self.inputs = [_Port(t.name) for t in graph.inputs]
        self.outputs = [_Port(t.name) for t in graph.outputs]

    def __call__(self, feeds):
        if isinstance(feeds, dict):
            f = {str(k): v for k, v in feeds.items()}
        else:
            if len(feeds) != len(self.inputs):
                raise ValueError(f"输入数不匹配：期望 {len(self.inputs)} 个，收到 {len(feeds)} 个")
            f = {str(n): v for n, v in zip(self.inputs, feeds)}
        return self.cg.run(f)

    def close(self):
        try:
            self.cg.close()
        except Exception:  # noqa: BLE001
            pass


class _Cache:
    def __init__(self, root, enabled=True):
        self.root = root
        self.enabled = enabled
        self.hit = 0
        self.miss = 0
        self._mem = {}

    def compile(self, path, dev, extra=""):
        from .frontend.onnx_frontend import OnnxFrontend

        dev_u = str(dev).upper()
        abs_path = os.path.abspath(path)
        try:
            st = os.stat(abs_path)
            ck = (abs_path, dev_u, str(extra), int(st.st_size), int(st.st_mtime_ns))
        except OSError:
            ck = (abs_path, dev_u, str(extra))
        if self.enabled and ck in self._mem:
            self.hit += 1
            return self._mem[ck]
        self.miss += 1
        graph = OnnxFrontend().load(abs_path)
        if dev_u in ("NPU",):
            from .backends.npu import NpuBackend
            cg = NpuBackend().compile(graph, shapes=dict(graph.shapes))
        elif dev_u in ("GPU", "XPU"):
            from .backends.gpu import GpuBackend
            cg = GpuBackend().compile(graph, shapes=dict(graph.shapes))
        elif dev_u in ("CPU", "HOST"):
            from .backends.cpu import CpuCompiled
            cg = CpuCompiled(graph, dict(graph.shapes))
        else:
            raise ValueError(f"nf_load 不支持的设备：{dev!r}（可用 NPU/GPU/CPU）")
        net = _CompiledNet(cg, graph)
        if self.enabled:
            self._mem[ck] = net
        return net


def load(path, kv=32, int8=True, dev="NPU", logits_dev="GPU",
         cache_dir=None, graphs_dir=None, cache=True, verbose=True):
    """统一入口：HF 目录 → Qwen3.5-4B decode；.onnx → 单图 NPU 编译。"""
    if os.path.isdir(path):
        if os.path.exists(os.path.join(path, "config.json")):
            return _load_hf_qwen35(path, kv, int8, dev, logits_dev,
                                   cache_dir, graphs_dir, cache, verbose)
        raise ValueError(f"目录里没有 config.json：{path}")
    if path.endswith(".onnx"):
        return _load_onnx(path, dev, cache_dir, cache, verbose)
    raise ValueError(f"暂不支持的模型路径：{path}")


def _load_onnx(path, dev, cache_dir, cache, verbose):
    from .nfir import NFGraph, Segment, TensorSpec, artifact_of

    cache = _Cache(cache_dir or os.path.join(DEFAULT_CACHE, "onnx"), cache)
    t0 = time.time()
    cm = cache.compile(path, dev)
    root = os.path.dirname(os.path.abspath(path))
    g = NFGraph(name=os.path.basename(path), root=root,
                segments=[Segment("g0", 0, dev.lower(),
                                  artifacts=[artifact_of(root, path, "blob")], note="单图")],
                meta={"kind": "onnx", "dev": dev})
    h = Handle("onnx", root, g, None, 0, False,
               {"graphs": 1, "npu": 1 if dev.upper() == "NPU" else 0,
                "cpu": 1 if dev.upper() == "CPU" else 0,
                "hit": cache.hit, "miss": cache.miss, "load_s": time.time() - t0})
    h._nets = {0: cm}
    if verbose:
        print(f"loaded {os.path.basename(path)} on {dev} "
              f"({time.time()-t0:.1f}s, hit={cache.hit})", flush=True)
    return h


def _ensure_graphs(model_dir, graphs_dir, kv, int8, verbose):
    from .decoders import qwen35

    gdir = graphs_dir or DEFAULT_GRAPHS or os.path.expanduser(
        os.path.join("~", "DoubaoWork", "npux_decode"))
    gdir, built = qwen35.ensure(gdir, kv=kv, int8=int8, verbose=verbose)
    if built and verbose:
        print(f"decode 图已生成：{gdir}", flush=True)
    return gdir


def _load_hf_qwen35(model_dir, kv, int8, dev, logits_dev, cache_dir, graphs_dir, cache, verbose):
    from transformers import AutoTokenizer

    gdir = _ensure_graphs(model_dir, graphs_dir, kv, int8, verbose)
    base = os.path.join(gdir, "i8") if int8 else gdir
    ck = _Cache(cache_dir or os.path.join(DEFAULT_CACHE, "qwen35_4b"),
                cache)

    t0 = time.time()
    nets = {}
    for li in range(32):
        if li in LINEAR:
            nets[li] = (
                ck.compile(os.path.join(base, f"dec_prefix_L{li}.onnx"), dev, f"L{li}pre"),
                ck.compile(os.path.join(gdir, f"recur_step_L{li}.onnx"), "CPU", f"L{li}rec"),
                ck.compile(os.path.join(base, f"dec_suffix_L{li}.onnx"), dev, f"L{li}suf"),
            )
        else:
            nets[li] = ck.compile(os.path.join(base, f"dec_full_L{li}_kv{kv}.onnx"), dev, f"L{li}full")

    lp = os.path.join(gdir, "logits_proj_i8.onnx" if int8 else "logits_proj_f16.onnx")
    logits_net = None
    if logits_dev and os.path.exists(lp):
        logits_net = ck.compile(lp, logits_dev, "logits")

    tok = AutoTokenizer.from_pretrained(model_dir)
    g = _graph_of(model_dir, kv, int8, gdir=gdir)
    h = Handle("hf-qwen35", model_dir, g, tok, kv, int8,
               {"graphs": len(g.segments), "npu": 56, "cpu": len(LINEAR),
                "hit": ck.hit, "miss": ck.miss, "load_s": time.time() - t0})
    h._nets = nets
    h._logits_net = logits_net
    h._gdir = gdir
    if verbose:
        print(f"loaded qwen3.5-4b decode: 32 层 / 80 张图 on {dev} "
              f"({time.time()-t0:.1f}s, hit={ck.hit} miss={ck.miss})", flush=True)
    return h


def _rope_table(n, theta=1e7, rot=64):
    inv = 1.0 / (theta ** (np.arange(0, rot // 2) * 2 / rot))
    ang = np.arange(n, dtype=np.float32)[:, None] * inv[None, :]
    c = np.concatenate([np.cos(ang), np.cos(ang)], axis=1).astype(np.float16)
    s = np.concatenate([np.sin(ang), np.sin(ang)], axis=1).astype(np.float16)
    return c[None, None], s[None, None]


def _final_norm_weight(model_dir):
    from safetensors import safe_open
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8"))
    with safe_open(os.path.join(model_dir, idx["weight_map"]["model.language_model.norm.weight"]),
                   framework="pt") as f:
        return f.get_tensor("model.language_model.norm.weight").float().numpy()


def _decode_generate(h: Handle, text, max_new=16, greedy=True):
    from .decoders.qwen35 import embed as be

    be.set_model(h.model_dir)
    norm_w = _final_norm_weight(h.model_dir)

    ids = h._tok(text).input_ids
    n_prompt = len(ids)
    cos_t, sin_t = _rope_table(n_prompt + max_new + 1)

    conv = {li: np.zeros((1, 8192, 3), np.float16) for li in LINEAR}
    state = {li: np.zeros((1, 32, 128, 128), np.float32) for li in LINEAR}
    kbuf = {li: np.zeros((1, 16, h.kv, 256), np.float16) for li in FULL}
    vbuf = {li: np.zeros((1, 16, h.kv, 256), np.float16) for li in FULL}
    idx = np.zeros((16, 3), np.int64)
    idx[:, 1] = np.arange(16)
    nets = h._nets

    def step(tid, t):
        x = be.rows(np.array([[tid]], np.int64)).astype(np.float16)
        mask = np.full((1, 1, 1, h.kv), NEG, np.float16)
        mask[0, 0, 0, : t + 1] = 0.0
        idx[:, 2] = t
        for li in range(32):
            if li in LINEAR:
                pre, rec, suf = nets[li]
                po = pre([x, conv[li]])
                conv[li] = np.asarray(po[pre.outputs[6]])
                q, k, v, b, g, z = [np.asarray(po[pre.outputs[i]], np.float32) for i in range(6)]
                so = rec([q, k, v, b, g, z, state[li]])
                state[li] = np.asarray(so[rec.outputs[1]])
                y = np.asarray(so[rec.outputs[0]]).reshape(1, 1, 4096)
                x = np.asarray(suf([x, y])[suf.outputs[0]]).astype(np.float16)
            else:
                r = nets[li]({"hidden": x, "past_k": kbuf[li], "past_v": vbuf[li],
                              "cos": cos_t[:, :, t:t + 1], "sin": sin_t[:, :, t:t + 1],
                              "mask": mask, "pos_idx": idx})
                kbuf[li] = np.asarray(r[nets[li].outputs[1]])
                vbuf[li] = np.asarray(r[nets[li].outputs[2]])
                x = np.asarray(r[nets[li].outputs[0]]).reshape(1, 1, 2560).astype(np.float16)
        return x

    t0 = time.perf_counter()
    last = None
    t = 0
    for tid in ids:
        last = step(int(tid), t)
        t += 1
    prefill_s = time.perf_counter() - t0

    out_ids = []
    t1 = time.perf_counter()
    for _ in range(max_new):
        v = last[0, 0].astype(np.float32)
        ms = np.mean(v * v, keepdims=True)
        xn = v / np.sqrt(ms + 1e-6) * norm_w
        if getattr(h, "_logits_net", None) is not None:
            lg = np.asarray(h._logits_net([xn.astype(np.float16)[None]])[h._logits_net.outputs[0]],
                            np.float32).reshape(-1)
        else:
            lg = be.logits(xn)
        nid = int(np.argmax(lg)) if greedy else int(np.random.choice(len(lg), _softmax(lg)))
        out_ids.append(nid)
        last = step(nid, t)
        t += 1
    gen_s = time.perf_counter() - t1

    return {
        "text": h._tok.decode(out_ids),
        "ids": out_ids,
        "prompt_tokens": n_prompt,
        "prefill_s": prefill_s,
        "ms_per_token": gen_s / max_new * 1000,
        "int8": h.int8,
    }


def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(prog="nf.load")
    ap.add_argument("--model", default=None)
    ap.add_argument("--text", default="你好，介绍一下你自己")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--kv", type=int, default=32)
    ap.add_argument("--no-int8", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--capabilities", nargs="?", const="", default=None,
                    help="打印算子能力表；带算子名则只查这一个")
    ap.add_argument("--save-nfir", default=None,
                    help="把执行契约落成 .nfir（JSON），便于跨机比对 hash")
    a = ap.parse_args()

    if a.capabilities is not None:
        print(capabilities(a.capabilities or None))
        raise SystemExit(0)
    if not a.model:
        ap.error("--model 必填（除非只用 --capabilities）")

    m = load(a.model, kv=a.kv, int8=not a.no_int8, cache=not a.no_cache)
    if a.explain:
        print(m.explain())
    if a.save_nfir:
        p = m.save_contract(a.save_nfir)
        print(f"契约已写入 {p}  hash={m.nfir().graph_hash()[:12]}")
    r = m.generate(a.text, max_new=a.max_new)
    print("\n--- generated ---")
    print(r["text"])
    print(f"prompt {r['prompt_tokens']} token, prefill {r['prefill_s']:.2f}s, "
          f"{r['ms_per_token']:.0f} ms/token, int8={r['int8']}")
"""统一入口 `nf.load()`：原生权重（safetensors / pth / gguf）→ 可执行对象。

分工：
- **格式层**（`npux.formats`）只负责把文件读成 `{张量名: ndarray}`，不知道连接关系。
- **构造器**（`npux.frontend.builders`）按 config 给出连接关系。
- **本模块**负责：识别格式、取 config、调构造器、shape bucketing、切分编译、pad/裁回。

三种格式的真实差别（不是包装差异，是信息量差异）：

| 格式 | 图 | 超参 | 走法 |
|---|---|---|---|
| safetensors | 无 | config.json | 构造器重建 |
| pth | 无 | config.json | 构造器重建（state_dict 剥壳后同 safetensors） |
| gguf | 无（硬编码在 llama.cpp） | 文件头 `<arch>.*` | 反量化 + 构造器重建 |

Shape bucketing：Meteor Lake NPU 永久不支持动态 shape，vpux 会在
`PopulateDynamicDimensionsHW` 直接崩。所以变长输入只能「向上取整到固定桶 + 补齐 + 裁回」。
补齐只在尾部，因此：

- 因果模型（llama/qwen2）：尾部 pad 天然安全，前面的 query 看不到后面的 pad（被 causal 挡住）。
- 双向模型（bert）：尾部 pad 会被 attend 到，必须把 padding mask 当输入传进图里
  （构造器 `mask_input=True`），否则结果会被污染 —— 这不是可选项。
"""

import json
import os

import numpy as np

FORMATS = ("safetensors", "pth", "gguf")

_DEFAULT_BUCKETS = {
    "bert": [16, 32, 64, 128, 256, 512],
    "llama": [16, 32, 64, 128, 256, 512],
    "qwen2": [16, 32, 64, 128, 256, 512],
}


class LoadError(RuntimeError):
    pass


# ------------------------------------------------------------------ 格式识别
def detect_format(path: str) -> str:
    """扩展名与文件头双校验，避免把 .bin 误当 safetensors 读。"""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext == "gguf":
        head = open(path, "rb").read(4)
        if head != b"GGUF":
            raise LoadError(f"{path} 扩展名是 .gguf 但文件头不是 GGUF（{head!r}）")
        return "gguf"
    if ext == "safetensors":
        nl = int.from_bytes(open(path, "rb").read(8), "little")
        if not (2 < nl < 100 * 1024 * 1024):
            raise LoadError(f"{path} 的 safetensors header 长度 {nl} 不合理")
        return "safetensors"
    if ext in ("pth", "pt"):
        return "pth"
    raise LoadError(f"不认识的格式 {ext or '(无扩展名)'}：{path}，支持 {FORMATS}")


def _find_config(path: str, config=None) -> dict:
    """config 优先级：显式传入 > 同目录 config.json > 报错。"""
    if config:
        return dict(config)
    cand = os.path.join(os.path.dirname(os.path.abspath(path)), "config.json")
    if os.path.exists(cand):
        return json.loads(open(cand, encoding="utf-8").read())
    raise LoadError(
        f"{os.path.basename(path)} 是纯权重容器，不含连接关系，必须提供 config.json"
        f"（同目录放一份，或显式传 config=）。找过：{cand}")


def _gguf_cfg(hyper: dict) -> dict:
    """gguf 的超参 key 是 `llama.attention.head_count` 这种；构造器要短名。

    全名原样保留（构造器对 `attention.layer_norm_epsilon` / `rope.freq_base`
    有全名分支），再补一份「最后一段」的短名（head_count、head_count_kv）。
    """
    m = dict(hyper)
    for k, v in list(hyper.items()):
        m.setdefault(k.rsplit(".", 1)[-1], v)
    # gguf 的标准键是 attention.key_length；构造器统一读 head_dim（Qwen2 允许
    # head_dim 独立于 hidden/heads，tiny 检查点就是 head_dim=8、hidden=8、heads=4）
    if "key_length" in m:
        m.setdefault("head_dim", m["key_length"])
    return m


def _arch_of(cfg: dict) -> str:
    a = str(cfg.get("model_type") or cfg.get("architectures", [""])[0] or "").lower()
    for k in ("qwen2", "llama", "bert"):
        if k in a:
            return k
    raise LoadError(f"未知架构 {a!r}：只支持 bert / llama / qwen2，不做静默降级")


# ------------------------------------------------------------------ 读图
def load_graph(path: str, config=None, batch=1, seq=None, name=None):
    """一次性读出静态图（不做 bucketing）。seq 缺省时用各架构的默认值。"""
    fmt = detect_format(path)
    from .frontend.builders import ARCH_BUILDERS

    if fmt == "gguf":
        from .formats import gguf_fmt

        f = gguf_fmt.GGUFFile(path)
        arch = _arch_of({"model_type": f.arch()})
        cfg = _gguf_cfg(f.hyper())
        sd = f.load_all()
    else:
        from .formats import safetensors_fmt, torch_fmt

        sd = (safetensors_fmt.load(path) if fmt == "safetensors"
              else torch_fmt.load(path))
        cfg = _find_config(path, config)
        arch = _arch_of(cfg)

    builder = ARCH_BUILDERS[arch]
    kw = dict(batch=batch, seq=seq or 16)
    if name:
        kw["name"] = name
    if arch == "bert":
        kw["mask_input"] = True   # 见模块头：双向模型尾部 pad 必须靠 mask
    return builder(cfg, sd, **kw)


def make_builder(path: str, config=None, buckets=None, name=None):
    """返回 (build(batch, seq) -> Graph, arch, buckets)。

    bucketing 要按不同 (batch, seq) 反复建图，所以这里把读权重/读 config 的
    一次性开销留在闭包里，每次只重建算子表。权重是同一个 ndarray 引用，不复制。
    """
    fmt = detect_format(path)
    from .frontend.builders import ARCH_BUILDERS

    if fmt == "gguf":
        from .formats import gguf_fmt

        f = gguf_fmt.GGUFFile(path)
        cfg = _gguf_cfg(f.hyper())
        arch = _arch_of({"model_type": f.arch()})
        sd = f.load_all()
    else:
        from .formats import safetensors_fmt, torch_fmt

        sd = (safetensors_fmt.load(path) if fmt == "safetensors"
              else torch_fmt.load(path))
        cfg = _find_config(path, config)
        arch = _arch_of(cfg)

    builder = ARCH_BUILDERS[arch]
    mask = arch == "bert"

    def build(batch, seq):
        kw = dict(batch=batch, seq=seq)
        if name:
            kw["name"] = name
        if mask:
            kw["mask_input"] = True
        return builder(cfg, sd, **kw)

    return build, arch, list(buckets or _DEFAULT_BUCKETS[arch])


# ------------------------------------------------------------------ 执行包装
class Model:
    """可执行的模型：按需建桶、懒编译、pad 输入 / 裁输出。

    统计口径（`stats`）：
      compiles     实际编译次数（桶的个数，或静态图的 1 次）
      runs         调用次数
      bucket_hits  每个桶被命中多少次
      pad_elems    累计补了多少个元素（衡量 pad 浪费）
      last_bucket  最近一次用的 seq 长度
    """

    def __init__(self, build, arch, buckets, engine=None, device=None, name="model",
                 overflow_cpu=None, zero_compile=False, zero_kernel_dir=None):
        self._build = build
        self.arch = arch
        self.buckets = buckets
        self.name = name
        self.device = device
        if str(device).lower() == "zero":
            zero_compile = True
        self._zero_compile = bool(zero_compile)
        self._zero_kernel_dir = zero_kernel_dir
        self._zero_backend = None
        self._zero_coverage = {}
        if zero_compile and device == "cpu":
            raise LoadError("zero_compile=True 不能与 device='cpu' 同用")
        if device is not None and str(device).lower() not in ("cpu", "npu", "auto", "zero"):
            raise LoadError(
                f"不支持的设备 {device!r}；可用 device='cpu' / 'npu' / 'auto' / 'zero'"
            )
        if engine is None:
            from .engine import Engine

            if zero_compile:
                self.engine = Engine(enable=("zero", "cpu"))
            else:
                self.engine = Engine(enable=("npu", "cpu") if device != "cpu" else ("cpu",))
        else:
            self.engine = engine
        self._compiled = {}
        self._single = None
        self.stats = {"compiles": 0, "runs": 0, "bucket_hits": {},
                      "pad_elems": 0, "last_bucket": None}
        if self._zero_compile:
            self.stats["runtime"] = "zero"
            self.stats["zero_loads"] = 0
            self.stats["zero_coverage"] = self._zero_coverage
        self._mask = arch == "bert"
        # 溢出到 CPU：seq 超过最大桶时不直接报错，改用按真实长度现建的 CPU 图跑完。
        # 默认开，环境变量 NPUX_NO_OVERFLOW=1 可关（关掉则严格报错）。
        if overflow_cpu is None:
            overflow_cpu = os.environ.get("NPUX_NO_OVERFLOW", "0") != "1"
        self._overflow_cpu = bool(overflow_cpu)
        self.stats["overflow_cpu"] = 0

    # ---------- 桶 ----------
    def pick_bucket(self, seq: int) -> int:
        if not self.buckets:
            return seq
        for b in self.buckets:
            if b >= seq:
                return b
        raise LoadError(
            f"seq={seq} 超过最大桶 {max(self.buckets)}；桶集合 {self.buckets}")

    def _preflight_memory(self, graph):
        """编译前算一笔内存账，超限直接拒绝并给出数字。

        NPU 侧可用显存是 4 GiB 级（与 iGPU 共享），vpux 超了只会甩一句
        INVALID_ARGUMENT，回溯成本很高。这里把「权重 + 峰值单张量」估出来，
        超过 `NPUX_MEM_LIMIT_GB`（默认 4）就报可执行的错：
        改 batch/seq、减层、或直接换 CPU。
        """
        limit = int(os.environ.get("NPUX_MEM_LIMIT_GB", "4")) << 30
        itemsize = {"float16": 2, "float32": 4, "int8": 1, "uint8": 1,
                    "int32": 4, "int64": 8, "bool": 1}
        weights = sum(int(getattr(v, "nbytes", 0)) for v in graph.weights.values())
        peak = 0
        for name, shape in getattr(graph, "shapes", {}).items():
            n = 1
            for d in shape or ():
                n *= max(int(d), 1)
            dt = graph.dtype_of(name) if hasattr(graph, "dtype_of") else "float16"
            peak = max(peak, n * itemsize.get(str(dt), 2))
        total = weights + peak
        if total > limit:
            raise LoadError(
                f"预计需要 {total / 2**30:.2f} GiB（权重 {weights / 2**30:.2f} GiB + "
                f"峰值激活 {peak / 2**30:.2f} GiB），超过 NPU 可用上限 "
                f"{limit / 2**30:.0f} GiB；请减小 batch/seq、减层，或改用 device='cpu'")

    def _compile(self, batch, bucket):
        key = (batch, bucket)
        cg = self._compiled.get(key)
        if cg is not None:
            return cg
        g = self._build(batch, bucket)
        if self._zero_compile:
            from .zero_runtime import ZeroCompileBackend, diagnose_graph

            diag = diagnose_graph(g)
            self._zero_coverage[str(bucket)] = {
                "total_ops": diag["total_ops"],
                "supported_count": diag["supported_count"],
                "unsupported_count": diag["unsupported_count"],
                "coverage": diag["coverage"],
                "all_supported": diag["all_supported"],
                "supported_ops": list(diag["supported_ops"]),
                "unsupported_ops": list(diag["unsupported_ops"]),
                "unsupported_op_counts": dict(diag["unsupported_op_counts"]),
            }
            if not diag["all_supported"]:
                raise LoadError(
                    f"zero_compile 不覆盖算子 {diag['unsupported_ops']} "
                    f"({diag['unsupported_op_counts']})；覆盖 "
                    f"{diag['supported_count']}/{diag['total_ops']}")
            if self._zero_backend is None:
                self._zero_backend = ZeroCompileBackend(kernel_dir=self._zero_kernel_dir)
                if not self._zero_backend.available():
                    raise LoadError(
                        f"零编译内核库不可用：{self._zero_backend._err}")
            cg = self._zero_backend.compile(g, shapes=getattr(g, "shapes", None))
            self._compiled[key] = cg
            self.stats["zero_loads"] += 1
            self.stats["bucket_hits"][str(bucket)] = 0
            return cg
        if self.device != "cpu":
            self._preflight_memory(g)
        # 图内 int64 已降成 i32（NPU IO 不吃 int64），边界这里转回去
        self._i64_out = set((getattr(g, "meta", {}) or {}).get("int64_downcast", []))
        if self.device == "cpu":
            from .backends.cpu import CpuCompiled

            cg = CpuCompiled(g, {})
        elif self.device == "npu":
            # 单设备直连：不做切分，整图压给 NPU（失败就报错，不偷偷回落）
            if self._single is None:
                from .backends.npu import NpuBackend

                self._single = NpuBackend()
                if not self._single.available():
                    raise LoadError(f"后端 {self.device} 不可用：{getattr(self._single, '_err', '')}")
            cg = self._single.compile(g)
        else:
            cg = self.engine.compile(g)
        self._compiled[key] = cg
        self.stats["compiles"] += 1
        self.stats["bucket_hits"][str(bucket)] = 0
        return cg

    def run(self, feeds: dict, copy_output: bool = True) -> dict:
        # 全常量模型（Range / ConstantOfShape / Size）没有动态输入，feeds 为空；
        # 以前直接 next(iter(...)) 会抛 StopIteration
        ref = np.asarray(next(iter(feeds.values()))) if feeds else None
        # 只有 rank>=2 的输入才有「序列维」概念；1-D 输入不做桶化，
        # 否则 shape[1] 越界（P1-1 用 einsum 探针时踩到）
        seq = int(ref.shape[1]) if (ref is not None and ref.ndim >= 2) else None
        try:
            bucket = self.pick_bucket(seq)
        except LoadError as e:
            if not self._overflow_cpu:
                raise LoadError(str(e) + "；可设 overflow_cpu=True 让它按真实长度回退 CPU") from e
            return self._run_cpu_overflow(feeds, seq)
        batch = int(ref.shape[0]) if (ref is not None and ref.ndim >= 1) else 1
        cg = self._compile(batch, bucket)

        f2 = {}
        for k, v in feeds.items():
            v = np.asarray(v)
            if v.ndim >= 2 and v.shape[1] == seq and seq != bucket:
                before = int(v.size)
                v = np.pad(v, [(0, 0), (0, bucket - seq)] + [(0, 0)] * (v.ndim - 2))
                self.stats["pad_elems"] += int(v.size) - before
            f2[k] = v
        if self._mask:
            m = np.full((batch, 1, 1, bucket), -1e9, np.float32)
            m[:, :, :, :seq] = 0.0
            f2["attn_mask"] = m

        if not copy_output and hasattr(cg, "graph"):
            # NPU 单设备：直接返回 IO 槽位视图，省掉一次输出拷贝。
            # 视图在下一次 run 前有效，需要跨轮保留请用默认 copy_output=True。
            out = cg.run(f2, copy=False)
        else:
            out = cg.run(f2)
        if getattr(self, "_i64_out", None):
            out = {k: (np.asarray(v).astype(np.int64)
                       if k in self._i64_out else v) for k, v in out.items()}
        self.stats["runs"] += 1
        self.stats["bucket_hits"][str(bucket)] = \
            self.stats["bucket_hits"].get(str(bucket), 0) + 1
        self.stats["last_bucket"] = bucket
        # 裁回真实长度
        if seq != bucket:
            out = {k: (v[:, :seq] if v.ndim >= 2 else v) for k, v in out.items()}
        return out

    def _run_cpu_overflow(self, feeds, seq):
        """超过最大桶：按真实长度现建 CPU 图（不编译 NPU，避免动态 shape 崩）。"""
        from .backends.cpu import CpuCompiled

        batch = int(np.asarray(next(iter(feeds.values()))).shape[0]) if feeds else 1
        g = self._build(batch, int(seq))
        if getattr(self, "_mask", False):
            feeds = dict(feeds)
            feeds["attn_mask"] = np.zeros((batch, 1, 1, int(seq)), np.float32)
        out = CpuCompiled(g, {}).run(feeds)
        self.stats["runs"] += 1
        self.stats["overflow_cpu"] += 1
        self.stats["bucket_hits"]["overflow"] = self.stats["bucket_hits"].get("overflow", 0) + 1
        self.stats["last_bucket"] = "overflow"
        return out

    def warm_buckets(self, batch=1):
        """把常用桶预先编译好（P4-3「预热」），返回编译成功的桶列表。"""
        warmed = []
        for b in self.buckets or []:
            try:
                self._compile(batch, int(b))
                warmed.append(int(b))
            except Exception:  # noqa: BLE001
                continue
        return warmed

    def close(self):
        for cg in self._compiled.values():
            try:
                cg.close()
            except Exception:
                pass
        self._compiled.clear()

    def summary(self) -> dict:
        st = dict(self.stats)
        runs = max(1, int(st.get("runs", 0)))
        hits = sum(v for k, v in st.get("bucket_hits", {}).items() if k != "overflow")
        out = {"name": self.name, "arch": self.arch, "buckets": self.buckets,
               "hit_rate": round(hits / runs, 4),
               "device": self.device or "auto", "stats": dict(self.stats),
               "compiled": {f"{b}x{s}": True for (b, s) in self._compiled}}
        if self._zero_compile:
            stats = (self._zero_backend.stats() if self._zero_backend is not None
                     else {"compile_calls": 0, "graphs_loaded": 0, "kernel_calls": 0,
                           "per_kind": {}, "load_seconds": 0.0,
                           "kernel_dir": str(self._zero_kernel_dir) if self._zero_kernel_dir else None})
            out["zero_compile"] = True
            out["zero_runtime"] = {
                "compile_calls": int(stats.get("compile_calls", 0)),
                "graphs_loaded": int(stats.get("graphs_loaded", 0)),
                "kernel_calls": int(stats.get("kernel_calls", 0)),
                "per_kind": dict(stats.get("per_kind") or {}),
                "load_seconds": float(stats.get("load_seconds", 0.0)),
                "kernel_dir": stats.get("kernel_dir"),
                "coverage": {str(k): dict(v) for k, v in self._zero_coverage.items()},
            }
        return out


def load(path: str, config=None, buckets=None, device=None, engine=None, name=None,
         zero_compile=False, zero_kernel_dir=None):
    """四格式统一入口。

    >>> m = nf.load(r"models\\tiny.safetensors")
    >>> m.run({"hidden": np.zeros((1, 7, 64), np.float32)})

    ``zero_compile=True``（或 ``device="zero"``）走预编译通用内核库：
    不调用 VCL 编译器、不 import npux.vcl，首次加载即可执行。
    """
    build, arch, bk = make_builder(path, config=config, buckets=buckets, name=name)
    return Model(build, arch, bk, engine=engine, device=device,
                 name=name or os.path.basename(path),
                 zero_compile=zero_compile, zero_kernel_dir=zero_kernel_dir)

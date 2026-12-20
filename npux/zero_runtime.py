"""NPUX 零编译运行时：任意权重 / 任意新架构首次运行不调用 VCL 编译器。

设计要点
--------
* **用户侧只读产物**：本模块只加载 ``artifacts/zero_kernels``（或
  ``NPUX_ZERO_KERNEL_DIR``）下的 manifest + 预编译算子 blob，再通过 ``npux.zero``
  直接跑 NPU；运行期不 import ``npux.vcl``，不调用任何 Compiler。
* **固定算子库 + host 侧调度**：内核按固定 tile 形状/dtype 预编译，权重是内核的
  运行期输入端口（不是编进 blob 的常量）；任意线性层/MLP 拓扑由 host 侧循环分块
  组合，大维度不重编、换权重不重编。
* **覆盖边界**：当前算子库覆盖 MatMul/Gemm（带 bias）、Add/Sub/Mul、
  Relu/Silu/Sigmoid/Tanh、Softmax(宽度=64)、LayerNormalization(宽度=64)。
  未覆盖算子显式抛 ``UnsupportedOpError``（不会偷偷调用编译器或回退 CPU）。

开发期预编译脚本：``bench/build_zero_kernels.py``。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np


class ZeroRuntimeError(RuntimeError):
    """零编译运行时错误基类。"""


class KernelLibraryError(ZeroRuntimeError):
    """内核库缺失/损坏/不兼容。"""


class UnsupportedOpError(ZeroRuntimeError):
    """当前预编译内核库未覆盖该算子或形状。"""


def default_kernel_dir() -> Path:
    env = os.environ.get("NPUX_ZERO_KERNEL_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    # 源码仓库布局：npux/ 的上一级 artifacts/zero_kernels
    cand = here.parent / "artifacts" / "zero_kernels"
    if (cand / "manifest.json").is_file():
        return cand
    # 打包布局：与 npux 包同级的 npux/zero_kernels
    return here / "zero_kernels"


class ZeroCompileRuntime:
    """用预编译通用算子内核执行 IR 图；运行期零编译。"""

    def __init__(self, kernel_dir=None, runtime=None, verify_hashes: bool = True):
        self.kernel_dir = Path(kernel_dir) if kernel_dir is not None else default_kernel_dir()
        mpath = self.kernel_dir / "manifest.json"
        if not mpath.is_file():
            raise KernelLibraryError(
                f"找不到零编译内核库 manifest：{mpath}（开发期先运行 "
                f"bench/build_zero_kernels.py 预编译）")
        try:
            self.manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise KernelLibraryError(f"manifest 读取失败：{mpath}: {exc}") from exc
        self.tile = dict(self.manifest.get("tile") or {})
        self.vec = int(self.tile.get("vec", 64))
        self.kt = int(self.tile.get("k", 64))
        self.nt = int(self.tile.get("n", 64))
        self.verify_hashes = bool(verify_hashes)
        self._by_kind = {}
        for key, rec in (self.manifest.get("kernels") or {}).items():
            kind = rec.get("kind")
            if kind:
                self._by_kind[kind] = (key, rec)
        self._runtime = runtime
        self._graphs = {}
        self._stats = {
            "compile_calls": 0,
            "graphs_loaded": 0,
            "kernel_calls": 0,
            "per_kind": {},
            "load_seconds": 0.0,
        }

    # ------------------------------------------------------------ 内核加载
    def _ensure_runtime(self):
        if self._runtime is None:
            # 只加载 Level Zero 执行器；不触碰 VCL。
            from .zero import Runtime as _ZeroRuntime
            t0 = time.perf_counter()
            self._runtime = _ZeroRuntime()
            self._stats["load_seconds"] += time.perf_counter() - t0
        return self._runtime

    def _kernel_graph(self, kind: str):
        hit = self._graphs.get(kind)
        if hit is not None:
            return hit
        rec_pair = self._by_kind.get(kind)
        if rec_pair is None:
            raise UnsupportedOpError(f"内核库没有 kind={kind!r} 的预编译内核")
        key, rec = rec_pair
        path = self.kernel_dir / rec["file"]
        if not path.is_file():
            raise KernelLibraryError(f"内核 blob 缺失：{path}")
        blob = path.read_bytes()
        if self.verify_hashes:
            want = rec.get("sha256")
            got = hashlib.sha256(blob).hexdigest()
            if want and got != want:
                raise KernelLibraryError(
                    f"内核 {key} 校验失败：manifest {want[:12]} != 实际 {got[:12]}")
        t0 = time.perf_counter()
        graph = self._ensure_runtime().load(blob)
        self._stats["load_seconds"] += time.perf_counter() - t0
        self._stats["graphs_loaded"] += 1
        self._graphs[kind] = (graph, rec)
        return graph, rec

    def _call(self, kind: str, **feeds) -> np.ndarray:
        graph, rec = self._kernel_graph(kind)
        out = graph.run(feeds)
        out_port = (rec.get("port_out") or ["y"])[0]
        if out_port not in out:
            out_port = next(iter(out))
        arr = np.asarray(out[out_port], dtype=np.float32)
        self._stats["kernel_calls"] += 1
        self._stats["per_kind"][kind] = self._stats["per_kind"].get(kind, 0) + 1
        return arr

    def warmup(self):
        """加载全部内核 blob（只加载，不执行）。"""
        for kind in self._by_kind:
            self._kernel_graph(kind)
        return self.stats()

    def stats(self) -> dict:
        d = dict(self._stats)
        d["per_kind"] = dict(d["per_kind"])
        d["kernel_dir"] = str(self.kernel_dir)
        return d

    def close(self):
        for graph, _ in self._graphs.values():
            try:
                graph.close()
            except Exception:  # noqa: BLE001
                pass
        self._graphs.clear()

    # ------------------------------------------------------------ 分块执行原语
    def _unary(self, kind: str, x: np.ndarray) -> np.ndarray:
        x = _f32(x)
        shape = x.shape
        flat = x.reshape(-1)
        n = flat.size
        out = np.empty_like(flat)
        for i in range(0, n, self.vec):
            m = min(self.vec, n - i)
            buf = np.zeros((1, self.vec), np.float32)
            buf[0, :m] = flat[i:i + m]
            y = self._call(kind, x=buf)
            out[i:i + m] = y.reshape(-1)[:m]
        return out.reshape(shape)

    def _binary(self, kind: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a, b = np.broadcast_arrays(_f32(a), _f32(b))
        shape = a.shape
        fa = np.ascontiguousarray(a).reshape(-1)
        fb = np.ascontiguousarray(b).reshape(-1)
        n = fa.size
        out = np.empty(n, np.float32)
        for i in range(0, n, self.vec):
            m = min(self.vec, n - i)
            ba = np.zeros((1, self.vec), np.float32)
            bb = np.zeros((1, self.vec), np.float32)
            ba[0, :m] = fa[i:i + m]
            bb[0, :m] = fb[i:i + m]
            y = self._call(kind, a=ba, b=bb)
            out[i:i + m] = y.reshape(-1)[:m]
        return out.reshape(shape)

    def _linear(self, x: np.ndarray, w: np.ndarray, bias=None) -> np.ndarray:
        x = _f32(x)
        w = _f32(w)
        if w.ndim != 2:
            raise UnsupportedOpError(f"linear 权重必须是 2D，得到 {w.shape}")
        if x.ndim == 0:
            raise UnsupportedOpError("linear 输入不能是标量")
        if x.ndim == 1:
            lead = ()
            x2 = x.reshape(1, -1)
        else:
            lead = x.shape[:-1]
            x2 = x.reshape(-1, x.shape[-1])
        k, n = w.shape
        if x2.shape[1] != k:
            raise UnsupportedOpError(f"linear K 不匹配：x {x.shape} vs w {w.shape}")
        m_rows = x2.shape[0]
        if bias is None:
            bias_rows = None
        else:
            bb = _f32(bias)
            if bb.ndim == 0:
                bias_rows = np.full((m_rows, n), float(bb), np.float32)
            elif bb.shape == (n,):
                bias_rows = np.broadcast_to(bb, (m_rows, n))
            elif bb.size == m_rows * n:
                bias_rows = bb.reshape(m_rows, n)
            else:
                raise UnsupportedOpError(
                    f"linear bias 形状不支持：bias {bb.shape}, x {x.shape}, out N={n}")
        out = np.empty((m_rows, n), np.float32)
        kt, nt = self.kt, self.nt
        for row in range(m_rows):
            b_row = None if bias_rows is None else bias_rows[row]
            for n0 in range(0, n, nt):
                nw = min(nt, n - n0)
                # 第一个 K tile 用真实 bias 起步；后续 K tile 把上次的部分和当 bias
                # 传回内核（acc = x_tile @ w_tile + acc），累加也在 NPU 上完成。
                acc = np.zeros((1, nt), np.float32)
                if b_row is not None:
                    acc[0, :nw] = b_row[n0:n0 + nw]
                for k0 in range(0, max(k, 1), kt):
                    kk = min(kt, max(k - k0, 0))
                    xt = np.zeros((1, kt), np.float32)
                    wt = np.zeros((kt, nt), np.float32)
                    if kk > 0:
                        xt[0, :kk] = x2[row, k0:k0 + kk]
                        wt[:kk, :nw] = w[k0:k0 + kk, n0:n0 + nw]
                    acc = self._call("linear", x=xt, w=wt, b=acc)
                out[row, n0:n0 + nw] = acc[0, :nw]
        return out.reshape(lead + (n,))

    def _softmax(self, x: np.ndarray, axis: int = -1) -> np.ndarray:
        x = _f32(x)
        if axis < 0:
            axis += x.ndim
        if axis != x.ndim - 1:
            raise UnsupportedOpError(f"softmax 当前只支持最后一维，得到 axis={axis}")
        if x.shape[-1] != self.vec:
            raise UnsupportedOpError(
                f"softmax 当前只覆盖最后一维={self.vec}，得到 {x.shape}")
        rows = x.reshape(-1, self.vec)
        out = np.empty_like(rows)
        for i in range(rows.shape[0]):
            out[i] = self._call("softmax", x=rows[i:i + 1]).reshape(self.vec)
        return out.reshape(x.shape)

    def _layernorm(self, x: np.ndarray, scale: np.ndarray, bias: np.ndarray,
                   axis: int = -1, epsilon: float = 1e-5) -> np.ndarray:
        x = _f32(x)
        if axis < 0:
            axis += x.ndim
        if axis != x.ndim - 1:
            raise UnsupportedOpError(f"layernorm 当前只支持最后一维，得到 axis={axis}")
        if x.shape[-1] != self.vec:
            raise UnsupportedOpError(
                f"layernorm 当前只覆盖最后一维={self.vec}，得到 {x.shape}")
        if abs(float(epsilon) - 1e-5) > 1e-12:
            raise UnsupportedOpError(
                f"layernorm 内核固定 epsilon=1e-5，得到 {epsilon}")
        sc = np.broadcast_to(_f32(scale), (self.vec,)).reshape(1, self.vec)
        bi = np.broadcast_to(_f32(bias), (self.vec,)).reshape(1, self.vec)
        rows = x.reshape(-1, self.vec)
        out = np.empty_like(rows)
        for i in range(rows.shape[0]):
            out[i] = self._call("layernorm", x=rows[i:i + 1],
                                scale=sc, bias=bi).reshape(self.vec)
        return out.reshape(x.shape)

    # ------------------------------------------------------------ 图解释
    def _run_op(self, op, args):
        t = op.type
        attrs = getattr(op, "attrs", None) or {}
        if t == "Identity":
            return args[0]
        if t in ("MatMul", "Gemm"):
            if len(args) < 2:
                raise UnsupportedOpError(f"{t} 需要 2 个输入，得到 {len(args)}")
            if t == "Gemm":
                alpha = float(attrs.get("alpha", 1.0))
                beta = float(attrs.get("beta", 1.0))
                if alpha != 1.0 or beta != 1.0:
                    raise UnsupportedOpError(
                        f"Gemm alpha/beta 当前只支持 1.0，得到 {alpha}/{beta}")
            x, w = args[0], args[1]
            if int(attrs.get("transA", 0) or 0):
                x = np.swapaxes(x, -2, -1) if x.ndim >= 2 else x
            if int(attrs.get("transB", 0) or 0):
                w = w.T
            bias = args[2] if len(args) >= 3 else None
            return self._linear(x, w, bias)
        if t in ("Add", "Sub", "Mul"):
            if len(args) != 2:
                raise UnsupportedOpError(f"{t} 需要 2 个输入，得到 {len(args)}")
            return self._binary(t.lower(), args[0], args[1])
        if t in ("Relu", "Silu", "Sigmoid", "Tanh"):
            if len(args) != 1:
                raise UnsupportedOpError(f"{t} 需要 1 个输入，得到 {len(args)}")
            return self._unary(t.lower(), args[0])
        if t == "Softmax":
            return self._softmax(args[0], int(attrs.get("axis", -1)))
        if t == "LayerNormalization":
            if len(args) != 3:
                raise UnsupportedOpError(
                    f"LayerNormalization 需要 x/scale/bias 三个输入，得到 {len(args)}")
            return self._layernorm(args[0], args[1], args[2],
                                   int(attrs.get("axis", -1)),
                                   float(attrs.get("epsilon", 1e-5)))
        if t in ("Reshape",):
            # IR 里 Reshape 可能把目标形状放 attrs["shape"] 或第二输入；
            # 这里只处理纯视图重排，不改变元素顺序。
            if "shape" in attrs:
                return args[0].reshape(tuple(int(d) for d in attrs["shape"]))
            raise UnsupportedOpError("Reshape 缺少 attrs['shape']，当前零编译运行时未覆盖")
        raise UnsupportedOpError(
            f"算子 {t!r} 不在预编译内核库覆盖范围（zero-compile runtime 不调用编译器）")

    def execute(self, graph, feeds: dict, copy: bool = True) -> dict:
        """执行一个 npux.ir.Graph；所有权重/输入均按 f32 送入预编译内核。"""
        vals = {}
        for name, w in (getattr(graph, "weights", None) or {}).items():
            vals[name] = _f32(w)
        for name, x in feeds.items():
            vals[name] = _f32(x)
        for op in graph.topo():
            args = []
            for name in op.inputs:
                if name not in vals:
                    raise ZeroRuntimeError(f"算子 {op.name} 缺少输入张量 {name}")
                args.append(vals[name])
            res = self._run_op(op, args)
            if len(op.outputs) != 1:
                raise UnsupportedOpError(
                    f"算子 {op.name} 多输出 ({len(op.outputs)}) 当前未覆盖")
            vals[op.outputs[0]] = res
        out = {}
        for t in graph.outputs:
            if t.name not in vals:
                raise ZeroRuntimeError(f"图输出 {t.name} 没有被任何算子生产")
            arr = vals[t.name]
            out[t.name] = np.array(arr, copy=True) if copy else arr
        return out


def _f32(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))
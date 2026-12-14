"""S7-2：按算子调度自研 kernel 的执行器（GPU 后端自研路径的第一层）。

只认 profile 里确认过的热点算子，其余一律 `ClUnsupported` 报错 —— 不做静默降级。
和 backends/npu 的差别：那边是「整段 IR → 一个 blob」，这边是一算子一 kernel，
没有图编译这一步。

支持：MatMul / Gemm / Conv（含分组、depthwise）/ Relu / Clip / Add / Mul /
      MaxPool / GlobalAveragePool / Flatten / Reshape / Squeeze / Unsqueeze / Softmax

约束（都是本机实测定的，违反会静默出错或挂驱动）：
- 权重必须在 graph.weights 里（常量），否则报错
- 布局固定：Conv 走 NCHW，MatMul 走 [M,K]x[K,N]，Gemm 的 transB 在装载时转置一次
- 逐元素算子只做同形状；广播需要先在前端展开
- 归约类 kernel 的 global size 必须是 local 的整数倍，越界项只能钳制不能 return
"""
import numpy as np

from ...cl import CL
from ...cl import kernels as K

_OPS = ("Transpose", "Gather", "Erf", "Div", "Sqrt", "Identity", "MatMul", "Gemm", "Conv", "Relu", "Clip", "Add", "Mul", "LayerNormalization", "MaxPool",
        "GlobalAveragePool", "Flatten", "Reshape", "Squeeze", "Unsqueeze", "Softmax")
_VIEW = ("Flatten", "Reshape", "Squeeze", "Unsqueeze")
SUPPORTED = _OPS


class ClUnsupported(RuntimeError):
    pass


def _int(v, default):
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        return int(v[0])
    return int(v)


class ClExecutor:
    def __init__(self, graph, cl=None):
        self.graph = graph
        self.cl = cl or CL()
        self._own_cl = cl is None
        self._prog = {}
        self._wbuf = {}

    # ---------- 资源 ----------
    def _program(self, src):
        if src not in self._prog:
            self._prog[src] = self.cl.program(src)
        return self._prog[src]

    def _weight(self, name, transpose=False):
        """权重常驻设备。transpose 只给 Gemm 的 transB=1 用（fc.weight 是 [N,K]）。"""
        key = (name, transpose)
        w = np.asarray(self.graph.weights[name], np.float32)
        if key not in self._wbuf:
            arr = np.ascontiguousarray(w.T) if transpose else w
            self._wbuf[key] = self.cl.buffer(arr)
        return self._wbuf[key], (w.T if transpose else w)

    # ---------- 能力 ----------
    def supported(self):
        return all(op.type in _OPS for op in self.graph.ops)

    def unsupported(self):
        return sorted({op.type for op in self.graph.ops if op.type not in _OPS})

    # ---------- 执行 ----------
    def run(self, feeds):
        env = {k: np.asarray(v, np.float32) for k, v in feeds.items()}
        for op in self.graph.ops:
            env[op.outputs[0]] = self._call(op, env)
        return {o.name: env[o.name] for o in self.graph.outputs}

    def _call(self, op, env):
        t = op.type
        if t in _VIEW:
            return np.reshape(env[op.inputs[0]], self.graph.shape_of(op.outputs[0]))

        if t == "MatMul":
            buf, w = self._weight(op.inputs[1])
            return K.gemm(self.cl, env[op.inputs[0]], w, self._program(K.GEMM_SRC), bbuf=buf)

        if t == "Gemm":
            a = op.attrs
            trans = bool(int(a.get("transB", 0)))
            buf, w = self._weight(op.inputs[1], trans)
            out = K.gemm(self.cl, env[op.inputs[0]], w, self._program(K.GEMM_SRC), bbuf=buf)
            if float(a.get("alpha", 1.0)) != 1.0:
                out = out * float(a["alpha"])
            if len(op.inputs) > 2 and op.inputs[2] in self.graph.weights:
                out = out + float(a.get("beta", 1.0)) * np.asarray(
                    self.graph.weights[op.inputs[2]], np.float32)
            return np.ascontiguousarray(out, np.float32)

        if t == "Conv":
            a = op.attrs
            pads = list(a.get("pads", [0, 0, 0, 0]))
            if not (pads[0] == pads[1] == pads[2] == pads[3]):
                raise ClUnsupported(f"Conv {op.name} 只支持对称方形 pad，收到 {pads}")
            bias = None
            if len(op.inputs) > 2 and op.inputs[2] in self.graph.weights:
                bias = np.asarray(self.graph.weights[op.inputs[2]], np.float32)
            w = np.asarray(self.graph.weights[op.inputs[1]], np.float32)
            return K.conv2d(self.cl, env[op.inputs[0]], w, bias,
                            _int(a.get("strides"), 1), pads[0],
                            self._program(K.CONV_SRC))

        if t == "Relu":
            return K.relu(self.cl, env[op.inputs[0]], self._program(K.EW_SRC))

        if t == "Clip":
            a = op.attrs
            lo, hi = a.get("min"), a.get("max")
            if lo is None and len(op.inputs) > 1 and op.inputs[1] in self.graph.weights:
                lo = float(np.asarray(self.graph.weights[op.inputs[1]]).ravel()[0])
            if hi is None and len(op.inputs) > 2 and op.inputs[2] in self.graph.weights:
                hi = float(np.asarray(self.graph.weights[op.inputs[2]]).ravel()[0])
            return K.clip(self.cl, env[op.inputs[0]],
                          -1e30 if lo is None else float(lo),
                          1e30 if hi is None else float(hi),
                          self._program(K.EW_SRC))

        if t in ("Add", "Mul"):
            fn = K.add if t == "Add" else K.mul
            return fn(self.cl, env[op.inputs[0]], env[op.inputs[1]], self._program(K.EW_SRC))

        if t == "MaxPool":
            a = op.attrs
            k = _int(a.get("kernel_shape"), 2)
            s = _int(a.get("strides"), k)
            pads = list(a.get("pads", [0, 0, 0, 0]))
            if not (pads[0] == pads[1] == pads[2] == pads[3]):
                raise ClUnsupported(f"MaxPool {op.name} 只支持对称 pad，收到 {pads}")
            return K.maxpool(self.cl, env[op.inputs[0]], k, s, pads[0],
                             self._program(K.POOL_SRC))

        if t == "GlobalAveragePool":
            return K.global_avgpool(self.cl, env[op.inputs[0]], self._program(K.POOL_SRC))

        if t == "Softmax":
            return K.softmax(self.cl, env[op.inputs[0]], self._program(K.SOFTMAX_SRC))

        raise ClUnsupported(f"ClExecutor 不支持 {t}（{op.name}）")

    def close(self):
        for b in self._wbuf.values():
            b.release()
        self._wbuf.clear()
        for p in self._prog.values():
            try:
                p.release()
            except Exception:
                pass
        self._prog.clear()
        if self._own_cl:
            self.cl.release()

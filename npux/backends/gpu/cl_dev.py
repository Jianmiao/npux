"""S7-2：显存常驻执行器（ClExecutor 的加速形态）。

和 `ClExecutor` 的区别只有一条，但决定性能：
- ClExecutor：每个算子「主机数组进 → 主机数组出」，49 个算子就是 49 次写+49 次读，
  实测 relu 单层 435us（等效 1.8 GB/s，硬件是 74 GB/s）
- DevExec   ：图里每个张量在编译期就分配一块显存，算子之间只传 buffer，只有图输入
  上传、图输出回读。中间张量一次都不落主机

代价是显存占用 = 全图张量之和（resnet18 约 30MB，可接受）。形状必须全静态，
动态形状的图会在 __init__ 里直接报错，不会静默算错。
"""
import numpy as np

from ...cl import CL
from ...cl import kernels as K
from ...cl import kernels_s7 as K2
from ...cl import kernels_gd as KG
from ...cl import kernels_gdv as KV
from ...cl import kernels_gdb as KB

_OPS = ("MatMul", "Gemm", "Conv", "Relu", "Clip", "Add", "Mul", "LayerNormalization",
        "Transpose", "Gather", "Erf", "Div", "Sqrt", "Identity",
        "MaxPool",
        "GlobalAveragePool", "Flatten", "Reshape", "Squeeze", "Unsqueeze", "Softmax")
# Identity 不能像视图算子那样在 init 阶段别名输入（输入可能是尚未装入 _buf 的权重）
_VIEW = ("Flatten", "Reshape", "Squeeze", "Unsqueeze")


class DevUnsupported(RuntimeError):
    pass


def _i(v, d=None):
    if v is None:
        return d
    if isinstance(v, (list, tuple)):
        return int(v[0])
    return int(v)


def _nbytes(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n * 4


class DevExec:
    FUSE_RELU = True
    FUSE_RES = True
    # fp16 存储 + half 累加的 GEMM 路径。实测（bench/s7_gemmh2.json）比 fp32 快
    # 1.26-1.65x，最高 1.83 TFLOPS（OV 是 1.76），cos 0.99997-0.99999。
    FP16 = True
    FP16_MIN_M = 8
    # S7-10：按形状分档自动扫参在整图上实测 0.90x（更慢），默认关闭。
    # 分档只对单形状快 1.2-1.5x，但 conv 占 93%，FFN 那点收益被噪声吃掉。
    GEMM_TUNE = False
    GEMM_O = True   # S7-11：MatMul/Gemm 用 outer-product 版 gemm_o
    GEMM_DV = True  # S7-19：动态 GEMM 用 64x64 向量化版（仅 N<=GEMM_DV_MAX_N）
    GEMM_DB = False  # S7-20：双缓冲实测更慢（local 翻倍压 occupancy，0.81x），默认关
    GEMM_DV_MAX_N = 256
    # S7-11：Conv 的 im2col GEMM 走 gemm_o 在整图上 0.997x（中性），单层 GEMM 虽快 1.08x，
    # 但 conv 层是 im2col 展开/回转占大头，换 GEMM 不影响。按「不达标就回滚」保持旧路径。
    GEMM_O_CONV = False
    # S7-13：列 tile 加宽（TN=8）整图实测 0.955x——工作组数减半的损失大于 load:FMA 的收益。
    # S7-15：首层直接卷积（权重整块 local）实测比 im2col 慢：conv1 660→1100us。
    # 原因：147 次标量 gather（相邻线程 ix 步长 2、不合并）+ 每次都要 convert_float4，
    # 而 im2col 版至少让 GEMM 侧的向量载入是连续的。默认关，代码留作后续重写起点。
    CONV_WLOCAL = False
    CONV_SK_BOOST = 1   # S7-13：split 份数倍率（experiment 用）
    CONV_TN8 = False
    CONV_TN8_MIN_COUT = 256
    CONV_SK = True   # S7-12：卷积 GEMM 的 split-K 挂 grid.z（按 occupancy 选份数）
    # Conv 的 im2col 转 half 实测不赚，默认关闭（保持 fp32 im2col）：
    # 7x7x512 这类 K=4608 的层，half 累加误差按 sqrt(K) 放大到 cos 0.965，
    # 而且整图 9.6ms -> 17.7ms 更慢。代码路径保留，供以后做「half 存储 + fp32 累加」时复用。
    FP16_CONV = True
    FP16_CONV_MIN_KSZ = 128   # 只对 ksz >= 此值的卷积用 fp16（用于二分定位）

    def __init__(self, graph, cl=None):
        self.graph = graph
        self.cl = cl or CL()
        self._own_cl = cl is None
        self._prog = {}
        self._buf = {}
        self._w = {}
        self._aux = {}
        self._scratch = {}
        self._ws = {}
        self._split = {}
        # 类属性只是「默认值」，实例化时快照一份：同一进程里要交错对比两种配置时，
        # 共享类属性会让先建好的执行器跟着变（踩过两次）
        self.fp16 = type(self).FP16
        self.gemm_tune = type(self).GEMM_TUNE
        self.gemm_o = type(self).GEMM_O
        self.gemm_o_conv = type(self).GEMM_O_CONV
        self.conv_wlocal = type(self).CONV_WLOCAL
        self.conv_sk = type(self).CONV_SK
        self.conv_sk_boost = type(self).CONV_SK_BOOST
        self.conv_tn8 = type(self).CONV_TN8
        self.conv_tn8_min = type(self).CONV_TN8_MIN_COUT
        self.fp16_min_m = type(self).FP16_MIN_M
        self.fp16_conv = type(self).FP16_CONV
        self.fp16_conv_min = type(self).FP16_CONV_MIN_KSZ
        self.gemm_dv = type(self).GEMM_DV
        self.gemm_db = type(self).GEMM_DB
        self.gemm_dv_max_n = type(self).GEMM_DV_MAX_N
        self._conv_cache = {}
        self._fp16 = {}
        self._conv_h = {}
        self._w_alias = {}
        # ONNX 里常见 Identity(weight) 只是给同一个初始化器起别名（例如 whisper 的
        # 跨层共享权重）。直接别名到常驻权重 buffer，避免走慢速动态 GEMM。
        self._identity_weight_alias = {}
        for op in graph.ops:
            if op.type == "Identity" and op.inputs and op.inputs[0] in graph.weights:
                self._identity_weight_alias[op.outputs[0]] = op.inputs[0]

        for t in list(graph.inputs) + list(graph.outputs):
            self._buf[t.name] = self.cl.buffer(nbytes=_nbytes(graph.shape_of(t.name)),
                                               shape=tuple(graph.shape_of(t.name)))
        for op in graph.ops:
            if op.type in _VIEW:
                # 视图算子不占新内存，直接指向输入 buffer
                self._buf[op.outputs[0]] = self._buf[op.inputs[0]]
                continue
            if op.outputs[0] not in self._buf and op.outputs[0] not in self._identity_weight_alias:
                self._buf[op.outputs[0]] = self.cl.buffer(
                    nbytes=_nbytes(graph.shape_of(op.outputs[0])),
                    shape=tuple(graph.shape_of(op.outputs[0])))
        for name, w in graph.weights.items():
            # 0 元素常量（例如 mask 链里 `shape[3:]` 折出来的空 Slice）没法建 buffer，
            # OpenCL 会直接回 -61 CL_INVALID_BUFFER_SIZE。这类常量只被已折叠的算子消费，
            # 跳过即可。
            if np.asarray(w).size == 0:
                continue
            self._w[name] = self.cl.buffer(np.ascontiguousarray(w, np.float32))
        # 权重也进 _buf 的查找表：图里的常量（bias/add 的右操作数）能像激活一样按名取到
        self._buf.update(self._w)
        self._fuse = {}
        self._skip = set()
        for op in graph.ops:
            if op.type == "Identity" and op.inputs and op.inputs[0] in self._w:
                out_name = op.outputs[0]
                root = self._w_alias.get(op.inputs[0], op.inputs[0])
                self._buf[out_name] = self._w[op.inputs[0]]
                self._w[out_name] = self._w[op.inputs[0]]
                self._w_alias[out_name] = root
                self._skip.add(id(op))
        self._build_fusion()
        # Gemm 带 bias 时需要一块临时目标（bias 加法不能原地做）
        for op in graph.ops:
            if op.type == "Gemm" and len(op.inputs) > 2 and (op.inputs[2] in graph.weights or op.inputs[2] in self._buf):
                s = tuple(graph.shape_of(op.outputs[0]))
                self._aux[op.outputs[0]] = self.cl.buffer(nbytes=_nbytes(s), shape=s)
        # split-K：M=128、N=768 这类形状只有 24 个 work-group（112 CU 空转 88 个），
        # 把 K 拆成 2 段补占用率。实测 M=512 1.22→1.47 TFLOPS、M=128 1.06→1.32。
        # 判据：group 数 < 96 且 K 够长才拆；拆 3 段以上会被 reduce 吃掉收益。
        for op in graph.ops:
            if op.type not in ("MatMul", "Gemm"):
                continue
            sin = tuple(graph.shape_of(op.inputs[0]))
            M = int(np.prod(sin[:-1]))
            Kd = int(sin[-1])
            N = int(graph.shape_of(op.outputs[0])[-1])
            groups = ((N + 63) // 64) * ((M + 63) // 64)
            # split-K 实测（bench/s7_splitk.py，同轮交错）：128x3072x768 只快 6%，
            # 128x768x3072 反而慢 27%（多一次 reduce + partial 写回），512 形状持平。
            # 结论：不启用，代码路径保留（K.gemm 的 ksplit 参数），留给 N 小而 K 极长的形状。
            sp = 1
            self._split[op.name] = sp
            if sp > 1:
                self._ws[op.outputs[0]] = self.cl.buffer(
                    nbytes=sp * M * N * 4, shape=(sp, M, N))

    # ---------- 资源 ----------
        self._cst = {}
        self._keep = []

    def program(self, src):
        if src not in self._prog:
            self._prog[src] = self.cl.program(src)
        return self._prog[src]

    def supported(self):
        return all(op.type in _OPS for op in self.graph.ops)

    def unsupported(self):
        return sorted({op.type for op in self.graph.ops if op.type not in _OPS})




    def _fp16_bufs(self, wname, M, K, N):
        key = (wname, M, K, N)
        if key in self._fp16:
            return self._fp16[key]
        a16 = self.cl.buffer(nbytes=M * K * 2, shape=(M, K))
        arr = np.asarray(self._w[wname].read(), np.float32).astype(np.float16)
        b16 = self.cl.buffer(np.ascontiguousarray(arr))
        self._fp16[key] = (a16, b16)
        return self._fp16[key]



    def _gemm_cfg(self, M, N, conv=False):
        """fp16 GEMM 档位。返回 (源, kernel 名, tile 行, tile 列, local size)。

        gemm_o 是 outer-product 重写（S7-11），同轮 A/B 对 GEMMH 基线全面更快；
        M<=64 时行 tile 用 64（128 行会让一半线程空转）。
        `GEMM_O=False` 可整体回滚到旧 kernel。
        """
        if not self.gemm_o or (conv and not self.gemm_o_conv):
            return K.GEMMH_SRC, "gemm_h", 64, 64, 16
        if M <= 64:
            return K.GEMMO_TM4_SRC, "gemm_o", 64, 64, 16
        return K.GEMMO_TM8_SRC, "gemm_o", 128, 64, 16

    def _conv_tile(self, Cout):
        """卷积 GEMM 的 tile 形状。S7-13：Cout>=256 时列 tile 加宽到 128。

        TN=8 让 load:FMA 从 1:2 升到 1:2.67，同时 Cout 方向的列 tile 数减半，
        A 的重复读也随之减半；Cout 小的层（56x56 的 64/128）加宽会有一半线程空转，
        所以只在 Cout>=CONV_TN8_MIN_COUT 时用。
        """
        tn = 8 if (self.conv_tn8 and Cout >= self.conv_tn8_min) else 4
        return 4, tn

    def _conv_bufs_h(self, name, wname, N, Cin, H, W, Cout, KH, KW, OH, OW, ksz):
        """fp16 版 Conv workspace：col 与权重都是 half，GEMM 输出/partial 仍 float。

        S7-14：ksz 不是 4 的倍数时（conv1 的 3x7x7=147）补零到 4 的倍数。half4 载入
        要求 8B 对齐，147 这种行宽会让列矩阵从第二行起整体错位；补到 148 后行宽对齐，
        多出来的一列权重是 0，不影响结果，conv1 也就能吃上 fp16 路径。
        """
        if name in self._conv_h:
            return self._conv_h[name]
        M = N * OH * OW
        kpad = (ksz + 3) // 4 * 4
        colb = self.cl.buffer(nbytes=M * kpad * 2, shape=(M, kpad))
        arr = self._weight_array(wname)
        wm = np.zeros((Cout, kpad), np.float16)
        wm[:, :ksz] = arr.reshape(Cout, ksz).astype(np.float16)
        wtb = self.cl.buffer(np.ascontiguousarray(wm.T))
        gbuf = self.cl.buffer(nbytes=M * Cout * 4, shape=(M, Cout))
        # S7-12：按 occupancy 定 split 数（实测 bench/s7_conv_ksplit_z.json）。
        tm_, tn_ = self._conv_tile(Cout)
        rows, cols = 16 * tm_, 16 * tn_
        groups = ((Cout + cols - 1) // cols) * ((M + rows - 1) // rows)
        if not self.conv_sk or kpad < 32 * 16:
            ksplit = 1
        else:
            ksplit = 8 if groups <= 16 else (2 if groups <= 32 else 1)
            ksplit = max(1, min(ksplit * self.conv_sk_boost, 16, kpad // (2 * 16)))
        ws = (self.cl.buffer(nbytes=ksplit * M * Cout * 4, shape=(ksplit, M, Cout))
              if ksplit > 1 else None)
        self._conv_h[name] = (colb, wtb, gbuf, ws, ksplit, kpad)
        return self._conv_h[name]

    # ---------- Conv epilogue 融合 ----------
    def _build_fusion(self):
        """把 Conv 后面紧邻的 `+residual` 和 `relu` 吸进 col2im 的写回里。

        只对走 im2col 路径的 Conv 生效（ksz>=128 且 group==1），条件是被融合算子的
        输出只有这一个消费者，否则别名会覆盖别人要读的数据。做法是把 Add/Relu 的输出
        张量名直接别名到 Conv 输出那块 buffer 上，写一次三个名字都能读到。
        """
        g = self.graph
        uses = {}
        for op in g.ops:
            for i in op.inputs:
                uses[i] = uses.get(i, 0) + 1
        ops = g.ops
        for idx, op in enumerate(ops):
            if op.type != "Conv" or idx + 1 >= len(ops):
                continue
            try:
                wsh = self._weight_array(op.inputs[1]).shape
            except Exception:
                continue
            if len(wsh) != 4:
                continue
            cout, cin, kh, kw = wsh
            ksz = cin * kh * kw
            sin = g.shape_of(op.inputs[0])
            if ksz < 128 or (len(sin) == 4 and sin[1] // cin > 1):
                continue

            prev = op.outputs[0]
            res, relu, consume = None, False, []
            j = idx + 1
            while j < len(ops) and len(consume) < 2:
                nop = ops[j]
                if uses.get(prev, 0) != 1:
                    break
                if nop.type == "Add" and prev in nop.inputs:
                    if not DevExec.FUSE_RES:
                        break
                    other = nop.inputs[0] if nop.inputs[1] == prev else nop.inputs[1]
                    if other in self._w or other not in self._buf:
                        break
                    if tuple(g.shape_of(other)) != tuple(g.shape_of(nop.outputs[0])):
                        break
                    res, prev, j = other, nop.outputs[0], j + 1
                    consume.append(nop)
                    continue
                if nop.type == "Relu" and prev == nop.inputs[0]:
                    if not DevExec.FUSE_RELU:
                        break
                    relu, prev, j = True, nop.outputs[0], j + 1
                    consume.append(nop)
                    continue
                break
            if not res and not relu:
                continue
            self._fuse[op.name] = (res, relu)
            for nop in consume:
                # 按对象 id 跳过：算子名是 GraphBuilder 自动生成的，张量名和算子名不是一回事
                self._skip.add(id(nop))
                self._buf[nop.outputs[0]] = self._buf[op.outputs[0]]

    def _conv_bufs(self, name, wname, N, Cin, H, W, Cout, KH, KW, OH, OW, ksz):
        """im2col 路径的常驻 workspace：col 矩阵、转置权重、GEMM 输出、split-K partial。

        M（输出像素数）小的时候 work-group 数不够，用 ksplit=4 补；56x56 这种 M 大的
        形状 ksplit=1 更快（实测 574 vs 612us）。
        """
        if name in self._conv_cache:
            return self._conv_cache[name]
        M = N * OH * OW
        colb = self.cl.buffer(nbytes=M * ksz * 4, shape=(M, ksz))
        arr = self._weight_array(wname)
        wtb = self.cl.buffer(np.ascontiguousarray(arr.reshape(Cout, ksz).T))
        gbuf = self.cl.buffer(nbytes=M * Cout * 4, shape=(M, Cout))
        ksplit = 4 if M <= 256 else 1
        ws = (self.cl.buffer(nbytes=ksplit * M * Cout * 4, shape=(ksplit, M, Cout))
              if ksplit > 1 else None)
        self._conv_cache[name] = (colb, wtb, gbuf, ws, ksplit)
        return self._conv_cache[name]

    # ---------- 执行 ----------
    def _weight_array(self, name):
        """常量权重数值；兼容 Identity(weight) 产生的友好别名。"""
        root = self._w_alias.get(name, name)
        if root in self.graph.weights:
            return np.asarray(self.graph.weights[root], np.float32)
        if name in self._w:
            return np.asarray(self._w[name].read(), np.float32)
        return np.asarray(self.graph.weights[name], np.float32)

    def _shape(self, name):
        """权重没有登记 shape（graph.shape_of 会 KeyError），从数组本身取。"""
        if name in self.graph.weights:
            return tuple(np.asarray(self.graph.weights[name]).shape)
        if name in self._w_alias:
            root = self._w_alias[name]
            if root in self.graph.weights:
                return tuple(np.asarray(self.graph.weights[root]).shape)
        return tuple(self.graph.shape_of(name))

    def run(self, feeds):
        for k, v in feeds.items():
            self._buf[k].write(np.ascontiguousarray(v, np.float32))
        for op in self.graph.ops:
            if id(op) in self._skip:
                continue
            res, relu = self._fuse.get(op.name, (None, False))
            self._call(op, res=res, relu=relu)
        return {o.name: self._buf[o.name].read() for o in self.graph.outputs}

    # ---- S7-18 辅助：常量 buffer 缓存 / 任意张量取 buffer / 取标量值 ----
    def _const_int(self, op, tag, vals):
        """把 int32 形状/perm 等常量传进显存，每个算子每种用途只传一次。"""
        key = (id(op), tag)
        hit = self._cst.get(key)
        if hit is None:
            arr = np.ascontiguousarray(vals, np.int32)
            hit = (self.cl.buffer(arr), arr)   # 同时保引用，防 numpy 被 GC
            self._cst[key] = hit
        return hit[0]

    def _any(self, name):
        """张量可能既是中间 buffer 又是权重，取它的显存 buffer。"""
        b = self._buf.get(name) or self._w.get(name)
        if b is None:
            arr = np.ascontiguousarray(self._weight_array(name), np.float32)
            b = self.cl.buffer(arr)
            self._w[name] = b
            self._keep.append(arr)
        return b

    def _scalar(self, name):
        if name in self.graph.weights:
            return float(np.ravel(np.asarray(self.graph.weights[name]))[0])
        return float(np.ravel(self._buf[name].read())[0])

    def _call(self, op, res=None, relu=False):
        t = op.type
        if t in _VIEW:
            return
        g, cl, buf, w = self.graph, self.cl, self._buf, self._w
        a = op.attrs
        src = op.inputs
        y = buf[op.outputs[0]]

        if t in ("MatMul", "Gemm"):
            # S7-18b：第二操作数不是常量（attention 的 QK^T / attn@V），走通用 GEMM。
            # 权重常驻那套要把 B 预打包成 blocked 布局，动态 B 没法预打包。
            dynamic_b = src[1] not in self.graph.weights and src[1] not in w
            if dynamic_b:
                sa = self._shape(src[0])
                sb = self._shape(src[1])
                so = self._shape(op.outputs[0])
                # 批量 MatMul 不能按 (prod(前导维), K) 展平：QK^T 里 A 是 (12,128,64)、
                # B 是 (12,64,128)，两者的批量首维不同（128 vs 64），只有逐批算才对。
                batch = int(np.prod(sa[:-2])) if len(sa) > 2 else 1
                M = int(sa[-2]) if len(sa) > 1 else 1
                Kd = int(sa[-1])
                N = int(so[-1])
                # B 没有批量维（常量权重/2D 激活）时把 A 的批量维并进 M，避免 gemm_d
                # 按 batch 偏移 B 越界（G6 在 whisper 的 Identity 常量 MatMul 上抓到）
                bprod = int(np.prod(sb[:-2])) if len(sb) > 2 else 1
                if len(sb) <= 2 or bprod == 1:
                    M *= batch
                    batch = 1
                elif bprod != batch:
                    raise DevUnsupported("MatMul 批量广播不支持: %s x %s" % (sa, sb))
                trans = 1 if (t == "Gemm" and int(a.get("transB", 0)) == 1) else 0
                dst = self._aux.get(op.outputs[0], y)
                # S7-19：向量化版（64x64 工作组、每线程 4x4 累加器、float4 载入）。
                # 要求 K、N 都对 4 对齐，因为按 float4 读 A 的行和 B 的行；不对齐回退标量版。
                if self.gemm_db and not trans and Kd % 4 == 0 and N % 4 == 0:
                    self.program(KB.GEMMD_DB_SRC)(
                        "gemm_db", [self._any(src[0]), self._any(src[1]), dst,
                                    M, N, Kd],
                        (K._round(M, 64), K._round(N, 64), batch), (16, 16, 1))
                elif (self.gemm_dv and not trans and Kd % 4 == 0 and N % 4 == 0
                        and N <= self.gemm_dv_max_n):
                    self.program(KV.GEMMD_V_SRC)(
                        "gemm_dv", [self._any(src[0]), self._any(src[1]), dst,
                                    M, N, Kd],
                        (K._round(M, 64), K._round(N, 64), batch), (16, 16, 1))
                else:
                    self.program(KG.GEMMD_SRC)(
                        "gemm_d", [self._any(src[0]), self._any(src[1]), dst,
                                   M, N, Kd, trans],
                        (K._round(M, 16), K._round(N, 16), batch), (16, 16, 1))
            else:
                x = buf[src[0]]
                trans = t == "Gemm" and int(a.get("transB", 0)) == 1
                wname = src[1] + ("~T" if trans else "")
                if wname not in w:
                    arr = self._weight_array(src[1])
                    w[wname] = cl.buffer(np.ascontiguousarray(arr.T if trans else arr))
                # 输入常见 3-D（如 (128,1,768)），M 是前导维之积而不是 shape[0]
                sin = tuple(g.shape_of(src[0]))
                M = int(np.prod(sin[:-1]))
                K_ = int(sin[-1])
                N = int(g.shape_of(op.outputs[0])[-1])
                dst = self._aux.get(op.outputs[0], y)
                p = self.program(K.GEMM_SRC if M == 1 else K.GEMM2_SRC)
                if M == 1:
                    p("gemv", [M, N, K_, x, w[wname], dst], (N * 128, M), (128, 1))
                else:
                    gx = ((N + 63) // 64) * 16
                    gy = ((M + 63) // 64) * 16
                    sp = self._split.get(op.name, 1)
                    if self.fp16 and M >= self.fp16_min_m and K_ >= 64 and K_ % 4 == 0:
                        # 权重常驻 half，激活每次现 cast（M*K 个元素，可忽略）
                        a16, b16 = self._fp16_bufs(wname, M, K_, N)
                        self.program(K.CAST_SRC)(
                            "cast_f16", [x, a16, M * K_], (K._round(M * K_, 256),), (256,))
                        src_, kn_, rows_, cols_, lsz = self._gemm_cfg(M, N)
                        self.program(src_)(
                            kn_, [M, N, K_, 0, K_, a16, b16, dst, 0],
                            (((N + cols_ - 1) // cols_) * lsz,
                             ((M + rows_ - 1) // rows_) * lsz), (lsz, lsz))
                    elif sp > 1 and op.outputs[0] in self._ws:
                        ws = self._ws[op.outputs[0]]
                        kper = ((K_ + sp - 1) // sp + 15) // 16 * 16
                        for s in range(sp):
                            kb = min(s * kper, K_)
                            ke = min(kb + kper, K_)
                            p("gemm_k", [M, N, K_, kb, ke, x, w[wname], ws, s], (gx, gy), (16, 16))
                        tot = M * N
                        p("reduce_n", [ws, dst, tot, sp], (K._round(tot, 256),), (256,))
                    else:
                        p("gemm_k", [M, N, K_, 0, K_, x, w[wname], dst, 0], (gx, gy), (16, 16))
            # Gemm bias 可能来自 Identity 常量（在 buf 而非 graph.weights）；动态权重分支也必须加 bias
            if t == "Gemm" and len(src) > 2 and (src[2] in g.weights or src[2] in buf):
                if float(a.get("beta", 1.0)) != 0.0:
                    bias_buf = self._any(src[2])
                    if dst is y:
                        dst = y
                    pe = self.program(K.EW_SRC)
                    pe("add_bias_k", [dst, bias_buf, y, M * N, N],
                       (K._round(M * N, 256),), (256,))
            if float(a.get("alpha", 1.0)) != 1.0:
                raise DevUnsupported("Gemm alpha != 1 暂不支持")
            return

        if t == "Conv":
            pads = list(a.get("pads", [0, 0, 0, 0]))
            if not (pads[0] == pads[1] == pads[2] == pads[3]):
                raise DevUnsupported(f"Conv {op.name} 只支持对称 pad")
            N, Cin, H, W = g.shape_of(src[0])
            Cout, Cin2, KH, KW = self._weight_array(src[1]).shape
            stride = _i(a.get("strides"), 1)
            group = Cin // Cin2
            OH, OW = g.shape_of(op.outputs[0])[2:]
            wb = w[src[1]]
            bb = None
            if len(src) > 2 and (src[2] in g.weights or src[2] in buf):
                bb = self._any(src[2])
            # 大 ksz（Cin*KH*KW）走 im2col + GEMM：直接卷积要按输出像素数量重读整块权重，
            # 7x7x512 单层实测 6985us → 656us（10.7x）；小 ksz（如 3x7x7=147）反而直接卷积快。
            ksz = Cin * KH * KW
            # ksz 必须是 4 的倍数：gemm 的 half4 载入要求 8B 对齐，147 这种行宽会跨到错位地址
            if ksz >= self.fp16_conv_min and group == 1 and self.fp16_conv:
                colb, wtb, gbuf, ws, ksplit, kpad = self._conv_bufs_h(
                    op.name, src[1], N, Cin, H, W, Cout, KH, KW, OH, OW, ksz)
                M = N * OH * OW
                # S7-15：首层（Cin<=4、权重总量能进 local）直接不建 col 矩阵
                if (N == 1 and Cin <= 4 and Cout <= 128 and self.conv_wlocal
                        and kpad * Cout <= 9472 and Cout % 8 == 0 and stride >= 2):
                    rb0 = buf[res] if res else None
                    self.program(K.CONV_WL_SRC)("conv_wlocal",
                        [Cin, H, W, Cout, KH, KW, stride, pads[0], OH, OW,
                         buf[src[0]], wtb, bb, rb0, y, 1 if relu else 0],
                        (K._round(M, 256), (Cout // 8) * 8), (256, 1))
                    return
                ph = self.program(K.IM2COLH_SRC)
                ph("im2col_h", [buf[src[0]], colb, Cin, H, W, KH, KW, stride, pads[0],
                                OH, OW, ksz, kpad, M * kpad],
                   (K._round(M * kpad, 256),), (256,))
                tm_, tn_ = self._conv_tile(Cout)
                rows_, cols_ = 16 * tm_, 16 * tn_
                gx = ((Cout + cols_ - 1) // cols_) * 16
                gy = ((M + rows_ - 1) // rows_) * 16
                tg = ws if ksplit > 1 else gbuf
                src_sk = K.gemm_sk_src(tm_, tn_)
                self.program(src_sk)("gemm_sk", [M, Cout, kpad, ksplit, colb, wtb, tg],
                                     (gx, gy, ksplit), (16, 16, 1))
                if ksplit > 1:
                    self.program(K.GEMM2_SRC)(
                        "reduce_n", [ws, gbuf, M * Cout, ksplit],
                        (K._round(M * Cout, 256),), (256,))
                tot2 = N * Cout * OH * OW
                rb = buf[res] if res else None
                self.program(K.IM2COL_SRC)(
                    "col2im_out", [gbuf, bb, rb, y, Cout, OH, OW, tot2, 1 if relu else 0],
                    (K._round(tot2, 256),), (256,))
                return
            if ksz >= 128 and group == 1:
                st = self._conv_bufs(op.name, src[1], N, Cin, H, W, Cout, KH, KW,
                                     OH, OW, ksz)
                colb, wtb, gbuf, ws, ksplit = st
                pi = self.program(K.IM2COL_SRC)
                M = N * OH * OW
                pi("im2col_k", [buf[src[0]], colb, Cin, H, W, KH, KW, stride, pads[0],
                                OH, OW, ksz, M * ksz],
                   (K._round(M * ksz, 256),), (256,))
                pg = self.program(K.GEMM2_SRC)
                gx = ((Cout + 63) // 64) * 16
                gy = ((M + 63) // 64) * 16
                if ksplit > 1:
                    kper = ((ksz + ksplit - 1) // ksplit + 15) // 16 * 16
                    for s2 in range(ksplit):
                        kb = min(s2 * kper, ksz)
                        ke = min(kb + kper, ksz)
                        pg("gemm_k", [M, Cout, ksz, kb, ke, colb, wtb, ws, s2], (gx, gy), (16, 16))
                    tot = M * Cout
                    # reduce_n 定义在 GEMM2_SRC 里，不在 GEMMHH_SRC
                    self.program(K.GEMM2_SRC)("reduce_n", [ws, gbuf, tot, ksplit],
                                              (K._round(tot, 256),), (256,))
                else:
                    pg("gemm_k", [M, Cout, ksz, 0, ksz, colb, wtb, gbuf, 0], (gx, gy), (16, 16))
                tot2 = N * Cout * OH * OW
                rb = buf[res] if res else None
                pi("col2im_out", [gbuf, bb, rb, y, Cout, OH, OW, tot2, 1 if relu else 0],
                   (K._round(tot2, 256),), (256,))
                return
            p = self.program(K.CONV_SRC)
            if group == Cin and Cin2 == 1:
                p("conv2d_dw", [N, Cin, H, W, Cout, KH, stride, pads[0], buf[src[0]], wb, bb, y],
                  ((OW + K.OWB - 1) // K.OWB, Cout, N * OH))
            else:
                p("conv2d", [N, Cin, H, W, Cout, KH, stride, pads[0], group,
                             buf[src[0]], wb, bb, y],
                  ((OW + K.OWB - 1) // K.OWB, (Cout + K.OCB - 1) // K.OCB, N * OH))
            return

        if t == "Relu":
            n = y.nbytes // 4
            self.program(K.EW_SRC)("relu_k", [buf[src[0]], y, n], (K._round(n, 256),), (256,))
            return

        if t == "Clip":
            lo, hi = a.get("min"), a.get("max")
            if lo is None and len(src) > 1 and (src[1] in g.weights or src[1] in buf):
                lo = self._scalar(src[1])
            if hi is None and len(src) > 2 and (src[2] in g.weights or src[2] in buf):
                hi = self._scalar(src[2])
            n = y.nbytes // 4
            self.program(K.EW_SRC)("clip_k",
                                   [buf[src[0]], y, n,
                                    -1e30 if lo is None else float(lo),
                                    1e30 if hi is None else float(hi)],
                                   (K._round(n, 256),), (256,))
            return

        if t == "LayerNormalization":
            D = int(y.shape[-1])
            rows = int(y.nbytes // 4 // D)
            gn = src[1] if len(src) > 1 else None
            bn = src[2] if len(src) > 2 and (src[2] in g.weights or src[2] in buf) else None
            # gamma/beta 可能来自 Identity 常量（不直接在 graph.weights 里）：兼容 buffer 查表
            gb_ = (w.get(gn) or buf.get(gn)) if gn else None
            bb_ = (w.get(bn) or buf.get(bn)) if bn else None
            one = self.cl.buffer(np.ones(D, np.float32)) if gb_ is None else None
            zero = self.cl.buffer(np.zeros(D, np.float32)) if bb_ is None else None
            eps = float(a.get("epsilon", 1e-5))
            self.program(K.LN_SRC)("layernorm_k",
                                   [buf[src[0]], gb_ or one, bb_ or zero, y, D, eps],
                                   (rows * 256,), (256, 1))
            return

        if t in ("Erf", "Sqrt"):
            n = y.nbytes // 4
            self.program(K2.ERF_SRC)("erf_k" if t == "Erf" else "sqrt_k",
                                     [buf[src[0]], y, n],
                                     (K._round(n, 256),), (256,))
            return

        if t == "Div":
            sa = self._shape(src[0])
            sb = self._shape(src[1])
            n = y.nbytes // 4
            na, nb = int(np.prod(sa)), int(np.prod(sb))
            if tuple(sa) == tuple(sb):
                self.program(K2.DIV_SRC)("div_k", [buf[src[0]], buf[src[1]], y, n],
                                         (K._round(n, 256),), (256,))
                return
            if nb == 1:                      # 尾部标量
                self.program(K2.DIV_SRC)("div_row_k",
                                         [buf[src[0]], self._any(src[1]), y, n, 1],
                                         (K._round(n, 256),), (256,))
                return
            if na == 1:                      # 标量分子：const / x
                self.program(K2.DIV_SRC)("rdiv_scalar_k",
                                         [buf[src[1]], float(self._scalar(src[0])), y, n],
                                         (K._round(n, 256),), (256,))
                return
            cols = int(sa[-1])
            if nb == cols:                   # 按行广播
                self.program(K2.DIV_SRC)("div_row_k",
                                         [buf[src[0]], self._any(src[1]), y, n, cols],
                                         (K._round(n, 256),), (256,))
                return
            raise DevUnsupported("Div 广播形态不支持: %s / %s" % (sa, sb))

        if t == "Transpose":
            si = self._shape(src[0])
            so = self._shape(op.outputs[0])
            rank = len(si)
            perm = a.get("perm")
            perm = list(range(rank))[::-1] if not perm else [int(v) for v in perm]
            bsh = self._const_int(op, "osh", so)
            bish = self._const_int(op, "ish", si)
            bpr = self._const_int(op, "perm", perm)
            n = int(np.prod(so))
            self.program(K2.TRANS_SRC)("transpose_k",
                                       [buf[src[0]], y, bsh, bish, bpr, rank, n],
                                       (K._round(n, 256),), (256,))
            return

        if t == "Gather":
            axis = int(a.get("axis", 0))
            sx = self._shape(src[0])
            si = self._shape(src[1])
            rank = len(sx)
            axis %= rank
            inner = int(np.prod(sx[axis + 1:])) if axis + 1 < rank else 1
            xdim = int(sx[axis])
            nidx = int(np.prod(si)) if len(si) else 1
            n = int(np.prod(self._shape(op.outputs[0])))
            self.program(K2.GATHER_SRC)("gather_k",
                                        [self._any(src[0]), self._any(src[1]), y,
                                         nidx, inner, xdim, n],
                                        (K._round(n, 256),), (256,))
            return

        if t == "Identity":
            n = y.nbytes // 4
            self.program(K.EW_SRC)("copy_k", [buf[src[0]], y, n],
                                   (K._round(n, 256),), (256,))
            return

        if t in ("Add", "Mul"):
            sa = self._shape(src[0])
            sb = self._shape(src[1])
            n = y.nbytes // 4
            if tuple(sa) == tuple(sb):
                self.program(K.EW_SRC)("add_k" if t == "Add" else "mul_k",
                                       [buf[src[0]], buf[src[1]], y, n],
                                       (K._round(n, 256),), (256,))
                return
            if t == "Mul":
                big, small = (0, 1) if int(np.prod(sa)) >= int(np.prod(sb)) else (1, 0)
                sb_big, sb_small = (sa, sb) if big == 0 else (sb, sa)
                cols = int(sb_big[-1])
                if int(np.prod(sb_small)) == 1:
                    cols = 1          # 标量（attention 的 1/sqrt(d)）
                if int(np.prod(sb_small)) in (1, cols):
                    self.program(K.EW_SRC)("mul_bias_k",
                                           [buf[src[big]], buf[src[small]], y, n, cols],
                                           (K._round(n, 256),), (256,))
                    return
            if t == "Add":
                # 尾部一维广播（transformer 的 bias，两种操作数顺序都见过：
                # (2304,)+(128,1,2304) 和反过来）。其他广播形态不猜，直接报错。
                big, small = (0, 1) if int(np.prod(sa)) >= int(np.prod(sb)) else (1, 0)
                sb_big, sb_small = (sa, sb) if big == 0 else (sb, sa)
                cols = int(sb_big[-1])
                if int(np.prod(sb_small)) == 1:
                    cols = 1
                if int(np.prod(sb_small)) in (1, cols):
                    self.program(K.EW_SRC)("add_bias_k",
                                           [buf[src[big]], buf[src[small]], y, n, cols],
                                           (K._round(n, 256),), (256,))
                    return
            raise DevUnsupported(f"{t} {op.name} 形状 {sa} + {sb} 不在支持范围")

        if t == "MaxPool":
            N, C, H, W = g.shape_of(src[0])
            k = _i(a.get("kernel_shape"), 2)
            s = _i(a.get("strides"), k)
            pad = list(a.get("pads", [0, 0, 0, 0]))[0]
            OH, OW = g.shape_of(op.outputs[0])[2:]
            n = N * C * OH * OW
            self.program(K.POOL_SRC)("maxpool_k",
                                     [buf[src[0]], y, N, C, H, W, k, s, pad, OH, OW],
                                     (K._round(n, 256),), (256,))
            return

        if t == "GlobalAveragePool":
            N, C, H, W = g.shape_of(src[0])
            ls = 128
            self.program(K.POOL_SRC)("gap_k", [buf[src[0]], y, N, C, H * W],
                                     (N * C * ls,), (ls,))
            return

        if t == "Softmax":
            shp = tuple(g.shape_of(src[0]))
            cols = int(shp[-1])
            rows = int(np.prod(shp)) // cols
            ls = 128
            self.program(K.SOFTMAX_SRC)("softmax_rows", [buf[src[0]], y, rows, cols],
                                        (rows * ls,), (ls,))
            return

        raise DevUnsupported(f"DevExec 不支持 {t}（{op.name}）")

    def _tmp(self, nbytes, shape):
        key = (nbytes, tuple(shape))
        if key not in self._scratch:
            self._scratch[key] = self.cl.buffer(nbytes=nbytes, shape=shape)
        return self._scratch[key]

    _scratch = {}

    def close(self):
        seen = set()
        extra = []
        for a16, b16 in self._fp16.values():
            extra.extend([a16, b16])
        for tup in self._conv_h.values():
            extra.extend([t for t in tup if t is not None])
        for tup in self._conv_cache.values():
            extra.extend([t for t in tup[:3] if t is not None])
            if tup[3] is not None:
                extra.append(tup[3])
        seen, uniq = set(), []
        for b in (list(self._buf.values()) + list(self._w.values())
                  + list(self._scratch.values()) + list(self._ws.values()) + extra):
            if id(b) in seen or b is None:
                continue
            seen.add(id(b))
            uniq.append(b)
        for b in uniq:
            if id(b) in seen:
                continue
            seen.add(id(b))
            try:
                b.release()
            except Exception:
                pass
        self._buf.clear()
        self._w.clear()
        self._scratch.clear()
        self._fp16.clear()
        self._conv_h.clear()
        for p in self._prog.values():
            try:
                p.release()
            except Exception:
                pass
        self._prog.clear()
        if self._own_cl:
            self.cl.release()

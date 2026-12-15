"""Qwen3.5 decode 图构造：从已导出的分层子图生成逐 token 用的 80 张图。

这一层原来住在 bench/（`build_all_decode.py` / `build_int8_decode.py` /
`build_gguf_decode.py`），靠 `sys.path` 注入才能被入口调用；搬进来之后
`nf.load` 不再依赖 bench 目录，用户侧也不必知道仓库内部脚本叫什么。
"""
import os
import time

from . import embed
from .graphs import DEC, OUT, build_prefix_dec, build_suffix_dec
from .full import build as build_full
from .recur import build as build_recur
from .norm_init import norm_weight_from_recur, set_norm_weight
from .quantize import quantize as quantize_graph
from .embed import bf16_to_f32, logits, reset_weight_cache, rows, set_model

LINEAR = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30]
FULL = [3, 7, 11, 15, 19, 23, 27, 31]


def _free_bytes(path):
    """path 所在盘的可用字节；path 还不存在时顺着父目录找。"""
    import shutil
    p = os.path.abspath(path)
    while p and not os.path.exists(p):
        up = os.path.dirname(p)
        if up == p:
            break
        p = up
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def _need_space(path, need_gb, tag):
    """写盘前先看剩余空间：宁可早报错，也别把用户的盘写满。"""
    free = _free_bytes(path)
    if free is not None and free < need_gb * 2 ** 30:
        raise OSError(
            f"{tag} 预计需要约 {need_gb:.1f} GB，但 {path} 所在盘只剩 {free / 2 ** 30:.1f} GB。"
            f"请先清理，或用 --out 指到空间更大的盘（H: 约 340 GB 可用）。")


def _want(layers):
    if layers in (None, "", "all"):
        return LINEAR + FULL
    if isinstance(layers, int):
        return [layers]
    return [int(x) for x in (layers.split(",") if isinstance(layers, str) else layers)]


def files_of(li, kv=32):
    """某层需要的产物文件名（不含目录）。"""
    if li in LINEAR:
        return [f"dec_prefix_L{li}.onnx", f"recur_step_L{li}.onnx", f"dec_suffix_L{li}.onnx"]
    return [f"dec_full_L{li}_kv{kv}.onnx"]


def missing(outdir, kv=32, int8=False, layers="all"):
    base = os.path.join(outdir, "i8") if int8 else outdir
    need = []
    for li in sorted(_want(layers)):
        need += [os.path.join(base, f) for f in files_of(li, kv)]
    return [p for p in need if not os.path.exists(p)]


def build_all(outdir=None, layers="all", seq=8, kv=32, verbose=True):
    """f16 主图：linear 层三张（prefix/recur/suffix）、full 层一张。"""
    outdir = outdir or DEC
    _need_space(outdir, 9.0, "f16 decode 图集")
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    for li in sorted(_want(layers)):
        if li in LINEAR:
            src = os.path.join(OUT, f"split_L{li}_seq{seq}")
            p = os.path.join(outdir, f"dec_prefix_L{li}.onnx")
            s = os.path.join(outdir, f"dec_suffix_L{li}.onnx")
            r = os.path.join(outdir, f"recur_step_L{li}.onnx")
            build_prefix_dec(os.path.join(src, "prefix.onnx"), p)
            build_suffix_dec(os.path.join(src, "suffix.onnx"), s)
            build_recur(r)
            set_norm_weight(r, norm_weight_from_recur(os.path.join(src, "recur.onnx")))
            if verbose:
                print(f"L{li:02d} linear  ok  ({os.path.getsize(p)//2**20}/"
                      f"{os.path.getsize(r)//2**20}/{os.path.getsize(s)//2**20} MB)", flush=True)
        else:
            src = os.path.join(OUT, f"chain_L{li}_seq{seq}_sim.onnx")
            f = os.path.join(outdir, f"dec_full_L{li}_kv{kv}.onnx")
            build_full(src, f, kv)
            if verbose:
                print(f"L{li:02d} full    ok  ({os.path.getsize(f)//2**20} MB kv={kv})", flush=True)
    return outdir, time.time() - t0


def build_i8(outdir=None, layers="all", kv=32, verbose=True):
    """把 f16 主图量化成 int8 版本，落在 <outdir>/i8/。"""
    outdir = outdir or DEC
    dst_dir = os.path.join(outdir, "i8")
    _need_space(dst_dir, 4.0, "int8 图集")
    os.makedirs(dst_dir, exist_ok=True)
    t0 = time.time()
    for li in sorted(_want(layers)):
        # recur_step 走 CPU（f32 state），量化它没有意义，也从未被 i8 目录引用过
        names = [f for f in files_of(li, kv) if not f.startswith("recur_step")]
        for nm in names:
            src, dst = os.path.join(outdir, nm), os.path.join(dst_dir, nm)
            if os.path.exists(dst):
                if verbose:
                    print(f"skip {nm}", flush=True)
                continue
            quantize_graph(src, dst, verbose=False)
            if verbose:
                print(f"L{li:02d} {nm} int8 完成", flush=True)
    return dst_dir, time.time() - t0


def build_gguf(outdir, gguf_path, keep=None, src=None, kv=32, verbose=True):
    """从 GGUF 直接派生整套 f16 图（不经 ONNX 重导出），供 nf.load 当权重目录用。"""
    import shutil

    from ... import gguf_weights
    from ...formats import gguf_fmt

    src = src or DEC
    _need_space(outdir, 9.0, "GGUF 派生图集")
    os.makedirs(outdir, exist_ok=True)
    g = gguf_fmt.GGUFFile(gguf_path)
    keep = set(gguf_weights.KEEP_DEFAULT if keep is None else keep)
    t0 = time.time()
    n = 0
    for li in range(32):
        for nm in files_of(li, kv):
            fam = ("full" if nm.startswith("dec_full") else "prefix" if nm.startswith("dec_prefix")
                   else "recur" if nm.startswith("recur_step") else "suffix")
            gguf_weights.patch(os.path.join(src, nm), os.path.join(outdir, nm), g, li, fam, keep=keep)
            n += 1
        if verbose:
            print(f"  L{li:02d} 完成（{n}/80） {time.time() - t0:.1f}s", flush=True)
    lp = os.path.join(src, "logits_proj_f16.onnx")
    if os.path.exists(lp):
        shutil.copy2(lp, os.path.join(outdir, "logits_proj_f16.onnx"))
    if verbose:
        print(f"GGUF 派生 {n} 张 decode 图（保留 {sorted(keep) or '无'}），"
              f"用时 {time.time() - t0:.0f}s", flush=True)
    return outdir


def build_i4(outdir, src=None, kv=32, layers="all", verbose=True):
    """把 f16 图量化成 int4 版（权重 4bit 存储 + DequantizeLinear）。

    recur_step 走 CPU（f32 state），原样拷过去；logits 投影也量化。
    实测 blob 精确是 int8 的一半、比 f16 小三倍，延迟还比 int8 低 30%。
    """
    import shutil

    src = src or DEC
    _need_space(outdir, 2.5, "int4 图集")
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    n = 0
    for li in sorted(_want(layers)):
        for nm in files_of(li, kv):
            s, d = os.path.join(src, nm), os.path.join(outdir, nm)
            if nm.startswith("recur_step"):
                shutil.copy2(s, d)          # CPU 段，不量化
            else:
                quantize_graph(s, d, verbose=False, bits=4)
                n += 1
        if verbose:
            print(f"  L{li:02d} int4 完成 {time.time() - t0:.1f}s", flush=True)
    for extra in ("logits_proj_f16.onnx", "logits_proj_i8.onnx"):
        p = os.path.join(src, extra)
        if os.path.exists(p):
            quantize_graph(p, os.path.join(outdir, "logits_proj_f16.onnx"), verbose=False, bits=4)
            n += 1
            break
    if verbose:
        tot = sum(os.path.getsize(os.path.join(outdir, f)) for f in os.listdir(outdir))
        print(f"int4 图集 {n} 张，占 {tot/2**30:.2f} GB，用时 {time.time() - t0:.0f}s", flush=True)
    return outdir


def ensure(outdir, kv=32, int8=False, seq=8, verbose=True):
    """缺图才补：返回 (outdir, 是否新建)。"""
    if not missing(outdir, kv, int8=int8):
        return outdir, False
    if verbose:
        print(f"decode 图缺失，自动生成到 {outdir}", flush=True)
    build_all(outdir, "all", seq, kv, verbose)
    if int8:
        build_i8(outdir, "all", kv, verbose)
    return outdir, True
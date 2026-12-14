"""把线性注意力层切成三段：NPU 前缀 + CPU recurrent + NPU 后缀。

目的：验证 recurrent 段是否是 L0 误差的唯一主源。前缀包含 input_layernorm、
qkv/z/b/a 投影、conv1d、q/k l2norm；中段是整段 gated delta rule；
后缀是 out_proj + 残差 + MLP。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import onnx
import torch
from onnx.utils import extract_model
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3_5Config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import MODEL, OUT
from npu_blob_cache import BlobCache
import bf16_embed
import openvino as ov

SEQ = 8
CUT_IN = [
    "/layer/linear_attn/Cast_1_output_0",       # q
    "/layer/linear_attn/Cast_2_output_0",       # k
    "/layer/linear_attn/Cast_3_output_0",       # v
    "/layer/linear_attn/Cast_4_output_0",       # beta
    "/layer/linear_attn/Transpose_6_output_0",  # g
    "/layer/linear_attn/in_proj_z/MatMul_output_0",  # z
]
CUT_OUT = "/layer/linear_attn/Reshape_16_output_0"


def _types(src_path):
    m = onnx.load(src_path)
    d = {}
    for v in list(m.graph.input) + list(m.graph.value_info) + list(m.graph.output):
        d[v.name] = v
    return d


def _fix_io(path, src_types, input_names, output_names):
    m = onnx.load(path)
    new_inputs = []
    for name in input_names:
        v = src_types.get(name)
        if v is None:
            raise KeyError(f"missing type for input {name}")
        new_inputs.append(v)
    m.graph.input.clear()
    m.graph.input.extend(new_inputs)
    new_outputs = []
    for name in output_names:
        v = src_types.get(name)
        if v is None:
            raise KeyError(f"missing type for output {name}")
        new_outputs.append(v)
    m.graph.output.clear()
    m.graph.output.extend(new_outputs)
    onnx.save(m, path)


def _find_out(m):
    """注意力最终输出 = out_proj 的第一个输入；不同 seq 的节点名会变。"""
    for n in m.graph.node:
        if n.name == "/layer/linear_attn/out_proj/MatMul":
            return n.input[0]
    raise KeyError("out_proj MatMul not found")


def build_split(li, src_dir=None, force=False, seq=None):
    seq = SEQ if seq is None else seq
    src_dir = src_dir or OUT
    src = os.path.join(src_dir, f"chain_L{li}_seq{seq}_sim.onnx")
    dst = os.path.join(OUT, f"split_L{li}_seq{seq}")
    os.makedirs(dst, exist_ok=True)
    prefix = os.path.join(dst, "prefix.onnx")
    cpu = os.path.join(dst, "recur.onnx")
    suffix = os.path.join(dst, "suffix.onnx")
    if not force and all(os.path.exists(p) for p in (prefix, cpu, suffix)):
        return prefix, cpu, suffix
    types = _types(src)
    cut_out = _find_out(onnx.load(src))
    for p in (prefix, cpu, suffix):
        if os.path.exists(p):
            os.remove(p)
    extract_model(src, prefix, ["hidden"], CUT_IN, check_model=False)
    _fix_io(prefix, types, ["hidden"], CUT_IN)
    extract_model(src, cpu, CUT_IN, [cut_out], check_model=False)
    _fix_io(cpu, types, CUT_IN, [cut_out])
    extract_model(src, suffix, ["hidden", cut_out], ["out"], check_model=False)
    _fix_io(suffix, types, ["hidden", cut_out], ["out"])
    return prefix, cpu, suffix


def npu_net(cache, path, tag):
    return cache.load(path, tag)[0]


def npu_run(net, arrs):
    feeds = {a.name: v for a, v in zip(net.graph.inputs, arrs)}
    return list(net.run(feeds).values())


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--seq", type=int, default=8)
    args = ap.parse_args()
    li = args.layer
    seq = args.seq

    cfg = Qwen3_5Config.from_pretrained(MODEL).text_config
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = [tok.encode("你好，介绍一下你自己")[:seq]][0]
    n_real = len(ids)
    ids = ids + [tok.eos_token_id] * (seq - n_real)
    ids = torch.tensor([ids])
    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))

    def get_small(name):
        with safe_open(os.path.join(MODEL, idx["weight_map"][name]), framework="pt") as f:
            return f.get_tensor(name).float()

    norm_w = get_small("model.language_model.norm.weight")
    h = bf16_embed.rows(ids).astype(np.float16)

    prefix_p, cpu_p, suffix_p = build_split(li, seq=seq)
    print("[build] done", prefix_p, cpu_p, suffix_p, flush=True)
    cache = BlobCache(os.path.join(OUT, "blobs_split"))
    core = ov.Core()

    t = time.time()
    pre = npu_net(cache, prefix_p, f"L{li}_seq{seq}_pre")
    print("[npu prefix] compile/load", f"{time.time()-t:.1f}s", flush=True)
    t = time.time()
    suf = npu_net(cache, suffix_p, f"L{li}_seq{seq}_suf")
    print("[npu suffix] compile/load", f"{time.time()-t:.1f}s", flush=True)

    t = time.time()
    cm_cpu = core.compile_model(core.read_model(cpu_p), "CPU")
    print("[ov recur] compile", f"{time.time()-t:.1f}s", flush=True)

    t = time.time()
    full = core.compile_model(core.read_model(os.path.join(OUT, f"chain_L{li}_seq{seq}_sim.onnx")), "CPU")
    ref = np.asarray(full({"hidden": h})[full.outputs[-1]])
    print("[ov full]", f"{time.time()-t:.1f}s", ref.shape, flush=True)

    t = time.time()
    po = npu_run(pre, [h])
    print("[npu prefix] run", f"{time.time()-t:.1f}s", [a.shape for a in po], [str(a.dtype) for a in po], flush=True)
    for name, arr, refv in zip(CUT_IN, po, []):
        pass
    # prefix 输出与 OV 中间值对比（用完整 OV 图的同名输出）
    t = time.time()
    cpu_feed = {n: a for n, a in zip(CUT_IN, po)}
    y = np.asarray(cm_cpu(cpu_feed)[cm_cpu.outputs[0]])
    print("[ov recur] run", f"{time.time()-t:.1f}s", y.shape, y.dtype, flush=True)
    t = time.time()
    out = npu_run(suf, [h, y])[0]
    print("[npu suffix] run", f"{time.time()-t:.1f}s", out.shape, out.dtype, flush=True)

    print("split vs ov cos", cos(out, ref), "norm", float(np.linalg.norm(out.astype(np.float32))), float(np.linalg.norm(ref.astype(np.float32))))
    print("split vs ov maxabs", float(np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32)))))


if __name__ == "__main__":
    main()

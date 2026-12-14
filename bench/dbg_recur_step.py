"""验证单 token 递推图与整段 recur.onnx 等价（OpenVINO CPU 运行时）。

流程：prefix 跑 seq8 → 逐个 token 喂 step 图（state 递推）→ 与 recur.onnx 整段输出、终态 state 对拍。
"""
import argparse
import os

import numpy as np
import onnx
import openvino as ov
from onnx import TensorProto, helper, numpy_helper


CORE = ov.Core()


def compile_onnx(path, device="CPU"):
    return CORE.compile_model(CORE.read_model(path), device)


def run(cm, feed):
    return cm(feed)


def expose_final_state(src: str, dst: str) -> str:
    """把最后一个 state 矩阵（形如 [1,H,K,V] 的 Add 输出）加成图输出。"""
    m = onnx.shape_inference.infer_shapes(onnx.load(src))
    g = m.graph
    shape = {}
    for vi in list(g.value_info) + list(g.output) + list(g.input):
        t = vi.type.tensor_type
        if t.HasField("shape"):
            shape[vi.name] = [d.dim_value for d in t.shape.dim]
    cands = []
    for n in g.node:
        if n.op_type == "Add":
            sh = shape.get(n.output[0])
            if sh == [1, 32, 128, 128]:
                cands.append(n.output[0])
    assert cands, "找不到 state 矩阵"
    state = cands[-1]
    m.graph.output.append(helper.make_tensor_value_info(state, TensorProto.FLOAT16, [1, 32, 128, 128]))
    onnx.save(m, dst)
    return state


def set_norm_weight(step_path: str, w: np.ndarray):
    m = onnx.load(step_path)
    for t in m.graph.initializer:
        if t.name == "norm_w":
            t.CopyFrom(numpy_helper.from_array(np.broadcast_to(w.reshape(1, 1, -1), (1, 32, 128)).astype(np.float32).copy(), "norm_w"))
            break
    onnx.save(m, step_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"bench\artifacts\qwen35_4b\split_L0_seq8")
    ap.add_argument("--step", default=r"bench\artifacts\qwen35_4b\recur_step.onnx")
    ap.add_argument("--device", default="CPU")
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    hidden = (rng.standard_normal((1, 8, 2560)) * 0.5).astype(np.float32)

    pcm = compile_onnx(os.path.join(a.dir, "prefix.onnx"), a.device)
    pnames = [o.get_any_name() for o in pcm.outputs]
    print("prefix out:", [(o.get_any_name(), list(o.partial_shape)) for o in pcm.outputs])
    res = run(pcm, {0: hidden})
    feed = {pnames[i]: np.asarray(res[pcm.outputs[i]]) for i in range(len(pnames))}
    for k, v in feed.items():
        print("  ", k, v.shape, v.dtype)

    rcm = compile_onnx(os.path.join(a.dir, "recur.onnx"), a.device)
    rfeed = {}
    for o in rcm.inputs:
        nm = o.get_any_name()
        cand = nm.split("/")[-1]
        for k, v in feed.items():
            if cand in k or k.split("/")[-1] in nm:
                rfeed[o] = v
                break
    print("recur feed:", [(o.get_any_name(), feed_key(feed, o.get_any_name())) for o in rcm.inputs])
    y_ref = np.asarray(rcm(rfeed)[rcm.outputs[0]])
    print("recur out", y_ref.shape)

    st_path = r"bench\artifacts\qwen35_4b\_dbg_recur_state.onnx"
    st_name = expose_final_state(os.path.join(a.dir, "recur.onnx"), st_path)
    scm = compile_onnx(st_path, a.device)
    sfeed = {}
    for o in scm.inputs:
        nm = o.get_any_name()
        for k, v in feed.items():
            if nm.split("/")[-1] in k or k.split("/")[-1] in nm:
                sfeed[o] = v
                break
    sres = scm(sfeed)
    state_ref = np.asarray(sres[scm.outputs[-1]])
    print("final state node:", st_name, state_ref.shape, "absmax", float(np.abs(state_ref).max()))

    m = onnx.load(os.path.join(a.dir, "recur.onnx"))
    w = None
    for t in m.graph.initializer:
        if "linear_attn.norm.weight" in t.name:
            w = numpy_helper.to_array(t).astype(np.float32)
            print("norm weight", t.name, w.shape)
    assert w is not None

    from build_recur_step import build
    build(a.step)
    set_norm_weight(a.step, w)
    step = compile_onnx(a.step, a.device)

    q = feed[[k for k in feed if k.endswith("Cast_1_output_0")][0]]
    kk = feed[[k for k in feed if k.endswith("Cast_2_output_0")][0]]
    vv = feed[[k for k in feed if k.endswith("Cast_3_output_0")][0]]
    beta = feed[[k for k in feed if k.endswith("/Cast_4_output_0")][0]]
    g = feed[[k for k in feed if k.endswith("Transpose_6_output_0")][0]]
    z = feed[[k for k in feed if k.endswith("MatMul_output_0")][0]]
    print("q/k/v/beta/g/z:", q.shape, kk.shape, vv.shape, beta.shape, g.shape, z.shape)

    state = np.zeros((1, 32, 128, 128), np.float32)
    ys = []
    for t in range(8):
        fd = {
            "q": q[:, :, t : t + 1],
            "k": kk[:, :, t : t + 1],
            "v": vv[:, :, t : t + 1],
            "beta": beta[:, :, t : t + 1],
            "g": g[:, :, t : t + 1],
            "z": z[:, t : t + 1],
            "state_in": state,
        }
        o = step(fd)
        ys.append(np.asarray(o[step.outputs[0]]))
        state = np.asarray(o[step.outputs[1]])
    y_step = np.concatenate(ys, axis=1)

    def cos(x, y):
        x = np.asarray(x, np.float64).ravel()
        y = np.asarray(y, np.float64).ravel()
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    print("COS_OUT", cos(y_step, y_ref))
    print("COS_STATE", cos(state, state_ref))
    print("MAX_DOUT", float(np.abs(y_step.astype(np.float32) - y_ref.astype(np.float32)).max()))


def feed_key(feed, nm):
    for k in feed:
        if nm.split("/")[-1] in k:
            return k
    return None


if __name__ == "__main__":
    main()
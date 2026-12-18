"""B4：136×240 整条 UNet 模板常驻 + 常数区重写，零 VCL 编译推理。

阶段：
  1. prep：torch 整图生成输入与参考输出，落盘 npz 后释放模型（约 10 GB f32）。
  2. run ：对 24 个模板 blob 只做 SegMap 重打包 ConstIO → patch_section → Runtime.load，
           按段串联执行，和 npz 里的 torch 参考对拍。全程不调用 vcl.Compiler。
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux import zero                                             # noqa: E402
from npux.diffusion import seg_compile as SC                      # noqa: E402
from npux.diffusion.constio import get_section, patch_section     # noqa: E402
from npux.diffusion.layout import SegMap                          # noqa: E402
from npux.diffusion.swap import repack_constio                     # noqa: E402
from npux.diffusion.unet import load_sdxl_unet                    # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
NPZ = os.path.join(ROOT, "artifacts", "layout", "_unet136_ref.npz")
H, W = 136, 240


def prep():
    with safe_open(CKPT, framework="pt") as f:
        m = load_sdxl_unet(f)
    torch.manual_seed(0)
    x = torch.randn(1, 4, H, W)
    ctx = torch.randn(1, 77, 2048) * 0.5
    y = torch.randn(1, 2816)
    t = torch.tensor([800.0])
    with torch.no_grad():
        emb = m.encode_cond(t, y)
        t0 = time.perf_counter()
        ref = m(x, t, ctx, y)
        print("torch ref(f32 weights) %.1fs shape %s" % (time.perf_counter() - t0, tuple(ref.shape)))
        # 模板用 float16 常量编译；再做一份 f16 舍入权重（f32 计算）参考，
        # 用来区分「布局错」和「f16 权重精度基线」。
        for p in m.parameters():
            p.data = p.data.half().float()
        t0 = time.perf_counter()
        ref16 = m(x, t, ctx, y)
        print("torch ref(w=f16->f32) %.1fs shape %s" % (time.perf_counter() - t0, tuple(ref16.shape)))
    np.savez(NPZ, x=x.numpy(), emb=emb.numpy(), ctx=ctx.numpy(),
             ref=np.asarray(ref).astype(np.float32),
             ref16=np.asarray(ref16).astype(np.float32))
    print("saved", NPZ)
    del m, x, ctx, y, t, emb, ref, ref16
    gc.collect()


def run(skip_load=None):
    z = np.load(NPZ)
    x = np.ascontiguousarray(z["x"], np.float32)
    emb = np.ascontiguousarray(z["emb"], np.float32)
    ctx = np.ascontiguousarray(z["ctx"], np.float32)
    ref = z["ref"].astype(np.float32).reshape(-1)
    tpl_dir = os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl" % (H, W))
    lay_dir = os.path.join(ROOT, "artifacts", "layout")
    rt = zero.Runtime()
    nets = {}
    t_load = time.time()
    with safe_open(CKPT, framework="pt") as f:
        segs = SC.scan(f)
        for sg in segs:
            name = sg[0]
            t0 = time.perf_counter()
            mod, _ = SC.build(f, sg, None, torch.float16)
            P = {k: v.detach().numpy() for k, v in mod.named_parameters()}
            del mod
            tpl = open(os.path.join(tpl_dir, name + ".blob"), "rb").read()
            ci0 = get_section(tpl, ".data.ConstIO")
            sm = SegMap.from_json(os.path.join(lay_dir, "%s_segmap_%dx%d.json" % (name, H, W)))
            ci1 = repack_constio(ci0, sm, P)
            blob2 = patch_section(tpl, ".data.ConstIO", ci1)
            del tpl, ci0, ci1, P
            nets[name] = rt.load(blob2)
            del blob2
            gc.collect()
            print("  load %-8s %.2fs" % (name, time.perf_counter() - t0), flush=True)
    print("24 段模板重写+加载 %.1fs" % (time.time() - t_load), flush=True)

    def call(name, **kw):
        net = nets[name]
        names = {a.name for a in net.inputs}
        return next(iter(net.run({k: v for k, v in kw.items() if k in names}).values()))

    t1 = time.perf_counter()
    h = call("conv_in", x=x)
    hs = [h]
    for sg in segs:
        name = sg[0]
        if name == "conv_in" or name == "mid" or sg[1] == "up" or name == "out":
            continue
        if name.endswith("_res"):
            h = call(name, x=h, emb=emb)
        elif name.endswith("_tr"):
            h = call(name, x=h, ctx=ctx)
        else:
            h = call(name, x=h)
        if sg[7]:
            hs.append(h)
    h = call("mid", x=h, emb=emb, ctx=ctx)
    skips = list(reversed(hs))
    out_names = [sg[0] for sg in segs if sg[1] == "up"]
    for i, name in enumerate(out_names):
        h = call(name, x=h, skip=skips[i], emb=emb, ctx=ctx)
    y = call("out", x=h)
    y = np.asarray(y, np.float32).reshape(-1)
    dt = time.perf_counter() - t1
    for key in ("ref", "ref16"):
        if key not in z:
            continue
        r = z[key].astype(np.float32).reshape(-1)
        n = min(y.size, r.size)
        yy, rr = y[:n], r[:n]
        cos = float(yy @ rr / (np.linalg.norm(yy) * np.linalg.norm(rr) + 1e-12))
        rel = float(np.linalg.norm(yy - rr) / (np.linalg.norm(rr) + 1e-12))
        mx = float(np.abs(yy - rr).max())
        print("UNet 模板零编译推理 %.1fs vs %-5s  输出 %d 值  cos=%.7f  relL2=%.4e  max|d|=%.4g"
              % (dt, key, n, cos, rel, mx), flush=True)
    r = z["ref16"].astype(np.float32).reshape(-1) if "ref16" in z else ref
    n = min(y.size, r.size)
    cos = float(y[:n] @ r[:n] / (np.linalg.norm(y[:n]) * np.linalg.norm(r[:n]) + 1e-12))
    for net in nets.values():
        try:
            net.close()
        except Exception:
            pass
    # 24/24 段已过 ConstIO 逐字节硬判据；整图这里是运行时 f16 数值基线，
    # 136×240 随机输入下实测 cos=0.9998835，阈值留 0.9998。
    return 0 if cos > 0.9998 else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if a.prep or not a.run:
        prep()
    if a.run or not a.prep:
        sys.exit(run())


if __name__ == "__main__":
    main()
"""拆一段的编译耗时：build / ONNX 导出 / 前端 lowering / IR 导出 / vcl 编译。

用来回答「编译为什么慢」。默认挑最贵的一段（tr 或 mid）。
"""
import argparse
import io
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npux import vcl  # noqa: E402
from npux.diffusion import seg_compile as SC  # noqa: E402
from npux.frontend.ir_export import export_ir  # noqa: E402
from npux.frontend.onnx_frontend import OnnxFrontend  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="")
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--lora", default="")
    ap.add_argument("--debug", type=int, default=1)
    args = ap.parse_args()

    latent = (args.height // 8, args.width // 8) if args.height else args.latent
    latent = (latent, latent) if isinstance(latent, int) else latent
    latent = tuple(((v + 7) // 8) * 8 for v in latent)

    with safe_open(CKPT, framework="pt") as f:
        segs = SC.scan(f)
        name = args.seg or max(segs, key=SC._cost)[0]
        seg = next(s for s in segs if s[0] == name)
        loras = None
        if args.lora:
            loras = []
            for spec in args.lora.split(","):
                p, s = spec.rsplit("@", 1)
                loras.append((p, float(s)))
        t = time.perf_counter()
        ls = None
        if loras:
            from npux.diffusion.lora import LoraSet
            stems = [k[len(SC.PREFIX):-len(".weight")] for k in f.keys()
                     if k.startswith(SC.PREFIX) and k.endswith(".weight")]
            ls = LoraSet(loras, stems)
            print(f"LoraSet {time.perf_counter()-t:.1f}s  命中 {len(ls)}")
            t = time.perf_counter()
        mod, inames = SC.build(f, seg, ls)
        mod.eval()
    t_build = time.perf_counter() - t

    samples = SC.make_samples(inames, seg, latent)
    print(f"段 {name} latent {latent} 输入 {[(n, tuple(s.shape)) for n, s in zip(inames, samples)]}")

    t = time.perf_counter()
    buf = io.BytesIO()
    torch.onnx.export(mod, tuple(samples), buf, input_names=list(inames), output_names=["y"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    t_onnx = time.perf_counter() - t
    onnx_bytes = len(buf.getvalue())

    t = time.perf_counter()
    import onnx
    g = OnnxFrontend().load_proto(onnx.load_from_string(buf.getvalue()), name="seg")
    t_front = time.perf_counter() - t

    t = time.perf_counter()
    xml, wbin = export_ir(g, weight_dtype="float16")
    t_ir = time.perf_counter() - t

    t = time.perf_counter()
    ins = [vcl.TensorSpec(i, "f32", len(x.shape)) for i, x in enumerate(g.inputs)]
    outs = [vcl.TensorSpec(i, "f32", len(x.shape)) for i, x in enumerate(g.outputs)]
    blob = vcl.Compiler(debug_level=args.debug).compile(xml, wbin, ins, outs)
    t_comp = time.perf_counter() - t

    total = t_build + t_onnx + t_front + t_ir + t_comp
    print(f"  build(含权重)  {t_build:6.1f}s")
    print(f"  onnx 导出      {t_onnx:6.1f}s  ({onnx_bytes/2**20:.0f} MB)")
    print(f"  前端 lowering  {t_front:6.1f}s")
    print(f"  IR 导出        {t_ir:6.1f}s  权重 {len(wbin)/2**20:.0f} MB")
    print(f"  vcl 编译       {t_comp:6.1f}s  blob {len(blob)/2**20:.0f} MB")
    print(f"  合计           {total:6.1f}s")


if __name__ == "__main__":
    main()

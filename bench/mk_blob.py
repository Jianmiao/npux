"""把一个段的编译产物 blob 单独落盘，供解剖用（正常流程 blob 只在内存）。

    python bench/mk_blob.py --seg mid --height 1080 --width 1920
"""
import argparse
import sys
import time
from pathlib import Path

from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npux.diffusion import seg_compile as SC  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="mid")
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    latent = (args.height // 8, args.width // 8) if args.height else args.latent
    latent = (latent, latent) if isinstance(latent, int) else latent
    latent = tuple(((v + 7) // 8) * 8 for v in latent)

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == args.seg)

    t = time.perf_counter()
    name, blob, onnx_mb, how = SC._job((CKPT, seg, latent, "float16", None))
    print(f"{name} {how} {time.perf_counter()-t:.0f}s  blob {len(blob)/2**20:.1f} MB")

    out = Path(args.out) if args.out else ROOT / "artifacts" / "blobs" / "_probe" / f"{name}.blob"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    print("写到", out)


if __name__ == "__main__":
    main()
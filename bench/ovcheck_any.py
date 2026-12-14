"""通用 OV CPU 复核：给定 onnx / hidden / ref，输出 cos。"""
import argparse
import json

import numpy as np
import openvino as ov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("hidden")
    ap.add_argument("ref")
    args = ap.parse_args()
    core = ov.Core()
    cm = core.compile_model(core.read_model(args.onnx), "CPU")
    hid = np.load(args.hidden)
    ref = np.load(args.ref)
    y = np.asarray(list(cm(hid).values())[0], dtype=np.float32)
    a, b = y.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    cs = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    d = {"cos": round(cs, 7), "max_abs": round(float(np.max(np.abs(y - ref))), 6),
         "ref_std": round(float(ref.std()), 6), "y_std": round(float(y.std()), 6),
         "shape": list(y.shape)}
    print(json.dumps(d, ensure_ascii=False))


if __name__ == "__main__":
    main()

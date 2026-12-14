"""探针：OV 的 export_model / import_model 在 NPU 上能否用，以及 import 后内存是否明显小于 compile。"""
import os
import sys

import numpy as np
import openvino as ov
import psutil

DEC = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"


def rss():
    return psutil.Process().memory_info().rss / 2 ** 30


def main():
    print("ov", ov.__version__)
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DEC, "dec_full_L3_kv32.onnx")
    blob_path = path + ".blob"
    print("model", os.path.basename(path), f"{os.path.getsize(path)/2**20:.0f}MB")
    print(f"rss start {rss():.2f}GB")

    if not os.path.exists(blob_path):
        core = ov.Core()
        m = core.read_model(path)
        print(f"after read_model {rss():.2f}GB")
        cm = core.compile_model(m, "NPU")
        print(f"after compile   {rss():.2f}GB")
        try:
            blob = cm.export_model()
        except AttributeError:
            buf = os.path.join(DEC, "_tmp_export.blob")
            ov.save_model(cm, buf)
            blob = open(buf, "rb").read()
        if isinstance(blob, (bytes, bytearray)):
            data = bytes(blob)
        elif hasattr(blob, "getvalue"):
            data = blob.getvalue()
        elif hasattr(blob, "tobytes"):
            data = blob.tobytes()
        elif hasattr(blob, "data"):
            data = bytes(blob.data)
        else:
            raise TypeError(f"未知的 export_model 返回类型: {type(blob)}")
        open(blob_path, "wb").write(data)
        print(f"blob {len(data)/2**20:.0f}MB")
        del cm, m, core
        print(f"after free      {rss():.2f}GB")

    core2 = ov.Core()
    b = open(blob_path, "rb").read()
    cm2 = core2.import_model(b, "NPU")
    print(f"after import    {rss():.2f}GB")
    r = cm2([np.zeros((1, 1, 2560), np.float16)])
    print("infer ok, out", np.asarray(r[cm2.outputs[0]]).shape)
    print(f"after infer     {rss():.2f}GB")


if __name__ == "__main__":
    main()
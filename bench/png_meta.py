"""读 PNG 的 tEXt/iTXt 块，打印 ComfyUI 存进去的 workflow / prompt。"""

import json
import struct
import sys
import zlib
from pathlib import Path


def chunks(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n"
        while True:
            head = f.read(8)
            if len(head) < 8:
                return
            ln, typ = struct.unpack(">I4s", head)
            data = f.read(ln)
            f.read(4)
            yield typ, data


def main():
    path = Path(sys.argv[1])
    for typ, data in chunks(path):
        if typ == b"tEXt":
            k, _, v = data.partition(b"\x00")
            print(f"--- {k.decode('latin1')} ---")
            try:
                obj = json.loads(v.decode("utf-8"))
                print(json.dumps(obj, ensure_ascii=False, indent=1)[:4000])
            except Exception:
                print(v.decode("utf-8", "replace")[:1500])
        elif typ == b"iTXt":
            k, rest = data.split(b"\x00", 1)
            rest = rest[2:]  # 压缩标志 + 压缩方法
            lang, rest = rest.split(b"\x00", 1)
            trans, body = rest.split(b"\x00", 1)
            print(f"--- iTXt {k.decode('latin1')} ---")
            try:
                body = zlib.decompress(body)
            except Exception:
                pass
            try:
                print(json.dumps(json.loads(body.decode("utf-8")), ensure_ascii=False, indent=1)[:4000])
            except Exception:
                print(body.decode("utf-8", "replace")[:1500])


if __name__ == "__main__":
    main()
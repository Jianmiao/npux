"""压实：OpenVINO 的 NPU plugin 到底有没有调 pfnQueryNetwork / QueryNetwork。

如果 OV 自己不调，说明这个 DDI 在 Meteor Lake 上就是死的，"用 VCL 真编译标定替代"
不是妥协而是唯一正确解。如果 OV 调了，就得顺着它的导入符号把槽位找出来。
"""
import glob
import os
import sys

import pefile

root = None
for p in glob.glob(r"E:\Intel NPU推理后端自建\.venv\Lib\site-packages\openvino\libs\*.dll"):
    if "npu" in os.path.basename(p).lower():
        root = root or os.path.dirname(p)
        print("=" * 70)
        print(os.path.basename(p), f"{os.path.getsize(p)/1e6:.1f} MB")

if not root:
    print("未找到 OV NPU dll")
    sys.exit(1)

KEYS = ("query", "network", "graph", "ze", "vcl")

for p in sorted(glob.glob(os.path.join(root, "*npu*.dll"))):
    pe = pefile.PE(p, fast_load=True)
    pe.parse_data_directories(
        directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
                     pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"]])
    print("\n" + "-" * 70)
    print(os.path.basename(p))
    for attr in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
        for entry in getattr(pe, attr, []) or []:
            dll = entry.dll.decode(errors="ignore")
            names = [imp.name.decode(errors="ignore") for imp in entry.imports if imp.name]
            hit = [n for n in names if any(k in n.lower() for k in KEYS)]
            if hit:
                print(f"  [{attr.replace('DIRECTORY_ENTRY_', '')}] {dll}  ({len(names)} imports)")
                for n in sorted(hit):
                    print(f"      {n}")
    # 也看导出
    try:
        pe.parse_data_directories(
            directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]])
        ex = getattr(pe, "DIRECTORY_ENTRY_EXPORT", None)
        if ex:
            names = [s.name.decode(errors="ignore") for s in ex.symbols if s.name]
            hit = [n for n in names if any(k in n.lower() for k in KEYS)]
            if hit:
                print(f"  [EXPORT] {len(names)} symbols")
                for n in sorted(hit):
                    print(f"      {n}")
    except Exception as e:
        print("  export parse skipped:", e)
    pe.close()

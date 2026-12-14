"""检查导出的 IR XML 的边是否指向合法端口。"""

import sys
import xml.etree.ElementTree as ET

path = sys.argv[1]
root = ET.parse(path).getroot()

layers = {}
for lay in root.find("layers"):
    lid = int(lay.get("id"))
    ins = [int(p.get("id")) for p in lay.findall("./input/port")]
    outs = [int(p.get("id")) for p in lay.findall("./output/port")]
    layers[lid] = (lay.get("type"), lay.get("name"), ins, outs)

print(f"layers={len(layers)}  ids {min(layers)}..{max(layers)}")
bad = 0
for e in root.find("edges"):
    fl, fp, tl, tp = (int(e.get(k)) for k in
                      ("from-layer", "from-port", "to-layer", "to-port"))
    if fl not in layers or tl not in layers:
        print(f"  MISSING layer: {fl}->{tl}")
        bad += 1
        continue
    ft, fn, fins, fouts = layers[fl]
    tt, tn, tins, tos = layers[tl]
    if fp not in fouts:
        print(f"  BAD from-port {fp} on L{fl} {ft}({fn}) outs={fouts}")
        bad += 1
    if tp not in tins:
        print(f"  BAD to-port {tp} on L{tl} {tt}({tn}) ins={tins}")
        bad += 1

print("BAD_EDGES =", bad)

# 端口连续性检查：input port 必须是 0..n-1，output 必须是 n..n+m-1
for lid, (t, n, ins, outs) in layers.items():
    if ins != list(range(len(ins))):
        print(f"  non-contiguous inputs L{lid} {t}({n}) {ins}")
    expect = list(range(len(ins), len(ins) + len(outs)))
    if outs != expect:
        print(f"  non-standard output ids L{lid} {t}({n}) ins={ins} outs={outs} expect={expect}")

# 没有被消费的输出（除了 Result 的输入之外不该有悬挂）
used = set()
for e in root.find("edges"):
    used.add((int(e.get("to-layer")), int(e.get("to-port"))))
for lid, (t, n, ins, outs) in layers.items():
    if t == "Result":
        continue
    for op in outs:
        if (lid, op) not in used:
            print(f"  dangling output L{lid} {t}({n}) port={op}")

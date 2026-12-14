"""检查 IR 的 edge 是否完整覆盖每层的 input port，以及 from-port 是否在源层的输出范围内。"""
import sys
import xml.etree.ElementTree as ET

path = sys.argv[1]
root = ET.parse(path).getroot()
layers = {L.get("id"): L for L in root.find("layers")}
max_out = {}
in_ports = {}
for lid, L in layers.items():
    o = L.find("output")
    # 输出 port id 是层内全局编号（输入数 + 序号），不能数个数
    ids = [int(p.get("id")) for p in o.findall("port")] if o is not None else []
    max_out[lid] = max(ids) + 1 if ids else 0
    i = L.find("input")
    in_ports[lid] = [p.get("id") for p in i.findall("port")] if i is not None else []

edges = root.find("edges")
from_bad, missing, dup = [], [], []
seen = set()
for e in edges:
    fl, fp = e.get("from-layer"), int(e.get("from-port"))
    tl, tp = e.get("to-layer"), int(e.get("to-port"))
    if fl not in max_out:
        from_bad.append((fl, fp, "源层不存在"))
    elif fp >= max_out[fl]:
        from_bad.append((fl, fp, f"源层只有 {max_out[fl]} 个输出口"))
    key = (tl, tp)
    if key in seen:
        dup.append(key)
    seen.add(key)

for lid, ports in in_ports.items():
    for p in ports:
        if (lid, int(p)) not in seen:
            missing.append((layers[lid].get("name"), layers[lid].get("type"), p))

total_in = sum(len(v) for v in in_ports.values())
print(f"layers={len(layers)} input_ports={total_in} edges={len(list(edges))}")
print(f"from_bad={len(from_bad)} missing_edge={len(missing)} dup_edge={len(dup)}")
for x in from_bad[:10]:
    print("  FROM", x)
for x in missing[:10]:
    print("  MISS", x)
for x in dup[:10]:
    print("  DUP", x)

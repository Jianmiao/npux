"""统计导出 IR 里每种层类型实际带了多少个输入，用来定位 port 越界。"""
import collections
import sys
import xml.etree.ElementTree as ET

EXPECT = {
    "Transpose": 1, "MatMul": 2, "Softmax": 1, "Concat": None,
    "Slice": (4, 5), "Gather": 2, "Convert": 1, "Mod": 2, "Reshape": (1, 2),
    "Sqrt": 1, "Divide": 2, "Multiply": 2, "Add": 2, "Subtract": 2,
    "Power": 2, "Maximum": 2, "Minimum": 2, "Erf": 1, "Gemm": (2, 3),
    "Convolution": (2, 3), "GroupConvolution": (2, 3), "MaxPool": 1,
    "ReduceMean": (1, 2), "ReduceMax": (1, 2), "Relu": 1, "Clamp": 1,
    "Parameter": 0, "Const": 0, "Result": 1, "ShapeOf": 1,
}

path = sys.argv[1]
root = ET.parse(path).getroot()
layers = root.find("layers")
stat = collections.Counter()
bad = []
for L in layers:
    t = L.get("type")
    node = L.find("input")
    n = len(node.findall("port")) if node is not None else 0
    stat[(t, n)] += 1
    exp = EXPECT.get(t, "?")
    if exp == "?":
        bad.append((L.get("name"), t, n, "未知层类型"))
    elif isinstance(exp, tuple):
        if n not in exp:
            bad.append((L.get("name"), t, n, f"期望 {exp}"))
    elif exp is not None and n != exp:
        bad.append((L.get("name"), t, n, f"期望 {exp}"))

total = sum(stat.values())
print(f"layers={total}  可疑={len(bad)}")
for k, v in sorted(stat.items()):
    print(f"  {k[0]:<18} inputs={k[1]}  x{v}")
if bad:
    print("--- 可疑层 ---")
    for b in bad[:20]:
        print(" ", b)

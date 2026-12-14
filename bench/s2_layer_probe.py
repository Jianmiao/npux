"""逐算子最小 IR 探针：把 BERT 用到但 mini 没覆盖的层各自造一个最小 IR，
用 ov.Core().read_model 判定写法是否合法。"""
import os
import sys

import openvino as ov

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ir", "probe")
os.makedirs(OUT, exist_ok=True)


def P(lid, name, shape, prec="FP16"):
    dims = "".join(f"<dim>{d}</dim>" for d in shape)
    sdim = ",".join(str(d) for d in shape)
    return (f'<layer id="{lid}" name="{name}" type="Parameter" version="opset1">'
            f'<data shape="{sdim}" element_type="f16"/>'
            f'<output><port id="0" precision="{prec}" names="{name}">{dims}</port></output></layer>')


def C(lid, name, shape, dt="i64", prec="I64"):
    n = 1
    for d in shape:
        n *= d
    size = n * (8 if dt in ("i64", "f64") else 4)
    dims = "".join(f"<dim>{d}</dim>" for d in shape)
    sdim = ",".join(str(d) for d in shape)
    return (f'<layer id="{lid}" name="{name}" type="Const" version="opset1">'
            f'<data element_type="{dt}" shape="{sdim}" offset="0" size="{size}"/>'
            f'<output><port id="0" precision="{prec}">{dims}</port></output></layer>')


def L(lid, name, typ, data, ins, outs, ver="opset1"):
    s = f'<layer id="{lid}" name="{name}" type="{typ}" version="{ver}">'
    if data:
        s += f"<data {data}/>"
    s += "<input>" + "".join(ins) + "</input>"
    s += "<output>" + "".join(outs) + "</output>"
    return s + "</layer>"


def R(lid, shape, prec="FP16"):
    dims = "".join(f"<dim>{d}</dim>" for d in shape)
    return (f'<layer id="{lid}" name="y" type="Result" version="opset1" output_names="y">'
            f'<input><port id="0" precision="{prec}">{dims}</port></input></layer>')


def PT(pid, shape, prec="FP16"):
    dims = "".join(f"<dim>{d}</dim>" for d in shape)
    return f'<port id="{pid}" precision="{prec}">{dims}</port>'


def E(a, ap, b, bp):
    return f'<edge from-layer="{a}" from-port="{ap}" to-layer="{b}" to-port="{bp}"/>'


def net(name, layers, edges):
    body = "".join(layers)
    eb = "".join(edges)
    return (f'<?xml version="1.0"?>\n<net name="{name}" version="11">\n<layers>\n{body}\n</layers>\n'
            f"<edges>\n{eb}\n</edges>\n</net>\n")


CASES = {}

CASES["transpose"] = net("transpose",
    [P(0, "x", (1, 4, 8)),
     L(1, "t", "Transpose", 'order="0,2,1"', [PT(0, (1, 4, 8))], [PT(1, (1, 8, 4))]),
     R(2, (1, 8, 4))],
    [E(0, 0, 1, 0), E(1, 1, 2, 0)])

CASES["matmul"] = net("matmul",
    [P(0, "a", (1, 4)), P(1, "b", (4, 8)),
     L(2, "mm", "MatMul", 'transpose_a="false" transpose_b="false"',
       [PT(0, (1, 4)), PT(1, (4, 8))], [PT(2, (1, 8))]),
     R(3, (1, 8))],
    [E(0, 0, 2, 0), E(1, 0, 2, 1), E(2, 2, 3, 0)])

CASES["softmax"] = net("softmax",
    [P(0, "x", (1, 8)),
     L(1, "s", "Softmax", 'axis="1"', [PT(0, (1, 8))], [PT(1, (1, 8))]),
     R(2, (1, 8))],
    [E(0, 0, 1, 0), E(1, 1, 2, 0)])

CASES["concat"] = net("concat",
    [P(0, "a", (1, 4)), P(1, "b", (1, 4)),
     L(2, "c", "Concat", 'axis="1"', [PT(0, (1, 4)), PT(1, (1, 4))], [PT(2, (1, 8))]),
     R(3, (1, 8))],
    [E(0, 0, 2, 0), E(1, 0, 2, 1), E(2, 2, 3, 0)])

CASES["slice"] = net("slice",
    [P(0, "x", (1, 8)), C(1, "st", (1,)), C(2, "en", (1,)), C(3, "ax", (1,)), C(4, "sp", (1,)),
     L(5, "sl", "Slice", "",
       [PT(0, (1, 8)), PT(1, (1,), "I64"), PT(2, (1,), "I64"), PT(3, (1,), "I64"), PT(4, (1,), "I64")],
       [PT(5, (1, 4))]),
     R(6, (1, 4))],
    [E(0, 0, 5, 0), E(1, 0, 5, 1), E(2, 0, 5, 2), E(3, 0, 5, 3), E(4, 0, 5, 4), E(5, 5, 6, 0)])

CASES["gather"] = net("gather",
    [P(0, "d", (8, 4)), C(1, "idx", (2,)),
     L(2, "g", "Gather", 'axis="0"', [PT(0, (8, 4)), PT(1, (2,), "I64")], [PT(2, (2, 4))]),
     R(3, (2, 4))],
    [E(0, 0, 2, 0), E(1, 0, 2, 1), E(2, 2, 3, 0)])

CASES["convert"] = net("convert",
    [P(0, "x", (1, 4)),
     L(1, "cv", "Convert", 'destination_type="i64"', [PT(0, (1, 4))], [PT(1, (1, 4), "I64")]),
     R(2, (1, 4), "I64")],
    [E(0, 0, 1, 0), E(1, 1, 2, 0)])

CASES["mod"] = net("mod",
    [P(0, "x", (1, 4)),
     L(1, "md", "Mod", 'auto_broadcast="numpy" fmod="true"', [PT(0, (1, 4)), PT(1, (1, 4))],
       [PT(2, (1, 4))]),
     R(2, (1, 4))],
    [E(0, 0, 1, 0), E(0, 0, 1, 1), E(1, 2, 2, 0)])

CASES["sqrt"] = net("sqrt",
    [P(0, "x", (1, 4)),
     L(1, "sq", "Sqrt", "", [PT(0, (1, 4))], [PT(1, (1, 4))]),
     R(2, (1, 4))],
    [E(0, 0, 1, 0), E(1, 1, 2, 0)])

CASES["divide"] = net("divide",
    [P(0, "a", (1, 4)), P(1, "b", (1, 4)),
     L(2, "dv", "Divide", 'auto_broadcast="numpy"', [PT(0, (1, 4)), PT(1, (1, 4))], [PT(2, (1, 4))]),
     R(3, (1, 4))],
    [E(0, 0, 2, 0), E(1, 0, 2, 1), E(2, 2, 3, 0)])

CASES["erf"] = net("erf",
    [P(0, "x", (1, 4)),
     L(1, "er", "Erf", "", [PT(0, (1, 4))], [PT(1, (1, 4))]),
     R(2, (1, 4))],
    [E(0, 0, 1, 0), E(1, 1, 2, 0)])

CASES["reshape2"] = net("reshape2",
    [P(0, "x", (1, 8)), C(1, "pat", (2,)),
     L(2, "rs", "Reshape", 'special_zero="false"',
       [PT(0, (1, 8)), PT(1, (2,), "I64")], [PT(2, (1, 2, 4))]),
     R(3, (1, 2, 4))],
    [E(0, 0, 2, 0), E(1, 0, 2, 1), E(2, 2, 3, 0)])

CASES["power"] = net("power",
    [P(0, "a", (1, 4)), P(1, "b", (1, 4)),
     L(2, "pw", "Power", 'auto_broadcast="numpy"', [PT(0, (1, 4)), PT(1, (1, 4))], [PT(2, (1, 4))]),
     R(3, (1, 4))],
    [E(0, 0, 2, 0), E(1, 0, 2, 1), E(2, 2, 3, 0)])

CASES["gelu"] = net("gelu",
    [P(0, "x", (1, 4)),
     L(1, "gl", "Gelu", "", [PT(0, (1, 4))], [PT(1, (1, 4))]),
     R(2, (1, 4))],
    [E(0, 0, 1, 0), E(1, 1, 2, 0)])

core = ov.Core()
ok, fail = [], []
for name, xml in CASES.items():
    p = os.path.join(OUT, f"{name}.xml")
    with open(p, "w", encoding="utf-8") as f:
        f.write(xml)
    # bin 必须与 xml 同名，否则 reader 找不到权重
    with open(os.path.join(OUT, f"{name}.bin"), "wb") as f:
        f.write(b"\x00" * 64)
    try:
        core.read_model(p)
        ok.append(name)
        print(f"  OK   {name}")
    except Exception as e:
        msg = str(e).strip().splitlines()
        fail.append((name, msg[-1] if msg else ""))
        print(f"  FAIL {name}: {msg[-1] if msg else ''}")

print(f"\nOK={len(ok)} FAIL={len(fail)}")
if fail:
    print("失败清单:", [f[0] for f in fail])
    sys.exit(1)

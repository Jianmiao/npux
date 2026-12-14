"""P1-2：抽出 OpenVINO 对每个 ONNX 算子的 IR 转换配方。

为什么要这一步：vpux 认的层名是 **OpenVINO IR 的层名词汇**，不是 ONNX 名。
把 ONNX 名直接发过去，编译器回 `Opset opset1 doesn't contain the operation
with type: LeakyRelu`。OV 之所以能编译这些模型，是它在前端把 ONNX 算子
转换/分解成了 IR 层。那我们就把 OV 的转换结果拿出来，照着发层。

产出 bench/p1_ovmap.json：
  {op: {ir_types: [...], n_layers: n, single_layer: bool, detail: [...]}}
"""
from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, ".")

CORPUS = "bench/p1_corpus.json"
OUT = "bench/p1_ovmap.json"
TMP = "bench/_ovmap_tmp"
os.makedirs(TMP, exist_ok=True)


def dump_ir(core, path, tag):
    """把 ONNX 读进来再存成 OV IR，返回层列表。"""
    import openvino as ov

    m = core.read_model(path)
    try:
        m.reshape({i.get_any_name(): list(i.get_partial_shape().get_max_shape())
                   for i in m.inputs})
    except Exception:
        pass
    xml = os.path.join(TMP, f"{tag}.xml")
    ov.save_model(m, xml)
    tree = ET.parse(xml)
    layers = []
    for lay in tree.iter("layer"):
        d = {"type": lay.get("type"), "name": lay.get("name")}
        # 只留能说明语义的关键属性
        keep = {"alpha", "beta", "negative_slope", "epsilon", "keep_dims", "axis",
                "axes", "mode", "num_groups", "pads_begin", "pads_end", "strides",
                "kernel", "output", "shape", "upper", "auto_broadcast"}
        attrs = {}
        for child in list(lay):
            if child.tag in keep:
                v = child.text or ""
                if len(v) <= 60:
                    attrs[child.tag] = v
        if attrs:
            d["attrs"] = attrs
        layers.append(d)
    return layers


def main():
    import openvino as ov

    core = ov.Core()
    corpus = json.load(open(CORPUS, encoding="utf-8"))["cases"]
    rows = {}

    for op, rec in corpus.items():
        if rec.get("class") == "invalid":
            continue
        path = rec["model"]
        try:
            layers = dump_ir(core, path, op)
        except Exception as e:  # noqa: BLE001
            rows[op] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
            print(f"{op:22s} dump_fail")
            continue
        types = [l["type"] for l in layers]
        rows[op] = {
            "ir_types": types,
            "n_layers": len(layers),
            "single_layer": len(layers) == 1,
            "detail": [l for l in layers if l["type"] not in ("Parameter", "Constant", "Result")],
        }
        head = " ".join(types[:6])
        print(f"{op:22s} n={len(layers):2d}  {head[:78]}")

    json.dump(rows, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    single = [k for k, v in rows.items() if v.get("single_layer")]
    print(f"\n单层直接映射 {len(single)} 个：{', '.join(sorted(single))}")
    print("写出", OUT)


if __name__ == "__main__":
    main()

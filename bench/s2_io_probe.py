import onnx

for f in ["resnet18.onnx", "mobilenetv2.onnx"]:
    m = onnx.load(r"E:\Intel NPU推理后端自建\models\\" + f)
    print("==", f)
    for i in m.graph.input:
        dims = [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]
        print("   in ", i.name, dims, "elem", i.type.tensor_type.elem_type)
    for o in m.graph.output:
        dims = [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]
        print("   out", o.name, dims)

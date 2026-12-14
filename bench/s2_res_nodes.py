import onnx

m = onnx.load(r"E:\Intel NPU推理后端自建\models\resnet18.onnx")
for i, n in enumerate(m.graph.node):
    print(i, n.op_type, n.name, "->", list(n.output))

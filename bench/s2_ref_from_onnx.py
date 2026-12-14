"""让 OpenVINO 自己转换同一个 ONNX 并存成 IR，作为层写法的权威参考。"""
import sys
import openvino as ov

src = sys.argv[1]
dst = sys.argv[2]
m = ov.convert_model(src)
ov.save_model(m, dst)
print("saved", dst, "ops=", len(m.get_ops()))

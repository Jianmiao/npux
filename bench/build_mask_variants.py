"""把 4B 各桶 full-attention 层的 mask 常量改成图输入，生成可变 mask 变体。"""
import os
import onnx

OUT = r"E:\Intel NPU推理后端自建\bench\artifacts\qwen35_4b"
FULL = [3, 7, 11, 15, 19, 23, 27, 31]

for seq in (8, 16, 32):
    for li in FULL:
        src = os.path.join(OUT, f"chain_L{li}_seq{seq}_sim.onnx")
        dst = os.path.join(OUT, f"chain_L{li}_seq{seq}_mask.onnx")
        m = onnx.load(src)
        mask_init = None
        for t in m.graph.initializer:
            if list(t.dims) == [1, 1, seq, seq]:
                mask_init = t
                break
        if mask_init is None:
            raise RuntimeError(f"L{li} seq{seq} mask init not found")
        name = mask_init.name
        m.graph.initializer.remove(mask_init)
        # 避免重复输入名
        if name not in [i.name for i in m.graph.input]:
            m.graph.input.append(onnx.helper.make_tensor_value_info(
                name, onnx.TensorProto.FLOAT16, [1, 1, seq, seq]))
        onnx.checker.check_model(m)
        onnx.save(m, dst)
        print("saved", dst, name, flush=True)

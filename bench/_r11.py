import io

p = "npuforge/frontend/onnx_frontend.py"
s = io.open(p, encoding="utf-8").read()
if "fold_static" in s:
    print("already"); raise SystemExit

old = """        return graph


def summarize(graph) -> dict:"""
new = """        # S7-17：静态折叠。位置编码那套常量算术（Shape/Gather/Concat/Mod/Cast…）
        # 每个 transformer 模型约 200 个节点，全部在这一步算成常量。
        from ..ir.fold import fold_static
        folded, left = fold_static(graph)
        graph.meta["folded_ops"] = folded
        graph.meta["ops_after_fold"] = left
        return graph


def summarize(graph) -> dict:"""
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("ok")

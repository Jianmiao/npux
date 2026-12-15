import io, torch, onnx
exec(open('bench/_diag_cast2.py', encoding='utf-8').read().split("casts =")[0])
g = onnx.load_from_string(buf.getvalue())
prod = {o: n for n in g.graph.node for o in n.output}
init = {t.name for t in g.graph.initializer}
for n in g.graph.node:
    if n.op_type == "Cast":
        print("CAST", n.name, "to=", [a.i for a in n.attribute if a.name=="to"])
        src = n.input[0]; p = prod.get(src)
        print("   来源:", src, "init" if src in init else (p.op_type + " " + p.name if p else "graph-input"))
        # 谁消费它
        users = [x for x in g.graph.node if n.output[0] in x.input]
        for u in users: print("   消费:", u.op_type, u.name, list(u.input))
